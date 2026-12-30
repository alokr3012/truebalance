import ast
import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import train  # noqa: E402
from check_output import problems  # noqa: E402
from run import decide  # noqa: E402
from models.secondloan.explanations import DECISION, NEXT, WHY, lint  # noqa: E402
from models.secondloan.policies import MIN_P_REPAY, capped_value, step_limit  # noqa: E402
from models.secondloan.risk_model import Model, summarise  # noqa: E402
from models.secondloan.simulator import FITTED_CAPACITY, PUBLIC_DEFAULT_RATE, logged_history, population  # noqa: E402

MODEL = Model.load(os.path.join(ROOT, 'models', 'model.json'))


def loan(amount=5000, late=0, status='closed', day='2026-01-01'):
    return {'amount': amount, 'status': status, 'disbursed_on': day, 'max_days_late': late}


def borrower(*history, request=6000, income=30000):
    return {'case_id': 'X', 'profile': {'declared_income': income}, 'history': list(history),
            'request': {'amount': request, 'tenure_months': 3}}


class Explanations(unittest.TestCase):
    def test_every_template_combination_passes_lint(self):
        for i in (0, 1):
            for decision in DECISION.values():
                for why_en, why_hi, step in WHY.values():
                    text = ' '.join((decision[i], (why_en, why_hi)[i], NEXT[step][i])).format(a=5000, r=9000, t=3, unit='months')
                    self.assertEqual(lint(text), [], text)

    def test_linter_rejects_bad_text(self):
        for bad in ('', 'We guarantee it. A. B.', 'Pay or else. A. B.', 'One. Two.', 'A "x". B. C.',
                    'आपको लोन मिलेगा। क। ख।'):
            self.assertTrue(lint(bad), bad)

    def test_decline_never_praises_the_record(self):
        for b in (borrower(loan(late=10)), borrower(loan(), loan(status='active'))):
            amount, _, reason, _ = decide(b, MODEL)
            self.assertEqual(amount, 0)
            self.assertNotIn('supports', reason)


class Policy(unittest.TestCase):
    def test_default_respects_its_limits(self):
        for b, _ in population(n=1500, seed=5):
            s = summarise(b)
            amount, _ = capped_value(s, MODEL)
            if amount:
                self.assertFalse(s['has_active'] or s['has_writeoff'])
                self.assertLessEqual(s['max_late'], MODEL.data['rule']['late_limit'])
                self.assertLessEqual(amount, step_limit(s, MODEL.data['rule']))
                self.assertLessEqual(amount, s['request'])
                self.assertGreaterEqual(MODEL.p_repay(s, amount), MIN_P_REPAY)

    def test_tenure_never_exceeds_request(self):
        for b, _ in population(n=1500, seed=6):
            amount, tenure, _, _ = decide(b, MODEL)
            self.assertLessEqual(tenure, b['request']['tenure_months'])
            self.assertEqual(tenure > 0, amount > 0)

    def test_fitted_capacity_matches_public_default_rate(self):
        booked = [r for r in logged_history(capacity_scale=FITTED_CAPACITY) if r['accepted']]
        rate = 1 - sum(r['repaid'] for r in booked) / len(booked)
        self.assertAlmostEqual(rate, PUBLIC_DEFAULT_RATE, delta=0.006)

    def test_truth_and_protected_fields_are_ignored(self):
        b = borrower(loan(8000), request=9000)
        extra = json.loads(json.dumps(b))
        extra['truth'] = {'repays_up_to': 0, 'accepts_from': 1}
        extra['profile'].update(gender='F', age_band='18-24', city_tier=4)
        self.assertEqual(decide(b, MODEL), decide(extra, MODEL))

    def test_odd_records_are_safe(self):
        nan = float('nan')
        for b in ({}, {'history': None}, {'history': [loan()]}, borrower(loan(), request=nan),
                  borrower(loan(status='written_off'), request=9000), borrower(loan(), request=300),
                  borrower(loan(), income=nan, request=1e9), borrower(loan(1e300), request=1e300, income=0),
                  {'history': ['x', 3], 'request': [], 'profile': 'y'}):
            amount, tenure, en, hi = decide(b, MODEL)
            self.assertTrue(0 <= amount <= summarise(b)['request'])
            self.assertEqual(tenure > 0, amount > 0)
            self.assertEqual(lint(en) + lint(hi), [])


class CommandLine(unittest.TestCase):
    def test_contract_with_bad_lines(self):
        good = json.dumps(borrower(loan(8000), request=9000)).encode()
        lines = [good, b'', b'not json', b'[1]', b'\xff\xfe', b'{"history": []}', b'{"case_id": "\\ud800"}',
                 b'[' * 100000, b'{"case_id": "empty"}', good.replace(b'"X"', b'"last"')]
        with tempfile.TemporaryDirectory() as tmp:
            src, out = os.path.join(tmp, 'in.jsonl'), os.path.join(tmp, 'out.csv')
            with open(src, 'wb') as f:
                f.write(b'\n'.join(lines) + b'\n')
            subprocess.run([sys.executable, os.path.join(ROOT, 'run.py'), '--input', src, '--output', out],
                           check=True, capture_output=True, cwd=tmp)
            with open(out, encoding='utf-8', newline='') as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(problems(src, out), [])
        self.assertEqual([r['case_id'] for r in rows],
                         ['X', 'invalid-line-3', 'invalid-line-4', 'invalid-line-5', 'invalid-line-6',
                          'invalid-line-7', 'invalid-line-8', 'empty', 'last'])

    def test_no_network_imports(self):
        banned = {'socket', 'urllib', 'http', 'requests', 'ftplib', 'smtplib', 'subprocess'}
        for name in ['run.py'] + ['models/secondloan/' + f for f in os.listdir(os.path.join(ROOT, 'models', 'secondloan')) if f.endswith('.py')]:
            with open(os.path.join(ROOT, name), encoding='utf-8') as f:
                for node in ast.walk(ast.parse(f.read())):
                    names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                        [node.module or ''] if isinstance(node, ast.ImportFrom) else []
                    self.assertFalse(banned & {n.split('.')[0] for n in names}, name)


class Training(unittest.TestCase):
    def test_fitting_labels_were_known_before_the_test_window(self):
        rows = logged_history(n=4000)
        fit, calibration, test = train.split(rows)
        self.assertTrue(fit and calibration and test)
        self.assertLess(max(rows[i]['matured'] for i in fit + calibration), train.TEST_START)
        self.assertGreaterEqual(min(rows[i]['day'] for i in test), train.TEST_START)

    def test_home_credit_adapter_on_a_fixture(self):
        previous = [['SK_ID_PREV', 'SK_ID_CURR', 'NAME_CONTRACT_STATUS', 'AMT_CREDIT', 'CNT_PAYMENT', 'DAYS_DECISION']]
        payments = [['SK_ID_PREV', 'DAYS_INSTALMENT', 'DAYS_ENTRY_PAYMENT']]
        for person in range(100):
            for i, day in enumerate((-2000, -1500 + 5 * person, -700 + person)):
                key = '%d-%d' % (person, i)
                previous.append([key, person, 'Approved', 1000 * (i + 1), 6, day])
                late = 120 if i and person % 7 == 0 else person % 5
                payments.append([key, day + 30, day + 30 + late])
        with tempfile.TemporaryDirectory() as tmp:
            for name, rows in (('previous_application.csv', previous), ('installments_payments.csv', payments)):
                with open(os.path.join(tmp, name), 'w', newline='') as f:
                    csv.writer(f).writerows(rows)
            saved, train.save = train.save, lambda path, obj: self.assertGreater(obj['n'], 0)
            try:
                with open(os.devnull, 'w') as quiet:
                    stdout, sys.stdout = sys.stdout, quiet
                    try:
                        train.home_credit(tmp)
                    finally:
                        sys.stdout = stdout
            finally:
                train.save = saved


if __name__ == '__main__':
    unittest.main()
