#!/usr/bin/env python3
"""Train, choose the default rule and compare policies.

    python train.py                      writes models/model.json and report/metrics.json
    python train.py --home-credit DIR    risk model check on local Kaggle files (report/home_credit.json)

Out-of-time split on the synthetic loan log. A label is used for fitting only if it had matured
before the test window opened.
    train       disbursed before 2024-07-01
    calibrate   disbursed 2024-07-01 to 2024-09-30
    test        disbursed from 2025-10-01
"""
import argparse
import csv
import json
import math
import os

from models.secondloan.policies import POLICIES, RULE_GRID, capped_value, fit_bandit, select_rule
from models.secondloan.risk_model import (RISK_FEATURES, Model, accept_vector, dot, fit_logistic, risk_vector, sigmoid, summarise)
from models.secondloan.simulator import FITTED_CAPACITY, PUBLIC_DEFAULT_RATE, evaluate, logged_history, population

ROOT = os.path.dirname(os.path.abspath(__file__))
TRAIN_END, CALIBRATION_END, TEST_START = '2024-07-01', '2024-10-01', '2025-10-01'
SCALES = (1.0, 0.7, 0.5, 0.35)  # share of the assumed repayment capacity
# Fixed looser rules, reported next to the selected one to show what extra lending costs.
LOOSER = [(0.8, 1.0, 7), (1.0, 1.25, 3), (1.25, 1.5, 3)]


def metrics(y, p):
    order = sorted(range(len(p)), key=lambda i: p[i])
    pos = sum(y)
    rank_sum, i = 0.0, 0
    while i < len(order):
        j = i
        while j < len(order) and p[order[j]] == p[order[i]]:
            j += 1
        rank_sum += sum(y[order[k]] for k in range(i, j)) * (i + j + 1) / 2
        i = j
    bins = [order[k * len(order) // 5:(k + 1) * len(order) // 5] for k in range(5)]
    return {'n': len(y), 'repaid_rate': pos / len(y),
            'auc': (rank_sum - pos * (pos + 1) / 2) / (pos * (len(y) - pos)),
            'brier': math.fsum((a - b) ** 2 for a, b in zip(p, y)) / len(y),
            'calibration': [[math.fsum(p[i] for i in b) / len(b), sum(y[i] for i in b) / len(b)] for b in bins if b]}


def fit_split(X, y, days, train, calibration, test):
    """Fit on `train`, Platt-scale on `calibration`, report on `test` (lists of row indices)."""
    w = fit_logistic([X[i] for i in train], [y[i] for i in train])
    platt = fit_logistic([[dot(w, X[i]), 1.0] for i in calibration], [y[i] for i in calibration], l2=1e-6)
    p = [sigmoid(platt[0] * dot(w, X[i]) + platt[1]) for i in test]
    m = metrics([y[i] for i in test], p)
    m.update(n_train=len(train), n_calibration=len(calibration),
             first_day=str(min(days)), last_day=str(max(days)))
    return w, platt, m


def test_case_pairs():
    with open(os.path.join(ROOT, 'testcases', 'borrowers.jsonl'), encoding='utf-8') as f:
        return [(c, c['truth']) for c in map(json.loads, f)]


def split(rows):
    """Row indices for the three windows. Fitting windows keep only labels known by TEST_START."""
    train = [i for i, r in enumerate(rows) if r['day'] < TRAIN_END]
    calibration = [i for i, r in enumerate(rows) if TRAIN_END <= r['day'] < CALIBRATION_END]
    test = [i for i, r in enumerate(rows) if r['day'] >= TEST_START]
    assert all(rows[i]['matured'] < TEST_START for i in train + calibration), 'label not yet known'
    return train, calibration, test


def synthetic():
    rows = logged_history()
    booked = [r for r in rows if r['accepted']]
    w, platt, test = fit_split([risk_vector(r['s'], r['offer']) for r in booked],
                               [int(r['repaid']) for r in booked], [r['day'] for r in booked], *split(booked))
    assert w[RISK_FEATURES.index('log_multiple')] < 0, 'risk must rise with loan size'
    early = [r for r in rows if r['day'] < TRAIN_END]
    accept = fit_logistic([accept_vector(r['s'], r['offer']) for r in early], [int(r['accepted']) for r in early])
    data = {'risk': w, 'platt': platt, 'accept': accept, 'risk_features': RISK_FEATURES,
            'bandit': fit_bandit(early), 'default_policy': 'capped_value'}
    model = Model(data)

    # Selection uses its own seed and never reads testcases/.
    worlds = [[(summarise(b), t) for b, t in population(seed=555, capacity_scale=k)] for k in SCALES]
    data['rule'], qualified = select_rule(worlds, model)

    def run(cases):
        return {name: evaluate(cases, [policy(summarise(b), model)[0] for b, _ in cases])
                for name, policy in POLICIES.items()}

    holdouts = {str(k): population(seed=991, capacity_scale=k) for k in SCALES}
    tradeoff = []
    for first, repeat, late in [tuple(data['rule'][k] for k in ('step_first', 'step_repeat', 'late_limit'))] + LOOSER:
        other = Model(dict(data, rule={'step_first': first, 'step_repeat': repeat, 'late_limit': late}))
        sets = dict(holdouts, test_cases=test_case_pairs())
        tradeoff.append({'rule': [first, repeat, late],
                         'results': {name: evaluate(c, [capped_value(summarise(b), other)[0] for b, _ in c])
                                     for name, c in sets.items()}})

    rate = lambda subset: sum(r['hidden_repaid'] for r in subset) / len(subset)
    bad_rate = lambda subset: 1 - sum(r['repaid'] for r in subset) / len(subset)
    fitted = [r for r in logged_history(capacity_scale=FITTED_CAPACITY) if r['accepted']]
    anchor = {'public_default_rate': PUBLIC_DEFAULT_RATE, 'simulator_default_rate': bad_rate(booked),
              'fitted_capacity': FITTED_CAPACITY, 'fitted_default_rate': bad_rate(fitted)}
    report = {'public_anchor': anchor, 'risk_test': test, 'default_policy': data['default_policy'], 'rule': data['rule'], 'rules_qualified': qualified, 'rules_searched': len(RULE_GRID),
              'holdout': {k: run(c) for k, c in holdouts.items()},
              'tradeoff': tradeoff,
              'test_cases': run(test_case_pairs()),
              'selection_bias': {'repaid_rate_booked': rate(booked),
                                 'repaid_rate_turned_down': rate([r for r in rows if not r['accepted']])}}
    save('models/model.json', data)
    save('report/metrics.json', report)
    print(json.dumps(report, indent=1))


def save(path, obj):
    path = os.path.join(ROOT, path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=1, sort_keys=True)
        f.write('\n')


def home_credit(folder):
    """Previous-loan risk model on Home Credit. DAYS_DECISION is relative to each customer's current
    application, not a calendar date, so this split is only an approximation of a time split.
    Lending Club rejected loans have no outcomes and are not used for training."""
    def read(name):
        with open(os.path.join(folder, name), newline='', encoding='utf-8') as f:
            yield from csv.DictReader(f)

    late, short = {}, {}
    for r in read('installments_payments.csv'):
        k = r['SK_ID_PREV']
        if r['DAYS_ENTRY_PAYMENT']:
            days = max(0.0, float(r['DAYS_ENTRY_PAYMENT']) - float(r['DAYS_INSTALMENT']))
            done = float(r['DAYS_ENTRY_PAYMENT'])
            prev = late.get(k, (0.0, -1e9))
            late[k] = (max(prev[0], days), max(prev[1], done))
        else:
            short[k] = True
    loans = {}
    for r in read('previous_application.csv'):
        k = r['SK_ID_PREV']
        if r['NAME_CONTRACT_STATUS'] == 'Approved' and k in late and float(r['AMT_CREDIT'] or 0) > 0:
            loans.setdefault(r['SK_ID_CURR'], []).append(
                (float(r['DAYS_DECISION']), k, float(r['AMT_CREDIT']), float(r['CNT_PAYMENT'] or 0) or 12))
    X, y, days = [], [], []
    for person in sorted(loans):
        seq = sorted(loans[person])
        for i, (day, k, amount, months) in enumerate(seq):
            past = [p for p in seq[:i] if late[p[1]][1] < day]  # only loans finished before this decision
            if not past:
                continue
            history = [{'amount': p[2], 'status': 'closed', 'disbursed_on': '%09d' % (p[0] + 100000),
                        'max_days_late': late[p[1]][0]} for p in past]
            s = summarise({'profile': {}, 'history': history, 'request': {'amount': amount, 'tenure_months': months}})
            X.append(risk_vector(s, amount))
            y.append(int(late[k][0] < 90 and k not in short))
            days.append(day)
    ordered = sorted(days)
    cut1, cut2 = ordered[int(len(days) * 0.6)], ordered[int(len(days) * 0.8)]
    _, _, m = fit_split(X, y, days, [i for i, d in enumerate(days) if d < cut1],
                        [i for i, d in enumerate(days) if cut1 <= d < cut2],
                        [i for i, d in enumerate(days) if d >= cut2])
    save('report/home_credit.json', m)
    print(json.dumps(m, indent=1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--home-credit')
    a = ap.parse_args()
    home_credit(os.path.abspath(a.home_credit)) if a.home_credit else synthetic()
