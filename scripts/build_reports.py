#!/usr/bin/env python3
"""Build report/memo.pdf and report/deck.pdf from metrics.json and fairness.json.

    TEAM="Team name, TB-000" python scripts/build_reports.py
"""
import json
import os

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(name):
    with open(os.path.join(ROOT, 'report', name), encoding='utf-8') as f:
        return json.load(f)


M, F = load('metrics.json'), load('fairness.json')
TEAM = os.environ.get('TEAM', '')
CSS = getSampleStyleSheet()
NAMES = {'ladder': 'Fixed step-up ladder', 'risk_based': 'Risk-based', 'value_based': 'Value-based',
         'bandit': 'Contextual bandit', 'capped_value': 'Capped value (default)'}
WORLDS = ['1.0', '0.7', '0.5', '0.35']
RULE, T, S = M['rule'], M['risk_test'], M['selection_bias']
CASES, BASE = M['test_cases'], M['holdout']['1.0']
DEFAULT = M['default_policy']


def table(rows, size, widths=None):
    t = Table(rows, hAlign='LEFT', colWidths=widths)
    t.setStyle(TableStyle([
        ('FONTSIZE', (0, 0), (-1, -1), size), ('LEADING', (0, 0), (-1, -1), size * 1.3),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'), ('ALIGN', (1, 0), (-1, -1), 'RIGHT'),
        ('LINEBELOW', (0, 0), (-1, 0), 0.8, colors.black), ('LINEBELOW', (0, -1), (-1, -1), 0.8, colors.black),
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#e8eef5'))]))
    return t


def results(data, size):
    rows = [['Policy', 'Loans taken', 'Loss % lent', 'Profit (Rs)', 'Score']]
    for name in NAMES:
        r = data[name]
        rows.append([NAMES[name], format(r['accepted_loans'], ','), '%.1f' % r['loss_pct_of_lent'],
                     format(r['profit'], ','), '%.1f' % r['score']])
    rows.append(['Decline everyone', '0', '-', '0', '%.1f' % data['ladder']['decline_all_score']])
    return table(rows, size)


def by_world(key, fmt, size):
    rows = [['Policy'] + ['%d%%' % round(100 * float(w)) for w in WORLDS]]
    for name in NAMES:
        rows.append([NAMES[name]] + [format(M['holdout'][w][name][key], fmt) for w in WORLDS])
    return table(rows, size)


def tradeoff(size):
    rows = [['Step: first / repeat, late days', 'Loans (100%)', 'Profit 100%', 'Profit 50%', 'Profit 35%',
             'Profit, 100 cases']]
    for i, item in enumerate(M['tradeoff']):
        first, repeat, late = item['rule']
        r = item['results']
        rows.append(['%.2f / %.2f, %d%s' % (first, repeat, late, ' (default)' if i == 0 else ''),
                     format(r['1.0']['accepted_loans'], ',')] +
                    [format(r[k]['profit'], ',') for k in ('1.0', '0.5', '0.35', 'test_cases')])
    return table(rows, size)


A = M['public_anchor']
anchor = ('Public anchor: Home Credit reports payment difficulties for %.2f%% of applications. Loans booked in our '
          'simulator default %.1f%% of the time, about twice as often. Scaling repayment capacity by %.2f brings it to '
          '%.1f%%. We ship the harsher, unscaled version because the public figure is for a different product and '
          'a more generous world leads to looser limits.' %
          (100 * A['public_default_rate'], 100 * A['simulator_default_rate'], A['fitted_capacity'],
           100 * A['fitted_default_rate']))


def calibration(size):
    rows = [['Fifth, riskiest first', 'Predicted repaid', 'Actually repaid']]
    for i, (p, y) in enumerate(T['calibration'], 1):
        rows.append([str(i), '%.1f%%' % (100 * p), '%.1f%%' % (100 * y)])
    return table(rows, size)


def home_credit():
    path = os.path.join(ROOT, 'report', 'home_credit.json')
    if not os.path.isfile(path):
        return ('The brief asks for a risk model built from public loan histories. Our Home Credit adapter '
                '(train.py --home-credit) has only been run on a small fixture, so the shipped model is trained on '
                'synthetic data.')
    h = load('home_credit.json')
    return ('On Home Credit previous loans (%s test rows, ordered by days before application): AUC %.3f, Brier %.3f, '
            'repaid rate %.1f%%. The shipped policy still uses the model trained on synthetic data.' %
            (format(h['n'], ','), h['auc'], h['brier'], 100 * h['repaid_rate']))


def fairness(size):
    rows = [['Audit group', 'Raw gap', 'p', 'Within risk decile', 'p', 'Offer rate A / B']]
    for g in ('gender', 'region'):
        rows.append([g] + ['%.3f' % F[g][k][v] for k in ('raw', 'risk_controlled') for v in ('gap', 'p_value')] +
                    ['%.1f%% / %.1f%%' % tuple(100 * F[g]['offer_rate'][x] for x in 'AB')])
    return table(rows, size)


smallest_p = min(F[g][k]['p_value'] for g in ('gender', 'region') for k in ('raw', 'risk_controlled'))
fair_finding = ('No gap is significant at 5%.' if smallest_p >= 0.05 else
                'At least one gap is significant at 5% and needs review before use.')
headline = ('The default lends little. On our holdout it books %d loans where unconstrained value-based lending books '
            '%s. On the 100 test cases it makes offers to %d%% of borrowers, %d are taken, and it therefore scores the '
            'same as declining everyone (%.1f).' %
            (BASE[DEFAULT]['accepted_loans'], format(BASE['value_based']['accepted_loans'], ','),
             round(100 * CASES[DEFAULT]['offer_rate']), CASES[DEFAULT]['accepted_loans'], CASES[DEFAULT]['score']))
late_text = 'was late' if RULE['late_limit'] == 0 else 'was more than %d days late' % RULE['late_limit']
rule_text = ('No new loan while one is open. No offer if any instalment %s. A first repeat '
             'loan is capped at %.2fx the last closed loan, later ones at %.2fx. Within that cap, choose the amount with '
             'the highest P(accept) x [0.05 P(repay) - 0.50 (1 - P(repay))] x amount.' %
             (late_text, RULE['step_first'], RULE['step_repeat']))
selection = ('%d of %d candidate rules made no loss and stayed under 4%% expected loss in all four simulated worlds '
             '(repayment capacity at 100%%, 70%%, 50%% and 35%% of our assumption). We picked by total profit among '
             'those. Selection uses its own random seed and does not read testcases/.' %
             (M['rules_qualified'], M['rules_searched']))
bias = ('Repayment is observed only for loans that were offered and taken. In the simulator, booked loans repay %.1f%% '
        'of the time, while offers the borrower turned down would have repaid %.1f%% of the time. A real log hides the '
        'second number. We do not claim reject inference recovers it.' %
        (100 * S['repaid_rate_booked'], 100 * S['repaid_rate_turned_down']))


def build(name, pages, page_size, font, slides=False):
    styles = {k: CSS[k].clone(k + name) for k in ('Title', 'Heading2', 'BodyText')}
    styles['Heading2'].keepWithNext = 1
    styles['BodyText'].fontSize, styles['BodyText'].leading = font, font * 1.4
    story = []
    for n, (title, blocks) in enumerate(pages):
        story.append(Paragraph(title, styles['Title' if slides or n == 0 else 'Heading2']))
        for b in blocks:
            story += [Paragraph(b, styles['BodyText']) if isinstance(b, str) else b, Spacer(1, font * 0.7)]
        if slides and n < len(pages) - 1:
            story.append(PageBreak())
    SimpleDocTemplate(os.path.join(ROOT, 'report', name), pagesize=page_size, invariant=1, author=TEAM,
                      title='PS-03 The Second Loan', leftMargin=48, rightMargin=48, topMargin=42,
                      bottomMargin=42).build(story)


memo = [
    ('The Second Loan: design memo', ([TEAM] if TEAM else []) + [
        'Question: after a borrower repays a small loan and asks again, what amount and tenure should we offer? '
        'A repaid loan earns 5% and a default loses 50%, so an offer is worth making only if the chance of repayment '
        'is above about 91%.', headline]),
    ('1. Target and features', [
        'Target: the offered loan is repaid in full with no write-off (on Home Credit data, no instalment 90 or more '
        'days late or unpaid). Features: offered amount over last loan, instalment over income, worst and latest '
        'days late, closed loan count, open loan, write-off, months on app, missing income, last loan over income. '
        'Age band and city tier are not used.']),
    ('2. Time split', [
        'Synthetic loan log, July 2023 to December 2025. Train on loans disbursed before July 2024 (%s booked), '
        'calibrate on July to September 2024 (%s), test on loans from October 2025 (%s). Every training and '
        'calibration label had matured (last due date plus 90 days) before the test window. The test window has '
        'a 5%% drop in repayment capacity built in.' %
        tuple(format(T[k], ',') for k in ('n_train', 'n_calibration', 'n')),
        'Test AUC %.3f, Brier %.3f. In the riskiest fifth the model predicts %.0f%% repaid and %.0f%% did. These '
        'describe our generator and say nothing yet about real borrowers.' %
        (T['auc'], T['brier'], 100 * T['calibration'][0][0], 100 * T['calibration'][0][1]),
        calibration(9), home_credit()]),
    ('3. Policy and loss limit', [
        'Expected loss must stay under 4% of the amount lent. Each offer needs modelled P(repay) of at least 0.921, '
        'which holds the limit per loan and so for the portfolio, to the extent the model is right.', rule_text,
        selection]),
    ('4. Policy comparison, synthetic holdout (4,000 borrowers, capacity 100%)', [results(BASE, 9)]),
    ('5. The same holdout with less repayment capacity', [
        'Profit in rupees:', by_world('profit', ',', 9), 'Loss as % of amount lent:',
        by_world('loss_pct_of_lent', '.1f', 9)]),
    ('6. The 100 test cases', [
        results(CASES, 9),
        'These cases were written with rules separate from the training simulator. An earlier version of our policy '
        'had caps chosen while looking at them. The current rule is chosen without reading them, but we had seen them '
        'when we designed the rule family, so treat this table as a regression check and not as independent evidence.']),
    ('7. What looser rules would buy', [
        tradeoff(8.5),
        'Looser rules earn several times more if our capacity assumption is right and lose heavily if it is not. '
        'We cannot tell which without real outcomes, so the default takes the safe side. Allowing no late day at all '
        'also shuts out borrowers for a single old slip; that is the first thing to revisit with data.']),
    ('8. Simulator and selection bias', [
        'Each borrower has a hidden largest repayable amount and smallest acceptable offer. Below the second they '
        'leave; above the first they default. All parameters are assumptions. Tenure is the shorter of the requested months and the last loan\'s length, if '
        'still affordable; its effect on acceptance is not modelled.', bias]),
    ('9. Comparison with public numbers', [anchor]),
    ('10. Explanations', [
        'Three fixed sentences in English and Hindi: the decision, the main reason, and what to do next. No model '
        'writes text at run time. A word list blocks threat and promise wording. A Hindi speaker and a compliance '
        'reviewer still need to read the templates.']),
    ('11. Fairness', [
        'Gender and region are invented for the audit, correlated with low income, and never given to a model. '
        'Gap = mean offer/request of group B minus group A, %s borrowers, permutation p-values.' % format(F['n'], ','),
        fairness(9),
        '%s Changing age band and city tier changed %d offers. Synthetic data can show that the code does not read '
        'these fields, not that outcomes on real borrowers would be fair.' %
        (fair_finding, F['offers_changed_when_age_city_gender_region_changed'])]),
    ('12. Before real use', [
        'Validate the risk model on real repayment data. Run a small, capped step-up experiment so that repayment '
        'above current limits is observed. Model price and how tenure affects acceptance. Review disclosures against the RBI digital lending '
        'directions.']),
]

deck = [
    ('The Second Loan', ([TEAM] if TEAM else []) + [
        'What should a borrower who repaid a small loan be offered next?',
        'Amount, tenure and a plain reason in English and Hindi. Runs offline on CPU.',
        'A repaid loan earns 5%. A default loses 50%. Lending needs more than about 91% confidence.']),
    ('How an offer is decided', [
        '1. Decline write-offs and serious lateness.', '2. ' + rule_text,
        '3. Require P(repay) of at least 0.921 (expected loss under 4%).',
        '4. Explain the decision, the main reason and the next step.']),
    ('Holdout results, our assumed world', [
        results(BASE, 13), 'Value-based lending earns most here. It depends on the simulator being right.']),
    ('Is the risk model calibrated?', ['Out-of-time synthetic test, AUC %.3f.' % T['auc'], calibration(13),
                                       anchor, home_credit()]),
    ('When borrowers can repay less', [
        'Profit in rupees at 100%, 70%, 50% and 35% of assumed capacity:', by_world('profit', ',', 13), selection]),
    ('The price of safety', [
        headline, tradeoff(11),
        'Next step: a small controlled step-up experiment to learn which row is closest to reality.']),
    ('Limits and fairness', [
        'All data is synthetic. The effect of tenure on acceptance is not modelled.', bias, fairness(11), fair_finding]),
]

build('memo.pdf', memo, A4, 10)
build('deck.pdf', deck, (842, 474), 14, slides=True)
