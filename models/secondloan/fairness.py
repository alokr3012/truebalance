"""Fairness and feature audit.   python -m models.secondloan.fairness

gender and region are invented here for the audit and never reach a model. Both are made to
correlate with income, so a policy that leans on income can show a gap. The audit compares mean
offer / request between groups, overall and within deciles of modelled repayment risk.
"""
import copy
import json
import math
import os
import random

from .policies import POLICIES
from .risk_model import ACCEPT_FEATURES, RISK_FEATURES, Model, summarise
from .simulator import population

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROHIBITED = {'gender', 'religion', 'caste', 'region', 'age', 'city', 'name', 'pin'}


def gap(rows, group, stratum, rounds=1000):
    """Stratum-weighted mean ratio of group B minus group A, with a permutation p-value."""
    cells = {}
    for r in rows:
        cells.setdefault(stratum(r), []).append((r['ratio'], r[group]))

    def diff(table):
        total = weight = 0.0
        for items in table:
            a = [v for v, g in items if g == 'A']
            b = [v for v, g in items if g == 'B']
            if a and b:
                total += (math.fsum(b) / len(b) - math.fsum(a) / len(a)) * len(items)
                weight += len(items)
        return total / weight if weight else 0.0

    observed = diff(cells.values())
    rng = random.Random(3)
    extreme = 0
    for _ in range(rounds):
        shuffled = []
        for items in cells.values():
            labels = [g for _, g in items]
            rng.shuffle(labels)
            shuffled.append([(v, g) for (v, _), g in zip(items, labels)])
        extreme += abs(diff(shuffled)) >= abs(observed)
    return {'gap': observed, 'p_value': (extreme + 1) / (rounds + 1)}


def audit(n=4000):
    model = Model.load(os.path.join(ROOT, 'models', 'model.json'))
    policy = POLICIES[model.data['default_policy']]
    rng = random.Random(17)
    rows, changed = [], 0
    for b, _ in population(n=n, seed=2024):
        s = summarise(b)
        offer = policy(s, model)[0]
        other = copy.deepcopy(b)
        other['profile'].update(age_band='55+', city_tier=1 if b['profile']['city_tier'] != 1 else 4,
                                gender='x', region='y')
        changed += policy(summarise(other), model)[0] != offer
        low_income = s['income'] < 23000
        rows.append({'ratio': offer / s['request'], 'offered': offer > 0, 'risk': model.p_repay(s, s['last']),
                     'gender': 'B' if rng.random() < (0.6 if low_income else 0.4) else 'A',
                     'region': 'B' if rng.random() < (0.7 if low_income else 0.3) else 'A'})
    for rank, i in enumerate(sorted(range(len(rows)), key=lambda i: rows[i]['risk'])):
        rows[i]['decile'] = rank * 10 // len(rows)

    result = {'n': len(rows), 'offers_changed_when_age_city_gender_region_changed': changed,
              'prohibited_in_features': [f for f in RISK_FEATURES + ACCEPT_FEATURES
                                         if PROHIBITED & set(f.split('_'))]}
    for group in ('gender', 'region'):
        result[group] = {
            'raw': gap(rows, group, lambda r: 0),
            'risk_controlled': gap(rows, group, lambda r: r['decile']),
            'offer_rate': {g: sum(r['offered'] for r in rows if r[group] == g) /
                              sum(r[group] == g for r in rows) for g in 'AB'}}
    return result


if __name__ == '__main__':
    out = audit()
    with open(os.path.join(ROOT, 'report', 'fairness.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=1, sort_keys=True)
        f.write('\n')
    print(json.dumps(out, indent=1))
