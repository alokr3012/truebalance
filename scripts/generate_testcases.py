#!/usr/bin/env python3
"""Write testcases/borrowers.jsonl: 100 synthetic borrowers as of 2026-12-01.

The truth rules are separate from models/secondloan/simulator.py, so the cases do not replay the model's assumptions.
"""
import datetime as dt
import json
import os
import random

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AS_OF = dt.date(2026, 12, 1)
# category: (count, loans, late days, income, request / last loan, repay / last loan, accept / request)
CATEGORIES = {
    'clean_repeater': (17, (2, 4), (0, 2), (25000, 60000), (1.3, 2.0), (1.6, 2.8), (0.5, 0.85)),
    'borderline_late': (17, (1, 3), (5, 45), (15000, 35000), (1.5, 2.5), (0.5, 1.4), (0.3, 0.7)),
    'thin_file': (17, (1, 1), (0, 6), (10000, 30000), (1.5, 3.0), (0.8, 2.0), (0.35, 0.8)),
    'high_request_low_capacity': (17, (1, 2), (0, 10), (8000, 16000), (3.0, 5.0), (0.7, 1.5), (0.2, 0.55)),
    'tenure_sensitive': (16, (1, 3), (0, 4), (15000, 40000), (1.3, 2.2), (1.2, 2.2), (0.6, 0.95)),
    'noisy_history': (16, (3, 5), (0, 75), (10000, 45000), (1.2, 2.8), (0.0, 2.0), (0.3, 0.75)),
}


def make(rng, category, index):
    _, loans, late, income_range, req, rep, acc = CATEGORIES[category]
    n = rng.randint(*loans)
    income = rng.randrange(income_range[0], income_range[1] + 1, 500)
    amount = rng.randrange(3000, 9001, 500)
    day = dt.date(2026, 9, 1) - dt.timedelta(days=125 * n + rng.randint(0, 90))
    history, worst = [], 0
    for i in range(n):
        days_late = rng.randint(*late)
        if category == 'noisy_history' and rng.random() < 0.5:
            days_late = 0
        worst = max(worst, days_late)
        history.append({'amount': amount, 'tenure_months': 3, 'disbursed_on': day.isoformat(),
                        'closed_on': (day + dt.timedelta(days=90 + min(days_late, 30))).isoformat(),
                        'max_days_late': days_late, 'status': 'closed'})
        day += dt.timedelta(days=125)
        if i < n - 1:
            step = rng.uniform(0.7, 1.6) if category == 'noisy_history' else rng.uniform(1.0, 1.4)
            amount = int(round(amount * step / 500) * 500)
    open_loan = category == 'noisy_history' and rng.random() < 0.3
    if open_loan:
        history.append({'amount': amount, 'tenure_months': 6, 'disbursed_on': '2026-09-15', 'closed_on': None,
                        'max_days_late': rng.choice([0, 9, 35]), 'status': 'active'})
    request = int(round(amount * rng.uniform(*req) / 500) * 500)
    tenure = rng.choice([2, 3]) if category == 'tenure_sensitive' else rng.choice([3, 4, 6, 9])
    capacity = min(amount * rng.uniform(*rep), 0.45 * income * tenure)
    if worst >= 60 or (open_loan and rng.random() < 0.6):
        capacity = 0
    months_since_first = (AS_OF - dt.date.fromisoformat(history[0]['disbursed_on'])).days // 30 + 1
    accepts = max(500, min(request, int(round(request * rng.uniform(*acc) / 500) * 500)))
    return {'case_id': 'T-%03d' % index,
            'profile': {'age_band': rng.choice(['18-24', '25-34', '35-44', '45-54', '55+']), 'city_tier': rng.randint(1, 4),
                        'months_on_app': months_since_first + rng.randint(1, 8), 'declared_income': income},
            'history': history, 'request': {'amount': request, 'tenure_months': tenure},
            'truth': {'repays_up_to': int(capacity // 500 * 500), 'accepts_from': accepts}}


def main():
    rng = random.Random(20261227)
    cases = []
    for category, spec in CATEGORIES.items():
        for _ in range(spec[0]):
            cases.append(make(rng, category, len(cases) + 1))
    bodies = {json.dumps([c['profile'], c['history'], c['request']], sort_keys=True) for c in cases}
    assert len(cases) == len(bodies) == 100 and len({c['case_id'] for c in cases}) == 100
    for c in cases:
        assert 0 < c['truth']['accepts_from'] <= c['request']['amount'] and c['truth']['repays_up_to'] >= 0
        assert any(l['status'] == 'closed' for l in c['history'])
    with open(os.path.join(ROOT, 'testcases', 'borrowers.jsonl'), 'w', encoding='utf-8', newline='\n') as f:
        f.writelines(json.dumps(c) + '\n' for c in cases)
    print('wrote 100 cases')


if __name__ == '__main__':
    main()
