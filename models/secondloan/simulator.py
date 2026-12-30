"""Offline borrower-choice simulator.

A borrower sees an offer and leaves, repays it, or defaults. The parameters are assumptions of
ours, so results only compare policies inside this simulated world. See CALIBRATION below for how
they compare with a public figure. `capacity_scale` shrinks what borrowers can repay, to test how a
policy behaves when that assumption is too generous.

Selection bias: a lender sees repayment only for loans it offered and the borrower accepted.
`repaid` is None otherwise; `hidden_repaid` exists only because this is a simulation.

How tenure changes acceptance is not modelled.
"""
import datetime as dt
import math
import random

from .risk_model import summarise

MARGIN, LOSS = 0.05, 0.50  # payoffs published in the PS-03 rules
# Home Credit reports payment difficulties for 8.07% of applications (application_train TARGET).
# Scaling repayment capacity by FITTED_CAPACITY makes booked loans default at about that rate.
# We ship CALIBRATION = 1.0 (about twice as harsh) because that figure comes from a different
# product. Set CALIBRATION = FITTED_CAPACITY and rerun train.py to use the fitted world instead.
PUBLIC_DEFAULT_RATE = 0.0807
FITTED_CAPACITY = 1.33
CALIBRATION = 1.0
DPD_WINDOW_DAYS = 90       # a loan is "good or bad" only this long after its last due date
DRIFT_FROM, DRIFT = dt.date(2025, 10, 1), 0.95  # mild out-of-time deterioration


def outcome(offer, truth):
    if offer <= 0 or offer < truth['accepts_from']:
        return 'leave'
    return 'repaid' if offer <= truth['repays_up_to'] else 'default'


def payoff(offer, truth):
    return {'leave': 0.0, 'repaid': MARGIN * offer, 'default': -LOSS * offer}[outcome(offer, truth)]


def borrower(rng, day, capacity_scale=1.0):
    """A synthetic borrower and hidden truth. All history predates `day`."""
    z = rng.gauss(0, 1)  # unobserved reliability
    income = round(math.exp(rng.gauss(math.log(23000), 0.4)), -2)
    n = rng.choice([1, 1, 1, 2, 2, 3, 4])
    amount = rng.choice([3000, 4000, 5000, 6000, 8000, 10000])
    start = day - dt.timedelta(days=130 * n + rng.randint(20, 120))
    history = []
    for i in range(n):
        on_time = rng.random() < min(0.95, max(0.1, 0.7 + 0.2 * z))
        late = 0 if on_time else int(rng.expovariate(1 / (9 * math.exp(-0.5 * z)))) + 1
        out = start + dt.timedelta(days=130 * i)
        history.append({'amount': amount, 'tenure_months': 3, 'disbursed_on': out.isoformat(),
                        'closed_on': (out + dt.timedelta(days=90)).isoformat(),
                        'max_days_late': min(late, 120), 'status': 'closed'})
        if i < n - 1:
            amount = int(round(amount * rng.uniform(1.0, 1.7), -2))
    if rng.random() < 0.08:
        history.append({'amount': amount, 'tenure_months': 6,
                        'disbursed_on': (day - dt.timedelta(days=60)).isoformat(), 'closed_on': None,
                        'max_days_late': rng.choice([0, 0, 3, 20]), 'status': 'active'})
    if n > 1 and z < -1 and rng.random() < 0.2:
        history[0].update(status='written_off', closed_on=None, max_days_late=120)
    request = int(round(amount * rng.uniform(1.1, 3.0), -3)) or 3000
    on_app = (day - start).days // 30 + rng.randint(0, 6)
    b = {'profile': {'age_band': rng.choice(['18-24', '25-34', '35-44', '45-54', '55+']),
                     'city_tier': rng.randint(1, 4), 'months_on_app': on_app, 'declared_income': int(income)},
         'history': history, 'request': {'amount': request, 'tenure_months': rng.choice([3, 4, 6, 9])}}
    s = summarise(b)
    multiple = math.exp(1.15 + 0.38 * z - 0.12 * math.log1p(s['max_late']) - 0.45 * s['has_active']
                        - 1.2 * s['has_writeoff'] + 0.05 * n + rng.gauss(0, 0.22))
    capacity = min(amount * multiple, income * b['request']['tenure_months'] * 0.8 * math.exp(rng.gauss(0, 0.2)))
    if s['has_writeoff'] and rng.random() < 0.6:
        capacity = 0
    accepts = max(500, int(round(request * min(1.0, rng.betavariate(4, 3)), -2)))
    truth = {'repays_up_to': int(round(capacity * CALIBRATION * capacity_scale, -2)), 'accepts_from': min(accepts, request)}
    return b, truth


def logged_history(n=36000, seed=7, capacity_scale=1.0):
    """Loans offered by an exploratory step-up rule between July 2023 and December 2025."""
    rng, rows = random.Random(seed), []
    first, last = dt.date(2023, 7, 1), dt.date(2025, 12, 31)
    for _ in range(n):
        day = first + dt.timedelta(days=rng.randint(0, (last - first).days))
        b, truth = borrower(rng, day, capacity_scale)
        s = summarise(b)
        offer = min(s['request'], round(s['last'] * rng.uniform(0.8, 2.5), -2))
        if day >= DRIFT_FROM:
            truth['repays_up_to'] *= DRIFT
        result = outcome(offer, truth)
        matured = day + dt.timedelta(days=30 * s['tenure'] + DPD_WINDOW_DAYS)
        rows.append({'day': day.isoformat(), 'matured': matured.isoformat(), 's': s, 'offer': offer,
                     'accepted': result != 'leave',
                     'repaid': None if result == 'leave' else result == 'repaid',
                     'hidden_repaid': offer <= truth['repays_up_to']})
    return rows


def population(n=4000, seed=991, capacity_scale=1.0):
    rng = random.Random(seed)
    return [borrower(rng, dt.date(2026, 12, 1), capacity_scale) for _ in range(n)]


def evaluate(cases, offers):
    """Published PS-03 score and portfolio figures for one offer per case."""
    profit = lent = lost = ladder = oracle = 0.0
    accepted = offered = 0
    for (b, truth), offer in zip(cases, offers):
        s = summarise(b)
        profit += payoff(offer, truth)
        ladder += payoff(min(s['request'], 2 * s['last']), truth)
        if truth['repays_up_to'] >= truth['accepts_from']:
            oracle += MARGIN * truth['repays_up_to']
        offered += offer > 0
        result = outcome(offer, truth)
        if result != 'leave':
            accepted += 1
            lent += offer
            lost += LOSS * offer if result == 'default' else 0.0

    def score(p):
        if oracle <= ladder:
            return 100.0 if p >= ladder else 0.0
        return 100 * min(1.0, max(0.0, (p - ladder) / (oracle - ladder)))

    return {'offer_rate': offered / len(cases), 'accepted_loans': accepted, 'amount_lent': round(lent),
            'loss_pct_of_lent': 100 * lost / lent if lent else 0.0, 'profit': round(profit),
            'score': score(profit), 'decline_all_score': score(0.0)}
