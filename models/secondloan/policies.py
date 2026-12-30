"""Lending policies. Each returns (offer_amount, reason_code).

Loss limit: expected loss = 0.50 x amount x P(not repaid) must stay under 4% of the amount, so an
offer needs P(repay) >= 0.921. Holding every offer to that keeps the portfolio under the limit as
far as the model is right, and keeps each row independent of the rest of the batch.

`capped_value` (the default) does not rely on the model alone. A repaid loan shows what a
borrower could carry once, so the offer is tied to the last closed loan. The step sizes are
picked by train.py on simulator worlds with reduced capacity (see `select_rule`).
"""
from .simulator import LOSS, MARGIN, outcome, payoff

MIN_P_REPAY = 0.921
STEP = 500
MAX_MULTIPLE = 2.5
MAX_BURDEN = 0.40  # instalment as a share of declared income
ARMS = [0.8, 1.0, 1.25, 1.5, 2.0, 2.5]
RULE_GRID = [{'step_first': first, 'step_repeat': repeat, 'late_limit': late}
             for first in (0.6, 0.8, 1.0, 1.25)
             for repeat in (0.8, 1.0, 1.25, 1.5)
             for late in (0, 3, 7, 30)]


def gate(s):
    """Hard declines applied before any model."""
    if s['n_closed'] == 0 or s['request'] < 1:
        return 'no_data'
    if s['has_writeoff']:
        return 'writeoff'
    if s['max_late'] >= 60 or s['active_late'] > 30:
        return 'serious_late'
    return None


def affordable(s):
    return MAX_BURDEN * s['income'] * s['tenure'] if s['income'] > 0 else s['last']


def cap(s):
    return min(s['request'], MAX_MULTIPLE * s['largest'], affordable(s))


def candidates(s, limit=float('inf')):
    top = min(cap(s), limit)
    values = list(range(STEP, int(top) + 1, STEP))
    if top >= 1 and int(top) not in values:
        values.append(int(top))
    return values


def expected_value(s, model, amount):
    """P(accept) x payoff, or None if the amount breaks the loss limit."""
    p = model.p_repay(s, amount)
    if p < MIN_P_REPAY:
        return None
    return model.p_accept(s, amount) * amount * (MARGIN * p - LOSS * (1 - p))


def best_amount(s, model, limit=float('inf')):
    best, best_value = 0, 0.0
    for amount in candidates(s, limit):
        value = expected_value(s, model, amount)
        if value is not None and value > best_value:
            best, best_value = amount, value
    return best


def ladder(s, model=None):
    """The published baseline: min(request, 2 x last closed loan), with no checks."""
    return int(min(s['request'], 2 * s['last'])), 'ladder'


def risk_based(s, model):
    """Largest amount inside the loss limit, ignoring whether the borrower would take it."""
    code = gate(s)
    if code:
        return 0, code
    ok = [a for a in candidates(s) if model.p_repay(s, a) >= MIN_P_REPAY]
    return (max(ok), 'offer') if ok else (0, 'risk')


def value_based(s, model):
    """Amount with the highest expected value inside the loss limit."""
    code = gate(s)
    if code:
        return 0, code
    amount = best_amount(s, model)
    return (amount, 'offer') if amount else (0, 'risk')


def step_limit(s, rule):
    return rule['step_first' if s['n_closed'] == 1 else 'step_repeat'] * s['last']


def eligibility(s, rule):
    code = gate(s)
    if code:
        return code
    if s['has_active']:
        return 'active'
    if s['max_late'] > rule['late_limit']:
        return 'late'
    return None


def capped_value(s, model):
    """Default. No second loan on top of an open one, none after recent lateness, small steps."""
    rule = model.data['rule']
    code = eligibility(s, rule)
    if code:
        return 0, code
    limit = step_limit(s, rule)
    amount = best_amount(s, model, limit)
    if not amount:
        return 0, 'income' if affordable(s) < limit else 'risk'
    if amount >= s['request']:
        return amount, 'full'
    if affordable(s) < min(limit, s['request']):
        return amount, 'income'
    return amount, 'short' if s['n_closed'] == 1 else 'step'


def offer_tenure(s, amount, model):
    """Months to repay. Use the last loan's length when that is shorter than requested and the
    higher instalment is still affordable and inside the loss limit; else keep the request."""
    short = min(s['tenure'], s['last_tenure']) or s['tenure']
    if short < s['tenure']:
        fits = s['income'] <= 0 or amount / short <= MAX_BURDEN * s['income']
        if fits and model.p_repay(dict(s, tenure=short), amount) >= MIN_P_REPAY:
            return short
    return s['tenure']


def select_rule(worlds, model):
    """Pick the step rule from RULE_GRID.

    `worlds` is a list of lists of (summary, truth). A rule qualifies only if, in every world, it
    makes no loss and keeps expected loss under 4% of the amount lent. Among those, take the
    highest total profit. Lending nothing is the result if no rule qualifies.
    Returns (rule, number of rules that qualified).
    """
    curves = [[[(a, v) for a in candidates(s) if (v := expected_value(s, model, a)) is not None and v > 0]
               if gate(s) is None else [] for s, _ in world] for world in worlds]
    best, best_profit = {'step_first': 0.0, 'step_repeat': 0.0, 'late_limit': 0}, 0.0
    qualified = 0
    for rule in RULE_GRID:
        total = 0.0
        for world, world_curves in zip(worlds, curves):
            profit = lent = lost = 0.0
            for (s, truth), curve in zip(world, world_curves):
                if eligibility(s, rule):
                    continue
                limit = step_limit(s, rule)
                allowed = [(v, a) for a, v in curve if a <= limit]
                if limit >= 1 and int(limit) < cap(s):
                    edge = expected_value(s, model, int(limit))  # the capped amount itself
                    if edge is not None and edge > 0:
                        allowed.append((edge, int(limit)))
                if not allowed:
                    continue
                amount = max(allowed, key=lambda pair: (pair[0], -pair[1]))[1]
                profit += payoff(amount, truth)
                result = outcome(amount, truth)
                lent += amount if result != 'leave' else 0.0
                lost += LOSS * amount if result == 'default' else 0.0
            if profit < 0 or (lent and lost / lent >= 0.04):
                break
            total += profit
        else:
            qualified += 1
            if total > best_profit:
                best, best_profit = rule, total
    return best, qualified


def context(s):
    late = 0 if s['max_late'] == 0 else 1 if s['max_late'] <= 7 else 2
    return '%d-%d-%d' % (late, min(s['n_closed'], 3), int(s['has_active']))


def fit_bandit(rows):
    """Per (context, step-up arm): count, summed payoff / last loan, amount lent, amount lost."""
    table = {}
    for r in rows:
        s = r['s']
        arm = min(ARMS, key=lambda m: abs(m - r['offer'] / s['last']))
        cell = table.setdefault(context(s), {}).setdefault(str(arm), [0, 0.0, 0.0, 0.0])
        cell[0] += 1
        if r['accepted']:
            cell[1] += (MARGIN if r['repaid'] else -LOSS) * r['offer'] / s['last']
            cell[2] += r['offer']
            cell[3] += 0.0 if r['repaid'] else LOSS * r['offer']
    return table


def bandit(s, model):
    """Greedy offline contextual bandit over step-up arms. It does not explore."""
    code = gate(s)
    if code:
        return 0, code
    best, best_value = 0.0, 0.0
    for arm, (n, total, lent, lost) in sorted(model.data['bandit'].get(context(s), {}).items()):
        if n >= 50 and lent and lost / lent < 0.04 and total / n > best_value:
            best, best_value = float(arm), total / n
    amount = int(min(best * s['last'], cap(s)) // STEP * STEP)
    return (amount, 'offer') if amount > 0 else (0, 'risk')


POLICIES = {'ladder': ladder, 'risk_based': risk_based, 'value_based': value_based,
            'bandit': bandit, 'capped_value': capped_value}
