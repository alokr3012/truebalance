"""Calibrated repayment-risk and acceptance models (standard library only).

Target: repaid = 1 if a loan of the offered amount is paid back in full with no write-off.
On Home Credit data: no instalment 90+ days late or left unpaid. Only booked loans have a label.

Only the facts returned by summarise() reach the models. It never reads age_band, city_tier,
gender, region, religion, caste or the test-case `truth` block.
"""
import json
import math

RISK_FEATURES = ['bias', 'log_multiple', 'burden', 'log_max_late', 'log_last_late', 'n_closed',
                 'has_active', 'has_writeoff', 'years_on_app', 'income_missing', 'log_last_to_income']
ACCEPT_FEATURES = ['bias', 'share_of_request', 'share_squared']


MAX_RUPEES = 10_000_000  # larger values are input errors; clamping keeps the amount search bounded


def rupees(value):
    return min(num(value), MAX_RUPEES)


def num(value, default=0.0):
    """Finite non-negative float, or default."""
    try:
        x = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return x if math.isfinite(x) and x >= 0 else default


def summarise(b):
    """Reduce a borrower record to the facts the models and rules may use. Never reads `truth`."""
    b = b if isinstance(b, dict) else {}
    profile = b.get('profile') if isinstance(b.get('profile'), dict) else {}
    request = b.get('request') if isinstance(b.get('request'), dict) else {}
    raw = b.get('history') if isinstance(b.get('history'), list) else []
    loans = [l for l in raw if isinstance(l, dict)]
    closed = sorted((l for l in loans if l.get('status') == 'closed' and rupees(l.get('amount')) > 0),
                    key=lambda l: (str(l.get('disbursed_on')), rupees(l.get('amount'))))
    active = [l for l in loans if l.get('status') == 'active']
    return {
        'income': rupees(profile.get('declared_income')),
        'months': num(profile.get('months_on_app')),
        'request': rupees(request.get('amount')),
        'tenure': int(min(max(num(request.get('tenure_months'), 3), 1), 24)),
        'n_closed': len(closed),
        'last': rupees(closed[-1].get('amount')) if closed else 0.0,
        'largest': max((rupees(l.get('amount')) for l in closed), default=0.0),
        'last_tenure': int(min(num(closed[-1].get('tenure_months')), 24)) if closed else 0,
        'last_late': num(closed[-1].get('max_days_late'), 90) if closed else 0.0,
        'max_late': max((num(l.get('max_days_late'), 90) for l in loans), default=0.0),
        'active_late': max((num(l.get('max_days_late'), 90) for l in active), default=0.0),
        'has_active': bool(active),
        'has_writeoff': any(l.get('status') == 'written_off' for l in loans),
    }


def risk_vector(s, amount):
    last = max(s['last'], 1.0)
    income = s['income']
    burden = min(amount / s['tenure'] / income, 2.0) if income > 0 else 0.0
    return [1.0, math.log(max(amount, 1.0) / last), burden, math.log1p(s['max_late']),
            math.log1p(s['last_late']), min(s['n_closed'], 5), float(s['has_active']),
            float(s['has_writeoff']), min(s['months'], 36) / 12.0, float(income <= 0),
            math.log(last / income) if income > 0 else 0.0]


def accept_vector(s, amount):
    share = min(amount / s['request'], 1.0) if s['request'] > 0 else 0.0
    return [1.0, share, share * share]


def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-max(min(z, 35.0), -35.0)))


def dot(w, x):
    return math.fsum(a * b for a, b in zip(w, x))  # same result on every Python version


def solve(a, b):
    """Gaussian elimination with partial pivoting."""
    n = len(b)
    m = [row[:] + [v] for row, v in zip(a, b)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(m[r][c]))
        m[c], m[p] = m[p], m[c]
        for r in range(c + 1, n):
            f = m[r][c] / m[c][c]
            for k in range(c, n + 1):
                m[r][k] -= f * m[c][k]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (m[r][n] - math.fsum(m[r][k] * x[k] for k in range(r + 1, n))) / m[r][r]
    return x


def fit_logistic(X, y, l2=1.0, iterations=12):
    """Newton's method with an L2 penalty. No randomness."""
    d = len(X[0])
    w = [0.0] * d
    for _ in range(iterations):
        g = [l2 * v for v in w]
        h = [[l2 if i == j else 0.0 for j in range(d)] for i in range(d)]
        for x, t in zip(X, y):
            p = sigmoid(dot(w, x))
            e, v = p - t, p * (1 - p)
            for i in range(d):
                if x[i]:
                    g[i] += e * x[i]
                    vi = v * x[i]
                    for j in range(i, d):
                        h[i][j] += vi * x[j]
        for i in range(d):
            for j in range(i):
                h[i][j] = h[j][i]
        w = [a - s for a, s in zip(w, solve(h, g))]
    return w


class Model:
    def __init__(self, data):
        self.data = data

    @classmethod
    def load(cls, path):
        with open(path, encoding='utf-8') as f:
            return cls(json.load(f))

    def p_repay(self, s, amount):
        a, c = self.data['platt']
        return sigmoid(a * dot(self.data['risk'], risk_vector(s, amount)) + c)

    def p_accept(self, s, amount):
        return sigmoid(dot(self.data['accept'], accept_vector(s, amount)))
