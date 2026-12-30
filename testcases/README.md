# How we built our test cases

`python scripts/generate_testcases.py` writes 100 synthetic borrowers as of 1 December 2026 with seed 20261227.
No real or personal data is used.

| Category | Cases | What it tests |
| --- | --- | --- |
| Clean repeaters | 17 | Room for a step-up |
| Borderline late | 17 | Lateness of 5 to 45 days |
| Thin files | 17 | One closed loan only |
| High request, low capacity | 17 | Requests of 3 to 5 times the last loan |
| Tenure sensitive | 16 | Short tenures that limit what income can carry |
| Noisy histories | 16 | Uneven amounts, mixed lateness, sometimes an open loan |

`repays_up_to` is a random multiple of the last closed loan, limited to 45% of income across the tenure. It is 0 after
lateness of 60 days or more, and often 0 with an open loan. `accepts_from` is a fraction of the request and never
exceeds it. `months_on_app` always covers the oldest loan.

These rules are written separately from the training simulator. They are harsher than it, so they test what happens
when the model is too optimistic. They are not an estimate of real default rates.
