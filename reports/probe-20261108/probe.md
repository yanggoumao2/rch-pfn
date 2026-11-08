# Answerability probe (proprioception only)

Episodes after the sanity gate: 187, success rate 0.55, seeded 49.

| target | n | metric | prefix (0-4.5 s) | history (0-9.0 s) |
|---|---:|---|---|---|
| success | 187 | auc | 0.581 ± 0.021 | 0.975 ± 0.005 |
| success | 187 | acc | 0.597 ± 0.011 | 0.915 ± 0.009 |
| success | 187 | base rate | 0.551 | |
| log_slip | 187 | r2 | -0.030 ± 0.032 | 0.792 ± 0.019 |
| u_sign (|u| >= 0.1 mm, no tilt) | 60 | auc | 0.705 ± 0.024 | 0.970 ± 0.009 |
| u_sign (|u| >= 0.1 mm, no tilt) | 60 | acc | 0.642 ± 0.024 | 0.894 ± 0.030 |
| u_sign (|u| >= 0.1 mm, no tilt) | 60 | base rate | 0.700 | |
| friction_scale (zero offset) | 45 | r2 | 0.966 ± 0.011 | 0.475 ± 2.124 |
