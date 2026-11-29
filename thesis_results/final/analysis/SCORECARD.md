# Scorecard

Dimensions with 95% bootstrap CIs; ranks share a number when CIs overlap the tier leader; **Pareto front** = no other design is at least as good on every dimension and better on one. The composite is an equal-weight min-max sensitivity check, **not** the headline.

## ieee

| design | detection | robustness | recovery | faithfulness | latency (s) | calls/case | composite (sens.) |
|---|---|---|---|---|---|---|---|
| Single * | 0.771 [0.728, 0.813] (#1) | — | — | 0.914 [0.887, 0.938] (#1) | 2.246 | 1.00 | 100.0 |
| Linear | 0.725 [0.672, 0.775] (#1) | 1.006 [0.983, 1.028] (#1) | — | 0.836 [0.823, 0.850] (#2) | 4.976 | 2.96 | 36.0 |
| Linear+GNN | 0.725 [0.674, 0.773] (#1) | 1.005 [0.986, 1.026] (#1) | — | 0.833 [0.821, 0.845] (#2) | 5.235 | 3.40 | 32.7 |
| Orchestrator | 0.723 [0.640, 0.806] (#1) | 0.980 [0.957, 1.002] (#1) | — | 0.841 [0.828, 0.853] (#2) | 6.534 | 4.40 | 2.5 |

`*` = Pareto front.

## elliptic

| design | detection | robustness | recovery | faithfulness | latency (s) | calls/case | composite (sens.) |
|---|---|---|---|---|---|---|---|
| Single * | 0.547 [0.504, 0.593] (#1) | — | — | 0.864 [0.833, 0.892] (#1) | 2.264 | 1.00 | 66.7 |
| Linear * | 0.628 [0.583, 0.676] (#1) | 0.916 [0.881, 0.954] (#1) | — | 0.781 [0.768, 0.796] (#2) | 5.467 | 2.95 | 41.5 |
| Linear+GNN * | 0.628 [0.584, 0.675] (#1) | 0.961 [0.931, 0.994] (#1) | 0.372 [-0.203, 0.730] (#1) | 0.782 [0.770, 0.795] (#2) | 5.663 | 3.39 | 67.7 |
| Orchestrator * | 0.637 [0.551, 0.721] (#1) | 0.902 [0.864, 0.941] (#1) | -0.362 [-1.492, 0.080] (#1) | 0.763 [0.749, 0.778] (#2) | 7.121 | 4.30 | 20.0 |

`*` = Pareto front.

## Run quality

| audit_verdict | condition_runs_expected | missing_runs | coverage | parse_fail_rate | abstention_rate | test_tuned_thresholds | n_rows | quality_score | formula | audit_note |
|---|---|---|---|---|---|---|---|---|---|---|
| FAIL | 52 | 0 | 1.000 | 0.024 | 0.000 | 0 | 26800 | 97.600 | 100 x coverage x (1 - parse_fail) x (1 - abstention) x [no test-tuned thresholds] | FAIL only on class (a) parse-fail: treated as a fault effect (decision log 6 Oct, post hoc); sensitivity without parse-fail rows in T18 |
