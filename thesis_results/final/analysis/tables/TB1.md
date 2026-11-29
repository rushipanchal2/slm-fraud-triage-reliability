**TB1.** GNN reproducibility: fault-detector quality over retrains with different seeds (no tuning; same validation/test graphs; thesis checkpoints unchanged; appendix; robustness B1).

| dataset | detector | metric | n retrains | mean | SD | min | max | thesis run (seed 0) |
|---|---|---|---|---|---|---|---|---|
| elliptic | gcn | false isolation (agent) | 5 | 0.066 | 0.036 | 0.037 | 0.121 | 0.037 |
| elliptic | gcn | leave-one-fault-out F1 (mean) | 5 | 0.077 | 0.020 | 0.051 | 0.104 | 0.095 |
| elliptic | gcn | test F1 | 5 | 0.639 | 0.020 | 0.620 | 0.672 | 0.674 |
| elliptic | heuristic | false isolation (agent) | 5 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| elliptic | heuristic | test F1 | 5 | 0.581 | 0.000 | 0.581 | 0.581 | 0.581 |
| elliptic | mlp | false isolation (agent) | 5 | 0.021 | 0.005 | 0.013 | 0.025 | 0.036 |
| elliptic | mlp | test F1 | 5 | 0.872 | 0.003 | 0.867 | 0.874 | 0.857 |
| elliptic | sage | false isolation (agent) | 5 | 0.010 | 0.013 | 0.000 | 0.032 | 0.011 |
| elliptic | sage | leave-one-fault-out F1 (mean) | 5 | 0.224 | 0.029 | 0.185 | 0.266 | 0.196 |
| elliptic | sage | test F1 | 5 | 0.816 | 0.023 | 0.779 | 0.841 | 0.821 |
| ieee | gcn | false isolation (agent) | 5 | 0.061 | 0.031 | 0.036 | 0.106 | 0.073 |
| ieee | gcn | leave-one-fault-out F1 (mean) | 5 | 0.164 | 0.069 | 0.040 | 0.203 | 0.121 |
| ieee | gcn | test F1 | 5 | 0.607 | 0.022 | 0.588 | 0.642 | 0.604 |
| ieee | heuristic | false isolation (agent) | 5 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| ieee | heuristic | test F1 | 5 | 0.576 | 0.000 | 0.576 | 0.576 | 0.576 |
| ieee | mlp | false isolation (agent) | 5 | 0.023 | 0.004 | 0.018 | 0.030 | 0.009 |
| ieee | mlp | test F1 | 5 | 0.812 | 0.018 | 0.785 | 0.833 | 0.814 |
| ieee | sage | false isolation (agent) | 5 | 0.022 | 0.013 | 0.001 | 0.034 | 0.010 |
| ieee | sage | leave-one-fault-out F1 (mean) | 5 | 0.269 | 0.006 | 0.262 | 0.275 | 0.272 |
| ieee | sage | test F1 | 5 | 0.782 | 0.018 | 0.764 | 0.807 | 0.819 |
