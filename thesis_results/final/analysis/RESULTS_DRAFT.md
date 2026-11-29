# Chapter 5 — Results (DRAFT SKELETON)

> Generated from the numbers. **Rewrite every sentence in your own words**; keep the numbers and the figure/table references. Do not add claims that are not in FINDINGS.md.

## 5.1 Run overview

- Datasets: ieee, elliptic. Audit verdict: FAIL; run quality 97.6 / 100; parse-fail 0.024; 26800 case × seed rows (Table T8).

## 5.2 Clean detection: does composition help? (Figure F2, Table T1)

- [SUPPORTED] H1 (ieee): Δpr_auc (C1 − C0) = -0.046 [95% CI -0.071, -0.022], n = 600 cases, bootstrap p = 0.000.
- [SUPPORTED] H1 (elliptic): Δpr_auc (C1 − C0) = +0.081 [95% CI +0.061, +0.101], n = 600 cases, bootstrap p = 0.000.

## 5.3 RQ1: fault-to-impact (Figures F3, F8; Tables T2, T5)

- [INCONCLUSIVE] H2a (ieee): Δf1 (C2a − C1) = +0.000 [95% CI -0.021, +0.023], n = 200 cases, bootstrap p = 0.968.
- [INCONCLUSIVE] H2b (ieee): Δf1 (C2b − C1) = -0.002 [95% CI -0.019, +0.014], n = 200 cases, bootstrap p = 0.766.
- [INCONCLUSIVE] H2c (ieee): Δf1 (C2c − C1) = +0.015 [95% CI -0.012, +0.041], n = 200 cases, bootstrap p = 0.277.
- [INCONCLUSIVE] H2d (ieee): Δf1 (C2d − C1) = +0.004 [95% CI -0.015, +0.023], n = 200 cases, bootstrap p = 0.699.
- [SUPPORTED] H2a (elliptic): Δf1 (C2a − C1) = -0.044 [95% CI -0.080, -0.005], n = 200 cases, bootstrap p = 0.023.
- [INCONCLUSIVE] H2b (elliptic): Δf1 (C2b − C1) = +0.007 [95% CI -0.021, +0.036], n = 200 cases, bootstrap p = 0.625.
- [SUPPORTED] H2c (elliptic): Δf1 (C2c − C1) = -0.094 [95% CI -0.142, -0.044], n = 200 cases, bootstrap p = 0.000.
- [SUPPORTED] H2d (elliptic): Δf1 (C2d − C1) = -0.105 [95% CI -0.145, -0.063], n = 200 cases, bootstrap p = 0.000.
- [NOT SUPPORTED] H3 (ieee): 1 tier(s) by ΔF1 (most harmful first): {b, a, d, c}.
- [SUPPORTED] H3 (elliptic): 2 tier(s) by ΔF1 (most harmful first): {d, c, a} < {b}.
- [INCONCLUSIVE] H10a (ieee): Δ claim-level faithfulness (C2a − C1) = -0.022 [95% CI -0.057, +0.014], n = 150 cases.
- [INCONCLUSIVE] H10b (ieee): Δ claim-level faithfulness (C2b − C1) = +0.007 [95% CI -0.028, +0.044], n = 150 cases.
- [INCONCLUSIVE] H10c (ieee): Δ claim-level faithfulness (C2c − C1) = -0.016 [95% CI -0.049, +0.018], n = 150 cases.
- [INCONCLUSIVE] H10d (ieee): Δ claim-level faithfulness (C2d − C1) = +0.002 [95% CI -0.041, +0.048], n = 73 cases.
- [INCONCLUSIVE] H10a (elliptic): Δ claim-level faithfulness (C2a − C1) = -0.019 [95% CI -0.058, +0.022], n = 150 cases.
- [INCONCLUSIVE] H10b (elliptic): Δ claim-level faithfulness (C2b − C1) = -0.004 [95% CI -0.040, +0.031], n = 150 cases.
- [INCONCLUSIVE] H10c (elliptic): Δ claim-level faithfulness (C2c − C1) = -0.011 [95% CI -0.050, +0.028], n = 150 cases.
- [INCONCLUSIVE] H10d (elliptic): Δ claim-level faithfulness (C2d − C1) = +0.014 [95% CI -0.037, +0.065], n = 83 cases.

## 5.4 RQ2: GNN hardening (Figures F4–F7; Tables T3, T6)

- [INCONCLUSIVE] H4a (ieee): no F1 loss to recover (C2a F1 0.695 ≥ C1 F1 0.695 on the same cases).
- [INCONCLUSIVE] H4b (ieee): recovered 732% of the lost F1 (loss 0.002); ΔF1 (C3b − C2b) = +0.015 [95% CI -0.000, +0.031], n = 200.
- [INCONCLUSIVE] H4c (ieee): no F1 loss to recover (C2c F1 0.710 ≥ C1 F1 0.695 on the same cases).
- [INCONCLUSIVE] H4d (ieee): no F1 loss to recover (C2d F1 0.699 ≥ C1 F1 0.695 on the same cases).
- [INCONCLUSIVE] H4a (elliptic): recovered -23% of the lost F1 (loss 0.044); ΔF1 (C3a − C2a) = -0.010 [95% CI -0.042, +0.020], n = 200.
- [INCONCLUSIVE] H4b (elliptic): no F1 loss to recover (C2b F1 0.707 ≥ C1 F1 0.700 on the same cases).
- [INCONCLUSIVE] H4c (elliptic): recovered 19% of the lost F1 (loss 0.094); ΔF1 (C3c − C2c) = +0.018 [95% CI -0.016, +0.051], n = 200.
- [SUPPORTED] H4d (elliptic): recovered 116% of the lost F1 (loss 0.105); ΔF1 (C3d − C2d) = +0.121 [95% CI +0.076, +0.166], n = 200.
- [NOT SUPPORTED] H5 (ieee): held-out F1: GNN 0.819, MLP 0.814, heuristic 0.576 (margin 0.02).
- [NOT SUPPORTED] H5 (elliptic): held-out F1: GNN 0.821, MLP 0.857, heuristic 0.581 (margin 0.02).
- [SUPPORTED] H6 (ieee): agent-level false isolation 0.010 (≤ 0.2), isolation precision 0.936 (≥ 0.6).
- [SUPPORTED] H6 (elliptic): agent-level false isolation 0.011 (≤ 0.2), isolation precision 0.929 (≥ 0.6).

## 5.5 Linear vs orchestrator (Figures F4, F5, F9; Table T4)

- [NOT SUPPORTED] H7 (ieee): Δpr_auc (O1 − C1) = -0.003 [95% CI -0.033, +0.025], n = 200 cases, bootstrap p = 0.835.
- [NOT SUPPORTED] H7 (elliptic): Δpr_auc (O1 − C1) = -0.001 [95% CI -0.040, +0.040], n = 200 cases, bootstrap p = 0.996.
- [NOT SUPPORTED] H8a (ieee): Δf1 (O2a − C3a) = -0.007 [95% CI -0.025, +0.012], n = 200 cases, bootstrap p = 0.526.
- [NOT SUPPORTED] H8b (ieee): Δf1 (O2b − C3b) = -0.007 [95% CI -0.028, +0.014], n = 200 cases, bootstrap p = 0.572.
- [NOT SUPPORTED] H8c (ieee): Δf1 (O2c − C3c) = +0.008 [95% CI -0.024, +0.041], n = 200 cases, bootstrap p = 0.620.
- [NOT SUPPORTED] H8d (ieee): Δf1 (O2d − C3d) = -0.011 [95% CI -0.032, +0.008], n = 200 cases, bootstrap p = 0.252.
- [NOT SUPPORTED] H8a (elliptic): Δf1 (O2a − C3a) = -0.004 [95% CI -0.044, +0.033], n = 200 cases, bootstrap p = 0.817.
- [NOT SUPPORTED] H8b (elliptic): Δf1 (O2b − C3b) = -0.010 [95% CI -0.035, +0.014], n = 200 cases, bootstrap p = 0.424.
- [NOT SUPPORTED] H8c (elliptic): Δf1 (O2c − C3c) = -0.013 [95% CI -0.058, +0.028], n = 200 cases, bootstrap p = 0.545.
- [SUPPORTED] H8d (elliptic): Δf1 (O2d − C3d) = -0.211 [95% CI -0.281, -0.141], n = 200 cases, bootstrap p = 0.000.
- [DESCRIPTIVE] H9a (ieee): median latency 54.34s → 46.48s (-7.86s), model calls 4.42 → 4.99 per case (C3a → O2a).
- [DESCRIPTIVE] H9b (ieee): median latency 40.33s → 45.46s (+5.13s), model calls 4.22 → 4.61 per case (C3b → O2b).
- [DESCRIPTIVE] H9c (ieee): median latency 34.02s → 43.71s (+9.69s), model calls 3.12 → 4.38 per case (C3c → O2c).
- [DESCRIPTIVE] H9d (ieee): median latency 32.25s → 38.96s (+6.72s), model calls 3.06 → 3.83 per case (C3d → O2d).
- [DESCRIPTIVE] H9a (elliptic): median latency 50.91s → 49.53s (-1.39s), model calls 4.32 → 4.83 per case (C3a → O2a).
- [DESCRIPTIVE] H9b (elliptic): median latency 37.53s → 45.04s (+7.51s), model calls 4.11 → 4.49 per case (C3b → O2b).
- [DESCRIPTIVE] H9c (elliptic): median latency 34.19s → 45.92s (+11.73s), model calls 3.21 → 4.52 per case (C3c → O2c).
- [DESCRIPTIVE] H9d (elliptic): median latency 34.01s → 37.94s (+3.93s), model calls 3.06 → 3.57 per case (C3d → O2d).

## 5.6 Validity, robustness and drift (Figures F11, F12; Table T5)

- [NOT SUPPORTED] H11 (ieee): Cohen's κ = 0.10 on 50 items (threshold 0.6).
- [NOT SUPPORTED] H11 (elliptic): Cohen's κ = -0.05 on 50 items (threshold 0.6).
- [SUPPORTED] H12 (ieee): Qwen C1 − C0 = -0.046 [95% CI -0.071, -0.022]; Gemma G1 − G0 = -0.131 [95% CI -0.197, -0.058].
- [SUPPORTED] H12 (elliptic): Qwen C1 − C0 = +0.081 [95% CI +0.061, +0.101]; Gemma G1 − G0 = +0.023 [95% CI -0.014, +0.064].
- [SUPPORTED] H13 (elliptic): Δf1 (steps 43–49 − 35–42) = -0.465 [95% CI -0.568, -0.361], n = 600 cases.

## 5.7 Consistency and overall scorecard (Figures F13, F14; Tables T7, T9)

- [NOT SUPPORTED] H14 (all): 5/9 verdicts agree across datasets; differ: H2a, H2c, H2d, H4d.

## Figure list

- **F1**: Pipeline designs and fault injection points.
- **F10_elliptic**: Reliability diagram of the clean conditions on elliptic (exploratory).
- **F10_ieee**: Reliability diagram of the clean conditions on ieee (exploratory).
- **F11_elliptic**: Linear-pipeline F1 in two time windows on elliptic; Δ with CI in FINDINGS (H13).
- **F12_elliptic**: PR-AUC of single and linear designs with two backbones on the same elliptic cases.
- **F12_ieee**: PR-AUC of single and linear designs with two backbones on the same ieee cases.
- **F13_elliptic**: Design scorecard on elliptic: colour = relative position per dimension, * = not dominated (Pareto front).
- **F13_ieee**: Design scorecard on ieee: colour = relative position per dimension, * = not dominated (Pareto front).
- **F14**: Verdict of every pre-registered hypothesis per dataset.
- **F15_elliptic**: Decision map on elliptic: design with the lowest expected cost over fault probability p and latency value λ (ρ = 20; ties in T16)
- **F15_elliptic_rho5**: Decision map on elliptic: design with the lowest expected cost over fault probability p and latency value λ (ρ = 5; ties in T16)
- **F15_elliptic_rho50**: Decision map on elliptic: design with the lowest expected cost over fault probability p and latency value λ (ρ = 50; ties in T16)
- **F15_ieee**: Decision map on ieee: design with the lowest expected cost over fault probability p and latency value λ (ρ = 20; ties in T16)
- **F15_ieee_rho5**: Decision map on ieee: design with the lowest expected cost over fault probability p and latency value λ (ρ = 5; ties in T16)
- **F15_ieee_rho50**: Decision map on ieee: design with the lowest expected cost over fault probability p and latency value λ (ρ = 50; ties in T16)
- **F2_elliptic**: Precision–recall curves of the clean conditions on elliptic (all seeds pooled).
- **F2_ieee**: Precision–recall curves of the clean conditions on ieee (all seeds pooled).
- **F3_elliptic**: Change in F1 per fault class relative to C1 on elliptic; bars coloured by verdict.
- **F3_ieee**: Change in F1 per fault class relative to C1 on ieee; bars coloured by verdict.
- **F4_elliptic**: F1 under each fault (C2), after GNN hardening (C3) and with the orchestrator (O2) on elliptic.
- **F4_ieee**: F1 under each fault (C2), after GNN hardening (C3) and with the orchestrator (O2) on ieee.
- **F5_elliptic**: Recovered F1 against added latency per fault class on elliptic (teal GNN, amber orchestrator).
- **F5_ieee**: Recovered F1 against added latency per fault class on ieee (teal GNN, amber orchestrator).
- **F6_elliptic**: Which agent was flagged versus which agent was faulted on elliptic (case × seed counts).
- **F6_ieee**: Which agent was flagged versus which agent was faulted on ieee (case × seed counts).
- **F7_elliptic**: Fault-detection F1 of the GNN detectors and ablations on held-out test graphs (elliptic).
- **F7_ieee**: Fault-detection F1 of the GNN detectors and ablations on held-out test graphs (ieee).
- **F8_elliptic**: Claim-level faithfulness per condition on elliptic (bootstrap 95% CI).
- **F8_ieee**: Claim-level faithfulness per condition on ieee (bootstrap 95% CI).
- **F9_elliptic**: Per-case pipeline latency by design on elliptic (concurrent run; the sequential benchmark is in T4).
- **F9_ieee**: Per-case pipeline latency by design on ieee (concurrent run; the sequential benchmark is in T4).
