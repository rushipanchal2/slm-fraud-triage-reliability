# Findings: pre-registered hypotheses

Rules: `configs/hypotheses.yaml` (committed before results). ✅ SUPPORTED 13, ❌ NOT SUPPORTED 15, ⚪ INCONCLUSIVE 20, ℹ️ DESCRIPTIVE 8

## Clean detection: single vs composed

- ✅ **H1** · ieee · **SUPPORTED**: Does composing agents (linear pipeline) change detection compared with a single SLM? Δpr_auc (C1 − C0) = -0.046 [95% CI -0.071, -0.022], n = 600 cases, bootstrap p = 0.000. _Evidence: F2 / T1._
- ✅ **H1** · elliptic · **SUPPORTED**: Does composing agents (linear pipeline) change detection compared with a single SLM? Δpr_auc (C1 − C0) = +0.081 [95% CI +0.061, +0.101], n = 600 cases, bootstrap p = 0.000. _Evidence: F2 / T1._

## RQ1: which faults hurt most

- ⚪ **H2a** · ieee · **INCONCLUSIVE**: Does fault class a degrade the linear pipeline's F1? Δf1 (C2a − C1) = +0.000 [95% CI -0.021, +0.023], n = 200 cases, bootstrap p = 0.968. (Holm p = 1.000) _Evidence: F3 / T2._
- ⚪ **H2b** · ieee · **INCONCLUSIVE**: Does fault class b degrade the linear pipeline's F1? Δf1 (C2b − C1) = -0.002 [95% CI -0.019, +0.014], n = 200 cases, bootstrap p = 0.766. (Holm p = 1.000) _Evidence: F3 / T2._
- ⚪ **H2c** · ieee · **INCONCLUSIVE**: Does fault class c degrade the linear pipeline's F1? Δf1 (C2c − C1) = +0.015 [95% CI -0.012, +0.041], n = 200 cases, bootstrap p = 0.277. (Holm p = 1.000) _Evidence: F3 / T2._
- ⚪ **H2d** · ieee · **INCONCLUSIVE**: Does fault class d degrade the linear pipeline's F1? Δf1 (C2d − C1) = +0.004 [95% CI -0.015, +0.023], n = 200 cases, bootstrap p = 0.699. (Holm p = 1.000) _Evidence: F3 / T2._
- ✅ **H2a** · elliptic · **SUPPORTED**: Does fault class a degrade the linear pipeline's F1? Δf1 (C2a − C1) = -0.044 [95% CI -0.080, -0.005], n = 200 cases, bootstrap p = 0.023. (Holm p = 0.046) _Evidence: F3 / T2._
- ⚪ **H2b** · elliptic · **INCONCLUSIVE**: Does fault class b degrade the linear pipeline's F1? Δf1 (C2b − C1) = +0.007 [95% CI -0.021, +0.036], n = 200 cases, bootstrap p = 0.625. (Holm p = 0.625) _Evidence: F3 / T2._
- ✅ **H2c** · elliptic · **SUPPORTED**: Does fault class c degrade the linear pipeline's F1? Δf1 (C2c − C1) = -0.094 [95% CI -0.142, -0.044], n = 200 cases, bootstrap p = 0.000. (Holm p = 0.000) _Evidence: F3 / T2._
- ✅ **H2d** · elliptic · **SUPPORTED**: Does fault class d degrade the linear pipeline's F1? Δf1 (C2d − C1) = -0.105 [95% CI -0.145, -0.063], n = 200 cases, bootstrap p = 0.000. (Holm p = 0.000) _Evidence: F3 / T2._
- ❌ **H3** · ieee · **NOT SUPPORTED**: Are the fault classes distinguishable in impact (at least two tiers)? 1 tier(s) by ΔF1 (most harmful first): {b, a, d, c}. _Evidence: F3 / T2._
- ✅ **H3** · elliptic · **SUPPORTED**: Are the fault classes distinguishable in impact (at least two tiers)? 2 tier(s) by ΔF1 (most harmful first): {d, c, a} < {b}. _Evidence: F3 / T2._
- ⚪ **H10a** · ieee · **INCONCLUSIVE**: Does fault class a reduce claim-level faithfulness of the rationale? Δ claim-level faithfulness (C2a − C1) = -0.022 [95% CI -0.057, +0.014], n = 150 cases. (Holm p = 0.872) _Evidence: F8 / T5._
- ⚪ **H10b** · ieee · **INCONCLUSIVE**: Does fault class b reduce claim-level faithfulness of the rationale? Δ claim-level faithfulness (C2b − C1) = +0.007 [95% CI -0.028, +0.044], n = 150 cases. (Holm p = 1.000) _Evidence: F8 / T5._
- ⚪ **H10c** · ieee · **INCONCLUSIVE**: Does fault class c reduce claim-level faithfulness of the rationale? Δ claim-level faithfulness (C2c − C1) = -0.016 [95% CI -0.049, +0.018], n = 150 cases. (Holm p = 1.000) _Evidence: F8 / T5._
- ⚪ **H10d** · ieee · **INCONCLUSIVE**: Does fault class d reduce claim-level faithfulness of the rationale? Δ claim-level faithfulness (C2d − C1) = +0.002 [95% CI -0.041, +0.048], n = 73 cases. (Holm p = 1.000) _Evidence: F8 / T5._
- ⚪ **H10a** · elliptic · **INCONCLUSIVE**: Does fault class a reduce claim-level faithfulness of the rationale? Δ claim-level faithfulness (C2a − C1) = -0.019 [95% CI -0.058, +0.022], n = 150 cases. (Holm p = 1.000) _Evidence: F8 / T5._
- ⚪ **H10b** · elliptic · **INCONCLUSIVE**: Does fault class b reduce claim-level faithfulness of the rationale? Δ claim-level faithfulness (C2b − C1) = -0.004 [95% CI -0.040, +0.031], n = 150 cases. (Holm p = 1.000) _Evidence: F8 / T5._
- ⚪ **H10c** · elliptic · **INCONCLUSIVE**: Does fault class c reduce claim-level faithfulness of the rationale? Δ claim-level faithfulness (C2c − C1) = -0.011 [95% CI -0.050, +0.028], n = 150 cases. (Holm p = 1.000) _Evidence: F8 / T5._
- ⚪ **H10d** · elliptic · **INCONCLUSIVE**: Does fault class d reduce claim-level faithfulness of the rationale? Δ claim-level faithfulness (C2d − C1) = +0.014 [95% CI -0.037, +0.065], n = 83 cases. (Holm p = 1.000) _Evidence: F8 / T5._

## RQ2: does GNN hardening recover

- ⚪ **H4a** · ieee · **INCONCLUSIVE**: Does GNN hardening meaningfully recover the F1 lost to fault class a? no F1 loss to recover (C2a F1 0.695 ≥ C1 F1 0.695 on the same cases). (Holm p = 1.000) _Evidence: F4, F5 / T3._
- ⚪ **H4b** · ieee · **INCONCLUSIVE**: Does GNN hardening meaningfully recover the F1 lost to fault class b? recovered 732% of the lost F1 (loss 0.002); ΔF1 (C3b − C2b) = +0.015 [95% CI -0.000, +0.031], n = 200. (Holm p = 0.208) _Evidence: F4, F5 / T3._
- ⚪ **H4c** · ieee · **INCONCLUSIVE**: Does GNN hardening meaningfully recover the F1 lost to fault class c? no F1 loss to recover (C2c F1 0.710 ≥ C1 F1 0.695 on the same cases). (Holm p = 0.208) _Evidence: F4, F5 / T3._
- ⚪ **H4d** · ieee · **INCONCLUSIVE**: Does GNN hardening meaningfully recover the F1 lost to fault class d? no F1 loss to recover (C2d F1 0.699 ≥ C1 F1 0.695 on the same cases). (Holm p = 1.000) _Evidence: F4, F5 / T3._
- ⚪ **H4a** · elliptic · **INCONCLUSIVE**: Does GNN hardening meaningfully recover the F1 lost to fault class a? recovered -23% of the lost F1 (loss 0.044); ΔF1 (C3a − C2a) = -0.010 [95% CI -0.042, +0.020], n = 200. (Holm p = 1.000) _Evidence: F4, F5 / T3._
- ⚪ **H4b** · elliptic · **INCONCLUSIVE**: Does GNN hardening meaningfully recover the F1 lost to fault class b? no F1 loss to recover (C2b F1 0.707 ≥ C1 F1 0.700 on the same cases). (Holm p = 1.000) _Evidence: F4, F5 / T3._
- ⚪ **H4c** · elliptic · **INCONCLUSIVE**: Does GNN hardening meaningfully recover the F1 lost to fault class c? recovered 19% of the lost F1 (loss 0.094); ΔF1 (C3c − C2c) = +0.018 [95% CI -0.016, +0.051], n = 200. (Holm p = 0.846) _Evidence: F4, F5 / T3._
- ✅ **H4d** · elliptic · **SUPPORTED**: Does GNN hardening meaningfully recover the F1 lost to fault class d? recovered 116% of the lost F1 (loss 0.105); ΔF1 (C3d − C2d) = +0.121 [95% CI +0.076, +0.166], n = 200. (Holm p = 0.000) _Evidence: F4, F5 / T3._
- ❌ **H5** · ieee · **NOT SUPPORTED**: Does the GNN detector add value over simpler detectors (MLP, heuristic)? held-out F1: GNN 0.819, MLP 0.814, heuristic 0.576 (margin 0.02). _Evidence: F7 / T6._
- ❌ **H5** · elliptic · **NOT SUPPORTED**: Does the GNN detector add value over simpler detectors (MLP, heuristic)? held-out F1: GNN 0.821, MLP 0.857, heuristic 0.581 (margin 0.02). _Evidence: F7 / T6._
- ✅ **H6** · ieee · **SUPPORTED**: Does the GNN detector isolate the faulty agent reliably? agent-level false isolation 0.010 (≤ 0.2), isolation precision 0.936 (≥ 0.6). _Evidence: F6 / T6._
- ✅ **H6** · elliptic · **SUPPORTED**: Does the GNN detector isolate the faulty agent reliably? agent-level false isolation 0.011 (≤ 0.2), isolation precision 0.929 (≥ 0.6). _Evidence: F6 / T6._

## Linear vs orchestrator

- ❌ **H7** · ieee · **NOT SUPPORTED**: Does the orchestrator topology change clean detection compared with the linear pipeline? Δpr_auc (O1 − C1) = -0.003 [95% CI -0.033, +0.025], n = 200 cases, bootstrap p = 0.835. _Evidence: F2 / T4._
- ❌ **H7** · elliptic · **NOT SUPPORTED**: Does the orchestrator topology change clean detection compared with the linear pipeline? Δpr_auc (O1 − C1) = -0.001 [95% CI -0.040, +0.040], n = 200 cases, bootstrap p = 0.996. _Evidence: F2 / T4._
- ❌ **H8a** · ieee · **NOT SUPPORTED**: Under fault class a, does orchestrator recovery differ from GNN-hardened linear recovery? Δf1 (O2a − C3a) = -0.007 [95% CI -0.025, +0.012], n = 200 cases, bootstrap p = 0.526. (Holm p = 1.000) _Evidence: F4 / T4._
- ❌ **H8b** · ieee · **NOT SUPPORTED**: Under fault class b, does orchestrator recovery differ from GNN-hardened linear recovery? Δf1 (O2b − C3b) = -0.007 [95% CI -0.028, +0.014], n = 200 cases, bootstrap p = 0.572. (Holm p = 1.000) _Evidence: F4 / T4._
- ❌ **H8c** · ieee · **NOT SUPPORTED**: Under fault class c, does orchestrator recovery differ from GNN-hardened linear recovery? Δf1 (O2c − C3c) = +0.008 [95% CI -0.024, +0.041], n = 200 cases, bootstrap p = 0.620. (Holm p = 1.000) _Evidence: F4 / T4._
- ❌ **H8d** · ieee · **NOT SUPPORTED**: Under fault class d, does orchestrator recovery differ from GNN-hardened linear recovery? Δf1 (O2d − C3d) = -0.011 [95% CI -0.032, +0.008], n = 200 cases, bootstrap p = 0.252. (Holm p = 1.000) _Evidence: F4 / T4._
- ❌ **H8a** · elliptic · **NOT SUPPORTED**: Under fault class a, does orchestrator recovery differ from GNN-hardened linear recovery? Δf1 (O2a − C3a) = -0.004 [95% CI -0.044, +0.033], n = 200 cases, bootstrap p = 0.817. (Holm p = 1.000) _Evidence: F4 / T4._
- ❌ **H8b** · elliptic · **NOT SUPPORTED**: Under fault class b, does orchestrator recovery differ from GNN-hardened linear recovery? Δf1 (O2b − C3b) = -0.010 [95% CI -0.035, +0.014], n = 200 cases, bootstrap p = 0.424. (Holm p = 1.000) _Evidence: F4 / T4._
- ❌ **H8c** · elliptic · **NOT SUPPORTED**: Under fault class c, does orchestrator recovery differ from GNN-hardened linear recovery? Δf1 (O2c − C3c) = -0.013 [95% CI -0.058, +0.028], n = 200 cases, bootstrap p = 0.545. (Holm p = 1.000) _Evidence: F4 / T4._
- ✅ **H8d** · elliptic · **SUPPORTED**: Under fault class d, does orchestrator recovery differ from GNN-hardened linear recovery? Δf1 (O2d − C3d) = -0.211 [95% CI -0.281, -0.141], n = 200 cases, bootstrap p = 0.000. (Holm p = 0.000) _Evidence: F4 / T4._
- ℹ️ **H9a** · ieee · **DESCRIPTIVE**: What does the orchestrator cost relative to the GNN-hardened linear pipeline? median latency 54.34s → 46.48s (-7.86s), model calls 4.42 → 4.99 per case (C3a → O2a). _Evidence: F5, F9 / T4._
- ℹ️ **H9b** · ieee · **DESCRIPTIVE**: What does the orchestrator cost relative to the GNN-hardened linear pipeline? median latency 40.33s → 45.46s (+5.13s), model calls 4.22 → 4.61 per case (C3b → O2b). _Evidence: F5, F9 / T4._
- ℹ️ **H9c** · ieee · **DESCRIPTIVE**: What does the orchestrator cost relative to the GNN-hardened linear pipeline? median latency 34.02s → 43.71s (+9.69s), model calls 3.12 → 4.38 per case (C3c → O2c). _Evidence: F5, F9 / T4._
- ℹ️ **H9d** · ieee · **DESCRIPTIVE**: What does the orchestrator cost relative to the GNN-hardened linear pipeline? median latency 32.25s → 38.96s (+6.72s), model calls 3.06 → 3.83 per case (C3d → O2d). _Evidence: F5, F9 / T4._
- ℹ️ **H9a** · elliptic · **DESCRIPTIVE**: What does the orchestrator cost relative to the GNN-hardened linear pipeline? median latency 50.91s → 49.53s (-1.39s), model calls 4.32 → 4.83 per case (C3a → O2a). _Evidence: F5, F9 / T4._
- ℹ️ **H9b** · elliptic · **DESCRIPTIVE**: What does the orchestrator cost relative to the GNN-hardened linear pipeline? median latency 37.53s → 45.04s (+7.51s), model calls 4.11 → 4.49 per case (C3b → O2b). _Evidence: F5, F9 / T4._
- ℹ️ **H9c** · elliptic · **DESCRIPTIVE**: What does the orchestrator cost relative to the GNN-hardened linear pipeline? median latency 34.19s → 45.92s (+11.73s), model calls 3.21 → 4.52 per case (C3c → O2c). _Evidence: F5, F9 / T4._
- ℹ️ **H9d** · elliptic · **DESCRIPTIVE**: What does the orchestrator cost relative to the GNN-hardened linear pipeline? median latency 34.01s → 37.94s (+3.93s), model calls 3.06 → 3.57 per case (C3d → O2d). _Evidence: F5, F9 / T4._

## Judge validity

- ❌ **H11** · ieee · **NOT SUPPORTED**: Is the LLM faithfulness judge valid against human labels? Cohen's κ = 0.10 on 50 items (threshold 0.6). _Evidence: T5._
- ❌ **H11** · elliptic · **NOT SUPPORTED**: Is the LLM faithfulness judge valid against human labels? Cohen's κ = -0.05 on 50 items (threshold 0.6). _Evidence: T5._

## Backbone robustness

- ✅ **H12** · ieee · **SUPPORTED**: Does the composition effect hold for a second backbone (Gemma 3 4B)? Qwen C1 − C0 = -0.046 [95% CI -0.071, -0.022]; Gemma G1 − G0 = -0.131 [95% CI -0.197, -0.058]. _Evidence: F12 / T1._
- ✅ **H12** · elliptic · **SUPPORTED**: Does the composition effect hold for a second backbone (Gemma 3 4B)? Qwen C1 − C0 = +0.081 [95% CI +0.061, +0.101]; Gemma G1 − G0 = +0.023 [95% CI -0.014, +0.064]. _Evidence: F12 / T1._

## Temporal drift (Elliptic)

- ✅ **H13** · elliptic · **SUPPORTED**: Does linear-pipeline detection degrade over time on Elliptic (steps 43-49 vs 35-42)? Δf1 (steps 43–49 − 35–42) = -0.465 [95% CI -0.568, -0.361], n = 600 cases. _Evidence: F11._

## Consistency across datasets

- ❌ **H14** · all · **NOT SUPPORTED**: Are the RQ1, RQ2 and topology verdicts consistent across datasets? 5/9 verdicts agree across datasets; differ: H2a, H2c, H2d, H4d. _Evidence: F14 / T9._
