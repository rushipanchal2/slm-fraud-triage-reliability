# Conclusions (auto-generated draft)

Generated 2026-10-05 17:44 from results/tables and the score registry. Decision rules: effects need a 95% paired-bootstrap CI excluding 0; overlapping classes are a tier, not a ranking; meaningful recovery = ≥25% of lost F1 with CI > 0; GNN adds value only if it beats both ablations by > 0.02 F1.

## Dataset: ieee

Thresholds (clean validation only): linear_gemma=0.77 (G1val validation), orchestrator=0.49 (O1val validation), single_gemma=0.82 (G0val validation), single=0.35 (C0val validation), linear=0.49 (C1val validation).

### Does composition help? (C1 vs C0)
On 600 paired cases, the three-agent pipeline does not measurably change F1 relative to the single SLM: ΔF1 = -0.011 [95% CI -0.027, 0.003]; ΔPR-AUC = -0.046 [95% CI -0.072, -0.021]. McNemar p = 0.0336. Composition costs 3.00 vs 1.00 model calls per case.

### RQ1 — which failure class degrades detection most?
1. **Class (b)** — no significant F1 loss vs the clean pipeline: 0.002 [95% CI -0.015, 0.018]; vs the single-SLM baseline: 0.014 [95% CI -0.019, 0.047]; abstention 0.000; faithfulness loss vs C1 -0.007 — *CI overlaps a neighbour; ranking against it is not supported*.
2. **Class (a)** — no significant F1 loss vs the clean pipeline: -0.000 [95% CI -0.024, 0.021]; vs the single-SLM baseline: 0.011 [95% CI -0.018, 0.039]; abstention 0.000; faithfulness loss vs C1 0.022 — *CI overlaps a neighbour; ranking against it is not supported*.
3. **Class (d)** — no significant F1 loss vs the clean pipeline: -0.004 [95% CI -0.023, 0.014]; vs the single-SLM baseline: 0.008 [95% CI -0.020, 0.035]; abstention 0.000; faithfulness loss vs C1 0.438 — *CI overlaps a neighbour; ranking against it is not supported*.
4. **Class (c)** — no significant F1 loss vs the clean pipeline: -0.015 [95% CI -0.044, 0.013]; vs the single-SLM baseline: -0.004 [95% CI -0.038, 0.030]; abstention 0.000; faithfulness loss vs C1 0.016 — *CI overlaps a neighbour; ranking against it is not supported*.

**Answer (RQ1, ieee):** the top-ranked class (b) is not separable from its neighbour at 95% confidence; report the classes as a tier, not a strict ranking.

### RQ2 — does GNN hardening recover the loss, and at what cost?
- **Class (a)**: recovery ΔF1 = 0.003 [95% CI -0.014, 0.021]; share of lost F1 recovered = n/a; latency overhead 4.307 s median (sequential benchmark); false-isolation (healthy agents) = 0.012; isolation precision 0.944, exact recall 0.974.
- **Class (b)**: recovery ΔF1 = 0.015 [95% CI 0.001, 0.031]; share of lost F1 recovered = n/a; latency overhead 1.739 s median (sequential benchmark); false-isolation (healthy agents) = 0.012; isolation precision 0.939, exact recall 0.879.
- **Class (c)**: recovery ΔF1 = -0.022 [95% CI -0.046, 0.000]; share of lost F1 recovered = n/a; latency overhead 0.393 s median (sequential benchmark); false-isolation (healthy agents) = 0.016; isolation precision 0.313, exact recall 0.038.
- **Class (d)**: recovery ΔF1 = 0.001 [95% CI -0.021, 0.023]; share of lost F1 recovered = n/a; latency overhead 1.078 s median (sequential benchmark); false-isolation (healthy agents) = 0.011; isolation precision 0.944, exact recall 1.000.
(Share of loss recovered is n/a where the fault caused no significant loss.)

**Answer (RQ2, ieee):** meaningful recovery (≥25% of lost F1, CI > 0) in 0 of 4 fault classes.

### Hardening detector (gcn) on held-out test graphs
GNN F1 0.604 (P 0.619, R 0.590, false-isolation 0.073); MLP-no-edges F1 0.814; heuristic F1 0.576.
**Finding:** the GNN does not beat both ablations by more than 0.02 F1 — topology did not add value at this pipeline depth.
Leave-one-fault-class-out F1: (a) 0.437, (b) 0.010, (c) 0.037, (d) 0.000.
Leave-one-seed-out F1: seed 11 0.592, seed 22 0.576.

### Hardening detector (sage) on held-out test graphs
GNN F1 0.819 (P 0.936, R 0.728, false-isolation 0.010); MLP-no-edges F1 0.814; heuristic F1 0.576.
**Finding:** the GNN does not beat both ablations by more than 0.02 F1 — topology did not add value at this pipeline depth.
Leave-one-fault-class-out F1: (a) 0.595, (b) 0.474, (c) 0.019, (d) 0.000.
Leave-one-seed-out F1: seed 11 0.730, seed 22 0.766.

**Missing:** human spot-check kappa (fill human_sheet.csv, run --kappa).

## Dataset: elliptic

Thresholds (clean validation only): single=0.73 (C0val validation), orchestrator=0.88 (O1val validation), single_gemma=0.83 (G0val validation), linear=0.88 (C1val validation), linear_gemma=0.79 (G1val validation).

### Does composition help? (C1 vs C0)
On 600 paired cases, the three-agent pipeline improves F1 relative to the single SLM: ΔF1 = 0.028 [95% CI 0.002, 0.053]; ΔPR-AUC = 0.081 [95% CI 0.059, 0.100]. McNemar p = 0.0000. Composition costs 3.00 vs 1.00 model calls per case.

### RQ1 — which failure class degrades detection most?
1. **Class (d)** — a significant F1 loss vs the clean pipeline: 0.105 [95% CI 0.063, 0.146]; vs the single-SLM baseline: 0.078 [95% CI 0.014, 0.140]; abstention 0.000; faithfulness loss vs C1 0.352 — *CI overlaps a neighbour; ranking against it is not supported*.
2. **Class (c)** — a significant F1 loss vs the clean pipeline: 0.094 [95% CI 0.046, 0.142]; vs the single-SLM baseline: 0.067 [95% CI 0.002, 0.136]; abstention 0.000; faithfulness loss vs C1 0.011 — *CI overlaps a neighbour; ranking against it is not supported*.
3. **Class (a)** — a significant F1 loss vs the clean pipeline: 0.044 [95% CI 0.005, 0.082]; vs the single-SLM baseline: 0.017 [95% CI -0.031, 0.065]; abstention 0.000; faithfulness loss vs C1 0.019 — *CI overlaps a neighbour; ranking against it is not supported*.
4. **Class (b)** — no significant F1 loss vs the clean pipeline: -0.007 [95% CI -0.035, 0.021]; vs the single-SLM baseline: -0.034 [95% CI -0.085, 0.017]; abstention 0.000; faithfulness loss vs C1 0.004 — *CI overlaps a neighbour; ranking against it is not supported*.

**Answer (RQ1, elliptic):** the top-ranked class (d) is not separable from its neighbour at 95% confidence; report the classes as a tier, not a strict ranking.

### RQ2 — does GNN hardening recover the loss, and at what cost?
- **Class (a)**: recovery ΔF1 = -0.010 [95% CI -0.042, 0.022]; share of lost F1 recovered = -0.23; latency overhead 4.197 s median (sequential benchmark); false-isolation (healthy agents) = 0.013; isolation precision 0.935, exact recall 0.977.
- **Class (b)**: recovery ΔF1 = -0.003 [95% CI -0.031, 0.024]; share of lost F1 recovered = n/a; latency overhead 0.400 s median (sequential benchmark); false-isolation (healthy agents) = 0.013; isolation precision 0.929, exact recall 0.880.
- **Class (c)**: recovery ΔF1 = 0.018 [95% CI -0.015, 0.053]; share of lost F1 recovered = 0.19; latency overhead 0.196 s median (sequential benchmark); false-isolation (healthy agents) = 0.013; isolation precision 0.702, exact recall 0.141.
- **Class (d)**: recovery ΔF1 = 0.121 [95% CI 0.076, 0.167]; share of lost F1 recovered = 1.15; latency overhead 1.125 s median (sequential benchmark); false-isolation (healthy agents) = 0.012; isolation precision 0.945, exact recall 1.000 — **meaningful recovery**.
(Share of loss recovered is n/a where the fault caused no significant loss.)

**Answer (RQ2, elliptic):** meaningful recovery (≥25% of lost F1, CI > 0) in 1 of 4 fault classes.

### Hardening detector (gcn) on held-out test graphs
GNN F1 0.674 (P 0.768, R 0.600, false-isolation 0.037); MLP-no-edges F1 0.857; heuristic F1 0.581.
**Finding:** the GNN does not beat both ablations by more than 0.02 F1 — topology did not add value at this pipeline depth.
Leave-one-fault-class-out F1: (a) 0.173, (b) 0.086, (c) 0.119, (d) 0.000.
Leave-one-seed-out F1: seed 11 0.622, seed 22 0.615.

### Hardening detector (sage) on held-out test graphs
GNN F1 0.821 (P 0.929, R 0.736, false-isolation 0.011); MLP-no-edges F1 0.857; heuristic F1 0.581.
**Finding:** the GNN does not beat both ablations by more than 0.02 F1 — topology did not add value at this pipeline depth.
Leave-one-fault-class-out F1: (a) 0.355, (b) 0.402, (c) 0.028, (d) 0.000.
Leave-one-seed-out F1: seed 11 0.758, seed 22 0.812.

**Missing:** human spot-check kappa (fill human_sheet.csv, run --kappa).
Elliptic drift: C1 F1 0.773 in steps 35–42 vs 0.327 in 43–49 (dark-market shutdown).

## Scope (state with every number)
Two public datasets (IEEE-CIS, Elliptic); four MAST-grounded benign fault classes injected synthetically; one 4B 4-bit-quantised model family; balanced case sets (absolute precision/PR-AUC are not operational rates; relative comparisons are valid because prevalence is constant across conditions). This is empirical evidence for this configuration, not a general law.
