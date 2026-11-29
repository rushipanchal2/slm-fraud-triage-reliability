# Analysis pipeline plan: results → figures, inferences, scores, thesis material

Written 4 Oct 2026, **before any final result exists**. The hypotheses, decision rules and scoring
below are pre-registered: they are committed now and must not change after results arrive (any
change needs a dated `docs/decision_log.md` entry marked *post hoc*).

## 1. Goal
When results land in the HF store, run automatically (PC off) and produce, for each dataset and overall:
1. **Figures** (thesis-ready, numbered, LJMU palette, PNG 300 dpi + SVG).
2. **Tables** (CSV + Markdown + LaTeX).
3. **Inferences**: every pre-registered hypothesis evaluated to SUPPORTED / NOT SUPPORTED /
   INCONCLUSIVE, with the evidence (estimate, 95% CI, test) in one sentence each.
4. **Scores**: a multi-criteria scorecard per pipeline design (single, linear, linear+GNN,
   orchestrator), plus a run-quality score.
5. **Thesis material**: a Chapter 5 draft skeleton (to rewrite in the student's own words), deck
   slides 15–17, and dashboard "Findings" panel.

Existing pieces it builds on: `src/eval/report.py` (summary, RQ1, RQ2, topology, comparisons, 2
figures), `src/eval/conclude.py` (draft sentences, pre-registered rules), `src/eval/audit_results.py`.

## 2. Architecture
```
results_final/ (HF)  ──►  analyze job (GitHub Actions, CPU, ~10 min)
                           │ 1 load      src/analysis/load.py      tidy per-case table → cases.parquet
                           │ 2 metrics   reuse report.py tables  + new exploratory metrics
                           │ 3 infer     src/analysis/inference.py  hypotheses.yaml → findings.json
                           │ 4 score     src/analysis/scorecard.py  scorecard.csv + Pareto front
                           │ 5 figures   src/analysis/figures.py    F1–F14
                           │ 6 export    src/analysis/export.py     tables .md/.tex, RESULTS_DRAFT.md,
                           │                                         deck slides 15–17, INDEX.md
                           ▼
thesis_results/final/analysis/  (committed to GitHub)  +  Telegram/e-mail: "analysis ready: n SUPPORTED …"
```
- Entry point: `python -m src.analysis.run --profile final [--datasets ieee] [--interim]`.
- Trigger: (a) the scheduler after ✅ (final), (b) **interim** when the IEEE shard finishes
  (labelled INTERIM on every page; same code, so writing can start ~3 days early),
  (c) on demand: `gh workflow run orchestrate.yml -f analyze=true`.
- Runs on the GitHub runner (CPU): no GPU quota used. Deterministic (fixed bootstrap seed).

## 3. Pre-registered hypotheses (`configs/hypotheses.yaml`)
Primary metric PR-AUC; F1 at the clean-validation threshold; paired cluster bootstrap 95% CI
(2,000 resamples, cases as clusters, all seeds). "Effect" = CI excludes 0.

| ID | Question | Comparison | SUPPORTED if | Per |
|---|---|---|---|---|
| H1 | Does composition change detection? | C1 vs C0 | CI of ΔPR-AUC excludes 0 (direction reported) | dataset |
| H2a–d | Does each fault class degrade the linear pipeline? | C2x vs C1 | ΔF1 < 0 with CI below 0 | dataset × fault |
| H3 | Are fault classes distinguishable in impact? | RQ1 ranking | ≥ 2 tiers with non-overlapping CIs | dataset |
| H4a–d | Does GNN hardening meaningfully recover? | C3x vs C2x | recovered ≥ 25% of lost F1 **and** CI > 0 | dataset × fault |
| H5 | Does the GNN add value over simpler detectors? | SAGE vs MLP, heuristic | F1 > both by > 0.02 on held-out graphs | dataset |
| H6 | Does the GNN isolate the right agent? | agent-level false isolation | false-isolation rate ≤ 0.20 and precision ≥ 0.6 | dataset |
| H7 | Orchestrator vs linear, clean | O1 vs C1 | CI of ΔPR-AUC excludes 0 | dataset |
| H8a–d | Orchestrator recovery vs GNN recovery | O2x vs C3x | ΔF1 CI excludes 0 (sign = winner) | dataset × fault |
| H9 | What does the orchestrator cost? | O vs C3 latency, calls | report Δ median latency + break-even λ (descriptive) | dataset |
| H10a–d | Do faults reduce faithfulness? | C2x vs C1 claim-level | Δ < 0, CI below 0 | dataset × fault |
| H11 | Is the LLM judge valid? | judge vs 50 human labels | Cohen's κ ≥ 0.60 | dataset |
| H12 | Do conclusions hold for another backbone? | sign(G1−G0) vs sign(C1−C0) | same sign, or both CIs include 0 | dataset |
| H13 | Temporal drift (Elliptic) | steps 43–49 vs 35–42 | ΔF1 < 0 with CI below 0 | Elliptic |
| H14 | Are findings consistent across datasets? | H2/H4/H7 verdicts | same verdict on both datasets | overall |

INCONCLUSIVE = the CI includes 0 when the hypothesis predicts a direction, or a prerequisite is
missing (e.g. no κ labels yet). Multiple comparisons: H2/H4/H8/H10 are reported with Holm-adjusted
p-values as a sensitivity check; verdicts use the unadjusted CI rule (stated in Limitations).

## 4. Scoring (`scorecard.py`)
Designs: **Single** (C0), **Linear** (C1/C2), **Linear+GNN** (C3), **Orchestrator** (O1/O2).
Dimensions (each with a 95% CI, per dataset):

| Dimension | Definition | Direction |
|---|---|---|
| Detection | clean PR-AUC (C0 / C1 / C1 / O1) | higher |
| Robustness | mean over faults of F1(faulted) / F1(clean) | higher |
| Recovery | mean share of lost F1 recovered (C3 vs C2; O2 vs C2) | higher |
| Faithfulness | claim-level faithfulness, mean over clean + faulted | higher |
| Cost | median latency per case and model calls per case | lower |

- **No weighted composite as the headline.** The scorecard reports each dimension, ranks designs
  per dimension (ties where CIs overlap) and marks the **Pareto front** (designs not dominated on all
  dimensions). This avoids arbitrary weights.
- Sensitivity only: an equal-weight min-max composite (0–100) is shown in an appendix table.
- **Run-quality score** (from AUDIT.md): coverage of planned condition×seed runs, % cases logged,
  parse-fail rate, abstention rate, zero test-tuned thresholds → PASS/WARN/FAIL plus a 0–100 figure.

## 5. Figures (`figures.py`, F-numbers fixed so the thesis can cite them now)
| # | Figure | Source |
|---|---|---|
| F1 | Pipeline designs and fault injection points (static diagram) | — |
| F2 | Clean detection: PR curves C0 vs C1 vs O1 (per dataset) | case table |
| F3 | Fault impact: ΔF1 vs C1 with 95% CI, tiers marked | fault_to_impact |
| F4 | Recovery: C2 → C3 and C2 → O2 per fault (dumbbell) | rq2 + topology |
| F5 | Recovery vs latency overhead (cost–benefit scatter) | rq2 + topology |
| F6 | Agent isolation confusion matrix (injected vs flagged agent) | case table |
| F7 | GNN vs ablations (SAGE, GCN, MLP, heuristic) on held-out graphs | detector_eval |
| F8 | Faithfulness under faults (claim-level, CI) | faithfulness |
| F9 | Latency distributions per design (box) | latency |
| F10 | Calibration (reliability diagram, Brier) — exploratory | case table |
| F11 | Elliptic temporal drift (35–42 vs 43–49) | windows_elliptic |
| F12 | Backbone robustness: Qwen vs Gemma (C0/C1 vs G0/G1) | summary |
| F13 | Scorecard heatmap + Pareto front | scorecard |
| F14 | Hypothesis verdict overview (H1–H14 × dataset) | findings |

## 6. Outputs (`thesis_results/final/analysis/`)
`INDEX.md` (what each file is) · `FINDINGS.md` + `findings.json` (verdict, estimate, CI, test, figure/
table refs) · `SCORECARD.md` + `scorecard.csv` · `figures/F*.png|svg` · `tables/T*.csv|md|tex` ·
`RESULTS_DRAFT.md` (Chapter 5 skeleton: one subsection per RQ, auto-filled numbers, marked DRAFT —
rewrite in your own words) · `deck/slides_15_17.json` · `cases.parquet` (tidy per-case table for any
further analysis) · `run_quality.json`.

## 7. Implementation steps (build before results; ~1.5 days) — **DONE 4 Oct** (commits eb1922c pre-registration, 501a951, d70a4f0)
| # | Step | Test |
|---|---|---|
| 1 | `configs/hypotheses.yaml` + decision-log entry (pre-registration, commit hash) | schema test |
| 2 | `load.py`: tidy case table from results folder (all conditions, seeds, datasets) | on mock smoke |
| 3 | `inference.py`: rule engine over report tables + case table → findings.json | synthetic data with known effects → expected verdicts (SUPPORTED, NOT, INCONCLUSIVE each) |
| 4 | `scorecard.py`: dimensions, CI, Pareto front, sensitivity composite | toy designs with a known front |
| 5 | `figures.py`: F2–F14 in the LJMU palette | renders on mock without error; files exist |
| 6 | `export.py`: tables md/tex, FINDINGS, SCORECARD, RESULTS_DRAFT, INDEX, deck JSON | golden-file check on mock |
| 7 | `run.py` + scheduler hook (interim on IEEE shard done, final on ✅) + `-f analyze=true` + notify | dry run on mock in CI |
| 8 | Dashboard "Findings" section; CI runs the pipeline on smoke results | CI green |
| 9 | Docs: RUNBOOK, CLAUDE.md, HANDOFF, POST_RESULTS_PLAN Phase B points here | — |

## 8. Timeline
| Date | Milestone |
|---|---|
| 4–6 Oct | Build steps 1–9 on mock data (no GPU needed) |
| ~7–8 Oct | **Interim analysis** when IEEE shard completes → start writing RQ sections |
| ~10 Oct | ✅ final → full analysis auto-runs → POST_RESULTS_PLAN Phase A (verify) → Phase C (write) |
| 11–12 Oct | κ labels (user) → H11 evaluated; re-run analysis |
| 21 Oct | Draft to supervisor |

## 9. Guardrails
- Mock / iterate numbers never enter `thesis_results/final/analysis/` (profile check + audit gate:
  final analysis runs only if AUDIT is PASS or WARN; FAIL → notify, no export).
- Exploratory metrics (calibration, Holm adjustment, composite) are labelled exploratory everywhere.
- RESULTS_DRAFT.md is scaffolding: numbers and structure only; prose is the student's.
- Notifications carry verdict counts only (e.g. "9 SUPPORTED, 3 NOT, 2 INCONCLUSIVE"), no scores.
