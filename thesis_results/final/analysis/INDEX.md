# Analysis outputs

Profile `final` · datasets ieee, elliptic · generated 2026-10-31 16:08 UTC · hypotheses `configs/hypotheses.yaml` v1

| File | What it is |
|---|---|
| `FINDINGS.md` / `findings.json` | Every pre-registered hypothesis with verdict, estimate, 95% CI, evidence |
| `SCORECARD.md` / `scorecard.csv` | Design scorecard, ranks, Pareto front, run quality |
| `RESULTS_DRAFT.md` | Chapter 5 skeleton (rewrite in your own words) |
| `tables/T*.csv/.md/.tex` | Thesis tables |
| `figures/F*.png/.svg` | Thesis figures (300 dpi) |
| `deck/slides_15_17.json` | Content for deck results slides |
| `cases.parquet` | Tidy per-case table for further analysis |
| `run_quality.json` | Run quality |

## Tables

- **T1**: Detection per condition (mean ± SD across seeds; clean-validation thresholds).
- **T2**: Fault impact on the linear pipeline (ΔF1 vs C1) and impact tiers.
- **T3**: Recovery by GNN hardening (share of lost F1 recovered; ΔF1 C3 − C2).
- **T4**: Linear vs orchestrator: clean detection, recovery under faults, cost.
- **T5**: Faithfulness under faults and judge validity (κ).
- **T6**: GNN detector vs ablations and agent isolation (held-out graphs).
- **T7**: Design scorecard (95% CIs in scorecard.csv; composite = sensitivity only).
- **T8**: Run quality (from the automatic audit).
- **T9**: All pre-registered hypotheses and verdicts.
- **T10**: LightGBM scored on the exact LLM case IDs (threshold tuned on the same val cases; reference, not a hypothesis).
- **T10b**: LightGBM − LLM on shared cases (paired cluster bootstrap 95% CI; LLM seeds averaged per case).
- **T11**: Scale-confusion audit (0–1 vs 0–100; pre-registered checks S1–S4).
- **T12**: LLM-judge overhead (calls exact; tokens estimated with chars/4 estimate). ieee: faithfulness stage 88 of 254 stage-minutes (34.6%); elliptic: faithfulness stage 93 of 415 stage-minutes (22.3%)
- **T13**: RQ1 fault-to-impact map as worded in the proposal: loss relative to the single-SLM baseline C0 (and to the linear pipeline C1); loss = baseline − faulted, paired cluster bootstrap 95% CI.
- **T14**: Injected-only contrasts (secondary, pre-registered 4 Oct; no verdict): degradation and recovery on the (case, seed) pairs the harness faulted; paired cluster bootstrap 95% CI; MDE = 2.80 × SE.
- **T15**: Minimum detectable effect per difference-type finding (MDE = 2.80 × SE, SE = CI width / 3.92; pre-registered 4 Oct).
- **T18**: Class (a) findings with parse-fail rows removed (post hoc sensitivity, 6 Oct; headline = pre-registered). Rows removed: elliptic C0: 2; elliptic C2a: 82; elliptic C2aval: 62; elliptic C3a: 82; elliptic O2a: 59; ieee C2a: 100; ieee C2aval: 86; ieee C3a: 101; ieee O2a: 71.
- **T16**: Decision map: design with the lowest expected cost J = EC(p) + λ·latency per fault probability p and latency value λ (false-alarm units per second); 'tie' = bootstrap CI of ΔJ includes 0. Designs ieee: C1, C3, O, elliptic: C1, C3, O; ieee π = 0.035 (planned value (STRENGTHENING_PLAN §4); test-split prevalence not recorded); elliptic π = 0.020 (planned value (STRENGTHENING_PLAN §4); test-split prevalence not recorded); equal fault mix; pre-registered 5 Oct. `final`-only map (harness designs not available yet).
- **T16b**: Break-even fault probability p* (λ = 0; reported in [0, 0.5]) and latency value λ* per design pair.
- **T16c**: Decision map, every grid point with ΔJ (runner-up − winner) and its paired cluster bootstrap 95% CI; π headline and sensitivity values.
- **T16d**: Decision map sensitivity: single-class fault mixes (ρ = 20, headline π).
- **T16e**: Decision-map inputs: TPR/FPR at the clean-validation threshold and mean latency per design, clean and per fault class (injected pairs only); tokens per case reported, not costed (μ = 0).
- **TB1**: GNN reproducibility: fault-detector quality over retrains with different seeds (no tuning; same validation/test graphs; thesis checkpoints unchanged; appendix; robustness B1).
- **TB2**: Missing data (policy of 4 Oct): cases expected, present and missing per stage family, and per paired comparison (appendix; robustness B2).
- **TB3**: Output cap (max_tokens = 250) and prompt-truncation checks from the automatic audit (V7/V8; appendix; robustness B3).
- **TB4**: Run reliability from the event log and per-condition run metadata (appendix; robustness B4).

## Figures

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

## Not produced or excluded (inputs missing or incomplete)

- F11_ieee: Elliptic only / not enough cases
