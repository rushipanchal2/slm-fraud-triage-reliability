# Iterate run #1: review (3 Oct 2026)

> **Doc status:** reference — review of iterate #1 (3 Oct); led to prompt set v2

Profile `iterate` (n = 200 clean / 100 matrix / 100 val per dataset, seed 11), cloud T4,
session #4, about 2.5 h. **Development numbers only; never reported.**
Raw outputs: the private results store, folder `results_iter/`.

## Verdict

**The infrastructure works end to end. The science is not ready: the model does not
discriminate fraud from legitimate cases on either dataset.** Do not launch `final` until this is fixed.

## What works
- Every stage ran on real data, both datasets: 0 runner errors, 0% abstention, 0% parse failure
  in the clean conditions. Class (a) raises parse failure to 16% on IEEE (4% Elliptic), which is a
  real, measured effect of the under-specified prompt.
- Throughput is 1.2–1.5 model calls/s on the cloud T4 with 8 parallel requests, which sizes the final run.
- Hardening detector on held-out test graphs: GNN F1 0.77 (IEEE) / 0.79 (Elliptic), false
  isolation 3–6%. **An MLP without edges matches it** (0.76 / 0.82), so, as pre-registered, topology
  does not add value at this depth. Class (c) (corrupted score) is the hardest to detect (recall
  0.26 / 0.54). Leave-one-fault-class-out generalisation is weak. These are all reportable *kinds*
  of finding.
- Elliptic drift is visible: C1 F1 0.76 in steps 35–42 vs 0.23 in 43–49.

## The blocker: no detection signal
| Check | IEEE-CIS | Elliptic |
|---|---|---|
| ROC-AUC, C0 (single SLM) | 0.59 (val 0.53) | 0.49 (val 0.41) |
| ROC-AUC, C1 (pipeline) | 0.49 (val 0.52) | 0.50 (val 0.55) |
| Distinct probability values | 5 (C0), 13 (C1) | 4 (C0), 6 (C1) |
| Pipeline flags as fraud | 81% | 98% |

- **Chance-level ranking (AUC ≈ 0.5).** The tuned thresholds collapse to 0.00 (flag everything),
  which is why almost every F1 equals 0.667 = 2·0.5/(0.5+1) on a balanced set. With no signal to
  degrade, the fault effects (RQ1) and recovery (RQ2) are uninformative.
- **Collapsed, biased probabilities.** C0 says 0.10 for most IEEE cases and 0.95 for most Elliptic
  cases. The pipeline escalates: the risk agent raises the detector's 0.6–0.85 to 0.85–0.92, and the
  justifier agrees.
- **Ungrounded rationales.** The model treats anonymised features as meaningful and misjudges
  scale ("high transaction amount (34.92 USD)", "local_90 indicates anomalous activity"). It has
  no reference for what a value means.

Root cause: **serialisation gives values without context.** IEEE-CIS features are largely anonymised
(C/D/V columns) and Elliptic's are fully anonymised, so a raw number carries no information a
language model can use. This is proposal risk #1 ("chosen SLM too weak on the serialised task"),
whose stated mitigation is iterating on prompts and serialisation, or swapping the backbone.

## Proposed fix (iterate #2, validation set only, so the test set stays untouched)
1. **Contextual serialisation (main change).** Next to each value, state its percentile and the fraud
   rate observed in that value range, both computed on the **training split only** (no leakage),
   e.g. `Transaction amount (USD): 34.92 (18th percentile; fraud rate in this range 2.1% vs 3.5% overall)`.
   This follows the importance-guided, statistics-aware serialisation of Tan, Ma and Zhang (2025).
2. **Scoring instruction.** Ask for an integer 0–100 risk score with explicit anchors, to stop the
   collapse to 4–6 values, and tell the risk agent not to inflate the detector's score without evidence.
3. **Threshold guard.** Tune F1 thresholds only over non-degenerate cut-offs (5–95% predicted
   positive), and report ROC-AUC alongside PR-AUC.
4. **Selection rule, fixed in advance.** Compare v1 vs v2 on the **validation** cases (C0 and C1,
   both datasets). Adopt v2 if validation ROC-AUC improves by ≥ 0.05 on both datasets. If neither
   variant reaches AUC ≥ 0.60, try the secondary backbone (Gemma 3 4B) before the final run, and
   report the weak-signal finding honestly.

Cost: about 1 h of cloud GPU. Record the outcome in `docs/decision_log.md`; it is a methodology
refinement made during iteration and must be stated in the thesis.
