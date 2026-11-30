# Diagnosing and Hardening Failure Modes in Multi-Agent Small Language Model Pipelines for Financial Fraud Detection

MSc Machine Learning and Artificial Intelligence, Liverpool John Moores University, 2026
**Rushikesh Panchal** (PN1229740) · Supervisor: Dr Poonam Choudhari

Chains of small language models are often assumed to be a safe way to triage fraud. This study injects four accidental coordination faults into a three-agent pipeline, measures what they cost, and tests whether a graph-based safeguard can repair the damage.

## Approach
1. **Pipelines.** A single model (C0) and a three-agent chain, Detector → Risk assessor → Justifier (C1), run on Qwen3-4B (4-bit) for balanced IEEE-CIS and Elliptic case sets.
2. **Faults (C2a–d).** Four seeded coordination faults are injected into the chain: (a) under-specified prompt, (b) lost or garbled message, (c) corrupted risk score, (d) skipped Justifier.
3. **Hardening (C3a–d).** A GraphSAGE watchdog reads each case's utterance graph, isolates the faulty agent and re-runs it.
4. **Analysis.** Fourteen hypotheses and their decision rules were fixed before any final result (`configs/hypotheses.yaml`, `docs/decision_log.md`) and evaluated with paired cluster-bootstrap intervals over three seeds.

## Main results
| Question | Answer |
|---|---|
| Do three agents beat one model? | IEEE-CIS: PR-AUC −0.046 [−0.071, −0.022]. Elliptic: +0.081 [+0.061, +0.101] |
| Which fault hurts most? (RQ1) | Elliptic: skipped justifier −0.105 F1, corrupted score −0.094. IEEE-CIS: none detectable |
| Can it be repaired? (RQ2) | Isolation precision about 0.93, but meaningful recovery in 1 of 8 cells (+0.121 F1) |
| Does the graph help? | No: an edge-free classifier does as well at three agents |
| Is the faithfulness judge valid? | No: κ = 0.096 and −0.046 against blind human labels (rule: 0.60) |

26,800 case executions, 52 condition runs, 14 pre-registered hypotheses, 95% paired cluster-bootstrap intervals.
The language-model pipelines are far weaker detectors than LightGBM on the same cases; the contribution is the reliability measurement.

## Where to look
| What | Where |
|---|---|
| Verdicts H1–H14 | [`FINDINGS.md`](thesis_results/final/analysis/FINDINGS.md) · [`findings.json`](thesis_results/final/analysis/findings.json) |
| Thesis tables and figures | [`thesis_results/final/analysis/`](thesis_results/final/analysis/INDEX.md) |
| Results audit | [`AUDIT.md`](thesis_results/final/AUDIT.md) |
| Pre-registered hypotheses | [`configs/hypotheses.yaml`](configs/hypotheses.yaml) |
| Decisions and deviations | [`docs/decision_log.md`](docs/decision_log.md) |
| How to run | [`docs/RUNBOOK.md`](docs/RUNBOOK.md) |
| Demo app: install, pages, reproduce | [`docs/UI_GUIDE.md`](docs/UI_GUIDE.md) |

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-ci.txt
bash scripts/smoke_test.sh      # every stage on a mock model + tests
bash scripts/run_ui.sh          # demonstration app at http://localhost:8501
```
A page-by-page guide to the app, with screenshots, is in [`docs/UI_GUIDE.md`](docs/UI_GUIDE.md).

## How to verify
| Check | Command |
|---|---|
| Frozen results are unchanged | `shasum -a 256 -c thesis_results/SHA256SUMS` |
| Prompts match the ones used in the run | `python -m src.llm.prompt_lock` |
| Every stage runs end to end (mock model, no GPU) | `bash scripts/smoke_test.sh` |
| Inspect results, cases and figures | `bash scripts/run_ui.sh` |

## Code map
| Path | Purpose |
|---|---|
| `src/agents`, `src/llm` | Agents, JSON contracts, hash-locked prompts, model client |
| `src/faults` | Seeded MAST fault injection and failure rules |
| `src/pipelines` | Single, linear and supervised pipelines (LangGraph and plain Python) |
| `src/hardening`, `src/obs` | Utterance graphs, GraphSAGE/GCN/MLP detectors, logging |
| `src/data` | Time splits, serialisation, case sets |
| `src/eval`, `src/analysis` | Metrics, bootstrap, judge, hypotheses, tables, figures |
| `configs`, `tests`, `scripts`, `ui` | Conditions, tests, entry points, demonstration app |

PaySim and hub-and-spoke code (`configs/paysim`, `configs/harness`) was built but **not run**; no result uses it.

## Data
Both datasets are public and are **not** redistributed here. Download them under their own terms:
[IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection) · [Elliptic](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set)

Case sets are balanced, so absolute precision and PR-AUC are not operational rates.
