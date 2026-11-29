# Implementation Audit — Topic 1 (MAS-SLM fraud triage)

> **Doc status:** reference — audit of the code as of 3 Oct

Audit date: 3 Oct 2026 · Audited code: `repo/` (Handbook v4 scaffold, 2,664 lines Python)
References: submitted Research Proposal (17 Aug 2026) and Implementation Handbook v3.0.
Where the proposal and the handbook disagree, the proposal wins (Handbook v3, p.1).

## 1. What was run

| Check | Result |
|---|---|
| `bash scripts/smoke_test.sh` (mock model, 8 conditions, report, pytest) | PASSED, 26/26 tests |
| GNN path (`train_hardening.py` → C3 run), never tested before | **Crashed** (`No module named 'src'`); ran after a `PYTHONPATH` workaround |
| Real-data case builders on synthetic frames | **Crashed** (`TypeError: tuple indices must be integers`) |
| Paired bootstrap with 3 seeds | **Wrong**: silently keeps one seed per case |

A green smoke test did not mean the code was correct. The tests did not cover any of the defects below.

## 2. Verified defects (each was reproduced, not just suspected)

| # | Severity | Defect | Evidence | Effect on the thesis |
|---|---|---|---|---|
| D1 | Critical | `build_ieee` / `build_elliptic` index `itertuples()` rows by column name | TypeError on a synthetic frame | Step 2 cannot produce any case set |
| D2 | Critical | Class (a) faults are never labelled: `Harness.transform` returns `faulted=False` for prompt faults | 33 injected C2a cases, 0 with a positive node label | GNN cannot learn class (a); the RQ2 numbers for C3a and the leave-out-(a) result are meaningless |
| D3 | Critical | Fault markers leak into GNN node text (`"_corrupted": true`, `_dropped`, `_truncated`) | Logged C2c risk turn contains `"_corrupted": true` | With real embeddings, the detector reads the answer key, so RQ2 detection is inflated |
| D4 | Critical | Paired bootstrap / McNemar index rows by `case_id` only, so pooled seeds overwrite each other | B wrong on 2 of 3 seeds, yet the bootstrap reports diff = 0.0 | All CIs use one seed only |
| D5 | High | `scripts/train_hardening.py` cannot import `src` | ModuleNotFoundError | `run_all.sh` stops at the hardening step |
| D6 | High | Ambiguous (class a) prompts drop the JSON contract entirely | The mock and the real model both fail schema validation | Class (a) turns into "parse failure + dropped message", confounded with (b) and trivially detectable |
| D7 | High | No `c0val` configs, so the C0 threshold is tuned on the reported test set | `clean_threshold` falls back to C0 | Baseline gets optimistic tuning while the pipelines don't (unfair RQ1 anchor) |
| D8 | High | Detector P/R reported **in-sample** only (train graphs) | `train_hardening.py` | Proposal Table 4 metric not actually measured |
| D9 | High | GNN uses a fixed 0.5 threshold with a class-weighted loss | Mock: false-isolation rate = 1.00 | Every healthy case gets isolated |
| D10 | Medium | Mock model mis-routes the C0 prompt (contains "risk") | C0 abstention = 100% in smoke tables | Smoke test cannot catch C0/C1 regressions |
| D11 | Medium | `n_calls` counts the skipped justifier and ignores retries | C2d `n_calls=3` with 2 real calls | Cost/latency tables are wrong |
| D12 | Medium | False-isolation rate is case-level; proposal defines it **agent-level** (healthy agents pruned ÷ healthy agents) | metrics.py | Metric definition mismatch with Table 4 |
| D13 | Medium | Runner is strictly sequential (one request in flight) | run_experiment.py | Batching gives no speed-up, and the ~148k-call matrix does not fit the GPU budget |
| D14 | Low | `TurnDetector.save()` omits `in_dim`; the loader requires it | gnn.py | Checkpoints saved via the class API cannot be loaded |

## 3. Alignment with proposal and Handbook v3

| Commitment | Source | Status before this audit |
|---|---|---|
| Pipeline built in LangGraph | Proposal §7.5, Obj. 2 | Builders exist but are **never executed**; runs are plain Python |
| RQ1 measured *relative to single-SLM baseline* | Proposal RQ1 | Report compares against C1 only |
| RQ1 includes rationale faithfulness | Proposal RQ1, Table 4 | `faithfulness.py` exists but is **never called** |
| Faithfulness: RAGAS + LLM-judge rubric + human kappa | Proposal Table 4, HB §11.2 | Claim-level only; no rubric, no randomised order, no human export |
| ~1,000 + 1,000 cases (C0 vs C1) | Proposal §7.3, HB §5.2 | 250 + 250 only |
| Class (b) includes lossy paraphrase | Proposal Table 2 | Drop and truncate only |
| Generalisation: hold out fault types **and seeds** | Proposal §7.8, HB §9.2 | Fault types only |
| Latency: mean wall-clock (proposal); median + mean, warm-up excluded (HB) | Table 4, HB §11.4 | Median + p95, no warm-up exclusion |
| Prompt regression tests (Promptfoo or pytest hashes) | Proposal §7.10, HB §4.2 | Missing |
| Gemma 3 4B secondary backbone | Proposal §7.4 | No configs |
| Utterance log has input_text + timestamp | HB §7.4 | Output only |
| Batched inference for sweeps | HB §2 | Sequential runner |
| Orchestrator is Plan B: IEEE only, worst fault, 2 seeds, gated 18 Oct | HB §10 | Full 2-dataset × 4-fault × 3-seed matrix, run **unconditionally before** hardening in `run_all.sh` |
| Elliptic temporal split | HB §5.3 says 1–35 / 36–49 | Code: 1–34 / 35–49 (Weber et al. split). Fine, but record it as a deviation |
| Ethics clearance, model digests, decision log | HB §1.2, §14 | Decision log not filled in; digests are `PASTE_AFTER_PULL` |

Done well, and worth keeping: resumable fsync'd runner; thresholds from clean runs; one fixed paired case set; explicit failure and abstention contracts; transient-versus-persistent fault semantics; both ablations and the leave-one-fault-out design; prevalence-invariant decision criterion; leakage guards (time-ordered split, neighbour labels never serialised, QA gate).

## 4. Score (before fixes)

| Dimension | Weight | Score | Why |
|---|---|---|---|
| Proposal / handbook alignment | 25 | 15 | Design matrix and metrics mostly mapped; LangGraph, faithfulness, n, paraphrase, seed hold-out missing |
| Correctness | 25 | 10 | 4 critical defects (D1–D4), each of which would invalidate a results chapter |
| Experimental validity | 20 | 13 | Strong design choices, undermined by D6–D9 |
| Reproducibility & engineering | 15 | 11 | Good logging and resume; no prompt hashing, no pinned env, no git history |
| Test coverage | 10 | 4 | 26 tests pass but miss every critical defect |
| Execution progress vs schedule | 5 | 0 | No data or results in either folder; HB v3 has C0 and C1 due by 4 Oct |
| **Total** | **100** | **53** | **Good research design, not yet safe to run** |

Rescore after the v5 fixes is in `docs/archive/ULTRAPLAN_v5.md` §8.

---

## 5. Rescore after the v5 fixes (3 Oct 2026)

Verification run: `scripts/smoke_test.sh` passes end to end on the mock (data → pilot → C0/C1 →
C2a–d + val → GraphSAGE + GCN training with held-out evaluation, MLP and heuristic ablations,
leave-one-fault-out and leave-one-seed-out → C3a–d → sequential latency bench → faithfulness
judge + human sheet → tables → conclusions → Plan B gate + runs → Gemma configs), plus
**50/50 tests**: the 26 originals (one updated to the proposal's agent-level metric) and 24
new ones, including one regression test per defect D1–D14.

| Dimension | Weight | Before | After | Why |
|---|---|---|---|---|
| Proposal / handbook alignment | 25 | 15 | 23 | LangGraph executed, RQ1 vs C0, faithfulness wired, 2,000-case clean set, paraphrase fault, seed hold-out, prompt lock, Gemma configs, Plan B per HB v3. Still a deviation: GGUF rather than AWQ, own RAGAS-definition implementation |
| Correctness | 25 | 10 | 22 | All 14 defects fixed with tests. Not yet exercised: real dataset files, a live Ollama server, real sentence embeddings (all need Colab) |
| Experimental validity | 20 | 13 | 18 | Leakage closed, fair thresholds, held-out detector evaluation, cluster bootstrap, pre-registered conclusion rules |
| Reproducibility & engineering | 15 | 11 | 14 | Config generator, single model source, prompt hashes, live digests, pip freeze, resumable concurrent runner, monitoring, score registry |
| Test coverage | 10 | 4 | 9 | Regression test per defect; engine equivalence; concurrency determinism; harness must degrade the mock |
| Execution progress | 5 | 0 | 0 | Still no real results; that is the work of 5–21 Oct |
| **Total** | 100 | **53** | **86** | **Ready to run on real data. The remaining risk is GPU time, not code.** |

Things only a real run can settle, so check them at the pilot: parse-fail rate of Qwen3-4B
on the serialised cases (gate < 5%), real calls/s on a T4, whether the class (a) ambiguous
prompt produces a measurable effect, and whether the Elliptic test window has 1,000 illicit
nodes (the builder caps and warns if not).
