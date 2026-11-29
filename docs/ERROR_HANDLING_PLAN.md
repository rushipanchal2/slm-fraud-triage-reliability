# Robustness plan: error handling, data validation, logging (v2, implementation-ready)

> **Doc status:** current — robustness plan; open items tracked in project/actions.yaml

Written 4 Oct 2026 (v1 11:00, v2 after a second full pass of the code). Code state: commit
`ceb3413` (line numbers refer to it). The final run is live on the cloud notebooks.

**v2 adds**: silent prompt truncation at the 4,096-token context (V7, possibly affects results
already logged), output truncation (V8), "poison" cases that fail forever (E1b), no restart for a
dead Ollama server (E13), dead-server routing (E8), an embedder start-up race (E14), result-row
missingness reporting (V11), score-registry duplicates (V10), live output-quality checks (V9),
HF storage and rate limits (R1, R2), an infrastructure fault-injecting mock for testing (T1), an
alert playbook (O1), and work packages with files, acceptance criteria and order (§7).


**Status (4 Oct, implemented: P0 complete).** WP-0 ✅ (`scripts/check_run.py`, runs with
`-f diagnose=true`; final run so far: IEEE max prompt 2,899 of 4,096 tokens, 0 truncation suspects,
2 outputs at the cap = 0.03%, HF store 0.61 GB; **re-check when Elliptic runs**) · WP-3 ✅ (`src/obs/jsonl.py`,
audit checks, `missingness.csv`) · WP-1 ✅ (exit 76, poison cases + `errors/`, torn-tail repair, atomic
writes, provenance `fingerprint` + `sessions` in `meta.json`, `TOPIC1_MOCK_FAIL`) · WP-2 ✅
(`StoreUnavailable`, `@retry`, keepalive 🚨 at 3 misses / stop at 6, patient claim, scheduler skips a tick
on a transient outage) · WP-7 ✅ (RUNBOOK "Failures", decision log). 140 tests + smoke pass; smoke case
rows identical to before (110 files, volatile fields excluded). Found on the way: mock GNN
leave-one-out F1 varies between smoke runs on identical inputs (old and new code agree on the same
data), so GNN training is not bit-reproducible across runs; see V12. P1 (WP-4/5/6) not started.


**Status update (4 Oct, P1 safe subset implemented).** Guard rule from the user: nothing may change
results, the running workload or the scope. Done: E7 tracebacks to the run log (file only), E9 event
log `events/<shard>.jsonl` (stage_start/done/incomplete/paused/failed, case_error ≤ 20 per type,
torn_line_repaired, poison_cases_skipped, provenance_mismatch, aborted_bug, shard_claimed,
keepalive_fail, lease_at_risk, quality_warning), E10 masking filter on every log handler, L1 UTC
timestamps, V9 output-collapse warning (log + event only, no notification), E14 embedder lock, E6-lite
runner fail-fast (first 10 cases fail with one non-transport error and none succeed → exit 1; transport
errors never trigger it), E13 Ollama watchdog before each stage attempt + E11 server-log tail saved with
the shard (`src/obs/servers.py`, called from `kaggle/worker.py`, cannot raise), V4 config/profile schema
test (83 checks), V5 explicit integrity gates. **Deliberately not done** (would change results or the
workload): V12 GNN seeding (changes C3 checkpoints), E8 client routing and E6 transport
classification in `_raw_call` (model-call path), V2 write-side validation and the V8 finish-reason
field (change what rows are written), V10 registry de-duplication (changes `all_scores.csv`). Revisit after ✅.

| V12 | M | GNN training not bit-reproducible across runs | `scripts/train_hardening.py`, `src/hardening/gnn.py` | Two smoke runs on identical rows gave leave-one-seed-out F1 0.590 vs 0.603 | Set `torch.manual_seed`, `torch.use_deterministic_algorithms(True)`, fixed thread count, sorted graph order; report seed variance either way | P1 |

---

## 1. Constraints

1. **A push to `main` is a deployment.** The scheduler bundles `HEAD` at each notebook launch. The
   running session is unaffected, and the next one runs whatever is on `main`.
2. **No change may alter a result value.** Prompts, parsing, retry-once-then-abstain
   (`LLMClient.json_call`), seeds, fault plans, `max_tokens` and the context length stay as they are.
   Changes may only affect *which cases get re-run* and *what is recorded and reported*.
   Proof: the mock smoke rows must be identical before and after, ignoring the volatile fields
   (`ts`, `latency_s`, timestamps in `meta.json`).
3. Every behaviour change gets a test, and CI stays green.
4. A parallel session has uncommitted edits to `scripts/orchestrate.py`, `dashboard/app.py`,
   `scripts/smoke_test.sh` and the workflow. Pull before starting, and keep changes to those files
   minimal.
5. Deadline 1 Nov. P0 = before the next notebook launch. P1 = only if cheap, before ~12 Oct.
   P2 = after submission.

## 2. What already works (keep it)

Transport retries (5×, backoff) · parse-fail retried once, then abstention (pre-registered) · one
failed case never stops a run, and it is re-run on resume · one fsync'd JSON line per case · stage retry
2× in-session · exit 75 = paused at the time budget · scheduler halt after 3 no-progress sessions, 🚨
for halt / silent worker / overdue / launch or export failure, 12 h de-dup · workflow `if: failure()`
alert · raw-data integrity gates · case-set QA gate (balance, leakage, overlap, token budget of the
case text) · pydantic output contracts · prompt SHA lock · end-of-run audit (missing cases,
parse-fail, test-tuned thresholds) · paired bootstrap over shared cases only.

## 3. Risk register

Severity: **H** = can corrupt or silently bias thesis numbers · M = can waste GPU quota or days ·
L = diagnosis and hygiene.

### A. Result integrity

| # | Sev | Risk | Where | Failure scenario | Fix | Ph |
|---|---|---|---|---|---|---|
| **V7** | **H** | **Prompts may be silently truncated** | Ollama `OLLAMA_CONTEXT_LENGTH=4096` (`worker.py:120`); QA checks only the case text (`build_cases.py:25`, max 1,200 tokens) | With prompt set v2 the detector and C0 prompts are: system prompt + 4 few-shot case texts + the target case. That is up to 5 × 1,200 tokens, well over 4,096. Ollama then cuts the prompt without raising an error, so the model may not see the instructions or part of the case. This can apply to rows **already logged**. | **Measure first (WP-0):** the share of turns with `in_tok ≥ 3,800` (4,096 minus the 250-token output budget), per condition, role and dataset, from the live rows, plus the count of `truncating input prompt` lines in the Ollama log. Then: **0 turns** → write it down and add an audit check. **≤ 1% of turns** → keep the run; report it as a limitation, with a sensitivity analysis that excludes the affected cases. **> 1%** → stop and decide with the supervisor (raise the context to 8,192 and re-run the affected conditions). Log the decision in `decision_log.md`. | P0 measure |
| **E1** | **H** | Stage marked done with cases missing | `pipeline.py:353`; `run_experiment.py:234-246` | Ollama dies mid-stage. Every remaining case fails and is not written, yet the stage is still marked `done` and the worker never returns to it. | After each run: `errors > max(2, 1% of todo)` → `SystemExit(76)` ("incomplete, resumable"), and the stage is not marked done. Exit 75 (time budget) wins over 76. `queue.run_queue` treats 76 like a failure (retry up to 2×, then outcome `failed`). | P0 |
| **E1b** | M | A "poison" case fails on every attempt | `run_experiment.py:222,230` | One case always times out (e.g. a very long prompt). It is retried every session, and with E1 it can block the stage forever, ending in a halt after 3 sessions. | Append every case failure to `errors/<cond>_<ds>.jsonl` (`case_id`, seed, exception type, message, attempt, worker, UTC time). A case with ≥ 3 recorded failures is skipped, is **not** counted toward the E1 threshold, and is listed as missing with its reason in the audit. Never imputed. | P0 |
| **E3** | H | A torn last line corrupts the next case | `run_experiment.py:207`; `audit_results.py:28` | A kill mid-write leaves a fragment. The next case is appended onto it, both are lost, and the audit crashes on the bad line. | Before appending, truncate a trailing fragment and log it. One tolerant reader (`src/obs/jsonl.py: read_rows`) skips and counts bad lines; it is used by the runner, audit, progress and analysis loaders. | P0 |
| **V1** | H | Resume never checks that old and new rows share the same inputs | `run_experiment.py:163` overwrites `meta.json` | The case set is rebuilt, or a config or model tag changes between sessions. New rows are mixed into the same seed file, and the earlier provenance is lost. | `meta.json` gets a `sessions` list (append only) and records the case-file SHA-256. On resume, compare the case SHA, config SHA, prompt hashes, few-shot SHA and model name/digest with session 1; any mismatch → exit 1 with a clear message. | P0 |
| **V3** | H | Duplicate case rows are undetected | `audit_results.py` counts a set | Two workers on one shard (E5), or a retry, write a case twice; the metrics double-count it. | Audit: duplicates → WARN with a count, and FAIL if the duplicates disagree on `pred`. Loaders keep the first row per (condition, seed, case_id). | P0 |
| **V8** | M | Output truncation is invisible | `max_tokens` 250/300 (`configs/models.yaml`) | A long rationale is cut, the JSON becomes invalid, and the case is counted as a parse-fail or abstention when the real cause is truncation. | Audit (read-only): share of turns with `out_tok ≥ max_tokens`, per condition. P1: record the API's finish reason per turn (a new field; values unchanged). | P0 audit / P1 field |
| V11 | M | Missingness is not reported per comparison | `bootstrap.paired_arrays` silently uses only the shared cases | Faulted or orchestrator conditions lose more cases (longer prompts, more timeouts). The comparison is then on a biased subset, and the thesis doesn't show it. | The audit writes `missingness.csv`: missing cases per condition and seed, with the reason (E1b); for each pre-registered comparison, the number of shared cases and the share dropped. The analysis prints `n_cases` next to every CI (it already returns it). | P0 audit |

### B. Shared state and the pool

| # | Sev | Risk | Where | Failure scenario | Fix | Ph |
|---|---|---|---|---|---|---|
| **E2** | **H** | A transient HF error wipes the control file | `store.py:68-78` | A 429 or 5xx is read as an empty control file. The next write drops the `done` and halt flags, `gpu_log` and `launches`; the scheduler may relaunch a finished profile or lose the weekly GPU-hour log. | `{}` only for `EntryNotFoundError` (404). Other errors: `@retry` 3×, then raise. Writers never write after a failed read. The worker pre-check, dashboard and `claimable` catch the error and skip. | P0 |
| **E4** | H | Non-atomic JSON writes | `state.py:27-31`, `monitor.py:139`, `run_experiment.py:163,240` | A kill mid-write empties the state file, so every stage of the dataset re-runs, including `data`. | `atomic_write_text` (write tmp, fsync, `os.replace`) for state, heartbeat, meta and live files; `load_state` logs a WARNING instead of a silent `pass`. | P0 |
| **E5** | M | Keepalive failures are silent | `queue.py:101` | HF down or the token expired: no heartbeat, so after 45 min another worker may claim the same dataset → duplicates (V3) and last-push-wins. | Count consecutive failures. At 3 (15 min) → one 🚨. At 6 (30 min, before the 45-min expiry) → finish the current stage, stop claiming, release. | P0 |
| R1 | M | HF storage growth | `store.push` every 20 min | Rows carry turns (with few-shot input text) and graph embeddings, about 30–60 KB each, so the final run's rows total ≈ 1–2 GB, and every push re-uploads the seed files that changed. | WP-0: read the current repo size (`-f list=true`). HF's chunk-level dedup should make appends cheap; confirm it. If growth is above ~5 GB per day, push seed files only when they change by > 5%. | P0 measure |
| R2 | L | HF commit rate limits (429) | ~35 commits/h with 2 workers | Rejected commits fail a beat or push. | Covered by `@retry` with backoff (E2). The beat already merges control + live into one commit. | P0 (via E2) |

### C. Model-server resilience

| # | Sev | Risk | Where | Failure scenario | Fix | Ph |
|---|---|---|---|---|---|---|
| E13 | M | A dead Ollama server is never restarted | `worker.py:117-132` starts it once | An OOM or CUDA error (e.g. the 8B judge and the 4B model on one T4) kills `ollama serve`; every in-session retry fails, and the session ends early. | In `run_stage`, before each retry: probe `/api/tags` on every server, restart any dead `ollama serve` (same env), wait for it, and log `server_restarted`. | P1 |
| E8 | M | Dead-server routing; outage alert is weak | `client.py:111-114` round-robin; `monitor.py:103` | One of the two servers dies: half of all calls go to it and wait through retries, and the alert is one ℹ️. | Client marks a server unhealthy after 3 consecutive transport errors and skips it for 60 s (half-open probe). All servers down for 5 min → stop submitting → exit 76 + 🚨. Call semantics unchanged. | P1 |
| E6 | M | Code bugs look like transient errors | `client.py:139`, `run_experiment.py:222,230` | A `KeyError` in an agent fails every case; the stage burns 3 retries. | Retry only transport types (`APIConnectionError`, `APITimeoutError`, `RateLimitError`, `InternalServerError`, `ConnectionError`). In the runner, if the first 10 cases all fail with the same non-transport type → exit 1 at once. | P1 |
| E14 | L | Embedder start-up race | `utterance_graph.py:92-96` | 16 threads see `_EMBEDDER is None` and each load the model (memory spike, download race). | A `threading.Lock` around the lazy load. | P1 |

### D. Observability

| # | Sev | Risk | Fix | Ph |
|---|---|---|---|---|
| E9 | L | No structured log; 100+ `print`s; no shared ids | §5 logging design | P1 |
| E7 | L | Tracebacks lost (`monitor.py:97-104`) | Full traceback at DEBUG to the file; first of each type at ERROR | P1 |
| E10 | M | Secret masking ad hoc (`worker.py:35`; `orchestrate.py` `upload_bundle`, `print_worker_log`, `check_connections`) | One masking `logging.Filter` on every handler | P1 |
| E11 | L | Ollama log lost with the session (`/tmp/ollama*.log`) | Tail → `logs/ollama_<shard>_<g>.log` on each push; feeds V7's truncation count | P1 (WP-0 needs the count once: read at session end) |
| V9 | M | Output collapse not caught live (iterate #1: probabilities collapsed to 4–6 values, 81–98% flagged as fraud) | Heartbeat window: number of distinct `prob` values < 5, or positive rate > 95% / < 5% over 100 cases → WARNING + ℹ️ (informational, no action taken) | P1 |
| L1 | L | Mixed time zones (local in `monitor.py`, UTC in `store.py`) | UTC ISO-8601 `Z` everywhere in logs and events | P1 |

### E. Validation hygiene, testing, operations

| # | Sev | Risk | Fix | Ph |
|---|---|---|---|---|
| V2 | M | Result rows not schema-checked | `CaseResult` pydantic model; P0 validate on read in the audit (FAIL + count); P1 validate before writing (invalid row = case error) | P0/P1 |
| V10 | M | Score registry accumulates duplicates: `report` always re-runs, and rows carry a timestamp, so `merge_registries` de-dup (`scores.py:57`) never matches | Consumers take the latest row per (stage, dataset, condition, seed, metric); merge checks that headers match | P1 |
| V4 | M | Configs/profiles not schema-checked → `KeyError` hours into a session | CI test over every `configs/**/*.yaml` + profile (required keys, name matches file, fault class, case file, known stages) | P1 |
| V5 | L | Integrity gates use `assert` (skipped under `-O`) | Explicit `raise SystemExit` | P1 |
| V6 | L | Environment checked only partly at worker start | `preflight()`: env, model tags, live digest vs `models.yaml` | P2 |
| T1 | M | Error paths are untested end-to-end | Mock client fault injection: `TOPIC1_MOCK_FAIL=rate:0.3`, `die_after:50`, `poison:<case_id>`, `bug:KeyError` (mock backend only, so the real path is untouched); CI runs one smoke stage with `die_after` and expects exit 76, then resume to complete | P0 |
| O1 | M | No alert playbook | RUNBOOK table: each alert / exit code → meaning → what to do | P0 docs |
| E12 | L | Silent `except: pass` in Colab setup | Print the exception type | P2 |

## 4. Policies

**Exit codes**: 0 done · 1 failed (bug, provenance mismatch) · 3 lease held · 75 paused at the
time budget · **76 incomplete, resumable** (cases missing, servers down).

**Error classes**

| Class | Retry | Recorded | Notify |
|---|---|---|---|
| Transport (timeout, refused, 5xx) | 5× backoff in `_raw_call` (unchanged); unhealthy server skipped (E8) | WARNING | — |
| Model output (bad JSON, schema) | once, then abstain (**pre-registered**) | `parse_fail` / `abstained` in the row | heartbeat >5% (existing) |
| Case failure | re-run on resume; poison after 3 (E1b) | `errors/*.jsonl`, ERROR | — |
| Systemic (servers down, many cases failing) | restart server (E13), exit 76, stage retry 2× | `stage_incomplete` event | 🚨 if still failing after the in-session retries |
| Code bug | none: fail fast (E6) | CRITICAL + traceback | ℹ️ stage crash; 🚨 via halt after 3 sessions |
| Provenance mismatch (V1) | none | CRITICAL | 🚨 at once |
| Shared store | `@retry` 3×; never write after a failed read | WARNING → ERROR | 🚨 after 3 keepalive misses |
| Telemetry | none | WARNING | never |

**Missing data**: never imputed. A case is either present or reported missing with a reason;
comparisons use shared cases and report how many were dropped (V11). This goes into the decision
log and the methodology chapter.

## 5. Logging design (WP-5)

`src/obs/log.py`, stdlib only.
- `get_logger(name)`: the current human format (unchanged), UTC, plus the masking filter.
- `bind(**ctx)`: `contextvars` for worker, session, profile, shard, stage, condition, seed; every
  record carries them.
- `event(name, **fields)`: one JSON line in `results_final/events/<shard>.jsonl` (pushed with the
  shard; no new mechanism). Fixed vocabulary: `session_start`, `shard_claimed`, `stage_start`,
  `stage_done`, `stage_incomplete`, `stage_failed`, `case_error` (first 20 per type, then counts),
  `poison_case`, `server_unhealthy`, `server_restarted`, `keepalive_fail`, `lease_lost`,
  `provenance_mismatch`, `quality_warning`, `paused_budget`, `session_end`.
- Levels: DEBUG tracebacks + retry detail (file only) · INFO progress · WARNING recoverable ·
  ERROR case/stage failure · CRITICAL cannot continue.
- Dashboard: per shard, errors this session, last event, last WARNING.
- `print` → logger only in `run_experiment.py`, `pipeline.py`, `src/obs/*`, `kaggle/worker.py`;
  keep the `[tag]` prefixes so existing log searches still match.

## 6. Shared helpers (`src/obs/guard.py`)

| Helper | Behaviour | Used by |
|---|---|---|
| `@retry(on=..., tries=3, backoff=2.0, max_s=60)` | retries only the listed types, WARNING per retry, re-raises the last | store reads/writes/beat/push (E2, R2) |
| `@never_raises(event=..., default=None)` | catches everything, WARNING, failure counter, returns default | notify, dashboard, keepalive, live files, `gpu_stats` (E5 reads the counter) |
| `atomic_write_text(path, text)` | tmp + fsync + `os.replace` | E4 |
| `log_stage(stage, ds)` (P1) | binds context, start/done/failed events, timing, exception → exit code | `pipeline.main` |

Not decorated, on purpose: `_raw_call` / `json_call` (the pre-registered result path) and the
per-case loop (explicit code is clearer).

## 7. Work packages (in order)

| WP | What | Files | Acceptance | Effort |
|---|---|---|---|---|
| **WP-0** measure (read-only, today) | V7 token check, V8, R1 size, Ollama truncation count | new `scripts/check_run.py` (reads rows from the HF store; prints shares per condition/role); run via the workflow `-f diagnose=true` once the other session has committed, otherwise from the user's own terminal with their token | Numbers for V7/V8/R1 in the status log; V7 decision taken and logged | 1 h |
| **WP-3** audit extensions (end-of-run only, zero runtime risk) | V2-read, V3, V7, V8, V11, tolerant reader | `src/eval/audit_results.py`, new `src/obs/jsonl.py` | Tests: torn line, duplicate, disagreeing duplicate, malformed row, truncated-prompt row, missingness table | 2 h |
| **WP-1** result integrity | E1, E1b, E3, E4, V1, T1 | `run_experiment.py`, `pipeline.py`, `src/obs/state.py`, `src/obs/monitor.py`, new `src/obs/guard.py`, `src/llm/client.py` (mock only) | Tests: `die_after` → exit 76, stage not done, resume completes; poison skipped + reported; torn line repaired; interrupted atomic write leaves the old file; changed case file → exit 1. Smoke rows identical (volatile fields excluded) | 3.5 h |
| **WP-2** shared-state safety | E2, E5, R2, `@retry`, `@never_raises`, exit 76 in the queue | `src/obs/store.py`, `src/obs/queue.py`, `guard.py`; `scripts/orchestrate.py` only where `read_control` may now raise | Tests: 404 → `{}`; 500 → retried then raises; `acquire` never writes after a failed read; keepalive 🚨 after 3 failures, stop at 6; queue retries on 76. Dry-run scheduler OK | 2.5 h |
| **WP-7** docs | O1 playbook, exit codes, log locations; decision log: missing-data policy, V7 outcome | `docs/RUNBOOK.md`, `docs/decision_log.md`, CLAUDE.md, HANDOFF | Reviewed by the user | 1 h |
| WP-4 server resilience (P1) | E13, E8, E6, E14 | `kaggle/worker.py`, `src/llm/client.py` (transport layer only), `run_experiment.py`, `utterance_graph.py` | Tests with T1: one server dead → calls go to the other; all dead → 76; `bug:KeyError` → exit 1 after 10 cases | 3 h |
| WP-5 observability (P1) | §5, E7, E10, E11, V9, L1 | new `src/obs/log.py`; runner, pipeline, obs, worker | Tests: masking, event schema, quality warning on a collapsed mock | 4 h |
| WP-6 hygiene (P1) | V2-write, V4, V5, V10, V8-field | `run_experiment.py`, `tests/test_configs.py`, `clean_*.py`, `scores.py` | CI green | 2 h |
| P2 | E12, V6 | Colab, worker | — | — |

**Release procedure (every WP):** pull → tests first (see them fail) → implement → full test suite +
`bash scripts/smoke_test.sh` → smoke rows identical (volatile fields excluded) → commit + push → `gh
workflow run orchestrate.yml -f profile=final -f dry_run=true` → update CLAUDE.md + HANDOFF.
**Rollback:** `git revert` the WP commit; the next launch picks it up. Data is untouched, because every WP is
append-only or read-only on results.

**Order and timing:** WP-0 → WP-3 → WP-1 → WP-2 → WP-7 (≈ 10 h, P0), aiming for the launch after session #3.
WP-4 → WP-5 → WP-6 between sessions only if the run is not near completion; otherwise after ✅.

## 8. Coverage matrix

| Area | Items |
|---|---|
| Error handling | E1, E1b, E2, E5, E6, E8, E13, exit codes, §4 |
| Data validation: inputs | existing gates; V1 provenance; V4/V5 configs and gates; V7 prompt length |
| Data validation: outputs | V2 schema, V3 duplicates, V8 truncation, V9 collapse, V10 registry, V11 missingness |
| Durability | E3, E4, R1 |
| Logging and observability | §5, E7, E9, E10, E11, L1, dashboard line |
| Decorators / helpers | §6 |
| Alerting | §4 notify column; O1 playbook |
| Testing | T1 fault-injecting mock + tests per WP |
| Concurrency | E5, E14, V3, lease settle (existing) |
| Security | E10 masking; notifications carry no case text (existing) |
| Methodology impact | V7 decision, missing-data policy, V11 → decision log + thesis |
| Out of scope | analysis pipeline internals (own session), Colab (P2), AWS (deferred) |

## 9. Implementation check (4 Oct, after P1)

| Item | Status | Where |
|---|---|---|
| E1 incomplete stage → exit 76 | ✅ | `run_experiment.incomplete`, `pipeline.py` |
| E1b poison cases + failure log | ✅ | `run_experiment.py` (`errors/<cond>_<ds>.jsonl`) |
| E2 safe control reads | ✅ | `store.read_control`, `StoreUnavailable`; scheduler skips the tick |
| E3 torn last line | ✅ | `src/obs/jsonl.py` (`repair_tail`, `read_rows`) |
| E4 atomic writes | ✅ state, heartbeat, meta · n/a live/control (uploaded from temp files) | `src/obs/guard.py` |
| E5 keepalive alert / stop | ✅ | `queue.Keepalive` |
| E6 fail fast on bugs | ✅ runner · ⏸ client transport classification (model-call path) | `run_experiment.py` |
| E7 tracebacks | ✅ | `monitor.RunMonitor.error` (file only) |
| E8 dead-server routing in the client | ⏸ after ✅ (model-call path); E13 covers a dead server between stage attempts | — |
| E9 event log | ✅ | `src/obs/log.py` → `events/<shard>.jsonl` |
| E10 secret masking | ✅ | `log.MaskSecrets` on every run/pipeline log handler |
| E11 Ollama log tail | ✅ | `src/obs/servers.save_logs` (worker) |
| E12 Colab silent excepts | ✅ | `colab/00_setup.py`, `colab/run_all.py` |
| E13 Ollama watchdog | ✅ | `src/obs/servers.heal` (worker, before each stage attempt) |
| E14 embedder lock | ✅ | `utterance_graph.get_embedder` |
| V1 provenance on resume | ✅ | `run_experiment.provenance_mismatch`, `meta.json` `fingerprint` + `sessions` |
| V2 row schema | ✅ on read (audit) · ⏸ on write (would change what is written) | `audit_results.row_problem` |
| V3 duplicates | ✅ | `read_rows` + audit |
| V4 config/profile schema | ✅ | `tests/test_configs.py` |
| V5 explicit integrity gates | ✅ | `clean_ieee.py`, `clean_elliptic.py` |
| V6 worker preflight | ⏸ P2 | — |
| V7 prompt truncation | ✅ check + audit rule; IEEE measured 0 suspects; Elliptic pending | `src/eval/truncation.py`, `scripts/check_run.py` |
| V8 output cap | ✅ audit · ⏸ finish-reason field (changes rows) | audit |
| V9 output collapse | ✅ (log + event only) | `monitor._quality_check` |
| V10 registry duplicates | ✅ read-only `latest_scores()` view; `all_scores.csv` unchanged | `src/obs/scores.py` |
| V11 missingness | ✅ | `missingness.csv` (audit) |
| V12 GNN determinism | ⏸ after ✅ (would change C3 checkpoints) | — |
| R1 store size / R2 rate limits | ✅ | `check_run.store_size`, `@retry` on store writes |
| T1 mock fault injection | ✅ | `TOPIC1_MOCK_FAIL` (mock backend only) |
| O1 alert playbook | ✅ | RUNBOOK "Failures" |
| L1 UTC timestamps | ✅ | `log.UTCFormatter` |
| §6 helpers | ✅ `atomic_write_text`, `@retry`, `@never_raises` (store, `gpu_stats`) · `log_stage` done inline in `pipeline.main` (events + exit-code mapping) | `src/obs/guard.py` |
| §5 `print` → logger migration in queue/store/worker | ⏸ cosmetic; masking already covers the run logs, worker `sh()` masks URLs | — |

⏸ = deliberately deferred: it would touch the model-call path, change what rows are written, change
GNN checkpoints (results), or is cosmetic. Revisit after ✅.

### Added 4 Oct (user: store logs for backtracing and transparency)
✅ notebook session log (console + every command's output, masked) → `logs/sessions/`, pushed every 5 min
and at session end (`kaggle/worker.py` `_Tee`, `sh()`, `store.push_logs`) · ✅ scheduler tick logs archived on HF
(`store.append_log`, workflow step "Archive this tick's log") · ✅ permanent copy at completion
(`export_run_logs` → `thesis_results/<p>/run_logs/`). Retention table: RUNBOOK "Log retention".

## 10. Remaining work: what, when, done-when

Dates follow `docs/archive/PARALLEL_EXECUTION_PLAN.md`: IEEE shard done ~7–8 Oct, Elliptic ~9–10 Oct, **✅ ~10 Oct**
(overdue alert 11 Oct), compute freeze **20 Oct**, draft **21 Oct**, submit **1 Nov**. The guard rule stays:
nothing that changes results, the running workload or the scope before ✅.

### R-A. Checks during the run (no code changes)

| # | What | When | How | Done when |
|---|---|---|---|---|
| A1 | Confirm the new code runs on the cloud notebooks | first session after 4 Oct 18:00 IST (session #3, ~19:00) | next morning: `-f dry_run=true`; look for `events/ieee.jsonl`, `meta.json` → `sessions`, no 🚨 | events file exists on HF; progress moving |
| A2 | **V7 prompt-length check on Elliptic** | as soon as Elliptic has rows (~8–9 Oct) | `gh workflow run orchestrate.yml -f profile=final -f diagnose=true` | share of truncation suspects known; rule applied (0 → note · ≤1% → keep + sensitivity · >1% → supervisor); decision-log row filled |
| A3 | Watch for new failure signals | each daily check until ✅ | Telegram; dashboard; `events/<ds>.jsonl` for `stage_incomplete`, `server_restarted`, `quality_warning`, `aborted_bug` | nothing unexplained |
| A4 | Final audit gate | at ✅ (~10 Oct) | `AUDIT.md` + `missingness.csv` in `thesis_results/final/` | verdict PASS/WARN; any FAIL investigated before analysis |

### R-B. After ✅, before the compute freeze (read-only analyses, CPU only)

| # | What | When | How | Done when |
|---|---|---|---|---|
| B1 | **V12 GNN reproducibility check** | 11–13 Oct | new read-only script: retrain the GNN 5× on the final validation graphs with different torch seeds (GitHub runner / laptop, CPU); report mean ± SD of detector F1 and leave-one-out F1. The thesis checkpoints are NOT replaced | variance reported in Ch 5 + Limitations; decision-log row |
| B2 | Missingness in the thesis | 11–13 Oct (with POST_RESULTS Phase B) | `missingness.csv` → one table: missing per condition, shared cases per comparison | `n_cases` printed next to every CI; table in the appendix |
| B3 | Output-cap and truncation note | 11–13 Oct | audit numbers (V7/V8) | one paragraph in Ch 4 (Implementation) + Limitations |
| B4 | Event-log summary for Ch 4 | 12–14 Oct | count events by type (stage retries, server restarts, poison cases) | "run reliability" paragraph: sessions, restarts, retries, cases re-run |

### R-C. Only if a re-run is needed before 20 Oct (otherwise future work)

Apply these **before** any re-run, never in the middle of one, and re-check the mock rows are identical:

| # | What | Effort | Why it waits |
|---|---|---|---|
| C1 | V12 fix: `torch.manual_seed`, deterministic algorithms, fixed threads, sorted graph order | 1 h | changes C3 checkpoints → results |
| C2 | E8 dead-server routing in `LLMClient` | 2 h | model-call path |
| C3 | E6 transport-only retries in `_raw_call` | 1 h | model-call path |
| C4 | V2 validate rows before writing | 1 h | changes which rows are written |
| C5 | V8 finish-reason field per turn | 30 min | adds a field to every row |

If no re-run happens: list C1–C5 in the thesis as future work (Ch 6), with V12's measured variance from B1.

### R-D. After submission (1 Nov), optional

| # | What | Effort |
|---|---|---|
| D1 | V6 worker preflight (env, model tags, live digest vs `models.yaml`) | 1 h |
| D2 | `print` → logger migration in queue/store/worker | 2 h |
| D3 | C1–C5 above, for a public code release | 5 h |

### Owner and tracking
Claude does A1–A4 checks via `gh` and B1–B4 analysis scripts; the user only acts on 🚨 alerts and the
A2 supervisor decision if it is triggered. Every finished row gets a status-log line in CLAUDE.md and
HANDOFF, and a ✅ in §9.
