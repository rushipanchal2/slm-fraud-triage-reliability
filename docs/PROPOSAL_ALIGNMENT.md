# Proposal alignment check (4 Oct 2026)

> **Doc status:** reference — mapping source; live status in project/promises.yaml (UI → Proposal tracker)

Source: submitted research proposal (17 Aug 2026, Turnitin ID 287848807), checked page by page against
the running final experiment (`final` profile, tag `final-v2`) and the analysis code.
**Deadline: 1 Nov 2026, extended to 11 Nov 2026** (31 Oct update; compute frozen 31 Oct; thesis draft v1 on 1 Nov); the proposal's 17 Aug – 1 Dec schedule
(§9, Table 5, Figure 3) is superseded and is reported as a deviation.

✅ aligned · ⚠️ deviation (justified, logged; must appear in Ch 3/4 "Deviations") · 🔧 fixed today · 👤 needs the student

## 1. Research questions and objectives
| Proposal | What the study does | Status |
|---|---|---|
| RQ1: which MAST class causes the largest loss in PR-AUC, F1, precision, recall **and** faithfulness, **relative to a single-SLM baseline** | `fault_to_impact.csv` has every metric vs C0 and vs C1 with CIs; ranking with tiers (H3). The thesis tables only showed the H2 test (vs C1, F1) → **T13 added**: loss vs C0 on all four metrics + faithfulness, C1 alongside | 🔧 |
| RQ2: meaningful recovery, latency overhead, healthy-agent false-isolation, on constrained hardware | H4 (≥25% of lost F1, CI > 0), H6 (false isolation, precision), latency on vs off; Qwen3-4B 4-bit on a 16 GB T4 | ✅ |
| Objective 1: balanced serialised case sets, top-k features, k-hop subgraphs | IEEE top-25 by LightGBM gain; Elliptic 2-hop, cap 8, no neighbour labels; seeds fixed | ✅ |
| Objective 2: single-SLM baseline + 3-agent LangGraph pipeline, full utterance logging | C0, C1; LangGraph StateGraph; every turn logged + utterance graph | ✅ |
| Objective 3: harness with the MAST categories, fault-to-impact map | Exactly Table 2's four injectable faults (a)–(d); one class per condition | ✅ |
| Objective 4: GNN hardening, ΔF1, false isolation, latency | GraphSAGE (GCN alternative), isolate + re-run, held-out fault types and seeds (risk 3) | ✅ |

## 2. Design (§7)
| Proposal | Implementation | Status |
|---|---|---|
| Table 3: C0, C1, C2a–d, C3a–d on both datasets, ≥3 seeds | All on both datasets, 3 seeds (11, 22, 33) | ✅ |
| ~1,000 fraud + 1,000 legitimate per dataset (§7.3) | 600 test (300/300), 200 fault-matrix subset, 200 val | ⚠️ throughput on free GPUs (log 3 Oct) → wider CIs; supervisor confirmation requested (P5 e-mail) |
| Strictly sequential pipeline (§6 architectural scope) | Core unchanged; **O1/O2a–d "chain + supervisor review"** added as an extension (2 seeds); true hub-and-spoke S1/S2a–d planned in profile `harness` (decision log 5 Oct) | ⚠️ supplementary "Topology" results, never replacing RQ1/RQ2; supervisor confirmation requested |
| Gemma 3 4B secondary backbone | G0/G1 (C0/C1 on Gemma), 1 seed | ⚠️ robustness check only; 1 seed stated as a limitation (§6 promises ≥3 seeds for evaluation) |
| 4-bit AWQ-style quantisation; Ollama **and vLLM** | GGUF Q4_K_M via Ollama only | ⚠️ free T4 serving; AWQ cited as background |
| ReAct-style reasoning-then-answer (Yao et al.) | Reasoning field then JSON answer, **no tools/actions** | ⚠️ describe as "reasoning-then-answer JSON contract"; drop the ReAct citation (REFERENCES §D) |
| MiniLM embeddings; mpnet "if richer features are needed" | MiniLM | ⚠️ conditional upgrade not run (see §4 rule) |
| XG-Guard token-level features "only if sentence-level prove insufficient" | Not run | ⚠️ same rule (§4) |
| Gradient-boosted reference on the full IEEE-CIS table | Done (true prevalence) + **same-case LightGBM** (supervisor review, T10) | ✅ (extended) |
| Single config per experiment, recomputable from logs | Generated configs, JSONL logs, scores registry, provenance check | ✅ |
| Prompt regression tests (Promptfoo) | SHA-256 prompt lock checked in CI on every push | ⚠️ equivalent guard, different tool |
| Logging via CSV/W&B | JSONL + CSV registry in a private HF dataset; no W&B | ⚠️ minor |
| Table 4 metrics: PR-AUC, F1/P/R at tuned threshold, faithfulness (RAGAS + judge rubric + human spot-check), detector P/R, false isolation, ΔF1, latency | All implemented; threshold on clean val only; κ on 50 blind labels | ✅ |
| Mean ± SD across seeds (§7.1) | T1 mean ± SD; plus bootstrap CIs | ✅ |

## 3. Ethics, integrity, schedule
| Proposal | Status |
|---|---|
| "Research-ethics procedures completed **before any data work**" (§8) | 👤 decision log says "submitted"; the approval reference/date is missing. Data work started 3 Oct. **Find the approval e-mail now**; if approval is still pending, tell the supervisor this week |
| Report all results honestly, incl. negative / ambiguous (declaration) | ✅ pre-registered H1–H14 with INCONCLUSIVE verdicts; iterate numbers never used |
| AI-assistance disclosure | 👤 appendix in the thesis (planned) |
| Schedule 17 Aug – 1 Dec | ⚠️ superseded: submit 1 Nov (decision log 3 Oct) |

## 4. Rules fixed today (before any final result), also in `docs/decision_log.md`
1. **RQ1 is answered from T13** (loss vs C0 on PR-AUC, F1, precision, recall, faithfulness, with CIs), as
   the proposal words it; H2/H10 (vs C1) stay the pre-registered inferential tests and H3 gives the ranking tiers.
2. **Conditional upgrades** (mpnet embeddings, XG-Guard token features) are not run inside the 1 Nov timeline.
   If H5/H6 show the sentence-level detector is insufficient (H5 NOT SUPPORTED or H6 thresholds missed), that is
   reported as a finding, and the upgrades are future work.
3. Orchestrator and Gemma results are reported as supplementary; no RQ1/RQ2 conclusion rests on them.

## 5. Are we on track to conclude the thesis?
Yes, if three things happen: (1) the final run completes (expected ✅ ~10 Oct; within each dataset
the core C0–C3 run before the orchestrator and Gemma), (2) the ethics approval is confirmed, (3) Ch 2–4 are written before results arrive. Every RQ1/RQ2
quantity the proposal promises is produced automatically by the analysis (T1–T13, F1–F14).
