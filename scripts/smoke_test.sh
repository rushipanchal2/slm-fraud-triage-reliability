#!/usr/bin/env bash
# Full dry run of EVERY stage with the mock model: no GPU, no downloads, no server.
# Covers data -> pilot -> clean -> faults -> GNN hardening -> hardened runs ->
# latency bench -> faithfulness judge -> report -> conclusions -> Plan B gate -> Gemma.
# GitHub Actions runs exactly this on every push.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="${SMOKE_RESULTS:-results_smoke}"
rm -rf "$OUT" data/cases_smoke
python -m src.llm.prompt_lock
P="--profile smoke --results $OUT"
python pipeline.py --stage all $P
python scripts/planb_gate.py --results "$OUT" --dataset mock --gpu-hours-left 10 --gate-date 2099-01-01
python pipeline.py --stage planb $P
python pipeline.py --stage gemma $P
python pipeline.py --stage report $P
test -s "$OUT/CONCLUSIONS.md"
test -s "$OUT/AUDIT.md"
test -s "$OUT/scores/all_scores.csv"
test -s "$OUT/tables/mock/rq2_hardening.csv"
test -s "$OUT/tables/mock/topology.csv"          # orchestrator vs linear (O1, O2a-d)
# analysis pipeline on the mock results (banner-marked; never thesis numbers)
python -m src.analysis.run --profile smoke --results "$OUT" --out "$OUT/analysis" --n-boot 200
test -s "$OUT/analysis/FINDINGS.md" && test -s "$OUT/analysis/SCORECARD.md" && test -s "$OUT/analysis/RESULTS_DRAFT.md"
test -s "$OUT/analysis/figures/F3_mock.png" && test -s "$OUT/analysis/tables/T9.tex"
grep -q "NOT THESIS RESULTS" "$OUT/analysis/FINDINGS.md"
# queue mode: the same pipeline as one dataset shard, then the final phase (merge, conclude, audit)
Q="${OUT}_queue"; rm -rf "$Q"
TOPIC1_SHARD=mock python pipeline.py --stage all --profile smoke --results "$Q"
test ! -e "$Q/CONCLUSIONS.md"                       # shards never conclude
test -s "$Q/pipeline_state_mock.json" && test -s "$Q/scores/all_scores_mock.csv"
python -c "from src.obs.scores import merge_registries; merge_registries('$Q')"
python -m src.eval.conclude --datasets mock --results "$Q" --profile smoke
python -m src.eval.audit_results --profile smoke --results "$Q" --cases-dir data/cases_smoke
test -s "$Q/CONCLUSIONS.md" && grep -q PASS "$Q/AUDIT.md"
# profile `harness` (S hub-and-spoke, R rule guard, O3 review + GNN) on the smoke case sets + GNN checkpoint
if [ "$OUT" = results_smoke ]; then
  H=results_smoke_harness; rm -rf "$H"
  python pipeline.py --stage all --profile smoke_harness
  python -c "from src.obs.scores import merge_registries; merge_registries('$H')"
  python -m src.eval.conclude --datasets mock --results "$H" --profile smoke_harness
  python -m src.eval.audit_results --profile smoke_harness --results "$H" --cases-dir "$H/cases"
  grep -q "15 condition runs expected" "$H/AUDIT.md" && grep -q PASS "$H/AUDIT.md"
  test -s "$H/faithfulness/mock/S2a.json" && test -s "$H/O3d/mock/seed22.jsonl"
  for k in star linear_guard orchestrator_gnn; do grep -q "\"$k\"" "$H/tables/mock/thresholds.json"; done
fi
python -m pytest tests/ -q
echo "SMOKE TEST PASSED  (mock results in $OUT/ -- never report these)"
