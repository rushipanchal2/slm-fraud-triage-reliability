"""Plan B (orchestrator) go/no-go gate -- HB v3 §10.3, re-dated for the 1 Nov 2026 deadline.

All three must be green, otherwise the orchestrator becomes future work:
  1. the fault stage (C2) finished on or before the gate date (default 14 Oct 2026)
  2. at least --min-gpu-hours of GPU time remain after the Plan A matrix
  3. hardening is not blocked: every C2*val run exists for IEEE

The worst fault class (largest F1 degradation vs C1 in the IEEE linear arm) is
chosen for the single O2 condition, as HB v3 §10.4 specifies.

  python scripts/planb_gate.py --gpu-hours-left 6
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--dataset", default="ieee")
    ap.add_argument("--gate-date", default="2026-10-14")
    ap.add_argument("--gpu-hours-left", type=float, required=True)
    ap.add_argument("--min-gpu-hours", type=float, default=3.0)
    args = ap.parse_args()

    res = Path(args.results)
    from src.obs.state import load_state
    state = load_state(res)
    f_done = state.get(f"faults:{args.dataset}", {})
    gate_day = dt.date.fromisoformat(args.gate_date)
    finished = (dt.date.fromisoformat(f_done["at"][:10]) if f_done.get("status") == "done" else None)
    checks = {
        "faults_done_by_gate_date": bool(finished and finished <= gate_day),
        "gpu_hours_available": args.gpu_hours_left >= args.min_gpu_hours,
        "hardening_not_blocked": all(list((res / f"C2{f}val" / args.dataset).glob("seed*.jsonl"))
                                     for f in "abcd"),
    }
    worst = None
    fti = res / "tables" / args.dataset / "fault_to_impact.csv"
    if fti.exists():
        import pandas as pd
        df = pd.read_csv(fti)
        if "degradation_f1_vs_c1" in df and len(df):
            worst = str(df.sort_values("degradation_f1_vs_c1", ascending=False).iloc[0].fault_class)
    checks["worst_fault_known"] = worst is not None
    decision = "green" if all(checks.values()) else "red"
    out = {"decision": decision, "checks": checks, "worst_fault": worst,
           "faults_finished": str(finished), "gate_date": args.gate_date,
           "gpu_hours_left": args.gpu_hours_left, "evaluated": dt.datetime.now().isoformat()}
    (res / "planb_gate.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    if decision == "red":
        print("\nPlan B -> FUTURE WORK. Use the HB v3 §10.5 paragraph (in your own words).")


if __name__ == "__main__":
    main()
