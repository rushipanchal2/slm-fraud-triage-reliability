"""Live progress of one dataset shard: every planned stage and every condition x seed.

Built from local files only (case sets + seed*.jsonl line counts + stage state), so it is
cheap enough to refresh every few minutes. The worker uploads it as
live/<profile>/<shard>.json; the dashboard Space renders it. Counts and names only.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List

from src.eval.audit_results import expected
from src.obs.state import load_state


def _count(p: Path) -> int:
    try:
        with p.open() as fh:
            return sum(1 for line in fh if line.strip())
    except OSError:
        return 0


def shard_progress(results: Path, cases_dir: Path, ds: str, stages: List[str],
                   seeds_override=None) -> Dict:
    state = load_state(results)
    stage_rows = []
    for st in stages:
        stage_rows.append({"stage": st,
                           "status": "done" if state.get(f"{st}:{ds}", {}).get("status") == "done"
                           else "pending"})
    conds, done_all, total_all = [], 0, 0
    for e in expected(ds, stages, seeds_override):
        n = _count(cases_dir / e["cases"])
        for seed in e["seeds"]:
            d = _count(results / e["condition"] / ds / f"seed{seed}.jsonl")
            conds.append({"condition": e["condition"], "seed": seed, "done": min(d, n) if n else d,
                          "total": n})
            done_all += min(d, n) if n else d
            total_all += n
    # first non-done stage is the one running (or next)
    for r in stage_rows:
        if r["status"] != "done":
            r["status"] = "running"
            break
    mon = sorted((results / "monitor").glob(f"*_{ds}.json"), key=lambda p: p.stat().st_mtime)
    current = {}
    if mon:
        try:
            h = json.loads(mon[-1].read_text())
            current = {k: h.get(k) for k in ("condition", "seed", "status", "done", "total", "pct",
                                              "calls_per_s", "eta_min")}
        except ValueError:
            pass
    return {"shard": ds, "updated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "stages": stage_rows, "conditions": conds, "cases_done": done_all,
            "cases_total": total_all, "current": current}
