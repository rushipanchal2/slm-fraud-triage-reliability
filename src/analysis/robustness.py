"""Robustness appendix tables B2-B4 (ERROR_HANDLING_PLAN §B, ULTRAPLAN v7 WP7). Read-only.

Inputs are the files the scheduler exports with the run (thesis_results/<profile>/run_logs/: missingness.csv,
events/<ds>.jsonl, meta/<COND>_<ds>.json) and the automatic audit (thesis_results/<profile>/audit.json).
No headline number is changed; each table is an appendix table.

  TB2  missingness: cases expected / present / missing per dataset and stage family; paired comparisons that
       dropped cases (the 4 Oct missing-data policy).
  TB3  output cap and prompt truncation (audit checks V7/V8) per condition.
  TB4  run reliability: stage starts / completions / failures / pauses, keep-alive failures, quality warnings,
       per dataset; code commits, model digests and wall-clock span from the per-condition run metadata.
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

import pandas as pd


def _family(cond: str) -> str:
    m = re.match(r"^([A-Z]\d)", cond)
    return m.group(1) if m else cond


def missingness(run_logs: Path) -> pd.DataFrame:
    p = Path(run_logs) / "missingness.csv"
    if not p.exists():
        return pd.DataFrame()
    rows = list(csv.DictReader(p.open(encoding="utf-8")))
    agg: Dict[tuple, Dict[str, int]] = defaultdict(lambda: Counter())
    for r in rows:
        if r["kind"] == "run":
            k = (r["dataset"], _family(r["condition"]), "runs (condition × seed)")
            agg[k]["units"] += 1
            agg[k]["expected"] += int(r["n_cases"] or 0)
            agg[k]["present"] += int(r["present"] or 0)
            agg[k]["missing"] += int(r["missing"] or 0)
            agg[k]["with failure record"] += int(r["with_failure_record"] or 0)
        else:
            k = (r["dataset"], r["condition"], "paired comparison")
            agg[k]["units"] += 1
            agg[k]["expected"] += int(r["n_cases"] or 0)
            agg[k]["present"] += int(r["present"] or 0)
            agg[k]["missing"] += int(r["missing"] or 0)
    out = [{"dataset": ds, "what": what, "kind": kind, **dict(c),
            "missing %": round(100 * c["missing"] / c["expected"], 2) if c["expected"] else None}
           for (ds, what, kind), c in sorted(agg.items())]
    return pd.DataFrame(out)


def truncation(audit_path: Path) -> pd.DataFrame:
    p = Path(audit_path)
    if not p.exists():
        return pd.DataFrame()
    rows = []
    for i in json.loads(p.read_text()).get("issues", []):
        chk = i.get("check", "")
        m = re.match(r"(\d+) output\(s\) hit the max_tokens cap", chk)
        if m:
            rows.append({"dataset": i["dataset"], "condition": i["condition"], "check": "V8 output at max_tokens",
                         "count": int(m.group(1)), "level": i["level"]})
        elif "truncation" in chk:
            rows.append({"dataset": i["dataset"], "condition": i["condition"], "check": "V7 prompt truncation",
                         "count": chk, "level": i["level"]})
    if not rows:
        rows.append({"dataset": "all", "condition": "all", "check": "V7/V8", "count": 0, "level": "none"})
    if not any(r["check"].startswith("V7") for r in rows):
        rows.append({"dataset": "all", "condition": "all", "check": "V7 prompt truncation (> 0 turns near the "
                     "4,096-token context)", "count": 0, "level": "none"})
    return pd.DataFrame(rows)


def _ts(s):
    try:
        return dt.datetime.fromisoformat(str(s).replace("Z", "+00:00")).replace(tzinfo=None)
    except Exception:
        return None


def reliability(run_logs: Path) -> pd.DataFrame:
    run_logs = Path(run_logs)
    rows = []
    for ev in sorted((run_logs / "events").glob("*.jsonl")):
        ds = ev.stem
        events = [json.loads(line) for line in ev.read_text().splitlines() if line.strip()]
        c = Counter(e.get("event") for e in events)
        fails = Counter(f"{e.get('stage')}: {e.get('type')}" for e in events if e.get("event") == "stage_failed")
        warns = Counter(e.get("condition") for e in events if e.get("event") == "quality_warning")
        metas = [json.loads(p.read_text()) for p in sorted((run_logs / "meta").glob(f"*_{ds}.json"))]
        starts = [t for t in (_ts(m.get("started")) for m in metas) if t]
        ends = [t for t in (_ts(m.get("finished")) for m in metas) if t]
        rows.append({
            "dataset": ds,
            "workers": ", ".join(sorted({e.get("worker") or "?" for e in events if e.get("event") == "shard_claimed"})),
            "shard claims": c.get("shard_claimed", 0), "stage starts": c.get("stage_start", 0),
            "stages done": c.get("stage_done", 0), "stage failures": c.get("stage_failed", 0),
            "failure types": "; ".join(f"{k} ×{v}" for k, v in fails.items()) or "—",
            "stage pauses (quota/time)": c.get("stage_paused", 0), "keep-alive failures": c.get("keepalive_fail", 0),
            "quality warnings": "; ".join(f"{k} ×{v}" for k, v in warns.items()) or "—",
            "condition runs": len(metas),
            "code commits used": len({m.get("git_commit") for m in metas if m.get("git_commit")}),
            "model digests": "; ".join(sorted({f"{m.get('model', {}).get('name')}={str(m.get('model_digest_live'))[:12]}"
                                               for m in metas})),
            "first run start": min(starts).strftime("%Y-%m-%d %H:%M") if starts else None,
            "last run end": max(ends).strftime("%Y-%m-%d %H:%M") if ends else None,
        })
    return pd.DataFrame(rows)


def gnn_retrains(folder: Path) -> pd.DataFrame:
    """B1: detector quality across retrains (seeds only). Files: <arch>_seed<s>.json (retrains) and
    detector_eval_<arch>.json (the thesis run, seed 0). Mean ± SD over the retrains; thesis value beside."""
    rows = []
    for ds_dir in sorted(p for p in Path(folder).glob("*") if p.is_dir()):
        runs: Dict[tuple, List[float]] = defaultdict(list)
        thesis: Dict[tuple, float] = {}
        seen: set = set()
        for f in sorted(ds_dir.glob("*.json")):
            r = json.loads(f.read_text())
            arch = r.get("arch", "?")
            m = re.match(r"^(\w+)_seed(\d+)$", f.stem)
            vals = {}
            for det in ("gnn", "mlp", "heuristic"):
                q = (r.get(det) or {}).get("test_overall")
                if q:
                    vals[(det if det != "gnn" else arch, "test F1")] = q["f1"]
                    vals[(det if det != "gnn" else arch, "false isolation (agent)")] = q["false_isolation_rate_agent"]
            lofo = [v.get("f1") for v in (r.get("leave_one_fault_out") or {}).values() if isinstance(v, dict)]
            if lofo:
                vals[(arch, "leave-one-fault-out F1 (mean)")] = float(sum(lofo) / len(lofo))
            seed = m.group(2) if m else "0"
            for k, v in vals.items():
                if k[0] in ("mlp", "heuristic"):          # ablations: same seed + data in the sage and gcn runs
                    if (k, seed) in seen:
                        continue
                    seen.add((k, seed))
                if m:
                    runs[k].append(v)
                else:
                    thesis[k] = v
        for (det, metric), vs in sorted(runs.items()):
            s = pd.Series(vs, dtype=float)
            rows.append({"dataset": ds_dir.name, "detector": det, "metric": metric, "n retrains": len(vs),
                         "mean": round(s.mean(), 3), "SD": round(s.std(ddof=1), 3) if len(vs) > 1 else None,
                         "min": round(s.min(), 3), "max": round(s.max(), 3),
                         "thesis run (seed 0)": round(thesis[(det, metric)], 3) if (det, metric) in thesis else None})
    return pd.DataFrame(rows)


def tables(root: Path, profile: str) -> Dict:
    base = Path(root) / "thesis_results" / profile
    out = {}
    t1 = gnn_retrains(base / "robustness" / "gnn_retrains")
    if len(t1):
        out["TB1"] = (t1, "GNN reproducibility: fault-detector quality over retrains with different seeds (no tuning; "
                          "same validation/test graphs; thesis checkpoints unchanged; appendix; robustness B1).")
    t2 = missingness(base / "run_logs")
    if len(t2):
        out["TB2"] = (t2, "Missing data (policy of 4 Oct): cases expected, present and missing per stage family, and "
                          "per paired comparison (appendix; robustness B2).")
    t3 = truncation(base / "audit.json")
    if len(t3):
        out["TB3"] = (t3, "Output cap (max_tokens = 250) and prompt-truncation checks from the automatic audit "
                          "(V7/V8; appendix; robustness B3).")
    t4 = reliability(base / "run_logs")
    if len(t4):
        out["TB4"] = (t4, "Run reliability from the event log and per-condition run metadata (appendix; "
                          "robustness B4).")
    return out
