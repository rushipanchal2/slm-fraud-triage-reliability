"""T18: class (a) parse-fail sensitivity (post hoc, decision log 6 Oct 2026).

The final audit failed only on parse-fail > 10% in the class (a) conditions (C2a, C2aval, C3a, O2a): the
under-specified prompt makes the faulted agent emit invalid JSON, a fault effect already seen in iterate #1.
The student decided (6 Oct) to treat it as a fault effect and report the class (a) findings twice: as
pre-registered (all rows) and with every row whose pipeline had a parse failure removed. Same evaluator, same
rules, same bootstrap; only the input rows differ. Descriptive: the pre-registered verdicts stay the headline.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import pandas as pd

FAULT = "a"


def tables(cases: pd.DataFrame, results: Path, datasets: List[str], spec: Dict,
           findings: List[Dict]) -> Dict:
    from src.analysis.inference import evaluate
    if not len(cases) or "parse_fail" not in cases:
        return {}
    pf = cases["parse_fail"].fillna(False).astype(bool)
    if not pf.any():
        return {}
    alt = evaluate(cases[~pf].reset_index(drop=True), results, datasets, spec)
    base = {(f["id"], f["dataset"]): f for f in findings if f.get("fault") == FAULT}
    dropped = cases[pf].groupby(["dataset", "condition"]).size().to_dict()
    rows = []
    for f in alt:
        if f.get("fault") != FAULT or (f["id"], f["dataset"]) not in base:
            continue
        b = base[(f["id"], f["dataset"])]
        ci = lambda x: ("—" if x.get("estimate") is None else f"{x['estimate']:+.3f}" + (
            "" if x.get("ci_low") is None else f" [{x['ci_low']:+.3f}, {x['ci_high']:+.3f}]"))
        rows.append({"id": f["id"], "dataset": f["dataset"], "metric": f.get("metric"),
                     "pre-registered (all rows)": ci(b), "verdict": b["verdict"],
                     "parse-fail rows removed": ci(f), "verdict (sensitivity)": f["verdict"],
                     "n (sensitivity)": f.get("n"), "same verdict": b["verdict"] == f["verdict"]})
    if not rows:
        return {}
    note = "; ".join(f"{ds} {c}: {n}" for (ds, c), n in sorted(dropped.items()))
    return {"T18": (pd.DataFrame(rows),
                    "Class (a) findings with parse-fail rows removed (post hoc sensitivity, 6 Oct; headline = "
                    f"pre-registered). Rows removed: {note}.")}
