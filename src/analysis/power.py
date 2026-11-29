"""Minimum detectable effect (MDE), pre-registered in docs/decision_log.md (2026-10-04).

For a difference-type estimate with a 95% bootstrap CI: SE = (CI high − CI low) / 3.92 and
MDE = 2.80 × SE (80% power, two-sided α = 0.05). An INCONCLUSIVE verdict is then read as "the study
could detect effects of at least MDE; none of that size was found", never as "no effect".
Recovery share (H4) and κ (H11) get no MDE. T15 lists every eligible finding with its MDE.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import pandas as pd

Z_SUM = 2.80                 # z(0.975) + z(0.80) = 1.96 + 0.84
CI_WIDTH_IN_SE = 3.92        # a 95% CI spans 2 × 1.96 standard errors
KINDS = {"paired_diff", "faith_diff", "window_diff"}


def mde(ci_low, ci_high) -> Optional[float]:
    if ci_low is None or ci_high is None or pd.isna(ci_low) or pd.isna(ci_high):
        return None
    return Z_SUM * (float(ci_high) - float(ci_low)) / CI_WIDTH_IN_SE


def table(findings: List[Dict], spec: Dict) -> pd.DataFrame:
    kind = {h["id"]: h["kind"] for h in spec.get("hypotheses", [])}
    rows = []
    for f in findings:
        if kind.get(f.get("base")) not in KINDS or f.get("estimate") is None:
            continue
        m = mde(f.get("ci_low"), f.get("ci_high"))
        if m is None:
            continue
        rows.append({"id": f["id"], "dataset": f.get("dataset"), "metric": f.get("metric"),
                     "estimate": f["estimate"], "ci_low": f["ci_low"], "ci_high": f["ci_high"],
                     "MDE": m, "verdict": f.get("verdict"),
                     "reading": ("effect detected (CI excludes 0)" if (f["ci_low"] > 0 or f["ci_high"] < 0)
                                 else f"no effect ≥ {m:.3f} found")})
    return pd.DataFrame(rows)


def tables(findings: List[Dict], spec: Dict) -> Dict[str, tuple]:
    t = table(findings, spec)
    if t.empty:
        return {}
    return {"T15": (t, "Minimum detectable effect per difference-type finding (MDE = 2.80 × SE, "
                       "SE = CI width / 3.92; pre-registered 4 Oct).")}
