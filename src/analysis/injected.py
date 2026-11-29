"""T14: injected-only contrast (secondary, descriptive), pre-registered in docs/decision_log.md
(2026-10-04) before any final result.

The full-matrix contrasts (H2 degradation C2x vs C1, H4 recovery C3x vs C2x) average injected and
healthy cases (injection rate 0.5), which halves a fault's visible effect. Here the subset is the
(case, seed) pairs the harness itself plans to fault: `plan_fault(case_id, class, rate, seed)`
(deterministic, identical for C2x and C3x). Paired by (case, seed); clean-validation thresholds as in
H2/H4; cluster bootstrap over cases. Not a hypothesis: no verdict; H1-H14 are unchanged.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import yaml

from src.analysis.power import mde
from src.eval.bootstrap import paired_bootstrap
from src.faults.harness import plan_fault

ROOT = Path(__file__).resolve().parents[2]
FAULTS = ("a", "b", "c", "d")
SEED = 20261004


def fault_rate(ds: str, f: str, default: float = 0.5) -> float:
    p = ROOT / "configs" / ds / f"c2{f}_{ds}.yaml"
    try:
        return float(yaml.safe_load(p.read_text())["fault"]["rate"])
    except Exception:
        return default


def injected_keys(rows: pd.DataFrame, f: str, rate: float) -> set:
    return {(r.case_id, r.seed) for r in rows.itertuples()
            if plan_fault(r.case_id, f, rate, int(r.seed)).active}


def contrasts(cases: pd.DataFrame, thresholds: Dict[str, Dict[str, float]], datasets: List[str],
              n_boot: int = 2000, rate: Optional[float] = None) -> pd.DataFrame:
    out = []
    for ds in datasets:
        d = cases[cases.dataset == ds]
        th = thresholds.get(ds, {})
        for f in FAULTS:
            c2 = d[d.condition == f"C2{f}"]
            if c2.empty:
                continue
            r = rate if rate is not None else fault_rate(ds, f)
            keys = injected_keys(c2, f, r)
            sub = lambda cond: [x for x in d[d.condition == cond].to_dict("records")
                                if (x["case_id"], x["seed"]) in keys]
            flag = c2[c2.apply(lambda x: (x.case_id, x.seed) in keys, axis=1)].fault_injected
            agree = float(flag.fillna(False).astype(bool).mean()) if len(flag) else float("nan")
            for label, a, b in (("degradation C2 − C1", "C1", f"C2{f}"), ("recovery C3 − C2", f"C2{f}", f"C3{f}")):
                ra, rb = sub(a), sub(b)
                if not ra or not rb or a not in th or b not in th:
                    continue
                for metric in ("f1", "pr_auc"):
                    try:
                        res = paired_bootstrap(ra, rb, th[a], th[b], metric=metric, n_boot=n_boot, seed=SEED)
                    except ValueError:
                        continue
                    out.append({"dataset": ds, "fault": f, "contrast": label, "metric": metric,
                                "Δ (injected only)": res["observed_diff"], "ci_low": res["ci_low"],
                                "ci_high": res["ci_high"], "MDE": mde(res["ci_low"], res["ci_high"]),
                                "cases": res["n_cases"], "case×seed pairs": res["n_rows"],
                                "logged flag agrees": agree})
    return pd.DataFrame(out)


def tables(cases: pd.DataFrame, thresholds: Dict[str, Dict[str, float]], datasets: List[str],
           n_boot: int = 2000) -> Dict[str, tuple]:
    t = contrasts(cases, thresholds, datasets, n_boot)
    if t.empty:
        return {}
    return {"T14": (t, "Injected-only contrasts (secondary, pre-registered 4 Oct; no verdict): "
                       "degradation and recovery on the (case, seed) pairs the harness faulted; "
                       "paired cluster bootstrap 95% CI; MDE = 2.80 × SE.")}
