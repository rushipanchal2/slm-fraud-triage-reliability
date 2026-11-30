"""Tidy per-case table of a results folder (one row per case x condition x seed).

Reads <results>/<COND>/<ds>/seed*.jsonl (turn logs and graphs dropped) and the clean-validation
thresholds that src.eval.report wrote to <results>/tables/<ds>/thresholds.json.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from src.eval.report import CLEAN_OF, TOPO
from src.obs.jsonl import read_rows

COND_RE = re.compile(r"^(C[0-3][a-d]?|O[1-3][a-d]?|G[01]|S[12][a-d]?|R[12][a-d]?)(val)?$")
# harness profile (supplementary, not run): topology keys in results_harness/tables/<ds>/thresholds.json. Kept here, not in
# src.eval.report.TOPO, so the `final` report stage and its thresholds.json are untouched.
HARNESS_TOPO = {"S1": "star", "R1": "linear_guard",
                **{f"S2{f}": "star" for f in "abcd"}, **{f"R2{f}": "linear_guard" for f in "abcd"},
                **{f"O3{f}": "orchestrator_gnn" for f in "abcd"}}
TOPO_ALL = {**TOPO, **HARNESS_TOPO}
KEEP = ["case_id", "dataset", "label", "prob", "pred", "time_key", "fault_class", "fault_agent",
        "fault_injected", "isolated_agent", "reinvoked_agent", "abstained", "incomplete",
        "parse_fail", "n_calls", "in_tok", "out_tok", "latency_s"]


def conditions(results: Path, ds: str) -> List[str]:
    return sorted(p.parent.name for p in results.glob(f"*/{ds}")
                  if COND_RE.match(p.parent.name) and list(p.glob("seed*.jsonl")))


def load_cases(results: Path | str, datasets: List[str]) -> pd.DataFrame:
    results = Path(results)
    rows = []
    for ds in datasets:
        for cond in conditions(results, ds):
            for f in sorted((results / cond / ds).glob("seed*.jsonl")):
                seed = int(f.stem.replace("seed", ""))
                for r in read_rows(f, drop=("graph", "turns"))[0]:   # torn lines skipped, first row per case
                    row = {k: r.get(k) for k in KEEP}
                    row.update(dataset=ds, condition=cond, seed=seed,
                               base=cond.replace("val", ""), split="val" if cond.endswith("val") else "test")
                    rows.append(row)
    df = pd.DataFrame(rows, columns=KEEP + ["condition", "seed", "base", "split"])
    if len(df):
        df["label"] = df["label"].astype(int)
        df["prob"] = df["prob"].astype(float)
    return df


def _expected(ds: str, cond: str, results: Path, cases_dir: Optional[Path],
              seeds_override: Optional[str]) -> Optional[tuple]:
    """(n cases per seed, seeds) a condition should have, from its generated config + case file; None if unknown."""
    import yaml
    cfg = Path(__file__).resolve().parents[2] / "configs" / ds / f"{cond.lower()}_{ds}.yaml"
    if not cfg.exists():
        return None
    c = yaml.safe_load(cfg.read_text()) or {}
    seeds = ([int(x) for x in str(seeds_override).split(",")] if seeds_override else c.get("seeds") or [])
    name = Path(str(c.get("cases", ""))).name
    for d in [cases_dir, results / "cases"]:
        if d is not None and name and (Path(d) / name).exists():
            with open(Path(d) / name) as fh:
                return sum(1 for line in fh if line.strip()), sorted(seeds)
    return None


def drop_incomplete(df: pd.DataFrame, results: Path | str, cases_dir: Optional[Path] = None,
                    seeds_override: Optional[str] = None) -> tuple:
    """Keep only complete conditions (missing-data policy, decision log 4 Oct): every expected seed present and
    each seed missing at most max(2, 1%) of its cases. A condition still running (e.g. O2b at 23/200 in the
    interim of 5 Oct) is dropped, so its verdict reads "prerequisite missing" instead of resting on a partial
    run. Conditions whose config or case file is unknown are kept. Returns (df, {"<ds>/<cond>": reason})."""
    dropped: Dict[str, str] = {}
    if not len(df):
        return df, dropped
    results = Path(results)
    keep = pd.Series(True, index=df.index)
    for (ds, cond), sub in df.groupby(["dataset", "condition"]):
        exp = _expected(ds, cond, results, cases_dir, seeds_override)
        if exp is None:
            continue
        n, seeds = exp
        per_seed = sub.groupby("seed")["case_id"].nunique().to_dict()
        lost = [s for s in seeds if s not in per_seed]
        short = {s: k for s, k in per_seed.items() if n - k > max(2, 0.01 * n)}
        if lost or short:
            got = ", ".join(f"seed {s}: {k}/{n}" for s, k in sorted(per_seed.items()))
            dropped[f"{ds}/{cond}"] = f"incomplete ({got}{'; missing seeds ' + str(lost) if lost else ''})"
            keep &= ~((df.dataset == ds) & (df.condition == cond))
    return df[keep].reset_index(drop=True), dropped


def thresholds(results: Path | str, ds: str) -> Dict[str, float]:
    """condition -> clean-validation threshold (by topology), as fixed by src.eval.report."""
    p = Path(results) / "tables" / ds / "thresholds.json"
    th = json.loads(p.read_text()) if p.exists() else {}
    out = {}
    for cond, topo in TOPO_ALL.items():
        if topo in th:
            out[cond] = float(th[topo]["threshold"])
            out[cond + "val"] = out[cond]
    return out


def threshold_sources(results: Path | str, ds: str) -> Dict[str, str]:
    p = Path(results) / "tables" / ds / "thresholds.json"
    return {k: v.get("source", "") for k, v in (json.loads(p.read_text()) if p.exists() else {}).items()}


def rows_of(df: pd.DataFrame, ds: str, cond: str, ids: Optional[set] = None) -> List[dict]:
    sub = df[(df.dataset == ds) & (df.condition == cond)]
    if ids is not None:
        sub = sub[sub.case_id.isin(ids)]
    return sub.to_dict("records")


def save(df: pd.DataFrame, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        df.to_parquet(out, index=False)
        return out
    except Exception:                       # pyarrow missing: still leave a usable table
        alt = out.with_suffix(".csv.gz")
        df.to_csv(alt, index=False)
        return alt


__all__ = ["load_cases", "drop_incomplete", "thresholds", "threshold_sources", "rows_of", "conditions", "save",
           "CLEAN_OF", "TOPO", "TOPO_ALL", "HARNESS_TOPO"]
