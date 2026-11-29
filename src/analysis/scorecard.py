"""Multi-criteria scorecard per pipeline design (docs/ANALYSIS_PIPELINE_PLAN.md §4).

Designs: Single (C0), Linear (C1 / C2x), Linear+GNN (C1 / C3x), Orchestrator (O1 / O2x).
Dimensions (95% bootstrap CI over cases): detection (clean PR-AUC), robustness (mean F1 retained
under faults), recovery (mean share of lost F1 recovered vs C2x), faithfulness (claim-level),
cost (median latency per case; calls per case reported). No weighted composite as the headline:
ranks per dimension with CI ties, plus the Pareto front. An equal-weight min-max composite is
computed for the appendix only (sensitivity).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.analysis.load import rows_of, thresholds
from src.eval.bootstrap import fast_metric
from src.eval.metrics import detection_metrics

DESIGNS = {
    "Single":       {"clean": "C0", "faulted": None},
    "Linear":       {"clean": "C1", "faulted": "C2{f}"},
    "Linear+GNN":   {"clean": "C1", "faulted": "C3{f}"},
    "Orchestrator": {"clean": "O1", "faulted": "O2{f}"},
}
DIMENSIONS = [("detection", "higher"), ("robustness", "higher"), ("recovery", "higher"),
              ("faithfulness", "higher"), ("latency_s", "lower")]
FAULTS = ["a", "b", "c", "d"]


def _arrays(rows: List[dict]):
    return (np.array([r["case_id"] for r in rows]), np.array([r["label"] for r in rows]),
            np.array([r["prob"] for r in rows], dtype=float))


def _ci(vals: np.ndarray, alpha=0.05):
    v = vals[~np.isnan(vals)]
    if not len(v):
        return (float("nan"), float("nan"))
    lo, hi = np.percentile(v, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


class Scorer:
    def __init__(self, cases: pd.DataFrame, results: Path, ds: str, n_boot=1000, seed=20261004):
        self.df, self.results, self.ds = cases, Path(results), ds
        self.thr = thresholds(results, ds)
        self.n_boot, self.rng = n_boot, np.random.default_rng(seed)

    def _rows(self, cond):
        return rows_of(self.df, self.ds, cond)

    def _metric_by_case(self, cond, metric):
        """Return (case ids, function(selected case ids) -> metric) for one condition."""
        rows = self._rows(cond)
        if not rows:
            return None
        cid, y, p = _arrays(rows)
        t = self.thr.get(cond, 0.5)
        index = {}
        for i, c in enumerate(cid):
            index.setdefault(c, []).append(i)

        def f(ids):
            idx = np.concatenate([index[c] for c in ids if c in index]) if len(ids) else np.array([], int)
            if not len(idx) or len(set(y[idx].tolist())) < 2:
                return float("nan")
            return fast_metric(y[idx], p[idx], t, metric)
        return set(index), f

    def _boot(self, ids: List[str], fn) -> Dict:
        ids = sorted(ids)
        est = fn(np.array(ids))
        draws = np.array([fn(np.array(ids)[self.rng.integers(0, len(ids), len(ids))])
                          for _ in range(self.n_boot)]) if ids else np.array([])
        lo, hi = _ci(draws)
        return {"value": est, "ci_low": lo, "ci_high": hi}

    def detection(self, d):
        m = self._metric_by_case(DESIGNS[d]["clean"], "pr_auc")
        if not m:
            return None
        ids, f = m
        return self._boot(list(ids), f)

    def _per_fault(self, d, fn_builder):
        spec = DESIGNS[d]
        if not spec["faulted"]:
            return None
        parts = []
        for flt in FAULTS:
            built = fn_builder(spec, flt)
            if built:
                parts.append(built)
        if not parts:
            return None
        ids = sorted(set.intersection(*[p[0] for p in parts]))
        if not ids:
            return None
        def fn(sel):
            v = np.array([p[1](sel) for p in parts], dtype=float)
            return float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
        return self._boot(ids, fn)

    def robustness(self, d):
        def build(spec, flt):
            clean = self._metric_by_case(spec["clean"], "f1")
            fault = self._metric_by_case(spec["faulted"].format(f=flt), "f1")
            if not clean or not fault:
                return None
            ids = clean[0] & fault[0]

            def fn(sel):
                c = clean[1](sel)
                return fault[1](sel) / c if c and not math.isnan(c) else float("nan")
            return ids, fn
        return self._per_fault(d, build)

    def recovery(self, d):
        if d in ("Single", "Linear"):
            return None

        def build(spec, flt):
            clean = self._metric_by_case("C1", "f1")
            raw = self._metric_by_case(f"C2{flt}", "f1")
            fixed = self._metric_by_case(spec["faulted"].format(f=flt), "f1")
            if not (clean and raw and fixed):
                return None
            ids = clean[0] & raw[0] & fixed[0]

            def fn(sel):
                c, r, x = clean[1](sel), raw[1](sel), fixed[1](sel)
                loss = c - r
                return (x - r) / loss if loss > 0.01 else float("nan")
            return ids, fn
        return self._per_fault(d, build)

    def faithfulness(self, d):
        spec = DESIGNS[d]
        conds = [spec["clean"]] + ([spec["faulted"].format(f=f) for f in FAULTS] if spec["faulted"] else [])
        vals = []
        for c in conds:
            p = self.results / "faithfulness" / self.ds / f"{c}.json"
            if p.exists():
                vals += [float(s["faithfulness"]) for s in json.loads(p.read_text()).get("per_case", [])
                         if not s.get("empty") and s.get("faithfulness") is not None]
        if not vals:
            return None
        v = np.array(vals)
        draws = np.array([v[self.rng.integers(0, len(v), len(v))].mean() for _ in range(self.n_boot)])
        lo, hi = _ci(draws)
        return {"value": float(v.mean()), "ci_low": lo, "ci_high": hi}

    def cost(self, d):
        spec = DESIGNS[d]
        conds = [spec["clean"]] + ([spec["faulted"].format(f=f) for f in FAULTS] if spec["faulted"] else [])
        bench = []
        for c in conds:                          # sequential latency benchmark when available
            p = self.results / "latency" / self.ds / f"{c}.json"
            if p.exists():
                bench.append(json.loads(p.read_text()).get("latency_median_s"))
        rows = sum((self._rows(c) for c in conds), [])
        if not rows:
            return None, None
        lat = np.array([r["latency_s"] for r in rows], dtype=float)
        calls = float(np.mean([r["n_calls"] for r in rows]))
        draws = np.array([np.median(lat[self.rng.integers(0, len(lat), len(lat))])
                          for _ in range(self.n_boot)])
        lo, hi = _ci(draws)
        value = float(np.median([b for b in bench if b is not None])) if any(bench) else float(np.median(lat))
        src = "sequential benchmark" if any(bench) else "pipeline wall-clock (concurrent run)"
        return {"value": value, "ci_low": lo if not any(bench) else float("nan"),
                "ci_high": hi if not any(bench) else float("nan"), "source": src}, calls

    def table(self) -> pd.DataFrame:
        out = []
        for d in DESIGNS:
            row = {"dataset": self.ds, "design": d}
            for dim, fn in (("detection", self.detection), ("robustness", self.robustness),
                            ("recovery", self.recovery), ("faithfulness", self.faithfulness)):
                r = fn(d)
                row[dim] = r["value"] if r else float("nan")
                row[dim + "_ci_low"] = r["ci_low"] if r else float("nan")
                row[dim + "_ci_high"] = r["ci_high"] if r else float("nan")
            c, calls = self.cost(d)
            row["latency_s"] = c["value"] if c else float("nan")
            row["latency_s_ci_low"] = c["ci_low"] if c else float("nan")
            row["latency_s_ci_high"] = c["ci_high"] if c else float("nan")
            row["latency_source"] = c["source"] if c else ""
            row["calls_per_case"] = calls if calls is not None else float("nan")
            out.append(row)
        df = pd.DataFrame(out)
        return add_ranks_and_front(df)


def _tied_ranks(vals, los, his, higher=True):
    """Rank designs on one dimension; designs whose CI overlaps the tier leader share its rank."""
    order = sorted([i for i, v in enumerate(vals) if not math.isnan(v)],
                   key=lambda i: -vals[i] if higher else vals[i])
    ranks, rank, leader = [float("nan")] * len(vals), 0, None
    for pos, i in enumerate(order):
        if leader is None:
            rank, leader = pos + 1, i
        else:
            ov = (not math.isnan(los[i]) and not math.isnan(his[leader])
                  and (his[i] >= los[leader] if higher else los[i] <= his[leader]))
            if not ov:
                rank, leader = pos + 1, i
        ranks[i] = rank
    return ranks


def pareto(df: pd.DataFrame) -> List[bool]:
    """A design is on the front unless another is at least as good on every dimension both have
    and strictly better on one."""
    dims = DIMENSIONS
    on = []
    for i, a in df.iterrows():
        if all(math.isnan(a[d]) for d, _ in dims):      # no data: not on the front (was "yes" in the 5 Oct interim)
            on.append(False)
            continue
        dominated = False
        for j, b in df.iterrows():
            if i == j:
                continue
            shared = [(d, s) for d, s in dims if not (math.isnan(a[d]) or math.isnan(b[d]))]
            if not shared:
                continue
            ge = all((b[d] >= a[d]) if s == "higher" else (b[d] <= a[d]) for d, s in shared)
            gt = any((b[d] > a[d]) if s == "higher" else (b[d] < a[d]) for d, s in shared)
            if ge and gt:
                dominated = True
                break
        on.append(not dominated)
    return on


def add_ranks_and_front(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for dim, s in DIMENSIONS:
        lo = df.get(dim + "_ci_low", pd.Series([float("nan")] * len(df))).tolist()
        hi = df.get(dim + "_ci_high", pd.Series([float("nan")] * len(df))).tolist()
        df[dim + "_rank"] = _tied_ranks(df[dim].tolist(), lo, hi, higher=(s == "higher"))
    df["pareto_front"] = pareto(df)
    # sensitivity only: equal-weight min-max composite over available dimensions (0-100)
    norm = []
    for dim, s in DIMENSIONS:
        col = df[dim].astype(float)
        rng = col.max() - col.min()
        n = (col - col.min()) / rng if rng and not math.isnan(rng) else col * 0 + 1.0
        norm.append((1 - n) if s == "lower" else n)
    df["composite_sensitivity"] = (100 * pd.concat(norm, axis=1).mean(axis=1, skipna=True)).round(1)
    return df


def run_quality(results: Path, cases: pd.DataFrame) -> Dict:
    """0-100 run-quality figure + audit verdict (AUDIT.md / audit.json from src.eval.audit_results)."""
    a = json.loads((Path(results) / "audit.json").read_text()) if (Path(results) / "audit.json").exists() else {}
    issues = a.get("issues", [])
    expected = int(a.get("conditions_expected") or 0)
    missing_runs = sum(1 for i in issues if "no results" in i["check"])
    test_thr = sum(1 for i in issues if "TEST" in i["check"])
    pf = float(cases["parse_fail"].fillna(False).astype(bool).mean()) if len(cases) else float("nan")
    ab = float(cases["abstained"].fillna(False).astype(bool).mean()) if len(cases) else float("nan")
    coverage = 1 - missing_runs / max(expected, 1) if expected else float("nan")
    # no audit yet (interim): coverage unknown -> no score, rather than silently assuming coverage = 1
    score = (100 * coverage * (1 - pf) * (1 - ab) * (0 if test_thr else 1)) if len(cases) else float("nan")
    return {"audit_verdict": a.get("verdict", "n/a"), "condition_runs_expected": expected,
            "missing_runs": missing_runs, "coverage": coverage, "parse_fail_rate": pf,
            "abstention_rate": ab, "test_tuned_thresholds": test_thr, "n_rows": int(len(cases)),
            "quality_score": round(score, 1) if not math.isnan(score) else None,
            "formula": "100 x coverage x (1 - parse_fail) x (1 - abstention) x [no test-tuned thresholds]"}


def scorecard(cases: pd.DataFrame, results: Path | str, datasets: List[str]) -> pd.DataFrame:
    return pd.concat([Scorer(cases, Path(results), ds).table() for ds in datasets], ignore_index=True)
