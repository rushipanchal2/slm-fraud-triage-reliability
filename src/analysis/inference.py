"""Evaluate the pre-registered hypotheses (configs/hypotheses.yaml) -> findings.

Every finding: id (e.g. H2b), base id, dataset, fault, question, verdict, estimate, 95% CI,
bootstrap p-value (and Holm-adjusted p for marked families), n, a one-sentence evidence string,
and the figure/table that shows it. Verdict rules are documented in the YAML header and are not
changed here; this module only applies them.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import yaml

from src.analysis.load import rows_of, thresholds
from src.eval.bootstrap import cluster_index, fast_metric, paired_arrays, resample
from src.eval.metrics import detection_metrics

ROOT = Path(__file__).resolve().parents[2]
SUP, NOT, INC, DESC = "SUPPORTED", "NOT SUPPORTED", "INCONCLUSIVE", "DESCRIPTIVE"
EVIDENCE = {"H1": "F2 / T1", "H2": "F3 / T2", "H3": "F3 / T2", "H4": "F4, F5 / T3", "H5": "F7 / T6",
            "H6": "F6 / T6", "H7": "F2 / T4", "H8": "F4 / T4", "H9": "F5, F9 / T4", "H10": "F8 / T5",
            "H11": "T5", "H12": "F12 / T1", "H13": "F11", "H14": "F14 / T9"}


def load_hypotheses(path: Path | str = ROOT / "configs" / "hypotheses.yaml") -> Dict:
    return yaml.safe_load(Path(path).read_text())


# ------------------------------------------------------------------ statistics
def _p_two_sided(diffs: np.ndarray) -> float:
    d = diffs[~np.isnan(diffs)]
    if not len(d):
        return float("nan")
    return float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))


def boot_paired(ra: List[dict], rb: List[dict], ta: float, tb: float, metric: str,
                n_boot: int, seed: int, alpha: float = 0.05) -> Optional[Dict]:
    """metric(B) - metric(A) over shared cases; cluster bootstrap over cases (all seeds)."""
    if not ra or not rb:
        return None
    cid, y, pa, pb, pairing = paired_arrays(ra, rb)
    if len(y) == 0 or len(set(y.tolist())) < 2:
        return None
    obs = detection_metrics(y, pb, tb)[metric] - detection_metrics(y, pa, ta)[metric]
    groups = cluster_index(cid)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for k in range(n_boot):
        idx = resample(groups, rng)
        diffs[k] = fast_metric(y[idx], pb[idx], tb, metric) - fast_metric(y[idx], pa[idx], ta, metric)
    lo, hi = np.nanpercentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"estimate": float(obs), "ci_low": float(lo), "ci_high": float(hi),
            "p": _p_two_sided(diffs), "n": len(groups), "pairing": pairing, "_diffs": diffs,
            "_idx": (cid, y, pa, pb)}


def boot_values(a: Dict[str, float], b: Dict[str, float], n_boot: int, seed: int,
                alpha: float = 0.05) -> Optional[Dict]:
    """mean(b) - mean(a) over shared keys (cases); bootstrap over keys."""
    keys = sorted(set(a) & set(b))
    if len(keys) < 2:
        return None
    va, vb = np.array([a[k] for k in keys]), np.array([b[k] for k in keys])
    rng = np.random.default_rng(seed)
    diffs = np.array([(vb[i] - va[i]).mean() for i in
                      (rng.integers(0, len(keys), len(keys)) for _ in range(n_boot))])
    lo, hi = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"estimate": float((vb - va).mean()), "ci_low": float(lo), "ci_high": float(hi),
            "p": _p_two_sided(diffs), "n": len(keys)}


def boot_unpaired(r_early: List[dict], r_late: List[dict], thr: float, metric: str,
                  n_boot: int, seed: int, alpha: float = 0.05) -> Optional[Dict]:
    """metric(late) - metric(early) for two disjoint case sets; clusters resampled per window."""
    def arr(rows):
        cid = np.array([r["case_id"] for r in rows])
        return cid, np.array([r["label"] for r in rows]), np.array([r["prob"] for r in rows])
    if not r_early or not r_late:
        return None
    (ce, ye, pe), (cl, yl, pl) = arr(r_early), arr(r_late)
    if len(set(ye.tolist())) < 2 or len(set(yl.tolist())) < 2:
        return None
    obs = detection_metrics(yl, pl, thr)[metric] - detection_metrics(ye, pe, thr)[metric]
    ge, gl = cluster_index(ce), cluster_index(cl)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for k in range(n_boot):
        ie, il = resample(ge, rng), resample(gl, rng)
        diffs[k] = fast_metric(yl[il], pl[il], thr, metric) - fast_metric(ye[ie], pe[ie], thr, metric)
    lo, hi = np.nanpercentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"estimate": float(obs), "ci_low": float(lo), "ci_high": float(hi),
            "p": _p_two_sided(diffs), "n": len(ge) + len(gl)}


def holm(ps: List[float]) -> List[float]:
    idx = [i for i, p in enumerate(ps) if p is not None and not math.isnan(p)]
    order = sorted(idx, key=lambda i: ps[i])
    out = [float("nan")] * len(ps)
    running, m = 0.0, len(order)
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * ps[i]))
        out[i] = running
    return out


# ------------------------------------------------------------------ verdict rules
def directional(est: Dict, expect: str) -> str:
    lo, hi = est["ci_low"], est["ci_high"]
    if expect == "any":
        return SUP if (lo > 0 or hi < 0) else NOT
    side_ok = hi < 0 if expect == "negative" else lo > 0
    side_bad = lo > 0 if expect == "negative" else hi < 0
    return SUP if side_ok else NOT if side_bad else INC


def _fmt(x, nd=3) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:+.{nd}f}"


def _ci(e: Dict) -> str:
    return f"{_fmt(e['estimate'])} [95% CI {_fmt(e['ci_low'])}, {_fmt(e['ci_high'])}]"


# ------------------------------------------------------------------ evaluator
class Evaluator:
    def __init__(self, cases: pd.DataFrame, results: Path, datasets: List[str], spec: Dict):
        self.df, self.results, self.datasets, self.spec = cases, Path(results), datasets, spec
        b = spec["bootstrap"]
        self.n_boot, self.seed, self.alpha = int(b["n_boot"]), int(b["seed"]), float(b["alpha"])
        self.thr = {ds: thresholds(results, ds) for ds in datasets}
        self.findings: List[Dict] = []

    # helpers
    def _rows(self, ds, cond, ids=None):
        return rows_of(self.df, ds, cond, ids)

    def _t(self, ds, cond):
        return self.thr[ds].get(cond, 0.5)

    def _finding(self, h, ds, fault, verdict, detail, est=None, **extra):
        q = h["question"].format(fault=fault or "")
        f = {"id": h["id"] + (fault or ""), "base": h["id"], "rq": h.get("rq", ""), "dataset": ds,
             "fault": fault, "question": q, "verdict": verdict, "detail": detail,
             "evidence": EVIDENCE.get(h["id"], ""), "metric": h.get("metric")}
        if est:
            f.update({k: est.get(k) for k in ("estimate", "ci_low", "ci_high", "p", "n")})
        f.update(extra)
        self.findings.append(f)
        return f

    def _faults(self, h):
        return self.spec["faults"] if h.get("per_fault") else [None]

    @staticmethod
    def _c(name, fault):
        return name.format(fault=fault or "")

    # kinds
    def paired_diff(self, h, ds):
        for f in self._faults(h):
            a, b = self._c(h["baseline"], f), self._c(h["comparison"], f)
            est = boot_paired(self._rows(ds, a), self._rows(ds, b), self._t(ds, a), self._t(ds, b),
                              h["metric"], self.n_boot, self.seed, self.alpha)
            if est is None:
                self._finding(h, ds, f, INC, f"prerequisite missing: {a} and/or {b} results")
                continue
            v = directional(est, h["expect"])
            self._finding(h, ds, f, v, f"Δ{h['metric']} ({b} − {a}) = {_ci(est)}, "
                          f"n = {est['n']} cases, bootstrap p = {est['p']:.3f}.", est,
                          baseline=a, comparison=b)

    def tiers(self, h, ds):
        rows = [x for x in self.findings if x["base"] == h["of"] and x["dataset"] == ds
                and x.get("estimate") is not None]
        if len(rows) < 2:
            self._finding(h, ds, None, INC, f"fewer than two {h['of']} estimates available")
            return
        rows = sorted(rows, key=lambda x: x["estimate"])
        groups, cur = [], [rows[0]]
        for r in rows[1:]:
            if r["ci_low"] > cur[0]["ci_high"]:        # no overlap with the tier's first member
                groups.append(cur)
                cur = [r]
            else:
                cur.append(r)
        groups.append(cur)
        names = " < ".join("{" + ", ".join(x["fault"] for x in g) + "}" for g in groups)
        v = SUP if len(groups) >= int(h["min_tiers"]) else NOT
        self._finding(h, ds, None, v, f"{len(groups)} tier(s) by ΔF1 (most harmful first): {names}.",
                      tiers=[[x["fault"] for x in g] for g in groups])

    def _pooled_f1(self, ds, cond, ids):
        rows = self._rows(ds, cond, ids)
        if not rows:
            return None
        return detection_metrics([r["label"] for r in rows], [r["prob"] for r in rows],
                                 self._t(ds, cond))["f1"]

    def recovery(self, h, ds):
        for f in self._faults(h):
            c, fa, ha = h["clean"], self._c(h["faulted"], f), self._c(h["hardened"], f)
            rf, rh = self._rows(ds, fa), self._rows(ds, ha)
            est = boot_paired(rf, rh, self._t(ds, fa), self._t(ds, ha), h["metric"],
                              self.n_boot, self.seed, self.alpha)
            ids = {r["case_id"] for r in rf} & {r["case_id"] for r in rh}
            f1c, f1f, f1h = (self._pooled_f1(ds, x, ids) for x in (c, fa, ha))
            if est is None or None in (f1c, f1f, f1h):
                self._finding(h, ds, f, INC, f"prerequisite missing: {c}, {fa} or {ha} results")
                continue
            loss = f1c - f1f
            if loss <= 0:
                self._finding(h, ds, f, INC, f"no F1 loss to recover ({fa} F1 {f1f:.3f} ≥ {c} "
                              f"F1 {f1c:.3f} on the same cases).", est, share=None)
                continue
            share = (f1h - f1f) / loss
            if est["ci_low"] > 0:
                v = SUP if share >= float(h["min_share"]) else NOT
            else:
                v = NOT if est["ci_high"] <= 0 else INC
            self._finding(h, ds, f, v, f"recovered {share:.0%} of the lost F1 (loss {loss:.3f}); "
                          f"ΔF1 ({ha} − {fa}) = {_ci(est)}, n = {est['n']}.", est, share=share,
                          f1_clean=f1c, f1_faulted=f1f, f1_hardened=f1h)

    def _detector(self, ds, arch):
        p = self.results / "hardening" / ds / f"detector_eval_{arch}.json"
        return json.loads(p.read_text()) if p.exists() else None

    def ablation(self, h, ds):
        d = self._detector(ds, h["arch"])
        if not d:
            self._finding(h, ds, None, INC, "no detector evaluation file")
            return
        f1 = {k: d[k]["test_overall"]["f1"] for k in ("gnn", "mlp", "heuristic") if k in d}
        if "gnn" not in f1 or len(f1) < 3:
            self._finding(h, ds, None, INC, "GNN or ablation results missing")
            return
        best = max(f1["mlp"], f1["heuristic"])
        v = SUP if f1["gnn"] > best + float(h["margin"]) else NOT
        self._finding(h, ds, None, v, f"held-out F1: GNN {f1['gnn']:.3f}, MLP {f1['mlp']:.3f}, "
                      f"heuristic {f1['heuristic']:.3f} (margin {h['margin']}).",
                      {"estimate": f1["gnn"] - best, "ci_low": None, "ci_high": None, "p": None,
                       "n": d["gnn"]["test_overall"].get("n_graphs")})

    def isolation(self, h, ds):
        d = self._detector(ds, h["arch"])
        if not d or "gnn" not in d:
            self._finding(h, ds, None, INC, "no detector evaluation file")
            return
        t = d["gnn"]["test_overall"]
        fi, pr = t.get("false_isolation_rate_agent"), t.get("precision")
        v = SUP if (fi is not None and pr is not None and fi <= float(h["max_false_isolation"])
                    and pr >= float(h["min_precision"])) else NOT
        self._finding(h, ds, None, v, f"agent-level false isolation {fi:.3f} (≤ {h['max_false_isolation']}), "
                      f"isolation precision {pr:.3f} (≥ {h['min_precision']}).",
                      {"estimate": fi, "ci_low": None, "ci_high": None, "p": None,
                       "n": t.get("n_graphs")}, precision=pr)

    def descriptive(self, h, ds):
        for f in self.spec["faults"]:
            a, b = self._c(h["baseline"], f), self._c(h["comparison"], f)
            ra, rb = self._rows(ds, a), self._rows(ds, b)
            if not ra or not rb:
                self._finding(h, ds, f, INC, f"prerequisite missing: {a} and/or {b} results")
                continue
            la, lb = (float(np.median([r["latency_s"] for r in x])) for x in (ra, rb))
            ca, cb = (float(np.mean([r["n_calls"] for r in x])) for x in (ra, rb))
            self._finding(h, ds, f, DESC, f"median latency {la:.2f}s → {lb:.2f}s ({lb - la:+.2f}s), "
                          f"model calls {ca:.2f} → {cb:.2f} per case ({a} → {b}).",
                          {"estimate": lb - la, "ci_low": None, "ci_high": None, "p": None,
                           "n": len({r['case_id'] for r in rb})},
                          latency_baseline=la, latency_comparison=lb, calls_baseline=ca,
                          calls_comparison=cb)

    def _faith(self, ds, cond) -> Dict[str, float]:
        p = self.results / "faithfulness" / ds / f"{cond}.json"
        if not p.exists():
            return {}
        return {s["case_id"]: float(s["faithfulness"]) for s in json.loads(p.read_text()).get("per_case", [])
                if not s.get("empty") and s.get("faithfulness") is not None}

    def faith_diff(self, h, ds):
        for f in self._faults(h):
            a, b = self._c(h["baseline"], f), self._c(h["comparison"], f)
            est = boot_values(self._faith(ds, a), self._faith(ds, b), self.n_boot, self.seed, self.alpha)
            if est is None:
                self._finding(h, ds, f, INC, f"prerequisite missing: faithfulness for {a} and/or {b}")
                continue
            self._finding(h, ds, f, directional(est, h["expect"]),
                          f"Δ claim-level faithfulness ({b} − {a}) = {_ci(est)}, n = {est['n']} cases.",
                          est, baseline=a, comparison=b)

    def kappa(self, h, ds):
        p = self.results / "faithfulness" / ds / "kappa.json"
        if not p.exists():
            self._finding(h, ds, None, INC, "human labels not provided yet (fill human_sheet.csv, run "
                          "scripts/score_faithfulness.py --kappa)")
            return
        k = json.loads(p.read_text())
        kap = k.get("kappa")
        if kap is None:
            self._finding(h, ds, None, INC, "kappa not computable")
            return
        v = SUP if kap >= float(h["min_kappa"]) else NOT
        self._finding(h, ds, None, v, f"Cohen's κ = {kap:.2f} on {k.get('n')} items "
                      f"(threshold {h['min_kappa']}).",
                      {"estimate": kap, "ci_low": None, "ci_high": None, "p": None, "n": k.get("n")})

    def sign_agreement(self, h, ds):
        (r0, r1), (g0, g1) = h["reference"], h["replicate"]
        ref = boot_paired(self._rows(ds, r0), self._rows(ds, r1), self._t(ds, r0), self._t(ds, r1),
                          h["metric"], self.n_boot, self.seed, self.alpha)
        rep = boot_paired(self._rows(ds, g0), self._rows(ds, g1), self._t(ds, g0), self._t(ds, g1),
                          h["metric"], self.n_boot, self.seed, self.alpha)
        if ref is None or rep is None:
            self._finding(h, ds, None, INC, f"prerequisite missing: {r0}/{r1} or {g0}/{g1} results")
            return
        sig = lambda e: e["ci_low"] > 0 or e["ci_high"] < 0
        same = np.sign(ref["estimate"]) == np.sign(rep["estimate"])
        v = SUP if (same or (not sig(ref) and not sig(rep))) else NOT
        self._finding(h, ds, None, v, f"Qwen {r1} − {r0} = {_ci(ref)}; Gemma {g1} − {g0} = {_ci(rep)}.",
                      rep, reference=ref["estimate"])

    def window_diff(self, h, ds):
        rows = self._rows(ds, h["condition"])
        tk = lambda r, lo, hi: r.get("time_key") is not None and lo <= float(r["time_key"]) <= hi
        early = [r for r in rows if tk(r, *h["early"])]
        late = [r for r in rows if tk(r, *h["late"])]
        est = boot_unpaired(early, late, self._t(ds, h["condition"]), h["metric"],
                            self.n_boot, self.seed, self.alpha)
        if est is None:
            self._finding(h, ds, None, INC, "not enough labelled cases in both time windows")
            return
        self._finding(h, ds, None, directional(est, h["expect"]),
                      f"Δ{h['metric']} (steps {h['late'][0]}–{h['late'][1]} − {h['early'][0]}–"
                      f"{h['early'][1]}) = {_ci(est)}, n = {est['n']} cases.", est)

    def consistency(self, h):
        if len(self.datasets) < 2:
            self._finding(h, "all", None, INC, "needs results on at least two datasets")
            return
        by_id: Dict[str, Dict[str, str]] = {}
        for x in self.findings:
            if x["base"] in h["of"]:
                by_id.setdefault(x["id"], {})[x["dataset"]] = x["verdict"]
        complete = {k: v for k, v in by_id.items() if len(v) == len(self.datasets)}
        if not complete:
            self._finding(h, "all", None, INC, "no hypothesis evaluated on every dataset")
            return
        diff = sorted(k for k, v in complete.items() if len(set(v.values())) > 1)
        v = SUP if not diff else NOT
        self._finding(h, "all", None, v, f"{len(complete) - len(diff)}/{len(complete)} verdicts agree "
                      "across datasets" + (f"; differ: {', '.join(diff)}." if diff else "."),
                      inconsistent=diff)

    # driver
    def run(self) -> List[Dict]:
        for h in self.spec["hypotheses"]:
            kind = h["kind"]
            if kind == "consistency":
                continue
            for ds in self.datasets:
                if h.get("datasets") and ds not in h["datasets"]:
                    continue
                getattr(self, kind)(h, ds)
        for h in self.spec["hypotheses"]:
            if h["kind"] == "consistency":
                self.consistency(h)
        # Holm (sensitivity) within each family x dataset
        for h in self.spec["hypotheses"]:
            if not h.get("holm"):
                continue
            for ds in self.datasets:
                fam = [x for x in self.findings if x["base"] == h["id"] and x["dataset"] == ds]
                for x, p in zip(fam, holm([x.get("p") for x in fam])):
                    x["p_holm"] = p
        return self.findings


def evaluate(cases: pd.DataFrame, results: Path | str, datasets: List[str],
             spec: Optional[Dict] = None) -> List[Dict]:
    return Evaluator(cases, Path(results), datasets, spec or load_hypotheses()).run()


def counts(findings: List[Dict]) -> Dict[str, int]:
    out = {SUP: 0, NOT: 0, INC: 0, DESC: 0}
    for f in findings:
        out[f["verdict"]] = out.get(f["verdict"], 0) + 1
    return out
