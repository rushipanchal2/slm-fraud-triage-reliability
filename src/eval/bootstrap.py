"""Paired cluster bootstrap over case_ids (handbook Step 10.1; HB v3 §11.4).

Conditions share one fixed case set, so comparisons are paired.  Every seed of
every case is kept: rows are paired on (case_id, seed), and the bootstrap
resamples whole CASES (clusters) and takes every seed of each drawn case.  This
respects the fact that the three seeds of one case are not independent.

If the two conditions share no seeds (e.g. a 2-seed Plan B arm against a
3-seed arm), rows are paired on case_id with each case's probability averaged
across seeds -- stated in the output as pairing="case_mean".

An earlier version indexed rows by case_id alone, so pooled seeds silently
overwrote each other and every interval came from one seed only.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np

from src.eval.metrics import detection_metrics


def fast_metric(y: np.ndarray, p: np.ndarray, thr: float, metric: str) -> float:
    """Vectorised F1 / PR-AUC (average precision) for the bootstrap inner loop.

    Matches sklearn's f1_score and average_precision_score (tests check this) but
    is ~50x faster, which matters at 2,000 resamples x dozens of contrasts.
    """
    if metric == "f1":
        pred = p >= thr
        tp = np.sum(pred & (y == 1)); fp = np.sum(pred & (y == 0)); fn = np.sum(~pred & (y == 1))
        return float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0
    if metric == "pr_auc":
        npos = np.sum(y == 1)
        if npos == 0 or npos == len(y):
            return float("nan")
        order = np.argsort(-p, kind="mergesort")
        ps, ys = p[order], y[order]
        last = np.r_[np.where(np.diff(ps))[0], len(ps) - 1]   # last index of each distinct score
        tps = np.cumsum(ys)[last]
        fps = (last + 1) - tps
        prec = tps / (tps + fps)
        rec = tps / npos
        return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))
    return detection_metrics(y, p, thr)[metric]


def paired_arrays(rows_a: List[dict], rows_b: List[dict]
                  ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    """Return (cluster_ids, labels, prob_a, prob_b, pairing) over matched rows."""
    a = {(r["case_id"], r.get("seed")): r for r in rows_a}
    b = {(r["case_id"], r.get("seed")): r for r in rows_b}
    keys = sorted(set(a) & set(b), key=lambda k: (k[0], str(k[1])))
    if keys:
        cid = np.array([k[0] for k in keys])
        y = np.array([a[k]["label"] for k in keys])
        pa = np.array([a[k]["prob"] for k in keys], float)
        pb = np.array([b[k]["prob"] for k in keys], float)
        return cid, y, pa, pb, "case_seed"
    ma, mb = defaultdict(list), defaultdict(list)
    lab = {}
    for r in rows_a:
        ma[r["case_id"]].append(r["prob"]); lab[r["case_id"]] = r["label"]
    for r in rows_b:
        mb[r["case_id"]].append(r["prob"])
    ids = sorted(set(ma) & set(mb))
    if not ids:
        raise ValueError("no shared case_ids between the two conditions")
    return (np.array(ids), np.array([lab[i] for i in ids]),
            np.array([np.mean(ma[i]) for i in ids]), np.array([np.mean(mb[i]) for i in ids]),
            "case_mean")


def cluster_index(cid: np.ndarray):
    """Map each unique case to the row positions that belong to it."""
    groups = defaultdict(list)
    for i, c in enumerate(cid):
        groups[c].append(i)
    return [np.array(v) for v in groups.values()]


def resample(groups, rng) -> np.ndarray:
    pick = rng.integers(0, len(groups), len(groups))
    return np.concatenate([groups[k] for k in pick])


def paired_bootstrap(rows_a: List[dict], rows_b: List[dict],
                     threshold_a: float, threshold_b: float,
                     metric: str = "f1", n_boot: int = 2000,
                     seed: int = 0, alpha: float = 0.05
                     ) -> Dict[str, float]:
    """Cluster-bootstrap CI for metric(B) - metric(A) over shared cases."""
    cid, y, pa, pb, pairing = paired_arrays(rows_a, rows_b)
    obs = (detection_metrics(y, pb, threshold_b)[metric]
           - detection_metrics(y, pa, threshold_a)[metric])
    groups = cluster_index(cid)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for k in range(n_boot):
        idx = resample(groups, rng)
        diffs[k] = (fast_metric(y[idx], pb[idx], threshold_b, metric)
                    - fast_metric(y[idx], pa[idx], threshold_a, metric))
    lo, hi = np.nanpercentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"metric": metric, "observed_diff": float(obs),
            "ci_low": float(lo), "ci_high": float(hi),
            "n_cases": len(groups), "n_rows": int(len(y)), "pairing": pairing,
            "n_boot": n_boot, "significant": bool(lo > 0 or hi < 0)}


def mcnemar(rows_a: List[dict], rows_b: List[dict],
            threshold_a: float, threshold_b: float) -> Dict[str, float]:
    """Exact McNemar test on paired correct/incorrect verdicts (per case x seed)."""
    from scipy.stats import binomtest
    _, y, pa, pb, pairing = paired_arrays(rows_a, rows_b)
    ca = (pa >= threshold_a).astype(int) == y
    cb = (pb >= threshold_b).astype(int) == y
    b_only, a_only = int((cb & ~ca).sum()), int((ca & ~cb).sum())
    n = b_only + a_only
    p = binomtest(b_only, n, 0.5).pvalue if n else 1.0
    return {"b_better": b_only, "a_better": a_only, "p_value": float(p),
            "n_discordant": n, "pairing": pairing}
