"""The topology decision criterion (handbook Step 11) -- the study's deliverable.

This converts measured detection rates into deployment guidance:

    EC_k = pi*(1 - TPR_k)*rho + (1 - pi)*FPR_k      expected error cost per case
    J_k  = EC_k + lambda*L_k [+ mu*T_k]             total cost per case

    choose B over A  <=>  (EC_A - EC_B) > lambda*(L_B - L_A)
    break-even       lambda* = (EC_A - EC_B) / (L_B - L_A)

Because TPR and FPR are prevalence-invariant, results measured on balanced
case sets can legitimately be re-weighted to a realistic fraud prevalence.
That is a stronger answer to the balanced-sample objection than a caveat alone.

Scope limits to state alongside any number produced here: two public datasets,
four MAST-grounded fault classes, one 4B quantised model family.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

DEFAULT_PREVALENCE = 0.035        # IEEE-CIS fraud rate


@dataclass
class Config:
    """One measured configuration (a topology + defence under a fault class)."""
    name: str
    tpr: float
    fpr: float
    latency_s: float
    tokens: float = 0.0


def expected_error_cost(cfg: Config, prevalence: float = DEFAULT_PREVALENCE,
                        rho: float = 20.0) -> float:
    """Cost per case in false-alarm units.

    rho = cost(missed fraud) / cost(false alarm).  Fraud teams typically treat
    a missed fraud as far more expensive, hence rho >> 1; report a range.
    """
    return prevalence * (1.0 - cfg.tpr) * rho + (1.0 - prevalence) * cfg.fpr


def total_cost(cfg: Config, prevalence: float = DEFAULT_PREVALENCE,
               rho: float = 20.0, lam: float = 0.0, mu: float = 0.0) -> float:
    """lam = cost of one second of latency; mu = cost per token (optional)."""
    return (expected_error_cost(cfg, prevalence, rho)
            + lam * cfg.latency_s + mu * cfg.tokens)


def breakeven_lambda(a: Config, b: Config,
                     prevalence: float = DEFAULT_PREVALENCE,
                     rho: float = 20.0) -> Optional[float]:
    """lambda* at which the preference between A and B flips.

    Returns None when B is not slower than A (no trade-off: whichever has the
    lower error cost simply dominates).
    """
    d_lat = b.latency_s - a.latency_s
    if abs(d_lat) < 1e-9:
        return None
    d_ec = expected_error_cost(a, prevalence, rho) - expected_error_cost(b, prevalence, rho)
    return d_ec / d_lat


def compare(a: Config, b: Config, prevalence: float = DEFAULT_PREVALENCE,
            rho: float = 20.0, lam: float = 0.0, mu: float = 0.0) -> Dict[str, object]:
    """Full comparison of configuration A against configuration B."""
    ec_a = expected_error_cost(a, prevalence, rho)
    ec_b = expected_error_cost(b, prevalence, rho)
    j_a = total_cost(a, prevalence, rho, lam, mu)
    j_b = total_cost(b, prevalence, rho, lam, mu)
    d_lat = b.latency_s - a.latency_s
    lam_star = breakeven_lambda(a, b, prevalence, rho)

    if ec_b < ec_a and d_lat > 0:
        rule = (f"{b.name} if your latency value lambda < {lam_star:.4f} "
                f"per second, otherwise {a.name}")
    elif ec_b >= ec_a and d_lat >= 0:
        rule = f"{a.name} dominates (no better quality, no lower latency)"
    elif ec_b < ec_a and d_lat <= 0:
        rule = f"{b.name} dominates (better quality, no extra latency)"
    else:
        rule = (f"{b.name} trades quality for speed; prefer it only when "
                f"latency matters more than detection quality")

    return {
        "a": a.name, "b": b.name, "rho": rho, "prevalence": prevalence,
        "ec_a": ec_a, "ec_b": ec_b, "delta_ec": ec_a - ec_b,
        "latency_a": a.latency_s, "latency_b": b.latency_s, "delta_latency": d_lat,
        "delta_tokens": b.tokens - a.tokens,
        "j_a": j_a, "j_b": j_b,
        "breakeven_lambda": lam_star,
        "preferred_at_lambda": a.name if j_a <= j_b else b.name,
        "rule": rule,
    }


def bootstrap_breakeven(rows_a: List[dict], rows_b: List[dict],
                        thr_a: float, thr_b: float,
                        lat_a: float, lat_b: float,
                        prevalence: float = DEFAULT_PREVALENCE, rho: float = 20.0,
                        n_boot: int = 2000, seed: int = 0, alpha: float = 0.05
                        ) -> Dict[str, float]:
    """CI for delta_EC and lambda* by cluster-resampling shared cases (all seeds kept)."""
    from src.eval.bootstrap import cluster_index, paired_arrays, resample
    cid, y, pa, pb, _ = paired_arrays(rows_a, rows_b)
    groups = cluster_index(cid)

    def rates(yy, pp, thr):
        pred = (pp >= thr).astype(int)
        pos, neg = yy == 1, yy == 0
        tpr = pred[pos].mean() if pos.any() else np.nan
        fpr = pred[neg].mean() if neg.any() else np.nan
        return tpr, fpr

    rng = np.random.default_rng(seed)
    d_ec, lams = np.empty(n_boot), np.empty(n_boot)
    for k in range(n_boot):
        idx = resample(groups, rng)
        ta, fa = rates(y[idx], pa[idx], thr_a)
        tb, fb = rates(y[idx], pb[idx], thr_b)
        ca = Config("a", ta, fa, lat_a)
        cb = Config("b", tb, fb, lat_b)
        d_ec[k] = expected_error_cost(ca, prevalence, rho) - expected_error_cost(cb, prevalence, rho)
        lam = breakeven_lambda(ca, cb, prevalence, rho)
        lams[k] = np.nan if lam is None else lam

    lo, hi = np.nanpercentile(d_ec, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    llo, lhi = np.nanpercentile(lams, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"delta_ec_mean": float(np.nanmean(d_ec)),
            "delta_ec_ci": (float(lo), float(hi)),
            "delta_ec_significant": bool(lo > 0 or hi < 0),
            "breakeven_lambda_mean": float(np.nanmean(lams)),
            "breakeven_lambda_ci": (float(llo), float(lhi))}


def preference_map(a: Config, b: Config,
                   rhos: Sequence[float] = tuple(np.linspace(5, 100, 20)),
                   lams: Sequence[float] = tuple(np.linspace(0, 0.05, 20)),
                   prevalence: float = DEFAULT_PREVALENCE) -> np.ndarray:
    """Grid over (rho, lambda): 0 where A is preferred, 1 where B is.

    Plot with matplotlib.imshow for the thesis preference-map figure.
    """
    grid = np.zeros((len(rhos), len(lams)), dtype=int)
    for i, rho in enumerate(rhos):
        for j, lam in enumerate(lams):
            grid[i, j] = int(total_cost(b, prevalence, rho, lam)
                             < total_cost(a, prevalence, rho, lam))
    return grid


def mixed_fault_cost(configs: Dict[str, Config], weights: Optional[Dict[str, float]] = None,
                     prevalence: float = DEFAULT_PREVALENCE, rho: float = 20.0,
                     lam: float = 0.0) -> float:
    """Average cost over a fault mix, since the fault class is unknown at deployment.

    Default weights are uniform; state the mix you assume and show sensitivity.
    """
    if weights is None:
        weights = {k: 1.0 / len(configs) for k in configs}
    total = sum(weights.get(k, 0.0) for k in configs) or 1.0
    return sum(weights.get(k, 0.0) * total_cost(c, prevalence, rho, lam)
               for k, c in configs.items()) / total
