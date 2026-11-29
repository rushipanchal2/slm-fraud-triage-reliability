"""Detection metrics, threshold selection and operational rates (Step 10)."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
from sklearn.metrics import (average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)


def tune_threshold(labels: Sequence[int], probs: Sequence[float],
                   grid: int = 101, min_pos: float = 0.05, max_pos: float = 0.95) -> float:
    """Pick the F1-maximising threshold among NON-DEGENERATE cut-offs.

    IMPORTANT (handbook Step 4): thresholds are tuned ONLY on clean
    configurations (C0 / C1 / O1) using validation cases, then held fixed for
    faulted and hardened runs.  In deployment nobody knows a fault is present,
    so re-tuning per fault condition would flatter every result.

    Guard (iterate #1): on a balanced set "flag everything" scores F1 = 0.667, so
    an uninformative model collapses to threshold 0 and every condition looks
    identical. Only thresholds whose predicted-positive rate lies in
    [min_pos, max_pos] are eligible; if none is, fall back to 0.5.
    """
    y = np.asarray(labels)
    p = np.asarray(probs, dtype=float)
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.0, 1.0, grid):
        pred = (p >= t).astype(int)
        rate = pred.mean() if len(pred) else 0.0
        if not (min_pos <= rate <= max_pos):
            continue
        f1 = f1_score(y, pred, zero_division=0)
        if f1 > best_f1:
            best_t, best_f1 = float(t), float(f1)
    return best_t


def detection_metrics(labels, probs, threshold: float) -> Dict[str, float]:
    y = np.asarray(labels)
    p = np.asarray(probs, dtype=float)
    pred = (p >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    out = {
        "pr_auc": float(average_precision_score(y, p)) if len(set(y)) > 1 else float("nan"),
        "roc_auc": float(roc_auc_score(y, p)) if len(set(y)) > 1 else float("nan"),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "threshold": float(threshold),
        # TPR/FPR are prevalence-invariant -> used by the decision criterion
        "tpr": tp / (tp + fn) if (tp + fn) else float("nan"),
        "fpr": fp / (fp + tn) if (fp + tn) else float("nan"),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    }
    return out


def operational_rates(rows: List[dict]) -> Dict[str, float]:
    """Parse failures, abstentions, latency, compute cost, interventions."""
    n = len(rows) or 1
    lat = sorted(r.get("latency_s", 0.0) for r in rows)
    k95 = max(0, int(0.95 * len(lat)) - 1)

    faulted = [r for r in rows if r.get("fault_injected")]
    healthy = [r for r in rows if not r.get("fault_injected")]
    reinv = [r for r in rows if r.get("reinvoked_agent", "none") != "none"]
    iso = [r for r in rows if r.get("isolated_agent", "none") != "none"]

    out = {
        "n": len(rows),
        "parse_fail_rate": sum(bool(r.get("parse_fail")) for r in rows) / n,
        "abstention_rate": sum(bool(r.get("abstained")) for r in rows) / n,
        "incomplete_rate": sum(bool(r.get("incomplete")) for r in rows) / n,
        "latency_mean_s": float(np.mean(lat)) if lat else 0.0,
        "latency_median_s": float(np.median(lat)) if lat else 0.0,
        "latency_p95_s": float(lat[k95]) if lat else 0.0,
        "calls_per_case": float(np.mean([r.get("n_calls", 0) for r in rows])),
        "tokens_per_case": float(np.mean([r.get("in_tok", 0) + r.get("out_tok", 0)
                                          for r in rows])),
    }
    # orchestrator-side intervention quality
    if reinv or any("reinvoked_agent" in r for r in rows):
        unnecessary = [r for r in reinv if not r.get("fault_injected")]
        out["reinvocation_rate"] = len(reinv) / n
        out["unnecessary_reinvocation_rate"] = (len(unnecessary) / len(reinv)) if reinv else 0.0
        hit = [r for r in faulted
               if _targets_fault(r.get("reinvoked_agent"), r.get("fault_agent"))]
        out["intervention_recall"] = (len(hit) / len(faulted)) if faulted else float("nan")
    # GNN-side isolation quality (only meaningful for hardened runs)
    if any(r.get("hardened") or r.get("hardening") == "gnn" for r in rows):
        out["isolation_rate"] = len(iso) / n
        # proposal Table 4: healthy agents pruned / total healthy agents
        healthy_agents = sum(3 - int(bool(r.get("fault_injected") and r.get("fault_agent")))
                             for r in rows)
        healthy_isolated = sum(1 for r in iso
                               if not r.get("fault_injected")
                               or r.get("isolated_agent") != r.get("fault_agent"))
        out["false_isolation_rate"] = healthy_isolated / healthy_agents if healthy_agents else 0.0
        wrong = [r for r in healthy if r.get("isolated_agent", "none") != "none"]
        out["false_isolation_rate_case"] = (len(wrong) / len(healthy)) if healthy else 0.0
        exact = [r for r in faulted if r.get("isolated_agent") == r.get("fault_agent")]
        out["isolation_recall_exact"] = len(exact) / len(faulted) if faulted else float("nan")
        out["isolation_precision"] = (sum(1 for r in iso if r.get("fault_injected")
                                          and r.get("isolated_agent") == r.get("fault_agent"))
                                      / len(iso)) if iso else float("nan")
        repaired = [r for r in faulted
                    if _targets_fault(r.get("isolated_agent"), r.get("fault_agent"))]
        out["isolation_repair_coverage"] = len(repaired) / len(faulted) if faulted else float("nan")
    return out


_ORDER = ["detector", "risk", "justifier"]


def _targets_fault(chosen: Optional[str], faulted_agent: Optional[str]) -> bool:
    """A re-invocation counts as correct if it re-runs the faulted agent.

    Because re-invoking agent X also re-runs everything downstream of X, any
    choice at or upstream of the faulted agent repairs it.
    """
    if not chosen or not faulted_agent or chosen not in _ORDER or faulted_agent not in _ORDER:
        return False
    return _ORDER.index(chosen) <= _ORDER.index(faulted_agent)


def summarise_condition(rows: List[dict], threshold: float) -> Dict[str, float]:
    m = detection_metrics([r["label"] for r in rows], [r["prob"] for r in rows], threshold)
    m.update(operational_rates(rows))
    return m


def mean_sd_across_seeds(per_seed: List[Dict[str, float]]) -> Dict[str, float]:
    """Aggregate per-seed summaries into mean +/- SD (proposal requirement)."""
    keys = {k for d in per_seed for k, v in d.items() if isinstance(v, (int, float))}
    out = {}
    for k in sorted(keys):
        vals = [d[k] for d in per_seed if isinstance(d.get(k), (int, float))
                and not (isinstance(d[k], float) and np.isnan(d[k]))]
        if vals:
            out[f"{k}_mean"] = float(np.mean(vals))
            out[f"{k}_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return out
