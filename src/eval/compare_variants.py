"""Iterate #2 decision: does prompt/serialisation set v2 beat v1? (docs/ITERATE_1_REVIEW.md)

Compares the clean VALIDATION runs (C0val, C1val) of two result folders on the same
validation case ids (paired), so the test set plays no part in choosing the method.

Pre-registered rule (written before iterate #2 ran):
  * adopt v2 if C1val ROC-AUC improves by >= 0.05 on BOTH datasets;
  * if v2's C1val ROC-AUC is still below 0.60 on a dataset, try the secondary backbone
    (Gemma 3 4B) there before the final run, and report the weak-signal finding.

  python -m src.eval.compare_variants results_iter results_iter2
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

MIN_GAIN = 0.05
SIGNAL_FLOOR = 0.60
DATASETS = ("ieee", "elliptic")
CONDS = ("C1val", "C0val")


def roc_auc(y: np.ndarray, p: np.ndarray) -> float:
    """Rank-based ROC-AUC with ties counted as one half."""
    pos, neg = p[y == 1], p[y == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    diff = pos[:, None] - neg[None, :]
    return float(((diff > 0).sum() + 0.5 * (diff == 0).sum()) / (len(pos) * len(neg)))


def load(root: Path, cond: str, ds: str) -> Dict[str, dict]:
    f = root / cond / ds / "seed11.jsonl"
    if not f.exists():
        return {}
    return {r["case_id"]: r for r in map(json.loads, f.read_text().splitlines()) if r}


def describe(rows: List[dict]) -> Dict[str, float]:
    y = np.array([r["label"] for r in rows]); p = np.array([r["prob"] for r in rows], float)
    return {"roc_auc": roc_auc(y, p), "distinct_scores": int(len(set(np.round(p, 2)))),
            "flagged_share": float(np.mean([r["pred"] for r in rows])),
            "parse_fail": float(np.mean([r["parse_fail"] for r in rows])), "n": len(rows)}


def paired_delta(a: Dict[str, dict], b: Dict[str, dict], n_boot: int = 2000, seed: int = 0):
    ids = sorted(set(a) & set(b))
    y = np.array([a[i]["label"] for i in ids])
    pa = np.array([a[i]["prob"] for i in ids], float); pb = np.array([b[i]["prob"] for i in ids], float)
    obs = roc_auc(y, pb) - roc_auc(y, pa)
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n_boot):
        k = rng.integers(0, len(ids), len(ids))
        d.append(roc_auc(y[k], pb[k]) - roc_auc(y[k], pa[k]))
    lo, hi = np.nanpercentile(d, [2.5, 97.5])
    return {"delta_roc_auc": float(obs), "ci_low": float(lo), "ci_high": float(hi), "n_paired": len(ids)}


def compare(v1_root: Path, v2_root: Path) -> Dict:
    out: Dict = {"rule": f"adopt v2 if C1val ROC-AUC gain >= {MIN_GAIN} on both datasets; "
                         f"floor {SIGNAL_FLOOR}", "datasets": {}}
    adopt = True
    for ds in DATASETS:
        entry = {}
        for cond in CONDS:
            a, b = load(v1_root, cond, ds), load(v2_root, cond, ds)
            if not a or not b:
                entry[cond] = "missing"
                continue
            entry[cond] = {"v1": describe(list(a.values())), "v2": describe(list(b.values())),
                           **paired_delta(a, b)}
        c1 = entry.get("C1val")
        if not isinstance(c1, dict):
            adopt = False
            entry["verdict"] = "no C1val comparison available"
        else:
            gain_ok = c1["delta_roc_auc"] >= MIN_GAIN
            floor_ok = c1["v2"]["roc_auc"] >= SIGNAL_FLOOR
            adopt &= gain_ok
            entry["verdict"] = (("gain OK" if gain_ok else "gain below threshold") + "; " +
                                ("signal above floor" if floor_ok else
                                 "signal below floor -> try Gemma 3 4B on this dataset"))
        out["datasets"][ds] = entry
    out["decision"] = "ADOPT v2" if adopt else "DO NOT ADOPT v2 (see per-dataset verdicts)"
    return out


def render(res: Dict) -> str:
    L = [f"Rule: {res['rule']}", ""]
    for ds, e in res["datasets"].items():
        L.append(f"== {ds}: {e.get('verdict')}")
        for cond in CONDS:
            c = e.get(cond)
            if not isinstance(c, dict):
                L.append(f"  {cond}: {c}")
                continue
            L.append(f"  {cond}: ROC-AUC v1 {c['v1']['roc_auc']:.3f} -> v2 {c['v2']['roc_auc']:.3f}  "
                     f"(delta {c['delta_roc_auc']:+.3f}, 95% CI {c['ci_low']:+.3f}..{c['ci_high']:+.3f}, "
                     f"n={c['n_paired']})")
            L.append(f"         distinct scores {c['v1']['distinct_scores']} -> {c['v2']['distinct_scores']}; "
                     f"flagged {c['v1']['flagged_share']:.0%} -> {c['v2']['flagged_share']:.0%}; "
                     f"parse-fail {c['v1']['parse_fail']:.0%} -> {c['v2']['parse_fail']:.0%}")
    L.append("")
    L.append(f"DECISION: {res['decision']}")
    return "\n".join(L)


if __name__ == "__main__":
    print(render(compare(Path(sys.argv[1]), Path(sys.argv[2]))))
