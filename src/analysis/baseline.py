"""T10: LightGBM on the exact LLM case IDs vs the LLM pipelines (supervisor review, 4 Oct).

Pre-registered in docs/decision_log.md (2026-10-04): a reference, not a hypothesis. The LightGBM
scores come from scripts/baseline_same_cases.py (`lgbm_same_cases.csv`). Threshold = the same
`tune_threshold` rule on the same val cases; deltas = paired cluster bootstrap over shared cases
(LLM seeds averaged per case, because LightGBM has no seed).
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

from src.eval.bootstrap import paired_bootstrap
from src.eval.metrics import detection_metrics, tune_threshold

LLM_REFS = ("C0", "C1", "O1")
MATRIX_COND = ("C2a", "C2b", "C2c", "C2d")        # their case ids = the 200 fault-matrix cases


def load(path: Path | str) -> Optional[pd.DataFrame]:
    """A CSV, or a folder of lgbm_same_cases_<ds>.csv files (one per dataset)."""
    p = Path(path)
    files = sorted(p.glob("lgbm_same_cases*.csv")) if p.is_dir() else ([p] if p.exists() else [])
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else None


def _rows(df: pd.DataFrame) -> List[dict]:
    return [{"case_id": r.case_id, "label": int(r.label), "prob": float(r.prob), "seed": None}
            for r in df.itertuples()]


def compare(cases: pd.DataFrame, base: pd.DataFrame, thresholds: Dict[str, Dict[str, float]],
            datasets: List[str], n_boot: int = 2000, seed: int = 20261004
            ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return (T10 metrics per dataset × variant × subset, T10b deltas LightGBM − LLM)."""
    perf, deltas = [], []
    for ds in datasets:
        b = base[base.dataset == ds]
        if b.empty:
            continue
        mat_ids = set(cases[(cases.dataset == ds) & cases.condition.isin(MATRIX_COND)].case_id)
        for variant in sorted(b.variant.unique()):
            bv = b[b.variant == variant]
            val, test = bv[bv.split == "val"], bv[bv.split == "test"]
            thr = tune_threshold(val.label.tolist(), val.prob.tolist())
            subsets = [("clean (all test cases)", test)]
            if mat_ids:
                subsets.append(("fault matrix subset", test[test.case_id.isin(mat_ids)]))
            for name, sub in subsets:
                if sub.label.nunique() < 2:
                    continue
                m = detection_metrics(sub.label.values, sub.prob.values, thr)
                perf.append({"dataset": ds, "model": f"LightGBM ({variant})", "cases": name, "n": len(sub),
                             "threshold": thr, "PR-AUC": m["pr_auc"], "ROC-AUC": m["roc_auc"],
                             "F1": m["f1"], "precision": m["precision"], "recall": m["recall"]})
            for cond in LLM_REFS:
                llm = cases[(cases.dataset == ds) & (cases.condition == cond)]
                if llm.empty or cond not in thresholds.get(ds, {}):
                    continue
                for metric in ("pr_auc", "f1"):
                    r = paired_bootstrap(llm.to_dict("records"), _rows(test), thresholds[ds][cond], thr,
                                         metric=metric, n_boot=n_boot, seed=seed)
                    deltas.append({"dataset": ds, "LightGBM": variant, "vs": cond, "metric": metric,
                                   "Δ (LightGBM − LLM)": r["observed_diff"], "ci_low": r["ci_low"],
                                   "ci_high": r["ci_high"], "n_cases": r["n_cases"],
                                   "CI excludes 0": r["significant"]})
    return pd.DataFrame(perf), pd.DataFrame(deltas)


def tables(cases: pd.DataFrame, base_path: Path | str, thresholds: Dict[str, Dict[str, float]],
           datasets: List[str], n_boot: int = 2000) -> Dict[str, tuple]:
    """T10/T10b in the export.write_tables format; {} when the baseline file does not exist yet."""
    base = load(base_path)
    if base is None or cases.empty:
        return {}
    perf, deltas = compare(cases, base, thresholds, datasets, n_boot)
    return {"T10": (perf, "LightGBM scored on the exact LLM case IDs (threshold tuned on the same "
                          "val cases; reference, not a hypothesis)."),
            "T10b": (deltas, "LightGBM − LLM on shared cases (paired cluster bootstrap 95% CI; "
                             "LLM seeds averaged per case).")}
