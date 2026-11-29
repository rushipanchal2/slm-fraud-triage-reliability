"""T13: RQ1 fault-to-impact map exactly as the proposal words it (§3, RQ1): loss per fault class
RELATIVE TO THE SINGLE-SLM BASELINE (C0) on PR-AUC, F1, precision, recall and faithfulness, with the
linear-pipeline contrast (C1) alongside. Reads `<results>/tables/<ds>/fault_to_impact.csv`, which
src.eval.report writes (paired cluster bootstrap CIs). Loss = baseline − faulted (positive = worse).
Reporting rule logged in docs/decision_log.md (2026-10-04) before any final result.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import pandas as pd


def _ci(r, key: str) -> str:
    v, lo, hi = r.get(key), r.get(key + "_ci_low"), r.get(key + "_ci_high")
    if pd.isna(v):
        return "—"
    return f"{v:+.3f} [{lo:+.3f}, {hi:+.3f}]" if pd.notna(lo) else f"{v:+.3f}"


def _f(r, key: str) -> str:
    v = r.get(key)
    return "—" if v is None or pd.isna(v) else f"{v:.3f}"


def table(results: Path | str, datasets: List[str]) -> pd.DataFrame:
    rows = []
    for ds in datasets:
        p = Path(results) / "tables" / ds / "fault_to_impact.csv"
        if not p.exists():
            continue
        for _, r in pd.read_csv(p).iterrows():
            r = r.to_dict()
            rows.append({
                "dataset": ds, "fault": r["fault_class"], "n": r.get("n_matrix_cases"),
                "PR-AUC C0 → faulted": f"{_f(r, 'pr_auc_c0')} → {_f(r, 'pr_auc_faulted')}",
                "F1 C0 → faulted": f"{_f(r, 'f1_c0')} → {_f(r, 'f1_faulted')}",
                "precision C0 → faulted": f"{_f(r, 'precision_c0')} → {_f(r, 'precision_faulted')}",
                "recall C0 → faulted": f"{_f(r, 'recall_c0')} → {_f(r, 'recall_faulted')}",
                "PR-AUC loss vs C0 [CI]": _ci(r, "degradation_pr_auc_vs_c0"),
                "F1 loss vs C0 [CI]": _ci(r, "degradation_f1_vs_c0"),
                "faithfulness loss vs C0": _f(r, "degradation_faithfulness_vs_c0"),
                "F1 loss vs C1 [CI]": _ci(r, "degradation_f1_vs_c1"),
                "faithfulness loss vs C1": _f(r, "degradation_faithfulness_vs_c1"),
            })
    return pd.DataFrame(rows)


def tables(results: Path | str, datasets: List[str]) -> Dict[str, tuple]:
    t = table(results, datasets)
    if t.empty:
        return {}
    return {"T13": (t, "RQ1 fault-to-impact map as worded in the proposal: loss relative to the single-SLM "
                       "baseline C0 (and to the linear pipeline C1); loss = baseline − faulted, paired "
                       "cluster bootstrap 95% CI.")}
