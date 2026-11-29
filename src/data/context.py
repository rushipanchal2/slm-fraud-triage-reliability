"""Feature context for serialisation v2 (iterate #2, docs/ITERATE_1_REVIEW.md).

Iterate #1 showed that raw values of anonymised features carry no usable meaning for a
language model (ROC-AUC ≈ 0.5). v2 annotates every serialised value with statistics
fitted on the TRAINING split only (never on evaluated cases):

    - Transaction amount (USD): 34.92 [pct 18, fraud x0.6]

  pct      the value's percentile among training cases
  fraud xR how often fraud occurred among training cases with values in the same decile
           (or the same category, or also missing), relative to the overall training rate;
           x1.0 = average, x2.0 = twice as often

Following the statistics-aware, importance-guided serialisation of Tan, Ma and Zhang (2025).
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

MIN_CATEGORY_COUNT = 50
LEGEND = ("Each feature value is followed by [pct P, fraud xR]: P is the value's percentile among "
          "past cases; R is how often fraud occurred among past cases with similar values, "
          "relative to the average (x1.0 = average, x2.0 = twice as often, x0.5 = half as often). "
          "Anonymised features carry meaning only through these statistics.")


def _is_numeric(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def fit_context(train: pd.DataFrame, feats: List[str], label_col: str) -> Dict:
    """Per-feature statistics from training rows only."""
    y = train[label_col].astype(float)
    overall = float(y.mean())
    ctx: Dict = {"overall_rate": overall, "label_col": label_col, "features": {}}
    for f in feats:
        col = train[f]
        miss = col.isna()
        entry: Dict = {"missing_ratio": (float(y[miss].mean()) / overall) if miss.sum() >= MIN_CATEGORY_COUNT and overall else None}
        if _is_numeric(col):
            v = col[~miss].astype(float)
            yv = y[~miss]
            if len(v) < 20:
                ctx["features"][f] = entry
                continue
            q = np.quantile(v, np.linspace(0, 1, 101))
            edges = np.unique(np.quantile(v, np.linspace(0, 1, 11)))
            b = np.clip(np.searchsorted(edges, v, side="right") - 1, 0, max(len(edges) - 2, 0))
            ratios = []
            for i in range(max(len(edges) - 1, 1)):
                m = b == i
                ratios.append(float(yv[m].mean()) / overall if m.sum() and overall else 1.0)
            entry.update({"kind": "num", "q": [float(x) for x in q],
                          "edges": [float(x) for x in edges], "ratios": ratios})
        else:
            vc = col[~miss].astype(str).value_counts()
            keep = vc[vc >= MIN_CATEGORY_COUNT].index
            rates = {k: float(y[col.astype(str) == k].mean()) / overall for k in keep} if overall else {}
            entry.update({"kind": "cat", "ratios": rates})
        ctx["features"][f] = entry
    return ctx


def describe(value, feature: str, ctx: Optional[Dict]) -> str:
    """The ' [pct P, fraud xR]' annotation for one value ('' without context)."""
    if not ctx or feature not in ctx.get("features", {}):
        return ""
    e = ctx["features"][feature]
    if value is None or (isinstance(value, float) and math.isnan(value)) or \
            (not isinstance(value, str) and pd.isna(value)):
        r = e.get("missing_ratio")
        return f" [missing, fraud x{r:.1f}]" if r is not None else ""
    if e.get("kind") == "num":
        try:
            v = float(value)
        except (TypeError, ValueError):
            return ""
        pct = int(np.clip(np.searchsorted(e["q"], v, side="right") - 1, 0, 100))
        edges = e["edges"]
        i = int(np.clip(np.searchsorted(edges, v, side="right") - 1, 0, max(len(edges) - 2, 0)))
        r = e["ratios"][min(i, len(e["ratios"]) - 1)]
        return f" [pct {pct}, fraud x{r:.1f}]"
    if e.get("kind") == "cat":
        r = e["ratios"].get(str(value).strip().lower(), e["ratios"].get(str(value)))
        return f" [fraud x{r:.1f}]" if r is not None else " [rare value]"
    return ""


def few_shot_block(examples: List[Dict]) -> str:
    """Render labelled reference cases (training split) for the prompt."""
    parts = ["REFERENCE EXAMPLES (past cases with known outcomes):"]
    for i, ex in enumerate(examples, 1):
        parts.append(f"Example {i}: outcome = {'FRAUD' if ex['label'] == 1 else 'LEGITIMATE'}\n{ex['text']}")
    return "\n\n".join(parts)
