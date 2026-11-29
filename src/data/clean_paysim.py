"""PaySim cleaning, time-ordered split, LightGBM reference and serialisation (profile `ds3`).

Pre-registered in docs/decision_log.md (A25, 5 Oct 2026): PaySim (Lopez-Rojas, Elmir & Axelsson 2016;
Kaggle `ealaxi/paysim1`, CC BY-SA 4.0). Types TRANSFER and CASH_OUT only (the only types with fraud);
time-ordered by `step`, 64 / 16 / 20 by row order (as IEEE); k = 6 features = every usable one
(LightGBM gain only orders them); nameOrig/nameDest (IDs), step (split key) and isFlaggedFraud (the
simulator's own rule) are excluded.

Run:  python -m src.data.clean_paysim --raw data/raw/paysim --out data/interim
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd

from src.data.clean_ieee import _fmt, _gate

N_ROWS_EXPECTED = 6_362_620          # full log, all five types
N_FRAUD_EXPECTED = 8_213             # every fraud is a TRANSFER or a CASH_OUT
TYPES = ("TRANSFER", "CASH_OUT")
FEATURES = ["amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest", "type"]
FRIENDLY = {
    "type": "Transaction type",
    "amount": "Amount",
    "oldbalanceOrg": "Sender balance before",
    "newbalanceOrig": "Sender balance after",
    "oldbalanceDest": "Recipient balance before",
    "newbalanceDest": "Recipient balance after",
}
HEADER_FILE = Path(__file__).resolve().parents[1] / "llm" / "prompts" / "header_paysim_v2.txt"


def load_and_clean(raw_dir: str | Path, expect_full: bool = True) -> pd.DataFrame:
    """Load the PaySim log, keep TRANSFER/CASH_OUT, order by step, split 64/16/20 by row order."""
    raw = Path(raw_dir)
    files = sorted(raw.glob("*.csv"))
    _gate(len(files) == 1, f"expected one PaySim CSV in {raw}, found {len(files)}")
    df = pd.read_csv(files[0])
    if expect_full:                  # integrity gate -- stop early rather than analyse wrong data
        _gate(len(df) == N_ROWS_EXPECTED, f"expected {N_ROWS_EXPECTED} rows, got {len(df)}")
        _gate(int(df.isFraud.sum()) == N_FRAUD_EXPECTED, "unexpected fraud count")
    _gate(set(df.loc[df.isFraud == 1, "type"]) <= set(TYPES), "fraud outside TRANSFER/CASH_OUT")
    df["row_id"] = np.arange(len(df), dtype=np.int64)          # position in the original log
    df = df[df["type"].isin(TYPES)].copy()
    f64 = df.select_dtypes("float64").columns
    df[f64] = df[f64].astype("float32")
    df = df.sort_values(["step", "row_id"], kind="stable").reset_index(drop=True)
    n = len(df)
    a, b = int(0.64 * n), int(0.80 * n)
    df["split"] = np.where(df.index < a, "train", np.where(df.index < b, "val", "test"))
    return df


def fit_reference_model(df: pd.DataFrame, seed: int = 42) -> Tuple[List[str], float]:
    """LightGBM with the IEEE reference parameters, on the six features; returns them ordered by
    gain (all six are kept) and the test PR-AUC at true prevalence."""
    import lightgbm as lgb
    from sklearn.metrics import average_precision_score, roc_auc_score

    X = df[FEATURES].copy()
    X["type"] = X["type"].astype("category")
    y = df.isFraud
    tr, va, te = (df.split == s for s in ("train", "val", "test"))
    model = lgb.LGBMClassifier(
        n_estimators=2000, learning_rate=0.03, num_leaves=64,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
        random_state=seed, n_jobs=-1, verbose=-1,
    )
    model.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], eval_metric="average_precision",
              callbacks=[lgb.early_stopping(100, verbose=False)])
    p_te = model.predict_proba(X[te])[:, 1]
    pr_auc = float(average_precision_score(y[te], p_te))
    fit_reference_model.last = {"reference_pr_auc_true_prevalence": pr_auc,
                                "reference_roc_auc": float(roc_auc_score(y[te], p_te)),
                                "test_prevalence": float(y[te].mean()),
                                "best_iteration": int(model.best_iteration_ or 0)}
    imp = pd.Series(model.booster_.feature_importance("gain"), index=FEATURES)
    order = imp.sort_values(ascending=False, kind="stable").index.tolist()
    return order, pr_auc


def header() -> str:
    """Case-text header: a prompt-locked file (the only new text ds3 adds; A25)."""
    return HEADER_FILE.read_text(encoding="utf-8").strip()


def serialise_row(row, features: List[str], ctx=None) -> str:
    """v2 (ctx given): each value annotated with training-split percentile and relative fraud
    rate (src/data/context.py), exactly as IEEE. Category values are shown in lower case."""
    from src.data.context import describe
    lines = []
    for f in features:
        v = row[f]
        if f == "type":
            v = str(v).lower()
        lines.append(f"- {FRIENDLY.get(f, f)}: {_fmt(v)}{describe(v, f, ctx)}")
    return f"{header()}\n" + "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/paysim")
    ap.add_argument("--out", default="data/interim")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-integrity", action="store_true", help="tests only: synthetic logs")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print("Loading and cleaning PaySim (TRANSFER + CASH_OUT) ...")
    df = load_and_clean(args.raw, expect_full=not args.no_integrity)
    df["type"] = df["type"].str.lower()          # context categories match the serialised text
    df.to_parquet(out / "paysim_clean.parquet", index=False)
    print(f"  rows={len(df):,}  fraud={df.isFraud.mean():.4f}")
    print("  split sizes:", df.split.value_counts().to_dict())

    print("Fitting LightGBM reference model ...")
    top, pr_auc = fit_reference_model(df, args.seed)
    (out / "paysim_top_features.json").write_text(json.dumps(
        {"top_k": len(top), "features": top, "reference_pr_auc_true_prevalence": pr_auc,
         "seed": args.seed, **fit_reference_model.last}, indent=2))
    print(f"  reference PR-AUC (true prevalence, test split) = {pr_auc:.4f}; order {top}")
    if not args.no_integrity:
        from src.obs.scores import record_scores
        record_scores("reference", "paysim", "LightGBM", fit_reference_model.last,
                      note="PaySim TRANSFER+CASH_OUT, step-ordered split, true prevalence")


if __name__ == "__main__":
    main()
