"""IEEE-CIS cleaning, time-ordered split, LightGBM reference and serialisation.

Handbook Steps 2.1-2.3.  Every function is deterministic given the config.

Run:  python -m src.data.clean_ieee --raw data/raw/ieee --out data/interim
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd

N_ROWS_EXPECTED = 590_540
FRAUD_RATE_EXPECTED = 0.035

FRIENDLY = {
    "TransactionAmt": "Transaction amount (USD)",
    "ProductCD": "Product code",
    "card1": "Card identifier 1", "card2": "Card identifier 2",
    "card3": "Card identifier 3", "card5": "Card identifier 5",
    "card4": "Card network", "card6": "Card type",
    "P_emaildomain": "Purchaser email domain",
    "R_emaildomain": "Recipient email domain",
    "DeviceType": "Device type", "DeviceInfo": "Device info",
    "addr1": "Billing region code", "addr2": "Billing country code",
    "dist1": "Distance feature 1", "dist2": "Distance feature 2",
    "hour": "Hour of day",
}



def _gate(ok, msg: str) -> None:
    """Integrity gate (explicit: `assert` is skipped under python -O)."""
    if not ok:
        raise SystemExit(f"integrity gate failed: {msg}")

def load_and_clean(raw_dir: str | Path) -> pd.DataFrame:
    """Load, join identity, downcast, derive time features, split by time."""
    raw = Path(raw_dir)
    tr = pd.read_csv(raw / "train_transaction.csv")
    idn = pd.read_csv(raw / "train_identity.csv")
    df = tr.merge(idn, on="TransactionID", how="left")

    # integrity gate -- stop early rather than silently analysing wrong data
    _gate(len(df) == N_ROWS_EXPECTED, f"expected {N_ROWS_EXPECTED} rows, got {len(df)}")
    _gate(abs(df.isFraud.mean() - FRAUD_RATE_EXPECTED) < 0.003, "unexpected fraud rate")
    _gate(df.TransactionID.is_unique, "TransactionID not unique")
    f64 = df.select_dtypes("float64").columns
    df[f64] = df[f64].astype("float32")

    df = df.sort_values("TransactionDT").reset_index(drop=True)
    df["hour"] = (df.TransactionDT // 3600) % 24
    df["day"] = df.TransactionDT // 86400

    for c in df.select_dtypes("object").columns:
        df[c] = df[c].astype(str).str.strip().str.lower().replace({"nan": np.nan})

    # time-ordered split: never random (prevents future-into-past leakage)
    n = len(df)
    a, b = int(0.64 * n), int(0.80 * n)
    df["split"] = np.where(df.index < a, "train",
                           np.where(df.index < b, "val", "test"))
    return df


def fit_reference_model(df: pd.DataFrame, top_k: int = 25, seed: int = 42
                        ) -> Tuple[List[str], float]:
    """LightGBM: ranks features AND provides the non-LLM reference PR-AUC.

    Reported at TRUE prevalence on the test split -- this is the operational
    anchor the proposal requires.
    """
    import lightgbm as lgb
    from sklearn.metrics import average_precision_score

    drop = ["isFraud", "TransactionID", "TransactionDT", "split", "day"]
    X = df.drop(columns=[c for c in drop if c in df.columns])
    y = df.isFraud
    for c in X.select_dtypes("object").columns:
        X[c] = X[c].astype("category")

    tr, va, te = (df.split == s for s in ("train", "val", "test"))
    model = lgb.LGBMClassifier(
        n_estimators=2000, learning_rate=0.03, num_leaves=64,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
        random_state=seed, n_jobs=-1, verbose=-1,
    )
    model.fit(X[tr], y[tr], eval_set=[(X[va], y[va])],
              eval_metric="average_precision",
              callbacks=[lgb.early_stopping(100, verbose=False)])

    p_te = model.predict_proba(X[te])[:, 1]
    pr_auc = float(average_precision_score(y[te], p_te))
    from sklearn.metrics import roc_auc_score
    fit_reference_model.last = {"reference_pr_auc_true_prevalence": pr_auc,
                                "reference_roc_auc": float(roc_auc_score(y[te], p_te)),
                                "test_prevalence": float(y[te].mean()),
                                "best_iteration": int(model.best_iteration_ or 0)}
    imp = pd.Series(model.booster_.feature_importance("gain"),
                    index=X.columns).sort_values(ascending=False)
    return imp.index[:top_k].tolist(), pr_auc


def _fmt(v) -> str:
    if pd.isna(v):
        return "missing"          # missingness is informative -- never imputed
    if isinstance(v, (float, np.floating)):
        return f"{v:.2f}".rstrip("0").rstrip(".")
    return str(v)


def serialise_row(row: pd.Series, features: List[str], ctx=None) -> str:
    """v1: raw values. v2 (ctx given): each value annotated with training-split
    percentile and relative fraud rate (src/data/context.py)."""
    from src.data.context import describe
    lines = [f"- {FRIENDLY.get(f, f)}: {_fmt(row[f])}{describe(row[f], f, ctx)}" for f in features]
    return ("Card-not-present e-commerce transaction. Feature values:\n"
            + "\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/ieee")
    ap.add_argument("--out", default="data/interim")
    ap.add_argument("--top-k", type=int, default=25)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print("Loading and cleaning IEEE-CIS ...")
    df = load_and_clean(args.raw)
    df.to_parquet(out / "ieee_clean.parquet", index=False)
    print(f"  rows={len(df):,}  fraud={df.isFraud.mean():.4f}")
    print("  split sizes:", df.split.value_counts().to_dict())

    print("Fitting LightGBM reference model ...")
    top, pr_auc = fit_reference_model(df, args.top_k, args.seed)
    (out / "ieee_top_features.json").write_text(json.dumps(
        {"top_k": args.top_k, "features": top,
         "reference_pr_auc_true_prevalence": pr_auc, "seed": args.seed}, indent=2))
    print(f"  reference PR-AUC (true prevalence, test split) = {pr_auc:.4f}")
    print(f"  top-{args.top_k} features written to {out/'ieee_top_features.json'}")
    from src.obs.scores import record_scores
    record_scores("reference", "ieee", "LightGBM", fit_reference_model.last,
                  note="full IEEE-CIS, time split, true prevalence")
    print("  >> record both numbers in docs/decision_log.md")


if __name__ == "__main__":
    main()
