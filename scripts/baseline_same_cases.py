"""LightGBM scored on the EXACT case IDs the LLM pipelines saw (supervisor review, 4 Oct).

Pre-registered in docs/decision_log.md (4 Oct 2026). Reads only: the cleaned data
(`src.data.clean_*`) and the case sets in <cases-dir>/<ds>_{clean,val}.jsonl, joined by
`meta.source_id`. Same LightGBM params and seed as the reference model, refit with the LLM
validation cases removed from every row the model sees (so the val-tuned threshold is
out-of-sample). Two variants: `all` (the reference feature set) and `topk` (only the features
the LLM sees). Nothing here touches the experiment.

Run (after `python -m src.data.clean_<ds>` has written data/interim/):
  python scripts/baseline_same_cases.py --datasets ieee,elliptic \
      --cases-dir results_final/cases --out thesis_results/final/baseline
Output per dataset: lgbm_same_cases_<ds>.csv (case_id, dataset, split, label, variant, prob)
+ lgbm_meta_<ds>.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.build_cases import read_jsonl  # noqa: E402

SEED = 42                      # the reference model's seed (src/data/clean_*.py main())
N_JOBS = int(os.environ.get("LGBM_N_JOBS", "-1"))   # -1 as in the reference model; tests use 1
IEEE_DROP = ["isFraud", "TransactionID", "TransactionDT", "split", "day"]


def case_ids(cases_dir: Path, ds: str) -> Dict[str, List[dict]]:
    """split -> cases. `clean` holds the 600 test cases (the fault matrix is a subset)."""
    out = {}
    for split in ("clean", "val"):
        p = cases_dir / f"{ds}_{split}.jsonl"
        if not p.exists():
            raise SystemExit(f"missing case set {p}")
        out[split] = read_jsonl(p)
    return out


def _ap_auc(y, p) -> Tuple[float, float]:
    from sklearn.metrics import average_precision_score, roc_auc_score
    return float(average_precision_score(y, p)), float(roc_auc_score(y, p))


def fit_ieee(df: pd.DataFrame, feats: List[str] | None, exclude: set):
    """clean_ieee.fit_reference_model, refit without the excluded TransactionIDs."""
    import lightgbm as lgb
    X = df.drop(columns=[c for c in IEEE_DROP if c in df.columns])
    if feats is not None:
        X = X[feats]
    for c in X.select_dtypes("object").columns:
        X[c] = X[c].astype("category")
    keep = ~df.TransactionID.isin(exclude)
    tr, va = (df.split == "train") & keep, (df.split == "val") & keep
    m = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.03, num_leaves=64,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
                           random_state=SEED, n_jobs=N_JOBS, verbose=-1)
    m.fit(X[tr], df.isFraud[tr], eval_set=[(X[va], df.isFraud[va])],
          eval_metric="average_precision", callbacks=[lgb.early_stopping(100, verbose=False)])
    te = df.split == "test"
    full = _ap_auc(df.isFraud[te], m.predict_proba(X[te])[:, 1])
    return (lambda ids: m.predict_proba(X.loc[ids])[:, 1]), full, int(m.best_iteration_ or 0)


def fit_elliptic(df: pd.DataFrame, feats: List[str] | None, exclude: set):
    """clean_elliptic.rank_features, refit without the excluded txIds."""
    import lightgbm as lgb
    cols = feats or [c for c in df.columns if c.startswith("local_")]
    tr = df[(df.split == "train_val") & (df.label >= 0) & ~df.txId.isin(exclude)]
    m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31,
                           random_state=SEED, n_jobs=N_JOBS, verbose=-1)
    m.fit(tr[cols], tr.label)
    te = df[(df.split == "test") & (df.label >= 0)]
    full = _ap_auc(te.label, m.predict_proba(te[cols])[:, 1])
    return (lambda ids: m.predict_proba(df.loc[ids, cols])[:, 1]), full, 400


def fit_paysim(df: pd.DataFrame, feats: List[str] | None, exclude: set):
    """clean_paysim.fit_reference_model, refit without the excluded row_ids (ds3, A28)."""
    import lightgbm as lgb
    from src.data.clean_paysim import FEATURES
    X = df[feats or FEATURES].copy()
    if "type" in X:
        X["type"] = X["type"].astype("category")
    keep = ~df.row_id.isin(exclude)
    tr, va = (df.split == "train") & keep, (df.split == "val") & keep
    m = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.03, num_leaves=64,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
                           random_state=SEED, n_jobs=N_JOBS, verbose=-1)
    m.fit(X[tr], df.isFraud[tr], eval_set=[(X[va], df.isFraud[va])],
          eval_metric="average_precision", callbacks=[lgb.early_stopping(100, verbose=False)])
    te = df.split == "test"
    full = _ap_auc(df.isFraud[te], m.predict_proba(X[te])[:, 1])
    return (lambda ids: m.predict_proba(X.loc[ids])[:, 1]), full, int(m.best_iteration_ or 0)


def llm_features(cases_dir: Path, ds: str) -> List[str] | None:
    """The features the LLM actually saw: keys of the v2 context the case sets were built with."""
    p = cases_dir / f"{ds}_context.json"
    return list(json.loads(p.read_text())["features"]) if p.exists() else None


def score_dataset(ds: str, interim: Path, cases: Dict[str, List[dict]],
                  feats: List[str] | None = None) -> Tuple[List[dict], Dict]:
    recomputed = json.loads((interim / f"{ds}_top_features.json").read_text())["features"]
    feats = feats or recomputed
    if ds == "ieee":
        df = pd.read_parquet(interim / "ieee_clean.parquet")
        key, ycol, fit = "TransactionID", "isFraud", fit_ieee
    elif ds == "paysim":
        df = pd.read_parquet(interim / "paysim_clean.parquet")
        key, ycol, fit = "row_id", "isFraud", fit_paysim
    else:
        df = pd.read_parquet(interim / "elliptic_clean.parquet")
        key, ycol, fit = "txId", "label", fit_elliptic
    pos = pd.Series(df.index, index=df[key])            # source_id -> row label
    val_src = {int(c["meta"]["source_id"]) for c in cases["val"]}

    rows, meta = [], {"n": {s: len(c) for s, c in cases.items()}, "variants": {}, "topk_features": feats,
                      "topk_matches_recomputed_ranking": sorted(feats) == sorted(recomputed),
                      "topk_overlap_with_recomputed": len(set(feats) & set(recomputed)),
                      "recomputed_topk": recomputed}
    for variant, fs in (("all", None), ("topk", feats)):
        predict, (pr_full, roc_full), iters = fit(df, fs, val_src)
        meta["variants"][variant] = {"n_features": len(fs) if fs else "all",
                                     "full_test_pr_auc_true_prevalence": pr_full,
                                     "full_test_roc_auc": roc_full, "iterations": iters}
        for split, cs in cases.items():
            src = [int(c["meta"]["source_id"]) for c in cs]
            missing = [s for s in src if s not in pos.index]
            if missing:
                raise SystemExit(f"[{ds}] {len(missing)} case source_ids not in the cleaned data")
            idx = pos.loc[src].values
            truth = df.loc[idx, ycol].astype(int).values
            labels = np.array([int(c["label"]) for c in cs])
            if not (truth == labels).all():                  # the join must be exact
                raise SystemExit(f"[{ds}] label mismatch between case set and data ({split})")
            p = predict(idx)
            rows += [{"case_id": c["case_id"], "dataset": ds,
                      "split": "test" if split == "clean" else "val",
                      "label": int(c["label"]), "variant": variant, "prob": float(pi)}
                     for c, pi in zip(cs, p)]
    return rows, meta


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="ieee,elliptic")
    ap.add_argument("--cases-dir", default="results_final/cases")
    ap.add_argument("--interim", default="data/interim")
    ap.add_argument("--out", default="thesis_results/final/baseline")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for ds in a.datasets.split(","):                 # one file per dataset: runs can be split
        r, m = score_dataset(ds, Path(a.interim), case_ids(Path(a.cases_dir), ds),
                             llm_features(Path(a.cases_dir), ds))
        m.update(seed=SEED, pre_registered="docs/decision_log.md 2026-10-04",
                 exclusion="LLM val cases removed from training and early stopping")
        pd.DataFrame(r).to_csv(out / f"lgbm_same_cases_{ds}.csv", index=False)
        (out / f"lgbm_meta_{ds}.json").write_text(json.dumps(m, indent=2))
        print(f"[{ds}] scored {len(r)} rows -> {out/f'lgbm_same_cases_{ds}.csv'}; full-test PR-AUC "
              + ", ".join(f"{v}={x['full_test_pr_auc_true_prevalence']:.4f}"
                          for v, x in m["variants"].items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
