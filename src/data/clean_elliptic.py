"""Elliptic cleaning, temporal split and k-hop subgraph serialisation (Step 2.4).

Run: python -m src.data.clean_elliptic --raw data/raw/elliptic --out data/interim
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

N_NODES, N_EDGES, N_ILLICIT, N_LICIT = 203_769, 234_355, 4_545, 42_019
TRAIN_MAX_STEP = 34          # steps 1-34 tuning; 35-49 reported test
LATE_SHIFT_STEP = 43         # Weber et al.: detection degrades after a market shutdown



def _gate(ok, msg: str) -> None:
    """Integrity gate (explicit: `assert` is skipped under python -O)."""
    if not ok:
        raise SystemExit(f"integrity gate failed: {msg}")

def load_and_clean(raw_dir: str | Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    raw = Path(raw_dir)
    feat = pd.read_csv(raw / "elliptic_txs_features.csv", header=None)
    feat.columns = (["txId", "time_step"]
                    + [f"local_{i}" for i in range(1, 94)]
                    + [f"agg_{i}" for i in range(1, 73)])
    cls = pd.read_csv(raw / "elliptic_txs_classes.csv")
    edges = pd.read_csv(raw / "elliptic_txs_edgelist.csv")

    df = feat.merge(cls, on="txId", how="left")
    df["label"] = df["class"].map({"1": 1, "2": 0, "unknown": -1}).fillna(-1).astype(int)

    _gate(len(df) == N_NODES, f"expected {N_NODES} nodes, got {len(df)}")
    _gate(len(edges) == N_EDGES, f"expected {N_EDGES} edges, got {len(edges)}")
    _gate((df.label == 1).sum() == N_ILLICIT, "illicit count mismatch")
    _gate((df.label == 0).sum() == N_LICIT, "licit count mismatch")
    _gate(df.time_step.between(1, 49).all(), "time steps outside 1-49")
    df["split"] = np.where(df.time_step <= TRAIN_MAX_STEP, "train_val", "test")
    return df, edges


def build_graph(edges: pd.DataFrame):
    import networkx as nx
    G = nx.DiGraph()
    G.add_edges_from(edges[["txId1", "txId2"]].itertuples(index=False, name=None))
    return G


def rank_features(df: pd.DataFrame, top_k: int = 15, seed: int = 42) -> List[str]:
    """Rank local features on labelled nodes from the EARLY steps only.

    The same model, scored on the labelled test window at its true illicit
    prevalence, is the non-LLM reference for Elliptic (reported overall and for
    steps 35-42 vs 43-49, either side of the dark-market shutdown).
    """
    import lightgbm as lgb
    from sklearn.metrics import average_precision_score, roc_auc_score
    cols = [c for c in df.columns if c.startswith("local_")]
    tr = df[(df.split == "train_val") & (df.label >= 0)]
    m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31,
                           random_state=seed, n_jobs=-1, verbose=-1)
    m.fit(tr[cols], tr.label)
    te = df[(df.split == "test") & (df.label >= 0)]
    p = m.predict_proba(te[cols])[:, 1]
    ref = {"reference_pr_auc_true_prevalence": float(average_precision_score(te.label, p)),
           "reference_roc_auc": float(roc_auc_score(te.label, p)),
           "test_prevalence": float(te.label.mean())}
    for name, mask in (("35_42", te.time_step <= LATE_SHIFT_STEP - 1),
                       ("43_49", te.time_step >= LATE_SHIFT_STEP)):
        if mask.any() and te.label[mask].nunique() > 1:
            ref[f"reference_pr_auc_steps_{name}"] = float(
                average_precision_score(te.label[mask], p[mask.values]))
    rank_features.last = ref
    imp = pd.Series(m.booster_.feature_importance("gain"), index=cols)
    return imp.sort_values(ascending=False).index[:top_k].tolist()


def khop(G, node, step_of: Dict[int, int], k: int = 2, cap: int = 8) -> List[List[int]]:
    """Deterministic, time-respecting k-hop neighbourhood (leakage guard)."""
    U = G.to_undirected(as_view=True)
    frontier, seen, hops = {node}, {node}, []
    for _ in range(k):
        nxt = sorted({n for u in frontier if u in U for n in U.neighbors(u)} - seen)
        nxt = [n for n in nxt if step_of.get(n, 10**9) <= step_of[node]][:cap]
        hops.append(nxt)
        seen |= set(nxt)
        frontier = set(nxt)
    return hops


def serialise_node(row, G, X: pd.DataFrame, top_local: List[str],
                   step_of: Dict[int, int], k: int = 2, cap: int = 8, ctx=None) -> str:
    """Serialise ONE node (row = dict or Series). Neighbour LABELS are never included.
    v2 (ctx given): target features annotated with training-window statistics."""
    from src.data.context import describe
    tx = row["txId"]
    h1, h2 = khop(G, tx, step_of, k=k, cap=cap)
    tgt = "\n".join(f"- {f}: {row[f]:.3f}{describe(row[f], f, ctx)}" for f in top_local)
    if h1:
        present = [n for n in h1 if n in X.index]
        nb = X.loc[present, top_local[:5]].mean() if present else None
    else:
        nb = None
    nb_txt = ("\n".join(f"- mean {f} over direct neighbours: {v:.3f}"
                        for f, v in nb.items())
              if nb is not None else "- no direct neighbours in window")
    indeg = G.in_degree(tx) if tx in G else 0
    outdeg = G.out_degree(tx) if tx in G else 0
    return (f"Bitcoin transaction at time step {int(row['time_step'])}. "
            f"In-degree {indeg}, out-degree {outdeg}; {len(h1)} direct and "
            f"{len(h2)} second-hop neighbours (capped at {cap}).\n"
            f"Target features:\n{tgt}\nNeighbourhood summary:\n{nb_txt}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/elliptic")
    ap.add_argument("--out", default="data/interim")
    ap.add_argument("--top-k", type=int, default=15)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    print("Loading and cleaning Elliptic ...")
    df, edges = load_and_clean(args.raw)
    df.to_parquet(out / "elliptic_clean.parquet", index=False)
    edges.to_parquet(out / "elliptic_edges.parquet", index=False)

    labelled = df[df.label >= 0]
    print(f"  nodes={len(df):,}  labelled={len(labelled):,}")
    print(f"  test-window illicit (steps {TRAIN_MAX_STEP+1}-49):",
          int(((df.split == 'test') & (df.label == 1)).sum()))
    print(f"  post-{LATE_SHIFT_STEP} illicit:",
          int(((df.time_step > LATE_SHIFT_STEP) & (df.label == 1)).sum()),
          "(report steps 35-42 and 43-49 separately)")

    top = rank_features(df, args.top_k, args.seed)
    from src.obs.scores import record_scores
    record_scores("reference", "elliptic", "LightGBM_local", rank_features.last,
                  note="local features, steps 1-34 train, 35-49 test, true prevalence")
    print("  reference:", {k: round(v, 4) for k, v in rank_features.last.items()})
    (out / "elliptic_top_features.json").write_text(
        json.dumps({"top_k": args.top_k, "features": top, "seed": args.seed,
                    **rank_features.last}, indent=2))
    print(f"  top-{args.top_k} local features saved")


if __name__ == "__main__":
    main()
