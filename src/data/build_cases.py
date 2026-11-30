"""Build the final JSONL case sets and run the QA gate (handbook Steps 2.3-2.5).

One fixed set of 500 test cases per dataset is shared by EVERY condition and
seed, so all condition-vs-condition comparisons are paired.  What varies across
seeds is the model-sampling seed and the fault-placement seed.

Run:
  python -m src.data.build_cases --dataset ieee
  python -m src.data.build_cases --dataset elliptic
  python -m src.data.build_cases --dataset mock --n-test 60 --n-val 20   # no downloads
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

BANNED_SUBSTRINGS = ["isfraud", "txid", "transactionid", "MOCKLABEL"]
MAX_TOKENS = 1200


def balanced_sample(pool: pd.DataFrame, label_col: str, n_per_class: int,
                    seed: int, strict: bool = False) -> pd.DataFrame:
    """Balanced sample; caps at what the pool holds (and says so) unless strict."""
    pos = pool[pool[label_col] == 1]
    neg = pool[pool[label_col] == 0]
    k = min(n_per_class, len(pos), len(neg))
    if k < n_per_class:
        msg = (f"pool too small: {len(pos)} positive / {len(neg)} negative available, "
               f"{n_per_class} of each requested")
        if strict or k == 0:
            raise ValueError(msg)
        print(f"  WARNING {msg}; using {k} per class -- record this in the decision log")
    out = pd.concat([pos.sample(k, random_state=seed),
                     neg.sample(k, random_state=seed)])
    return out.sample(frac=1, random_state=seed).reset_index(drop=True)


def matrix_subset(cases: List[Dict], n_matrix: int) -> List[Dict]:
    """First n/2 of each class from the (already shuffled) clean set.

    The fault matrix is a SUBSET of the clean C0/C1 set, so the C1 rows on these
    cases are shared and every C2/C3 contrast against C0/C1 stays paired.
    """
    half = n_matrix // 2
    pos = [c for c in cases if c["label"] == 1][:half]
    neg = [c for c in cases if c["label"] == 0][:half]
    keep = {c["case_id"] for c in pos + neg}
    return [c for c in cases if c["case_id"] in keep]


def write_jsonl(cases: List[Dict], path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for c in cases:
            fh.write(json.dumps(c, ensure_ascii=False, sort_keys=True) + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def read_jsonl(path: str | Path) -> List[Dict]:
    with Path(path).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


# ------------------------------------------------------------------ QA gate
def qa_check(cases: List[Dict], other_ids: set, tokenizer=None,
             allow_mock: bool = False) -> Dict[str, object]:
    labels = [c["label"] for c in cases]
    banned = [] if allow_mock else BANNED_SUBSTRINGS
    leaks = [c["case_id"] for c in cases
             if any(b.lower() in c["text"].lower() for b in banned)]
    ids = {c["case_id"] for c in cases}

    lengths = []
    for c in cases:
        lengths.append(len(tokenizer.encode(c["text"])) if tokenizer
                       else len(c["text"]) // 4)

    report = {
        "n": len(cases),
        "n_pos": int(sum(labels)),
        "balance_ok": sum(labels) * 2 == len(labels),
        "no_leakage": not leaks,
        "leak_examples": leaks[:5],
        "no_overlap": not (ids & other_ids),
        "median_tokens": int(np.median(lengths)) if lengths else 0,
        "max_tokens": int(max(lengths)) if lengths else 0,
        "token_budget_ok": (max(lengths) if lengths else 0) <= MAX_TOKENS,
        "token_count_method": "qwen_tokenizer" if tokenizer else "chars/4 estimate",
    }
    report["pass"] = all([report["balance_ok"], report["no_leakage"],
                          report["no_overlap"], report["token_budget_ok"]])
    return report


def _rows(df: pd.DataFrame) -> List[Dict]:
    """Rows as plain dicts.

    itertuples() yields namedtuples, which cannot be indexed by column name
    (row["TransactionAmt"] -> TypeError) and rename awkward column names;
    dicts are what the serialisers expect.
    """
    return df.to_dict(orient="records")


def build_ieee(interim: Path, n_clean: int, n_matrix: int, n_val: int,
               seed: int, serial: str = "v1", fewshot: int = 0) -> Dict[str, List[Dict]]:
    from src.data.clean_ieee import serialise_row
    from src.data.context import fit_context
    df = pd.read_parquet(interim / "ieee_clean.parquet")
    feats = json.loads((interim / "ieee_top_features.json").read_text())["features"]
    train = df[df.split == "train"]
    ctx = fit_context(train, feats, "isFraud") if serial == "v2" else None

    def make(pool, n, s, tag, split):
        sample = balanced_sample(pool, "isFraud", n // 2, s)
        return [{
            "case_id": f"ieee_{tag}_{i:04d}",
            "dataset": "ieee", "split": split, "label": int(r["isFraud"]),
            "text": serialise_row(r, feats, ctx),
            "meta": {"source_id": int(r["TransactionID"]), "time_key": int(r["TransactionDT"])},
        } for i, r in enumerate(_rows(sample), 1)]

    clean = make(df[df.split == "test"], n_clean, seed, "te", "test")
    out = {"clean": clean, "test": matrix_subset(clean, n_matrix),
           "val": make(df[df.split == "val"], n_val, seed + 1, "va", "val")}
    if ctx is not None:
        out["_context"] = ctx
    if fewshot:
        out["_fewshot"] = [{"label": c["label"], "text": c["text"]}
                           for c in make(train, fewshot, seed + 2, "fs", "train")]
    return out


def build_elliptic(interim: Path, n_clean: int, n_matrix: int, n_val: int,
                   seed: int, serial: str = "v1", fewshot: int = 0) -> Dict[str, List[Dict]]:
    from src.data.clean_elliptic import build_graph, serialise_node
    from src.data.context import fit_context
    df = pd.read_parquet(interim / "elliptic_clean.parquet")
    edges = pd.read_parquet(interim / "elliptic_edges.parquet")
    feats = json.loads((interim / "elliptic_top_features.json").read_text())["features"]

    G = build_graph(edges)
    step_of = df.set_index("txId").time_step.to_dict()
    X = df.set_index("txId")
    labelled = df[df.label >= 0]

    # sample first (identical to v1), so context and examples can exclude the val cases
    test_sample = balanced_sample(labelled[labelled.split == "test"], "label", n_clean // 2, seed)
    val_sample = balanced_sample(labelled[labelled.split == "train_val"], "label", n_val // 2, seed + 1)
    train = labelled[(labelled.split == "train_val") & (~labelled.txId.isin(val_sample.txId))]
    ctx = fit_context(train, feats, "label") if serial == "v2" else None

    def make(sample, tag, out_split):
        return [{
            "case_id": f"elliptic_{tag}_{i:04d}",
            "dataset": "elliptic", "split": out_split, "label": int(r["label"]),
            "text": serialise_node(r, G, X, feats, step_of, ctx=ctx),
            "meta": {"source_id": int(r["txId"]), "time_key": int(r["time_step"])},
        } for i, r in enumerate(_rows(sample), 1)]

    clean = make(test_sample, "te", "test")
    out = {"clean": clean, "test": matrix_subset(clean, n_matrix),
           "val": make(val_sample, "va", "val")}
    if ctx is not None:
        out["_context"] = ctx
    if fewshot:
        fs = balanced_sample(train, "label", fewshot // 2, seed + 2)
        out["_fewshot"] = [{"label": c["label"], "text": c["text"]} for c in make(fs, "fs", "train")]
    return out


def build_paysim(interim: Path, n_clean: int, n_matrix: int, n_val: int,
                 seed: int, serial: str = "v1", fewshot: int = 0) -> Dict[str, List[Dict]]:
    """Profile `ds3` (not run): the IEEE recipe on PaySim -- balanced test/val samples, context and
    few-shot examples from the training part only."""
    from src.data.clean_paysim import serialise_row
    from src.data.context import fit_context
    df = pd.read_parquet(interim / "paysim_clean.parquet")
    feats = json.loads((interim / "paysim_top_features.json").read_text())["features"]
    train = df[df.split == "train"]
    ctx = fit_context(train, feats, "isFraud") if serial == "v2" else None

    def make(pool, n, s, tag, split):
        sample = balanced_sample(pool, "isFraud", n // 2, s)
        return [{
            "case_id": f"paysim_{tag}_{i:04d}",
            "dataset": "paysim", "split": split, "label": int(r["isFraud"]),
            "text": serialise_row(r, feats, ctx),
            "meta": {"source_id": int(r["row_id"]), "time_key": int(r["step"])},
        } for i, r in enumerate(_rows(sample), 1)]

    clean = make(df[df.split == "test"], n_clean, seed, "te", "test")
    out = {"clean": clean, "test": matrix_subset(clean, n_matrix),
           "val": make(df[df.split == "val"], n_val, seed + 1, "va", "val")}
    if ctx is not None:
        out["_context"] = ctx
    if fewshot:
        out["_fewshot"] = [{"label": c["label"], "text": c["text"]}
                           for c in make(train, fewshot, seed + 2, "fs", "train")]
    return out


def build_mock(n_clean: int, n_matrix: int, n_val: int, seed: int) -> Dict[str, List[Dict]]:
    """Synthetic cases so the full stack can be exercised with no downloads."""
    rng = random.Random(seed)
    out = {}
    for split, n, tag in (("clean", n_clean, "te"), ("val", n_val, "va")):
        rows = []
        for i in range(1, n + 1):
            label = int(i <= n // 2)
            amt = rng.uniform(400, 3000) if label else rng.uniform(5, 300)
            rows.append({
                "case_id": f"mock_{tag}_{i:04d}",
                "dataset": "mock", "split": "test" if split == "clean" else split,
                "label": label,
                "text": ("Card-not-present e-commerce transaction. Feature values:\n"
                         f"- Transaction amount (USD): {amt:.2f}\n"
                         f"- Card network: {rng.choice(['visa', 'mastercard'])}\n"
                         f"- Card type: {rng.choice(['credit', 'debit'])}\n"
                         f"- Hour of day: {rng.randint(0, 23)}\n"
                         f"- Purchaser email domain: {rng.choice(['gmail.com', 'anonymous.com'])}\n"
                         f"MOCKLABEL:{label}"),
                "meta": {"source_id": i, "time_key": i},
            })
        rng.shuffle(rows)
        out[split] = rows
    out["test"] = matrix_subset(out["clean"], n_matrix)
    return out


def mock_fewshot(k: int, seed: int) -> List[Dict]:
    """Mock examples (never evaluated): the MOCKLABEL marker is stripped so the mock
    model cannot read an example's label as the case's label."""
    import re
    pool = build_mock(k * 2, k, k, seed + 99)["clean"]
    pos = [c for c in pool if c["label"] == 1][:k // 2]
    neg = [c for c in pool if c["label"] == 0][:k - k // 2]
    return [{"label": c["label"], "text": re.sub(r"\nMOCKLABEL:\d", "", c["text"])} for c in pos + neg]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["ieee", "elliptic", "paysim", "mock"], required=True)
    ap.add_argument("--interim", default="data/interim")
    ap.add_argument("--out", default="data/cases")
    ap.add_argument("--n-clean", type=int, default=2000,
                    help="C0/C1 case set (proposal: ~1,000 fraud + 1,000 legitimate)")
    ap.add_argument("--n-test", type=int, default=500,
                    help="fault-matrix case set (C2/C3); a subset of the clean set")
    ap.add_argument("--n-val", type=int, default=400)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--serial", choices=["v1", "v2"], default="v1",
                    help="v2 = values annotated with training-split context (src/data/context.py)")
    ap.add_argument("--fewshot", type=int, default=0,
                    help="number of labelled TRAINING examples written to <ds>_fewshot.json")
    args = ap.parse_args()

    interim, outdir = Path(args.interim), Path(args.out)
    if args.dataset == "ieee":
        sets = build_ieee(interim, args.n_clean, args.n_test, args.n_val, args.seed,
                          args.serial, args.fewshot)
    elif args.dataset == "elliptic":
        sets = build_elliptic(interim, args.n_clean, args.n_test, args.n_val, args.seed,
                              args.serial, args.fewshot)
    elif args.dataset == "paysim":
        sets = build_paysim(interim, args.n_clean, args.n_test, args.n_val, args.seed,
                            args.serial, args.fewshot)
    else:
        sets = build_mock(args.n_clean, args.n_test, args.n_val, args.seed)
        if args.fewshot:
            sets["_fewshot"] = mock_fewshot(args.fewshot, args.seed)
    outdir.mkdir(parents=True, exist_ok=True)
    extras = {k: sets.pop(k) for k in [k for k in sets if k.startswith("_")]}
    if "_context" in extras:
        (outdir / f"{args.dataset}_context.json").write_text(json.dumps(extras["_context"]))
    if "_fewshot" in extras:
        (outdir / f"{args.dataset}_fewshot.json").write_text(json.dumps(extras["_fewshot"], indent=1))
        print(f"  few-shot: {len(extras['_fewshot'])} training examples -> {args.dataset}_fewshot.json")
    elif (outdir / f"{args.dataset}_fewshot.json").exists():
        (outdir / f"{args.dataset}_fewshot.json").unlink()

    tok = None
    if args.dataset != "mock":
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Instruct-2507")
        except Exception as exc:                      # offline is fine
            print(f"  (tokenizer unavailable: {exc}; using chars/4 estimate)")

    summary = {}
    for split, cases in sets.items():
        path = outdir / f"{args.dataset}_{split}.jsonl"
        digest = write_jsonl(cases, path)
        # clean and test intentionally share cases (test is a subset); only val must be disjoint
        if split == "val":
            other = {c["case_id"] for s, cs in sets.items() if s != "val" for c in cs}
        else:
            other = {c["case_id"] for c in sets["val"]}
        report = qa_check(cases, other, tok, allow_mock=(args.dataset == "mock"))
        report["sha256_16"] = digest
        summary[split] = report
        flag = "PASS" if report["pass"] else "FAIL"
        print(f"[{flag}] {path}  n={report['n']}  "
              f"median_tok={report['median_tokens']}  max_tok={report['max_tokens']}  "
              f"sha={digest}")
        if not report["pass"]:
            print("       ", {k: v for k, v in report.items()
                              if k.endswith("_ok") or k == "leak_examples"})
    sub = {c["case_id"] for c in sets["test"]} <= {c["case_id"] for c in sets["clean"]}
    summary["matrix_is_subset_of_clean"] = sub

    (outdir / f"{args.dataset}_qa.json").write_text(json.dumps(summary, indent=2))
    print(f"QA report -> {outdir / f'{args.dataset}_qa.json'}")
    if not all(v["pass"] for k, v in summary.items() if isinstance(v, dict)) or not sub:
        raise SystemExit("QA gate FAILED -- fix before running any condition.")
    print(">> Re-run this command; the sha256 values must be identical.")


if __name__ == "__main__":
    main()
