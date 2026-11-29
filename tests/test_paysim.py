"""Profile `ds3` (PaySim, A25/A28) on a synthetic PaySim-shaped log -- plumbing only, never results."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.data import clean_paysim as cp
from src.data.build_cases import build_paysim, qa_check

ROOT = Path(__file__).resolve().parents[1]


def fake_log(n=12000, seed=0):
    r = np.random.default_rng(seed)
    t = r.choice(["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"], n, p=[.34, .08, .35, .22, .01])
    amt = r.lognormal(9, 1.3, n).round(2)
    old = r.lognormal(9, 2, n).round(2) * (r.random(n) > .3)
    fraud = (np.isin(t, ["TRANSFER", "CASH_OUT"]) & (r.random(n) < .03)).astype(int)
    return pd.DataFrame({
        "step": r.integers(1, 744, n), "type": t, "amount": amt,
        "nameOrig": [f"C{i}" for i in r.integers(10**8, 10**9, n)], "oldbalanceOrg": old,
        "newbalanceOrig": np.maximum(old - amt, 0).round(2),
        "nameDest": [f"M{i}" for i in r.integers(10**8, 10**9, n)], "oldbalanceDest": old[::-1],
        "newbalanceDest": (old[::-1] + amt).round(2), "isFraud": fraud, "isFlaggedFraud": 0})


@pytest.fixture(scope="module")
def interim(tmp_path_factory):
    d = tmp_path_factory.mktemp("paysim")
    (d / "raw").mkdir()
    fake_log().to_csv(d / "raw" / "PS_log.csv", index=False)
    df = cp.load_and_clean(d / "raw", expect_full=False)
    df["type"] = df["type"].str.lower()
    df.to_parquet(d / "paysim_clean.parquet", index=False)
    (d / "paysim_top_features.json").write_text(json.dumps({"features": cp.FEATURES}))  # order: no LightGBM needed
    return d


def test_integrity_gate_rejects_a_partial_log(interim):
    with pytest.raises(SystemExit):
        cp.load_and_clean(interim / "raw", expect_full=True)


def test_rows_types_and_time_split(interim):
    df = pd.read_parquet(interim / "paysim_clean.parquet")
    raw = pd.read_csv(interim / "raw" / "PS_log.csv")
    assert set(df["type"]) == {"transfer", "cash_out"}
    assert len(df) == raw["type"].isin(cp.TYPES).sum() and df.isFraud.sum() == raw.isFraud.sum()
    assert df.step.is_monotonic_increasing                     # time-ordered by step
    n = len(df)
    assert (df.split.values == np.where(np.arange(n) < int(.64 * n), "train",
                                        np.where(np.arange(n) < int(.8 * n), "val", "test"))).all()
    assert df.groupby("split").step.max()["train"] <= df.groupby("split").step.min()["test"]


def test_serialisation_has_the_six_features_and_no_identifiers(interim):
    df = pd.read_parquet(interim / "paysim_clean.parquet")
    text = cp.serialise_row(df.iloc[0], cp.FEATURES)
    assert text.startswith(cp.header()) and "Feature values:" in cp.header()
    assert len(text.splitlines()) == 1 + 6
    for banned in ("nameOrig", "nameDest", "isFlaggedFraud", "step", "C1", "M1"):
        assert banned not in text


def test_case_sets_follow_the_ieee_recipe(interim):
    a = build_paysim(interim, 60, 40, 20, seed=42, serial="v2", fewshot=4)
    b = build_paysim(interim, 60, 40, 20, seed=42, serial="v2", fewshot=4)
    assert a == b                                              # deterministic
    df = pd.read_parquet(interim / "paysim_clean.parquet").set_index("row_id")
    for split, want in (("clean", "test"), ("test", "test"), ("val", "val")):
        src = [c["meta"]["source_id"] for c in a[split]]
        assert (df.loc[src, "split"] == want).all()
        assert sum(c["label"] for c in a[split]) * 2 == len(a[split])
        assert all(df.loc[c["meta"]["source_id"], "isFraud"] == c["label"] for c in a[split])
    assert {c["case_id"] for c in a["test"]} <= {c["case_id"] for c in a["clean"]}
    assert len(a["_fewshot"]) == 4 and "[pct " in a["clean"][0]["text"]
    assert set(a["_context"]["features"]) == set(cp.FEATURES)
    rep = qa_check(a["clean"], {c["case_id"] for c in a["val"]})
    assert rep["pass"], rep


def test_ds3_configs_are_the_core_matrix_only():
    names = {p.stem.rsplit("_", 1)[0] for p in (ROOT / "configs" / "paysim").glob("*.yaml")}
    assert names == {"c0", "c0val", "c1", "c1val"} | {f"c{k}{f}" for k in "23" for f in "abcd"} \
        | {f"c2{f}val" for f in "abcd"}
    c2 = yaml.safe_load((ROOT / "configs" / "paysim" / "c2a_paysim.yaml").read_text())
    ref = yaml.safe_load((ROOT / "configs" / "ieee" / "c2a_ieee.yaml").read_text())
    assert c2["seeds"] == ref["seeds"] and c2["fault"] == ref["fault"]
    prof = yaml.safe_load((ROOT / "configs" / "profiles.yaml").read_text())["ds3"]
    assert (prof["n_clean"], prof["n_test"], prof["n_val"]) == (300, 200, 100)
    assert prof["datasets"] == "paysim" and prof["results"] == "results_ds3"


def test_kernel_attaches_paysim_only_for_ds3(monkeypatch):
    import scripts.orchestrate as o
    monkeypatch.setattr(o, "bundle_slug", lambda: "me/topic1-worker-bundle")
    monkeypatch.setenv("KAGGLE_USERNAME", "me")
    src = lambda p: json.loads((o.render_kernel(p, 1.0) / "kernel-metadata.json").read_text())["dataset_sources"]
    assert "ealaxi/paysim1" in src("ds3") and "ealaxi/paysim1" not in src("final")
