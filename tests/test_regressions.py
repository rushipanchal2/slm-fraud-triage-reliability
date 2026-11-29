"""Regression tests: one per defect found in the 3 Oct 2026 audit (docs/IMPLEMENTATION_AUDIT.md).

Each test failed on the pre-v5 code.  If one fails again, a reported number is at risk.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.faults.harness import FaultSpec, lossy_paraphrase, plan_fault, score_of
from src.llm.client import LLMClient
from src.pipelines.run import (run_linear_pipeline, run_orchestrator_pipeline,
                               run_single_pipeline)

ROOT = Path(__file__).resolve().parents[1]


def mock_case(i, label):
    amt = 1500.0 if label else 40.0
    return {"case_id": f"m_{i:04d}", "dataset": "mock", "label": label,
            "meta": {"time_key": i},
            "text": ("Card-not-present e-commerce transaction. Feature values:\n"
                     f"- Transaction amount (USD): {amt:.2f}\n- Card type: credit\n"
                     f"MOCKLABEL:{label}")}


@pytest.fixture
def llm():
    return LLMClient(model="mock", backend="mock")


# D1 -------------------------------------------------------------------------
def test_d1_ieee_builder_accepts_real_rows(monkeypatch, tmp_path):
    from src.data import build_cases
    n = 200
    df = pd.DataFrame({"TransactionID": range(n), "TransactionDT": range(n),
                       "isFraud": [i % 2 for i in range(n)],
                       "TransactionAmt": np.linspace(1, 500, n), "card4": ["visa"] * n,
                       "split": ["test"] * 120 + ["val"] * 80})
    monkeypatch.setattr(pd, "read_parquet", lambda *a, **k: df)
    (tmp_path / "ieee_top_features.json").write_text(
        json.dumps({"features": ["TransactionAmt", "card4"]}))
    sets = build_cases.build_ieee(tmp_path, n_clean=100, n_matrix=40, n_val=40, seed=42)
    assert len(sets["clean"]) == 100 and len(sets["test"]) == 40 and len(sets["val"]) == 40
    assert {c["case_id"] for c in sets["test"]} <= {c["case_id"] for c in sets["clean"]}
    assert sum(c["label"] for c in sets["test"]) == 20
    assert "Transaction amount (USD)" in sets["clean"][0]["text"]


def test_d1_elliptic_serialiser_accepts_dict_rows():
    import networkx as nx
    from src.data.clean_elliptic import serialise_node
    G = nx.DiGraph([(1, 2), (2, 3)])
    X = pd.DataFrame({"local_1": [0.1, 0.2, 0.3]}, index=[1, 2, 3])
    txt = serialise_node({"txId": 2, "time_step": 5, "local_1": 0.2}, G, X, ["local_1"],
                         {1: 5, 2: 5, 3: 5})
    assert "time step 5" in txt and "label" not in txt.lower()


# D2 -------------------------------------------------------------------------
def test_d2_class_a_turns_carry_ground_truth(llm):
    spec = FaultSpec("a", "risk", active=True)
    r = run_linear_pipeline(llm, mock_case(1, 1), 11, spec)
    labels = dict(zip(r["graph"]["agents"], r["graph"]["y"]))
    assert labels == {"detector": 0, "risk": 1, "justifier": 0}


# D3 -------------------------------------------------------------------------
@pytest.mark.parametrize("fc,agent,sub", [("b", "detector", "drop"), ("b", "risk", "truncate"),
                                          ("b", "detector", "paraphrase"), ("c", "risk", ""),
                                          ("d", "justifier", "")])
def test_d3_no_harness_flags_reach_node_text(llm, fc, agent, sub):
    r = run_linear_pipeline(llm, mock_case(2, 0), 11, FaultSpec(fc, agent, sub, True))
    for t in r["graph"]["texts"]:
        for flag in ("_corrupted", "_dropped", "_truncated", "_paraphrased", "_incomplete",
                     "_abstained"):
            assert flag not in t


# D4 -------------------------------------------------------------------------
def test_d4_bootstrap_uses_every_seed():
    from src.eval.bootstrap import paired_bootstrap
    a = [{"case_id": f"c{i}", "label": i % 2, "prob": 0.9 if i % 2 else 0.1, "seed": s}
         for s in (11, 22, 33) for i in range(60)]
    b = [dict(r) for r in a]
    for r in b:
        if r["seed"] != 33:
            r["prob"] = 1 - r["prob"]            # B wrong on 2 of 3 seeds
    res = paired_bootstrap(a, b, 0.5, 0.5, "f1", n_boot=200)
    assert res["n_rows"] == 180 and res["n_cases"] == 60
    assert res["observed_diff"] < -0.5 and res["significant"]


# D5 -------------------------------------------------------------------------
def test_d5_train_hardening_runs_as_a_script():
    out = subprocess.run([sys.executable, "scripts/train_hardening.py", "--help"],
                         cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr


# D6 -------------------------------------------------------------------------
@pytest.mark.parametrize("role,keys", [("detector", ["fraud_signal", "key_features", "reasoning"]),
                                       ("risk", ["risk_score", "action", "reasoning"]),
                                       ("justifier", ["label", "prob", "rationale"])])
def test_d6_ambiguous_prompts_keep_output_contract(role, keys):
    txt = (ROOT / "src/llm/prompts" / f"{role}_ambiguous_v1.txt").read_text()
    assert all(f'"{k}"' in txt for k in keys)
    assert "Rules:" not in txt                       # but the role spec is gone


# D7 -------------------------------------------------------------------------
@pytest.mark.parametrize("ds", ["ieee", "elliptic"])
def test_d7_every_clean_topology_has_a_validation_config(ds):
    for name in ("c0val", "c1val"):
        assert (ROOT / "configs" / ds / f"{name}_{ds}.yaml").exists()


# D10 ------------------------------------------------------------------------
def test_d10_mock_c0_does_not_abstain(llm):
    rs = [run_single_pipeline(llm, mock_case(i, i % 2), 11, FaultSpec()) for i in range(30)]
    assert sum(r["abstained"] for r in rs) <= 2


# D11 ------------------------------------------------------------------------
def test_d11_n_calls_counts_real_model_calls(llm):
    r = run_linear_pipeline(llm, mock_case(3, 1), 11, FaultSpec("d", "justifier", "", True))
    skipped = [t for t in r["turns"] if t["input_text"] == "[step skipped]"]
    assert len(skipped) == 1 and skipped[0]["n_calls"] == 0
    assert r["n_calls"] == sum(t["n_calls"] for t in r["turns"]) >= 2
    assert r["n_calls"] < r["n_turns"] + sum(t["retried"] for t in r["turns"])


# D13 ------------------------------------------------------------------------
def test_d13_concurrent_runner_matches_sequential(tmp_path):
    import run_experiment
    subprocess.run([sys.executable, "-m", "src.data.build_cases", "--dataset", "mock",
                    "--n-clean", "40", "--n-test", "20", "--n-val", "20",
                    "--out", str(tmp_path / "cases")], cwd=ROOT, check=True,
                   capture_output=True)
    cfg = tmp_path / "c.yaml"
    cfg.write_text(f"condition: C2c\ndataset: mock\ntopology: linear\n"
                   f"cases: {tmp_path / 'cases' / 'mock_test.jsonl'}\n"
                   "fault: {class: c, rate: 0.5}\nseeds: [11]\n")
    for w, root in ((1, "seq"), (4, "par")):
        run_experiment.main(["--config", str(cfg), "--mock", "--workers", str(w),
                             "--out-root", str(tmp_path / root), "--engine", "python"])
    load = lambda root: {r["case_id"]: (r["prob"], r["n_calls"]) for r in map(
        json.loads, (tmp_path / root / "C2c" / "mock" / "seed11.jsonl").open())}
    assert load("seq") == load("par")


# D14 ------------------------------------------------------------------------
def test_d14_checkpoint_roundtrip(tmp_path):
    pytest.importorskip("torch_geometric")
    from src.hardening.gnn import TurnDetector
    det = TurnDetector(10, arch="sage", embed=False)
    det.threshold = 0.37
    det.save(tmp_path / "g.pt")
    back = TurnDetector.load(tmp_path / "g.pt")
    assert back.in_dim == 10 and back.threshold == pytest.approx(0.37) and back.embed is False


# Proposal alignment ----------------------------------------------------------
def test_langgraph_engine_matches_python_engine(llm):
    pytest.importorskip("langgraph")
    flag = lambda g: "risk"
    for i in range(6):
        spec = plan_fault(f"m_{i:04d}", "c", 0.5, 11)
        c = mock_case(i, i % 2)
        for fn, kw in ((run_linear_pipeline, {}), (run_linear_pipeline, {"detector_fn": flag}),
                       (run_orchestrator_pipeline, {})):
            a = fn(llm, c, 11, spec, engine="python", **kw)
            b = fn(llm, c, 11, spec, engine="langgraph", **kw)
            assert (a["prob"], a["n_calls"], [t["agent"] for t in a["turns"]]) == \
                   (b["prob"], b["n_calls"], [t["agent"] for t in b["turns"]])


def test_lossy_paraphrase_loses_information_deterministically():
    out = lossy_paraphrase({"fraud_signal": 0.81, "key_features": ["a"],
                            "reasoning": "First point. Second point."})
    assert out == {"fraud_signal": "high", "reasoning": "First point."}
    assert score_of(out, "fraud_signal") == pytest.approx(0.8)


def test_prompt_lock_is_current():
    from src.llm.prompt_lock import check
    assert check() == {}, "prompt changed: regenerate the lock deliberately and log it"


def test_injected_faults_actually_degrade_the_mock(llm):
    """A harness that does nothing would pass every other test; this one would fail."""
    from src.eval.metrics import detection_metrics
    cases = [mock_case(i, i % 2) for i in range(120)]
    clean = [run_linear_pipeline(llm, c, 11, FaultSpec()) for c in cases]
    bad = [run_linear_pipeline(llm, c, 11, FaultSpec("c", "risk", "", True)) for c in cases]
    f1 = lambda rs: detection_metrics([r["label"] for r in rs], [r["prob"] for r in rs], 0.5)["f1"]
    assert f1(bad) < f1(clean) - 0.2


def test_fast_bootstrap_metrics_match_sklearn():
    from sklearn.metrics import average_precision_score, f1_score
    from src.eval.bootstrap import fast_metric
    rng = np.random.default_rng(0)
    for _ in range(20):
        y = rng.integers(0, 2, 200)
        p = np.round(rng.random(200), 2)            # rounding creates ties
        assert fast_metric(y, p, 0.5, "f1") == pytest.approx(f1_score(y, p >= 0.5))
        assert fast_metric(y, p, 0.5, "pr_auc") == pytest.approx(average_precision_score(y, p))


def test_pilot_rerun_on_resume_does_not_crash(tmp_path):
    """Session #3 (4 Oct): a resumed session re-ran the pilot, every pilot case was already logged,
    0 calls/s was measured and the budget division crashed (ZeroDivisionError) -> session lost."""
    root = Path(__file__).resolve().parents[1]
    res, cases = tmp_path / "res", tmp_path / "cases"
    base = [sys.executable, "pipeline.py", "--profile", "smoke", "--results", str(res),
            "--cases-dir", str(cases)]
    for stage in ("data", "pilot"):
        assert subprocess.run(base + ["--stage", stage], cwd=root, capture_output=True).returncode == 0
    budget = (res / "budget_mock.json").read_text()
    again = subprocess.run(base + ["--stage", "pilot"], cwd=root, capture_output=True, text=True)
    assert again.returncode == 0 and "skip pilot:mock" in again.stdout + again.stderr
    forced = subprocess.run(base + ["--stage", "pilot", "--force"], cwd=root, capture_output=True, text=True)
    assert forced.returncode == 0, forced.stderr[-800:]
    assert (res / "budget_mock.json").read_text() == budget          # earlier measurement kept
