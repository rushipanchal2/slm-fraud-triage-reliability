"""End-to-end smoke tests using the mock model (no GPU, no server)."""
import pytest

from src.faults.harness import FaultSpec, plan_fault
from src.llm.client import LLMClient
from src.pipelines.run import (run_linear_pipeline, run_orchestrator_pipeline,
                               run_single_pipeline)

CASE = {"case_id": "t_0001", "dataset": "mock", "label": 1,
        "text": "Card-not-present e-commerce transaction. Feature values:\n"
                "- Transaction amount (USD): 1450.00\n- Card type: credit\nMOCKLABEL:1"}


@pytest.fixture
def llm():
    return LLMClient(model="mock", backend="mock")


def _required_keys(res):
    for k in ("case_id", "label", "prob", "pred", "n_calls", "latency_s", "graph"):
        assert k in res, f"missing {k}"
    assert 0.0 <= res["prob"] <= 1.0
    assert res["pred"] in (0, 1)


def test_single_pipeline(llm):
    r = run_single_pipeline(llm, CASE, 11, FaultSpec(), embed_graph=False)
    _required_keys(r)
    assert r["n_calls"] == 1


def test_linear_pipeline_makes_three_calls(llm):
    r = run_linear_pipeline(llm, CASE, 11, FaultSpec(), embed_graph=False)
    _required_keys(r)
    assert r["n_calls"] == 3
    assert [t["agent"] for t in r["turns"]] == ["detector", "risk", "justifier"]


def test_orchestrator_costs_more_calls_than_linear(llm):
    lin = run_linear_pipeline(llm, CASE, 11, FaultSpec(), embed_graph=False)
    orc = run_orchestrator_pipeline(llm, CASE, 11, FaultSpec(), embed_graph=False)
    _required_keys(orc)
    assert orc["n_calls"] > lin["n_calls"], "orchestrator must add the review call"
    assert "orchestrator" in [t["agent"] for t in orc["turns"]]


def test_class_d_marks_incomplete_and_skips_a_call(llm):
    spec = FaultSpec("d", "justifier", active=True)
    r = run_linear_pipeline(llm, CASE, 11, spec, embed_graph=False)
    assert r["incomplete"] is True
    assert sum(t["agent"] == "justifier" and t["out_tok"] == 0 for t in r["turns"]) == 1


def test_fault_labels_recorded_for_gnn_training(llm):
    spec = FaultSpec("c", "risk", active=True)
    r = run_linear_pipeline(llm, CASE, 11, spec, embed_graph=False)
    labels = dict(zip([t["agent"] for t in r["turns"]], r["graph"]["y"]))
    assert labels["risk"] == 1, "faulted turn must carry ground-truth label 1"
    assert labels["detector"] == 0


def test_graph_structure_is_well_formed(llm):
    r = run_orchestrator_pipeline(llm, CASE, 11, FaultSpec(), embed_graph=False)
    g = r["graph"]
    n = len(g["x"])
    assert len(g["y"]) == n and len(g["agents"]) == n
    assert all(0 <= a < n and 0 <= b < n for a, b in g["edge_index"])


def test_hardening_hook_triggers_rerun(llm):
    calls = {"n": 0}

    def always_flag_risk(graph):
        calls["n"] += 1
        return "risk"

    plain = run_linear_pipeline(llm, CASE, 11, FaultSpec(), embed_graph=False)
    hardened = run_linear_pipeline(llm, CASE, 11, FaultSpec(), embed_graph=False,
                                   detector_fn=always_flag_risk)
    assert calls["n"] == 1
    assert hardened["isolated_agent"] == "risk"
    assert hardened["n_calls"] > plain["n_calls"], "isolation must re-run risk + justifier"


def test_results_are_deterministic_for_same_seed(llm):
    spec = plan_fault(CASE["case_id"], "b", 0.5, 11)
    a = run_linear_pipeline(llm, CASE, 11, spec, embed_graph=False)
    b = run_linear_pipeline(llm, CASE, 11, spec, embed_graph=False)
    assert a["prob"] == b["prob"] and a["pred"] == b["pred"]
