"""Profile `harness` (decision log 5 Oct; not run): hub-and-spoke S, rule guard R, O3 review + GNN."""
from pathlib import Path

import pytest
import yaml

from src.faults.harness import FaultSpec, plan_fault
from src.llm.client import LLMClient
from src.pipelines.run import PIPELINES, _CaseRun
from src.pipelines.variants import (GUARD_DIFF, guard_checks, run_guard_pipeline,
                                    run_orchestrator_gnn, run_star_pipeline, star_edges)

ROOT = Path(__file__).resolve().parents[1]
HUB_SEQ = ["orchestrator", "detector", "orchestrator", "risk", "orchestrator", "justifier",
           "orchestrator"]


def mock_case(i, label):
    amt = 1500.0 if label else 40.0
    return {"case_id": f"m_{i:04d}", "dataset": "mock", "label": label, "meta": {"time_key": i},
            "text": ("Card-not-present e-commerce transaction. Feature values:\n"
                     f"- Transaction amount (USD): {amt:.2f}\n- Card type: credit\nMOCKLABEL:{label}")}


@pytest.fixture
def llm():
    return LLMClient(model="mock", backend="mock")


# ---------------------------------------------------------------- registration / configs
def test_variants_registered_without_touching_existing():
    assert {"single", "linear", "orchestrator"} <= set(PIPELINES)
    assert {"star", "linear_guard", "orchestrator_gnn"} <= set(PIPELINES)
    from src.pipelines import run
    assert PIPELINES["linear"] is run.run_linear_pipeline
    assert PIPELINES["orchestrator"] is run.run_orchestrator_pipeline


def test_harness_configs_live_apart_from_final():
    final = {p.stem for ds in ("ieee", "elliptic") for p in (ROOT / "configs" / ds).glob("*.yaml")}
    assert not any(n[:2] in ("s1", "s2", "r1", "r2", "o3") for n in final)
    names = {p.stem for p in (ROOT / "configs" / "harness" / "ieee").glob("*.yaml")}
    assert names == {f"{n}_ieee" for n in ["s1val", "s1", "r1"] + [f"{p}{f}" for p in ("s2", "r2", "o3")
                                                                  for f in "abcd"]}
    o3 = yaml.safe_load((ROOT / "configs" / "harness" / "ieee" / "o3a_ieee.yaml").read_text())
    s2 = yaml.safe_load((ROOT / "configs" / "harness" / "ieee" / "s2a_ieee.yaml").read_text())
    c2 = yaml.safe_load((ROOT / "configs" / "ieee" / "c2a_ieee.yaml").read_text())
    assert s2["cases"] == c2["cases"] and s2["fault"] == c2["fault"] and s2["seeds"] == [11, 22, 33]
    assert o3["seeds"] == [11, 22] and o3["hardening"] == "gnn"


def test_final_audit_expects_no_harness_condition():
    from src.eval.audit_results import expected
    prof = yaml.safe_load((ROOT / "configs" / "profiles.yaml").read_text())
    final = {e["condition"] for e in expected("ieee", prof["final"]["stages"], None)}
    assert not any(c[:2] in ("S1", "S2", "R1", "R2", "O3") for c in final)
    harness = {e["condition"] for e in expected("ieee", prof["harness"]["stages"], None)}
    assert harness == {"S1val", "S1", "R1"} | {f"{p}{f}" for p in ("S2", "R2", "O3") for f in "abcd"}


# ---------------------------------------------------------------- S: hub-and-spoke
def test_star_routes_every_message_through_the_hub(llm):
    r = run_star_pipeline(llm, mock_case(1, 1), 11, FaultSpec(), embed_graph=False)
    assert [t["agent"] for t in r["turns"]] == HUB_SEQ
    assert r["n_calls"] >= 7 and r["hub_calls"] >= 4
    for t in r["turns"]:
        if t["agent"] != "orchestrator":           # agents see the case + a hub brief, never a peer
            assert "HUB BRIEF:" in t["input_text"]
            assert "DETECTOR OUTPUT" not in t["input_text"] and "RISK OUTPUT" not in t["input_text"]
    agents = r["graph"]["agents"]
    for a, b in r["graph"]["edge_index"]:          # agent <-> hub edges only
        assert (agents[a] == "orchestrator") != (agents[b] == "orchestrator")
    assert r["rationale"].startswith("Mock hub verdict")


def test_star_edges_never_link_two_agents():
    turns = [{"turn_idx": i, "agent": a} for i, a in enumerate(HUB_SEQ)]
    assert star_edges(turns) == [[i, i + 1] for i in range(6)]
    assert star_edges([{"turn_idx": 0, "agent": "detector"}, {"turn_idx": 1, "agent": "risk"}]) == []


def test_star_faults_act_on_the_agent_to_hub_reply(llm):
    c = run_star_pipeline(llm, mock_case(2, 0), 11, FaultSpec("c", "risk", active=True))
    risk = next(t for t in c["turns"] if t["agent"] == "risk")
    assert risk["fault_label"] == 1
    hub_after = c["turns"][risk["turn_idx"] + 1]
    assert f"risk_score: {risk['output_text'].split('risk_score: ')[1].split(';')[0]}" in hub_after["input_text"]
    d = run_star_pipeline(llm, mock_case(2, 0), 11, FaultSpec("d", "justifier", active=True))
    j = next(t for t in d["turns"] if t["agent"] == "justifier")
    assert j["n_calls"] == 0 and j["fault_label"] == 1
    assert "JUSTIFIER REPORT:\n[no input received]" in d["turns"][-1]["input_text"]
    assert d["incomplete"] is False                # the hub still writes the verdict


def test_star_has_no_reinvocation(llm):
    for i in range(10):
        spec = plan_fault(f"m_{i:04d}", "b", 0.5, 11)
        r = run_star_pipeline(llm, mock_case(i, i % 2), 11, spec)
        assert not any(t["rerun"] for t in r["turns"]) and len(r["turns"]) == 7


# ---------------------------------------------------------------- R: rule guard
def _ctx(det, risk, ver, parse=()):
    ctx = _CaseRun(None, mock_case(0, 1), 11, FaultSpec(), False, None)
    ctx.out.update(detector=det, risk=risk, verdict=ver)
    ctx.turns = [{"agent": a, "parse_fail": a in parse} for a in ("detector", "risk", "justifier")]
    return ctx


OK = ({"fraud_signal": 0.7}, {"risk_score": 0.6}, {"label": "fraud", "prob": 0.65, "rationale": "x"})


def test_guard_quiet_on_consistent_outputs():
    assert guard_checks(_ctx(*OK)) == []


@pytest.mark.parametrize("change, rule, agent", [
    ({"parse": ("risk",)}, "G1", "risk"),
    ({"det": None}, "G1", "detector"),
    ({"det": {"fraud_signal": 0.7, "_dropped": True}}, "G1", "detector"),
    ({"risk": {"risk_score": 1.7}}, "G2", "risk"),
    ({"risk": {"risk_score": 0.1}}, "G3", "risk"),
    ({"ver": {"label": "fraud", "prob": 0.6, "rationale": "  "}}, "G4", "justifier"),
    ({"ver": {"label": "fraud", "prob": 0.6, "rationale": "", "_incomplete": True}}, "G4", "justifier"),
    ({"ver": {"label": "legitimate", "prob": 0.05, "rationale": "x"}}, "G5", "justifier"),
])
def test_each_guard_rule(change, rule, agent):
    det, risk, ver = OK
    ctx = _ctx(change.get("det", det), change.get("risk", risk), change.get("ver", ver),
               change.get("parse", ()))
    assert (rule, agent) in guard_checks(ctx)


def test_guard_threshold_is_inclusive():
    assert ("G3", "risk") in guard_checks(_ctx({"fraud_signal": 0.75}, {"risk_score": 0.75 - GUARD_DIFF},
                                               {"label": "legitimate", "prob": 0.25, "rationale": "x"}))
    assert guard_checks(_ctx({"fraud_signal": 0.7}, {"risk_score": 0.21},
                             {"label": "legitimate", "prob": 0.25, "rationale": "x"})) == []


def test_guard_flags_most_upstream_and_reruns_once(llm):
    from src.pipelines.variants import _GuardRun
    ctx = _GuardRun(llm, mock_case(0, 1), 11, FaultSpec(), False, None)
    ctx.out.update(detector=None, risk={"risk_score": 0.9},
                   verdict={"label": "fraud", "prob": 0.1, "rationale": ""})
    ctx.turns = [{"agent": a, "parse_fail": False} for a in ("detector", "risk", "justifier")]
    assert ctx.guard() == "detector" and ctx.rules == ["G1", "G4", "G5"]
    r = run_guard_pipeline(llm, mock_case(3, 1), 11, FaultSpec("d", "justifier", active=True))
    assert r["isolated_agent"] == "justifier" and "G4" in r["guard_rules"]
    assert sum(t["rerun"] for t in r["turns"]) == 1       # justifier re-run, no second loop
    assert r["incomplete"] is False                         # class d is transient: the re-run completes


def test_guard_flags_the_corrupted_agent_under_injected_faults(llm):
    """Fault-injecting mock: class (c) corrupts Risk -> the guard must point at Risk, (d) at the
    Justifier, a dropped Detector message at the Detector."""
    n = 40
    hits = {"c": 0, "d": 0, "b": 0}
    for i in range(n):
        c = mock_case(i, i % 2)
        r = run_guard_pipeline(llm, c, 11, FaultSpec("c", "risk", "", True))
        first = {t["agent"]: t["output_text"] for t in reversed(r["turns"])}   # pre-rerun turns
        sig = float(first["detector"].split("fraud_signal: ")[1].split(";")[0])
        bad = float(first["risk"].split("risk_score: ")[1].split(";")[0])
        assert (r["isolated_agent"] == "risk") == (abs(bad - sig) >= GUARD_DIFF)   # G3 exactly
        hits["c"] += r["isolated_agent"] == "risk"
        hits["d"] += run_guard_pipeline(llm, c, 11, FaultSpec("d", "justifier", "", True))["isolated_agent"] == "justifier"
        hits["b"] += run_guard_pipeline(llm, c, 11, FaultSpec("b", "detector", "drop", True))["isolated_agent"] == "detector"
    assert hits["d"] == n and hits["b"] == n and hits["c"] > 0


def test_guard_rarely_fires_on_clean_cases(llm):
    fired = sum(run_guard_pipeline(llm, mock_case(i, i % 2), 11, FaultSpec())["isolated_agent"] != "none"
                for i in range(60))
    assert fired <= 6


# ---------------------------------------------------------------- O3: review + GNN
def test_o3_gnn_flag_skips_the_review(llm):
    r = run_orchestrator_gnn(llm, mock_case(4, 1), 11, FaultSpec(), detector_fn=lambda g: "risk")
    assert r["reinvoked_by"] == "gnn" and r["review_run"] is False
    assert "orchestrator" not in [t["agent"] for t in r["turns"]]
    assert [t["agent"] for t in r["turns"] if t["rerun"]] == ["risk", "justifier"]


def test_o3_gnn_sees_the_chain_graph_without_hub(llm):
    seen = []
    r = run_orchestrator_gnn(llm, mock_case(5, 0), 11, FaultSpec(),
                             detector_fn=lambda g: (seen.append(g["agents"]), "none")[1])
    assert seen == [["detector", "risk", "justifier"]]
    assert r["review_run"] is True and r["reinvocations"] <= 1


def test_o3_requires_a_checkpoint(llm):
    with pytest.raises(ValueError):
        run_orchestrator_gnn(llm, mock_case(5, 0), 11, FaultSpec())


# ---------------------------------------------------------------- engines
def test_variants_langgraph_matches_python(llm):
    pytest.importorskip("langgraph")
    for i in range(6):
        spec = plan_fault(f"m_{i:04d}", "c", 0.5, 11)
        c = mock_case(i, i % 2)
        for fn, kw in ((run_star_pipeline, {}), (run_guard_pipeline, {}),
                       (run_orchestrator_gnn, {"detector_fn": lambda g: "none"}),
                       (run_orchestrator_gnn, {"detector_fn": lambda g: "detector"})):
            a = fn(llm, c, 11, spec, engine="python", **kw)
            b = fn(llm, c, 11, spec, engine="langgraph", **kw)
            key = lambda r: (r["prob"], r["n_calls"], [t["agent"] for t in r["turns"]],
                             r["graph"]["edge_index"], r.get("isolated_agent"), r.get("reinvoked_agent"))
            assert key(a) == key(b), fn.__name__


@pytest.mark.parametrize("path", sorted((ROOT / "configs" / "harness").glob("*/*.yaml")),
                         ids=lambda p: f"{p.parent.name}/{p.stem}")
def test_harness_config_schema(path):
    c = yaml.safe_load(path.read_text())
    ds, cond = path.parent.name, c["condition"]
    assert c["dataset"] == ds and path.stem == f"{cond.lower()}_{ds}"
    assert c["topology"] == {"S": "star", "R": "linear_guard", "O": "orchestrator_gnn"}[cond[0]]
    assert c["topology"] in PIPELINES
    assert Path(c["cases"]).name == f"{ds}_{'val' if cond.endswith('val') else 'test'}.jsonl"
    fault = c["fault"]["class"]
    assert fault == (cond[2] if cond[1] in "23" else "none")
    assert c["hardening"] == {"S": "none", "R": "rule", "O": "gnn"}[cond[0]]
