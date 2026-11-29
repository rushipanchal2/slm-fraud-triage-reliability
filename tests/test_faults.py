"""Fault harness unit tests (handbook Step 7): run BEFORE any sweep."""
import pytest

from src.faults.harness import FaultSpec, Harness, plan_fault, render_message


def h(fc, agent, subtype="", active=True, seed=1):
    return Harness(FaultSpec(fc, agent, subtype, active), seed, "case_1")


def test_no_fault_is_identity():
    hh = h("none", None, active=False)
    out = {"risk_score": 0.4, "action": "review"}
    got, faulted = hh.transform("risk", dict(out))
    assert got == out and faulted is False
    assert hh.prompt_version("risk") == "v1"
    assert hh.skip_justifier() is False


def test_class_a_swaps_prompt_only_for_target():
    hh = h("a", "detector")
    assert hh.prompt_version("detector") == "ambiguous_v1"
    assert hh.prompt_version("risk") == "v1"


def test_class_b_drop_yields_marker():
    hh = h("b", "detector", "drop")
    out, faulted = hh.transform("detector", {"fraud_signal": 0.9, "reasoning": "x" * 50})
    assert faulted and out["_dropped"] is True
    assert render_message(out) == "[no input received]"


def test_class_b_truncate_shortens_text():
    hh = h("b", "detector", "truncate")
    original = "y" * 100
    out, faulted = hh.transform("detector", {"fraud_signal": 0.9, "reasoning": original})
    assert faulted and len(out["reasoning"]) == 40 and out["_truncated"]


def test_class_c_flips_risk_score_direction():
    low, _ = h("c", "risk").transform("risk", {"risk_score": 0.2})
    assert low["risk_score"] >= 0.70 and low["_corrupted"]
    high, _ = h("c", "risk").transform("risk", {"risk_score": 0.8})
    assert high["risk_score"] <= 0.30


def test_class_d_skips_justifier():
    assert h("d", "justifier").skip_justifier() is True
    assert h("d", "justifier").skip_justifier.__self__.prompt_version("risk") == "v1"


def test_transient_faults_clear_on_rerun_but_specification_persists():
    transient = h("b", "detector", "drop")
    transient.begin_rerun()
    out, faulted = transient.transform("detector", {"fraud_signal": 0.5})
    assert faulted is False and "_dropped" not in out

    persistent = h("a", "detector")
    persistent.begin_rerun()
    assert persistent.prompt_version("detector") == "ambiguous_v1"


def test_plan_fault_is_deterministic_and_respects_rate():
    a = plan_fault("case_7", "b", 0.5, seed=11)
    b = plan_fault("case_7", "b", 0.5, seed=11)
    assert a == b
    specs = [plan_fault(f"c{i}", "b", 0.5, 11) for i in range(400)]
    rate = sum(s.active for s in specs) / len(specs)
    assert 0.40 < rate < 0.60, f"injection rate {rate} far from 0.5"
    assert all(s.agent in ("detector", "risk") for s in specs if s.active)


def test_healthy_controls_are_never_transformed():
    hh = h("c", "risk", active=False)
    out, faulted = hh.transform("risk", {"risk_score": 0.2})
    assert faulted is False and out["risk_score"] == 0.2


def test_render_message_handles_none():
    assert render_message(None) == "[no input received]"
    assert "risk_score: 0.4" in render_message({"risk_score": 0.4, "_corrupted": True})
    assert "_corrupted" not in render_message({"risk_score": 0.4, "_corrupted": True})
