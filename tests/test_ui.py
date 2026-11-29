"""UI (docs/RUNBOOK.md §6): sandbox write-guard, workflow allowlist, every page renders on smoke data."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
yaml = pytest.importorskip("yaml")


def test_guard_refuses_writes_outside_results_ui(tmp_path):
    from ui import sim
    from ui.data import UI_OUT
    assert sim.guard(UI_OUT / "sims" / "x" / "run.json")
    for bad in (ROOT / "results_final" / "x.json", ROOT / "thesis_results" / "final" / "x",
                ROOT / "configs" / "x.yaml", UI_OUT / ".." / "results_final" / "x", tmp_path / "x"):
        with pytest.raises(sim.SandboxError):
            sim.guard(bad)


def test_sim_plan_and_names():
    from ui import sim
    assert sim.condition_name("single", "none", "none") == "C0"
    assert sim.condition_name("linear", "c", "sage") == "C3c"
    assert sim.condition_name("orchestrator", "b", "none") == "O2b"
    runs = sim.plan("linear", "c", "sage", 0.5)
    assert [r["condition"] for r in runs] == ["C1val", "C1", "C2c", "C3c"]
    assert runs[1]["fault"]["rate"] == 0.0 and runs[3]["hardening"] == "gnn" and runs[0]["cases"].endswith("mock_val.jsonl")
    assert all(Path(r["cases"]).parent == sim.CASES_DIR for r in runs)       # mock cases only
    assert sim.validate("single", "a", "none") and sim.validate("orchestrator", "a", "sage")
    assert sim.validate("linear", "a", "sage") is None


SMOKE = ROOT / "results_smoke" / "analysis" / "findings.json"
VIEWS = ["home", "learn", "case", "results", "compare", "export", "lab"]


@pytest.mark.skipif(not SMOKE.exists(), reason="needs the smoke run (scripts/smoke_test.sh)")
@pytest.mark.parametrize("view", VIEWS)
def test_page_renders_on_smoke(view):
    pytest.importorskip("streamlit")
    pytest.importorskip("plotly")
    from streamlit.testing.v1 import AppTest
    from ui import data
    smoke = next(s for s in data.sources() if s.kind == "smoke")
    at = AppTest.from_file(str(ROOT / "ui" / "views" / f"{view}.py"), default_timeout=120)
    at.session_state["source"] = smoke
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    if view != "lab":
        assert any("NOT THESIS RESULTS" in str(h.proto) for h in at.get("html")) or view in ("learn", "compare", "docs", "present_link")


def _snap(sched_min_ago, prog_min_ago, last="success", done=False):
    import datetime as dt
    now = dt.datetime(2026, 10, 4, 12, 0, tzinfo=dt.timezone.utc)
    iso = lambda m: (now - dt.timedelta(minutes=m)).isoformat()
    runs = [{"event": "schedule", "status": "completed", "conclusion": last, "createdAt": iso(sched_min_ago)}]
    return now, {"files": {"progress.json": '{"done": %s}' % str(done).lower()}, "runs": runs,
                 "pct_history": [{"at": iso(prog_min_ago), "pct": 40.0}]}


def test_answers_quote_verdicts_only():
    from ui.answers import answers, sentence, whisker_html
    fs = [{"id": "H2a", "base": "H2", "rq": "RQ1", "dataset": "ieee", "fault": "a", "verdict": "SUPPORTED"},
          {"id": "H2b", "base": "H2", "rq": "RQ1", "dataset": "ieee", "fault": "b", "verdict": "INCONCLUSIVE"},
          {"id": "H1", "base": "H1", "rq": "RQ0", "dataset": "ieee", "verdict": "NOT SUPPORTED", "estimate": 0.01}]
    s = sentence("RQ1", fs)
    assert "bad prompt clearly made" in s and "lost/garbled message the damage was not clear" in s
    a = {x["rq"]: x for x in answers({"findings": fs})}
    assert "No clear difference" in a["RQ0"]["by_dataset"]["ieee"]
    assert whisker_html({"estimate": float("nan"), "ci_low": 0, "ci_high": 1}) == ""


def test_case_tools():
    from ui.case_tools import diff_html, graph_figure, story
    h = diff_html("risk_score: 0.20 approve", "risk_score: 0.91 block")
    assert '<del class="d">0.20 approve</del>' in h and '<ins class="i">0.91 block</ins>' in h
    row = {"prob": 0.9, "label": 1, "fault_injected": True, "fault_class": "c", "fault_agent": "risk",
           "isolated_agent": "risk", "graph": {"agents": ["detector", "risk", "justifier", "risk"],
                                               "rerun": [False, False, False, True], "y": [0, 1, 0, 0],
                                               "edge_index": [[0, 1, 3], [1, 2, 2]], "texts": ["a", "b", "c", "d"]}}
    s = story(row, 0.5, {"prob": 0.2, "label": 1}, 0.5, "Without the watchdog")
    assert "the right agent" in s and "right ✅" in s and "wrong ❌" in s
    assert graph_figure(row) is not None and graph_figure({"graph": None}) is None


@pytest.mark.skipif(not SMOKE.exists(), reason="needs the smoke run (scripts/smoke_test.sh)")
@pytest.mark.parametrize("v", ["Faithfulness", "Cost & speed", "Linear vs orchestrator", "Stability", "Watchdog",
                               "Scorecard", "Charts", "Threshold what-if"])
def test_results_views(v):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    from ui import data
    at = AppTest.from_file(str(ROOT / "ui" / "views" / "results.py"), default_timeout=180)
    at.session_state["source"] = next(s for s in data.sources() if s.kind == "smoke")
    at.session_state["results_view"] = v
    at.run()
    assert not at.exception, [e.value for e in at.exception]


def test_pins_roundtrip(monkeypatch):
    from ui import pins
    from ui.data import UI_OUT
    monkeypatch.setattr(pins, "FILE", UI_OUT / "test_pins.json")
    try:
        assert pins.toggle("hypothesis", "H2a|ieee", {"source": "Smoke (mock model)"}) is True
        assert pins.is_pinned("hypothesis", "H2a|ieee")
        md = pins.markdown(pins.load(), {"findings": [{"id": "H2a", "dataset": "ieee", "question": "Q?",
                                                       "verdict": "SUPPORTED", "detail": "d"}]})
        assert "**SUPPORTED**" in md and "NOT THESIS RESULTS" in md
        assert pins.toggle("hypothesis", "H2a|ieee", {}) is False and not pins.load()
    finally:
        (UI_OUT / "test_pins.json").unlink(missing_ok=True)


@pytest.mark.skipif(not (ROOT / "data" / "cases_smoke" / "mock_test.jsonl").exists(), reason="needs mock cases")
def test_job_runs_and_cancels():
    import shutil
    import time
    from ui import sim
    d = sim.new_run("pytest", {})
    try:
        job = sim.Job(d, [(d, sim.plan("linear", "b", "none", 0.5))], 20, [11])
        job.thread.join(120)
        assert job.status == "done" and job.done == 3
        job2 = sim.Job(d, sim.sweep_steps(d, "linear", "b", "none"), 20, [11])
        job2.cancel()
        job2.thread.join(120)
        assert job2.status == "cancelled" and job2.done < job2.total
    finally:
        shutil.rmtree(d, ignore_errors=True)


