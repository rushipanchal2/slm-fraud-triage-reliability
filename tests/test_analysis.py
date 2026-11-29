"""Analysis pipeline: pre-registration schema, verdict rules on data with KNOWN effects,
scorecard Pareto front, end-to-end run with banners and exports."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ pre-registration
def test_hypotheses_file_is_complete_and_every_kind_is_implemented():
    from src.analysis.inference import Evaluator, load_hypotheses
    spec = load_hypotheses()
    ids = [h["id"] for h in spec["hypotheses"]]
    assert ids == [f"H{i}" for i in range(1, 15)]
    assert spec["registered"] == "2026-10-04" and spec["bootstrap"]["n_boot"] == 2000
    for h in spec["hypotheses"]:
        assert hasattr(Evaluator, h["kind"]), h["kind"]
        assert h["question"] and h.get("rq")
        if h["kind"] in ("paired_diff", "faith_diff", "window_diff"):
            assert h["expect"] in ("negative", "positive", "any")


# ------------------------------------------------------------------ synthetic data
def _rows(cond, n=120, shift=0.0, noise=0.08, seed=0, ds="syn", seeds=(11, 22)):
    rng = np.random.default_rng(seed)
    out = []
    for s in seeds:
        for i in range(n):
            y = i % 2
            p = float(np.clip(0.5 + (0.3 - shift) * (2 * y - 1) + rng.normal(0, noise), 0, 1))
            out.append({"case_id": f"c{i}", "dataset": ds, "condition": cond, "seed": s, "label": y,
                        "prob": p, "pred": int(p >= .5), "latency_s": 1.0 + 0.1 * len(cond),
                        "n_calls": 3, "time_key": 35 + (i % 15), "fault_injected": False,
                        "fault_agent": None, "isolated_agent": "none", "reinvoked_agent": "none",
                        "parse_fail": False, "abstained": False})
    return out


def _df(spec):
    rows = sum((_rows(c, shift=s, seed=k) for k, (c, s) in enumerate(spec.items())), [])
    return pd.DataFrame(rows)


def _ev(df, tmp_path, hyps, faults=("a",)):
    from src.analysis.inference import Evaluator
    spec = {"bootstrap": {"n_boot": 300, "seed": 1, "alpha": 0.05}, "faults": list(faults),
            "hypotheses": hyps}
    return Evaluator(df, tmp_path, ["syn"], spec)


def test_directional_verdicts_follow_the_ci_rule(tmp_path):
    df = _df({"C1": 0.0, "C2a": 0.25, "C2b": 0.0, "C2c": -0.05})
    h = {"id": "H2", "question": "fault {fault}?", "kind": "paired_diff", "baseline": "C1",
         "comparison": "C2{fault}", "metric": "pr_auc", "expect": "negative", "per_fault": True}
    ev = _ev(df, tmp_path, [h], faults=("a", "b"))
    ev.paired_diff(h, "syn")
    v = {f["id"]: f for f in ev.findings}
    assert v["H2a"]["verdict"] == "SUPPORTED" and v["H2a"]["ci_high"] < 0       # strong degradation
    assert v["H2b"]["verdict"] in ("INCONCLUSIVE", "NOT SUPPORTED")             # no real effect
    from src.analysis.inference import directional
    assert directional({"ci_low": 0.01, "ci_high": 0.2}, "negative") == "NOT SUPPORTED"
    assert directional({"ci_low": -0.1, "ci_high": 0.2}, "negative") == "INCONCLUSIVE"
    assert directional({"ci_low": -0.1, "ci_high": 0.2}, "any") == "NOT SUPPORTED"
    assert directional({"ci_low": 0.05, "ci_high": 0.2}, "any") == "SUPPORTED"


def test_missing_prerequisite_is_inconclusive(tmp_path):
    df = _df({"C1": 0.0})
    h = {"id": "H7", "question": "q", "kind": "paired_diff", "baseline": "C1", "comparison": "O1",
         "metric": "pr_auc", "expect": "any"}
    ev = _ev(df, tmp_path, [h])
    ev.paired_diff(h, "syn")
    assert ev.findings[0]["verdict"] == "INCONCLUSIVE" and "missing" in ev.findings[0]["detail"]


def test_recovery_needs_share_and_positive_ci(tmp_path):
    h = {"id": "H4", "question": "q {fault}", "kind": "recovery", "clean": "C1", "faulted": "C2{fault}",
         "hardened": "C3{fault}", "metric": "f1", "min_share": 0.25, "per_fault": True}
    full = _df({"C1": 0.0, "C2a": 0.32, "C3a": 0.0})         # faulted near chance, hardened = clean
    ev = _ev(full, tmp_path, [h])
    ev.recovery(h, "syn")
    f = ev.findings[0]
    assert f["verdict"] == "SUPPORTED" and f["share"] > 0.9
    none = _df({"C1": 0.0, "C2a": 0.32, "C3a": 0.32})
    ev = _ev(none, tmp_path, [h])
    ev.recovery(h, "syn")
    assert ev.findings[0]["verdict"] in ("NOT SUPPORTED", "INCONCLUSIVE")


def test_tiers_and_holm(tmp_path):
    from src.analysis.inference import holm
    ev = _ev(pd.DataFrame(), tmp_path, [])
    ev.findings = [{"base": "H2", "dataset": "syn", "fault": f, "estimate": e, "ci_low": e - .02,
                    "ci_high": e + .02} for f, e in (("a", -0.5), ("b", -0.1), ("c", -0.09))]
    ev.tiers({"id": "H3", "question": "q", "kind": "tiers", "of": "H2", "min_tiers": 2}, "syn")
    t = ev.findings[-1]
    assert t["verdict"] == "SUPPORTED" and t["tiers"] == [["a"], ["b", "c"]]
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_window_and_sign_agreement(tmp_path):
    rows = _rows("C1")
    for r in rows:                                 # make the late window noisy
        if r["time_key"] >= 43:
            r["prob"] = 0.5
    df = pd.DataFrame(rows)
    hw = {"id": "H13", "question": "q", "kind": "window_diff", "condition": "C1", "metric": "f1",
          "early": [35, 42], "late": [43, 49], "expect": "negative"}
    hs = {"id": "H12", "question": "q", "kind": "sign_agreement", "reference": ["C0", "C1"],
          "replicate": ["G0", "G1"], "metric": "pr_auc"}
    ev = _ev(df, tmp_path, [hw])
    ev.window_diff(hw, "syn")
    assert ev.findings[0]["verdict"] == "SUPPORTED"
    ev = _ev(_df({"C0": 0.15, "C1": 0.0, "G0": 0.15, "G1": 0.0}), tmp_path, [hs])
    ev.sign_agreement(hs, "syn")
    assert ev.findings[0]["verdict"] == "SUPPORTED"
    ev = _ev(_df({"C0": 0.15, "C1": 0.0, "G0": 0.0, "G1": 0.15}), tmp_path, [hs])
    ev.sign_agreement(hs, "syn")
    assert ev.findings[0]["verdict"] == "NOT SUPPORTED"       # opposite, both significant


def test_pareto_front_and_tied_ranks():
    from src.analysis.scorecard import add_ranks_and_front
    df = pd.DataFrame([
        {"design": "A", "detection": .9, "robustness": .9, "recovery": .5, "faithfulness": .8, "latency_s": 1.0},
        {"design": "B", "detection": .8, "robustness": .8, "recovery": .4, "faithfulness": .7, "latency_s": 2.0},
        {"design": "C", "detection": .95, "robustness": .7, "recovery": .3, "faithfulness": .7, "latency_s": 0.5}])
    for d in ("detection", "robustness", "recovery", "faithfulness", "latency_s"):
        df[d + "_ci_low"] = df[d] - .01
        df[d + "_ci_high"] = df[d] + .01
    out = add_ranks_and_front(df)
    assert out.set_index("design")["pareto_front"].to_dict() == {"A": True, "B": False, "C": True}
    assert out.set_index("design")["detection_rank"]["C"] == 1


# ------------------------------------------------------------------ end to end
def _write_results(root: Path):
    ds = "mock"
    for cond, shift in {"C0": .05, "C0val": .05, "C1": 0, "C1val": 0, "C2a": .2, "C3a": .05,
                        "O1": 0, "O1val": 0, "O2a": .1}.items():
        d = root / cond / ds
        d.mkdir(parents=True)
        rows = _rows(cond, n=40, shift=shift, ds=ds, seeds=(11,))
        (d / "seed11.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    t = root / "tables" / ds
    t.mkdir(parents=True)
    (t / "thresholds.json").write_text(json.dumps({k: {"threshold": .5, "source": f"{v}val validation"}
                                                   for k, v in (("single", "C0"), ("linear", "C1"),
                                                                ("orchestrator", "O1"))}))
    (root / "audit.json").write_text(json.dumps({"verdict": "PASS", "issues": [], "conditions_expected": 9}))


def test_end_to_end_run_writes_everything_with_banner(tmp_path):
    pytest.importorskip("matplotlib")
    from src.analysis.run import run, summary_line
    _write_results(tmp_path / "res")
    res = run("smoke", tmp_path / "res", ["mock"], tmp_path / "out", n_boot=100)
    assert res["status"] == "ok" and res["banner"].startswith("SMOKE")
    out = tmp_path / "out"
    for f in ("FINDINGS.md", "SCORECARD.md", "RESULTS_DRAFT.md", "INDEX.md", "findings.json",
              "scorecard.csv", "run_quality.json", "deck/slides_15_17.json", "tables/T2.tex",
              "figures/F1.png", "figures/F3_mock.png", "figures/F14.svg"):
        assert (out / f).exists(), f
    assert "NOT THESIS RESULTS" in (out / "FINDINGS.md").read_text()
    d = json.loads((out / "deck/slides_15_17.json").read_text())
    assert [s["id"] for s in d["slides"]] == ["results-rq0", "results-rq1", "results-rq2"]
    assert "supported" in summary_line(res) and "0." not in summary_line(res)   # counts only


def test_final_profile_blocked_without_passing_audit(tmp_path):
    from src.analysis.run import run
    _write_results(tmp_path / "res")
    (tmp_path / "res" / "audit.json").write_text(json.dumps({"verdict": "FAIL"}))
    res = run("final", tmp_path / "res", ["mock"], tmp_path / "out", n_boot=50, figures=False)
    assert res["status"] == "blocked" and not (tmp_path / "out").exists()
    res = run("final", tmp_path / "res", ["mock"], tmp_path / "out2", interim=True, n_boot=50, figures=False)
    assert res["status"] == "ok" and res["banner"].startswith("INTERIM")


def test_scheduler_hook_runs_interim_analysis_into_its_own_folder(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    import sys, types
    sys.path.insert(0, str(ROOT / "scripts"))
    import orchestrate
    _write_results(tmp_path / "results_final")
    fake = types.ModuleType("huggingface_hub")
    fake.snapshot_download = lambda *a, **k: str(tmp_path)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)
    monkeypatch.setenv("HF_RESULTS_REPO", "u/r")
    monkeypatch.setenv("HF_TOKEN", "x")
    monkeypatch.setattr(orchestrate, "ROOT", tmp_path)

    class S:
        results_dir = staticmethod(lambda p: "results_final")
    line = orchestrate.run_analysis(S, "final", ["mock"], interim=True)
    assert "INTERIM" in line and "analysis_interim/FINDINGS.md" in line
    out = tmp_path / "thesis_results" / "final" / "analysis_interim"
    assert (out / "findings.json").exists() and "INTERIM" in (out / "FINDINGS.md").read_text()


# ------------------------------------------------------------------ interim plumbing check (A26, 5 Oct)
def test_incomplete_condition_is_dropped_not_analysed(tmp_path, monkeypatch):
    """A condition still running (O2b at 23/200 in the 5 Oct interim) must not yield a verdict."""
    from src.analysis import load
    cfg = tmp_path / "configs" / "ieee"
    cfg.mkdir(parents=True)
    for c in ("o2b", "o1"):
        (cfg / f"{c}_ieee.yaml").write_text("cases: data/cases/ieee_test.jsonl\nseeds: [11, 22]\n")
    cases = tmp_path / "cases"
    cases.mkdir()
    (cases / "ieee_test.jsonl").write_text("\n".join("{}" for _ in range(200)))
    monkeypatch.setattr(load, "__file__", str(tmp_path / "src" / "analysis" / "load.py"))
    rows = ([{"dataset": "ieee", "condition": "O1", "seed": s, "case_id": f"c{i}"} for s in (11, 22) for i in range(199)]
            + [{"dataset": "ieee", "condition": "O2b", "seed": 11, "case_id": f"c{i}"} for i in range(23)]
            + [{"dataset": "ieee", "condition": "C9", "seed": 11, "case_id": "c0"}])   # no config: kept
    df, dropped = load.drop_incomplete(pd.DataFrame(rows), tmp_path / "res", cases)
    assert set(df.condition) == {"O1", "C9"}            # O1 misses 1/200 per seed: within max(2, 1%)
    assert list(dropped) == ["ieee/O2b"] and "23/200" in dropped["ieee/O2b"] and "[22]" in dropped["ieee/O2b"]
    assert load.drop_incomplete(pd.DataFrame(rows), tmp_path / "res", cases, seeds_override="11")[1]["ieee/O2b"]


def test_design_without_data_is_not_on_the_pareto_front_and_unknown_coverage_has_no_score(tmp_path):
    from src.analysis.scorecard import pareto, run_quality
    nan = float("nan")
    df = pd.DataFrame([{"detection": .7, "robustness": .9, "recovery": nan, "faithfulness": .8, "latency_s": 5.0},
                       {"detection": nan, "robustness": nan, "recovery": nan, "faithfulness": nan, "latency_s": nan}])
    assert pareto(df) == [True, False]
    q = run_quality(tmp_path, pd.DataFrame({"parse_fail": [False], "abstained": [False]}))   # no audit.json
    assert q["quality_score"] is None and q["audit_verdict"] == "n/a"


# ------------------------------------------------------------------ class (a) parse-fail (post hoc, 6 Oct)
def test_audit_gate_waives_only_class_a_parse_fail(tmp_path):
    from src.analysis.run import audit_gate
    def gate(issues):
        (tmp_path / "audit.json").write_text(json.dumps({"verdict": "FAIL", "issues": issues}))
        return audit_gate(tmp_path)
    pf = lambda c: {"level": "FAIL", "dataset": "ieee", "condition": c, "check": "seed 11: parse-fail 15.5% > 10%"}
    warn = {"level": "WARN", "dataset": "ieee", "condition": "C2a", "check": "101 output(s) hit the max_tokens cap"}
    assert gate([pf("C2a"), pf("C2aval"), pf("C3a"), pf("O2a"), warn]) is None
    assert gate([pf("C2a"), pf("C1")]) == "audit verdict FAIL"                  # any other condition still blocks
    assert gate([pf("C2a"), {"level": "FAIL", "dataset": "ieee", "condition": "C2a",
                             "check": "missing cases"}]) == "audit verdict FAIL"   # any other check still blocks


def test_class_a_sensitivity_table_reports_both_versions(tmp_path):
    from src.analysis.inference import evaluate, load_hypotheses
    from src.analysis.sensitivity import tables
    _write_results(tmp_path / "res")
    from src.analysis.load import load_cases
    cases = load_cases(tmp_path / "res", ["mock"])
    spec = load_hypotheses()
    spec["bootstrap"]["n_boot"] = 50
    assert tables(cases.assign(parse_fail=False), tmp_path / "res", ["mock"], spec, []) == {}
    cases.loc[(cases.condition == "C2a") & (cases.index % 5 == 0), "parse_fail"] = True
    findings = evaluate(cases, tmp_path / "res", ["mock"], spec)
    t = tables(cases, tmp_path / "res", ["mock"], spec, findings)
    df = t["T18"][0]
    assert len(df) and set(df.dataset) == {"mock"} and all(i.endswith("a") for i in df.id)
    assert "mock C2a" in t["T18"][1]
