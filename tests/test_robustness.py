"""Robustness appendix tables B2-B4 (read-only, from the exported run logs and the audit)."""
import json

from src.analysis import robustness


def _logs(root):
    rl = root / "thesis_results" / "final" / "run_logs"
    (rl / "events").mkdir(parents=True)
    (rl / "meta").mkdir()
    (rl / "missingness.csv").write_text(
        "kind,dataset,condition,seed,n_cases,present,missing,with_failure_record,reasons\n"
        "run,ieee,C2a,11,200,199,1,1,timeout x3\nrun,ieee,C2aval,11,200,200,0,0,\n"
        "pair,ieee,C2a->C3a,11,200,199,1,,dropped 0.5%\n")
    ev = [{"event": "shard_claimed", "worker": "kaggle"}, {"event": "stage_start"},
          {"event": "stage_failed", "stage": "pilot", "type": "ZeroDivisionError"},
          {"event": "quality_warning", "condition": "G0"}]
    (rl / "events" / "ieee.jsonl").write_text("\n".join(json.dumps(e) for e in ev))
    (rl / "meta" / "C2a_ieee.json").write_text(json.dumps(
        {"git_commit": "abc", "model": {"name": "qwen"}, "model_digest_live": "835c4e71a3ac9703",
         "started": "2026-10-04T03:04:00", "finished": "2026-10-04T05:00:00"}))
    (root / "thesis_results" / "final" / "audit.json").write_text(json.dumps({"verdict": "FAIL", "issues": [
        {"level": "WARN", "dataset": "ieee", "condition": "C2a", "check": "101 output(s) hit the max_tokens cap"}]}))


def test_robustness_tables(tmp_path):
    _logs(tmp_path)
    t = robustness.tables(tmp_path, "final")
    b2 = t["TB2"][0].set_index(["what", "kind"])
    assert b2.loc[("C2", "runs (condition × seed)"), "missing"] == 1          # C2a + C2aval share a family
    assert b2.loc[("C2", "runs (condition × seed)"), "expected"] == 400
    assert b2.loc[("C2a->C3a", "paired comparison"), "missing %"] == 0.5
    b3 = t["TB3"][0]
    assert b3.iloc[0]["count"] == 101 and (b3.check.str.startswith("V7")).any()   # V7 absent -> reported as 0
    b4 = t["TB4"][0].iloc[0]
    assert b4["stage failures"] == 1 and "ZeroDivisionError" in b4["failure types"]
    assert b4["model digests"] == "qwen=835c4e71a3ac" and b4["code commits used"] == 1


def test_robustness_tables_absent_inputs(tmp_path):
    assert robustness.tables(tmp_path, "final") == {}


def test_gnn_retrain_summary(tmp_path):
    d = tmp_path / "ieee"
    d.mkdir()
    q = lambda f1: {"test_overall": {"f1": f1, "false_isolation_rate_agent": .05}}
    for s, f1 in ((1, .70), (2, .80)):
        (d / f"sage_seed{s}.json").write_text(json.dumps({"arch": "sage", "gnn": q(f1), "mlp": q(.75),
                                                          "leave_one_fault_out": {"a": {"f1": .5}, "b": {"f1": .7}}}))
    (d / "detector_eval_sage.json").write_text(json.dumps({"arch": "sage", "gnn": q(.77), "mlp": q(.76)}))
    t = robustness.gnn_retrains(tmp_path).set_index(["detector", "metric"])
    assert t.loc[("sage", "test F1"), "mean"] == .75 and t.loc[("sage", "test F1"), "n retrains"] == 2
    assert t.loc[("sage", "test F1"), "thesis run (seed 0)"] == .77
    assert t.loc[("mlp", "test F1"), "SD"] == 0.0
    assert t.loc[("sage", "leave-one-fault-out F1 (mean)"), "mean"] == .6


def test_ablations_counted_once_per_seed(tmp_path):
    d = tmp_path / "ieee"
    d.mkdir()
    q = {"test_overall": {"f1": .8, "false_isolation_rate_agent": .02}}
    for arch in ("sage", "gcn"):
        (d / f"{arch}_seed1.json").write_text(json.dumps({"arch": arch, "gnn": q, "mlp": q}))
    t = robustness.gnn_retrains(tmp_path).set_index(["detector", "metric"])
    assert t.loc[("mlp", "test F1"), "n retrains"] == 1 and t.loc[("gcn", "test F1"), "n retrains"] == 1
