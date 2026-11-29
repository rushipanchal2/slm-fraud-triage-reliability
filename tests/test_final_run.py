"""Final-run plumbing: multi-GPU round robin, results audit, export on completion, profile."""
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_server_urls_from_env(monkeypatch):
    from src.llm.client import server_urls
    monkeypatch.delenv("TOPIC1_OLLAMA_URLS", raising=False)
    assert server_urls("http://a/v1") == ["http://a/v1"]
    monkeypatch.setenv("TOPIC1_OLLAMA_URLS", "http://a/v1, http://b/v1")
    assert server_urls("http://x/v1") == ["http://a/v1", "http://b/v1"]


def test_client_rotates_across_servers(monkeypatch):
    import pytest
    pytest.importorskip("openai")
    from src.llm.client import LLMClient
    monkeypatch.setenv("TOPIC1_OLLAMA_URLS", "http://127.0.0.1:1/v1,http://127.0.0.1:2/v1")
    c = LLMClient(model="m", backend="ollama")
    seen = [str(c._next_client().base_url) for _ in range(4)]
    assert seen[0] != seen[1] and seen[0] == seen[2] and len(set(seen)) == 2


def _write(p: Path, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(json.dumps(r) for r in rows))


def test_audit_passes_complete_run_and_fails_missing_seed(tmp_path):
    from src.eval.audit_results import audit, expected
    cases = tmp_path / "cases"
    for name in ("ieee_clean.jsonl", "ieee_val.jsonl"):
        _write(cases / name, [{"case_id": f"c{i}"} for i in range(10)])
    res = tmp_path / "res"
    for e in expected("ieee", ["clean"], None):
        for s in e["seeds"]:
            _write(res / e["condition"] / "ieee" / f"seed{s}.jsonl",
                   [{"case_id": f"c{i}", "parse_fail": False, "label": 0, "pred": 0, "prob": 0.1}
                    for i in range(10)])   # label/pred/prob: rows must be well-formed (V2)
    assert audit(res, cases, ["ieee"], ["clean"])["verdict"] == "PASS"
    (res / "C1" / "ieee" / "seed22.jsonl").unlink()
    out = audit(res, cases, ["ieee"], ["clean"])
    assert out["verdict"] == "FAIL" and any("seed 22" in i["check"] for i in out["issues"])


def test_final_profile_covers_every_topology_on_both_datasets():
    fin = yaml.safe_load((ROOT / "configs" / "profiles.yaml").read_text())["final"]
    assert fin["datasets"] == "ieee,elliptic" and fin["orchestrator"] == "all"
    assert fin["cases_dir"].startswith(fin["results"] + "/")      # cases persist with results
    assert {"clean", "faults", "hardened", "planb", "gemma", "report"} <= set(fin["stages"])
    for ds in ("ieee", "elliptic"):
        names = {p.stem.split("_")[0] for p in (ROOT / "configs" / ds).glob("*.yaml")}
        assert {"c0", "c1", "c2a", "c3d", "o1", "o2a", "o2d", "g0", "g1"} <= names


def test_export_copies_results_and_summarises(tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT / "scripts"))
    import orchestrate
    src = tmp_path / "hf" / "results_final"
    (src / "tables" / "ieee").mkdir(parents=True)
    (src / "CONCLUSIONS.md").write_text("# c")
    (src / "audit.json").write_text(json.dumps({"verdict": "PASS", "issues": [], "conditions_expected": 3}))
    import types
    fake = types.ModuleType("huggingface_hub")
    fake.snapshot_download = lambda *a, **k: str(tmp_path / "hf")
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)
    monkeypatch.setenv("HF_RESULTS_REPO", "u/r")
    monkeypatch.setenv("HF_TOKEN", "x")
    monkeypatch.setattr(orchestrate, "ROOT", tmp_path)

    class S:
        results_dir = staticmethod(lambda p: "results_final")
    msg = orchestrate.export_results(S, "final")
    assert "audit PASS" in msg and (tmp_path / "thesis_results" / "final" / "CONCLUSIONS.md").exists()


def test_progress_snapshot_logs_only_changes(tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT / "scripts"))
    import orchestrate
    monkeypatch.setattr(orchestrate, "ROOT", tmp_path)
    orchestrate.snapshot_progress("final", "running", 3.0, {"progress": 10, "heartbeat_age_min": 1})
    orchestrate.snapshot_progress("final", "running", 3.0, {"progress": 10, "heartbeat_age_min": 9})
    orchestrate.snapshot_progress("final", "running", 4.0, {"progress": 20})
    log = (tmp_path / "thesis_results" / "final" / "progress_log.jsonl").read_text().splitlines()
    assert len(log) == 2 and json.loads(log[-1])["progress"] == 20


def test_overdue_alert_only_before_done():
    sys.path.insert(0, str(ROOT / "scripts"))
    import datetime as dt
    import orchestrate
    now = dt.datetime(2026, 10, 12, tzinfo=dt.timezone.utc)
    assert orchestrate.overdue({}, now, "2026-10-11T12:00+05:30")
    assert not orchestrate.overdue({"done": True}, now, "2026-10-11T12:00+05:30")
    assert not orchestrate.overdue({}, now, "")
    assert not orchestrate.overdue({}, now, "2026-10-13T12:00+05:30")


def test_progress_note_every_three_hours():
    sys.path.insert(0, str(ROOT / "scripts"))
    import datetime as dt
    import orchestrate
    now = dt.datetime(2026, 10, 4, 12, tzinfo=dt.timezone.utc)
    assert orchestrate.progress_note_due(None, now)
    assert not orchestrate.progress_note_due((now - dt.timedelta(hours=2)).isoformat(), now)
    assert orchestrate.progress_note_due((now - dt.timedelta(hours=3)).isoformat(), now)
