"""Work queue (parallel workers by dataset), per-dataset state, live progress, dashboard."""
import datetime as dt
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def multi_store(monkeypatch):
    """In-memory control files keyed by name (control/<key>.json)."""
    import src.obs.store as st
    files = {}
    monkeypatch.setenv("HF_TOKEN", "x")
    monkeypatch.setenv("HF_RESULTS_REPO", "u/r")
    monkeypatch.setenv("TOPIC1_CLAIM_SETTLE_S", "0")
    monkeypatch.setattr(st, "read_control", lambda k: json.loads(json.dumps(files.get(k, {}))))
    monkeypatch.setattr(st, "write_control", lambda k, c, m="": files.__setitem__(k, c))
    return st, files


def _fresh(holder):
    return {"lease": {"holder": holder, "heartbeat": dt.datetime.now(dt.timezone.utc).isoformat()}}


def test_two_workers_take_different_datasets(multi_store, monkeypatch):
    from src.obs import queue
    st, files = multi_store
    monkeypatch.setenv("TOPIC1_WORKER", "kaggle")
    assert queue.claim("final", ["ieee", "elliptic"]) == "ieee"
    monkeypatch.setenv("TOPIC1_WORKER", "colab")
    assert queue.claim("final", ["ieee", "elliptic"]) == "elliptic"
    monkeypatch.setenv("TOPIC1_WORKER", "kaggle2")
    assert queue.claim("final", ["ieee", "elliptic"]) is None          # both held, fresh


def test_stale_shard_is_reclaimed_and_final_phase_after_all_done(multi_store, monkeypatch):
    from src.obs import queue
    st, files = multi_store
    old = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=2)).isoformat()
    files["final.ieee"] = {"lease": {"holder": "colab", "heartbeat": old}}
    files["final.elliptic"] = {"done": True}
    monkeypatch.setenv("TOPIC1_WORKER", "kaggle")
    assert queue.claim("final", ["ieee", "elliptic"]) == "ieee"         # dead worker's shard
    files["final.ieee"] = {"done": True}
    assert queue.claim("final", ["ieee", "elliptic"]) == "final"        # conclude phase
    files["final"] = {"done": True}
    assert queue.claimable("final", ["ieee", "elliptic"]) is None


def test_pre_queue_session_blocks_other_workers(multi_store, monkeypatch):
    from src.obs import queue
    st, files = multi_store
    files["final"] = _fresh("kaggle")
    assert queue.claimable("final", ["ieee", "elliptic"], me="colab") is None
    assert queue.claimable("final", ["ieee", "elliptic"], me="kaggle") == "ieee"


def test_run_queue_runs_each_shard_then_final(multi_store, monkeypatch):
    from src.obs import queue
    st, files = multi_store
    monkeypatch.setenv("TOPIC1_WORKER", "kaggle")
    for name in ("pull", "push", "put_live", "beat"):
        monkeypatch.setattr(st, name, lambda *a, **k: None)
    ran, finals = [], []
    out = queue.run_queue("final", ["ieee", "elliptic"], ["clean", "faults"],
                          lambda stg, ds: ran.append((stg, ds)) or 0, lambda ds: {"shard": ds},
                          lambda: finals.append(1), lambda m, l: None, deadline=9e18)
    assert out == "done" and finals == [1] and files["final"]["done"] is True
    assert ran == [("clean", "ieee"), ("faults", "ieee"), ("clean", "elliptic"), ("faults", "elliptic")]


def test_run_queue_pause_releases_shard_not_done(multi_store, monkeypatch):
    from src.obs import queue
    st, files = multi_store
    monkeypatch.setenv("TOPIC1_WORKER", "kaggle")
    for name in ("pull", "push", "put_live", "beat"):
        monkeypatch.setattr(st, name, lambda *a, **k: None)
    out = queue.run_queue("final", ["ieee"], ["clean"], lambda s, d: 75, lambda ds: {},
                          lambda: None, lambda m, l: None, deadline=9e18)
    assert out == "paused" and not files["final.ieee"].get("done")
    assert files["final.ieee"]["lease"] is None


def test_state_is_per_dataset_and_merges_legacy(tmp_path):
    from src.obs.state import load_state, mark_done, stages_done
    (tmp_path / "pipeline_state.json").write_text(json.dumps({"data:ieee": {"status": "done"}}))
    mark_done(tmp_path, "clean", "ieee")
    mark_done(tmp_path, "clean", "elliptic")
    assert set(load_state(tmp_path)) == {"data:ieee", "clean:ieee", "clean:elliptic"}
    assert stages_done(tmp_path, "elliptic") == ["clean:elliptic"]
    assert not json.loads((tmp_path / "pipeline_state_ieee.json").read_text()).get("clean:elliptic")


def test_shard_push_pattern_selects_only_that_dataset():
    from fnmatch import fnmatch
    paths = ["C1/ieee/seed11.jsonl", "cases/ieee_val.jsonl", "scores/all_scores_ieee.csv",
             "tables/ieee/summary.csv", "pipeline_state_ieee.json", "budget_ieee.json",
             "C1/elliptic/seed11.jsonl", "scores/all_scores.csv", "CONCLUSIONS.md"]
    keep = [p for p in paths if fnmatch(p, "*ieee*")]
    assert keep == paths[:6]


def test_score_registries_merge(tmp_path, monkeypatch):
    from src.obs.scores import merge_registries, record_scores
    for ds in ("ieee", "elliptic"):
        monkeypatch.setenv("TOPIC1_SHARD", ds)
        record_scores("clean", ds, "C1", {"f1": 0.5}, results=tmp_path)
    monkeypatch.delenv("TOPIC1_SHARD")
    rows = merge_registries(tmp_path).read_text().splitlines()
    assert len(rows) == 3 and rows[0].startswith("recorded_at")
    assert len(merge_registries(tmp_path).read_text().splitlines()) == 3      # idempotent


# ------------------------------------------------------------------ phases: core first (decision log 4 Oct)
PHASES = [{"name": "core", "stages": ["clean", "faults"]}, {"name": "ext", "stages": ["planb"]}]


def test_phases_run_core_on_every_dataset_before_any_extension(multi_store, monkeypatch):
    from src.obs import queue
    st, files = multi_store
    monkeypatch.setenv("TOPIC1_WORKER", "kaggle")
    beats = []
    for name in ("pull", "push", "put_live"):
        monkeypatch.setattr(st, name, lambda *a, **k: None)
    monkeypatch.setattr(st, "beat", lambda p, shard, lease_key, live: beats.append((shard, lease_key)))
    shards_seen = []
    ran, finals = [], []

    def run(stg, ds):
        import os
        shards_seen.append(os.environ.get("TOPIC1_SHARD"))
        ran.append((stg, ds))
        return 0
    out = queue.run_queue("final", ["ieee", "elliptic"], ["clean", "faults", "planb"], run,
                          lambda ds: {"shard": ds}, lambda: finals.append(1), lambda m, l: None,
                          deadline=9e18, phases=PHASES)
    assert out == "done" and finals == [1]
    assert ran == [("clean", "ieee"), ("faults", "ieee"), ("clean", "elliptic"), ("faults", "elliptic"),
                   ("planb", "ieee"), ("planb", "elliptic")]
    assert shards_seen == ["ieee", "ieee", "elliptic", "elliptic", "ieee", "elliptic"]  # always a dataset
    for k in ("final.ieee", "final.elliptic", "final.ieee.ext", "final.elliptic.ext", "final"):
        assert files[k]["done"] is True, k


def test_phase_barrier_and_compatibility_with_existing_leases(multi_store, monkeypatch):
    from src.obs import queue
    st, files = multi_store
    old = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=2)).isoformat()
    files["final.ieee"] = {"lease": {"holder": "kaggle", "heartbeat": old}, "progress": 9000}  # pre-change state
    assert queue.claimable("final", ["ieee", "elliptic"], me="kaggle", phases=PHASES) == "ieee"
    files["final.ieee"] = {"done": True}
    files["final.elliptic"] = _fresh("colab")             # elliptic core still running elsewhere
    assert queue.claimable("final", ["ieee", "elliptic"], me="kaggle", phases=PHASES) is None
    files["final.elliptic"] = {"done": True}
    assert queue.claimable("final", ["ieee", "elliptic"], me="kaggle", phases=PHASES) == "ieee.ext"
    files["final.ieee.ext"] = {"done": True}
    files["final.elliptic.ext"] = {"done": True}
    assert queue.claimable("final", ["ieee", "elliptic"], me="kaggle", phases=PHASES) == "final"
    assert queue.all_shards_done("final", ["ieee", "elliptic"], PHASES)


def test_keepalive_heartbeats_the_phase_lease_but_publishes_the_dataset_live_file(monkeypatch):
    from src.obs import queue
    import src.obs.store as st
    got = []
    monkeypatch.setattr(st, "beat", lambda p, shard, lease_key, live: got.append((shard, lease_key)))
    queue.Keepalive("final", "ieee", lambda: {}, unit="ieee.ext").tick(last_push=9e18)
    assert got == [("ieee", "final.ieee.ext")]


def test_final_profile_phases_put_every_core_stage_before_the_extensions():
    import yaml
    from src.obs.queue import load_phases, units
    prof = yaml.safe_load((ROOT / "configs" / "profiles.yaml").read_text())["final"]
    phases = load_phases("final")
    assert [p["name"] for p in phases] == ["core", "ext"]
    core, ext = phases[0]["stages"], phases[1]["stages"]
    assert set(core) | set(ext) == set(prof["stages"])                   # nothing planned is dropped
    for st in ("clean", "faults", "hardening", "hardened", "latency", "faithfulness"):
        assert st in core
    assert "planb" in ext and "gemma" in ext and "planb" not in core and "gemma" not in core
    order = [u for u, _, _ in units(["ieee", "elliptic"], None, phases)]
    assert order == ["ieee", "elliptic", "ieee.ext", "elliptic.ext"]
