"""Free-resource pool: notifier, shared store, deadline pause, scheduler decisions.

No network: urllib and the Hugging Face API are replaced with fakes.
"""
import datetime as dt
import os
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

NOW = dt.datetime(2026, 10, 10, 12, 0, tzinfo=dt.timezone.utc)
ago = lambda **kw: (NOW - dt.timedelta(**kw)).isoformat()


# ------------------------------------------------------------------ notify
@pytest.fixture
def notify_env(monkeypatch, tmp_path):
    for k in ("TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID", "NTFY_TOPIC", "DISCORD_WEBHOOK_URL",
              "SLACK_WEBHOOK_URL", "SMTP_USER", "SMTP_PASS", "NOTIFY_EMAIL_TO", "TWILIO_SID",
              "TWILIO_TOKEN", "TWILIO_FROM", "TWILIO_TO", "NOTIFY_MIN_LEVEL"):
        monkeypatch.delenv(k, raising=False)
    import src.obs.notify as n
    monkeypatch.setattr(n, "_DEDUP", tmp_path / "dedup.json")
    sent = []
    monkeypatch.setattr(n, "_post", lambda url, data, headers: sent.append((url, data)))
    return n, sent


def test_notify_without_channels_is_a_silent_noop(notify_env):
    n, sent = notify_env
    assert n.notify("hello", "action") == [] and sent == []


def test_notify_telegram_and_dedup(notify_env, monkeypatch):
    n, sent = notify_env
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:abc")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "42")
    assert n.notify("stage done", "info") == ["telegram"]
    assert "api.telegram.org/bot123:abc/sendMessage" in sent[0][0]
    assert n.notify("stage done", "info") == []          # same message within the hour
    assert n.notify("other message", "info") == ["telegram"]


def test_sms_only_for_action_and_done(notify_env, monkeypatch):
    n, sent = notify_env
    for k, v in (("TWILIO_SID", "s"), ("TWILIO_TOKEN", "t"), ("TWILIO_FROM", "+1"), ("TWILIO_TO", "+2")):
        monkeypatch.setenv(k, v)
    assert n.notify("progress", "info") == []
    assert n.notify("need you", "action") == ["sms"]


def test_min_level_filters_info(notify_env, monkeypatch):
    n, _ = notify_env
    monkeypatch.setenv("NTFY_TOPIC", "t")
    monkeypatch.setenv("NOTIFY_MIN_LEVEL", "action")
    assert n.notify("progress", "info") == []
    assert n.notify("need you", "action") == ["ntfy"]


def test_notify_never_raises(notify_env, monkeypatch):
    n, _ = notify_env
    monkeypatch.setenv("NTFY_TOPIC", "t")
    def boom(*a, **k):
        raise OSError("network down")
    monkeypatch.setattr(n, "_post", boom)
    assert n.notify("x", "action") == []


# ------------------------------------------------------------------ store
@pytest.fixture
def fake_store(monkeypatch):
    import src.obs.store as st
    box = {"ctl": {}}
    monkeypatch.setenv("HF_TOKEN", "x")
    monkeypatch.setenv("HF_RESULTS_REPO", "u/r")
    monkeypatch.setattr(st, "read_control", lambda p: json.loads(json.dumps(box["ctl"])))
    monkeypatch.setattr(st, "write_control", lambda p, c, m="": box.update(ctl=c))
    return st, box


def test_lease_blocks_other_worker_until_stale(fake_store, monkeypatch):
    st, box = fake_store
    now = dt.datetime.now(dt.timezone.utc)
    box["ctl"] = {"lease": {"holder": "kaggle", "heartbeat": now.isoformat()}}
    monkeypatch.setenv("TOPIC1_WORKER", "colab")
    assert st.acquire("iterate") is False
    box["ctl"]["lease"]["heartbeat"] = (now - dt.timedelta(minutes=60)).isoformat()
    assert st.acquire("iterate") is True and box["ctl"]["lease"]["holder"] == "colab"


def test_same_worker_can_reacquire_its_own_lease(fake_store, monkeypatch):
    st, box = fake_store
    monkeypatch.setenv("TOPIC1_WORKER", "kaggle")
    box["ctl"] = {"lease": {"holder": "kaggle",
                            "heartbeat": dt.datetime.now(dt.timezone.utc).isoformat()}}
    assert st.acquire("iterate") is True


def test_release_logs_gpu_hours_and_frees_lease(fake_store, monkeypatch):
    st, box = fake_store
    monkeypatch.setenv("TOPIC1_WORKER", "kaggle")
    box["ctl"] = {"lease": {"holder": "kaggle", "heartbeat": "x"}}
    st.release("iterate", gpu_hours=3.5, done=True)
    assert box["ctl"]["lease"] is None and box["ctl"]["done"] is True
    assert box["ctl"]["gpu_log"][0]["hours"] == 3.5


def test_gpu_hours_window_counts_only_last_7_days_of_kaggle():
    from src.obs.store import gpu_hours_last_7d
    now = dt.datetime.now(dt.timezone.utc)
    ctl = {"gpu_log": [{"worker": "kaggle", "hours": 10, "at": (now - dt.timedelta(days=2)).isoformat()},
                       {"worker": "kaggle", "hours": 9, "at": (now - dt.timedelta(days=9)).isoformat()},
                       {"worker": "aws", "hours": 5, "at": now.isoformat()}]}
    assert gpu_hours_last_7d(ctl, "kaggle") == 10


def test_weekly_gpu_hours_sum_across_profiles(monkeypatch):
    import src.obs.store as st
    now = dt.datetime.now(dt.timezone.utc).isoformat()
    logs = {"iterate": 2.5, "iterate2": 0.5, "final": 20.0}
    monkeypatch.setattr(st, "read_control", lambda p: {"gpu_log": [{"worker": "kaggle", "hours": logs[p], "at": now}]}
                        if p in logs else {})
    assert st.account_gpu_hours_last_7d("kaggle") == pytest.approx(23.0)


def test_store_disabled_is_harmless(monkeypatch):
    import src.obs.store as st
    monkeypatch.delenv("HF_TOKEN", raising=False)
    assert st.enabled() is False and st.acquire("iterate") is True and st.read_control("x") == {}


# ------------------------------------------------------------------ deadline pause
def test_deadline_pauses_without_writing_and_resumes(tmp_path, monkeypatch):
    import run_experiment
    subprocess.run([sys.executable, "-m", "src.data.build_cases", "--dataset", "mock",
                    "--n-clean", "20", "--n-test", "10", "--n-val", "10",
                    "--out", str(tmp_path / "cases")], cwd=ROOT, check=True, capture_output=True)
    cfg = tmp_path / "c.yaml"
    cfg.write_text(f"condition: C1\ndataset: mock\ntopology: linear\n"
                   f"cases: {tmp_path / 'cases' / 'mock_test.jsonl'}\nseeds: [11]\n")
    argv = ["--config", str(cfg), "--mock", "--out-root", str(tmp_path / "r"), "--engine", "python"]
    out = tmp_path / "r" / "C1" / "mock" / "seed11.jsonl"
    monkeypatch.setenv("TOPIC1_DEADLINE", "1")                  # long past
    assert run_experiment.main(argv)["deadline_hit"] is True
    assert not out.exists() or out.read_text() == ""
    monkeypatch.delenv("TOPIC1_DEADLINE")
    assert run_experiment.main(argv)["deadline_hit"] is False
    assert len(out.read_text().splitlines()) == 10


# ------------------------------------------------------------------ scheduler
from orchestrate import decide, normalise_status, render_kernel, should_suppress  # noqa: E402


def test_done_notifies_once():
    a, lvl, _, upd = decide({"done": True}, "complete", NOW, 0)
    assert (a, lvl, upd) == ("none", "done", {"done_notified": True})
    assert decide({"done": True, "done_notified": True}, "complete", NOW, 0)[1] is None


def test_running_worker_is_left_alone_unless_silent():
    fresh = {"lease": {"holder": "kaggle", "heartbeat": ago(minutes=10)}}
    assert decide(fresh, "running", NOW, 0)[:2] == ("none", None)
    silent = {"lease": {"holder": "kaggle", "heartbeat": ago(minutes=90)}}
    assert decide(silent, "running", NOW, 0)[1] == "action"


def test_other_worker_lease_blocks_launch():
    ctl = {"lease": {"holder": "colab", "heartbeat": ago(minutes=5)}}
    assert decide(ctl, "complete", NOW, 0)[0] == "none"


def test_first_launch_and_progress_resets_streak():
    a, lvl, _, upd = decide({}, "missing", NOW, 0)
    assert a == "launch" and lvl == "info" and upd["launches"] == 1
    a, _, _, upd = decide({"progress": 500, "progress_at_last_launch": 100,
                           "stalled_launches": 2}, "error", NOW, 0)
    assert a == "launch" and upd["stalled_launches"] == 0


def test_three_no_progress_launches_halt_and_page_you():
    ctl = {"progress": 100, "progress_at_last_launch": 100, "stalled_launches": 2}
    a, lvl, msg, upd = decide(ctl, "error", NOW, 0)
    assert a == "halt" and lvl == "action" and upd["halted"] is True and "reset=true" in msg
    assert decide({"halted": True}, "error", NOW, 0)[:2] == ("none", None)


def test_weekly_quota_pauses_quietly_and_does_not_launch():
    a, lvl, msg, _ = decide({}, "complete", NOW, weekly_hours_used=29, weekly_cap=28)
    assert a == "none" and lvl is None and "quota" in msg      # auto-resumes: no human action


def test_status_parser_is_defensive():
    assert normalise_status('u/k has status "running"') == "running"
    assert normalise_status('u/k has status "complete"') == "complete"
    assert normalise_status('u/k has status "KernelWorkerStatus.RUNNING"') == "running"
    assert normalise_status('u/k has status "KernelWorkerStatus.QUEUED"') == "queued"
    assert normalise_status('u/k has status "KernelWorkerStatus.ERROR"') == "error"
    assert normalise_status('u/k has status "KernelWorkerStatus.COMPLETE"') == "complete"
    assert normalise_status('u/k has status "KernelWorkerStatus.CANCEL_REQUESTED"') == "cancelrequested"
    assert normalise_status("404 - Not Found") == "missing"
    assert normalise_status("") == "missing"
    assert normalise_status("something odd") == "unknown"


def test_action_alert_dedup_survives_stateless_runners():
    ctl = {"last_action": {"msg": "quota", "at": ago(hours=2)}}
    assert should_suppress(ctl, "quota", NOW) is True
    assert should_suppress(ctl, "different", NOW) is False
    assert should_suppress({"last_action": {"msg": "quota", "at": ago(hours=13)}}, "quota", NOW) is False


def test_rendered_kernel_has_no_placeholders(monkeypatch):
    monkeypatch.setenv("KAGGLE_USERNAME", "someone")
    d = render_kernel("iterate", 40)
    src = (d / "worker.py").read_text()
    meta = json.loads((d / "kernel-metadata.json").read_text())
    assert "__" not in "".join(l for l in src.splitlines() if l.startswith(("PROFILE", "REPO_URL", "BUDGET")))
    assert meta["id"] == "someone/topic1-worker-iterate" and meta["enable_gpu"] is True
    assert meta["machine_shape"] == "NvidiaTeslaT4" and meta["is_private"] is True
    assert "ieee-fraud-detection" in meta["competition_sources"]


def test_telegram_failure_reason_is_explained_without_token(notify_env, monkeypatch, capsys):
    import io
    import urllib.error
    n, _ = notify_env
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "999:SECRET")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "1")
    def unauthorized(*a, **k):
        raise urllib.error.HTTPError("u", 401, "Unauthorized", {},
                                     io.BytesIO(b'{"ok":false,"description":"Unauthorized"}'))
    monkeypatch.setattr(n, "_post", unauthorized)
    assert n.notify("x", "action") == []
    out = capsys.readouterr().out
    assert "HTTP 401" in out and "revoked" in out and "none delivered" in out
    assert "SECRET" not in out


def test_worker_bundle_carries_only_allowed_settings(monkeypatch, tmp_path):
    from orchestrate import build_bundle
    monkeypatch.setenv("KAGGLE_USERNAME", "someone")
    monkeypatch.setenv("HF_TOKEN", "hf_x")
    monkeypatch.setenv("HF_RESULTS_REPO", "u/topic1-results")
    monkeypatch.setenv("KAGGLE_API_TOKEN", "KAGGLE-SECRET")
    monkeypatch.setenv("GH_TOKEN", "GITHUB-SECRET")
    d = build_bundle(tmp_path / "b")
    env = json.loads((d / "env.json").read_text())
    assert env == {"HF_TOKEN": "hf_x", "HF_RESULTS_REPO": "u/topic1-results"}
    blob = "".join(p.read_text(errors="ignore") for p in d.iterdir() if p.suffix != ".bundle")
    assert "KAGGLE-SECRET" not in blob and "GITHUB-SECRET" not in blob
    assert (d / "repo.bundle").stat().st_size > 1000
    meta = json.loads((d / "dataset-metadata.json").read_text())
    assert meta["id"] == "someone/topic1-worker-bundle"


def test_kernel_mounts_the_bundle(monkeypatch):
    monkeypatch.setenv("KAGGLE_USERNAME", "someone")
    meta = json.loads((render_kernel("iterate", 40) / "kernel-metadata.json").read_text())
    assert "someone/topic1-worker-bundle" in meta["dataset_sources"]
    assert "ellipticco/elliptic-data-set" in meta["dataset_sources"]


def test_guest_bundle_is_code_only(monkeypatch, tmp_path):
    """the docstring below: shared with additional workers, so it must never carry a credential."""
    from orchestrate import build_bundle
    monkeypatch.setenv("KAGGLE_USERNAME", "someone")
    for k, v in (("HF_TOKEN", "hf_SECRET"), ("TELEGRAM_BOT_TOKEN", "TG-SECRET"),
                 ("KAGGLE_API_TOKEN", "KAGGLE-SECRET"), ("GH_TOKEN", "GITHUB-SECRET")):
        monkeypatch.setenv(k, v)
    d = build_bundle(tmp_path / "g", guest=True)
    assert not (d / "env.json").exists()
    assert sorted(p.name for p in d.iterdir()) == ["commit.txt", "dataset-metadata.json", "repo.bundle",
                                                   "worker.py"]
    blob = "".join(p.read_text(errors="ignore") for p in d.iterdir() if p.suffix != ".bundle")
    for secret in ("hf_SECRET", "TG-SECRET", "KAGGLE-SECRET", "GITHUB-SECRET"):
        assert secret not in blob
    src = (d / "worker.py").read_text()
    assert "__REPO_URL__" not in src and 'PROFILE = "__PROFILE__"' in src   # guest defaults apply
    assert json.loads((d / "dataset-metadata.json").read_text())["id"] == "someone/topic1-guest-bundle"


@pytest.mark.parametrize("given,expected", [(None, "guest"), ("Mate 1", "mate-1"),
                                            ("kaggle", "guest-kaggle"), ("KaggleTeam", "guest-kaggleteam")])
def test_guest_worker_gets_a_safe_id_and_stops_without_store_settings(tmp_path, given, expected):
    """A hand-run worker (no scheduler bundle) is never named kaggle* (the scheduler's weekly GPU-hour
    guard counts kaggle* workers) and stops cleanly when HF settings are missing."""
    env = {k: v for k, v in os.environ.items()
           if k not in ("HF_TOKEN", "HF_RESULTS_REPO", "TOPIC1_WORKER", "GH_TOKEN")}
    if given:
        env["TOPIC1_WORKER"] = given
    r = subprocess.run([sys.executable, str(ROOT / "kaggle" / "worker.py")], cwd=tmp_path, env=env,
                       capture_output=True, text=True, timeout=60)
    out = r.stdout + r.stderr
    assert f"[worker] id {expected} (guest)" in out
    assert r.returncode != 0 and "missing ['HF_TOKEN', 'HF_RESULTS_REPO']" in out


def test_guest_code_is_published_to_the_store_without_settings(monkeypatch, tmp_path):
    import types
    from orchestrate import build_bundle, publish_code_to_store
    huggingface_hub = types.ModuleType("huggingface_hub")       # stand-in: no network, no package needed
    huggingface_hub.CommitOperationAdd = lambda path_in_repo, path_or_fileobj: types.SimpleNamespace(
        path_in_repo=path_in_repo, src=path_or_fileobj)
    monkeypatch.setitem(sys.modules, "huggingface_hub", huggingface_hub)
    monkeypatch.setenv("KAGGLE_USERNAME", "someone")
    monkeypatch.setenv("HF_TOKEN", "hf_SECRET")
    monkeypatch.setenv("HF_RESULTS_REPO", "u/topic1-results")
    sent = {}

    class Api:
        def __init__(self, token=None):
            pass

        def create_commit(self, repo, repo_type, operations, commit_message):
            sent.update(repo=repo, paths=sorted(o.path_in_repo for o in operations))
    huggingface_hub.HfApi = Api
    d = build_bundle(tmp_path / "g", guest=True)
    publish_code_to_store(d)
    assert sent == {"repo": "u/topic1-results",
                    "paths": ["code/commit.txt", "code/start.sh", "code/topic1.bundle", "code/worker.py"]}
    (d / "env.json").write_text("{}")                       # a settings bundle must never be published
    with pytest.raises(AssertionError):
        publish_code_to_store(d)


def test_guest_refuses_to_start_without_a_gpu_before_claiming(monkeypatch):
    """5 Oct: a Lightning T4 request fell back to CPU; a guest there would claim a unit, crawl and keep it
    locked from the GPU workers. The guard must sit before any claim, Ollama install or model pull."""
    import ast
    src = (ROOT / "kaggle" / "worker.py").read_text()
    guard = src.index("if not SCHEDULED and _gpus() == 0")
    assert src.index("queue.claimable(PROFILE") < guard < src.index("ollama.com/install.sh") < src.index("queue.run_queue(")
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "_gpus")
    ns = {"subprocess": subprocess}
    exec(compile(ast.Module([fn], []), "worker", "exec"), ns)
    monkeypatch.setenv("PATH", "/nonexistent")                   # no nvidia-smi on this machine
    assert ns["_gpus"]() == 0
