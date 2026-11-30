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


