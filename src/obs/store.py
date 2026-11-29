"""Shared results store that connects the free workers (Colab, Kaggle, AWS).

A PRIVATE Hugging Face dataset repo (free) holds, per profile:
  <results_dir>/...                 the results folder, exactly as written locally
  control/<profile>.json            lease lock + launch history + GPU-hour log + done flag

Every worker does: pull -> acquire lease -> run (pushing every ~20 min, renewing the
lease) -> push -> release.  Because the runner resumes by case_id, a run that dies
on Kaggle continues on Colab or AWS from the last pushed case.

  HF_TOKEN          write token (huggingface.co -> Settings -> Access Tokens)
  HF_RESULTS_REPO   e.g. <your-hf-user>/topic1-results  (created private if missing)

The lease is advisory (read-check-write, no server-side compare-and-swap); with
one scheduler launching workers, collisions are unlikely, and a stale lease
(no heartbeat for LEASE_MIN) can be taken over.

  python -m src.obs.store pull    --profile iterate
  python -m src.obs.store push    --profile iterate
  python -m src.obs.store status  --profile final
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import socket
import tempfile
from pathlib import Path
from typing import Optional

import yaml

from src.obs.guard import retry

ROOT = Path(__file__).resolve().parents[2]
LEASE_MIN = 45


class StoreUnavailable(RuntimeError):
    """The control file could not be read (not the same as "does not exist"). Never write after this."""

    def __init__(self, msg: str, auth: bool = False):
        super().__init__(msg)
        self.auth = auth          # 401/403: a human must fix the token; anything else is transient


def _status(exc: BaseException):
    return getattr(getattr(exc, "response", None), "status_code", None)


def _is_missing(exc: BaseException) -> bool:
    """404 for this file. NOT offline errors (LocalEntryNotFoundError subclasses EntryNotFoundError)."""
    name = type(exc).__name__
    if "Local" in name:
        return False
    return name in ("EntryNotFoundError", "RemoteEntryNotFoundError") or _status(exc) == 404


def enabled() -> bool:
    return bool(os.environ.get("HF_TOKEN") and os.environ.get("HF_RESULTS_REPO"))


def _api():
    from huggingface_hub import HfApi
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(os.environ["HF_RESULTS_REPO"], repo_type="dataset", private=True,
                    exist_ok=True)
    return api


def profile_datasets(profile: str) -> list:
    return yaml.safe_load((ROOT / "configs" / "profiles.yaml").read_text())[profile]["datasets"].split(",")


def results_dir(profile: str) -> str:
    return yaml.safe_load((ROOT / "configs" / "profiles.yaml").read_text())[profile]["results"]


def worker_id() -> str:
    return os.environ.get("TOPIC1_WORKER") or socket.gethostname()


def _now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


# ------------------------------------------------------------------ control file
@retry(on=(Exception,), tries=3, backoff=3.0, label="read control")
def _download_control(profile: str) -> Optional[str]:
    from huggingface_hub import hf_hub_download
    try:
        return hf_hub_download(os.environ["HF_RESULTS_REPO"], f"control/{profile}.json",
                               repo_type="dataset", token=os.environ["HF_TOKEN"], force_download=True)
    except Exception as exc:
        if _is_missing(exc):
            return None
        raise


def read_control(profile: str) -> dict:
    """The control file, or {} if it does not exist yet. Any other failure raises StoreUnavailable
    (after retries): returning {} there would let the next write wipe `done`, `gpu_log`, `halted`."""
    if not enabled():
        return {}
    try:
        p = _download_control(profile)
    except Exception as exc:
        raise StoreUnavailable(f"control/{profile}.json unreadable: {type(exc).__name__}: {str(exc)[:160]}",
                               auth=_status(exc) in (401, 403)) from exc
    if p is None:
        return {}
    try:
        return json.loads(Path(p).read_text())
    except ValueError as exc:
        raise StoreUnavailable(f"control/{profile}.json is not valid JSON") from exc


@retry(on=(Exception,), tries=3, backoff=3.0, label="write control")
def write_control(profile: str, ctl: dict, msg: str = "control update") -> None:
    if not enabled():
        return
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
        json.dump(ctl, fh, indent=2)
    _api().upload_file(path_or_fileobj=fh.name, path_in_repo=f"control/{profile}.json",
                       repo_id=os.environ["HF_RESULTS_REPO"], repo_type="dataset",
                       commit_message=msg)


def lease_is_fresh(ctl: dict) -> bool:
    lease = ctl.get("lease") or {}
    if not lease.get("heartbeat"):
        return False
    age = _now() - dt.datetime.fromisoformat(lease["heartbeat"])
    return age < dt.timedelta(minutes=LEASE_MIN)


def acquire(profile: str) -> bool:
    """Take the lease unless another worker holds a fresh one."""
    if not enabled():
        return True
    ctl = read_control(profile)
    held_by = (ctl.get("lease") or {}).get("holder")
    if lease_is_fresh(ctl) and held_by != worker_id():
        print(f"[store] lease held by {held_by} (fresh) -- not starting")
        return False
    ctl["lease"] = {"holder": worker_id(), "since": _now().isoformat(),
                    "heartbeat": _now().isoformat()}
    write_control(profile, ctl, f"lease -> {worker_id()}")
    return True


def heartbeat(profile: str, **fields) -> None:
    if not enabled():
        return
    ctl = read_control(profile)
    if (ctl.get("lease") or {}).get("holder") not in (None, worker_id()):
        return
    ctl.setdefault("lease", {})
    ctl["lease"].update({"holder": worker_id(), "heartbeat": _now().isoformat()})
    ctl.update(fields)
    write_control(profile, ctl, "heartbeat")


def release(profile: str, gpu_hours: float = 0.0, **fields) -> None:
    if not enabled():
        return
    ctl = read_control(profile)
    if (ctl.get("lease") or {}).get("holder") == worker_id():
        ctl["lease"] = None
    if gpu_hours:
        ctl.setdefault("gpu_log", []).append({"worker": worker_id(), "hours": round(gpu_hours, 3),
                                              "at": _now().isoformat()})
    ctl.update(fields)
    write_control(profile, ctl, f"release by {worker_id()}")


def gpu_hours_last_7d(ctl: dict, worker_prefix: str = "kaggle") -> float:
    cutoff = _now() - dt.timedelta(days=7)
    return sum(e["hours"] for e in ctl.get("gpu_log", [])
               if e["worker"].startswith(worker_prefix)
               and dt.datetime.fromisoformat(e["at"]) > cutoff)


def account_gpu_hours_last_7d(worker_prefix: str = "kaggle") -> float:
    """Kaggle's weekly GPU quota is per ACCOUNT: sum the logs of every profile, not just one."""
    profiles = yaml.safe_load((ROOT / "configs" / "profiles.yaml").read_text())
    return sum(gpu_hours_last_7d(read_control(p), worker_prefix) for p in profiles)


# ------------------------------------------------------------------ results sync
def pull(profile: str) -> None:
    """Download the shared results folder (resume point) into the local repo."""
    if not enabled():
        print("[store] HF store not configured -- local results only")
        return
    from huggingface_hub import snapshot_download
    rd = results_dir(profile)
    _api()
    snapshot_download(os.environ["HF_RESULTS_REPO"], repo_type="dataset",
                      allow_patterns=[f"{rd}/**"], local_dir=str(ROOT),
                      token=os.environ["HF_TOKEN"])
    print(f"[store] pulled {rd}/ from {os.environ['HF_RESULTS_REPO']}")


def fetch(patterns: list) -> None:
    """Download extra paths (read-only), e.g. another profile's case sets for `harness`."""
    if not enabled():
        return
    from huggingface_hub import snapshot_download
    snapshot_download(os.environ["HF_RESULTS_REPO"], repo_type="dataset", allow_patterns=patterns,
                      local_dir=str(ROOT), token=os.environ["HF_TOKEN"])
    print(f"[store] fetched {patterns}")


@retry(on=(Exception,), tries=3, backoff=5.0, label="push results")
def push(profile: str, message: Optional[str] = None, shard: Optional[str] = None) -> None:
    """Upload the results folder. With `shard`, only files whose path names that dataset
    (e.g. C1/ieee/..., cases/ieee_val.jsonl, scores/all_scores_ieee.csv), so parallel
    workers on different datasets never overwrite each other's files."""
    if not enabled():
        return
    rd = ROOT / results_dir(profile)
    if not rd.exists():
        return
    _api().upload_folder(folder_path=str(rd), path_in_repo=rd.name,
                         repo_id=os.environ["HF_RESULTS_REPO"], repo_type="dataset",
                         allow_patterns=[f"*{shard}*", "logs/sessions/*"] if shard else None,
                         ignore_patterns=["latency_runs/**", "pilot/**/graph*"],
                         commit_message=message or f"results from {worker_id()}")
    print(f"[store] pushed {rd.name}/" + (f" (shard {shard})" if shard else ""))


@retry(on=(Exception,), tries=3, backoff=5.0, label="push logs")
def push_logs(profile: str, message: str = "logs") -> None:
    """Upload only session logs and model-server log tails (unique names; never overwrites results)."""
    if not enabled():
        return
    rd = ROOT / results_dir(profile)
    if not (rd / "logs").exists():
        return
    _api().upload_folder(folder_path=str(rd), path_in_repo=rd.name,
                         repo_id=os.environ["HF_RESULTS_REPO"], repo_type="dataset",
                         allow_patterns=["logs/sessions/*", "logs/ollama_*"],
                         commit_message=f"{message} ({worker_id()})")


@retry(on=(Exception,), tries=3, backoff=5.0, label="archive log")
def append_log(remote: str, text: str) -> None:
    """Append (masked) text to a log file in the HF store, e.g. logs/scheduler/final/2026-10-04.log.
    Outside the results folder, so no worker push can overwrite it."""
    if not enabled() or not text.strip():
        return
    from src.obs.log import mask
    old = ""
    try:
        from huggingface_hub import hf_hub_download
        old = Path(hf_hub_download(os.environ["HF_RESULTS_REPO"], remote, repo_type="dataset",
                                   token=os.environ["HF_TOKEN"], force_download=True)).read_text()
    except Exception as exc:
        if not _is_missing(exc):
            raise
    with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False, encoding="utf-8") as fh:
        fh.write(old + mask(text if text.endswith("\n") else text + "\n"))
    _api().upload_file(path_or_fileobj=fh.name, path_in_repo=remote, repo_id=os.environ["HF_RESULTS_REPO"],
                       repo_type="dataset", commit_message=f"log: {remote}")


@retry(on=(Exception,), tries=2, backoff=5.0, label="beat")
def beat(profile: str, shard: str, lease_key: str, live: dict) -> None:
    """Heartbeat the shard lease AND publish live progress in ONE commit (HF rate limits)."""
    if not enabled():
        return
    from huggingface_hub import CommitOperationAdd
    ctl = read_control(lease_key)
    if (ctl.get("lease") or {}).get("holder") not in (None, worker_id()):
        return
    ctl.setdefault("lease", {})
    ctl["lease"].update({"holder": worker_id(), "heartbeat": _now().isoformat()})
    ctl["progress"] = live.get("progress", ctl.get("progress", 0))
    live = {**live, "worker": worker_id(), "pushed": _now().isoformat()}
    ops = [CommitOperationAdd(f"control/{lease_key}.json", json.dumps(ctl, indent=2).encode()),
           CommitOperationAdd(f"live/{profile}/{shard}.json", json.dumps(live, indent=1).encode())]
    _api().create_commit(os.environ["HF_RESULTS_REPO"], repo_type="dataset", operations=ops,
                         commit_message=f"beat {shard} ({worker_id()})")


@retry(on=(Exception,), tries=2, backoff=5.0, label="live file")
def put_live(profile: str, shard: str, data: dict) -> None:
    """Small live-progress file for the dashboard: live/<profile>/<shard>.json."""
    if not enabled():
        return
    data = {**data, "worker": worker_id(), "pushed": _now().isoformat()}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
        json.dump(data, fh, indent=1)
    _api().upload_file(path_or_fileobj=fh.name, path_in_repo=f"live/{profile}/{shard}.json",
                       repo_id=os.environ["HF_RESULTS_REPO"], repo_type="dataset",
                       commit_message=f"live {shard} ({worker_id()})")


def cases_logged(profile: str) -> int:
    rd = ROOT / results_dir(profile)
    return sum(sum(1 for _ in f.open()) for f in rd.glob("*/*/seed*.jsonl")) if rd.exists() else 0


def progress(profile: str) -> int:
    """Progress measure shared by every worker: cases logged + 1000 x stages done."""
    from src.obs.state import load_state
    stages = len(load_state(ROOT / results_dir(profile)))
    return cases_logged(profile) + 1000 * stages


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["pull", "push", "status", "acquire", "heartbeat", "release",
                                       "archive-log"])
    ap.add_argument("--file", default=None, help="archive-log: local log file to append")
    ap.add_argument("--profile", default="iterate")
    ap.add_argument("--gpu-hours", type=float, default=0.0)
    ap.add_argument("--done", action="store_true")
    ap.add_argument("--outcome", default="")
    a = ap.parse_args()
    if a.action == "archive-log":           # scheduler tick log -> logs/scheduler/<profile>/<UTC date>.log
        text = Path(a.file).read_text(errors="replace") if a.file and Path(a.file).exists() else ""
        stamp = _now().strftime("%Y-%m-%dT%H:%M:%SZ")
        append_log(f"logs/scheduler/{a.profile}/{stamp[:10]}.log",
                   f"===== tick {stamp} ({os.environ.get('GITHUB_RUN_ID', 'local')}) =====\n{text}")
        return
    if a.action == "pull":
        pull(a.profile)
    elif a.action == "push":
        push(a.profile)
    elif a.action == "acquire":
        raise SystemExit(0 if acquire(a.profile) else 3)
    elif a.action == "heartbeat":               # periodic: push results + renew lease
        push(a.profile, f"periodic push ({worker_id()})")
        heartbeat(a.profile, progress=progress(a.profile))
    elif a.action == "release":
        push(a.profile, f"session end ({worker_id()}): {a.outcome}")
        release(a.profile, gpu_hours=a.gpu_hours, progress=progress(a.profile),
                last_outcome=a.outcome, **({"done": True} if a.done else {}))
    else:
        print(json.dumps(read_control(a.profile), indent=2))


if __name__ == "__main__":
    main()
