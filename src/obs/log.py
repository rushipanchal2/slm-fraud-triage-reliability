"""Logging helpers (robustness plan §5): secret masking, UTC timestamps, a JSON-lines event log.

  MaskSecrets      logging.Filter: hides the values of known secret env vars and `https://user@` URLs
  UTCFormatter     ISO-8601 UTC timestamps (Kaggle, GitHub and the laptop disagree on local time)
  event(...)       one JSON line in <results>/events/<shard>.jsonl, e.g. stage_done, case_error

The event file name contains the shard (dataset), so the worker's shard push uploads it with the
results. Events carry names, counts and ids only -- never case text, scores or credentials.
Nothing here can raise into a run.
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Optional

SECRET_KEYS = ("HF_TOKEN", "GH_TOKEN", "KAGGLE_API_TOKEN", "KAGGLE_KEY", "TELEGRAM_BOT_TOKEN",
               "SMTP_PASS", "TWILIO_TOKEN", "DISCORD_WEBHOOK_URL", "SLACK_WEBHOOK_URL")
_URL_CRED = re.compile(r"https://[^@/\s]+@")
_lock = threading.Lock()


def mask(text: str) -> str:
    text = _URL_CRED.sub("https://***@", text)
    for k in SECRET_KEYS:
        v = os.environ.get(k)
        if v and len(v) > 6:
            text = text.replace(v, "***")
    return text


class MaskSecrets(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
            masked = mask(msg)
            if masked != msg:
                record.msg, record.args = masked, ()
        except Exception:
            pass
        return True


class UTCFormatter(logging.Formatter):
    converter = time.gmtime

    def __init__(self, fmt: str = "%(asctime)s %(levelname)-7s %(message)s"):
        super().__init__(fmt, "%Y-%m-%dT%H:%M:%SZ")


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def event(results: Path | str, name: str, shard: Optional[str] = None, **fields) -> None:
    """Append one event; never raises (telemetry)."""
    try:
        shard = shard or os.environ.get("TOPIC1_SHARD") or "main"
        rec = {"ts": utc_now(), "event": name, "worker": os.environ.get("TOPIC1_WORKER", ""),
               "shard": shard, **fields}
        p = Path(results) / "events" / f"{shard}.jsonl"
        line = mask(json.dumps(rec, default=str)) + "\n"
        with _lock:
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open("a", encoding="utf-8") as fh:
                fh.write(line)
    except Exception:
        pass


def save_session_log(src: Path | str, dest: Path | str, max_bytes: int = 20_000_000) -> None:
    """Masked copy of a console log (the last `max_bytes`), for backtracing; never raises."""
    try:
        src, dest = Path(src), Path(dest)
        if not src.exists():
            return
        with src.open("rb") as fh:
            size = fh.seek(0, 2)
            fh.seek(max(0, size - max_bytes))
            text = fh.read().decode("utf-8", errors="replace")
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        tmp.write_text(mask(text), encoding="utf-8")
        os.replace(tmp, dest)
    except Exception:
        pass
