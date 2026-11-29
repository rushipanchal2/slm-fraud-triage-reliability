"""Shared failure-handling helpers (robustness plan §6).

  atomic_write_text   write tmp + fsync + os.replace: a killed session never leaves half a JSON file
  retry               retry ONLY the listed exception types, with backoff; re-raise the last one
  never_raises        telemetry wrapper: log a warning, count the failure, return a default

Deliberately not used on the model-call path (LLMClient._raw_call / json_call): its retry and
abstention behaviour is pre-registered and stays exactly as it is.
"""
from __future__ import annotations

import functools
import os
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Callable, Optional, Tuple, Type

FAILURES: Counter = Counter()          # never_raises failures by event name (read by the keepalive)


def atomic_write_text(path: Path | str, text: str, encoding: str = "utf-8") -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding=encoding) as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def retry(on: Tuple[Type[BaseException], ...] = (Exception,), tries: int = 3, backoff: float = 2.0,
          max_s: float = 60.0, sleep: Optional[Callable[[float], None]] = None, label: str = ""):
    """Retry the call on the listed exception types only; anything else propagates at once."""
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*a, **k):
            for attempt in range(1, tries + 1):
                try:
                    return fn(*a, **k)
                except on as exc:
                    if attempt == tries:
                        raise
                    wait = min(max_s, backoff ** attempt)
                    print(f"[retry] {label or fn.__name__}: {type(exc).__name__} "
                          f"(attempt {attempt}/{tries}); again in {wait:.0f} s", flush=True)
                    (sleep or time.sleep)(wait)
        return wrapper
    return deco


def never_raises(event: str, default=None):
    """For telemetry only (notifications, dashboards, live files): a failure must never stop a run."""
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*a, **k):
            try:
                out = fn(*a, **k)
                FAILURES[event] = 0                 # consecutive-failure counter
                return out
            except Exception as exc:
                FAILURES[event] += 1
                print(f"[{event}] WARNING {type(exc).__name__}: {str(exc)[:200]} "
                      f"({FAILURES[event]} in a row)", flush=True)
                return default
        return wrapper
    return deco
