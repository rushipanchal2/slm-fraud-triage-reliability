"""Run monitoring: structured logging, heartbeats, alerts, GPU sampling.

Every experiment run gets
  results/logs/<condition>_<dataset>.log       human-readable log (also to console)
  results/monitor/<condition>_<dataset>.json   heartbeat, rewritten every N cases

`python colab/monitor.py` renders all heartbeats as one live table, so a long
Colab sweep can be watched from a second cell without reading log files.

Alert thresholds come from the Handbook v3 gates: parse-fail above 5% fails the
P3 gate; a rising abstention rate means formatting breakage is masquerading as
accuracy loss; consecutive server errors usually mean the model server died.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import threading
import time
import traceback
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional

from src.obs.guard import atomic_write_text, never_raises
from src.obs.log import MaskSecrets, UTCFormatter, event

PARSE_FAIL_ALERT = 0.05
ABSTAIN_ALERT = 0.10
WINDOW = 100
COLLAPSE_DISTINCT = 5          # V9: fewer distinct probabilities than this over a full window
SKEW = 0.95                    # V9: predicted-positive share above SKEW or below 1 - SKEW
ERROR_EVENTS_PER_TYPE = 20     # case_error events kept per exception type (then counted only)


def setup_logger(name: str, log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)                 # file gets DEBUG (tracebacks); console INFO
    logger.propagate = False
    if not logger.handlers:
        fmt = UTCFormatter()
        fh = logging.FileHandler(log_path, encoding="utf-8")
        fh.setFormatter(fmt)
        fh.setLevel(logging.DEBUG)
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        sh.setLevel(logging.INFO)
        for h in (fh, sh):
            h.addFilter(MaskSecrets())
            logger.addHandler(h)
    return logger


@never_raises("gpu_stats", default=None)
def gpu_stats() -> Optional[Dict[str, float]]:
    """One nvidia-smi sample, or None on a machine without an NVIDIA GPU (telemetry: never raises)."""
    if not shutil.which("nvidia-smi"):
        return None
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
         "--format=csv,noheader,nounits"], timeout=5).decode().strip().splitlines()[0]
    util, used, total = (float(x) for x in out.split(","))
    return {"gpu_util_pct": util, "gpu_mem_used_mb": used, "gpu_mem_total_mb": total}


class RunMonitor:
    """Thread-safe progress tracker for one (condition, dataset) run."""

    def __init__(self, condition: str, dataset: str, out_root: Path, total: int,
                 every: int = 25):
        self.condition, self.dataset = condition, dataset
        self.total, self.every = total, every
        tag = f"{condition}_{dataset}"
        self.log = setup_logger(f"run.{tag}", Path(out_root) / "logs" / f"{tag}.log")
        self.out_root = Path(out_root)
        self.err_types: Dict[str, int] = {}
        self.quality: deque = deque(maxlen=WINDOW)       # (prob, pred) for the V9 sanity check
        self.hb_path = Path(out_root) / "monitor" / f"{tag}.json"
        self.hb_path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.t0 = time.perf_counter()
        self.done = 0
        self.calls = 0
        self.errors_in_row = 0
        self.n_errors = 0
        self.window: deque = deque(maxlen=WINDOW)
        self.alerts: List[str] = []
        self.seed = None

    def start_seed(self, seed: int, already: int, todo: int) -> None:
        self.seed = seed
        self.log.info(f"seed {seed}: {already} done, {todo} to run")

    def record(self, res: dict) -> None:
        with self.lock:
            self.done += 1
            self.calls += res.get("n_calls", 0)
            self.errors_in_row = 0
            self.window.append((bool(res.get("parse_fail")), bool(res.get("abstained")),
                                float(res.get("latency_s", 0.0))))
            try:
                self.quality.append((round(float(res.get("prob", 0.5)), 4), int(res.get("pred", 0))))
            except (TypeError, ValueError):
                pass
            if self.done % self.every == 0 or self.done == self.total:
                self._heartbeat()

    def error(self, case_id: str, exc: Exception) -> None:
        with self.lock:
            self.n_errors += 1
            self.errors_in_row += 1
            name = type(exc).__name__
            self.log.error(f"case {case_id} failed: {name}: {exc}")
            n = self.err_types[name] = self.err_types.get(name, 0) + 1
            tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
            self.log.debug(f"traceback for case {case_id}:\n{tb}")          # file only
            if n <= ERROR_EVENTS_PER_TYPE:
                event(self.out_root, "case_error", condition=self.condition, dataset=self.dataset,
                      seed=self.seed, case_id=case_id, type=name, msg=str(exc)[:200], nth_of_type=n)
            if self.errors_in_row >= 3:
                self._alert("3+ consecutive case failures -- is the model server still up?",
                            "info")

    def _alert(self, msg: str, level: str = "action") -> None:
        if msg not in self.alerts:
            self.alerts.append(msg)
            self.log.warning(f"ALERT {msg}")
            if os.environ.get("TOPIC1_NOTIFY_ALERTS", "1") == "1":
                from src.obs.notify import notify
                notify(f"{self.condition}/{self.dataset}: {msg}", level)

    def _heartbeat(self, final: bool = False) -> None:
        el = time.perf_counter() - self.t0
        n = len(self.window) or 1
        pf = sum(w[0] for w in self.window) / n
        ab = sum(w[1] for w in self.window) / n
        lat = sorted(w[2] for w in self.window)
        if len(self.window) >= 25 and pf > PARSE_FAIL_ALERT:
            self._alert(f"parse-fail {pf:.1%} > {PARSE_FAIL_ALERT:.0%} (HB v3 P3 gate)")
        if len(self.window) >= 25 and ab > ABSTAIN_ALERT:
            self._alert(f"abstention {ab:.1%} > {ABSTAIN_ALERT:.0%}")
        self._quality_check()
        rate = self.done / el if el > 0 else 0.0
        hb = {"condition": self.condition, "dataset": self.dataset, "seed": self.seed,
              "done": self.done, "total": self.total,
              "pct": round(100 * self.done / max(self.total, 1), 1),
              "elapsed_min": round(el / 60, 2),
              "eta_min": round((self.total - self.done) / rate / 60, 1) if rate else None,
              "cases_per_s": round(rate, 3), "calls_per_s": round(self.calls / el, 3) if el else 0,
              "rolling_parse_fail": round(pf, 4), "rolling_abstention": round(ab, 4),
              "rolling_latency_median_s": lat[len(lat) // 2] if lat else None,
              "errors": self.n_errors, "alerts": self.alerts,
              "status": "finished" if final else "running",
              "updated": time.strftime("%Y-%m-%dT%H:%M:%S")}
        g = gpu_stats()
        if g:
            hb.update(g)
        atomic_write_text(self.hb_path, json.dumps(hb, indent=2))
        self.log.info(f"{self.done}/{self.total} ({hb['pct']}%)  {hb['calls_per_s']} calls/s  "
                      f"parse_fail={pf:.1%} abstain={ab:.1%}  ETA {hb['eta_min']} min")

    def _quality_check(self) -> None:
        """V9: output collapse (iterate #1 showed 4-6 distinct probabilities, 81-98% flagged).
        Informational only: logged + event, no notification, nothing about the run changes."""
        if len(self.quality) < WINDOW:
            return
        distinct = len({p for p, _ in self.quality})
        pos = sum(y for _, y in self.quality) / len(self.quality)
        msgs = []
        if distinct < COLLAPSE_DISTINCT:
            msgs.append(("quality: collapsed probabilities",
                         f"only {distinct} distinct probabilities in the last {WINDOW} cases"))
        if pos > SKEW or pos < 1 - SKEW:
            msgs.append(("quality: skewed predictions", f"{pos:.0%} predicted fraud in the last {WINDOW} cases"))
        for key, m in msgs:
            if key not in self.alerts:                     # once per run
                self.alerts.append(key)
                self.log.warning(f"QUALITY {m} (informational; see ITERATE_1_REVIEW)")
                event(self.out_root, "quality_warning", condition=self.condition,
                      dataset=self.dataset, seed=self.seed, detail=m)

    def finish(self) -> dict:
        with self.lock:
            self._heartbeat(final=True)
            el = time.perf_counter() - self.t0
            summary = {"cases": self.done, "calls": self.calls, "minutes": el / 60,
                       "calls_per_s": self.calls / el if el else 0.0, "errors": self.n_errors}
            self.log.info(f"DONE {self.condition}/{self.dataset}: {self.calls} calls in "
                          f"{el/60:.1f} min = {summary['calls_per_s']:.2f} calls/s")
            return summary
