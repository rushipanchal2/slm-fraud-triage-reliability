"""Single append-only registry of every score the project produces.

  results/scores/all_scores.csv   long format: one metric value per row

Columns: recorded_at, stage, dataset, condition, seed, metric, value, git_commit, note

Every stage (data reference model, runs, hardening, latency, faithfulness,
report) appends here, so the thesis results chapter can be rebuilt from one file
and any number can be traced back to the stage and commit that produced it.
A later write for the same (stage, dataset, condition, seed, metric) supersedes
earlier ones; `latest_scores()` returns that de-duplicated view.
"""
from __future__ import annotations

import csv
import math
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Dict, Iterable, Optional

FIELDS = ["recorded_at", "stage", "dataset", "condition", "seed", "metric", "value",
          "git_commit", "note"]
_LOCK = threading.Lock()


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "nogit"


def registry_path(results: Path | str = "results") -> Path:
    """One registry per shard when workers run in parallel (TOPIC1_SHARD), merged at the end."""
    shard = os.environ.get("TOPIC1_SHARD")
    return Path(results) / "scores" / (f"all_scores_{shard}.csv" if shard else "all_scores.csv")


def merge_registries(results: Path | str = "results") -> Path:
    """Append every per-shard registry into all_scores.csv (idempotent: rows de-duplicated)."""
    d = Path(results) / "scores"
    out = d / "all_scores.csv"
    parts = sorted(d.glob("all_scores_*.csv"))
    if not parts:
        return out
    lines, header = [], None
    for p in ([out] if out.exists() else []) + parts:
        rows = p.read_text().splitlines()
        if not rows:
            continue
        header = header or rows[0]
        lines += rows[1:]
    out.write_text("\n".join([header] + list(dict.fromkeys(lines))) + "\n")
    return out


def record_scores(stage: str, dataset: str, condition: str, metrics: Dict[str, object],
                  seed: object = "", results: Path | str = "results", note: str = "") -> int:
    """Append every numeric metric in `metrics`; returns the number of rows written."""
    path = registry_path(results)
    path.parent.mkdir(parents=True, exist_ok=True)
    now, commit = time.strftime("%Y-%m-%dT%H:%M:%S"), git_commit()
    rows = []
    for k, v in metrics.items():
        if isinstance(v, bool):
            v = int(v)
        if not isinstance(v, (int, float)) or (isinstance(v, float) and math.isnan(v)):
            continue
        rows.append({"recorded_at": now, "stage": stage, "dataset": dataset,
                     "condition": condition, "seed": seed, "metric": k, "value": v,
                     "git_commit": commit, "note": note})
    with _LOCK:
        new = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            if new:
                w.writeheader()
            w.writerows(rows)
    return len(rows)


def latest_scores(results: Path | str = "results"):
    """De-duplicated view: the most recent value per (stage, dataset, condition, seed, metric)."""
    import pandas as pd
    path = registry_path(results)
    if not path.exists():
        return pd.DataFrame(columns=FIELDS)
    df = pd.read_csv(path, dtype={"seed": str})
    key = ["stage", "dataset", "condition", "seed", "metric"]
    return df.drop_duplicates(key, keep="last").reset_index(drop=True)
