"""Tolerant reading of the per-case result files (robustness plan E3, V3).

A session killed mid-write can leave a torn last line, and a lease collision can write a case
twice. Every reader of `seed*.jsonl` goes through `read_rows`, so a bad line is skipped and
counted instead of crashing a report, and only the FIRST row per case_id is kept.
`repair_tail` is called by the runner before it appends, so a fragment never swallows a new case.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


def read_rows(path: Path | str, drop: Iterable[str] = (), dedup: bool = True
              ) -> Tuple[List[dict], Dict[str, int]]:
    """Rows of one JSONL file + stats {bad, dup, dup_conflict}. Missing file -> ([], zeros)."""
    path = Path(path)
    stats = {"bad": 0, "dup": 0, "dup_conflict": 0}
    if not path.exists():
        return [], stats
    rows: List[dict] = []
    first: Dict[str, dict] = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except ValueError:
                stats["bad"] += 1
                continue
            if not isinstance(r, dict) or "case_id" not in r:
                stats["bad"] += 1
                continue
            cid = r["case_id"]
            if dedup and cid in first:
                stats["dup"] += 1
                if first[cid].get("pred") != r.get("pred"):
                    stats["dup_conflict"] += 1
                continue
            for k in drop:
                r.pop(k, None)
            first[cid] = r
            rows.append(r)
    return rows, stats


def repair_tail(path: Path | str) -> int:
    """Cut a torn last line (no trailing newline). Returns the number of bytes removed."""
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return 0
    with path.open("rb+") as fh:
        size = fh.seek(0, 2)
        fh.seek(size - 1)
        if fh.read(1) == b"\n":
            return 0
        # walk back to the last newline (files are small enough to scan in blocks)
        pos, block = size, 65536
        cut = 0
        while pos > 0:
            start = max(0, pos - block)
            fh.seek(start)
            chunk = fh.read(pos - start)
            i = chunk.rfind(b"\n")
            if i != -1:
                cut = start + i + 1
                break
            pos = start
        fh.seek(cut)
        try:                                   # complete row, only the newline missing: keep it
            json.loads(fh.read(size - cut))
            fh.seek(size)
            fh.write(b"\n")
            return 0
        except ValueError:
            fh.truncate(cut)
            return size - cut
