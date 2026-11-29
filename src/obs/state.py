"""Pipeline stage state, split per dataset so parallel workers never write the same file.

  results/pipeline_state_<ds>.json   {"<stage>:<ds>": {"status": "done", ...}}
  results/pipeline_state.json        legacy single file (read, never written by new code)

`load_state` merges both, so runs started before the split keep their progress.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

from src.obs.guard import atomic_write_text


def load_state(results: Path | str) -> Dict[str, dict]:
    results = Path(results)
    state: Dict[str, dict] = {}
    for p in [results / "pipeline_state.json", *sorted(results.glob("pipeline_state_*.json"))]:
        if p.exists():
            try:
                state.update(json.loads(p.read_text()))
            except ValueError:                 # written atomically since v5.1; warn, never guess
                print(f"[state] WARNING {p.name} is not valid JSON; its stages count as not done")
    return state


def mark_done(results: Path | str, stage: str, ds: str, **info) -> None:
    p = Path(results) / f"pipeline_state_{ds}.json"
    cur = json.loads(p.read_text()) if p.exists() else {}
    cur[f"{stage}:{ds}"] = {"status": "done", **info}
    atomic_write_text(p, json.dumps(cur, indent=2))


def stages_done(results: Path | str, ds: str | None = None) -> list:
    return sorted(k for k, v in load_state(results).items()
                  if v.get("status") == "done" and (ds is None or k.endswith(f":{ds}")))
