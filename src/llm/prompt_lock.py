"""Prompt regression guard (proposal §7.10; Handbook v3 §4.2, pure-Python option).

Every prompt template is SHA-256 hashed into prompts.lock.json.  The test suite
fails if a prompt drifts without the lock being regenerated, and every run's
meta.json records the hashes, so a reported number is always traceable to the
exact prompt text that produced it.

  python -m src.llm.prompt_lock            # check
  python -m src.llm.prompt_lock --update   # regenerate after an intended change
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict

PROMPT_DIR = Path(__file__).resolve().parent / "prompts"
LOCK = Path(__file__).resolve().parent / "prompts.lock.json"


def prompt_hashes() -> Dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(PROMPT_DIR.glob("*.txt"))}


def check() -> Dict[str, str]:
    """Return {file: problem} for every prompt that differs from the lock."""
    locked = json.loads(LOCK.read_text()) if LOCK.exists() else {}
    current = prompt_hashes()
    problems = {}
    for name in sorted(set(locked) | set(current)):
        if name not in current:
            problems[name] = "missing"
        elif name not in locked:
            problems[name] = "not in lock"
        elif locked[name] != current[name]:
            problems[name] = "changed"
    return problems


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--update", action="store_true")
    args = ap.parse_args()
    if args.update:
        LOCK.write_text(json.dumps(prompt_hashes(), indent=2) + "\n")
        print(f"wrote {LOCK}")
        return
    problems = check()
    for name, why in problems.items():
        print(f"  {name}: {why}")
    print("prompt lock OK" if not problems else "prompt lock FAILED")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
