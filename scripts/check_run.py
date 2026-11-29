"""Read-only run health check (robustness plan WP-0): prompt truncation, output truncation, store size.

  python scripts/check_run.py --results results_final          # local results folder
  python scripts/check_run.py --profile final --hf             # download seed files from the HF store

V7  Ollama runs with a 4,096-token context and cuts longer prompts without an error. Two signals per
    turn: the prompt tokens the server reports (`in_tok`, a pile-up just under the ceiling means
    truncation) and the prompt length estimated from the stored input text (chars x a tokens-per-char
    ratio calibrated on short turns, plus the system prompt). A turn is "over" if the estimate
    exceeds the context.
V8  Output truncation: `out_tok` at the `max_tokens` cap.
R1  Size of the HF results store per top-level folder.

Prints counts and shares only (no case text). Changes nothing.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.truncation import collect, render, summarise   # noqa: E402,F401


def store_size() -> str:
    """R1: bytes per top-level folder of the HF results store (current version)."""
    from huggingface_hub import HfApi
    api = HfApi(token=os.environ["HF_TOKEN"])
    sizes: Dict[str, int] = defaultdict(int)
    for f in api.list_repo_tree(os.environ["HF_RESULTS_REPO"], repo_type="dataset", recursive=True):
        if getattr(f, "size", None):
            sizes[f.path.split("/")[0]] += f.size
    lines = [f"  {k}/: {v / 1e6:,.1f} MB" for k, v in sorted(sizes.items())]
    return "## HF store size (current files)\n" + "\n".join(lines) + f"\n  total: {sum(sizes.values()) / 1e9:.2f} GB"


def download(profile: str) -> Path:
    from huggingface_hub import snapshot_download
    from src.obs.store import results_dir
    rd = results_dir(profile)
    d = Path(snapshot_download(os.environ["HF_RESULTS_REPO"], repo_type="dataset",
                               token=os.environ["HF_TOKEN"], allow_patterns=[f"{rd}/*/*/seed*.jsonl"]))
    return d / rd


def main(argv: Optional[List[str]] = None) -> Dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=None, help="local results folder")
    ap.add_argument("--profile", default="final")
    ap.add_argument("--hf", action="store_true", help="read the profile's rows from the HF store")
    ap.add_argument("--json", default=None, help="also write the summary here")
    a = ap.parse_args(argv)
    results = download(a.profile) if a.hf else Path(a.results or ROOT / "results")
    max_tokens = int(yaml.safe_load((ROOT / "configs" / "models.yaml").read_text())["primary"]["max_tokens"])
    s = summarise(collect(results), max_tokens)
    print(render(s))
    if a.hf:
        try:
            print(store_size())
        except Exception as exc:                       # size is informative only
            print(f"(store size unavailable: {type(exc).__name__})")
    if a.json:
        Path(a.json).write_text(json.dumps(s, indent=2))
    return s


if __name__ == "__main__":
    main()
