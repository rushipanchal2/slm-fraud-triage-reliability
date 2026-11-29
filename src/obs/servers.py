"""Model-server watchdog for the Kaggle worker (robustness plan E13, E11).

  heal(servers)        restart any `ollama serve` that stopped answering (OOM, CUDA error), same env
  save_logs(...)       copy the tail of each server log into the results folder (pushed with the shard)

Called by kaggle/worker.py before each stage attempt, so the in-session stage retry after an exit 76
runs against a live server instead of failing again. Neither function can raise into the worker.
A restarted server serves the same pulled weights; nothing about the calls changes.
"""
from __future__ import annotations

import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Callable, Dict, List


def alive(port: int, timeout: float = 2.0) -> bool:
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{port}/api/tags", timeout=timeout)
        return True
    except Exception:
        return False


def heal(servers: List[Dict], wait_s: int = 90, popen: Callable = subprocess.Popen,
         probe: Callable[[int], bool] = alive, sleep: Callable[[float], None] = time.sleep) -> List[int]:
    """servers: [{"gpu", "port", "env", "log"}]. Returns the GPUs whose server was restarted."""
    restarted = []
    for s in servers:
        try:
            if probe(s["port"]):
                continue
            print(f"[watchdog] model server on GPU {s['gpu']} (port {s['port']}) is down; restarting", flush=True)
            popen(["ollama", "serve"], env=s["env"], stdout=open(s["log"], "a"), stderr=subprocess.STDOUT)
            for _ in range(wait_s):
                if probe(s["port"]):
                    restarted.append(s["gpu"])
                    print(f"[watchdog] GPU {s['gpu']} server back", flush=True)
                    break
                sleep(1)
            else:
                print(f"[watchdog] GPU {s['gpu']} server did not come back within {wait_s} s", flush=True)
        except Exception as exc:
            print(f"[watchdog] WARNING {type(exc).__name__}: {exc}", flush=True)
    return restarted


def save_logs(servers: List[Dict], dest: Path | str, shard: str, lines: int = 200) -> None:
    for s in servers:
        try:
            src = Path(s["log"])
            if not src.exists():
                continue
            tail = src.read_text(errors="replace").splitlines()[-lines:]
            out = Path(dest) / f"ollama_{shard}_gpu{s['gpu']}.log"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text("\n".join(tail) + "\n")
        except Exception as exc:
            print(f"[watchdog] could not save server log: {type(exc).__name__}", flush=True)
