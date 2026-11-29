"""Fault lab: build a sandbox config from a few choices and run it on the MOCK model.

Every file this module writes resolves inside results_ui/ (guarded + tested). The runner itself is
the unchanged `run_experiment.py`, called in a subprocess with --mock and --out-root results_ui/sims/<id>.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterator, List, Optional

import yaml

from ui.data import ROOT, SIMS, UI_OUT

CASES_DIR = ROOT / "data" / "cases_smoke"
SMOKE = ROOT / "results_smoke"
TOPOLOGIES = {"Single": "single", "Linear": "linear", "Orchestrator": "orchestrator"}
FAULTS = {"none": "No fault", "a": "(a) Bad prompt", "b": "(b) Lost / garbled message",
          "c": "(c) Corrupted risk score", "d": "(d) Skipped step"}
WATCHDOGS = {"none": "None", "sage": "GNN watchdog (GraphSAGE)", "gcn": "GNN watchdog (GCN)"}


def spawn_args() -> dict:
    """Popen options that let Python use posix_spawn instead of fork.

    On macOS, fork() inside the multi-threaded Streamlit server segfaults in Network.framework's
    at-fork handler (child exits with -11). Python only uses posix_spawn when close_fds is False
    and cwd is unset, so cwd is passed only when the server was not started from the repo root.
    """
    return {"close_fds": False, **({} if Path.cwd().resolve() == ROOT.resolve() else {"cwd": ROOT})}


class SandboxError(ValueError):
    pass


def guard(path: Path) -> Path:
    """Refuse any UI write outside results_ui/."""
    p = Path(path).resolve()
    if not p.is_relative_to(UI_OUT.resolve()):
        raise SandboxError(f"UI writes only under results_ui/, refused: {p}")
    return p


def condition_name(topology: str, fault: str, watchdog: str) -> str:
    if topology == "single":
        return "C0"
    if topology == "orchestrator":
        return "O1" if fault == "none" else f"O2{fault}"
    if fault == "none":
        return "C1"
    return f"C3{fault}" if watchdog != "none" else f"C2{fault}"


def validate(topology: str, fault: str, watchdog: str) -> Optional[str]:
    if topology == "single" and fault != "none":
        return "A single model has no hand-offs to break: pick Linear or Orchestrator to inject a fault."
    if watchdog != "none" and topology != "linear":
        return "The GNN watchdog guards the linear pipeline only (as in the thesis design)."
    if watchdog != "none" and fault == "none":
        return "Pick a fault for the watchdog to catch."
    return None


def checkpoint(arch: str) -> Path:
    return SMOKE / "hardening" / "mock" / f"gnn_{arch}.pt"


def sandbox_ready(watchdog: str = "none") -> Optional[str]:
    """None when ready, else what is missing."""
    if not (CASES_DIR / "mock_test.jsonl").exists():
        return "mock case set (data/cases_smoke)"
    if watchdog != "none" and not checkpoint(watchdog).exists():
        return f"mock watchdog checkpoint ({checkpoint(watchdog).relative_to(ROOT)})"
    return None


def plan(topology: str, fault: str, watchdog: str, rate: float) -> List[Dict]:
    """The conditions one simulation runs: the clean baseline, the faulted run, and (with a
    watchdog) the same fault without it, so the page can show damage and recovery."""
    def cfg(f, w):
        cond = condition_name(topology, f, w)
        c = {"condition": cond, "dataset": "mock", "topology": topology,
             "cases": str(CASES_DIR / "mock_test.jsonl"), "model_ref": "primary",
             "fault": {"class": f, "rate": rate if f != "none" else 0.0},
             "hardening": "gnn" if w != "none" else "none"}
        if w != "none":
            c["hardening_checkpoint"] = str(checkpoint(w))
        return c
    val = cfg("none", "none")
    val.update(condition=val["condition"] + "val", cases=str(CASES_DIR / "mock_val.jsonl"))
    runs = [val, cfg("none", "none")]          # clean validation run first: fixes the threshold, as the thesis does
    if fault != "none":
        if watchdog != "none":
            runs.append(cfg(fault, "none"))
        runs.append(cfg(fault, watchdog))
    return runs


def new_run(name: str, settings: Dict) -> Path:
    rid = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    d = guard(SIMS / rid)
    d.mkdir(parents=True, exist_ok=True)
    meta = {"id": rid, "name": name or rid, "created": dt.datetime.now().isoformat(timespec="seconds"),
            "settings": settings, "status": "running", "mock": True}
    guard(d / "run.json").write_text(json.dumps(meta, indent=2))
    return d


def run(run_dir: Path, configs: List[Dict], n_cases: int, seeds: List[int]) -> Iterator[str]:
    """Run each config with the unchanged runner on the mock model; yields log lines."""
    run_dir = guard(run_dir)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")])}
    ok = True
    for c in configs:
        cpath = guard(run_dir / "configs" / f"{c['condition']}.yaml")
        cpath.parent.mkdir(parents=True, exist_ok=True)
        cpath.write_text(yaml.safe_dump({**c, "seeds": seeds}, sort_keys=False))
        cmd = [sys.executable, str(ROOT / "run_experiment.py"), "--config", str(cpath), "--mock",
               "--limit", str(n_cases), "--seeds", ",".join(map(str, seeds)),
               "--out-root", str(run_dir), "--workers", "4", "--no-embed"]
        yield f"▶ {c['condition']} ({c['topology']}, fault {c['fault']['class']}, watchdog {c['hardening']})"
        p = subprocess.run(cmd, **spawn_args(), env=env, capture_output=True, text=True)
        tail = (p.stdout + p.stderr).strip().splitlines()[-3:]
        yield from ("   " + t for t in tail)
        ok &= p.returncode == 0
    meta = json.loads((run_dir / "run.json").read_text())
    meta["status"] = "done" if ok else "failed"
    meta["conditions"] = [c["condition"] for c in configs]
    guard(run_dir / "run.json").write_text(json.dumps(meta, indent=2))


def prepare_sandbox() -> Iterator[str]:
    """Build the mock case set + watchdog checkpoints with the smoke profile (writes results_smoke/
    and data/cases_smoke/ only: the same mock folders CI uses; never thesis results)."""
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")])}
    for cmd in ([sys.executable, "pipeline.py", "--stage", "all", "--profile", "smoke", "--results", "results_smoke"],
                [sys.executable, "-m", "src.analysis.run", "--profile", "smoke", "--results", "results_smoke",
                 "--out", "results_smoke/analysis", "--n-boot", "200"]):
        yield "▶ " + " ".join(cmd[1:])
        p = subprocess.run(cmd, **spawn_args(), env=env, capture_output=True, text=True)
        yield from ("   " + t for t in (p.stdout + p.stderr).strip().splitlines()[-3:])
        if p.returncode:
            yield "✖ failed"
            return
    yield "✔ sandbox ready"


def save_preset(name: str, settings: Dict) -> Path:
    p = guard(UI_OUT / "presets.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    presets = load_presets()
    presets[name] = settings
    p.write_text(json.dumps(presets, indent=2))
    return p


def load_presets() -> Dict[str, Dict]:
    p = UI_OUT / "presets.json"
    try:
        return json.loads(p.read_text()) if p.exists() else {}
    except ValueError:
        return {}


def delete_run(rid: str) -> None:
    import shutil
    d = guard(SIMS / rid)
    if d.parent != SIMS.resolve() or not (d / "run.json").exists():
        raise SandboxError(f"not a simulation folder: {d}")
    shutil.rmtree(d)


# ------------------------------------------------------------------ E5: background jobs with cancel
import threading  # noqa: E402


class Job:
    """Runs a list of (out_dir, configs) steps in a thread; cancel() stops the current subprocess."""

    def __init__(self, run_dir: Path, steps: List[tuple], n_cases: int, seeds: List[int]):
        self.run_dir, self.steps, self.n, self.seeds = guard(run_dir), steps, n_cases, seeds
        self.total = sum(len(c) for _, c in steps)
        self.done, self.log, self.status = 0, [], "running"
        self._proc: Optional[subprocess.Popen] = None
        self._cancel = threading.Event()
        self.thread = threading.Thread(target=self._go, daemon=True, name=f"sim-{run_dir.name}")
        self.thread.start()

    def cancel(self) -> None:
        self._cancel.set()
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()

    def _go(self) -> None:
        env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")])}
        ok = True
        for out_dir, configs in self.steps:
            out_dir = guard(out_dir)
            for c in configs:
                if self._cancel.is_set():
                    break
                cpath = guard(out_dir / "configs" / f"{c['condition']}.yaml")
                cpath.parent.mkdir(parents=True, exist_ok=True)
                cpath.write_text(yaml.safe_dump({**c, "seeds": self.seeds}, sort_keys=False))
                cmd = [sys.executable, str(ROOT / "run_experiment.py"), "--config", str(cpath), "--mock",
                       "--limit", str(self.n), "--seeds", ",".join(map(str, self.seeds)),
                       "--out-root", str(out_dir), "--workers", "4", "--no-embed"]
                self.log.append(f"▶ {out_dir.name}/{c['condition']} (fault {c['fault']['class']} at "
                                f"{c['fault']['rate']:.0%}, watchdog {c['hardening']})")
                self._proc = subprocess.Popen(cmd, **spawn_args(), env=env, stdout=subprocess.PIPE,
                                              stderr=subprocess.STDOUT, text=True)
                out, _ = self._proc.communicate()
                self.log += ["   " + t for t in (out or "").strip().splitlines()[-2:]]
                ok &= self._proc.returncode == 0
                self.done += 1
        self.status = "cancelled" if self._cancel.is_set() else ("done" if ok else "failed")
        meta = json.loads((self.run_dir / "run.json").read_text())
        meta["status"] = self.status
        meta["conditions"] = sorted({c["condition"] for _, cs in self.steps for c in cs})
        guard(self.run_dir / "run.json").write_text(json.dumps(meta, indent=2))


SWEEP_RATES = [0.0, 0.25, 0.5, 0.75, 1.0]


def sweep_steps(run_dir: Path, topology: str, fault: str, watchdog: str) -> List[tuple]:
    """Baseline + validation once, then the faulted (and watchdog) runs at each fault rate."""
    base = plan(topology, fault, watchdog, 0.5)
    steps = [(run_dir, base[:2])]
    for r in SWEEP_RATES:
        steps.append((run_dir / f"rate_{int(r * 100):03d}", plan(topology, fault, watchdog, r)[2:]))
    return steps
