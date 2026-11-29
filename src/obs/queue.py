"""Work queue: parallel free workers (Kaggle, Colab, ...) split a profile by dataset.

Each dataset is a shard with its own lease (control/<profile>.<ds>.json). A worker claims the
first shard that is not done and not held by another worker with a fresh heartbeat, runs every
stage for that dataset only, pushes only that dataset's files (so workers never overwrite each
other), and moves on. When every shard is done, one worker takes the `final` shard: merge the
score registries, write CONCLUSIONS.md + AUDIT.md for all datasets, mark the profile done.

A worker that dies simply stops heart-beating; after store.LEASE_MIN its shard can be claimed
again and resumes from the last pushed case.

Phases (profile key `phases`, decision log 4 Oct "core first"): the unit of work is
(phase, dataset), claimed phase by phase: every dataset's `core` phase before any dataset's `ext`
phase, then `final`. The first phase keeps the plain lease name (control/<profile>.<ds>.json, so
running state, interim analysis and the dashboard are unchanged); later phases use
control/<profile>.<ds>.<phase>.json. TOPIC1_SHARD and pushes stay per dataset. Without `phases`
there is one phase holding every stage (the original behaviour).
"""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Callable, List, Optional, Tuple

from src.obs import store
from src.obs.log import event

FINAL = "final"
LIVE_EVERY_S = 300          # live progress for the dashboard
PUSH_EVERY_S = 20 * 60      # shard results
ALERT_AFTER = 3             # consecutive keepalive failures (15 min) -> one action alert
GIVE_UP_AFTER = 6           # 30 min, before the 45-min lease expiry -> stop after the current stage
CLAIM_TRIES = 5             # store unreachable while claiming: wait and retry, then end the session


def _results(profile: str):
    try:
        return store.ROOT / store.results_dir(profile)
    except Exception:
        return store.ROOT / "results"


def key(profile: str, shard: str) -> str:
    return f"{profile}.{shard}"


def load_phases(profile: str) -> Optional[List[dict]]:
    """`phases` of a profile in configs/profiles.yaml (None = single phase)."""
    import yaml
    prof = yaml.safe_load((Path(__file__).resolve().parents[2] / "configs" / "profiles.yaml")
                          .read_text())[profile]
    return prof.get("phases")


def units(shards: List[str], stages: Optional[List[str]] = None,
          phases: Optional[List[dict]] = None) -> List[Tuple[str, str, List[str]]]:
    """Ordered work units (unit name, dataset, stages): phase-major, so every dataset finishes a
    phase before any dataset starts the next one."""
    if not phases:
        return [(ds, ds, list(stages or [])) for ds in shards]
    out = []
    for i, ph in enumerate(phases):
        for ds in shards:
            out.append((ds if i == 0 else f"{ds}.{ph['name']}", ds, list(ph["stages"])))
    return out


def legacy_busy(profile: str) -> bool:
    """A pre-queue worker (single profile lease) is still running: do not start in parallel."""
    ctl = store.read_control(profile)
    held = (ctl.get("lease") or {}).get("holder")
    return store.lease_is_fresh(ctl) and held not in (None, store.worker_id())


def _confirm(k: str) -> bool:
    """Leases are last-writer-wins: re-read after a pause to settle simultaneous claims."""
    time.sleep(float(os.environ.get("TOPIC1_CLAIM_SETTLE_S", "8")))
    return (store.read_control(k).get("lease") or {}).get("holder") == store.worker_id()


def claimable(profile: str, shards: List[str], me: Optional[str] = None,
              phases: Optional[List[dict]] = None) -> Optional[str]:
    """Which unit this worker could take now (no side effects). `me` = worker id to test as.
    Returns a unit name (a dataset, '<ds>.<phase>' for later phases, or 'final')."""
    me = me or store.worker_id()
    if store.read_control(profile).get("done"):
        return None
    ctl0 = store.read_control(profile)
    if store.lease_is_fresh(ctl0) and (ctl0.get("lease") or {}).get("holder") not in (None, me):
        return None
    pending, phase_of = [], {}
    for i, ph in enumerate(phases or [{}]):
        for ds in shards:
            phase_of[ds if i == 0 else f"{ds}.{ph['name']}"] = i
    for unit, i in phase_of.items():
        if pending and i > min(phase_of[u] for u in pending):
            break                                  # a later phase waits until the earlier one is done
        c = store.read_control(key(profile, unit))
        if c.get("done"):
            continue
        pending.append(unit)
        held = (c.get("lease") or {}).get("holder")
        if not store.lease_is_fresh(c) or held in (None, me):
            return unit
    if not pending:
        c = store.read_control(key(profile, FINAL))
        held = (c.get("lease") or {}).get("holder")
        if not store.lease_is_fresh(c) or held in (None, me):
            return FINAL
    return None


def claim(profile: str, shards: List[str], phases: Optional[List[dict]] = None) -> Optional[str]:
    for _ in range(len(shards) * max(1, len(phases or [])) + 1):
        ds = claimable(profile, shards, phases=phases)
        if ds is None:
            return None
        k = key(profile, ds)
        if store.acquire(k) and _confirm(k):
            return ds
    return None


def all_shards_done(profile: str, shards: List[str], phases: Optional[List[dict]] = None) -> bool:
    return all(store.read_control(key(profile, u)).get("done") for u, _, _ in units(shards, None, phases))


class Keepalive:
    """Background thread: heartbeat + live progress every 5 min, shard push every 20 min.

    A failing heartbeat never stops the run, but it is not silent either (E5): after ALERT_AFTER
    misses in a row one action alert goes out; after GIVE_UP_AFTER the lease is at risk of
    expiring (another worker could take the same dataset), so `lost` is set and the queue stops
    after the current stage."""

    def __init__(self, profile: str, shard: str, live_fn: Callable[[], dict],
                 notify: Optional[Callable[[str, str], None]] = None, every_s: float = LIVE_EVERY_S,
                 unit: Optional[str] = None):
        self.profile, self.shard, self.live_fn = profile, shard, live_fn
        self.unit = unit or shard                  # lease name; `shard` = dataset (live file, pushes)
        self.notify, self.every_s = notify, every_s
        self.fails, self.alerted, self.lost = 0, False, False
        self.stop = threading.Event()
        self.t = threading.Thread(target=self._run, daemon=True)

    def tick(self, last_push: float) -> float:
        """One heartbeat (+ push when due). Returns the time of the last push."""
        try:
            store.beat(self.profile, self.shard, key(self.profile, self.unit), self.live_fn())
            if time.time() - last_push >= PUSH_EVERY_S:
                store.push(self.profile, f"{self.shard} periodic push ({store.worker_id()})",
                           shard=self.shard)
                last_push = time.time()
            if self.fails >= ALERT_AFTER:
                print(f"[keepalive] recovered after {self.fails} failed heartbeats")
            self.fails = 0
        except Exception as exc:                       # never kill the run for telemetry
            self.fails += 1
            print(f"[keepalive] WARNING {type(exc).__name__}: {str(exc)[:200]} ({self.fails} in a row)")
            event(_results(self.profile), "keepalive_fail", shard=self.shard, n=self.fails,
                  type=type(exc).__name__)
            if self.fails >= ALERT_AFTER and not self.alerted and self.notify:
                self.alerted = True
                self.notify(f"{self.profile}/{self.shard}: results store unreachable for "
                            f"{self.fails * self.every_s / 60:.0f} min ({type(exc).__name__}); results "
                            "are kept locally and pushed when it recovers", "action")
            if self.fails >= GIVE_UP_AFTER and not self.lost:
                self.lost = True
                event(_results(self.profile), "lease_at_risk", shard=self.shard, n=self.fails)
        return last_push

    def _run(self):
        last_push = time.time()
        while not self.stop.wait(self.every_s):
            last_push = self.tick(last_push)

    def __enter__(self):
        self.t.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()


def _claim_patiently(profile: str, shards: List[str], phases: Optional[List[dict]] = None) -> Optional[str]:
    """claim(), but a store outage (StoreUnavailable) is waited out instead of ending the session."""
    for attempt in range(1, CLAIM_TRIES + 1):
        try:
            return claim(profile, shards, phases)
        except store.StoreUnavailable as exc:
            if exc.auth or attempt == CLAIM_TRIES:
                raise
            print(f"[queue] store unavailable while claiming ({exc}); retry {attempt}/{CLAIM_TRIES - 1} in 60 s")
            time.sleep(60)
    return None


def _release(k: str, **fields) -> None:
    try:
        store.release(k, **fields)
    except Exception as exc:                           # the lease then expires after LEASE_MIN
        print(f"[queue] WARNING could not release {k}: {type(exc).__name__}: {str(exc)[:160]}")


def run_queue(profile: str, shards: List[str], stages: List[str],
              run_stage: Callable[[str, str], int], live_fn: Callable[[str], dict],
              final_fn: Callable[[], None], notify: Callable[[str, str], None],
              deadline: float, phases: Optional[List[dict]] = None) -> str:
    """Claim units until nothing is left or time is up. Returns the session outcome."""
    plan = {u: (ds, st) for u, ds, st in units(shards, stages, phases)}
    outcome = "nothing to claim"
    while time.time() < deadline - 15 * 60:
        try:
            unit = _claim_patiently(profile, shards, phases)
        except store.StoreUnavailable as exc:
            print(f"[queue] giving up: {exc}")
            return "store unreachable"
        if unit is None:
            return outcome
        k = key(profile, unit)
        if unit == FINAL:
            store.pull(profile)
            final_fn()
            store.push(profile, f"final phase ({store.worker_id()})")
            _release(k, done=True)
            _release(profile, done=True, last_outcome="done")
            return "done"
        shard, unit_stages = plan[unit]
        os.environ["TOPIC1_SHARD"] = shard
        notify(f"{profile}: {store.worker_id()} took {unit if unit != shard else 'dataset ' + shard}", "info")
        event(_results(profile), "shard_claimed", shard=shard, unit=unit)
        ok = True
        with Keepalive(profile, shard, lambda: live_fn(shard), notify, unit=unit) as ka:
            for st in unit_stages:
                rc = 1
                for attempt in range(3):           # in-session retry; finished cases are kept
                    rc = run_stage(st, shard)
                    if rc in (0, 75):
                        break
                    print(f"[queue] {st}:{shard} rc={rc}; retry {attempt + 1}/2 in 2 min")
                    time.sleep(120)
                if rc == 75:
                    outcome, ok = "paused", False
                    break
                if rc != 0:
                    outcome, ok = f"failed at {st}:{shard} (rc={rc})", False
                    break
                if ka.lost:                        # lease may expire: stop before another worker takes it
                    outcome, ok = f"store unreachable after {st}:{shard}", False
                    break
        os.environ.pop("TOPIC1_SHARD", None)
        try:
            store.put_live(profile, shard, live_fn(shard))
            store.push(profile, f"{shard}: {outcome if not ok else 'shard done'}", shard=shard)
        except Exception as exc:                       # results stay on disk; next session pushes
            print(f"[queue] WARNING final push failed: {type(exc).__name__}: {str(exc)[:160]}")
            ok, outcome = False, "push failed"
        _release(k, done=ok, last_outcome=outcome if not ok else "done")
        if not ok:
            return outcome
        notify(f"{profile}: {unit if unit != shard else 'dataset ' + shard} COMPLETE "
               f"({', '.join(unit_stages)}) on {store.worker_id()}", "info")
        outcome = "shard done"
    return "paused" if outcome == "shard done" else outcome
