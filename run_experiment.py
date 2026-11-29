"""Resumable, concurrent, monitored experiment runner (handbook Step 8).

Reads one YAML config, loops over (seed, case), writes ONE JSON line per case
immediately (fsync), and skips case_ids already present -- so a killed Colab
session resumes instead of restarting.

Concurrency: --workers N keeps N cases in flight so a batching server (Ollama
with OLLAMA_NUM_PARALLEL, or vLLM) is actually batched.  Every case is
independent and fully seeded, so results do not depend on N.  Latency measured
under concurrency includes queueing; the reported latency comes from
colab/07_latency_bench.py (sequential, warm-up excluded).

Examples
--------
  python run_experiment.py --config configs/mock/c2b_mock.yaml --mock
  python run_experiment.py --config configs/ieee/c1_ieee.yaml --limit 25      # pilot
  python run_experiment.py --config configs/ieee/c1_ieee.yaml --workers 8
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Optional, Set

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.data.build_cases import read_jsonl                     # noqa: E402
from src.faults.harness import plan_fault                        # noqa: E402
from src.llm.client import build_client, server_digest           # noqa: E402
from src.llm.prompt_lock import check as prompt_check            # noqa: E402
from src.llm.prompt_lock import prompt_hashes                    # noqa: E402
from src.obs.guard import atomic_write_text                      # noqa: E402
from src.obs.jsonl import read_rows, repair_tail                 # noqa: E402
from src.obs.log import event                                    # noqa: E402
from src.obs.monitor import RunMonitor                           # noqa: E402
from src.obs.scores import git_commit                            # noqa: E402
from src.pipelines.run import PIPELINES, default_engine          # noqa: E402

MODELS_YAML = Path(__file__).resolve().parent / "configs" / "models.yaml"
POISON_AFTER = 3          # a case that failed this often is skipped and reported, never imputed
EXIT_INCOMPLETE = 76      # cases missing (server down, many failures): resumable, stage not done
BUG_STREAK = 10           # the first N cases all fail with one non-transport error and none succeed -> abort
TRANSIENT = (RuntimeError, ConnectionError, TimeoutError, OSError)   # RuntimeError = transport retries exhausted
_ABORT = object()


def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg["_sha256"] = hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]
    return cfg


def resolve_model(cfg: dict) -> dict:
    """`model_ref: primary` -> the block in configs/models.yaml (single source of truth)."""
    if "model" in cfg and cfg["model"]:
        return dict(cfg["model"])
    models = yaml.safe_load(MODELS_YAML.read_text())
    return dict(models[cfg.get("model_ref", "primary")])


def done_ids(path: Path) -> Set[str]:
    return {r["case_id"] for r in read_rows(path)[0]}     # torn lines skipped


def incomplete(errors: int, todo: int, deadline_hit: bool) -> bool:
    """E1: too many cases failed for the stage to count as done (the time budget wins)."""
    return not deadline_hit and errors > max(2, 0.01 * todo)


def _sha16(path: str | Path) -> str:
    p = Path(path)
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.exists() else ""


def provenance_mismatch(prev: dict, fp: dict) -> List[str]:
    """V1: what differs between the inputs of the rows already logged and this session's inputs.
    Only keys known on both sides are compared (meta files from before v5.1 lack the case hash)."""
    old = prev.get("fingerprint") or {          # legacy meta.json: rebuild what it recorded
        "config_sha256": prev.get("config_sha256"), "fewshot_sha256": prev.get("fewshot_sha256"),
        "prompt_set": prev.get("prompt_set"), "topology": prev.get("topology"),
        "fault_class": prev.get("fault_class"), "fault_rate": prev.get("fault_rate"),
        "model": (prev.get("model") or {}).get("name"), "prompts": prev.get("prompt_sha256") or {}}
    diff = [k for k, v in fp.items()
            if k != "prompts" and old.get(k) not in (None, "") and old.get(k) != v]
    diff += [f"prompt {k}" for k, v in (fp.get("prompts") or {}).items()
             if k in (old.get("prompts") or {}) and old["prompts"][k] != v]
    return diff


def load_detector(cfg: dict, embed: bool):
    """Build the GNN flag function for hardened (C3) conditions."""
    if cfg.get("hardening", "none") != "gnn":
        return None
    from src.hardening.gnn import TurnDetector
    det = TurnDetector.load(cfg["hardening_checkpoint"])
    if det.embed != embed:
        raise SystemExit(f"checkpoint was trained with embed={det.embed} but this run has "
                         f"embed={embed}; node features would not match.")
    print(f"  hardening: {cfg['hardening_checkpoint']} (arch={det.arch}, thr={det.threshold:.3f})")
    return det.flag


def main(argv: Optional[List[str]] = None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--mock", action="store_true",
                    help="use the deterministic fake model (no GPU, no server)")
    ap.add_argument("--limit", type=int, default=None, help="pilot: first N cases")
    ap.add_argument("--seeds", type=str, default=None, help="override, e.g. 11 or 11,22")
    ap.add_argument("--out-root", default="results")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("TOPIC1_WORKERS", 1)))
    ap.add_argument("--engine", choices=["langgraph", "python"], default=None)
    ap.add_argument("--prompt-set", choices=["v1", "v2"], default=None,
                    help="v2 = context-aware serialisation prompts with 0-100 scores")
    ap.add_argument("--cases-dir", default=None,
                    help="read the config's case file from this folder (profiles)")
    ap.add_argument("--hardening-checkpoint", default=None,
                    help="override the config's checkpoint (e.g. results root on Drive)")
    ap.add_argument("--no-embed", action="store_true",
                    help="skip sentence embeddings in graphs (faster smoke tests)")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    if args.cases_dir:
        cfg["cases"] = str(Path(args.cases_dir) / Path(cfg["cases"]).name)
    if args.hardening_checkpoint and cfg.get("hardening") == "gnn":
        cfg["hardening_checkpoint"] = args.hardening_checkpoint
    condition, dataset, topology = cfg["condition"], cfg["dataset"], cfg["topology"]
    seeds: List[int] = ([int(s) for s in args.seeds.split(",")] if args.seeds
                        else cfg.get("seeds", [11, 22, 33]))
    fault_cfg = cfg.get("fault") or {}
    fault_class = fault_cfg.get("class", "none")
    fault_rate = float(fault_cfg.get("rate", 0.5))
    embed = not (args.no_embed or args.mock)
    engine = args.engine or cfg.get("engine") or default_engine()

    drift = prompt_check()
    if drift and not args.mock:
        raise SystemExit(f"prompt lock mismatch {drift}; run `python -m src.llm.prompt_lock "
                         f"--update` deliberately and log it in docs/decision_log.md")

    prompt_set = args.prompt_set or cfg.get("prompt_set", "v1")
    fewshot, fewshot_sha = "", ""
    fs_path = Path(cfg["cases"]).parent / f"{dataset}_fewshot.json"
    if prompt_set == "v2" and fs_path.exists():
        from src.data.context import few_shot_block
        examples = json.loads(fs_path.read_text())
        fewshot = few_shot_block(examples)
        fewshot_sha = hashlib.sha256(fewshot.encode()).hexdigest()[:16]

    cases = read_jsonl(cfg["cases"])
    if args.limit:
        cases = cases[:args.limit]

    model_cfg = resolve_model(cfg)
    llm = build_client(model_cfg, mock=args.mock)
    detector_fn = load_detector(cfg, embed)
    pipeline = PIPELINES[topology]

    out_root = Path(args.out_root)
    out_dir = out_root / condition / dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    fingerprint = {"cases_sha256": _sha16(cfg["cases"]), "config_sha256": cfg["_sha256"],
                   "fewshot_sha256": fewshot_sha, "prompt_set": prompt_set, "topology": topology,
                   "fault_class": fault_class, "fault_rate": fault_rate,
                   "model": model_cfg.get("name"), "prompts": prompt_hashes()}
    meta_path = out_dir / "meta.json"
    try:
        prev = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    except ValueError:
        prev = {}
    meta = {"condition": condition, "dataset": dataset, "topology": topology,
            "fault_class": fault_class, "fault_rate": fault_rate,
            "hardening": cfg.get("hardening", "none"),
            "hardening_checkpoint": cfg.get("hardening_checkpoint"),
            "model": model_cfg,
            "model_digest_live": "" if args.mock else server_digest(model_cfg),
            "prompt_sha256": prompt_hashes(), "config_path": args.config,
            "config_sha256": cfg["_sha256"], "cases_path": cfg["cases"],
            "git_commit": git_commit(), "mock": args.mock, "engine": engine,
            "prompt_set": prompt_set, "fewshot_sha256": fewshot_sha,
            "fewshot_n": fewshot.count("Example ") if fewshot else 0,
            "workers": args.workers, "embed": embed,
            "n_cases": len(cases), "seeds": seeds,
            "started": time.strftime("%Y-%m-%dT%H:%M:%S")}

    nonlocal_deadline = [False]
    todo_total = 0
    plan = []
    repaired = {}
    errors_path = out_root / "errors" / f"{condition}_{dataset}.jsonl"
    failures = Counter((e.get("seed"), e.get("case_id")) for e in read_rows(errors_path, dedup=False)[0])
    poisoned = 0
    for seed in seeds:
        out_path = out_dir / f"seed{seed}.jsonl"
        repaired[seed] = repair_tail(out_path)          # a torn last line must not swallow a new case
        already = done_ids(out_path)
        todo = [c for c in cases if c["case_id"] not in already]
        skip = [c for c in todo if failures[(seed, c["case_id"])] >= POISON_AFTER]
        todo = [c for c in todo if failures[(seed, c["case_id"])] < POISON_AFTER]
        poisoned += len(skip)
        plan.append((seed, out_path, already, todo))
        todo_total += len(todo)

    # V1: never mix rows produced from different inputs in one seed file
    if any(already for _, _, already, _ in plan):
        diff = provenance_mismatch(prev, fingerprint)
        if diff and args.limit:       # pilot/latency subsets only measure speed; case sets get resized
            print(f"  WARNING provenance changed ({', '.join(diff)}); --limit run, continuing")
            prev = {}
        elif diff:
            event(out_root, "provenance_mismatch", condition=condition, dataset=dataset, changed=diff)
            raise SystemExit(f"provenance mismatch for {condition}/{dataset}: {', '.join(diff)} changed "
                             "since the logged rows were produced. Not mixing them: restore the "
                             "inputs, or move the old results aside and start this condition afresh.")
        fingerprint = {**fingerprint, **{k: v for k, v in (prev.get("fingerprint") or {}).items()
                                          if k != "prompts" and v not in (None, "")}}
        sessions = prev.get("sessions") or ([{k: prev.get(k) for k in
                                               ("started", "finished", "git_commit", "model_digest_live",
                                                "workers", "throughput")}] if prev else [])
    else:
        sessions = []
    meta["fingerprint"] = fingerprint
    meta["sessions"] = sessions + [{"started": meta["started"], "git_commit": meta["git_commit"],
                                    "worker": os.environ.get("TOPIC1_WORKER", ""),
                                    "model_digest_live": meta["model_digest_live"],
                                    "workers": args.workers, "todo": todo_total,
                                    "skipped_poison": poisoned}]
    atomic_write_text(meta_path, json.dumps(meta, indent=2))

    mon = RunMonitor(condition, dataset, out_root, todo_total)
    mon.log.info(f"=== {condition} | {dataset} | {topology} | fault={fault_class} | "
                 f"hardening={cfg.get('hardening','none')} | engine={engine} | "
                 f"workers={args.workers} | prompts={prompt_set}"
                 f"{' + ' + str(meta['fewshot_n']) + ' examples' if fewshot else ''} | mock={args.mock} ===")
    for seed, n in repaired.items():
        if n:
            mon.log.warning(f"seed {seed}: cut a torn last line ({n} bytes) left by a killed session")
            event(out_root, "torn_line_repaired", condition=condition, dataset=dataset, seed=seed, bytes=n)
    if poisoned:
        mon.log.warning(f"{poisoned} case(s) skipped after {POISON_AFTER} failures each; "
                        "they are reported as missing by the audit (never imputed)")
        event(out_root, "poison_cases_skipped", condition=condition, dataset=dataset, n=poisoned)
    abort = [None]                 # set to the exception name when the run looks like a code bug
    bug_types: Counter = Counter()
    if not args.mock and str(model_cfg.get("digest", "")).startswith("PASTE"):
        mon.log.warning("model digest placeholder in models.yaml; live digest recorded as "
                        f"'{meta['model_digest_live'] or 'UNKNOWN'}'")

    # graceful stop for time-boxed workers (Kaggle 12 h sessions): unfinished cases
    # are simply not written, and the next session resumes them
    deadline = float(os.environ.get("TOPIC1_DEADLINE", "0") or 0)
    deadline_hit = False

    for seed, out_path, already, todo in plan:
        if deadline and time.time() > deadline:
            deadline_hit = True
            break
        mon.start_seed(seed, len(already), len(todo))
        write_lock = threading.Lock()

        def fail(case_id, exc, seed=seed):
            mon.error(case_id, exc)
            if mon.done == 0 and not isinstance(exc, TRANSIENT):     # E6: fail fast on an obvious bug
                bug_types[type(exc).__name__] += 1
                if bug_types[type(exc).__name__] >= BUG_STREAK and abort[0] is None:
                    abort[0] = type(exc).__name__
            with write_lock:                       # E1b: per-case failure record (poison counting)
                failures[(seed, case_id)] += 1
                errors_path.parent.mkdir(parents=True, exist_ok=True)
                with errors_path.open("a", encoding="utf-8") as ef:
                    ef.write(json.dumps({"case_id": case_id, "seed": seed, "type": type(exc).__name__,
                                         "msg": str(exc)[:200], "attempt": failures[(seed, case_id)],
                                         "worker": os.environ.get("TOPIC1_WORKER", ""),
                                         "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}) + "\n")

        def work(case, seed=seed):
            if abort[0]:
                return _ABORT
            if deadline and time.time() > deadline:
                return None
            spec = plan_fault(case["case_id"], fault_class, fault_rate, seed)
            res = pipeline(llm, case, seed, spec, embed_graph=embed,
                           detector_fn=detector_fn, engine=engine,
                           prompt_set=prompt_set, fewshot=fewshot)
            res.update({"condition": condition, "seed": seed, "topology": topology,
                        "hardening": cfg.get("hardening", "none")})
            return res

        with out_path.open("a", encoding="utf-8") as fh:
            def persist(res):
                if res is _ABORT:
                    return
                if res is None:
                    nonlocal_deadline[0] = True
                    return
                with write_lock:
                    fh.write(json.dumps(res, ensure_ascii=False) + "\n")
                    fh.flush()
                    os.fsync(fh.fileno())          # survive a killed session
                mon.record(res)

            if args.workers <= 1:
                for case in todo:
                    try:
                        persist(work(case))
                    except Exception as exc:
                        fail(case["case_id"], exc)
            else:
                with ThreadPoolExecutor(max_workers=args.workers) as pool:
                    futs = {pool.submit(work, c): c["case_id"] for c in todo}
                    for fut in as_completed(futs):
                        try:
                            persist(fut.result())
                        except Exception as exc:
                            fail(futs[fut], exc)

    deadline_hit = deadline_hit or nonlocal_deadline[0]
    summary = mon.finish()
    if abort[0]:
        event(out_root, "aborted_bug", condition=condition, dataset=dataset, type=abort[0])
        raise SystemExit(f"aborted {condition}/{dataset}: the first {BUG_STREAK} cases all failed with "
                         f"{abort[0]} and none succeeded -- a code or config bug, not a server problem "
                         f"(traceback in {out_root}/logs/{condition}_{dataset}.log)")
    summary["deadline_hit"] = deadline_hit
    summary["poisoned"] = poisoned
    summary["incomplete"] = incomplete(summary["errors"], todo_total, deadline_hit)
    if deadline_hit:
        mon.log.warning("time budget reached: stopped cleanly; re-run to resume")
    summary.update({"condition": condition, "dataset": dataset, "workers": args.workers})
    meta.update({"finished": time.strftime("%Y-%m-%dT%H:%M:%S"), "throughput": summary})
    meta["sessions"][-1].update({"finished": meta["finished"], "throughput": summary})
    atomic_write_text(meta_path, json.dumps(meta, indent=2))
    if summary["errors"]:
        mon.log.warning(f"{summary['errors']} cases failed and were NOT written; "
                        "re-run the same command to retry only those cases.")
    if summary["incomplete"]:
        event(out_root, "run_incomplete", condition=condition, dataset=dataset,
              errors=summary["errors"], todo=todo_total)
        mon.log.error(f"INCOMPLETE: {summary['errors']}/{todo_total} cases failed (> max(2, 1%)); "
                      f"exit {EXIT_INCOMPLETE}, the stage is not marked done")
    return summary


if __name__ == "__main__":
    sys.exit(EXIT_INCOMPLETE if main().get("incomplete") else 0)
