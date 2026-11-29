"""End-to-end pipeline driver: ingest -> clean -> cases -> runs -> hardening -> evaluation -> conclusions.

One entry point for every stage, used by the Colab scripts (colab/*.py) and by
scripts/smoke_test.sh.  Stages are idempotent: finished stages are recorded in
results/pipeline_state.json and skipped unless --force; finished cases inside a
stage are skipped by the resumable runner.

  python pipeline.py --stage data       --datasets ieee,elliptic
  python pipeline.py --stage pilot      --datasets ieee,elliptic --budget-hours 40
  python pipeline.py --stage clean      --workers 8
  python pipeline.py --stage faults     --workers 8
  python pipeline.py --stage hardening
  python pipeline.py --stage hardened   --workers 8
  python pipeline.py --stage latency
  python pipeline.py --stage faithfulness
  python pipeline.py --stage report
  python pipeline.py --stage planb      (only runs if results/planb_gate.json is green)
  python pipeline.py --stage gemma
  python pipeline.py --stage all --mock --datasets mock            # full dry run, no GPU

Stage order is enforced: clean runs before faults (thresholds), val runs before
hardening (training graphs), hardening before hardened runs.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

FAULTS = "abcd"
STAGES = ["data", "valclean", "pilot", "clean", "faults", "hardening", "hardened", "latency",
          "faithfulness", "report", "planb", "gemma",
          "hdata", "star", "guard", "o3"]              # profile `harness` (decision log 5 Oct)
ALL_DEFAULT = ["data", "pilot", "clean", "faults", "hardening", "hardened", "latency",
               "faithfulness", "report"]


# ------------------------------------------------------------------ helpers
class Ctx:
    def __init__(self, args):
        self.a = args
        self.results = Path(args.results)
        self.results.mkdir(parents=True, exist_ok=True)
        from src.obs.state import load_state
        self.state = load_state(self.results)            # per-dataset files (+ legacy)
        from src.obs.monitor import setup_logger
        shard = os.environ.get("TOPIC1_SHARD")
        self.log = setup_logger("pipeline", self.results / "logs" /
                                (f"pipeline_{shard}.log" if shard else "pipeline.log"))

    def done(self, stage: str, ds: str) -> bool:
        return (not self.a.force) and self.state.get(f"{stage}:{ds}", {}).get("status") == "done"

    def mark(self, stage: str, ds: str, **info) -> None:
        from src.obs.state import mark_done
        info = {"at": time.strftime("%Y-%m-%dT%H:%M:%S"), **info}
        self.state[f"{stage}:{ds}"] = {"status": "done", **info}
        mark_done(self.results, stage, ds, **info)

    def sh(self, *cmd: str) -> None:
        self.log.info("$ " + " ".join(cmd))
        r = subprocess.run([sys.executable, *cmd], cwd=ROOT)
        if r.returncode != 0:
            raise SystemExit(f"command failed ({r.returncode}): {' '.join(cmd)}")

    def run(self, ds: str, name: str, limit: int = None, out_root: str = None) -> dict:
        import run_experiment
        cfg = ROOT / self.a.config_dir / ds / f"{name}_{ds}.yaml"
        argv = ["--config", str(cfg), "--out-root", out_root or str(self.results),
                "--workers", str(self.a.workers)]
        if self.a.mock:
            argv += ["--mock"]
        if self.a.no_embed or self.a.mock:
            argv += ["--no-embed"]
        if limit:
            argv += ["--limit", str(limit)]
        if self.a.engine:
            argv += ["--engine", self.a.engine]
        if name.startswith(("c3", "o3")):
            argv += ["--hardening-checkpoint", str(self.checkpoint(ds))]
        argv += ["--cases-dir", self.a.cases_dir, "--prompt-set", self.a.prompt_set]
        if self.a.seeds:
            argv += ["--seeds", str(self.a.seeds)]
        s = run_experiment.main(argv)
        if s.get("deadline_hit"):
            raise SystemExit(75)          # 75 = paused at time budget; resumable
        if s.get("incomplete"):           # 76 = too many cases missing; resumable, stage NOT done
            raise SystemExit(run_experiment.EXIT_INCOMPLETE)
        if not self.a.mock and not limit and s.get("cases"):   # per-condition progress ping (counts only)
            notify(f"{self.a.profile}: {name.upper()} {ds} finished ({s['cases']} cases, "
                   f"{s['minutes']:.0f} min, {s['calls_per_s']:.2f} calls/s, {s['errors']} errors)", "info")
        return s

    def checkpoint(self, ds: str) -> Path:
        return self.results / "hardening" / ds / "gnn_sage.pt"

    def datasets(self) -> List[str]:
        return self.a.datasets.split(",")


def _require(ctx: Ctx, ds: str, *conds: str) -> None:
    missing = [c for c in conds if not list((ctx.results / c / ds).glob("seed*.jsonl"))]
    if missing:
        raise SystemExit(f"[{ds}] run order violated: missing {missing}. Run the earlier stage first.")


# ------------------------------------------------------------------ stages
def stage_data(ctx: Ctx, ds: str) -> None:
    """Ingest + integrity + clean + reference model + case sets + QA gate."""
    a = ctx.a
    sizes = ["--n-clean", str(a.n_clean), "--n-test", str(a.n_test), "--n-val", str(a.n_val),
             "--out", a.cases_dir, "--serial", a.serial, "--fewshot", str(a.fewshot)]
    if ds == "mock":
        ctx.sh("-m", "src.data.build_cases", "--dataset", "mock", *sizes)
        return
    raw = ROOT / "data" / "raw" / ds
    if ds == "paysim" and not any(raw.glob("*.csv")):   # ds3: Kaggle notebook input, if attached
        raw.mkdir(parents=True, exist_ok=True)
        for f in Path("/kaggle/input").glob("*paysim*/*.csv"):
            (raw / f.name).symlink_to(f)
    if not any(raw.glob("*.csv")):
        _download(ctx, ds, raw)
    interim = ROOT / "data" / "interim"
    if not (interim / f"{ds}_clean.parquet").exists() or a.force:
        ctx.sh("-m", f"src.data.clean_{ds}", "--raw", str(raw), "--out", str(interim))
    ctx.sh("-m", "src.data.build_cases", "--dataset", ds, *sizes)


def _download(ctx: Ctx, ds: str, raw: Path) -> None:
    import shutil
    import zipfile
    raw.mkdir(parents=True, exist_ok=True)
    if not shutil.which("kaggle"):
        raise SystemExit("kaggle CLI missing: pip install -U kaggle; then set KAGGLE_API_TOKEN "
                         "(or put a legacy kaggle.json in ~/.kaggle)")
    cmd = (["kaggle", "competitions", "download", "-c", "ieee-fraud-detection", "-p", str(raw)]
           if ds == "ieee" else
           ["kaggle", "datasets", "download", "-d", "ealaxi/paysim1", "-p", str(raw)]
           if ds == "paysim" else
           ["kaggle", "datasets", "download", "-d", "ellipticco/elliptic-data-set", "-p", str(raw)])
    ctx.log.info("$ " + " ".join(cmd))
    if subprocess.run(cmd).returncode != 0:
        raise SystemExit("Kaggle download failed. For IEEE-CIS, accept the competition rules on "
                         "kaggle.com while signed in first.")
    for z in raw.glob("*.zip"):
        with zipfile.ZipFile(z) as zf:
            zf.extractall(raw)
    for nested in raw.rglob("*.csv"):        # Elliptic unzips into a sub-folder
        if nested.parent != raw:
            shutil.move(str(nested), raw / nested.name)


def stage_pilot(ctx: Ctx, ds: str) -> None:
    """25-case pilot per condition type -> measured calls/s -> budget -> case-set size."""
    from src.obs.scores import record_scores
    pilot_root = str(ctx.results / "pilot")
    per_case, rates = {}, []
    for name in ["c0", "c1", "c2a", "c2b", "c2c", "c2d"]:
        s = ctx.run(ds, name, limit=ctx.a.pilot_n, out_root=pilot_root)
        cond = yaml.safe_load((ROOT / "configs" / ds / f"{name}_{ds}.yaml").read_text())["condition"]
        rows = [json.loads(l) for f in (Path(pilot_root) / cond / ds).glob("seed*.jsonl")
                for l in f.open() if l.strip()]
        per_case[name] = sum(r["n_calls"] for r in rows) / max(len(rows), 1)
        pf = sum(r["parse_fail"] for r in rows) / max(len(rows), 1)
        rates.append(s["calls_per_s"])
        record_scores("pilot", ds, cond, {"calls_per_case": per_case[name], "parse_fail_rate": pf,
                                          "calls_per_s": s["calls_per_s"]}, results=ctx.results)
        if pf > 0.05:
            ctx.log.warning(f"[{ds}] {cond} pilot parse-fail {pf:.1%} > 5% -- HB v3 P3 gate FAILS; "
                            "fix prompts/serialisation before the sweep.")
    cps = sorted(rates)[len(rates) // 2] if rates else 1.0
    if cps <= 0:                       # every pilot case already logged: nothing was measured
        ctx.log.info(f"[{ds}] pilot cases already logged (0 new calls); keeping the earlier "
                     f"budget_{ds}.json")
        return
    calls = lambda n_clean, n_test, n_val: (
        n_clean * 3 * per_case["c0"] + n_val * per_case["c0"]
        + n_clean * 3 * per_case["c1"] + n_val * per_case["c1"]
        + sum(n_test * 3 * per_case[f"c2{f}"] + n_val * 2 * per_case[f"c2{f}"] for f in FAULTS)
        + sum(n_test * 3 * per_case[f"c2{f}"] * 1.25 for f in FAULTS))       # C3 ~25% re-runs
    options = [(2000, 500, 400), (2000, 300, 400), (1000, 300, 300), (1000, 200, 200),
               (600, 200, 200)]
    table = [{"n_clean": a, "n_test": b, "n_val": c, "calls": calls(a, b, c),
              "gpu_hours": calls(a, b, c) / cps / 3600} for a, b, c in options]
    budget_ds = ctx.a.budget_hours / max(len([d for d in ctx.datasets() if d != "mock"]), 1)
    choice = next((t for t in table if t["gpu_hours"] <= budget_ds), table[-1])
    report = {"dataset": ds, "measured_calls_per_s": cps, "calls_per_case": per_case,
              "budget_hours_this_dataset": budget_ds, "options": table, "recommended": choice,
              "workers": ctx.a.workers}
    (ctx.results / f"budget_{ds}.json").write_text(json.dumps(report, indent=2))
    record_scores("pilot", ds, "budget", {"calls_per_s": cps, "recommended_gpu_hours":
                                          choice["gpu_hours"]}, results=ctx.results)
    ctx.log.info(f"[{ds}] measured {cps:.2f} calls/s. Options: " + "; ".join(
        f"{t['n_clean']}/{t['n_test']}/{t['n_val']} -> {t['gpu_hours']:.1f} GPU-h" for t in table))
    ctx.log.info(f"[{ds}] RECOMMENDED n_clean={choice['n_clean']} n_test={choice['n_test']} "
                 f"n_val={choice['n_val']} ({choice['gpu_hours']:.1f} GPU-h of {budget_ds:.1f}). "
                 "Record this choice and the measured calls/s in docs/decision_log.md.")
    started = any((ctx.results / c / ds).exists() for c in ("C0", "C1", "C2a"))
    if ctx.a.apply_budget and not started and ds != "mock":
        ctx.sh("-m", "src.data.build_cases", "--dataset", ds, "--n-clean", str(choice["n_clean"]),
               "--n-test", str(choice["n_test"]), "--n-val", str(choice["n_val"]),
               "--out", ctx.a.cases_dir, "--serial", ctx.a.serial, "--fewshot", str(ctx.a.fewshot))
        ctx.log.info(f"[{ds}] case sets rebuilt at the recommended size (deterministic subsets).")
    elif started:
        ctx.log.info(f"[{ds}] main runs already exist; case sets NOT resized.")


def stage_valclean(ctx, ds):
    """Clean VALIDATION runs only (C0val, C1val): used to choose a prompt/serialisation set
    without touching the test cases."""
    for n in ("c0val", "c1val"):
        ctx.run(ds, n)


def stage_clean(ctx, ds):
    for n in ("c0val", "c1val", "c0", "c1"):
        ctx.run(ds, n)


def stage_faults(ctx, ds):
    _require(ctx, ds, "C1val")
    for f in FAULTS:
        ctx.run(ds, f"c2{f}val")
    for f in FAULTS:
        ctx.run(ds, f"c2{f}")


def stage_hardening(ctx, ds):
    _require(ctx, ds, *[f"C2{f}val" for f in FAULTS])
    for arch in ctx.a.archs:
        ctx.sh("scripts/train_hardening.py", "--dataset", ds, "--arch", arch,
               "--results", str(ctx.results))


def stage_hardened(ctx, ds):
    if not ctx.checkpoint(ds).exists():
        raise SystemExit(f"[{ds}] no checkpoint {ctx.checkpoint(ds)}; run --stage hardening first")
    for f in FAULTS:
        ctx.run(ds, f"c3{f}")


def stage_latency(ctx, ds):
    args = ["scripts/latency_bench.py", "--dataset", ds, "--results", str(ctx.results),
            "--n", str(ctx.a.latency_n), "--cases-dir", ctx.a.cases_dir]
    ctx.sh(*(args + (["--mock"] if ctx.a.mock else [])))


def stage_faithfulness(ctx, ds):
    args = ["scripts/score_faithfulness.py", "--dataset", ds, "--results", str(ctx.results),
            "--n", str(ctx.a.faith_n), "--cases", f"{ctx.a.cases_dir}/{ds}_test.jsonl"]
    if ctx.a.faith_conditions:                   # profile `harness`: its own conditions only
        args += ["--conditions", ctx.a.faith_conditions]
    ctx.sh(*(args + (["--mock"] if ctx.a.mock else [])))


def stage_report(ctx, ds):
    ctx.sh("-m", "src.eval.report", "--dataset", ds, "--results", str(ctx.results))


def stage_planb(ctx, ds):
    """Plan B orchestrator (HB v3 §10): IEEE only, worst fault class, 2 seeds, gated."""
    if ctx.a.orchestrator == "all":    # in scope by the student's decision (decision_log, 3 Oct)
        (ctx.results / f"planb_gate_{ds}.json").write_text(json.dumps(
            {"decision": "in-scope", "worst_fault": None, "faults": list(FAULTS)}, indent=2))
        for n in ("o1val", "o1", *[f"o2{f}" for f in FAULTS]):
            ctx.run(ds, n)
        return
    if ds not in ("ieee", "mock"):     # gated Plan B: IEEE only (HB v3 §10.4)
        return
    gate_p = ctx.results / "planb_gate.json"
    if not gate_p.exists():
        raise SystemExit("No results/planb_gate.json. Run colab/10_planb_orchestrator.py, which "
                         "evaluates the gate first.")
    gate = json.loads(gate_p.read_text())
    if gate.get("decision") != "green":
        ctx.log.info(f"Plan B gate is {gate.get('decision')}: orchestrator -> future work.")
        return
    worst = gate["worst_fault"]
    for n in ("o1val", "o1", f"o2{worst}"):
        ctx.run(ds, n)


def stage_gemma(ctx, ds):
    for n in ("g0val", "g1val", "g0", "g1"):
        ctx.run(ds, n)


# ---------------------------------------------------------- profile `harness` (decision log 5 Oct)
def stage_hdata(ctx, ds):
    """Copy the source profile's case sets (same IDs, same few-shot block) and the C3 GNN
    checkpoint into this profile's folders; nothing is rebuilt, so every contrast is paired."""
    import shutil
    from src.obs import store
    src = yaml.safe_load((ROOT / "configs" / "profiles.yaml").read_text())[ctx.a.source]
    s_cases, s_res = ROOT / src["cases_dir"], ROOT / src["results"]
    ckpt = s_res / "hardening" / ds / "gnn_sage.pt"
    s_thr = s_res / "tables" / ds / "thresholds.json"
    if not list(s_cases.glob(f"{ds}_*")) or not ckpt.exists() or not s_thr.exists():
        store.fetch([f"{src['cases_dir']}/{ds}_*", f"{src['results']}/hardening/{ds}/gnn_sage.pt",
                     f"{src['results']}/tables/{ds}/thresholds.json"])
    files = sorted(s_cases.glob(f"{ds}_*"))
    if not files or not ckpt.exists():
        raise SystemExit(f"[{ds}] {ctx.a.source} case sets / GNN checkpoint not found")
    dst = Path(ctx.a.cases_dir)
    dst.mkdir(parents=True, exist_ok=True)
    for f in files:
        shutil.copyfile(f, dst / f.name)
    ctx.checkpoint(ds).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ckpt, ctx.checkpoint(ds))
    # clean-val thresholds (A25): R from C1val, O3 from O1val, as fixed by the source's report
    th = json.loads(s_thr.read_text()) if s_thr.exists() else {}
    _put_thresholds(ctx, ds, {mine: {**th[theirs], "source": f"{th[theirs]['source']} ({ctx.a.source})"}
                              for mine, theirs in (("linear_guard", "linear"),
                                                   ("orchestrator_gnn", "orchestrator")) if theirs in th})
    ctx.log.info(f"[{ds}] copied {len(files)} case files + GNN checkpoint + thresholds from {ctx.a.source}")


def _put_thresholds(ctx, ds, entries: dict) -> None:
    """Merge topology -> {threshold, source} into <results>/tables/<ds>/thresholds.json (report format)."""
    p = ctx.results / "tables" / ds / "thresholds.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    cur = json.loads(p.read_text()) if p.exists() else {}
    p.write_text(json.dumps({**cur, **entries}, indent=2))


def stage_star(ctx, ds):
    for n in ("s1val", "s1", *[f"s2{f}" for f in FAULTS]):
        ctx.run(ds, n)
    from src.eval.metrics import tune_threshold      # S threshold from S1val (A25), the report's rule
    rows = [json.loads(l) for f in (ctx.results / "S1val" / ds).glob("seed*.jsonl") for l in f.open() if l.strip()]
    if rows:
        _put_thresholds(ctx, ds, {"star": {"threshold": tune_threshold([r["label"] for r in rows],
                                                                        [r["prob"] for r in rows]),
                                           "source": "S1val validation"}})


def stage_guard(ctx, ds):
    for n in ("r1", *[f"r2{f}" for f in FAULTS]):
        ctx.run(ds, n)


def stage_o3(ctx, ds):
    if not ctx.checkpoint(ds).exists():
        raise SystemExit(f"[{ds}] no checkpoint {ctx.checkpoint(ds)}; run --stage hdata first")
    for f in FAULTS:
        ctx.run(ds, f"o3{f}")


STAGE_FN = {s: globals()[f"stage_{s}"] for s in STAGES}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=STAGES + ["all"])
    ap.add_argument("--profile", default="final", help="smoke | iterate | final (configs/profiles.yaml)")
    ap.add_argument("--datasets", default=None)
    ap.add_argument("--results", default=None)
    ap.add_argument("--cases-dir", default=None)
    ap.add_argument("--seeds", default=None, help="override config seeds, e.g. 11")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--engine", choices=["langgraph", "python"], default=None)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--no-embed", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--n-clean", type=int, default=None)
    ap.add_argument("--n-test", type=int, default=None)
    ap.add_argument("--n-val", type=int, default=None)
    ap.add_argument("--pilot-n", type=int, default=None)
    ap.add_argument("--budget-hours", type=float, default=40.0,
                    help="GPU-hours available for the whole Plan A matrix (all datasets)")
    ap.add_argument("--apply-budget", action="store_true",
                    help="pilot: rebuild case sets at the recommended size if no runs exist")
    ap.add_argument("--latency-n", type=int, default=None)
    ap.add_argument("--faith-n", type=int, default=None)
    args = ap.parse_args()

    import os
    os.chdir(ROOT)                  # configs use repo-relative paths
    from src.obs.notify import notify
    from src.obs.log import event
    globals()["notify"] = notify
    globals()["event"] = event
    prof = yaml.safe_load((ROOT / "configs" / "profiles.yaml").read_text())[args.profile]
    for key in ("datasets", "results", "cases_dir", "seeds", "workers", "n_clean", "n_test",
                "n_val", "pilot_n", "latency_n", "faith_n"):
        if getattr(args, key) is None:
            setattr(args, key, prof.get(key))
    args.prompt_set = prof.get("prompt_set", "v1")
    args.serial = prof.get("serial", "v1")
    args.fewshot = int(prof.get("fewshot", 0))
    args.archs = prof.get("archs", ["sage", "gcn"])
    args.orchestrator = prof.get("orchestrator", "gated")   # gated (HB v3 §10) | all
    args.config_dir = prof.get("config_dir", "configs")     # harness: configs/harness
    args.source = prof.get("source")                        # harness: profile whose cases it reuses
    args.faith_conditions = prof.get("faith_conditions")
    if args.profile in ("smoke", "smoke_harness"):
        args.mock = True
    ctx = Ctx(args)
    ctx.log.info(f"profile={args.profile} results={args.results} cases={args.cases_dir} "
                 f"datasets={args.datasets} seeds={args.seeds or 'config'} mock={args.mock}")
    stages = prof["stages"] if args.stage == "all" else [args.stage]
    for st in stages:
        for ds in ctx.datasets():
            # report and faithfulness are idempotent re-runs (faithfulness scores only the
            # conditions not scored yet: the ext phase adds the orchestrator, decision log 4 Oct).
            # The pilot is NOT re-run once done: on resume its cases already exist, so it measured
            # 0 calls/s and crashed (session #3, 4 Oct); it only measures, it never changes results.
            if ctx.done(st, ds) and st not in ("report", "faithfulness"):
                ctx.log.info(f"skip {st}:{ds} (done; --force to redo)")
                continue
            ctx.log.info(f"===== stage {st} | {ds} =====")
            t0 = time.time()
            event(ctx.results, "stage_start", stage=st, dataset=ds, profile=args.profile)
            try:
                STAGE_FN[st](ctx, ds)
            except SystemExit as exc:
                event(ctx.results, {75: "stage_paused", 76: "stage_incomplete"}.get(exc.code, "stage_failed"),
                      stage=st, dataset=ds, code=str(exc.code)[:150])
                if exc.code == 75:
                    ctx.log.info(f"paused in {st}:{ds} at the time budget (resumable)")
                elif exc.code == 76:
                    ctx.log.error(f"{st}:{ds} incomplete: too many cases failed; not marked done "
                                  "(the worker retries; only missing cases re-run)")
                    if not args.mock:
                        notify(f"stage {st}:{ds} incomplete (cases failed, e.g. model server down); "
                               "will auto-retry", "info")
                elif not args.mock:
                    notify(f"stage {st}:{ds} failed ({str(exc.code)[:150]}); will auto-retry",
                           "info")
                raise
            except Exception as exc:
                event(ctx.results, "stage_failed", stage=st, dataset=ds, type=type(exc).__name__,
                      msg=str(exc)[:150])
                ctx.log.debug("stage traceback", exc_info=True)
                if not args.mock:
                    notify(f"stage {st}:{ds} crashed: {type(exc).__name__}; will auto-retry",
                           "info")
                raise
            mins = round((time.time() - t0) / 60, 2)
            ctx.mark(st, ds, minutes=mins, mock=args.mock, profile=args.profile)
            event(ctx.results, "stage_done", stage=st, dataset=ds, minutes=mins)
            if not args.mock:
                notify(f"{args.profile}: stage {st}:{ds} done in {mins:.0f} min", "info")
    if "report" in stages and not os.environ.get("TOPIC1_SHARD"):   # sharded: the final phase concludes
        ctx.sh("-m", "src.eval.conclude", "--datasets", args.datasets, "--results", str(ctx.results),
               "--profile", args.profile)
        ctx.log.info(f"Conclusions draft: {ctx.results / 'CONCLUSIONS.md'}")
        ctx.sh("-m", "src.eval.audit_results", "--profile", args.profile,
               "--results", str(ctx.results), "--cases-dir", str(args.cases_dir))


if __name__ == "__main__":
    main()
