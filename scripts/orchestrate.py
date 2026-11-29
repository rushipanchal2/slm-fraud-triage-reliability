"""Free-pool scheduler: run by GitHub Actions cron (.github/workflows/orchestrate.yml).

Every few hours it looks at the shared state (Hugging Face control file) and the
Kaggle worker kernel, and decides one thing: wait, relaunch, or ask for help.

    python scripts/orchestrate.py --profile iterate            # decide + act
    python scripts/orchestrate.py --profile iterate --dry-run  # decide only
    python scripts/orchestrate.py --profile iterate --reset    # clear a halt

The decision is a pure function (`decide`), unit-tested branch by branch in
tests/test_pool.py; everything with side effects lives in `main`.

You are notified with level "action" ONLY when a human is needed:
  * 3 launches in a row made no progress (likely a code/data bug) -> halted
  * weekly Kaggle GPU quota used up
  * the worker is "running" but has not heartbeated for an hour
and with "done" once when the profile completes.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RUNNING = {"queued", "running", "cancelrequested", "cancel_requested"}
MAX_STALLED = 3
SILENT_MIN = 60
REPO_URL = "https://github.com/OWNER/REPOSITORY.git"   # set before launching workers


# ------------------------------------------------------------------ pure decision
def decide(ctl: Dict, kernel_status: str, now: dt.datetime, weekly_hours_used: float,
           weekly_cap: float = 28.0) -> Tuple[str, Optional[str], str, Dict]:
    """Return (action, notify_level, message, control_updates).

    action: "none" | "launch" | "halt"
    kernel_status: normalised Kaggle status ("running", "complete", "error", "missing", ...)
    """
    progress = int(ctl.get("progress", 0) or 0)
    lease = ctl.get("lease") or {}

    if ctl.get("done"):
        if ctl.get("done_notified"):
            return "none", None, "profile already complete", {}
        return "none", "done", "all stages complete; results in the HF store", {"done_notified": True}

    if ctl.get("halted"):
        return "none", None, "halted; waiting for you (run the workflow with reset=true)", {}

    if kernel_status in RUNNING:
        hb = lease.get("heartbeat")
        if hb and now - dt.datetime.fromisoformat(hb) > dt.timedelta(minutes=SILENT_MIN):
            return ("none", "action",
                    f"Kaggle worker shows '{kernel_status}' but has been silent for "
                    f">{SILENT_MIN} min; open the kernel log on kaggle.com", {})
        return "none", None, f"worker {kernel_status}", {}

    # a fresh lease held by someone else (Colab or AWS) -> let them work
    holder = lease.get("holder") or ""
    if lease.get("heartbeat") and not holder.startswith("kaggle"):
        age = now - dt.datetime.fromisoformat(lease["heartbeat"])
        if age < dt.timedelta(minutes=45):
            return "none", None, f"{holder} holds the lease; not launching Kaggle", {}

    last = ctl.get("progress_at_last_launch")
    stalled = int(ctl.get("stalled_launches", 0) or 0)
    if last is not None:
        stalled = stalled + 1 if progress <= int(last) else 0
    if stalled >= MAX_STALLED:
        return ("halt", "action",
                f"{stalled} Kaggle sessions in a row made no progress (last outcome: "
                f"{ctl.get('last_outcome', kernel_status)}). Check the kernel log; then re-run "
                "the orchestrate workflow with reset=true", {"halted": True, "stalled_launches": stalled})

    if weekly_hours_used >= weekly_cap:
        return ("none", None,                    # no human action needed: resumes by itself
                f"paused: Kaggle weekly GPU quota used (cap {weekly_cap:.0f} h/7 days); "
                "resumes automatically when the 7-day window frees hours", {})

    updates = {"stalled_launches": stalled, "progress_at_last_launch": progress,
               "last_launch": now.isoformat(),
               "launches": int(ctl.get("launches", 0) or 0) + 1}
    return ("launch", "info",
            f"launching Kaggle session #{updates['launches']} (progress {progress}, "
            f"previous status '{kernel_status}', no-progress streak {stalled})", updates)


def write_dashboard(profile: str) -> Optional[Dict]:
    """thesis_results/<profile>/DASHBOARD.md + HEADLINE.txt from the live files (the workflow
    commits both; the headline becomes the commit message). Returns the overall progress."""
    try:
        from src.obs import store
        os.environ.setdefault("PROFILE", profile)
        os.environ.setdefault("RESULTS_DIR", store.results_dir(profile))
        os.environ.setdefault("DATASETS", ",".join(store.profile_datasets(profile)))
        sys.path.insert(0, str(ROOT / "dashboard"))
        import app
        model = app.collect()
        d = ROOT / "thesis_results" / profile
        for sub in ("analysis", "analysis_interim"):      # latest analysis -> "Findings" panel
            fj = d / sub / "findings.json"
            if fj.exists():
                model["findings"] = json.loads(fj.read_text())
                model["findings"]["folder"] = sub
                break
        d.mkdir(parents=True, exist_ok=True)
        (d / "DASHBOARD.md").write_text(app.render_md(model))
        if model.get("capacity"):                         # workers + free capacity for the UI
            (d / "capacity.json").write_text(json.dumps(model["capacity"], indent=1))
        ov = app.overall(model)
        (d / "HEADLINE.txt").write_text(f"{profile} {ov['pct']:.1f}% complete ({ov['done']:,}/"
                                        f"{ov['total']:,} cases) · now {ov['now']}")
        return ov
    except Exception as exc:
        print(f"[dashboard] {type(exc).__name__}: {exc}")
        return None


def progress_note_due(last_iso: Optional[str], now: dt.datetime, hours: float = 3.0) -> bool:
    return not last_iso or now - dt.datetime.fromisoformat(last_iso) >= dt.timedelta(hours=hours)


def maybe_progress_note(store, notify, profile: str, ov: Optional[Dict], status_msg: str,
                        quota_used: float, cap: float) -> None:
    """Telegram progress message every 3 h with % in the headline (info level: no e-mail).
    State lives in control/<profile>.notes.json so workers' control writes are never touched."""
    if not ov:
        return
    now = dt.datetime.now(dt.timezone.utc)
    notes = store.read_control(f"{profile}.notes")
    if not progress_note_due(notes.get("last_progress_note"), now):
        return
    notify(f"{ov['pct']:.1f}% complete: {ov['done']:,}/{ov['total']:,} cases · now {ov['now']} · "
           f"~{ov['gpu_h_left']:.1f} GPU-h of calls left · quota {quota_used:.1f}/{cap:.0f} h · "
           f"{status_msg}", "info")
    notes["last_progress_note"] = now.isoformat()
    store.write_control(f"{profile}.notes", notes, "progress note")


def snapshot_progress(profile: str, status: str, gpu_h: float, summary: Dict) -> None:
    """Versioned progress history: thesis_results/<profile>/progress.json (latest) and
    progress_log.jsonl (one line per scheduler tick when something changed). The workflow commits
    it, so git history shows how the run evolved. Counts and stage names only."""
    d = ROOT / "thesis_results" / profile
    d.mkdir(parents=True, exist_ok=True)
    snap = {"kernel_status": status, "weekly_gpu_h": round(gpu_h, 2),
            **{k: v for k, v in summary.items() if k != "heartbeat_age_min"}}
    latest = d / "progress.json"
    if latest.exists() and json.loads(latest.read_text()) == snap:
        return
    latest.write_text(json.dumps(snap, indent=2))
    with (d / "progress_log.jsonl").open("a") as fh:
        fh.write(json.dumps({"at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="minutes"),
                             **snap}) + "\n")


def list_store() -> None:
    """Summarise the HF results dataset: top folder -> files, result rows per condition."""
    from collections import Counter
    from huggingface_hub import HfApi
    api = HfApi(token=os.environ["HF_TOKEN"])
    files = api.list_repo_files(os.environ["HF_RESULTS_REPO"], repo_type="dataset")
    tops = Counter(f.split("/")[0] for f in files)
    for top, n in sorted(tops.items()):
        print(f"{top}/: {n} files")
        conds = sorted({"/".join(f.split("/")[1:3]) for f in files
                        if f.startswith(top + "/") and f.endswith(".jsonl") and "/seed" in f})
        if conds:
            print("   conditions with results:", ", ".join(conds))
    for c in api.list_repo_commits(os.environ["HF_RESULTS_REPO"], repo_type="dataset")[:5]:
        print(f"   commit {c.created_at:%Y-%m-%d %H:%M}Z  {c.title}")


def run_analysis(store, profile: str, datasets: Optional[list] = None, interim: bool = False) -> str:
    """Download the profile's results and run the analysis pipeline (src.analysis.run).
    Output: thesis_results/<profile>/analysis[_interim]/ (committed by the workflow).
    Returns a counts-only summary line for the notification."""
    from huggingface_hub import snapshot_download
    rd = store.results_dir(profile)
    snapshot_download(os.environ["HF_RESULTS_REPO"], repo_type="dataset", token=os.environ["HF_TOKEN"],
                      local_dir=str(ROOT), allow_patterns=[f"{rd}/**"],
                      ignore_patterns=[f"{rd}/latency_runs/**", f"{rd}/pilot/**", f"{rd}/logs/**",
                                       f"{rd}/hardening/**/*.pt"])
    from src.analysis.run import run, summary_line
    out = ROOT / "thesis_results" / profile / ("analysis_interim" if interim else "analysis")
    res = run(profile, ROOT / rd, datasets, out, interim=interim)
    print(json.dumps({k: v for k, v in res.items() if k != "skipped"}, indent=2))
    return summary_line(res) + f" -> GitHub thesis_results/{profile}/{out.name}/FINDINGS.md"


def export_run_logs(store, profile: str, dest: Path, max_mb: float = 40.0) -> str:
    """Permanent, versioned copy of the run's logs in GitHub (backtracing / transparency):
    events/, errors/, missingness.csv, every condition's meta.json (session history) as plain files,
    and logs/ (run, pipeline, session, model-server logs) plus the scheduler's tick logs as one
    tar.gz. Everything is already secret-masked; the HF store keeps every version too."""
    import tarfile
    from huggingface_hub import snapshot_download
    rd = store.results_dir(profile)
    d = Path(snapshot_download(os.environ["HF_RESULTS_REPO"], repo_type="dataset",
                               token=os.environ["HF_TOKEN"],
                               allow_patterns=[f"{rd}/events/**", f"{rd}/errors/**", f"{rd}/missingness.csv",
                                               f"{rd}/*/*/meta.json", f"{rd}/logs/**",
                                               f"logs/scheduler/{profile}/**"]))
    dest.mkdir(parents=True, exist_ok=True)
    src = d / rd
    for sub in ("events", "errors"):
        if (src / sub).exists():
            shutil.copytree(src / sub, dest / sub, dirs_exist_ok=True)
    if (src / "missingness.csv").exists():
        shutil.copy2(src / "missingness.csv", dest / "missingness.csv")
    for m in src.glob("*/*/meta.json"):
        out = dest / "meta" / f"{m.parent.parent.name}_{m.parent.name}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(m, out)
    tar = dest / "logs.tar.gz"
    with tarfile.open(tar, "w:gz") as tf:
        if (src / "logs").exists():
            tf.add(src / "logs", arcname="logs")
        if (d / "logs" / "scheduler" / profile).exists():
            tf.add(d / "logs" / "scheduler" / profile, arcname="scheduler")
    mb = tar.stat().st_size / 1e6
    if mb > max_mb:                            # keep the repo small; the HF store still has everything
        tar.unlink()
        return f"events/errors/meta copied; logs.tar.gz {mb:.0f} MB > {max_mb:.0f} MB left on HF only"
    return f"events/errors/meta + logs.tar.gz ({mb:.1f} MB) in {dest.relative_to(ROOT)}"


def export_results(store, profile: str) -> str:
    """Copy CONCLUSIONS.md, AUDIT.md and the tables into thesis_results/<profile>/ (committed to
    GitHub by the workflow) and return a one-line summary for the notification (verdicts and
    counts only, no scores)."""
    from huggingface_hub import snapshot_download
    rd = store.results_dir(profile)
    d = Path(snapshot_download(os.environ["HF_RESULTS_REPO"], repo_type="dataset",
                               token=os.environ["HF_TOKEN"],
                               allow_patterns=[f"{rd}/CONCLUSIONS.md", f"{rd}/AUDIT.md",
                                               f"{rd}/audit.json", f"{rd}/tables/**",
                                               f"{rd}/scores/**", f"{rd}/budget_*.json",
                                               f"{rd}/pipeline_state.json"])) / rd
    dest = ROOT / "thesis_results" / profile
    shutil.copytree(d, dest, dirs_exist_ok=True)
    try:
        print("run logs:", export_run_logs(store, profile, dest / "run_logs"))
    except Exception as exc:                 # logs stay on HF either way; never block the export
        print(f"(run-log export skipped: {type(exc).__name__}: {exc})")
    audit = json.loads((dest / "audit.json").read_text()) if (dest / "audit.json").exists() else {}
    return (f"audit {audit.get('verdict', 'n/a')} ({len(audit.get('issues', []))} issues, "
            f"{audit.get('conditions_expected', '?')} condition runs); conclusions committed to "
            f"GitHub: thesis_results/{profile}/CONCLUSIONS.md")


def print_results(store, profile: str) -> None:
    """Download the profile's tables + conclusions from the HF store and print them."""
    from huggingface_hub import snapshot_download
    rd = store.results_dir(profile)
    d = Path(snapshot_download(os.environ["HF_RESULTS_REPO"], repo_type="dataset",
                               token=os.environ["HF_TOKEN"],
                               allow_patterns=[f"{rd}/CONCLUSIONS.md", f"{rd}/tables/**",
                                               f"{rd}/hardening/*/detector_eval_*.json",
                                               f"{rd}/pipeline_state.json",
                                               f"{rd}/*/*/meta.json"]))
    base = d / rd
    if (base / "CONCLUSIONS.md").exists():
        print("=" * 30, "CONCLUSIONS.md", "=" * 30)
        print((base / "CONCLUSIONS.md").read_text())
    for ds_dir in sorted((base / "tables").glob("*")) if (base / "tables").exists() else []:
        for name in ("thresholds.json", "c0_vs_c1.csv", "rq1_ranking.csv", "fault_to_impact.csv",
                     "rq2_hardening.csv", "windows_elliptic.csv"):
            f = ds_dir / name
            if f.exists():
                print("=" * 20, f"{ds_dir.name}/{name}", "=" * 20)
                print(f.read_text()[:6000])
        summ = ds_dir / "summary.csv"
        if summ.exists():
            import csv
            rows = [r for r in csv.DictReader(summ.open()) if r.get("seed") == "MEAN_SD"]
            keys = ["condition", "f1_mean", "pr_auc_mean", "precision_mean", "recall_mean",
                    "parse_fail_rate_mean", "abstention_rate_mean", "calls_per_case_mean",
                    "latency_median_s_mean"]
            print("=" * 20, f"{ds_dir.name}/summary (MEAN rows)", "=" * 20)
            print(" | ".join(keys))
            for r in rows:
                print(" | ".join(str(r.get(k, ""))[:8] for k in keys))
    for m in sorted(base.glob("*/*/meta.json")):
        try:
            t = json.loads(m.read_text()).get("throughput") or {}
            if t:
                print(f"throughput {m.parent.parent.name}/{m.parent.name}: "
                      f"{t.get('calls_per_s', 0):.2f} calls/s, {t.get('minutes', 0):.1f} min, "
                      f"errors {t.get('errors')}")
        except Exception:
            pass


def print_diagnosis(store, profile: str) -> None:
    """Is the model discriminating at all? Probability distribution by label, AUC,
    distinct values, parse/abstention, and a few sample outputs (case text omitted)."""
    from collections import Counter
    from huggingface_hub import snapshot_download
    rd = store.results_dir(profile)
    conds = ["C0", "C1", "C0val", "C1val", "C2c"]
    d = Path(snapshot_download(os.environ["HF_RESULTS_REPO"], repo_type="dataset",
                               token=os.environ["HF_TOKEN"],
                               allow_patterns=[f"{rd}/{c}/*/seed11.jsonl" for c in conds]))
    for f in sorted((d / rd).glob("*/*/seed11.jsonl")):
        rows = [json.loads(l) for l in f.open() if l.strip()]
        if not rows:
            continue
        pos = sorted(r["prob"] for r in rows if r["label"] == 1)
        neg = sorted(r["prob"] for r in rows if r["label"] == 0)
        q = lambda xs, p: xs[min(len(xs) - 1, int(p * len(xs)))] if xs else float("nan")
        # rank AUC with ties counted as half
        wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
        auc = wins / (len(pos) * len(neg)) if pos and neg else float("nan")
        vals = Counter(round(r["prob"], 2) for r in rows)
        print(f"===== {f.parent.parent.name}/{f.parent.name}  n={len(rows)}  ROC-AUC={auc:.3f}")
        print(f"  fraud  probs  p10/50/90 = {q(pos,.1):.2f} / {q(pos,.5):.2f} / {q(pos,.9):.2f}  mean {sum(pos)/max(len(pos),1):.3f}")
        print(f"  legit  probs  p10/50/90 = {q(neg,.1):.2f} / {q(neg,.5):.2f} / {q(neg,.9):.2f}  mean {sum(neg)/max(len(neg),1):.3f}")
        print(f"  distinct prob values: {len(vals)}; most common: {vals.most_common(6)}")
        print(f"  share pred=fraud (label field): {sum(r['pred'] for r in rows)/len(rows):.2f}  "
              f"parse_fail {sum(r['parse_fail'] for r in rows)/len(rows):.2f}  "
              f"abstained {sum(r['abstained'] for r in rows)/len(rows):.2f}")
        if f.parent.parent.name in ("C0", "C1"):
            for lab in (1, 0):
                for r in [r for r in rows if r["label"] == lab][:2]:
                    print(f"  sample label={lab} prob={r['prob']:.2f}: {r.get('rationale','')[:220]!r}")
                    if f.parent.parent.name == "C1":
                        for t in r.get("turns", [])[:2]:
                            print(f"      {t['agent']}: {t['output_text'][:160]!r}")


def progress_summary(store, ctl: Dict, profile: str) -> Dict:
    """What the worker has pushed so far: stages done, progress, heartbeat age (no secrets)."""
    lease = ctl.get("lease") or {}
    out = {"progress": ctl.get("progress"), "launches": ctl.get("launches"),
           "last_outcome": ctl.get("last_outcome"), "lease_holder": lease.get("holder"),
           "done": ctl.get("done", False)}
    if lease.get("heartbeat"):
        age = dt.datetime.now(dt.timezone.utc) - dt.datetime.fromisoformat(lease["heartbeat"])
        out["heartbeat_age_min"] = round(age.total_seconds() / 60, 1)
    try:
        from huggingface_hub import HfApi, hf_hub_download
        rd = store.results_dir(profile)
        files = HfApi(token=os.environ["HF_TOKEN"]).list_repo_files(
            os.environ["HF_RESULTS_REPO"], repo_type="dataset")
        state = {}
        for f in sorted(f for f in files if f.startswith(f"{rd}/pipeline_state")):
            state.update(json.loads(Path(hf_hub_download(
                os.environ["HF_RESULTS_REPO"], f, repo_type="dataset",
                token=os.environ["HF_TOKEN"], force_download=True)).read_text()))
        out["stages_done"] = sorted(k for k, v in state.items() if v.get("status") == "done") \
            or "none pushed yet"
        for f in sorted(f for f in files if f.startswith(f"live/{profile}/")):
            lv = json.loads(Path(hf_hub_download(os.environ["HF_RESULTS_REPO"], f, repo_type="dataset",
                                                 token=os.environ["HF_TOKEN"],
                                                 force_download=True)).read_text())
            out[f"live_{lv.get('shard')}"] = {
                "worker": lv.get("worker"), "pushed": lv.get("pushed"),
                "cases": f"{lv.get('cases_done')}/{lv.get('cases_total')}",
                "running_stage": next((r["stage"] for r in lv.get("stages", [])
                                       if r["status"] == "running"), "done"),
                "current": lv.get("current")}
    except Exception as exc:
        out["stages_done"] = f"none pushed yet ({type(exc).__name__})"
    for ds in ("ieee", "elliptic"):                     # pilot sizing, once the pilot has run
        try:
            from huggingface_hub import hf_hub_download
            p = hf_hub_download(os.environ["HF_RESULTS_REPO"],
                                f"{store.results_dir(profile)}/budget_{ds}.json",
                                repo_type="dataset", token=os.environ["HF_TOKEN"], force_download=True)
            b = json.loads(Path(p).read_text())
            out[f"pilot_{ds}"] = {"calls_per_s": round(b["measured_calls_per_s"], 2),
                                  "calls_per_case": {k: round(v, 2) for k, v in b["calls_per_case"].items()},
                                  "chosen": {k: b["recommended"][k] for k in ("n_clean", "n_test", "n_val", "gpu_hours")}}
        except Exception:
            pass
    return out


def overdue(ctl: Dict, now: dt.datetime, expected_by: str) -> bool:
    """True when the run is not done by the planned date (TOPIC1_EXPECTED_BY, ISO with offset)."""
    if not expected_by or ctl.get("done"):
        return False
    return now > dt.datetime.fromisoformat(expected_by)


def should_suppress(ctl: Dict, msg: str, now: dt.datetime, hours: float = 12.0) -> bool:
    """GitHub runners are stateless, so action-alert de-duplication lives in the control file."""
    last = ctl.get("last_action") or {}
    if last.get("msg") != msg or not last.get("at"):
        return False
    return now - dt.datetime.fromisoformat(last["at"]) < dt.timedelta(hours=hours)


def normalise_status(text: str) -> str:
    """Parse `kaggle kernels status` output defensively (format is not documented)."""
    t = (text or "").strip().lower()
    if not t or "404" in t or "not found" in t:
        return "missing"
    # e.g.  owner/kernel has status "KernelWorkerStatus.RUNNING"   (enum-style)
    #   or  owner/kernel has status "running"                      (plain)
    m = re.search(r'status\s+"?(?:kernelworkerstatus\.)?([a-z_]+)"?', t)
    if m:
        return {"cancel_requested": "cancelrequested", "cancel_acknowledged": "cancelled",
                "cancelacknowledged": "cancelled"}.get(m.group(1), m.group(1))
    for word in ("running", "queued", "complete", "error", "cancel"):
        if word in t:
            return word
    return "unknown"


# ------------------------------------------------------------------ side effects
def kernel_slug(profile: str) -> str:
    return f"{os.environ['KAGGLE_USERNAME']}/topic1-worker-{profile}"


def kaggle_status(profile: str) -> str:
    r = subprocess.run(["kaggle", "kernels", "status", kernel_slug(profile)],
                       capture_output=True, text=True)
    return normalise_status(r.stdout + r.stderr)


# Values copied into the private bundle.  Deliberately NOT included: Kaggle and GitHub
# credentials (the worker needs neither -- code arrives in the bundle).
BUNDLE_ENV_KEYS = ("HF_TOKEN", "HF_RESULTS_REPO", "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID",
                   "NTFY_TOPIC", "NOTIFY_MIN_LEVEL")


def bundle_slug(guest: bool = False) -> str:
    return f"{os.environ['KAGGLE_USERNAME']}/topic1-{'guest' if guest else 'worker'}-bundle"


def build_bundle(dest: Path, guest: bool = False) -> Path:
    """Code snapshot (git bundle) + env.json for the Kaggle worker, in `dest`.

    Kaggle notebook versions pushed through the API cannot read the notebook's
    Secrets panel, so the scheduler ships what the worker needs in a PRIVATE dataset
    instead (same trust boundary: both are private storage on your Kaggle account).
    A git bundle is used because Kaggle would unpack a .zip/.tar on upload.

    guest=True (the docstring below): CODE ONLY, never env.json or any credential, plus worker.py,
    so a second notebook can run `exec(open(".../worker.py").read())` with their own Secrets.
    """
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "bundle", "create", str(dest / "repo.bundle"), "HEAD"],
                   cwd=ROOT, check=True, capture_output=True)
    if guest:
        (dest / "worker.py").write_text((ROOT / "kaggle" / "worker.py").read_text()
                                        .replace("__REPO_URL__", REPO_URL))
    else:
        env = {k: os.environ[k] for k in BUNDLE_ENV_KEYS if os.environ.get(k)}
        (dest / "env.json").write_text(json.dumps(env))
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                            capture_output=True, text=True).stdout.strip()
    (dest / "commit.txt").write_text(commit)
    (dest / "dataset-metadata.json").write_text(json.dumps(
        {"title": f"topic1-{'guest' if guest else 'worker'}-bundle", "id": bundle_slug(guest),
         "licenses": [{"name": "other"}]}, indent=2))
    return dest


def publish_code_to_store(d: Path) -> str:
    """Guests outside Kaggle (Lightning AI, Colab) get the same code-only bundle from the private
    results dataset: code/topic1.bundle + code/worker.py + code/commit.txt (one HF commit). Never env.json."""
    from huggingface_hub import CommitOperationAdd, HfApi
    assert not (d / "env.json").exists(), "refusing to publish a bundle that holds settings"
    ops = [CommitOperationAdd(f"code/{dst}", str(d / src)) for src, dst in
           (("repo.bundle", "topic1.bundle"), ("worker.py", "worker.py"), ("commit.txt", "commit.txt"))]
    ops.append(CommitOperationAdd("code/start.sh", str(ROOT / "scripts" / "lightning_start.sh")))
    HfApi(token=os.environ["HF_TOKEN"]).create_commit(
        os.environ["HF_RESULTS_REPO"], repo_type="dataset", operations=ops,
        commit_message=f"guest code bundle {(d / 'commit.txt').read_text().strip()}")
    return f"code/topic1.bundle @ {(d / 'commit.txt').read_text().strip()}"


def upload_bundle(timeout_s: int = 600, guest: bool = False) -> str:
    """Create or version the private bundle dataset and wait until Kaggle has processed it."""
    import time
    d = build_bundle(Path(tempfile.mkdtemp(prefix="topic1-bundle-")), guest=guest)
    if guest:
        print("results store:", publish_code_to_store(d))
    exists = subprocess.run(["kaggle", "datasets", "status", bundle_slug(guest)],
                            capture_output=True, text=True).returncode == 0
    cmd = (["kaggle", "datasets", "version", "-p", str(d), "-m", "bundle " + (d / "commit.txt").read_text()]
           if exists else ["kaggle", "datasets", "create", "-p", str(d)])   # private by default
    r = subprocess.run(cmd, capture_output=True, text=True)
    out = (r.stdout + r.stderr)
    for k in BUNDLE_ENV_KEYS:                        # never echo secret values
        if os.environ.get(k) and len(os.environ[k]) > 6:
            out = out.replace(os.environ[k], "***")
    print(out[-400:])
    if r.returncode != 0:
        raise RuntimeError(f"bundle upload failed: {out.strip()[-200:]}")
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        st = subprocess.run(["kaggle", "datasets", "status", bundle_slug(guest)],
                            capture_output=True, text=True).stdout.strip().lower()
        if "ready" in st:
            return st
        time.sleep(15)
    return "timeout (pushing anyway)"


def render_kernel(profile: str, budget_hours: float) -> Path:
    d = Path(tempfile.mkdtemp(prefix="topic1-kernel-"))
    src = (ROOT / "kaggle" / "worker.py").read_text()
    src = (src.replace("__PROFILE__", profile).replace("__REPO_URL__", REPO_URL)
              .replace("__BUDGET_HOURS__", str(budget_hours)))
    (d / "worker.py").write_text(src)
    meta = json.loads((ROOT / "kaggle" / "kernel-metadata.json").read_text())
    meta["id"] = kernel_slug(profile)
    meta["title"] = f"topic1-worker-{profile}"
    extra = {"ealaxi/paysim1"} if profile == "ds3" else set()        # PaySim input (A28)
    meta["dataset_sources"] = sorted(set(meta.get("dataset_sources", [])) | {bundle_slug()} | extra)
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    return d


def print_worker_log(profile: str, lines: int = 60) -> None:
    """Download the latest Kaggle session log and print its tail with secrets masked."""
    d = Path(tempfile.mkdtemp(prefix="kaggle-log-"))
    r = subprocess.run(["kaggle", "kernels", "output", kernel_slug(profile), "-p", str(d)],
                       capture_output=True, text=True)
    print((r.stdout + r.stderr)[-300:])
    secrets = [os.environ.get(k, "") for k in ("KAGGLE_API_TOKEN", "KAGGLE_KEY", "HF_TOKEN",
                                               "TELEGRAM_BOT_TOKEN", "GH_TOKEN")]
    for f in sorted(d.glob("*.log")):
        try:
            entries = json.loads(f.read_text())
            text = "".join(e.get("data", "") for e in entries)
        except Exception:
            text = f.read_text()
        for sec in secrets:
            if sec and len(sec) > 6:
                text = text.replace(sec, "***")
        text = re.sub(r"https://[^@/\s]+@", "https://***@", text)
        print(f"===== {f.name} (last {lines} lines) =====")
        print("\n".join(text.splitlines()[-lines:]))


def check_connections(store, notify) -> bool:
    """One line per connection, OK or the reason it failed (no secret values printed)."""
    ok = True

    def line(name, good, detail=""):
        nonlocal ok
        ok &= good
        print(f"  [{'OK' if good else 'FAIL'}] {name}{(': ' + detail) if detail else ''}")

    if os.environ.get("KAGGLE_KEY", "") == "":
        os.environ.pop("KAGGLE_KEY", None)
    r = subprocess.run(["kaggle", "kernels", "list", "--mine", "--page-size", "1"],
                       capture_output=True, text=True)
    out = (r.stdout + r.stderr).strip().replace(os.environ.get("KAGGLE_API_TOKEN", "@@") or "@@", "***")
    line("Kaggle API login", r.returncode == 0, "" if r.returncode == 0 else out[-300:])
    try:
        from huggingface_hub import HfApi
        who = HfApi(token=os.environ.get("HF_TOKEN")).whoami()
        role = (who.get("auth", {}).get("accessToken", {}) or {}).get("role", "?")
        line("Hugging Face token", True, f"user {who.get('name')}, token role '{role}'"
             + ("" if role in ("write", "fineGrained", "?") else "  <- needs WRITE"))
        repo = os.environ.get("HF_RESULTS_REPO", "")
        good = repo.count("/") == 1 and not repo.startswith("http")
        line("HF_RESULTS_REPO format", good, "" if good else "expected  <hf-username>/topic1-results")
    except Exception as exc:
        line("Hugging Face token", False, f"{type(exc).__name__}: {str(exc)[:200]}")
    if os.environ.get("TOPIC1_TEST_NOTIFY") == "1":     # only on request: never spam each tick
        sent = notify("test message from the scheduler (you can ignore this)", "action")
        line("Telegram", "telegram" in sent,
             "" if "telegram" in sent else "see the [notify] line above for the exact reason")
        if os.environ.get("SMTP_USER"):
            line("E-mail", "email" in sent, "" if "email" in sent else "see the [notify] line above")
    else:
        from src.obs.notify import channels
        line("Notification channels configured", bool(channels()), ", ".join(channels()))
    line("KAGGLE_USERNAME secret", bool(os.environ.get("KAGGLE_USERNAME")),
         "" if os.environ.get("KAGGLE_USERNAME") else "add it: your Kaggle username (kaggle.com/<username>)")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default=os.environ.get("TOPIC1_PROFILE", "iterate"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--reset", action="store_true")
    ap.add_argument("--check", action="store_true", help="test each connection and exit")
    ap.add_argument("--logs", action="store_true", help="print the tail of the latest Kaggle session log")
    ap.add_argument("--compare", default=None,
                    help="compare validation runs: '<v1 profile>,<v2 profile>' e.g. iterate,iterate2")
    ap.add_argument("--diagnose", action="store_true",
                    help="print score distributions and sample outputs for C0/C1")
    ap.add_argument("--results", action="store_true",
                    help="print CONCLUSIONS.md and key tables from the shared store")
    ap.add_argument("--dashboard", action="store_true",
                    help="deploy/update the private live dashboard Space")
    ap.add_argument("--analyze", action="store_true",
                    help="run the analysis pipeline now (final if the profile is done, else interim)")
    ap.add_argument("--list", action="store_true",
                    help="list what the HF results store holds (folder -> files, cases logged)")
    ap.add_argument("--export", action="store_true",
                    help="copy conclusions/audit/tables into thesis_results/<profile>/ now")
    ap.add_argument("--guest-bundle", action="store_true",
                    help="publish the CODE-ONLY private dataset topic1-guest-bundle for additional/Colab workers")
    ap.add_argument("--weekly-cap", type=float, default=float(os.environ.get("KAGGLE_WEEKLY_HOURS", 28)))
    ap.add_argument("--budget-hours", type=float, default=float(os.environ.get("TOPIC1_BUDGET_HOURS", 60)))
    a = ap.parse_args()

    from src.obs import store
    from src.obs.notify import notify
    os.environ.setdefault("TOPIC1_WORKER", "github-scheduler")
    if a.check:
        raise SystemExit(0 if check_connections(store, notify) else 1)
    if a.logs:
        print_worker_log(a.profile)
        return
    if a.results:
        print_results(store, a.profile)
        return
    if a.export:
        print(export_results(store, a.profile))
        return
    if a.list:
        list_store()
        return
    if a.guest_bundle:
        print("guest bundle:", upload_bundle(guest=True))
        print(f"Share it (Kaggle -> Datasets -> {bundle_slug(True)} -> Settings -> Sharing) with the "
              "worker account's username; then follow the docstring below. It holds code only, no credentials.")
        return
    if a.analyze:
        done = store.read_control(a.profile).get("done")
        shards = [ds for ds in store.profile_datasets(a.profile)
                  if done or store.read_control(f"{a.profile}.{ds}").get("done")]
        print(run_analysis(store, a.profile, None if done else (shards or None), interim=not done))
        return
    if a.dashboard:                       # private Spaces need HF PRO (402); GitHub page instead
        print("dashboard:", write_dashboard(a.profile))
        return
    if a.diagnose:
        print_diagnosis(store, a.profile)
        from scripts.check_run import main as check_run     # WP-0: truncation + store size
        check_run(["--profile", a.profile, "--hf"])
        return
    if a.compare:
        from huggingface_hub import snapshot_download
        from src.eval.compare_variants import compare, render
        p1, p2 = a.compare.split(",")
        r1, r2 = store.results_dir(p1), store.results_dir(p2)
        d = Path(snapshot_download(os.environ["HF_RESULTS_REPO"], repo_type="dataset",
                                   token=os.environ["HF_TOKEN"],
                                   allow_patterns=[f"{r}/{c}/*/seed11.jsonl"
                                                   for r in (r1, r2) for c in ("C0val", "C1val")]))
        print(render(compare(d / r1, d / r2)))
        return
    if not store.enabled():
        raise SystemExit("HF_TOKEN / HF_RESULTS_REPO not set (GitHub repo secrets)")
    # Kaggle auth: new single API token (KAGGLE_API_TOKEN) or legacy username+key.
    # KAGGLE_USERNAME is needed either way: it names the worker notebook.
    if not shutil.which("kaggle"):
        raise SystemExit("kaggle CLI missing (pip install -U kaggle)")
    if not os.environ.get("KAGGLE_USERNAME"):
        raise SystemExit("set the KAGGLE_USERNAME secret (your Kaggle username)")
    if not (os.environ.get("KAGGLE_API_TOKEN") or os.environ.get("KAGGLE_KEY")):
        raise SystemExit("set the KAGGLE_API_TOKEN secret (Kaggle -> Settings -> API -> token)")

    ctl = store.read_control(a.profile)
    if a.reset:
        ctl.update({"halted": False, "stalled_launches": 0, "progress_at_last_launch": None})
        if not a.dry_run:
            store.write_control(a.profile, ctl, "reset by scheduler")
        print("reset: halt cleared")

    status = kaggle_status(a.profile)
    used = store.account_gpu_hours_last_7d("kaggle")
    from src.obs import queue
    shards = store.profile_datasets(a.profile)
    phases = queue.load_phases(a.profile)
    shard_ctl = {ds: store.read_control(queue.key(a.profile, ds)) for ds in shards}   # first (core) phase
    unit_ctl = {u: (ds, store.read_control(queue.key(a.profile, u)))
                for u, ds, _ in queue.units(shards, None, phases)}
    if any(c.get("progress") for _, c in unit_ctl.values()):    # queue mode: progress over all units
        # a dataset's live progress counts every stage, so take its newest value across phases
        ctl["progress"] = sum(max(int(c.get("progress") or 0) for d, c in unit_ctl.values() if d == ds)
                              for ds in shards) + 1000 * sum(bool(c.get("done")) for _, c in unit_ctl.values())
    action, level, msg, updates = decide(ctl, status, dt.datetime.now(dt.timezone.utc), used,
                                         a.weekly_cap)
    if action == "launch" and queue.claimable(a.profile, shards, me="kaggle", phases=phases) is None:
        action, level, msg = "none", None, "nothing claimable for Kaggle (datasets held by other workers)"
        updates = {}
    print(json.dumps({"profile": a.profile, "kernel_status": status, "weekly_gpu_h": round(used, 2),
                      "action": action, "level": level, "message": msg}, indent=2))
    summary = progress_summary(store, ctl, a.profile)
    print(json.dumps(summary, indent=2))
    ov = write_dashboard(a.profile)
    print("dashboard:", ov)
    if a.dry_run:
        return
    maybe_progress_note(store, notify, a.profile, ov, msg, used, a.weekly_cap)
    done_shards = sorted(ds for ds, c in shard_ctl.items() if c.get("done"))
    if done_shards and not ctl.get("done") and done_shards != ctl.get("analyzed_interim"):
        try:                                     # interim analysis: writing can start early
            notify(f"{a.profile}: INTERIM {run_analysis(store, a.profile, done_shards, interim=True)}", "info")
            updates = {**updates, "analyzed_interim": done_shards}
        except Exception as exc:
            print(f"[analysis] interim failed: {type(exc).__name__}: {exc}")
    snapshot_progress(a.profile, status, used, summary)

    if action == "launch":
        try:
            print("bundle:", upload_bundle())
        except Exception as exc:
            level, msg, updates = "action", f"could not upload worker bundle: {exc}", {}
            notify(f"{a.profile}: {msg}", level)
            raise SystemExit(1)
        d = render_kernel(a.profile, a.budget_hours)
        r = subprocess.run(["kaggle", "kernels", "push", "-p", str(d)], capture_output=True, text=True)
        print(r.stdout[-500:], r.stderr[-500:])
        if r.returncode != 0:
            level, msg = "action", f"Kaggle push failed: {(r.stdout + r.stderr).strip()[-200:]}"
            updates = {}
    now = dt.datetime.now(dt.timezone.utc)
    if level != "action" and overdue(ctl, now, os.environ.get("TOPIC1_EXPECTED_BY", "")):
        level = "action"
        msg = (f"not complete by the planned date {os.environ['TOPIC1_EXPECTED_BY'][:10]} "
               f"(progress {ctl.get('progress')}, kernel {status}); {msg}")
    if level == "action" and should_suppress(ctl, msg, now):
        print("(same action alert sent < 12 h ago; not repeating)")
        level = None
    elif level == "action":
        updates = {**updates, "last_action": {"msg": msg, "at": now.isoformat()}}
    if level == "done" and updates.get("done_notified"):
        try:
            msg = f"COMPLETE: {export_results(store, a.profile)}"
            try:
                msg += f"; {run_analysis(store, a.profile)}"
            except Exception as exc:
                msg += f"; analysis failed ({type(exc).__name__}), run -f analyze=true"
        except Exception as exc:
            level, msg = "action", f"run complete but export failed: {type(exc).__name__}: {exc}"
    if updates:
        ctl.update(updates)
        store.write_control(a.profile, ctl, f"scheduler: {action}")
    if level:
        notify(f"{a.profile}: {msg}", level)


if __name__ == "__main__":
    from src.obs.store import StoreUnavailable
    try:
        main()
    except StoreUnavailable as exc:
        if exc.auth:                  # token wrong/revoked: a human must act (workflow failure alert)
            raise
        # transient HF outage: skip this tick WITHOUT writing anything (a write after a failed read
        # would wipe done/gpu_log/halted); the next tick in <= 30 min tries again
        print(f"[scheduler] results store unavailable, skipping this tick: {exc}")
