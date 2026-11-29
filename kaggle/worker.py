"""Kaggle headless worker -- one time-boxed session (<= 12 h, GPU, runs with your PC off).

Launched by scripts/orchestrate.py (GitHub Actions cron), which fills in the
placeholders below and pushes this file as a Kaggle kernel version.  Can also be
pasted into a Kaggle notebook and run by hand ("Save Version -> Save & Run All").

Session flow:  secrets -> clone repo -> deps -> link Kaggle datasets -> Ollama ->
pull shared results (HF) -> take lease -> run stages until done or 11 h ->
push every 20 min -> push + release lease -> notify.

Kaggle secrets to attach ONCE to this notebook (Add-ons -> Secrets):
  GH_TOKEN, HF_TOKEN, HF_RESULTS_REPO, and your notifier keys
  (TELEGRAM_BOT_TOKEN + TELEGRAM_CHAT_ID, or NTFY_TOPIC, ...)

Guest mode (the docstring below): a second notebook (code-only guest bundle as input),
Colab or Lightning AI runs this same file by hand with HF_TOKEN, HF_RESULTS_REPO and TOPIC1_WORKER
(a stable name, e.g. worker2). It joins the same work queue and takes whichever unit is free. Outside
Kaggle the code comes from code/topic1.bundle on the results store (or GH_TOKEN), refreshed every start.
"""
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

PROFILE = "__PROFILE__"
REPO_URL = "__REPO_URL__"
BUDGET_HOURS = "__BUDGET_HOURS__"
# placeholders left unfilled = guest session started by hand (second notebook, Colab, Lightning AI)
if PROFILE.startswith("__"):
    PROFILE = os.environ.get("TOPIC1_PROFILE", "final")
if BUDGET_HOURS.startswith("__"):
    BUDGET_HOURS = "40"
MAX_HOURS = float(os.environ.get("TOPIC1_MAX_HOURS", "11.0"))   # Kaggle kills at 12 h; leave time to push
T0 = time.time()
os.environ["PYTHONUNBUFFERED"] = "1"

# ---- session log: everything this session prints (and every command's output) also goes to a local
#      file; a MASKED copy is saved under <results>/logs/sessions/ and pushed (backtracing) ----------
SESSION_LOG = Path("/tmp/topic1_session.log")
SESSION_NAME = time.strftime("%Y%m%dT%H%MZ", time.gmtime(T0)) + "_worker.log"   # + id once known


class _Tee:
    """Write to the console and the session log; a log-file problem never stops the session."""

    def __init__(self, stream, fh):
        self.stream, self.fh = stream, fh

    def write(self, s):
        n = self.stream.write(s)
        try:
            self.fh.write(s)
            self.fh.flush()
        except Exception:
            pass
        return n

    def flush(self):
        self.stream.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


try:
    _fh = SESSION_LOG.open("a", encoding="utf-8", errors="replace")
    sys.stdout, sys.stderr = _Tee(sys.stdout, _fh), _Tee(sys.stderr, _fh)
except Exception as _exc:
    print(f"(session log unavailable: {type(_exc).__name__})")


def sh(cmd, check=True):
    print("$ " + re.sub(r"https://[^@/\s]+@", "https://***@", cmd), flush=True)
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, errors="replace")
    for line in p.stdout:                 # stream to the console AND the session log
        sys.stdout.write(line)
    rc = p.wait()
    if check and rc:
        raise SystemExit(f"failed ({rc})")
    return rc


def save_session_log():
    try:
        from src.obs.log import save_session_log as _save
        _save(SESSION_LOG, RESULTS / "logs" / "sessions" /
              SESSION_NAME.replace("_worker.log", f"_{os.environ.get('TOPIC1_WORKER', 'worker')}.log"))
    except Exception:
        pass


# ---- 1. settings: private bundle dataset first (API-pushed versions cannot read the
#         Secrets panel), Kaggle Secrets as a fallback for hand-run sessions --------------
import json  # noqa: E402

BUNDLE = next((p.parent for p in Path("/kaggle/input").rglob("repo.bundle")), None) \
    if Path("/kaggle/input").exists() else None
SCHEDULED = bool(BUNDLE and (BUNDLE / "env.json").exists())   # owner's bundle = launched by the scheduler
if SCHEDULED:
    for k, v in json.loads((BUNDLE / "env.json").read_text()).items():
        os.environ.setdefault(k, v)
if BUNDLE:
    print(f"code from {'private' if SCHEDULED else 'guest (code-only)'} bundle "
          f"({(BUNDLE / 'commit.txt').read_text().strip()})")
try:
    from kaggle_secrets import UserSecretsClient
    _sc = UserSecretsClient()
    for k in ("GH_TOKEN", "HF_TOKEN", "HF_RESULTS_REPO", "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID",
              "NTFY_TOPIC", "DISCORD_WEBHOOK_URL", "SMTP_USER", "SMTP_PASS", "NOTIFY_EMAIL_TO",
              "TWILIO_SID", "TWILIO_TOKEN", "TWILIO_FROM", "TWILIO_TO", "NOTIFY_MIN_LEVEL"):
        if os.environ.get(k):
            continue
        try:
            v = _sc.get_secret(k)
            if v:
                os.environ[k] = v
        except Exception:
            pass
except ImportError:
    try:                                   # Colab: notebook Secrets panel
        from google.colab import userdata
        for k in ("GH_TOKEN", "HF_TOKEN", "HF_RESULTS_REPO", "TOPIC1_WORKER", "TELEGRAM_BOT_TOKEN",
                  "TELEGRAM_CHAT_ID"):
            try:
                v = os.environ.get(k) or userdata.get(k)
                if v:
                    os.environ[k] = v
            except Exception:
                pass
    except ImportError:
        print("not on Kaggle or Colab: using environment variables")
# worker id = lease holder name: "kaggle" only for the scheduler's own sessions (its weekly GPU-hour
# guard counts workers named kaggle*); every guest gets its own stable name, e.g. TOPIC1_WORKER=worker2
if SCHEDULED:
    os.environ["TOPIC1_WORKER"] = "kaggle"
else:
    _w = re.sub(r"[^a-z0-9-]", "-", (os.environ.get("TOPIC1_WORKER") or "guest").lower())[:24]
    os.environ["TOPIC1_WORKER"] = _w if not _w.startswith("kaggle") else "guest-" + _w
print(f"[worker] id {os.environ['TOPIC1_WORKER']} ({'scheduled' if SCHEDULED else 'guest'})")
if not os.environ.get("HF_TOKEN"):      # persistent hosts (Lightning AI): a saved `huggingface-cli login`
    try:
        from huggingface_hub import get_token
        if get_token():
            os.environ["HF_TOKEN"] = get_token()
    except Exception:
        pass
missing = [k for k in ("HF_TOKEN", "HF_RESULTS_REPO") if not os.environ.get(k)]
if missing:
    raise SystemExit(f"missing {missing}: no worker bundle mounted and no Kaggle secrets")

# ---- 2. code + deps -------------------------------------------------------------------
REPO = Path("/kaggle/working/topic1") if Path("/kaggle").exists() else Path.cwd() / "topic1"


def _hf_code_bundle():
    """Guest code without a GitHub token: the code-only bundle the scheduler publishes to the private
    results dataset (`-f guest_bundle=true` -> code/topic1.bundle). None if unavailable."""
    try:
        sh(f"{sys.executable} -m pip install -q huggingface_hub", check=False)
        from huggingface_hub import hf_hub_download
        return Path(hf_hub_download(os.environ["HF_RESULTS_REPO"], "code/topic1.bundle", repo_type="dataset",
                                    token=os.environ["HF_TOKEN"], force_download=True))
    except Exception as exc:
        print(f"(no code bundle on the results store: {type(exc).__name__})")
        return None


src_bundle = BUNDLE / "repo.bundle" if BUNDLE and (BUNDLE / "repo.bundle").exists() else None
if src_bundle is None and not SCHEDULED:
    src_bundle = _hf_code_bundle()
if (REPO / ".git").exists():
    # persistent disk (Lightning AI keeps files across restarts): move to the current code; results/
    # folders are untracked, so they are kept
    if src_bundle:
        sh(f"git -C {REPO} fetch -q {src_bundle} HEAD && git -C {REPO} reset -q --hard FETCH_HEAD")
    elif os.environ.get("GH_TOKEN"):
        sh(f"git -C {REPO} pull -q --ff-only", check=False)
elif src_bundle:
    sh(f"git clone -q {src_bundle} {REPO}")
elif os.environ.get("GH_TOKEN"):
    sh(f"git clone -q --depth 1 {REPO_URL.replace('https://', 'https://' + os.environ['GH_TOKEN'] + '@')} {REPO}")
else:
    raise SystemExit("no code source: no worker bundle, no code/topic1.bundle on the store, no GH_TOKEN")
print("[worker] code at " + subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                                           capture_output=True, text=True).stdout.strip())
os.chdir(REPO)
sh(f"{sys.executable} -m pip install -q -r requirements-colab.txt huggingface_hub")
sys.path.insert(0, str(REPO))
from src.obs import store            # noqa: E402
from src.obs import queue            # noqa: E402
from src.obs.notify import notify    # noqa: E402
import yaml  # noqa: E402
prof = yaml.safe_load((REPO / "configs" / "profiles.yaml").read_text())[PROFILE]
SHARDS = prof["datasets"].split(",")
PHASES = prof.get("phases")                             # core first, then extensions (decision log 4 Oct)
if queue.claimable(PROFILE, SHARDS, phases=PHASES) is None:           # check BEFORE spending GPU time on setup
    print("[worker] nothing to claim (all datasets done or held by other workers)")
    raise SystemExit(0)


def _gpus() -> int:
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=30).stdout
        return sum(l.startswith("GPU") for l in out.splitlines())
    except Exception:
        return 0


# a guest on a CPU machine (e.g. a GPU request that fell back to CPU) would claim a unit, crawl, and keep
# it locked away from the GPU workers -> refuse before claiming anything (TOPIC1_ALLOW_CPU=1 overrides)
if not SCHEDULED and _gpus() == 0 and os.environ.get("TOPIC1_ALLOW_CPU") != "1":
    save_session_log()
    raise SystemExit("[worker] no GPU found: switch the machine to a GPU (T4) and start again; "
                     "nothing was claimed")

# ---- 3. Kaggle-mounted datasets -> data/raw (no download, no kaggle.json needed) ----------
for name, src in (("ieee", "/kaggle/input/ieee-fraud-detection"),
                  ("elliptic", "/kaggle/input/elliptic-data-set")):
    dst = REPO / "data" / "raw" / name
    dst.mkdir(parents=True, exist_ok=True)
    for f in Path(src).rglob("*.csv") if Path(src).exists() else []:
        if not (dst / f.name).exists():
            (dst / f.name).symlink_to(f)

# ---- 4. model server ---------------------------------------------------------------------
if not shutil.which("ollama"):
    # the Ollama installer now ships .tar.zst archives and needs zstd to unpack them
    if not shutil.which("zstd"):
        sh("(apt-get update -qq && apt-get install -y -qq zstd) >/dev/null 2>&1 || "
           "(sudo apt-get update -qq && sudo apt-get install -y -qq zstd) >/dev/null 2>&1", check=False)
    sh("curl -fsSL https://ollama.com/install.sh | sh")
# one Ollama server per GPU (Kaggle "T4" = 2x T4); the client rotates calls across them
try:
    n_gpu = len([l for l in subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True)
                 .stdout.splitlines() if l.startswith("GPU")]) or 1
except Exception:
    n_gpu = 1
import urllib.request  # noqa: E402
urls = []
SERVERS = []                          # for the watchdog (src/obs/servers.py)
for g in range(n_gpu):
    port = 11434 + g
    env = dict(os.environ, OLLAMA_NUM_PARALLEL="8", OLLAMA_MAX_LOADED_MODELS="2",
               OLLAMA_KEEP_ALIVE="-1", OLLAMA_CONTEXT_LENGTH="4096",
               CUDA_VISIBLE_DEVICES=str(g), OLLAMA_HOST=f"127.0.0.1:{port}")
    subprocess.Popen(["ollama", "serve"], env=env, stdout=open(f"/tmp/ollama{g}.log", "w"),
                     stderr=subprocess.STDOUT)
    SERVERS.append({"gpu": g, "port": port, "env": env, "log": f"/tmp/ollama{g}.log"})
    for _ in range(90):                  # wait for the server instead of a fixed sleep
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/api/tags", timeout=2)
            break
        except Exception:
            time.sleep(1)
    else:
        raise SystemExit(f"ollama on GPU {g} did not start; see /tmp/ollama{g}.log")
    urls.append(f"http://127.0.0.1:{port}/v1")
os.environ["TOPIC1_OLLAMA_URLS"] = ",".join(urls)
print(f"[worker] {n_gpu} GPU(s): {len(urls)} model server(s)")
models = yaml.safe_load((REPO / "configs" / "models.yaml").read_text())
sh(f"ollama pull {models['primary']['name']}")
if "faithfulness" in prof["stages"]:
    sh(f"ollama pull {models['judge']['name']}")
if "gemma" in prof["stages"]:
    sh(f"ollama pull {models['secondary']['name']}")   # all servers share ~/.ollama/models

# ---- 5. shared state -------------------------------------------------------------------------
store.pull(PROFILE)
os.environ["TOPIC1_DEADLINE"] = str(T0 + MAX_HOURS * 3600)
RESULTS, CASES = REPO / prof["results"], REPO / prof["cases_dir"]
notify(f"{PROFILE}: Kaggle session started ({n_gpu} GPU)", "info")


def run_stage(st: str, ds: str) -> int:
    extra = f"--budget-hours {BUDGET_HOURS}" if st == "pilot" else ""
    if st == "pilot" and prof.get("apply_budget", True):
        extra += " --apply-budget"
    try:                                  # restart a dead model server before (re)trying a stage
        from src.obs.servers import heal
        if heal(SERVERS):
            notify(f"{PROFILE}: restarted a stopped model server before {st}:{ds}", "info")
    except Exception as exc:
        print(f"[watchdog] skipped: {type(exc).__name__}")
    rc = sh(f"{sys.executable} pipeline.py --stage {st} --profile {PROFILE} --datasets {ds} "
            f"--workers {8 * n_gpu} {extra}", check=False)
    try:                                  # keep the server log tail with the results (pushed with the shard)
        from src.obs.servers import save_logs
        save_logs(SERVERS, RESULTS / "logs", ds)
    except Exception:
        pass
    save_session_log()
    return rc


def live(ds: str) -> dict:
    from src.obs.progress import shard_progress
    p = shard_progress(RESULTS, CASES, ds, prof["stages"], prof.get("seeds"))
    p["progress"] = p["cases_done"] + 1000 * sum(r["status"] == "done" for r in p["stages"])
    p["gpus"] = n_gpu
    save_session_log()                    # every 5 min (keepalive); pushed with the next shard push
    return p


def final_phase() -> None:
    from src.obs.scores import merge_registries
    merge_registries(RESULTS)
    sh(f"{sys.executable} -m src.eval.conclude --datasets {prof['datasets']} --results {RESULTS} "
       f"--profile {PROFILE}")
    sh(f"{sys.executable} -m src.eval.audit_results --profile {PROFILE} --results {RESULTS} "
       f"--cases-dir {CASES}")


# ---- 6. work queue: claim (phase, dataset), run its stages, push only its files, repeat ------
outcome = queue.run_queue(PROFILE, SHARDS, prof["stages"], run_stage, live, final_phase,
                          notify, T0 + MAX_HOURS * 3600, phases=PHASES)

# ---- 7. hand over ---------------------------------------------------------------------------------
hours = (time.time() - T0) / 3600
store.release(PROFILE, gpu_hours=hours,                          # GPU-hour log for the weekly guard
              last_outcome=outcome if SCHEDULED else f"{os.environ['TOPIC1_WORKER']}: {outcome}")
if outcome == "done":
    notify(f"{PROFILE} COMPLETE: all datasets, all stages, conclusions + audit written "
           f"({hours:.1f} GPU-h this session)", "info")   # the scheduler sends the official ✅ + e-mail
else:
    notify(f"{PROFILE}: Kaggle session ended -- {outcome} after {hours:.1f} h; "
           "scheduler will relaunch", "info")
print("SESSION OUTCOME:", outcome)
save_session_log()
try:
    store.push_logs(PROFILE, f"session log ({outcome})")
except Exception as exc:
    print(f"(session log push failed: {type(exc).__name__})")
