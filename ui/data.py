"""Data access for the UI: which result sources exist, and cached readers over them.

Read-only on every thesis folder. The only place the UI writes is `results_ui/` (see sim.py).
A *source* has an optional raw-results folder (per-case rows with turn logs) and an optional
analysis folder (findings.json, scorecard.csv, cases.parquet, figures/).
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
UI_OUT = ROOT / "results_ui"                       # git-ignored; the UI's only write location
SIMS = UI_OUT / "sims"
MIRROR = UI_OUT / "mirror"                         # local copy of HF results (read-only download)
HF_REPO = os.environ.get("HF_RESULTS_REPO", "OWNER/results-store")
NOT_THESIS = "NOT THESIS RESULTS"


@dataclass(frozen=True)
class Source:
    key: str
    label: str
    kind: str                       # final | interim | smoke | iterate | sim
    results: Optional[Path]         # raw rows: <results>/<COND>/<ds>/seed*.jsonl
    analysis: Optional[Path]        # findings.json, scorecard.csv, cases.parquet, figures/

    @property
    def banner(self) -> str:
        if self.kind == "final":
            f = read_findings(self)
            return (f or {}).get("banner", "") if f else ""
        return {"interim": f"INTERIM — {NOT_THESIS}", "smoke": f"SMOKE (MOCK MODEL) — {NOT_THESIS}",
                "iterate": f"ITERATE — {NOT_THESIS}",
                "sim": f"SIMULATION (MOCK MODEL) — {NOT_THESIS}",
                "supplementary": f"SUPPLEMENTARY ({self.key}) — beyond the pre-registered core; "
                                 "reported separately in the thesis"}.get(self.kind, NOT_THESIS)


def _has_rows(p: Optional[Path]) -> bool:
    return bool(p and p.exists() and next(p.glob("*/*/seed*.jsonl"), None))


def sources() -> List[Source]:
    """Every source that has something to show, best first."""
    out: List[Source] = []
    tr = ROOT / "thesis_results" / "final"
    mirror = MIRROR / "results_final"
    raw_final = mirror if _has_rows(mirror) else None
    if (tr / "analysis" / "findings.json").exists() or raw_final:
        out.append(Source("final", "Final (thesis)", "final", raw_final,
                          tr / "analysis" if (tr / "analysis").exists() else None))
    if (tr / "analysis_interim" / "findings.json").exists():
        out.append(Source("interim", "Interim (IEEE first)", "interim", raw_final, tr / "analysis_interim"))
    for prof in supplementary():
        if (prof["dir"] / "analysis" / "findings.json").exists():
            out.append(Source(prof["profile"], prof["label"], "supplementary", None, prof["dir"] / "analysis"))
    for name in ("results_iter2", "results_iter"):
        p = ROOT / name
        if _has_rows(p):
            out.append(Source(name, f"Iterate ({name})", "iterate", p,
                              p / "analysis" if (p / "analysis").exists() else None))
    smoke = ROOT / "results_smoke"
    if _has_rows(smoke):
        out.append(Source("smoke", "Smoke (mock model)", "smoke", smoke,
                          smoke / "analysis" if (smoke / "analysis").exists() else None))
    for s in sim_runs():
        out.append(Source(f"sim:{s['id']}", f"Simulation · {s.get('name') or s['id']}", "sim",
                          SIMS / s["id"], None))
    return out


SUPPLEMENTARY = {"harness": "Harness: hub-and-spoke S, rule guard R, O3 (supplementary)",
                 "ds3": "PaySim replication ds3 (supplementary)"}
SUPP_ROOT = ROOT / "thesis_results"          # tests point this elsewhere


def supplementary() -> List[Dict]:
    """Supplementary profiles that have started: {profile, label, dir, headline, analysis (bool)}."""
    out = []
    for prof, label in SUPPLEMENTARY.items():
        d = SUPP_ROOT / prof
        if not d.exists():
            continue
        head = (d / "HEADLINE.txt").read_text().strip() if (d / "HEADLINE.txt").exists() else ""
        out.append({"profile": prof, "label": label, "dir": d, "headline": head,
                    "analysis": (d / "analysis" / "findings.json").exists()})
    return out


def sim_runs() -> List[Dict]:
    runs = []
    for m in sorted(SIMS.glob("*/run.json"), reverse=True):
        try:
            runs.append(json.loads(m.read_text()))
        except ValueError:
            continue
    return runs


# ------------------------------------------------------------------ readers
def read_findings(src: Source) -> Optional[Dict]:
    p = src.analysis / "findings.json" if src.analysis else None
    return json.loads(p.read_text()) if p and p.exists() else None


def read_scorecard(src: Source) -> pd.DataFrame:
    p = src.analysis / "scorecard.csv" if src.analysis else None
    return pd.read_csv(p) if p and p.exists() else pd.DataFrame()


def read_cases(src: Source) -> pd.DataFrame:
    """Tidy per-case table: the analysis export if present, else built from raw rows."""
    if src.analysis and (src.analysis / "cases.parquet").exists():
        return pd.read_parquet(src.analysis / "cases.parquet")
    if src.results:
        from src.analysis.load import load_cases
        return load_cases(src.results, datasets_in(src.results))
    return pd.DataFrame()


def datasets_in(results: Path) -> List[str]:
    return sorted({p.name for p in results.glob("*/*") if p.is_dir() and next(p.glob("seed*.jsonl"), None)})


def thresholds(src: Source, df: pd.DataFrame, ds: str) -> Dict[str, Dict]:
    """condition -> {"value", "source"}: the pre-registered clean-validation threshold when the
    report wrote one; otherwise re-derived the same way (tuned on the clean val condition), or 0.5."""
    from src.eval.report import CLEAN_OF, TOPO
    out: Dict[str, Dict] = {}
    for base in (src.results, src.analysis.parent if src.analysis else None):
        p = base / "tables" / ds / "thresholds.json" if base else None
        if p and p.exists():
            th = json.loads(p.read_text())
            for cond, topo in TOPO.items():
                if topo in th:
                    v = {"value": float(th[topo]["threshold"]), "source": th[topo].get("source", "report")}
                    out[cond] = out[cond + "val"] = v
            return out
    from src.eval.metrics import tune_threshold
    for cond, topo in TOPO.items():
        val = df[(df.dataset == ds) & (df.condition == CLEAN_OF[topo] + "val")] if len(df) else df
        if len(val) and val.label.nunique() > 1:
            v = {"value": tune_threshold(val.label, val.prob), "source": f"re-derived on {CLEAN_OF[topo]}val"}
        else:
            v = {"value": 0.5, "source": "default 0.5 (no validation run)"}
        out[cond] = out[cond + "val"] = v
    return out


def case_rows(src: Source, ds: str, cond: str, seed: Optional[int] = None, keep_graph: bool = False) -> List[Dict]:
    """Full rows (with turn logs) of one condition, for the case replay. keep_graph keeps the utterance
    graph's structure (node features dropped to save memory)."""
    if not src.results:
        return []
    from src.obs.jsonl import read_rows
    rows = []
    for f in sorted((src.results / cond / ds).glob("seed*.jsonl")):
        s = int(f.stem.replace("seed", ""))
        if seed is not None and s != seed:
            continue
        for r in read_rows(f, drop=() if keep_graph else ("graph",))[0]:
            r["seed"] = s
            if keep_graph and isinstance(r.get("graph"), dict):
                r["graph"] = {k: v for k, v in r["graph"].items() if k != "x"}
            rows.append(r)
    return rows


def metrics(df: pd.DataFrame, thr: float) -> Dict[str, float]:
    from src.eval.metrics import detection_metrics
    if not len(df):
        return {}
    return detection_metrics(df.label.values, df.prob.values, thr)


def boot_ci(df: pd.DataFrame, thr: float, metric: str, n: int = 300, seed: int = 0):
    """Case-clustered bootstrap CI of one metric (for chart error bars; descriptive only)."""
    from src.eval.bootstrap import cluster_index, fast_metric, resample
    if df.label.nunique() < 2:
        return float("nan"), float("nan")
    y, p = df.label.values, df.prob.values.astype(float)
    groups, rng = cluster_index(df.case_id.values), np.random.default_rng(seed)
    vals = [fast_metric(y[i], p[i], thr, metric) for i in (resample(groups, rng) for _ in range(n))]
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


# ------------------------------------------------------------------ live run (read-only)
def live_files() -> Dict[str, str]:
    """DASHBOARD.md, HEADLINE.txt, progress.json, progress_log.jsonl, capacity.json from GitHub main (newest),
    else local."""
    names = ["DASHBOARD.md", "HEADLINE.txt", "progress.json", "progress_log.jsonl", "capacity.json"]
    out: Dict[str, str] = {}
    for n in names:
        txt = _gh_raw(f"thesis_results/final/{n}")
        if txt is None:
            p = ROOT / "thesis_results" / "final" / n
            txt = p.read_text() if p.exists() else ""
            out["_from"] = "local copy (GitHub not reachable)"
        out[n] = txt
    out.setdefault("_from", "GitHub main (live)")
    return out


# Hosted copy (Streamlit Community Cloud clones the repo under /mount/src): read-only, no `gh` CLI,
# GitHub reached over HTTPS with a read-only GITHUB_TOKEN from the app's secrets.
HOSTED = os.environ.get("UI_HOSTED") == "1" or str(ROOT).startswith("/mount/src")


def _has_gh() -> bool:
    import shutil
    return shutil.which("gh") is not None


@lru_cache(maxsize=1)
def gh_repo() -> str:
    import re
    import subprocess
    if os.environ.get("GITHUB_REPO"):
        return os.environ["GITHUB_REPO"]
    cmd = (["gh", "repo", "view", "--json", "nameWithOwner", "-q", ".nameWithOwner"] if _has_gh()
           else ["git", "config", "--get", "remote.origin.url"])
    try:
        out = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""
    m = re.search(r"github\.com[:/]([^/]+/[^/]+?)(?:\.git)?$", out)
    return m.group(1) if m else out


def gh_api(path: str, raw: bool = False) -> Optional[str]:
    """GET https://api.github.com/<path> (read-only): via `gh` when installed, else HTTPS + GITHUB_TOKEN."""
    import subprocess
    if _has_gh():
        cmd = ["gh", "api", path] + (["-H", "Accept: application/vnd.github.raw"] if raw else [])
        try:
            r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=30)
            return r.stdout if r.returncode == 0 else None
        except (OSError, subprocess.SubprocessError):
            return None
    import urllib.error
    import urllib.request
    token = os.environ.get("GITHUB_TOKEN")
    if not token:
        return None
    req = urllib.request.Request(f"https://api.github.com/{path}", headers={
        "Authorization": f"Bearer {token}", "X-GitHub-Api-Version": "2022-11-28",
        "Accept": "application/vnd.github.raw" if raw else "application/vnd.github+json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.read().decode("utf-8")
    except (OSError, urllib.error.URLError, ValueError):
        return None


def _gh_raw(path: str) -> Optional[str]:
    repo = gh_repo()
    return gh_api(f"repos/{repo}/contents/{path}", raw=True) if repo else None


def capacity(files: Dict[str, str]) -> Dict:
    """Workers + free capacity written by the scheduler (thesis_results/final/capacity.json); {} if absent."""
    try:
        return json.loads(files.get("capacity.json") or "{}")
    except ValueError:
        return {}


def running_guests(files: Dict[str, str]) -> List[str]:
    """Guest workers the scheduler currently sees holding a work unit."""
    return [w["worker"] for w in capacity(files).get("workers", [])
            if w["worker"] != "kaggle" and str(w.get("status", "")).startswith("running")]


def parse_dashboard(md: str) -> pd.DataFrame:
    """Condition x seed progress rows from DASHBOARD.md ("| C0 | 33 | `bar` | 1800/1800 |")."""
    rows, ds = [], None
    for line in md.splitlines():
        if line.startswith("## ") and line[3:].strip().lower() in ("ieee", "elliptic"):
            ds = line[3:].strip().lower()
        elif ds and line.startswith("| ") and "/" in line:
            cells = [c.strip() for c in line.strip("|").split("|")]
            if len(cells) == 4 and cells[0][:1] in "COG" and "/" in cells[3]:
                d, t = cells[3].split("/")
                if d.strip().isdigit() and t.strip().isdigit():
                    rows.append({"dataset": ds, "condition": cells[0], "seed": cells[1],
                                 "done": int(d), "total": int(t)})
    return pd.DataFrame(rows, columns=["dataset", "condition", "seed", "done", "total"])


def pct_history() -> pd.DataFrame:
    """% complete over time, from the scheduler's progress commits ("Progress: final 10.1% complete ...")."""
    import re
    repo = gh_repo()
    body = gh_api(f"repos/{repo}/commits?path=thesis_results/final/HEADLINE.txt&per_page=100") if repo else None
    try:
        commits = json.loads(body) if body else []
    except ValueError:
        commits = []
    lines = [f"{c['commit']['committer']['date']}\t{c['commit']['message']}" for c in commits
             if isinstance(c, dict) and "commit" in c]
    rows = []
    for line in lines:
        at, _, msg = line.partition("\t")
        m = re.search(r"([\d.]+)% complete \(([\d,]+)/([\d,]+)", msg)
        if m:
            rows.append({"at": pd.to_datetime(at, utc=True), "pct": float(m.group(1)),
                         "done": int(m.group(2).replace(",", "")), "total": int(m.group(3).replace(",", ""))})
    return pd.DataFrame(rows, columns=["at", "pct", "done", "total"]).sort_values("at")


def events(src_results: Optional[Path]) -> pd.DataFrame:
    p = (src_results or MIRROR / "results_final") / "events"
    rows = []
    for f in sorted(p.glob("*.jsonl")) if p.exists() else []:
        for line in f.read_text().splitlines()[-200:]:
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    return pd.DataFrame(rows)


def hf_token_present() -> bool:
    return bool(os.environ.get("HF_TOKEN"))


def download_final(progress=None) -> str:
    """Mirror results_final raw rows + tables + events from the HF store into results_ui/mirror.
    Needs HF_TOKEN in the environment (the UI never asks for it). Never writes to the store."""
    from huggingface_hub import snapshot_download
    MIRROR.mkdir(parents=True, exist_ok=True)
    snapshot_download(HF_REPO, repo_type="dataset", token=os.environ["HF_TOKEN"], local_dir=str(MIRROR),
                      allow_patterns=["results_final/*/*/seed*.jsonl", "results_final/tables/*/*",
                                      "results_final/events/*.jsonl"])
    return str(MIRROR / "results_final")


def signature(src: Source) -> str:
    """Changes whenever the source's data files change (cache key for persisted computations)."""
    files = []
    for base in (src.results, src.analysis):
        if base and base.exists():
            files += [p for p in base.rglob("*") if p.suffix in (".jsonl", ".parquet", ".json") and p.is_file()]
    return f"{len(files)}:{max((p.stat().st_mtime for p in files), default=0):.0f}"


def stage_json(src: Source, stage: str, ds: str) -> Dict[str, Dict]:
    """condition -> summary json of a per-condition stage output (faithfulness / latency)."""
    out: Dict[str, Dict] = {}
    for base in (src.results, src.analysis.parent if src.analysis else None):
        d = base / stage / ds if base else None
        if d and d.exists():
            for f in sorted(d.glob("*.json")):
                try:
                    out[f.stem] = json.loads(f.read_text())
                except ValueError:
                    continue
            if out:
                return out
    return out
