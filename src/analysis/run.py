"""Analysis pipeline entry point: load -> infer -> score -> figures -> exports.

  python -m src.analysis.run --profile final                 # final (audit gate: PASS/WARN only)
  python -m src.analysis.run --profile final --datasets ieee --interim
  python -m src.analysis.run --profile smoke --results results_smoke --out results_smoke/analysis

Output default: thesis_results/<profile>/analysis/ (thesis numbers ONLY for profile `final`;
every page of any other profile or of an interim run carries a warning banner).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional

import yaml

ROOT = Path(__file__).resolve().parents[2]


def banner_for(profile: str, interim: bool) -> str:
    if profile != "final":
        return f"{profile.upper()} DATA - NOT THESIS RESULTS"
    return "INTERIM - PARTIAL RESULTS, NOT FINAL" if interim else ""


CLASS_A = re.compile(r"^(C2a|C3a|O2a|S2a|R2a|O3a)(val)?$")


def class_a_parse_fail_only(audit: Dict) -> bool:
    """True when every FAIL is parse-fail in a class (a) condition: a fault effect, not a run defect
    (post hoc, decision log 6 Oct 2026; the parse-fail rule still applies to every other condition)."""
    fails = [i for i in audit.get("issues", []) if i.get("level") == "FAIL"]
    return bool(fails) and all(CLASS_A.match(str(i.get("condition", ""))) and "parse-fail" in i.get("check", "")
                               for i in fails)


def audit_gate(results: Path) -> Optional[str]:
    """Final analysis needs a passing audit (PASS or WARN), or a FAIL made only of class (a) parse-fail
    (decision log 6 Oct). Returns a reason to stop, or None."""
    p = results / "audit.json"
    if not p.exists():
        return "no audit.json (run src.eval.audit_results first)"
    a = json.loads(p.read_text())
    verdict = a.get("verdict")
    if verdict in ("PASS", "WARN") or (verdict == "FAIL" and class_a_parse_fail_only(a)):
        return None
    return f"audit verdict {verdict}"


def run(profile: str, results: Optional[Path] = None, datasets: Optional[List[str]] = None,
        out: Optional[Path] = None, interim: bool = False, n_boot: Optional[int] = None,
        figures: bool = True) -> Dict:
    from src.analysis import export, inference, scorecard
    from src.analysis.load import drop_incomplete, load_cases, save
    prof = yaml.safe_load((ROOT / "configs" / "profiles.yaml").read_text())[profile]
    results = Path(results or ROOT / prof["results"])
    datasets = datasets or prof["datasets"].split(",")
    out = Path(out or ROOT / "thesis_results" / profile / "analysis")
    if profile == "final" and not interim:
        stop = audit_gate(results)
        if stop:
            return {"status": "blocked", "reason": stop}
    banner = banner_for(profile, interim)
    spec = inference.load_hypotheses()
    if n_boot:
        spec["bootstrap"]["n_boot"] = n_boot
    # case files are read from <results>/cases only (where `final` keeps them), never from the repo's data/
    cases, incomplete = drop_incomplete(load_cases(results, datasets), results, None, prof.get("seeds"))
    datasets = [d for d in datasets if (cases.dataset == d).any()]
    if not datasets:
        return {"status": "empty", "reason": "no case results found"}
    findings = inference.evaluate(cases, results, datasets, spec)
    score = scorecard.scorecard(cases, results, datasets)
    quality = scorecard.run_quality(results, cases)
    if quality.get("audit_verdict") == "FAIL" and (results / "audit.json").exists() and \
            class_a_parse_fail_only(json.loads((results / "audit.json").read_text())):
        quality["audit_note"] = ("FAIL only on class (a) parse-fail: treated as a fault effect (decision log 6 Oct, "
                                 "post hoc); sensitivity without parse-fail rows in T18")
    figs, skipped = {}, {}
    if figures:
        from src.analysis.figures import Figures
        res = Figures(cases, results, findings, score, out / "figures", banner).all(datasets)
        figs, skipped = res["made"], res["skipped"]
    skipped.update({f"excluded {k}": v for k, v in incomplete.items()})
    counts = inference.counts(findings)
    dm = None
    try:                                     # decision map T16/F15 (pre-registered 5 Oct); never blocks H1-H14
        from src.analysis import decision_map
        from src.analysis.load import thresholds as thr_of
        dm_cases, dm_thr = cases, {d: thr_of(results, d) for d in datasets}
        if profile == "final":
            decision_map.export_rows(cases, out)                 # for the cross-profile (harness) map
        else:                                                    # e.g. harness: add final's C1, C3, O designs
            dm_cases, dm_thr = decision_map.with_final(cases, dm_thr, datasets, ROOT)
        dm = decision_map.compute(dm_cases, dm_thr, datasets,
                                  ROOT / "thesis_results" / "final" / "baseline", spec["bootstrap"]["n_boot"])
        if figures:
            figs.update(decision_map.figures(dm, out / "figures", banner))
    except Exception as exc:
        skipped["F15"] = f"failed: {type(exc).__name__}: {exc}"
    T = export.build_tables(results, datasets, findings, score, quality)
    T.update(review_tables(cases, results, datasets, profile, spec["bootstrap"]["n_boot"], skipped,
                           ROOT / prof.get("cases_dir", "data/cases"), findings=findings, spec=spec, dm=dm))
    meta = {"profile": profile, "datasets": datasets, "interim": interim,
            "generated": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "hypotheses_version": spec.get("version"), "registered": spec.get("registered"),
            "n_boot": spec["bootstrap"]["n_boot"], "excluded_incomplete": incomplete}
    export.write_all(out, findings, score, quality, figs, skipped, T, banner, meta, counts)
    save(cases, out / "cases.parquet")
    return {"status": "ok", "out": str(out), "counts": counts, "figures": len(figs),
            "skipped": skipped, "banner": banner, "datasets": datasets}


def review_tables(cases, results: Path, datasets: List[str], profile: str, n_boot: int, skipped: Dict,
                  cases_dir: Optional[Path] = None, baseline: Optional[Path] = None,
                  findings: Optional[List[Dict]] = None, spec: Optional[Dict] = None,
                  dm: Optional[Dict] = None) -> Dict:
    """Supervisor-review tables, pre-registered 4 Oct (decision log): T10/T10b LightGBM on the same case
    IDs, T11 scale-confusion audit, T12 judge overhead, T13 RQ1 map vs C0 (proposal wording); secondary
    analyses pre-registered later on 4 Oct: T14 injected-only contrasts, T15 MDE per finding. Each is skipped (with the reason) if its input is
    missing or it fails, so they never block the pre-registered H1-H14 analysis."""
    from src.analysis import (baseline as bl, decision_map, injected, judge_cost, power, robustness, rq1,
                              scale_audit, sensitivity)
    from src.analysis.load import thresholds
    base = baseline or ROOT / "thesis_results" / profile / "baseline"
    out: Dict = {}
    jobs = (("T10", lambda: bl.tables(cases, base, {d: thresholds(results, d) for d in datasets},
                                      datasets, n_boot)),
            ("T11", lambda: scale_audit.tables(results, datasets)),
            ("T12", lambda: judge_cost.tables(results, datasets, cases_dir)),
            ("T13", lambda: rq1.tables(results, datasets)),
            ("T14", lambda: injected.tables(cases, {d: thresholds(results, d) for d in datasets},
                                            datasets, n_boot)),
            ("T15", lambda: power.tables(findings or [], spec or {})),
            ("T18", lambda: sensitivity.tables(cases, results, datasets, spec or {}, findings or [])),
            ("T16", lambda: decision_map.tables(cases, {d: thresholds(results, d) for d in datasets}, datasets,
                                                base, n_boot, res=dm) if dm else {}),
            ("TB2-TB4", lambda: robustness.tables(ROOT, profile)))
    for name, job in jobs:
        try:
            got = job()
            out.update(got)
            if not got:
                skipped[name] = "input not available yet"
        except Exception as exc:                       # report, never block the main analysis
            skipped[name] = f"failed: {type(exc).__name__}: {exc}"
    return out


def summary_line(res: Dict) -> str:
    """Counts only (safe for notifications)."""
    if res.get("status") != "ok":
        return f"analysis {res.get('status')}: {res.get('reason')}"
    c = res["counts"]
    return (f"analysis ready ({', '.join(res['datasets'])}{', INTERIM' if 'INTERIM' in res['banner'] else ''}): "
            f"{c.get('SUPPORTED', 0)} supported, {c.get('NOT SUPPORTED', 0)} not supported, "
            f"{c.get('INCONCLUSIVE', 0)} inconclusive; {res['figures']} figures")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="final")
    ap.add_argument("--results", default=None)
    ap.add_argument("--datasets", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--interim", action="store_true")
    ap.add_argument("--n-boot", type=int, default=None, help="override (tests only); default from hypotheses.yaml")
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args(argv)
    res = run(a.profile, Path(a.results) if a.results else None,
              a.datasets.split(",") if a.datasets else None, Path(a.out) if a.out else None,
              a.interim, a.n_boot, not a.no_figures)
    print(json.dumps({k: v for k, v in res.items() if k != "skipped"}, indent=2))
    print(summary_line(res))
    return 0 if res["status"] == "ok" else 3


if __name__ == "__main__":
    sys.exit(main())
