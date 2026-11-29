"""Automatic review of a finished run: is every planned condition complete and clean?

  python -m src.eval.audit_results --profile final

Checks, per dataset and condition the profile's stages call for:
  * results exist for every configured seed
  * every case of the condition's case set was logged (no silently missing cases)
  * parse-fail rate <= 5% (HB v3 P3 gate)
  * thresholds came from clean validation runs, never from test
and that CONCLUSIONS.md was written. Writes <results>/AUDIT.md + audit.json.
  * result files: torn/unparseable lines, duplicate case rows (FAIL if they disagree), malformed rows
  * prompt truncation at the model context (V7) and outputs at the max_tokens cap (V8)
and writes missingness.csv: missing cases per condition x seed (with failure reasons from
errors/<cond>_<ds>.jsonl when present) and, per paired comparison, how many cases are shared.
Verdict: PASS (all checks), WARN (minor: parse-fail 5-10%, a few missing cases, any truncation),
FAIL (a condition or seed missing, a test-tuned threshold, malformed or conflicting rows,
truncation in > 1% of a condition's turns).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import yaml

from src.eval.truncation import collect, summarise
from src.obs.jsonl import read_rows

ROOT = Path(__file__).resolve().parents[2]
STAGE_OF = {"c0": "clean", "c1": "clean", "c2": "faults", "c3": "hardened",
            "o1": "planb", "o2": "planb", "g0": "gemma", "g1": "gemma",
            "s1": "star", "s2": "star", "r1": "guard", "r2": "guard", "o3": "o3"}   # harness


PAIRS = ([("C0", "C1"), ("C1", "O1"), ("C0", "G0"), ("C1", "G1")]
         + [(a, b + f) for f in "abcd" for a, b in (("C1", "C2"), ("O1", "O2"))]
         + [(a + f, b + f) for f in "abcd" for a, b in (("C2", "C3"), ("C2", "O2"))])


def _lines(p: Path) -> List[dict]:
    return read_rows(p)[0]


def row_problem(r: dict, case_ids: set) -> str:
    """V2 (on read): the fields every analysis relies on. Empty string = row is fine."""
    if r.get("label") not in (0, 1):
        return "label not 0/1"
    if r.get("pred") not in (0, 1):
        return "pred not 0/1"
    try:
        p = float(r.get("prob"))
    except (TypeError, ValueError):
        return "prob missing"
    if not 0.0 <= p <= 1.0:
        return "prob outside [0, 1]"
    if case_ids and r.get("case_id") not in case_ids:
        return "case_id not in the case set"
    return ""


def _error_reasons(results: Path, cond: str, ds: str) -> Dict[tuple, str]:
    """(seed, case_id) -> last recorded failure, from the runner's errors/ log (E1b)."""
    out = {}
    for e in read_rows(results / "errors" / f"{cond}_{ds}.jsonl", dedup=False)[0]:
        out[(e.get("seed"), e["case_id"])] = f"{e.get('type', '?')} x{e.get('attempt', 1)}"
    return out


def expected(ds: str, stages: List[str], seeds_override) -> List[dict]:
    out = []
    cfgs = sorted((ROOT / "configs" / ds).glob("*.yaml")) + sorted((ROOT / "configs" / "harness" / ds).glob("*.yaml"))
    for cfg in cfgs:                       # harness configs count only for the harness stages
        c = yaml.safe_load(cfg.read_text())
        if STAGE_OF.get(cfg.stem[:2]) not in stages:
            continue
        seeds = ([int(s) for s in str(seeds_override).split(",")] if seeds_override
                 else c["seeds"])
        out.append({"condition": c["condition"], "cases": Path(c["cases"]).name, "seeds": seeds})
    return out


def _by_condition(groups: List[dict]) -> List[dict]:
    out: Dict[str, dict] = {}
    for g in groups:
        o = out.setdefault(g["condition"], {"condition": g["condition"], "turns": 0, "suspect": 0,
                                            "out_at_cap": 0})
        o["turns"] += g["turns"]
        o["suspect"] += max(g["near_ceiling"], g["over_context_est"])
        o["out_at_cap"] += g["out_at_cap"]
    return list(out.values())


def _write_missingness(results: Path, miss_rows: List[dict], ids_of: Dict, case_file: Dict) -> None:
    """V11: missing cases per run, and how many cases each paired comparison really shares."""
    import csv
    lines = [{"kind": "run", **r} for r in miss_rows]
    for (ds, cond_a, seed), a in sorted(ids_of.items()):
        for x, y in PAIRS:
            if x != cond_a or (ds, y, seed) not in ids_of:
                continue
            if case_file.get((ds, x)) != case_file.get((ds, y)):
                continue                                   # different case sets: not paired
            b = ids_of[(ds, y, seed)]
            n = next(r["n_cases"] for r in miss_rows if r["dataset"] == ds and r["condition"] == x)
            shared = len(a & b)
            lines.append({"kind": "pair", "dataset": ds, "condition": f"{x}->{y}", "seed": seed,
                          "n_cases": n, "present": shared, "missing": n - shared,
                          "with_failure_record": "", "reasons": f"dropped {1 - shared / max(n, 1):.1%}"})
    if not lines:
        return
    cols = ["kind", "dataset", "condition", "seed", "n_cases", "present", "missing",
            "with_failure_record", "reasons"]
    with (results / "missingness.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(lines)


def audit(results: Path, cases_dir: Path, datasets: List[str], stages: List[str],
          seeds_override=None) -> Dict:
    checks = []

    def add(level, ds, cond, msg):
        checks.append({"level": level, "dataset": ds, "condition": cond, "check": msg})

    miss_rows, ids_of, case_file = [], {}, {}
    for ds in datasets:
        for e in expected(ds, stages, seeds_override):
            case_ids = {c["case_id"] for c in _lines(cases_dir / e["cases"])}
            n_cases = len(case_ids)
            reasons = _error_reasons(results, e["condition"], ds)
            case_file[(ds, e["condition"])] = e["cases"]
            for seed in e["seeds"]:
                f = results / e["condition"] / ds / f"seed{seed}.jsonl"
                rows, st = read_rows(f)
                if st["bad"]:
                    add("WARN", ds, e["condition"], f"seed {seed}: {st['bad']} unreadable line(s) skipped")
                if st["dup_conflict"]:
                    add("FAIL", ds, e["condition"], f"seed {seed}: {st['dup_conflict']} duplicate case(s) "
                                                     "with different verdicts")
                elif st["dup"]:
                    add("WARN", ds, e["condition"], f"seed {seed}: {st['dup']} duplicate case row(s) (first kept)")
                bad = [p for p in (row_problem(r, case_ids) for r in rows) if p]
                if bad:
                    add("FAIL", ds, e["condition"], f"seed {seed}: {len(bad)} malformed row(s), e.g. {bad[0]}")
                present = {r["case_id"] for r in rows}
                ids_of[(ds, e["condition"], seed)] = present
                lost = sorted(case_ids - present)
                miss_rows.append({"dataset": ds, "condition": e["condition"], "seed": seed,
                                  "n_cases": n_cases, "present": len(present & case_ids),
                                  "missing": len(lost),
                                  "with_failure_record": sum((seed, c) in reasons for c in lost),
                                  "reasons": "; ".join(sorted({reasons[(seed, c)] for c in lost
                                                               if (seed, c) in reasons}))[:200]})
                if not rows:
                    add("FAIL", ds, e["condition"], f"seed {seed}: no results")
                    continue
                missing = len(lost)
                if missing > max(2, 0.02 * n_cases):
                    add("FAIL", ds, e["condition"], f"seed {seed}: {missing}/{n_cases} cases missing")
                elif missing > 0:
                    add("WARN", ds, e["condition"], f"seed {seed}: {missing}/{n_cases} cases missing")
                pf = sum(bool(r.get("parse_fail")) for r in rows) / len(rows)
                if pf > 0.10:
                    add("FAIL", ds, e["condition"], f"seed {seed}: parse-fail {pf:.1%} > 10%")
                elif pf > 0.05:
                    add("WARN", ds, e["condition"], f"seed {seed}: parse-fail {pf:.1%} > 5%")
        # V7 / V8: prompt truncation at the model context, outputs at the max_tokens cap
        try:
            max_tok = int(yaml.safe_load((ROOT / "configs" / "models.yaml").read_text())["primary"]["max_tokens"])
            tr = summarise(collect(results, f"*/{ds}/seed*.jsonl"), max_tok)
            for g in _by_condition(tr["groups"]):
                share = g["suspect"] / max(g["turns"], 1)
                if share > 0.01:
                    add("FAIL", ds, g["condition"], f"prompt truncation suspected in {share:.1%} of turns "
                                                    "(> 1%: decide with the supervisor; ERROR_HANDLING_PLAN V7)")
                elif g["suspect"]:
                    add("WARN", ds, g["condition"], f"prompt truncation suspected in {g['suspect']} turn(s)")
                if g["out_at_cap"] / max(g["turns"], 1) > 0.01:
                    add("WARN", ds, g["condition"], f"{g['out_at_cap']} output(s) hit the max_tokens cap")
        except Exception as exc:                       # an informative check must not block the audit
            add("WARN", ds, "-", f"truncation check skipped: {type(exc).__name__}")
        thr = results / "tables" / ds / "thresholds.json"
        if thr.exists():
            for k, v in json.loads(thr.read_text()).items():
                if "TEST" in str(v.get("source", "")):
                    add("FAIL", ds, k, "threshold tuned on TEST data")
        elif "report" in stages:
            add("FAIL", ds, "-", "no thresholds.json (report stage missing)")
    if "report" in stages and not (results / "CONCLUSIONS.md").exists():
        add("FAIL", "-", "-", "CONCLUSIONS.md not written")
    _write_missingness(results, miss_rows, ids_of, case_file)
    levels = {c["level"] for c in checks}
    verdict = "FAIL" if "FAIL" in levels else "WARN" if "WARN" in levels else "PASS"
    n_cond = sum(len(expected(ds, stages, seeds_override)) for ds in datasets)
    return {"verdict": verdict, "conditions_expected": n_cond, "issues": checks}


def main(argv=None) -> Dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="final")
    ap.add_argument("--results", default=None)
    ap.add_argument("--cases-dir", default=None)
    a = ap.parse_args(argv)
    prof = yaml.safe_load((ROOT / "configs" / "profiles.yaml").read_text())[a.profile]
    results = Path(a.results or ROOT / prof["results"])
    cases_dir = Path(a.cases_dir or ROOT / prof["cases_dir"])
    res = audit(results, cases_dir, prof["datasets"].split(","), prof["stages"], prof.get("seeds"))
    (results / "audit.json").write_text(json.dumps(res, indent=2))
    md = [f"# Automatic results audit ({a.profile}): **{res['verdict']}**", "",
          f"{res['conditions_expected']} condition runs expected. "
          f"{len(res['issues'])} issue(s).", ""]
    md += [f"- {c['level']}: {c['dataset']} {c['condition']}: {c['check']}" for c in res["issues"]]
    (results / "AUDIT.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return res


if __name__ == "__main__":
    main()
