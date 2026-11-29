"""Scale-confusion audit (0-1 vs 0-100), pre-registered in docs/decision_log.md (2026-10-04).

Agents emit 0-100 (prompt set v2); `to_unit()` converts to 0-1 before the next agent sees the
value, and the risk / justifier prompts say "shown on a 0-1 scale (0.73 = 73)". The risk is that an
SLM still reads 0.73 as "0.73 out of 100". Read-only checks on the logged turns:

  S1 every rendered score (fraud_signal, risk_score, prob) in [0, 1]      pass: 0 violations
  S2 collapse: upstream >= 0.5 but next agent <= 0.05                     pass: <= 2% of cases
  S3 Spearman rho upstream -> downstream                                  pass: rho > 0.3
  S4 fault (c): corrupted risk score in [0.70, 0.95] or [0.05, 0.30]      pass: 100%

S1-S3 use clean conditions only (no fault injected). A failure is a finding and a limitation, never
a reason to rerun or edit prompts (frozen).
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from src.obs.jsonl import read_rows

CLEAN_RE = re.compile(r"^(C0|C1|O1|G0|G1)(val)?$")
FAULT_C_RE = re.compile(r"^(C2c|C3c|O2c)(val)?$")
NUM = re.compile(r"\b(fraud_signal|risk_score|prob):\s*(-?\d+(?:\.\d+)?(?:[eE]-?\d+)?)")
PAIRS = (("detector", "fraud_signal", "risk", "risk_score"),
         ("risk", "risk_score", "justifier", "prob"))
COLLAPSE_HI, COLLAPSE_LO = 0.5, 0.05
PASS = {"S1": 0, "S2": 0.02, "S3": 0.3, "S4": 1.0}


def scores_of(turns: List[dict]) -> Dict[str, Dict[str, float]]:
    """agent -> {field: value} from the LAST turn of each agent (re-invocations overwrite)."""
    out: Dict[str, Dict[str, float]] = {}
    for t in turns or []:
        vals = {k: float(v) for k, v in NUM.findall(t.get("output_text") or "")}
        if vals:
            out[t.get("agent", "?")] = vals
    return out


def collect(results: Path | str, datasets: List[str]) -> pd.DataFrame:
    """One row per case × condition × seed with the parsed agent scores."""
    results, rows = Path(results), []
    for ds in datasets:
        for cdir in sorted(p for p in results.glob(f"*/{ds}") if p.is_dir()):
            cond = cdir.parent.name
            clean, fault_c = bool(CLEAN_RE.match(cond)), bool(FAULT_C_RE.match(cond))
            if not (clean or fault_c):
                continue
            for f in sorted(cdir.glob("seed*.jsonl")):
                for r in read_rows(f, drop=("graph",))[0]:
                    s = scores_of(r.get("turns"))
                    hit = [t for t in r.get("turns") or [] if t.get("agent") == "risk" and t.get("fault_label") == 1]
                    corrupted = scores_of(hit[:1]).get("risk", {}).get("risk_score")   # the injected turn,
                    rows.append({"dataset": ds, "condition": cond, "clean": clean, "case_id": r.get("case_id"),
                                 "fault_injected": bool(r.get("fault_injected")),
                                 "fraud_signal": s.get("detector", {}).get("fraud_signal"),
                                 "risk_score": s.get("risk", {}).get("risk_score"),
                                 "prob_turn": (s.get("justifier") or s.get("single") or {}).get("prob"),
                                 "prob": r.get("prob"), "corrupted_risk": corrupted})
    return pd.DataFrame(rows)


def audit(df: pd.DataFrame) -> pd.DataFrame:
    """T11: one row per dataset × check, with the value and the pre-registered pass rule."""
    from scipy.stats import spearmanr
    out = []
    for ds in sorted(df.dataset.unique()) if len(df) else []:
        d = df[df.dataset == ds]
        c = d[d.clean]
        vals = pd.concat([c[k] for k in ("fraud_signal", "risk_score", "prob_turn", "prob")]).dropna()
        bad = int(((vals < 0) | (vals > 1)).sum())
        out.append({"dataset": ds, "check": "S1 scores in [0,1]", "pair": "all agents", "n": len(vals),
                    "value": bad, "rule": "= 0", "pass": bad == PASS["S1"]})
        for up, uf, dn, dfield in PAIRS:
            col_dn = "prob" if dfield == "prob" else dfield
            p = c[[uf, col_dn]].dropna()
            if len(p) < 3:
                continue
            hi = p[p[uf] >= COLLAPSE_HI]
            rate = float((hi[col_dn] <= COLLAPSE_LO).mean()) if len(hi) else 0.0
            out.append({"dataset": ds, "check": "S2 collapse rate", "pair": f"{up}→{dn}", "n": len(hi),
                        "value": rate, "rule": "≤ 0.02", "pass": rate <= PASS["S2"]})
            rho = float(spearmanr(p[uf], p[col_dn]).statistic) if p[uf].nunique() > 1 else float("nan")
            out.append({"dataset": ds, "check": "S3 Spearman ρ", "pair": f"{up}→{dn}", "n": len(p),
                        "value": rho, "rule": "> 0.3", "pass": bool(rho > PASS["S3"])})
        fc = d[~d.clean].corrupted_risk.dropna()          # not a later GNN re-run of the risk agent
        if len(fc):
            ok = float((fc.between(0.70, 0.95) | fc.between(0.05, 0.30)).mean())
            out.append({"dataset": ds, "check": "S4 fault (c) range", "pair": "risk (corrupted)", "n": len(fc),
                        "value": ok, "rule": "= 1.0", "pass": ok >= PASS["S4"]})
    return pd.DataFrame(out)


def tables(results: Path | str, datasets: List[str]) -> Dict[str, tuple]:
    df = collect(results, datasets)
    if df.empty:
        return {}
    return {"T11": (audit(df), "Scale-confusion audit (0–1 vs 0–100; pre-registered checks S1–S4).")}


def main(argv: Optional[List[str]] = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", required=True)
    ap.add_argument("--datasets", default="ieee,elliptic")
    a = ap.parse_args(argv)
    t = audit(collect(a.results, a.datasets.split(",")))
    print(t.to_string(index=False) if len(t) else "no clean or fault-(c) rows found")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
