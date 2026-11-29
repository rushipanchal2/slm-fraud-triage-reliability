"""E2: one plain-English answer per research question, built only from findings.json verdicts.

No number here is recomputed: sentences quote the pre-registered verdicts (and, in expert mode, the
estimates and CIs already stored in findings.json).
"""
from __future__ import annotations

from typing import Dict, List

FAULT = {"a": "a bad prompt", "b": "a lost/garbled message", "c": "a corrupted risk score", "d": "a skipped step"}

RQS = [
    {"rq": "RQ0", "title": "Does a team of agents beat one model?", "ids": ["H1"], "view": "Charts"},
    {"rq": "RQ1", "title": "Do the faults hurt the team?", "ids": ["H2", "H3", "H10"], "view": "Charts"},
    {"rq": "RQ2", "title": "Does the GNN watchdog repair the damage?", "ids": ["H4", "H5", "H6"], "view": "Charts"},
    {"rq": "Topology", "title": "Is a manager (orchestrator) better than the watchdog?", "ids": ["H7", "H8", "H9"],
     "view": "Charts"},
]


def _list(faults: List[str]) -> str:
    names = [FAULT.get(f, f) for f in faults]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _by_fault(fs: List[Dict], base: str, verdict: str) -> List[str]:
    return sorted(f["fault"] for f in fs if f["base"] == base and f.get("fault") and f["verdict"] == verdict)


def _bases(fs: List[Dict], prefix: str) -> List[Dict]:
    return [f for f in fs if f["base"].startswith(prefix) and not f["base"][len(prefix):].isdigit()]


def sentence(rq: str, fs: List[Dict]) -> str:
    """Plain answer for one RQ on one dataset's findings."""
    out: List[str] = []
    if rq == "RQ0":
        h = next((f for f in fs if f["base"] == "H1"), None)
        if h:
            if h["verdict"] == "SUPPORTED":
                better = (h.get("estimate") or 0) > 0
                out.append(f"Yes — the team ranks fraud {'better' if better else 'worse'} than a single model, "
                           "and the difference is clear.")
            elif h["verdict"] == "NOT SUPPORTED":
                out.append("No clear difference between the team and a single model.")
            else:
                out.append("Not enough evidence yet to tell the team and a single model apart.")
    elif rq == "RQ1":
        hurt, unclear = _by_fault(fs, "H2", "SUPPORTED"), [f["fault"] for f in fs if f["base"] == "H2"
                                                           and f["verdict"] != "SUPPORTED" and f.get("fault")]
        if hurt:
            out.append(f"{_list(hurt).capitalize()} clearly made the team worse.")
        if unclear:
            out.append(f"For {_list(sorted(unclear))} the damage was not clear.")
        h3 = next((f for f in fs if f["base"] == "H3"), None)
        if h3 and h3["verdict"] == "SUPPORTED":
            out.append("Some faults hurt clearly more than others.")
        faith = _by_fault(fs, "H10", "SUPPORTED")
        if faith:
            out.append(f"Explanations became less faithful under {_list(faith)}.")
    elif rq == "RQ2":
        fixed = _by_fault(fs, "H4", "SUPPORTED")
        if fixed:
            out.append(f"The watchdog clearly won back accuracy lost to {_list(fixed)}.")
        notfixed = sorted(f["fault"] for f in fs if f["base"] == "H4" and f["verdict"] != "SUPPORTED" and f.get("fault"))
        if notfixed:
            out.append(f"It did not clearly repair {_list(notfixed)}.")
        h6 = next((f for f in fs if f["base"] == "H6"), None)
        if h6:
            out.append("It reliably points at the broken agent." if h6["verdict"] == "SUPPORTED"
                       else "It does not yet reliably point at the broken agent.")
        h5 = next((f for f in fs if f["base"] == "H5"), None)
        if h5:
            out.append("The graph network beats simpler detectors." if h5["verdict"] == "SUPPORTED"
                       else "Simpler detectors do about as well as the graph network.")
    elif rq == "Topology":
        h7 = next((f for f in fs if f["base"] == "H7"), None)
        if h7:
            out.append("Without faults, the orchestrator " + ("detects differently from" if h7["verdict"] == "SUPPORTED"
                                                              else "detects about as well as") + " the plain team.")
        diff = _by_fault(fs, "H8", "SUPPORTED")
        if diff:
            out.append(f"Under {_list(diff)}, the orchestrator and the watchdog recover differently.")
        elif any(f["base"] == "H8" for f in fs):
            out.append("Under faults, the orchestrator and the watchdog recover about equally.")
    return " ".join(out) or "No verdict yet."


def answers(findings: Dict) -> List[Dict]:
    """[{rq, title, view, by_dataset: {ds: sentence}, hyps: [findings]}] for the Home cards."""
    fs = findings.get("findings", [])
    res = []
    for q in RQS:
        hyps = [f for f in fs if any(f["base"] == i or (f["base"].startswith(i) and f["base"][len(i):].isalpha())
                                     for i in q["ids"])]
        dss = sorted({f["dataset"] for f in hyps if f["dataset"] != "all"})
        res.append({**q, "hyps": hyps, "by_dataset": {d: sentence(q["rq"], [f for f in hyps if f["dataset"] == d])
                                                      for d in dss}})
    return res


def whisker_html(f: Dict, width: int = 220) -> str:
    """Tiny CSS dot-and-whisker of a stored estimate and CI (no recomputation)."""
    est, lo, hi = f.get("estimate"), f.get("ci_low"), f.get("ci_high")
    if any(v is None or v != v for v in (est, lo, hi)):      # missing or NaN
        return ""
    span = max(abs(lo), abs(hi), abs(est), 1e-9) * 1.15

    def x(v):
        return (v / span + 1) / 2 * width
    sure = lo > 0 or hi < 0
    col = "#16A34A" if sure else "#94A3B8"
    return (f'<div class="whisk" style="width:{width}px"><div class="zero" style="left:{x(0):.0f}px"></div>'
            f'<div class="bar" style="left:{x(lo):.0f}px;width:{max(x(hi) - x(lo), 2):.0f}px;background:{col}"></div>'
            f'<div class="dot" style="left:{x(est) - 6:.0f}px;background:{col}"></div></div>'
            f'<div style="font-size:.78rem;opacity:.75">{est:+.3f} [{lo:+.3f}, {hi:+.3f}]</div>')
