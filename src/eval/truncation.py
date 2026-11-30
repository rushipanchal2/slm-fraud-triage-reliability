"""Prompt / output truncation signals per turn (robustness plan V7, V8).

Ollama runs with a 4,096-token context and cuts longer prompts without an error. Two signals per
turn: the prompt tokens the server reports (`in_tok`; a pile-up just under the ceiling means
truncation) and the prompt length estimated from the stored input text (characters x a
tokens-per-character ratio calibrated on short turns, plus the system prompt). Output truncation:
`out_tok` at the `max_tokens` cap. Used by scripts/check_run.py and src/eval/audit_results.py.
"""
from __future__ import annotations

import os
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

from src.obs.jsonl import read_rows

ROOT = Path(__file__).resolve().parents[2]
CONTEXT = int(os.environ.get("TOPIC1_CONTEXT_TOKENS", 4096))
PROMPT_DIR = ROOT / "src" / "llm" / "prompts"


def _system_chars(role: str, version: str) -> int:
    for name in (f"{role}_{version}.txt", f"{role}_v2.txt", f"{role}_v1.txt"):
        p = PROMPT_DIR / name
        if p.exists():
            return len(p.read_text(encoding="utf-8"))
    return 0


def collect(results: Path, pattern: str = "*/*/seed*.jsonl") -> List[dict]:
    """One record per turn: where it came from and its token / character counts."""
    turns = []
    for f in sorted(Path(results).glob(pattern)):
        cond, ds = f.parent.parent.name, f.parent.name
        for r in read_rows(f)[0]:
            ps = r.get("prompt_set", "v1")
            for t in r.get("turns") or []:
                if not t.get("n_calls"):
                    continue                      # skipped step (fault d): no model call
                role = "single" if cond.upper().startswith(("C0", "G0")) and t["agent"] == "justifier" \
                    else ("review" if t["agent"] == "orchestrator" else t["agent"])
                ver = str(t.get("prompt_version") or ps)
                if ver == "v1" and ps == "v2" and role != "review":
                    ver = "v2"
                turns.append({"condition": cond, "dataset": ds, "role": role,
                              "in_tok": int(t.get("in_tok") or 0), "out_tok": int(t.get("out_tok") or 0),
                              "chars": len(t.get("input_text") or "") + _system_chars(role, ver),
                              "calls": int(t.get("n_calls") or 1)})
    return turns


def tokens_per_char(turns: List[dict]) -> float:
    """Calibrate on turns far below the ceiling (cannot have been truncated)."""
    ok = [(t["in_tok"] / t["calls"], t["chars"]) for t in turns
          if t["chars"] and 0 < t["in_tok"] / t["calls"] < 0.6 * CONTEXT]
    if not ok:
        return 0.25
    return sum(a for a, _ in ok) / max(sum(c for _, c in ok), 1)


def _pct(xs: List[int], q: float) -> int:
    if not xs:
        return 0
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def summarise(turns: List[dict], max_tokens: int, near: Optional[int] = None) -> Dict:
    near = near or CONTEXT - max_tokens
    ratio = tokens_per_char(turns)
    groups: Dict[tuple, List[dict]] = defaultdict(list)
    by_role: Dict[tuple, List[dict]] = defaultdict(list)
    for t in turns:
        groups[(t["condition"], t["dataset"], t["role"])].append(t)
        by_role[(t["dataset"], t["role"])].append(t)
    # numbers-heavy case text and prose prompts tokenise differently: calibrate per dataset x role
    role_ratio = {k: tokens_per_char(v) if len(v) >= 20 else ratio for k, v in by_role.items()}
    rows = []
    for (cond, ds, role), ts in sorted(groups.items()):
        per_call = [t["in_tok"] // t["calls"] for t in ts]
        est = [int(t["chars"] * role_ratio[(ds, role)]) for t in ts]
        rows.append({"condition": cond, "dataset": ds, "role": role, "turns": len(ts),
                     "in_p50": _pct(per_call, .5), "in_p95": _pct(per_call, .95), "in_max": max(per_call),
                     "est_max": max(est),
                     "near_ceiling": sum(x >= near for x in per_call),
                     "over_context_est": sum(x > CONTEXT for x in est),
                     "out_at_cap": sum(t["out_tok"] // t["calls"] >= max_tokens for t in ts)})
    n = len(turns) or 1
    tot = {k: sum(r[k] for r in rows) for k in ("turns", "near_ceiling", "over_context_est", "out_at_cap")}
    affected = max(tot["near_ceiling"], tot["over_context_est"])
    verdict = ("none" if affected == 0 else "<=1%" if affected / n <= 0.01 else ">1%")
    return {"context": CONTEXT, "near_threshold": near, "max_tokens": max_tokens,
            "tokens_per_char": round(ratio, 4), "totals": tot,
            "share_truncation_suspect": round(affected / n, 4),
            "share_out_at_cap": round(tot["out_at_cap"] / n, 4),
            "v7_rule": verdict, "groups": rows}


def render(s: Dict) -> str:
    t = s["totals"]
    out = [f"## Run check (context {s['context']}, near-ceiling >= {s['near_threshold']}, "
           f"output cap {s['max_tokens']}, {s['tokens_per_char']} tokens/char)",
           f"turns {t['turns']:,} · near ceiling {t['near_ceiling']:,} · over context (est.) "
           f"{t['over_context_est']:,} · output at cap {t['out_at_cap']:,}",
           f"**V7 truncation suspect: {s['share_truncation_suspect']:.2%} of turns -> rule '{s['v7_rule']}'** "
           f"(none: record it · <=1%: keep + sensitivity analysis · >1%: report as a limitation)",
           f"V8 output at cap: {s['share_out_at_cap']:.2%} of turns", "",
           "| condition | ds | role | turns | in p50 | in p95 | in max | est max | near | over(est) | out@cap |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in s["groups"]:
        out.append(f"| {r['condition']} | {r['dataset']} | {r['role']} | {r['turns']} | {r['in_p50']} | "
                   f"{r['in_p95']} | {r['in_max']} | {r['est_max']} | {r['near_ceiling']} | "
                   f"{r['over_context_est']} | {r['out_at_cap']} |")
    return "\n".join(out)


