"""Judge token / compute overhead (post hoc estimate), pre-registered in docs/decision_log.md
(2026-10-04). `src/eval/faithfulness.py` is frozen and does not log judge tokens, so:

  calls per scored rationale = n_claims + 2 (claims + one verdict per claim + rubric; 0 if empty)
                               -> exact, from the logged per_case records
  input tokens  = claim call (CLAIM_PROMPT + rationale)
                + per claim (VERDICT_PROMPT + case text + claim ≈ rationale / n_claims)
                + rubric (RUBRIC_PROMPT + case text + rationale)            -> estimate
  output tokens ≈ claims JSON (≈ rationale) + 15 per verdict + 15 rubric   -> estimate
  GPU time      = faithfulness-stage minutes / all stage minutes (pipeline_state_*.json)

Tokenizer: Qwen3 (llama3.1's is gated) with a chars/4 fallback; the table says which was used.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import pandas as pd

SMALL_OUT = 15                       # tokens: a verdict or rubric JSON object


def tokenizer() -> Tuple[Callable[[str], int], str]:
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Instruct-2507")
        return (lambda s: len(tok.encode(s or ""))), "Qwen3 tokenizer (proxy for llama3.1)"
    except Exception:
        return (lambda s: max(1, len(s or "") // 4) if s else 0), "chars/4 estimate"


def _cases(cases_dir: Optional[Path], ds: str) -> Dict[str, str]:
    if cases_dir is None:
        return {}
    out = {}
    for p in sorted(Path(cases_dir).glob(f"{ds}_*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                c = json.loads(line)
                out[c["case_id"]] = c.get("text", "")
    return out


def _rationales(results: Path, cond: str, ds: str, seed_file: str) -> Dict[str, str]:
    from src.obs.jsonl import read_rows
    p = results / cond / ds / seed_file
    return {r["case_id"]: r.get("rationale") or "" for r in read_rows(p, drop=("graph", "turns"))[0]} if p.exists() else {}


def estimate(results: Path | str, datasets: List[str], cases_dir: Optional[Path | str] = None,
             count: Optional[Callable[[str], int]] = None) -> Tuple[pd.DataFrame, Dict]:
    from src.eval.faithfulness import CLAIM_PROMPT, RUBRIC_PROMPT, VERDICT_PROMPT
    results = Path(results)
    if count is None:
        count, tok_name = tokenizer()
    else:
        tok_name = "custom"
    pc, pv, pr = count(CLAIM_PROMPT), count(VERDICT_PROMPT), count(RUBRIC_PROMPT)
    rows, minutes = [], {}
    for ds in datasets:
        texts = _cases(Path(cases_dir) if cases_dir else None, ds)
        for f in sorted((results / "faithfulness" / ds).glob("*.json")):
            d = json.loads(f.read_text())
            if "per_case" not in d:
                continue
            rats = _rationales(results, d.get("condition", f.stem), ds, d.get("seed_file", "seed11.jsonl"))
            calls = tin = tout = 0
            for s in d["per_case"]:
                if s.get("empty"):
                    continue
                k = int(s.get("n_claims", 0))
                rt, ct = count(rats.get(s["case_id"], "")), count(texts.get(s["case_id"], ""))
                calls += k + 2
                tin += (pc + rt) + k * (pv + ct + (rt // k if k else 0)) + (pr + ct + rt)
                tout += rt + SMALL_OUT * (k + 1)
            n = len(d["per_case"])
            rows.append({"dataset": ds, "condition": d.get("condition", f.stem), "rationales": n,
                         "judge calls": calls, "calls/rationale": calls / n if n else 0.0,
                         "input tokens (est.)": tin, "output tokens (est.)": tout,
                         "tokens/rationale (est.)": (tin + tout) / n if n else 0.0})
        st = results / f"pipeline_state_{ds}.json"
        if st.exists():
            s = json.loads(st.read_text())
            tot = sum(v.get("minutes", 0) for v in s.values() if isinstance(v, dict))
            fm = s.get(f"faithfulness:{ds}", {}).get("minutes")
            if fm is not None:
                minutes[ds] = {"faithfulness_minutes": fm, "all_stage_minutes": tot,
                               "share": fm / tot if tot else float("nan")}
    return pd.DataFrame(rows), {"tokenizer": tok_name, "stage_minutes": minutes}


def tables(results: Path | str, datasets: List[str], cases_dir: Optional[Path | str] = None,
           count: Optional[Callable[[str], int]] = None) -> Dict[str, tuple]:
    df, meta = estimate(results, datasets, cases_dir, count)
    if df.empty:
        return {}
    share = "; ".join(f"{ds}: faithfulness stage {m['faithfulness_minutes']:.0f} of "
                      f"{m['all_stage_minutes']:.0f} stage-minutes ({m['share']:.1%})"
                      for ds, m in meta["stage_minutes"].items())
    return {"T12": (df, f"LLM-judge overhead (calls exact; tokens estimated with {meta['tokenizer']}). "
                        + (share or "Stage minutes unavailable."))}


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Judge overhead estimate")
    ap.add_argument("--results", required=True)
    ap.add_argument("--datasets", default="ieee,elliptic")
    ap.add_argument("--cases-dir", default=None)
    a = ap.parse_args(argv)
    df, meta = estimate(a.results, a.datasets.split(","), a.cases_dir)
    print(df.to_string(index=False) if len(df) else "no faithfulness outputs found")
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
