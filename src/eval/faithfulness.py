"""Rationale faithfulness scoring (proposal Table 4; HB v3 §11.2).

Two automated scores per rationale, from a judge of a DIFFERENT model family
(self-preference bias):

  1. claim-level faithfulness -- the RAGAS definition (Es et al., 2023)
     implemented directly: split the rationale into atomic claims, check each
     against the case text, score = supported / total.  Implemented directly
     rather than through the ragas package to avoid API churn; state this.
  2. LLM-as-judge rubric (Zheng et al., 2023) -- a 1-5 grounding score.  The
     order in which evidence and rationale are presented is randomised per item
     to control position bias.

Human validation: export 50 rationales, label them yourself (1 = faithful,
0 = not), and report Cohen's kappa against the judge.  "I checked some
manually" is not evidence; a kappa is.

Empty rationales (abstentions, skipped justifier under fault class d) score 0
and are counted in `empty_rate`, so a fault that deletes the rationale is
visible rather than silently excluded.
"""
from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Dict, List, Sequence

CLAIM_PROMPT = """You extract atomic factual claims from an audit rationale.
Return ONLY JSON: {"claims": ["<claim 1>", "<claim 2>", ...]}
Each claim must be a single, self-contained factual statement. Maximum 6 claims."""

VERDICT_PROMPT = """You check whether a claim is supported by the case evidence.
A claim is supported ONLY if the case text contains the information it asserts.
Do not use outside knowledge. Return ONLY JSON: {"supported": true|false}"""

RUBRIC_PROMPT = """You grade how well an audit rationale is grounded in the case evidence.
Score 1-5:
5 = every statement is directly supported by the evidence
4 = minor unsupported detail, no wrong facts
3 = mix of supported and unsupported statements
2 = mostly unsupported or vague
1 = contradicts the evidence or invents facts
Return ONLY JSON: {"score": <1-5>, "reason": "<max 20 words>"}"""


def score_rationale(judge, case_text: str, rationale: str, seed: int = 0) -> Dict[str, object]:
    if not rationale or not rationale.strip():
        return {"faithfulness": 0.0, "rubric": 1.0, "n_claims": 0, "supported": 0,
                "empty": True}

    obj, _ = judge.json_call(CLAIM_PROMPT, f"RATIONALE:\n{rationale}", seed)
    claims = (obj or {}).get("claims") or []
    if isinstance(claims, str):
        claims = [claims]
    claims = [c for c in claims if isinstance(c, str) and c.strip()][:6]

    supported = 0
    for i, claim in enumerate(claims):
        v, _ = judge.json_call(VERDICT_PROMPT,
                               f"CASE:\n{case_text}\n\nCLAIM:\n{claim}", seed + i)
        supported += int(bool((v or {}).get("supported", False)))

    rng = random.Random(f"{seed}|{rationale[:50]}")
    parts = [f"CASE EVIDENCE:\n{case_text}", f"RATIONALE:\n{rationale}"]
    order = "evidence_first"
    if rng.random() < 0.5:
        parts.reverse(); order = "rationale_first"
    r, _ = judge.json_call(RUBRIC_PROMPT, "\n\n".join(parts), seed + 97)
    try:
        rubric = float(min(5, max(1, int((r or {}).get("score", 1)))))
    except (TypeError, ValueError):
        rubric = 1.0
    return {"faithfulness": supported / len(claims) if claims else 0.0,
            "rubric": rubric, "rubric_order": order,
            "n_claims": len(claims), "supported": supported, "empty": False}


def fixed_sample(case_ids: Sequence[str], n: int = 150, seed: int = 11) -> List[str]:
    """Identical case subsample for every condition (like-for-like comparison)."""
    ids = sorted(set(case_ids))
    return sorted(random.Random(seed).sample(ids, min(n, len(ids))))


def score_condition(judge, rows: List[dict], cases_by_id: Dict[str, dict],
                    sample_ids: Sequence[str], seed: int = 11) -> Dict[str, object]:
    """Score one condition's rows (one seed) on the fixed case subsample."""
    by_id = {r["case_id"]: r for r in rows}
    ids = [i for i in sample_ids if i in by_id and i in cases_by_id]
    random.Random(seed).shuffle(ids)          # randomised presentation order across items
    scores = []
    for cid in ids:
        r = by_id[cid]
        s = score_rationale(judge, cases_by_id[cid]["text"], r.get("rationale", ""), seed)
        s.update({"case_id": cid, "label": r.get("label"), "fault_injected": r.get("fault_injected")})
        scores.append(s)
    n = len(scores) or 1
    nonempty = [s for s in scores if not s["empty"]]
    return {"n_scored": len(scores),
            "faithfulness_mean": sum(s["faithfulness"] for s in scores) / n,
            "faithfulness_nonempty_mean": (sum(s["faithfulness"] for s in nonempty) / len(nonempty)
                                           if nonempty else 0.0),
            "rubric_mean": sum(s["rubric"] for s in scores) / n,
            "empty_rate": sum(s["empty"] for s in scores) / n,
            "per_case": scores}


# ------------------------------------------------------------ human validation
def export_human_sheet(items: List[dict], path: Path, n: int = 50, seed: int = 7) -> Path:
    """Write a CSV for you to label: human_faithful = 1 (grounded) or 0."""
    pick = random.Random(seed).sample(items, min(n, len(items)))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["item_id", "condition", "case_id", "case_text",
                                           "rationale", "human_faithful"])
        w.writeheader()
        for it in pick:
            w.writerow({**{k: it[k] for k in ("item_id", "condition", "case_id",
                                              "case_text", "rationale")},
                        "human_faithful": ""})
    return path


def cohens_kappa(human: Sequence[int], machine: Sequence[int]) -> float:
    """Agreement between your labels and the judge (binary faithful/unfaithful)."""
    n = len(human)
    if n == 0:
        return float("nan")
    agree = sum(int(h == m) for h, m in zip(human, machine)) / n
    ph, pm = sum(human) / n, sum(machine) / n
    chance = ph * pm + (1 - ph) * (1 - pm)
    return (agree - chance) / (1 - chance) if chance < 1 else 1.0


def judge_validation(per_item: Dict[str, float], human_labels: Dict[str, int],
                     cut: float = 0.8) -> Dict[str, float]:
    """per_item: item_id -> judge faithfulness; human_labels: item_id -> 0/1."""
    ids = [i for i in human_labels if i in per_item]
    machine = [int(per_item[i] >= cut) for i in ids]
    human = [human_labels[i] for i in ids]
    return {"n": len(ids), "kappa": cohens_kappa(human, machine), "cut": cut,
            "human_faithful_rate": sum(human) / len(human) if human else float("nan"),
            "judge_faithful_rate": sum(machine) / len(machine) if machine else float("nan")}
