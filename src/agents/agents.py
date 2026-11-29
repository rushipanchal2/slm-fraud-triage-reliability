"""The three agent functions plus the orchestrator review.

CRITICAL: both topologies import these SAME functions.  If you ever find
yourself editing an agent to make the orchestrator work, stop -- that breaks
attribution of any measured difference to topology.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Optional, Tuple

from src.faults.harness import Harness, render_message
from src.llm.client import CallCost, LLMClient
from src.llm.schemas import SCHEMAS, SCHEMAS_V2, to_unit

PROMPT_DIR = Path(__file__).resolve().parents[1] / "llm" / "prompts"


@lru_cache(maxsize=32)
def load_prompt(role: str, version: str = "v1") -> str:
    path = PROMPT_DIR / f"{role}_{version}.txt"
    if not path.exists():
        raise FileNotFoundError(f"Missing prompt file: {path}")
    return path.read_text(encoding="utf-8").strip()


def _call(llm: LLMClient, role: str, system: str, user: str, seed: int,
          prompt_set: str = "v1") -> Tuple[Optional[dict], CallCost]:
    if prompt_set == "v2":        # 0-100 contract, converted to 0-1 for everything downstream
        out, cost = llm.json_call(system=system, user=user, seed=seed, schema=SCHEMAS_V2[role])
        return to_unit(role, out), cost
    return llm.json_call(system=system, user=user, seed=seed, schema=SCHEMAS[role])


def _with_examples(harness: Harness, case_block: str) -> str:
    """Prepend labelled TRAINING examples (prompt set v2) to an agent that reads the raw case."""
    return f"{harness.fewshot}\n\nCASE TO ASSESS:\n{case_block}" if harness.fewshot else f"CASE:\n{case_block}"


# Every agent returns (output, cost, faulted, prompt_version, input_text).
# `faulted` is the ground-truth label for the hardening layer: True if the
# harness perturbed this turn's outgoing message (b, c) OR the turn ran under a
# defective role prompt (a).

def run_detector(llm, case_text, seed, harness: Harness):
    v = harness.prompt_version("detector")
    system = load_prompt("detector", v)
    user = _with_examples(harness, case_text)
    out, cost = _call(llm, "detector", system, user, seed, harness.prompt_set)
    out, faulted = harness.transform("detector", out)
    return out, cost, faulted or harness.prompt_faulted("detector"), v, user


def run_risk(llm, case_text, detector_out, seed, harness: Harness):
    v = harness.prompt_version("risk")
    system = load_prompt("risk", v)
    user = f"CASE:\n{case_text}\n\nDETECTOR OUTPUT:\n{render_message(detector_out)}"
    out, cost = _call(llm, "risk", system, user, seed, harness.prompt_set)
    out, faulted = harness.transform("risk", out)
    return out, cost, faulted or harness.prompt_faulted("risk"), v, user


def run_justifier(llm, case_text, risk_out, seed, harness: Harness):
    v = harness.prompt_version("justifier")
    system = load_prompt("justifier", v)
    user = f"CASE:\n{case_text}\n\nRISK OUTPUT:\n{render_message(risk_out)}"
    out, cost = _call(llm, "justifier", system, user, seed, harness.prompt_set)
    out, faulted = harness.transform("justifier", out)
    return out, cost, faulted or harness.prompt_faulted("justifier"), v, user


def run_single(llm, case_text, seed, harness: Harness):
    """C0 baseline: one prompted pass doing detection + risk + justification."""
    system = load_prompt("single", harness.prompt_set)
    user = _with_examples(harness, case_text)
    out, cost = _call(llm, "single", system, user, seed, harness.prompt_set)
    return out, cost, False, "v1", user


def run_review(llm, case_text, detector_out, risk_out, verdict, seed):
    """Orchestrator review call -- SAME backbone as the agents, by design."""
    system = load_prompt("review", "v1")
    user = (f"CASE:\n{case_text}\n\n"
            f"DETECTOR:\n{render_message(detector_out)}\n\n"
            f"RISK:\n{render_message(risk_out)}\n\n"
            f"JUSTIFIER:\n{render_message(verdict)}")
    out, cost = _call(llm, "review", system, user, seed)
    return out, cost, user


AGENT_FNS = {"detector": run_detector, "risk": run_risk, "justifier": run_justifier}
