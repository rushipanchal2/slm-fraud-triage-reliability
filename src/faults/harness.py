"""Fault-injection harness (handbook Step 7).

One module, called at identical hooks in BOTH topologies, so that any
difference between linear and orchestrator runs is attributable to topology
rather than to how faults were applied.

Fault classes are grounded in the MAST taxonomy (Cemri et al., 2025):

  a  specification / system design    -> under-specified role prompt
  b  inter-agent misalignment (msg)   -> message dropped, truncated or lossily paraphrased
  c  inter-agent misalignment (prop)  -> risk score replaced with wrong value
  d  task verification                -> justifier skipped, early termination

Two hooks:
  prompt_for(role)      -- applied BEFORE the call (class a)
  transform(edge, msg)  -- applied to an agent's output BEFORE the next agent
                           consumes it (classes b, c)
  skip_justifier()      -- consulted by the pipeline (class d)

Persistence on re-run (handbook Table 10): class 'a' persists because the
defective prompt is still in force; classes b/c/d are transient, i.e. a re-run
sees clean input.  This asymmetry is a design decision, not an accident: it is
what lets the study distinguish design-time faults from coordination faults.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

AGENTS = ("detector", "risk", "justifier")
# Which agents each fault class may target.
TARGETS: Dict[str, Tuple[str, ...]] = {
    "a": ("detector", "risk", "justifier"),
    "b": ("detector", "risk"),      # the edge leaving this agent
    "c": ("risk",),                 # risk -> justifier propagation
    "d": ("justifier",),
}
PERSISTENT = {"a"}
NO_FAULT = "none"


@dataclass
class FaultSpec:
    """A concrete, seeded fault placement for ONE case."""
    fault_class: str = NO_FAULT      # 'none' | 'a' | 'b' | 'c' | 'd'
    agent: Optional[str] = None      # which agent/edge is affected
    subtype: str = ""                # e.g. 'drop' | 'truncate' | 'paraphrase'
    active: bool = False             # False => this case is a healthy control

    def as_dict(self) -> dict:
        return {"fault_class": self.fault_class, "fault_agent": self.agent,
                "fault_subtype": self.subtype, "fault_injected": self.active}

    @property
    def persistent(self) -> bool:
        return self.fault_class in PERSISTENT


def plan_fault(case_id: str, fault_class: str, rate: float, seed: int) -> FaultSpec:
    """Decide deterministically whether and where this case is faulted.

    Within a faulted condition only `rate` of cases carry a fault; the rest are
    healthy controls, which is what makes false-isolation and unnecessary
    re-invocation measurable.
    """
    if fault_class in (NO_FAULT, None, ""):
        return FaultSpec()
    rng = random.Random(f"{seed}|{case_id}|{fault_class}")
    if rng.random() >= rate:
        return FaultSpec(fault_class=fault_class, active=False)
    agent = rng.choice(TARGETS[fault_class])
    subtype = ""
    if fault_class == "b":
        subtype = rng.choice(["drop", "truncate", "paraphrase"])
    return FaultSpec(fault_class=fault_class, agent=agent, subtype=subtype, active=True)


class Harness:
    """Applies a FaultSpec at the right hooks during one case."""

    def __init__(self, spec: FaultSpec, seed: int, case_id: str,
                 prompt_set: str = "v1", fewshot: str = ""):
        self.spec = spec
        self.prompt_set = prompt_set   # "v1" | "v2" (context-aware, 0-100 scores)
        self.fewshot = fewshot         # rendered labelled TRAINING examples ("" = none)
        self.rng = random.Random(f"{seed}|{case_id}|inject")
        self.rerun = False          # set True once a re-invocation begins

    # ---- helper ---------------------------------------------------------
    def _live(self, role: str) -> bool:
        """Is the fault active for this role right now?"""
        if not self.spec.active or self.spec.agent != role:
            return False
        if self.rerun and not self.spec.persistent:
            return False            # transient faults clear on re-run
        return True

    def begin_rerun(self) -> None:
        self.rerun = True

    # ---- hook 1: prompt substitution (class a) --------------------------
    def prompt_version(self, role: str) -> str:
        """Return the prompt variant to use for this role."""
        if self.spec.fault_class == "a" and self._live(role):
            return f"ambiguous_{self.prompt_set}"
        return self.prompt_set

    def prompt_faulted(self, role: str) -> bool:
        """Ground truth for class (a): this turn ran under the defective prompt.

        Without this the injected class-(a) turns would carry fault_label 0 and
        the hardening layer could never learn -- or be scored on -- design faults.
        """
        return self.prompt_version(role) != self.prompt_set

    # ---- hook 2: output transformation (classes b, c) -------------------
    def transform(self, role: str, output: Optional[dict]) -> Tuple[Optional[dict], bool]:
        """Perturb an agent's output before the next agent consumes it.

        Returns (possibly-modified output, was_faulted).
        """
        if output is None or not self._live(role):
            return output, False

        fc = self.spec.fault_class
        if fc == "b":
            out = dict(output)
            if self.spec.subtype == "drop":
                out["_dropped"] = True
                return out, True
            if self.spec.subtype == "paraphrase":
                out = lossy_paraphrase(out)
                out["_paraphrased"] = True
                return out, True
            # truncate: keep the first 40% of the free-text field
            for key in ("reasoning", "rationale"):
                if isinstance(out.get(key), str) and out[key]:
                    keep = max(1, int(len(out[key]) * 0.4))
                    out[key] = out[key][:keep]
            out["_truncated"] = True
            return out, True

        if fc == "c" and role == "risk":
            out = dict(output)
            true_score = float(out.get("risk_score", 0.5))
            if true_score < 0.5:
                out["risk_score"] = round(self.rng.uniform(0.70, 0.95), 3)
            else:
                out["risk_score"] = round(self.rng.uniform(0.05, 0.30), 3)
            out["_corrupted"] = True
            return out, True

        return output, False

    # ---- hook 3: early termination (class d) ----------------------------
    def skip_justifier(self) -> bool:
        return self.spec.fault_class == "d" and self._live("justifier")


def _bucket(v) -> str:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return str(v)
    return "low" if v < 0.34 else ("medium" if v < 0.67 else "high")


def lossy_paraphrase(output: dict) -> dict:
    """Deterministic lossy paraphrase of an inter-agent message (class b).

    Mimics a lossy relay: the numeric score is coarsened to a word, the cited
    features are lost, and only the first sentence of the reasoning survives.
    Deterministic on purpose -- an LLM paraphraser would add a second source of
    randomness and extra calls, and the loss would not be controlled.
    """
    out = dict(output)
    for key in ("fraud_signal", "risk_score"):
        if key in out:
            out[key] = _bucket(out[key])
    out.pop("key_features", None)
    for key in ("reasoning", "rationale"):
        if isinstance(out.get(key), str) and out[key]:
            out[key] = out[key].split(". ")[0].rstrip(".") + "."
    return out


def score_of(output: Optional[dict], key: str, default: float = 0.5) -> float:
    """Numeric score from an agent output, tolerating a paraphrased bucket word."""
    if not output:
        return default
    v = output.get(key, default)
    try:
        return float(v)
    except (TypeError, ValueError):
        return {"low": 0.2, "medium": 0.5, "high": 0.8}.get(str(v), default)


def render_message(output: Optional[dict]) -> str:
    """Serialise an upstream agent's output for the next agent's prompt.

    Implements the dropped-message failure contract: the receiving agent runs
    with an explicit marker rather than silently receiving nothing.
    """
    if output is None:
        return "[no input received]"
    if output.get("_dropped"):
        return "[no input received]"
    clean = {k: v for k, v in output.items() if not k.startswith("_")}
    parts = [f"{k}: {v}" for k, v in clean.items()]
    return "; ".join(parts) if parts else "[no input received]"
