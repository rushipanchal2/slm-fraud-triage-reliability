"""Pydantic output contracts for every agent (handbook Step 3.2)."""
from __future__ import annotations

from typing import List, Literal

from pydantic import BaseModel, Field, field_validator


class DetectorOut(BaseModel):
    fraud_signal: float = Field(ge=0.0, le=1.0)
    key_features: List[str] = Field(default_factory=list)
    reasoning: str = ""

    @field_validator("key_features", mode="before")
    @classmethod
    def _coerce(cls, v):
        if isinstance(v, str):
            return [s.strip() for s in v.split(",") if s.strip()]
        return v or []


class RiskOut(BaseModel):
    risk_score: float = Field(ge=0.0, le=1.0)
    action: Literal["approve", "review", "block"] = "review"
    reasoning: str = ""


class Verdict(BaseModel):
    label: Literal["fraud", "legitimate"]
    prob: float = Field(ge=0.0, le=1.0)
    rationale: str = ""


class Review(BaseModel):
    """Orchestrator-only: one review call after the three agents have run."""
    consistent: bool = True
    reinvoke: Literal["none", "detector", "risk", "justifier"] = "none"
    reason: str = ""


class HubBrief(BaseModel):
    """Hub-and-spoke (S) only: the hub's brief to one agent (harness profile, decision log 5 Oct)."""
    brief: str = ""


SCHEMAS = {
    "hub_brief": HubBrief,
    "detector": DetectorOut,
    "risk": RiskOut,
    "justifier": Verdict,
    "single": Verdict,
    "review": Review,
}


# ---- prompt set v2: integer 0-100 risk scores ---------------------------------------
# Iterate #1 showed 0-1 probabilities collapsing to 4-6 values. v2 prompts ask for an
# integer 0-100; these contracts accept 0-100 and agents convert to 0-1 via to_unit(),
# so metrics, thresholds and the hardening layer are unchanged. A separate contract
# (rather than "divide if > 1") avoids misreading a 0-100 answer of 1 as certainty.
class DetectorOut100(DetectorOut):
    fraud_signal: float = Field(ge=0.0, le=100.0)


class RiskOut100(RiskOut):
    risk_score: float = Field(ge=0.0, le=100.0)


class Verdict100(Verdict):
    prob: float = Field(ge=0.0, le=100.0)


SCHEMAS_V2 = {
    "hub_brief": HubBrief,
    "detector": DetectorOut100,
    "risk": RiskOut100,
    "justifier": Verdict100,
    "single": Verdict100,
    "review": Review,
}
SCORE_FIELD = {"detector": "fraud_signal", "risk": "risk_score", "justifier": "prob", "single": "prob"}


def to_unit(role: str, out):
    """Convert a validated v2 output's 0-100 score to 0-1 (in place); None passes through."""
    f = SCORE_FIELD.get(role)
    if out is not None and f and isinstance(out.get(f), (int, float)):
        out[f] = float(out[f]) / 100.0
    return out
