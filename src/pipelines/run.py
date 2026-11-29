"""The three pipelines (handbook Steps 4, 5, 6).

  run_single_pipeline        C0       -- one prompted pass
  run_linear_pipeline        C1/C2/C3 -- Detector -> Risk -> Justifier (+ optional GNN hardening)
  run_orchestrator_pipeline  O1/O2    -- same three agents behind a hub that reviews and
                                         may re-invoke ONE agent once

All three return a single flat result dict, so the runner, metrics and
bootstrap code never need to know which topology produced it.

Two execution engines with identical semantics:
  engine="langgraph"  the control flow is executed by the compiled StateGraphs
                      in graphs.py (the proposal's commitment; default when installed)
  engine="python"     plain sequential reference implementation (easier to debug)
tests/test_engines.py asserts they produce identical results.
"""
from __future__ import annotations

import time
from typing import Callable, Dict, Optional

from src.agents.agents import (run_detector, run_justifier, run_review,
                               run_risk, run_single)
from src.faults.harness import FaultSpec, Harness, score_of
from src.llm.client import CallCost
from src.obs.utterance_graph import log_turn, new_log, to_graph

# On re-invocation, re-run the flagged agent AND everything downstream of it.
DOWNSTREAM = {
    "detector": ["detector", "risk", "justifier"],
    "risk": ["risk", "justifier"],
    "justifier": ["justifier"],
}
RERUN_SEED_OFFSET = 7


def default_engine() -> str:
    from src.pipelines.graphs import HAS_LANGGRAPH
    return "langgraph" if HAS_LANGGRAPH else "python"


def _abstain() -> dict:
    """Abstention contract: majority class, prob 0.5 (handbook Step 7)."""
    return {"label": "legitimate", "prob": 0.5, "rationale": "", "_abstained": True}


def _verdict_from_risk(risk_out: Optional[dict], threshold: float = 0.5) -> dict:
    """Class-d contract: verdict taken from the last completed agent."""
    if risk_out is None:
        return _abstain()
    score = score_of(risk_out, "risk_score")
    return {"label": "fraud" if score >= threshold else "legitimate",
            "prob": score, "rationale": "", "_incomplete": True}


class _CaseRun:
    """Per-case context shared by both engines: outputs, harness, utterance log."""

    def __init__(self, llm, case: dict, seed: int, spec: FaultSpec,
                 embed_graph: bool, detector_fn: Optional[Callable],
                 prompt_set: str = "v1", fewshot: str = ""):
        self.llm, self.case, self.seed, self.spec = llm, case, seed, spec
        self.text = case["text"]
        self.embed_graph = embed_graph
        self.detector_fn = detector_fn
        self.harness = Harness(spec, seed, case["case_id"], prompt_set, fewshot)
        self.turns = new_log()
        self.out: Dict[str, Optional[dict]] = {"detector": None, "risk": None, "verdict": None}
        self.flagged = "none"
        self.review: Optional[dict] = None
        self.t0 = time.perf_counter()

    def _seed(self, rerun: bool) -> int:
        return self.seed + (RERUN_SEED_OFFSET if rerun else 0)

    # ---- agent steps ----------------------------------------------------
    def detector(self, rerun: bool = False) -> None:
        o, c, f, v, u = run_detector(self.llm, self.text, self._seed(rerun), self.harness)
        log_turn(self.turns, "detector", o, c, v, f, rerun, u)
        self.out["detector"] = o

    def risk(self, rerun: bool = False) -> None:
        o, c, f, v, u = run_risk(self.llm, self.text, self.out["detector"],
                                 self._seed(rerun), self.harness)
        log_turn(self.turns, "risk", o, c, v, f, rerun, u)
        self.out["risk"] = o

    def justifier(self, rerun: bool = False) -> None:
        if self.harness.skip_justifier():          # class d; never live on a re-run
            verdict = _verdict_from_risk(self.out["risk"])
            log_turn(self.turns, "justifier", verdict, CallCost(0, 0, 0, n_calls=0),
                     "v1", True, rerun, "[step skipped]")
        else:
            o, c, f, v, u = run_justifier(self.llm, self.text, self.out["risk"],
                                          self._seed(rerun), self.harness)
            log_turn(self.turns, "justifier", o, c, v, f, rerun, u)
            verdict = o or _abstain()
        self.out["verdict"] = verdict

    def rerun_from(self, agent: str) -> None:
        self.harness.begin_rerun()
        for role in DOWNSTREAM[agent]:
            getattr(self, role)(rerun=True)

    # ---- decisions ------------------------------------------------------
    def harden(self) -> str:
        """GNN hardening (C3): score the utterance graph, flag one agent or none."""
        flagged = self.detector_fn(to_graph(self.case["case_id"], self.turns,
                                            embed=self.embed_graph))
        self.flagged = flagged if flagged in DOWNSTREAM else "none"
        return self.flagged

    def do_review(self) -> str:
        """Orchestrator review: one call, may name ONE agent to re-invoke."""
        r, c, u = run_review(self.llm, self.text, self.out["detector"], self.out["risk"],
                             self.out["verdict"], self.seed)
        log_turn(self.turns, "orchestrator", r, c, "v1", False, False, u)
        self.review = r
        flagged = (r or {}).get("reinvoke", "none")
        self.flagged = flagged if flagged in DOWNSTREAM else "none"
        return self.flagged

    # ---- result ---------------------------------------------------------
    def finish(self, verdict: Optional[dict] = None) -> dict:
        verdict = verdict or self.out["verdict"] or _abstain()
        latency = time.perf_counter() - self.t0     # pipeline wall-clock, excludes logging below
        meta = self.case.get("meta", {}) or {}
        r = {"case_id": self.case["case_id"], "dataset": self.case.get("dataset", ""),
             "label": int(self.case["label"]), "time_key": meta.get("time_key")}
        r.update(self.spec.as_dict())
        r["prob"] = float(score_of(verdict, "prob"))
        r["prompt_set"] = self.harness.prompt_set
        r["pred"] = 1 if verdict.get("label") == "fraud" else 0
        r["rationale"] = verdict.get("rationale", "")
        r["abstained"] = bool(verdict.get("_abstained", False))
        r["incomplete"] = bool(verdict.get("_incomplete", False))
        r["parse_fail"] = any(t["parse_fail"] for t in self.turns)
        r["n_calls"] = sum(t["n_calls"] for t in self.turns)   # real model calls
        r["n_turns"] = len(self.turns)
        for k in ("in_tok", "out_tok"):
            r[k] = sum(t[k] for t in self.turns)
        r["latency_s"] = round(latency, 4)
        r["turns"] = self.turns
        r["graph"] = to_graph(r["case_id"], self.turns, embed=self.embed_graph)
        return r


# --------------------------------------------------------------- C0 single
def run_single_pipeline(llm, case, seed, spec: FaultSpec, embed_graph=False,
                        prompt_set: str = "v1", fewshot: str = "", **_):
    ctx = _CaseRun(llm, case, seed, spec, embed_graph, None, prompt_set, fewshot)
    out, cost, faulted, ver, user = run_single(llm, case["text"], seed, ctx.harness)
    log_turn(ctx.turns, "justifier", out, cost, ver, faulted, False, user)
    return ctx.finish(out or _abstain())


# --------------------------------------------------------------- C1/C2/C3
def run_linear_pipeline(llm, case, seed, spec: FaultSpec, embed_graph=False,
                        detector_fn: Optional[Callable] = None, engine: str = "python",
                        prompt_set: str = "v1", fewshot: str = "", **_):
    ctx = _CaseRun(llm, case, seed, spec, embed_graph, detector_fn, prompt_set, fewshot)
    if engine == "langgraph":
        from src.pipelines.graphs import build_linear_graph
        nodes = {"detector": lambda s: (ctx.detector(), {})[1],
                 "risk": lambda s: (ctx.risk(), {})[1],
                 "justifier": lambda s: (ctx.justifier(), {})[1]}
        if detector_fn is not None:
            nodes["harden"] = lambda s: {"flagged": ctx.harden()}
            nodes["rerun"] = lambda s: (ctx.rerun_from(s["flagged"]), {})[1]
        build_linear_graph(nodes).invoke({"case_id": case["case_id"], "flagged": "none"})
    else:
        ctx.detector(); ctx.risk(); ctx.justifier()
        if detector_fn is not None and ctx.harden() != "none":
            ctx.rerun_from(ctx.flagged)
    res = ctx.finish()
    res["isolated_agent"] = ctx.flagged if detector_fn is not None else "none"
    res["hardened"] = detector_fn is not None
    res["engine"] = engine
    return res


# --------------------------------------------------------------- O1/O2
def run_orchestrator_pipeline(llm, case, seed, spec: FaultSpec, embed_graph=False,
                              engine: str = "python", prompt_set: str = "v1",
                              fewshot: str = "", **_):
    """Hub dispatches the same three agents in fixed order, then makes ONE
    review call and may re-invoke ONE agent (plus its downstream) once."""
    ctx = _CaseRun(llm, case, seed, spec, embed_graph, None, prompt_set, fewshot)
    if engine == "langgraph":
        from src.pipelines.graphs import build_orch_graph
        nodes = {"detector": lambda s: (ctx.detector(), {})[1],
                 "risk": lambda s: (ctx.risk(), {})[1],
                 "justifier": lambda s: (ctx.justifier(), {})[1],
                 "review": lambda s: {"flagged": ctx.do_review()},
                 "rerun": lambda s: (ctx.rerun_from(s["flagged"]), {})[1]}
        build_orch_graph(nodes).invoke({"case_id": case["case_id"], "flagged": "none"})
    else:
        ctx.detector(); ctx.risk(); ctx.justifier()
        if ctx.do_review() != "none":
            ctx.rerun_from(ctx.flagged)
    res = ctx.finish()
    res["review_consistent"] = bool((ctx.review or {}).get("consistent", True))
    res["reinvoked_agent"] = ctx.flagged
    res["reinvocations"] = 0 if ctx.flagged == "none" else 1
    res["engine"] = engine
    return res


PIPELINES: Dict[str, Callable] = {
    "single": run_single_pipeline,
    "linear": run_linear_pipeline,
    "orchestrator": run_orchestrator_pipeline,
}

# Supplementary designs of the `harness` profile (S, R, O3; decision log 5 Oct) live in variants.py,
# which adds them to PIPELINES on import (placed last: variants imports this module).
import src.pipelines.variants  # noqa: E402,F401
