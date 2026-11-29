"""Supplementary harness designs (profile `harness`; pre-registered in docs/decision_log.md, 5 Oct).

  run_star_pipeline         S1/S2   -- TRUE hub-and-spoke: every message goes through the hub
  run_guard_pipeline        R1/R2   -- linear chain + deterministic rule guard G1-G5
  run_orchestrator_gnn      O3      -- chain + supervisor review (O2) + the C3 GNN watchdog

None of this changes the `final` conditions: the agents, prompts, fault harness and
`_CaseRun` are reused as they are; everything new lives here. Each pipeline has the same
two engines as run.py (LangGraph and plain Python) and returns the same flat result dict.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

from src.agents.agents import _call, _with_examples, load_prompt
from src.faults.harness import FaultSpec, render_message, score_of
from src.llm.client import CallCost
from src.obs.utterance_graph import log_turn, to_graph
from src.pipelines.run import DOWNSTREAM, PIPELINES, _abstain, _CaseRun

AGENTS = ("detector", "risk", "justifier")
HUB = "orchestrator"            # hub turns reuse the orchestrator role (same GNN node features)
HUB_PROMPT = "v2"               # hub_v2.txt: 0-100 Verdict contract + to_unit, whatever the agents' set
SCORE_KEY = {"detector": "fraud_signal", "risk": "risk_score", "justifier": "prob"}
REPORT = {"detector": "DETECTOR REPORT", "risk": "RISK REPORT", "justifier": "JUSTIFIER REPORT"}
GUARD_DIFF = 0.50               # G3 / G5 threshold, fixed in the pre-registration


# ================================================================ S: hub-and-spoke (star)
def star_edges(turns: List[dict]) -> List[List[int]]:
    """Agent<->hub edges only: each hub turn feeds the next agent turn, each agent turn feeds the
    next hub turn. Agents are never connected to each other (decision log 5 Oct)."""
    edges = []
    for a, b in zip(turns, turns[1:]):
        if (a["agent"] == HUB) != (b["agent"] == HUB):
            edges.append([a["turn_idx"], b["turn_idx"]])
    return edges


class _StarRun(_CaseRun):
    """Hub brief -> agent -> hub, for each agent, then the hub verdict. No re-invocation."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.brief: Dict[str, str] = {}
        self.reports: Dict[str, Optional[dict]] = {}

    def _hub_user(self, task: str) -> str:
        parts = [f"CASE:\n{self.text}"]
        for role in AGENTS:
            if role in self.reports:
                parts.append(f"{REPORT[role]}:\n{render_message(self.reports[role])}")
        parts.append(f"TASK {task}")
        return "\n\n".join(parts)

    def hub_brief(self, role: str) -> None:
        user = self._hub_user(f"BRIEF {role.upper()}")
        out, cost = _call(self.llm, "hub_brief", load_prompt("hub", HUB_PROMPT), user, self.seed,
                          HUB_PROMPT)
        log_turn(self.turns, HUB, out, cost, HUB_PROMPT, False, False, user)
        self.brief[role] = (out or {}).get("brief", "").strip() or "[no brief received]"

    def agent(self, role: str) -> None:
        h = self.harness
        if role == "justifier" and h.skip_justifier():          # class d: no reply to the hub
            log_turn(self.turns, role, None, CallCost(0, 0, 0, n_calls=0), h.prompt_set, True,
                     False, "[step skipped]")
            self.reports[role] = None
            return
        v = h.prompt_version(role)
        case = _with_examples(h, self.text) if role == "detector" else f"CASE:\n{self.text}"
        user = f"{case}\n\nHUB BRIEF:\n{self.brief[role]}"
        out, cost = _call(self.llm, role, load_prompt(role, v), user, self.seed, h.prompt_set)
        out, faulted = h.transform(role, out)                 # b, c act on the agent->hub reply
        log_turn(self.turns, role, out, cost, v, faulted or h.prompt_faulted(role), False, user)
        self.reports[role] = out
        if role != "justifier":
            self.out[role] = out

    def hub_verdict(self) -> None:
        user = self._hub_user("VERDICT")
        out, cost = _call(self.llm, "justifier", load_prompt("hub", HUB_PROMPT), user, self.seed,
                          HUB_PROMPT)
        log_turn(self.turns, HUB, out, cost, HUB_PROMPT, False, False, user)
        self.out["verdict"] = out or _abstain()

    def step(self, role: str) -> None:
        self.hub_brief(role)
        self.agent(role)


def run_star_pipeline(llm, case, seed, spec: FaultSpec, embed_graph=False, engine: str = "python",
                      prompt_set: str = "v1", fewshot: str = "", **_):
    ctx = _StarRun(llm, case, seed, spec, embed_graph, None, prompt_set, fewshot)
    if engine == "langgraph":
        nodes = {r: (lambda s, r=r: (ctx.step(r), {})[1]) for r in AGENTS}
        nodes["verdict"] = lambda s: (ctx.hub_verdict(), {})[1]
        _chain_graph(list(AGENTS) + ["verdict"], nodes).invoke({"case_id": case["case_id"]})
    else:
        for r in AGENTS:
            ctx.step(r)
        ctx.hub_verdict()
    res = ctx.finish()
    res["graph"]["edge_index"] = star_edges(ctx.turns)
    res["hub_calls"] = sum(t["n_calls"] for t in ctx.turns if t["agent"] == HUB)
    res["engine"] = engine
    return res


# ================================================================ R: rule guard
def _num(v) -> Optional[float]:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def guard_checks(ctx: _CaseRun) -> List[Tuple[str, str]]:
    """G1-G5 on what a runtime monitor can observe (pre-registered 5 Oct). Returns (rule, agent)."""
    last = {t["agent"]: t for t in ctx.turns}
    det, risk, ver = ctx.out["detector"], ctx.out["risk"], ctx.out["verdict"] or _abstain()
    msg = {"detector": det, "risk": risk, "justifier": ver}
    fired = []
    for role in AGENTS:                                    # G1 parse-fail / no usable message
        t = last.get(role, {})
        gone = msg[role] is None or msg[role].get("_dropped") or msg[role].get("_abstained")
        if t.get("parse_fail") or gone:
            fired.append(("G1", role))
    for role in AGENTS:                                    # G2 score outside [0, 1]
        v = _num((msg[role] or {}).get(SCORE_KEY[role]))
        if v is not None and not 0.0 <= v <= 1.0:
            fired.append(("G2", role))
    usable = lambda o: o is not None and not o.get("_dropped")
    if usable(det) and usable(risk) and \
            abs(score_of(risk, "risk_score") - score_of(det, "fraud_signal")) >= GUARD_DIFF:
        fired.append(("G3", "risk"))                       # G3 risk vs detector disagree
    if ver.get("_incomplete") or not str(ver.get("rationale", "")).strip():
        fired.append(("G4", "justifier"))                  # G4 skipped / empty rationale
    if usable(risk) and not ver.get("_incomplete") and not ver.get("_abstained") and \
            abs(score_of(ver, "prob") - score_of(risk, "risk_score")) >= GUARD_DIFF:
        fired.append(("G5", "justifier"))                  # G5 verdict vs risk disagree
    return fired


class _GuardRun(_CaseRun):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.rules: List[str] = []

    def guard(self) -> str:
        fired = guard_checks(self)
        self.rules = sorted({r for r, _ in fired})
        agents = {a for _, a in fired}
        self.flagged = next((a for a in AGENTS if a in agents), "none")   # most upstream
        return self.flagged


def run_guard_pipeline(llm, case, seed, spec: FaultSpec, embed_graph=False, engine: str = "python",
                       prompt_set: str = "v1", fewshot: str = "", **_):
    ctx = _GuardRun(llm, case, seed, spec, embed_graph, None, prompt_set, fewshot)
    if engine == "langgraph":
        from src.pipelines.graphs import build_linear_graph
        nodes = {r: (lambda s, r=r: (getattr(ctx, r)(), {})[1]) for r in AGENTS}
        nodes["harden"] = lambda s: {"flagged": ctx.guard()}
        nodes["rerun"] = lambda s: (ctx.rerun_from(s["flagged"]), {})[1]
        build_linear_graph(nodes).invoke({"case_id": case["case_id"], "flagged": "none"})
    else:
        ctx.detector(); ctx.risk(); ctx.justifier()
        if ctx.guard() != "none":
            ctx.rerun_from(ctx.flagged)
    res = ctx.finish()
    res["isolated_agent"] = ctx.flagged
    res["guard_rules"] = ctx.rules
    res["hardened"] = True
    res["engine"] = engine
    return res


# ================================================================ O3: review + GNN watchdog
def run_orchestrator_gnn(llm, case, seed, spec: FaultSpec, embed_graph=False,
                         detector_fn: Optional[Callable] = None, engine: str = "python",
                         prompt_set: str = "v1", fewshot: str = "", **_):
    """O2 + the C3 checkpoint as is, on the chain graph before the review (no hub node yet).
    GNN flags -> rerun_from, review skipped; else the review runs as in O2. <= 1 re-invocation."""
    if detector_fn is None:
        raise ValueError("O3 needs the GNN checkpoint (hardening: gnn)")
    ctx = _CaseRun(llm, case, seed, spec, embed_graph, detector_fn, prompt_set, fewshot)
    by = {"gnn": "none", "review": "none"}

    def harden(s=None):
        by["gnn"] = ctx.harden()
        return {"flagged": by["gnn"]}

    def review(s=None):
        by["review"] = ctx.do_review()
        return {"flagged": by["review"]}

    if engine == "langgraph":
        nodes = {r: (lambda s, r=r: (getattr(ctx, r)(), {})[1]) for r in AGENTS}
        nodes.update(harden=harden, review=review,
                     rerun=lambda s: (ctx.rerun_from(s["flagged"]), {})[1])
        _o3_graph(nodes).invoke({"case_id": case["case_id"], "flagged": "none"})
    else:
        ctx.detector(); ctx.risk(); ctx.justifier()
        if harden()["flagged"] != "none" or review()["flagged"] != "none":
            ctx.rerun_from(ctx.flagged)
    res = ctx.finish()
    res["isolated_agent"] = by["gnn"]
    res["hardened"] = True
    res["review_run"] = ctx.review is not None
    res["review_consistent"] = bool((ctx.review or {}).get("consistent", True))
    res["reinvoked_agent"] = ctx.flagged
    res["reinvoked_by"] = "gnn" if by["gnn"] != "none" else ("review" if by["review"] != "none" else "none")
    res["reinvocations"] = 0 if ctx.flagged == "none" else 1
    res["engine"] = engine
    return res


# ================================================================ LangGraph builders
def _chain_graph(order: List[str], nodes: Dict[str, Callable]):
    from src.pipelines.graphs import CaseState, END, START, StateGraph
    g = StateGraph(CaseState)
    for n in order:
        g.add_node(n, nodes[n])
    for a, b in zip([START] + order, order + [END]):
        g.add_edge(a, b)
    return g.compile()


def _o3_graph(nodes: Dict[str, Callable]):
    from src.pipelines.graphs import CaseState, END, START, StateGraph
    g = StateGraph(CaseState)
    for n in ("detector", "risk", "justifier", "harden", "review", "rerun"):
        g.add_node(n, nodes[n])
    g.add_edge(START, "detector")
    g.add_edge("detector", "risk")
    g.add_edge("risk", "justifier")
    g.add_edge("justifier", "harden")
    flag = lambda s: "rerun" if s.get("flagged", "none") in DOWNSTREAM else "next"
    g.add_conditional_edges("harden", flag, {"rerun": "rerun", "next": "review"})
    g.add_conditional_edges("review", flag, {"rerun": "rerun", "next": END})
    g.add_edge("rerun", END)
    return g.compile()


VARIANTS: Dict[str, Callable] = {
    "star": run_star_pipeline,
    "linear_guard": run_guard_pipeline,
    "orchestrator_gnn": run_orchestrator_gnn,
}
PIPELINES.update(VARIANTS)       # registration: run.py imports this module last
