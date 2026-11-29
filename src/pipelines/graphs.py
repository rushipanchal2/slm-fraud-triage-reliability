"""LangGraph StateGraph construction for both topologies (Steps 5 and 6).

The proposal commits to LangGraph orchestration, so with `engine: langgraph`
(the default when LangGraph is installed) every case is executed by one of the
compiled graphs below.  The node callables are thin wrappers around the SAME
agent functions the plain-Python engine uses (src/pipelines/run.py), and
tests/test_engines.py asserts the two engines produce identical results.

Per-case artefacts (outputs, utterance log) live on a context object owned by
the node closures; the graph state carries only what routing needs.
"""
from __future__ import annotations

from typing import Callable, Dict, TypedDict

try:
    from langgraph.graph import END, START, StateGraph
    HAS_LANGGRAPH = True
except ImportError:  # pragma: no cover
    HAS_LANGGRAPH = False
    START = END = None
    StateGraph = object


class CaseState(TypedDict, total=False):
    case_id: str
    flagged: str          # agent chosen for isolation / re-invocation, or "none"


def _route_on_flag(state: CaseState) -> str:
    return "rerun" if state.get("flagged", "none") != "none" else "end"


def build_linear_graph(nodes: Dict[str, Callable]):
    """Detector -> Risk -> Justifier [-> harden -> (rerun)].

    Strictly sequential: the only branch is the hardening layer's one-way
    intervention, which exists only in C3 conditions.
    """
    if not HAS_LANGGRAPH:
        raise ImportError("pip install langgraph")
    g = StateGraph(CaseState)
    for name in ("detector", "risk", "justifier"):
        g.add_node(name, nodes[name])
    g.add_edge(START, "detector")
    g.add_edge("detector", "risk")
    g.add_edge("risk", "justifier")
    if "harden" in nodes:
        g.add_node("harden", nodes["harden"])
        g.add_node("rerun", nodes["rerun"])
        g.add_edge("justifier", "harden")
        g.add_conditional_edges("harden", _route_on_flag, {"rerun": "rerun", "end": END})
        g.add_edge("rerun", END)
    else:
        g.add_edge("justifier", END)
    return g.compile()


def build_orch_graph(nodes: Dict[str, Callable]):
    """Fixed-order dispatch, one review, at most one re-invocation."""
    if not HAS_LANGGRAPH:
        raise ImportError("pip install langgraph")
    g = StateGraph(CaseState)
    for name in ("detector", "risk", "justifier", "review", "rerun"):
        g.add_node(name, nodes[name])
    g.add_edge(START, "detector")
    g.add_edge("detector", "risk")
    g.add_edge("risk", "justifier")
    g.add_edge("justifier", "review")
    g.add_conditional_edges("review", _route_on_flag, {"rerun": "rerun", "end": END})
    g.add_edge("rerun", END)
    return g.compile()
