"""Passive utterance logging and per-case graph construction (Step 5.1, HB v3 §7.4).

Logging never alters pipeline behaviour.  Each agent turn becomes one node;
an edge runs from a turn to the turn that consumed its output.  Node features
are [sentence embedding | role one-hot | parse_fail | log output length].

LEAKAGE RULE: a node's text is the message *as delivered downstream*
(render_message), never the raw output dict.  The harness tags perturbed
outputs with internal flags such as `_corrupted`; if those reached the node
text, the detector would be reading the answer key.  What a node shows is
exactly what a deployed monitor could observe: the missing-input marker for a
dropped message, the shortened text for a truncation, the coarsened score for a
paraphrase, and -- for a corrupted risk score -- nothing but the number itself.
"""
from __future__ import annotations

import hashlib
import json
import math
import threading
import time
from typing import Dict, List, Optional

from src.faults.harness import render_message

ROLES = ["detector", "risk", "justifier", "orchestrator"]


def new_log() -> List[dict]:
    return []


def observable_text(agent: str, output: Optional[dict]) -> str:
    """The text a runtime monitor can see for this turn (no harness flags)."""
    if agent == "orchestrator":
        clean = {k: v for k, v in (output or {}).items() if not k.startswith("_")}
        return json.dumps(clean, sort_keys=True) if output is not None else "[no output]"
    return render_message(output)


def log_turn(turns: List[dict], agent: str, output: Optional[dict], cost,
             prompt_version: str = "v1", faulted: bool = False,
             rerun: bool = False, input_text: str = "") -> None:
    text = observable_text(agent, output)
    turns.append({
        "turn_idx": len(turns),
        "agent": agent,
        "input_text": input_text,
        "output_text": text,
        "output_hash": hashlib.md5(text.encode()).hexdigest()[:10],
        "parse_fail": bool(getattr(cost, "parse_fail", False)),
        "retried": bool(getattr(cost, "retried", False)),
        "n_calls": int(getattr(cost, "n_calls", 1)),
        "latency_s": round(float(getattr(cost, "latency_s", 0.0)), 4),
        "in_tok": int(getattr(cost, "in_tok", 0)),
        "out_tok": int(getattr(cost, "out_tok", 0)),
        "prompt_version": prompt_version,
        "fault_label": int(bool(faulted)),   # ground truth for the GNN
        "rerun": bool(rerun),
        "ts": round(time.time(), 3),
    })


def build_edges(turns: List[dict]) -> List[List[int]]:
    """Message-flow edges.

    Consecutive agent turns are chained; an orchestrator turn links from every
    preceding agent turn (it consumes all of them) and to any turn that follows
    it (the re-invocation it triggered).
    """
    edges: List[List[int]] = []
    agent_turns = [t for t in turns if t["agent"] != "orchestrator"]
    for a, b in zip(agent_turns, agent_turns[1:]):
        edges.append([a["turn_idx"], b["turn_idx"]])
    for t in turns:
        if t["agent"] != "orchestrator":
            continue
        for prev in turns:
            if prev["turn_idx"] < t["turn_idx"] and prev["agent"] != "orchestrator":
                edges.append([prev["turn_idx"], t["turn_idx"]])
        for nxt in turns:
            if nxt["turn_idx"] > t["turn_idx"]:
                edges.append([t["turn_idx"], nxt["turn_idx"]])
    return edges


_EMBEDDER = None
EMBED_MODEL = "all-MiniLM-L6-v2"
EMBED_DIM = 384


_EMBEDDER_LOCK = threading.Lock()


def get_embedder(model_name: str = EMBED_MODEL):
    """Load once; the lock stops 16 runner threads each loading (and downloading) the model (E14)."""
    global _EMBEDDER
    if _EMBEDDER is None:
        with _EMBEDDER_LOCK:
            if _EMBEDDER is None:
                from sentence_transformers import SentenceTransformer
                _EMBEDDER = SentenceTransformer(model_name)
    return _EMBEDDER


def node_features(turns: List[dict], embed: bool = True, dim: int = EMBED_DIM) -> List[List[float]]:
    """Return one feature vector per turn.

    embed=False produces a zero embedding block, which keeps the pipeline
    runnable (and fast) in mock mode without downloading model weights.
    """
    texts = [t["output_text"] for t in turns]
    if embed and texts:
        vecs = get_embedder().encode(texts, show_progress_bar=False).tolist()
    else:
        vecs = [[0.0] * dim for _ in texts]
    feats = []
    for t, v in zip(turns, vecs):
        onehot = [1.0 if t["agent"] == r else 0.0 for r in ROLES]
        extra = [1.0 if t["parse_fail"] else 0.0,
                 math.log1p(len(t["output_text"]))]
        feats.append(list(v) + onehot + extra)
    return feats


def to_graph(case_id: str, turns: List[dict], embed: bool = True) -> Dict:
    return {
        "case_id": case_id,
        "x": node_features(turns, embed=embed),
        "edge_index": build_edges(turns),
        "y": [t["fault_label"] for t in turns],
        "agents": [t["agent"] for t in turns],
        "texts": [t["output_text"] for t in turns],
        "rerun": [t["rerun"] for t in turns],
        "embedded": bool(embed),
    }
