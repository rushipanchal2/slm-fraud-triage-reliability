"""Graph-based hardening layer and its two mandatory ablations (Step 9).

GraphSAGE (primary) / GCN (alternative) node classifier over per-case utterance
graphs, trained on injection-labelled VALIDATION graphs (so the test pool never
trains the detector).  At inference it scores each turn; the flagged agent is
isolated (its outgoing message is discarded) and it and everything downstream
is re-run -- the G-Safeguard mechanism repurposed for benign faults.

Evaluation protocol (proposal §7.8, HB v3 §9.2):
  * threshold tuned on a held-out fold of the validation graphs (split by case)
  * detector precision/recall reported on held-out TEST-case graphs
  * leave-one-fault-class-out AND leave-one-seed-out generalisation
  * ablation 1: MLP on the same node features, no edges
  * ablation 2: surface heuristic, no learning
"""
from __future__ import annotations

import random
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

AGENT_ROLES = ("detector", "risk", "justifier")
NO_INPUT = "[no input received]"


# --------------------------------------------------------------- data utils
def graphs_to_tensors(graphs: List[dict]):
    import torch
    from torch_geometric.data import Data
    out = []
    for g in graphs:
        if not g["x"]:
            continue
        ei = (torch.tensor(g["edge_index"], dtype=torch.long).t().contiguous()
              if g["edge_index"] else torch.zeros((2, 0), dtype=torch.long))
        out.append(Data(x=torch.tensor(g["x"], dtype=torch.float),
                        edge_index=ei,
                        y=torch.tensor(g["y"], dtype=torch.long)))
    return out


def first_pass(graph: dict) -> dict:
    """Restrict a logged graph to the turns the detector saw at decision time.

    C2 logs never contain re-runs, but C3 logs do; the detector always decides on
    the first pass, so evaluation must look at exactly that view.
    """
    keep = [i for i, r in enumerate(graph.get("rerun", [False] * len(graph["x"]))) if not r]
    if len(keep) == len(graph["x"]):
        return graph
    remap = {old: new for new, old in enumerate(keep)}
    g = dict(graph)
    for k in ("x", "y", "agents", "texts", "rerun"):
        if k in graph:
            g[k] = [graph[k][i] for i in keep]
    g["edge_index"] = [[remap[a], remap[b]] for a, b in graph["edge_index"]
                       if a in remap and b in remap]
    return g


def _pick(agents: Sequence[str], scores: Sequence[float], thr: float) -> str:
    """Highest-scoring agent turn at or above threshold; the hub is never isolated."""
    best, best_s = "none", thr
    for agent, s in zip(agents, scores):
        if agent in AGENT_ROLES and s >= best_s:
            best, best_s = agent, float(s)
    return best


def tune_flag_threshold(graphs: List[dict], score_fn: Callable[[dict], List[float]],
                        grid: Sequence[float] = tuple(np.linspace(0.05, 0.95, 19))) -> float:
    """Threshold maximising case-level isolation F1 on held-out tuning graphs."""
    cached = [(g, score_fn(g)) for g in (first_pass(g) for g in graphs)]
    best_t, best_f = 0.5, -1.0
    for t in grid:
        q = _quality([(g, _pick(g.get("agents", []), s, t)) for g, s in cached])
        if q["f1"] > best_f:
            best_t, best_f = float(t), q["f1"]
    return best_t


class TurnDetector:
    """GraphSAGE (primary) or GCN (alternative) node classifier."""

    def __init__(self, in_dim: int, hidden: int = 64, arch: str = "sage",
                 seed: int = 0, embed: bool = True):
        import torch
        from torch_geometric.nn import GCNConv, SAGEConv
        torch.manual_seed(seed)
        Conv = SAGEConv if arch == "sage" else GCNConv

        class Net(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.c1, self.c2 = Conv(in_dim, hidden), Conv(hidden, 2)
                self.drop = torch.nn.Dropout(0.2)

            def forward(self, x, ei):
                h = self.c1(x, ei).relu()
                return self.c2(self.drop(h), ei)

        self.in_dim, self.hidden, self.arch, self.seed, self.embed = in_dim, hidden, arch, seed, embed
        self.model = Net()
        self.threshold = 0.5

    def fit(self, graphs: List[dict], epochs: int = 60, lr: float = 0.01,
            verbose: bool = False) -> "TurnDetector":
        import torch
        import torch.nn.functional as F
        from torch_geometric.loader import DataLoader

        data = graphs_to_tensors(graphs)
        if not data:
            raise ValueError("no usable graphs for training")
        ys = torch.cat([d.y for d in data])
        pos = float((ys == 1).sum()); neg = float((ys == 0).sum())
        w = torch.tensor([1.0, max(neg / max(pos, 1.0), 1.0)], dtype=torch.float)

        opt = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=5e-4)
        loader = DataLoader(data, batch_size=32, shuffle=True,
                            generator=torch.Generator().manual_seed(self.seed))
        self.model.train()
        for ep in range(epochs):
            tot = 0.0
            for batch in loader:
                opt.zero_grad()
                loss = F.cross_entropy(self.model(batch.x, batch.edge_index),
                                       batch.y, weight=w)
                loss.backward(); opt.step()
                tot += float(loss.detach())
            if verbose and ep % 20 == 0:
                print(f"  epoch {ep:3d}  loss {tot/len(loader):.4f}")
        return self

    def scores(self, graph: dict) -> List[float]:
        import torch
        if not graph["x"]:
            return []
        self.model.eval()
        d = graphs_to_tensors([graph])[0]
        with torch.no_grad():
            return torch.softmax(self.model(d.x, d.edge_index), dim=1)[:, 1].tolist()

    predict_graph = scores

    def flag(self, graph: dict) -> str:
        """Return the agent to isolate, or 'none'."""
        return _pick(graph.get("agents", []), self.scores(graph), self.threshold)

    def tune(self, graphs: List[dict]) -> float:
        self.threshold = tune_flag_threshold(graphs, self.scores)
        return self.threshold

    def save(self, path: str | Path, **extra) -> None:
        import torch
        p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state": self.model.state_dict(), "arch": self.arch,
                    "threshold": self.threshold, "in_dim": self.in_dim,
                    "hidden": self.hidden, "embed": self.embed, **extra}, p)

    @classmethod
    def load(cls, path: str | Path) -> "TurnDetector":
        import torch
        ck = torch.load(path, map_location="cpu", weights_only=False)
        det = cls(int(ck["in_dim"]), hidden=int(ck.get("hidden", 64)),
                  arch=ck.get("arch", "sage"), embed=bool(ck.get("embed", True)))
        det.model.load_state_dict(ck["state"])
        det.threshold = float(ck.get("threshold", 0.5))
        det.model.eval()
        return det


# --------------------------------------------------------------- ablations
class MLPDetector:
    """Ablation 1: same node features, NO edges. Is message passing earning its place?"""

    def __init__(self, seed: int = 0):
        from sklearn.neural_network import MLPClassifier
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        self.model = make_pipeline(StandardScaler(),
                                   MLPClassifier(hidden_layer_sizes=(64,), max_iter=600,
                                                 early_stopping=True, random_state=seed))
        self.threshold = 0.5

    def fit(self, graphs: List[dict]) -> "MLPDetector":
        X = [row for g in graphs for row in g["x"]]
        y = [lbl for g in graphs for lbl in g["y"]]
        self.model.fit(np.array(X), np.array(y))
        return self

    def scores(self, graph: dict) -> List[float]:
        if not graph["x"]:
            return []
        return self.model.predict_proba(np.array(graph["x"]))[:, 1].tolist()

    def tune(self, graphs: List[dict]) -> float:
        self.threshold = tune_flag_threshold(graphs, self.scores)
        return self.threshold

    def flag(self, graph: dict) -> str:
        return _pick(graph.get("agents", []), self.scores(graph), self.threshold)


class HeuristicDetector:
    """Ablation 2: no learning at all -- surface cues only.

    Flags the first agent turn showing a visible defect: the missing-input
    marker, a parse failure, or an empty/very short message.  If this matches
    the GNN on the obvious classes, report it and let the GNN's value rest on
    the subtle ones (corrupted risk score, under-specified prompt).
    """

    def __init__(self, min_len: int = 40):
        self.min_len = min_len
        self.threshold = 0.5

    def scores(self, graph: dict) -> List[float]:
        texts = graph.get("texts") or [""] * len(graph["x"])
        out = []
        for feats, txt in zip(graph["x"], texts):
            bad = (NO_INPUT in txt or feats[-2] >= 0.5 or len(txt) < self.min_len
                   or txt.rstrip().endswith("rationale:"))
            out.append(1.0 if bad else 0.0)
        return out

    def tune(self, graphs: List[dict]) -> float:
        return self.threshold

    def flag(self, graph: dict) -> str:
        return _pick(graph.get("agents", []), self.scores(graph), self.threshold)


# --------------------------------------------------------------- evaluation
def detector_quality(graphs: List[dict], flag_fn: Callable[[dict], str]) -> Dict[str, float]:
    """Isolation quality against injected ground truth, on the first-pass view."""
    views = [first_pass(g) for g in graphs]
    return _quality([(g, flag_fn(g)) for g in views])


def _quality(pairs: List[Tuple[dict, str]]) -> Dict[str, float]:
    """Case level: did the detector name exactly the faulty agent?
    Agent level (proposal Table 4): false-isolation = healthy agents isolated /
    all healthy agents.
    """
    tp = fp = fn = tn = 0
    healthy_agents = healthy_isolated = 0
    healthy_cases = healthy_cases_flagged = 0
    for g, pred in pairs:
        agents = [a for a in g.get("agents", []) if a in AGENT_ROLES]
        truth = {a for a, y in zip(g.get("agents", []), g["y"]) if y == 1 and a in AGENT_ROLES}
        predicted = {pred} if pred != "none" else set()
        tp += len(truth & predicted)
        fp += len(predicted - truth)
        fn += len(truth - predicted)
        tn += int(not truth and not predicted)
        healthy_agents += len(set(agents) - truth)
        healthy_isolated += len(predicted - truth)
        if not truth:
            healthy_cases += 1
            healthy_cases_flagged += int(bool(predicted))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": prec, "recall": rec, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "false_isolation_rate_agent": healthy_isolated / healthy_agents if healthy_agents else 0.0,
            "false_isolation_rate_case": (healthy_cases_flagged / healthy_cases
                                          if healthy_cases else 0.0),
            "n_graphs": len(pairs)}


def split_by_case(graphs: List[dict], frac: float = 0.2, seed: int = 0
                  ) -> Tuple[List[dict], List[dict]]:
    """Fit/tune split keyed on case_id so no case sits on both sides."""
    ids = sorted({g["case_id"] for g in graphs})
    random.Random(seed).shuffle(ids)
    tune_ids = set(ids[:max(1, int(len(ids) * frac))])
    return ([g for g in graphs if g["case_id"] not in tune_ids],
            [g for g in graphs if g["case_id"] in tune_ids])


def fit_tuned(kind: str, train: List[dict], in_dim: int, arch: str = "sage",
              seed: int = 0, epochs: int = 60, embed: bool = True):
    """Fit a detector on a case-disjoint fit fold and tune its threshold on the rest."""
    fit, tune = split_by_case(train, 0.2, seed)
    if kind == "gnn":
        det = TurnDetector(in_dim, arch=arch, seed=seed, embed=embed).fit(fit, epochs=epochs)
    elif kind == "mlp":
        det = MLPDetector(seed).fit(fit)
    else:
        det = HeuristicDetector()
    det.tune(tune)
    return det


def leave_one_out(groups: Dict[str, List[dict]], in_dim: int, kind: str = "gnn",
                  arch: str = "sage", seed: int = 0, embed: bool = True
                  ) -> Dict[str, Dict[str, float]]:
    """Train on all groups but one, test on the held-out group.

    Used for both leave-one-fault-class-out and leave-one-seed-out.  A detector
    that only recognises faults (or runs) it has already seen has limited
    practical value; report this honestly, good or bad.
    """
    results = {}
    for held in sorted(groups):
        train = [g for k, gs in groups.items() if k != held for g in gs]
        if not train or not any(sum(g["y"]) for g in train):
            continue
        det = fit_tuned(kind, train, in_dim, arch, seed, embed=embed)
        results[held] = detector_quality(groups[held], det.flag)
    return results


def leave_one_fault_out(graphs_by_class: Dict[str, List[dict]], in_dim: int,
                        arch: str = "sage", seed: int = 0) -> Dict[str, Dict[str, float]]:
    """Backwards-compatible wrapper."""
    return leave_one_out(graphs_by_class, in_dim, "gnn", arch, seed)
