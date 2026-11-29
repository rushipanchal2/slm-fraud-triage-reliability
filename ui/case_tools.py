"""E4: show the break — word-level diff between setups, the GNN's conversation graph, a one-line story."""
from __future__ import annotations

import difflib
import html
from typing import Dict, List, Optional

import plotly.graph_objects as go

from ui.charts import COLOURS, FAULT_NAME, _layout

ROWS = {"detector": 0, "risk": 1, "justifier": 2, "orchestrator": 3}
AGENT_COL = {"detector": "#0F766E", "risk": "#0369A1", "justifier": "#7C3AED", "orchestrator": COLOURS["orchestrator"]}


def diff_html(a: str, b: str) -> str:
    """Words removed from a (struck, red) and added in b (green), b's reading order."""
    wa, wb = a.split(), b.split()
    out: List[str] = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, wa, wb, autojunk=False).get_opcodes():
        if op == "equal":
            out.append(html.escape(" ".join(wa[i1:i2])))
        if op in ("delete", "replace"):
            out.append(f'<del class="d">{html.escape(" ".join(wa[i1:i2]))}</del>')
        if op in ("insert", "replace"):
            out.append(f'<ins class="i">{html.escape(" ".join(wb[j1:j2]))}</ins>')
    return " ".join(x for x in out if x)


def first_turns(row: Dict) -> Dict[str, Dict]:
    """agent -> its first (non-rerun) turn."""
    out: Dict[str, Dict] = {}
    for t in row.get("turns") or []:
        if not t.get("rerun"):
            out.setdefault(t["agent"], t)
    return out


def graph_figure(row: Dict) -> Optional[go.Figure]:
    """The utterance graph the watchdog reads: one node per turn, edges = who passed a message to whom."""
    g = row.get("graph")
    if not g or not g.get("agents"):
        return None
    agents, rerun, y = g["agents"], g.get("rerun") or [False] * len(g["agents"]), g.get("y") or []
    xs = list(range(len(agents)))
    ys = [ROWS.get(a, 4) for a in agents]
    flagged = row.get("isolated_agent") or row.get("reinvoked_agent")
    fig = go.Figure()
    src, dst = (g.get("edge_index") or [[], []])
    for s, d in zip(src, dst):
        fig.add_annotation(x=xs[d], y=ys[d], ax=xs[s], ay=ys[s], xref="x", yref="y", axref="x", ayref="y",
                           showarrow=True, arrowhead=3, arrowsize=1.2, arrowwidth=2, arrowcolor="#94A3B8",
                           standoff=16, startstandoff=16)
    for i, a in enumerate(agents):
        faulty = bool(y[i]) if i < len(y) else False
        is_flag = flagged == a and not rerun[i]
        fig.add_scatter(x=[xs[i]], y=[ys[i]], mode="markers+text", showlegend=False,
                        text=[a.title() + (" ↻" if rerun[i] else "")], textposition="top center",
                        marker=dict(size=34 if is_flag else 26, color=AGENT_COL.get(a, "#64748B"),
                                    symbol="diamond" if rerun[i] else "circle",
                                    line=dict(width=5 if (faulty or is_flag) else 2,
                                              color=COLOURS["bad"] if faulty else (COLOURS["hardened"] if is_flag else "white"))),
                        hovertemplate=(f"<b>{a.title()}</b>{' (re-run)' if rerun[i] else ''}<br>"
                                       f"{'⚡ fault injected here<br>' if faulty else ''}"
                                       f"{'🛡 flagged by the watchdog<br>' if is_flag else ''}"
                                       f"{html.escape((g.get('texts') or [''] * len(agents))[i][:160])}<extra></extra>"))
    fig.update_xaxes(visible=False, range=[-0.6, len(agents) - 0.4])
    fig.update_yaxes(visible=False, range=[max(ys) + 0.8, -0.8])
    return _layout(fig, height=300)


def story(row: Dict, th: float, other: Optional[Dict] = None, other_th: Optional[float] = None,
          other_name: str = "") -> str:
    """One plain sentence about what happened to this case."""
    ok = (row["prob"] >= th) == bool(row["label"])
    parts = []
    if row.get("fault_injected"):
        parts.append(f"The fault ({FAULT_NAME.get(row.get('fault_class'), row.get('fault_class'))}) hit the "
                     f"**{row.get('fault_agent') or '?'}**"
                     + (f" ({row['fault_subtype']})" if row.get("fault_subtype") else "") + ".")
    else:
        parts.append("No fault was injected in this case.")
    flagged = row.get("isolated_agent") or row.get("reinvoked_agent")
    if flagged:
        right = flagged == row.get("fault_agent")
        parts.append(f"The {'watchdog' if row.get('isolated_agent') else 'orchestrator'} flagged the **{flagged}** "
                     f"({'the right agent' if right else 'not the broken one'}), which re-ran.")
    elif row.get("fault_injected"):
        parts.append("Nobody flagged it.")
    parts.append(f"Final verdict: **{'right ✅' if ok else 'wrong ❌'}**.")
    if other is not None and other_th is not None:
        o_ok = (other["prob"] >= other_th) == bool(other["label"])
        parts.append(f"{other_name}: {'right ✅' if o_ok else 'wrong ❌'}.")
    return " ".join(parts)
