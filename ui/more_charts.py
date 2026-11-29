"""E3: the missing pictures (faithfulness, cost & speed, linear vs orchestrator, stability, watchdog).

Descriptive views over recorded outputs; the thesis verdicts stay those in findings.json.
"""
from __future__ import annotations

from typing import Dict

import pandas as pd
import plotly.graph_objects as go

from ui.charts import COLOURS, FAULT_NAME, NAVY, _layout, colour, describe


def faithfulness(fj: Dict[str, Dict]) -> go.Figure:
    conds = [c for c in sorted(fj) if not c.endswith("val")]
    fig = go.Figure()
    fig.add_bar(x=[describe(c) for c in conds], y=[fj[c].get("faithfulness_mean") for c in conds],
                marker_color=[colour(c) for c in conds], name="Claims backed by the facts",
                customdata=[[fj[c].get("n_scored"), fj[c].get("rubric_mean")] for c in conds],
                hovertemplate="<b>%{x}</b><br>%{y:.0%} of claims supported<br>rubric %{customdata[1]:.2f}/5"
                              "<br>n = %{customdata[0]}<extra></extra>")
    fig.update_yaxes(title="Share of explanation claims backed by the case facts", tickformat=".0%", range=[0, 1])
    fig.update_xaxes(tickangle=-30)
    return _layout(fig, height=420)


def cost(lat: Dict[str, Dict], cases: pd.DataFrame) -> go.Figure:
    conds = [c for c in sorted(lat) if not c.endswith("val")] or sorted(cases.condition.unique())
    calls = {c: (lat.get(c, {}).get("calls_per_case") or cases[cases.condition == c].n_calls.mean()) for c in conds}
    secs = {c: lat.get(c, {}).get("latency_mean_s") for c in conds}
    fig = go.Figure()
    fig.add_bar(x=[describe(c) for c in conds], y=[calls[c] for c in conds], marker_color=[colour(c) for c in conds],
                name="Model calls per case", hovertemplate="<b>%{x}</b><br>%{y:.2f} model calls per case<extra></extra>")
    if any(v is not None for v in secs.values()):
        fig.add_scatter(x=[describe(c) for c in conds], y=[secs[c] for c in conds], yaxis="y2", mode="markers+lines",
                        name="Seconds per case (sequential)", line=dict(color="#F59E0B", width=3),
                        hovertemplate="%{y:.2f} s per case<extra></extra>")
        fig.update_layout(yaxis2=dict(title="Seconds per case", overlaying="y", side="right", showgrid=False))
    fig.update_yaxes(title="Model calls per case")
    fig.update_xaxes(tickangle=-30)
    return _layout(fig, height=420)


def topology(scores: Dict[str, float]) -> go.Figure:
    """F1 per fault for: no fault, faulted linear, linear + watchdog, orchestrator under the fault."""
    series = [("Linear, no fault", "C1", COLOURS["clean"]), ("Linear + fault", "C2", NAVY),
              ("Linear + fault + watchdog", "C3", COLOURS["hardened"]), ("Orchestrator + fault", "O2", COLOURS["orchestrator"])]
    fig = go.Figure()
    xs = [FAULT_NAME[x] for x in "abcd"]
    for name, p, col in series:
        ys = [scores.get("C1") if p == "C1" else scores.get(f"{p}{x}") for x in "abcd"]
        if any(v is not None for v in ys):
            fig.add_bar(x=xs, y=ys, name=name, marker_color=col, hovertemplate=f"{name}<br>F1 %{{y:.3f}}<extra></extra>")
    fig.update_layout(barmode="group")
    fig.update_yaxes(title="F1 (higher is better)", range=[0, 1])
    return _layout(fig, height=400)


def stability(per_seed: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for c, g in per_seed.groupby("condition"):
        fig.add_scatter(x=[describe(c)] * len(g), y=g.value, mode="markers", showlegend=False,
                        marker=dict(size=14, color=colour(c), line=dict(width=2, color="white")),
                        customdata=g.seed, hovertemplate="<b>%{x}</b><br>seed %{customdata}: %{y:.3f}<extra></extra>")
    fig.update_yaxes(title="F1 per repeat (seed)")
    fig.update_xaxes(tickangle=-30)
    return _layout(fig, height=400)


def watchdog(sub: pd.DataFrame) -> go.Figure:
    order = ["detector", "risk", "justifier", "none"]
    t = pd.crosstab(sub.fault_agent.fillna("none"), sub.isolated_agent.fillna("none")).reindex(
        index=order, columns=order, fill_value=0)
    t = t.loc[(t.sum(axis=1) > 0)]
    z = t.values
    fig = go.Figure(go.Heatmap(z=z, x=[f"flagged: {c}" for c in t.columns], y=[f"broken: {r}" for r in t.index],
                               colorscale=[[0, "rgba(148,163,184,0.12)"], [1, COLOURS["hardened"]]], showscale=False,
                               text=z, texttemplate="%{text}", xgap=4, ygap=4,
                               hovertemplate="%{y} · %{x}: %{z} cases<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, height=320)
