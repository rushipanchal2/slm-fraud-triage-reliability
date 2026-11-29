"""Colours and Plotly figures. One colour per meaning, used the same way on every page.

Charts are vector (crisp on any screen); the camera button saves PNG at 3x (≈300 dpi on a slide).
"""
from __future__ import annotations

from typing import Dict, List, Optional

import pandas as pd
import plotly.graph_objects as go

NAVY, INK = "#00205B", "#14213D"
COLOURS = {
    "clean": "#14B8A6",        # teal
    "a": "#F59E0B",            # amber   (bad prompt)
    "b": "#F97066",            # coral   (lost / garbled message)
    "c": "#D946EF",            # magenta (corrupted risk score)
    "d": "#8B5CF6",            # violet  (skipped step)
    "hardened": "#10B981",     # emerald (GNN watchdog)
    "orchestrator": "#0EA5E9", # sky     (orchestrator)
    "single": "#94A3B8",       # slate   (single model)
    "gemma": "#64748B",
    "ok": "#16A34A", "bad": "#DC2626", "neutral": "#94A3B8",
}
ICON = {"clean": "●", "a": "▲", "b": "◆", "c": "■", "d": "✚", "hardened": "🛡", "orchestrator": "◎",
        "single": "○"}
FAULT_NAME = {"a": "Bad prompt", "b": "Lost / garbled message", "c": "Corrupted risk score",
              "d": "Skipped step", "none": "No fault"}
VERDICT = {"SUPPORTED": ("#10B981", "✔"), "NOT SUPPORTED": ("#DC2626", "✖"),
           "INCONCLUSIVE": ("#94A3B8", "?"), "DESCRIPTIVE": ("#0EA5E9", "ℹ")}
DESIGN = {"Single": COLOURS["single"], "Linear": NAVY, "Linear+GNN": COLOURS["hardened"],
          "Orchestrator": COLOURS["orchestrator"]}
CONFIG = {"displaylogo": False,
          "toImageButtonOptions": {"format": "png", "scale": 3, "filename": "topic1_figure"}}


def kind_of(cond: str) -> str:
    """Colour key of a condition: C0 single, C1/O1 clean, C2x/O2x fault x, C3x hardened."""
    base = cond.replace("val", "")
    if base.startswith("G"):
        return "gemma"
    if base == "C0":
        return "single"
    if base.startswith("C3"):
        return "hardened"
    if base in ("C1", "O1"):
        return "clean" if base == "C1" else "orchestrator"
    return base[-1] if base[-1] in "abcd" else "clean"


def colour(cond: str) -> str:
    return COLOURS[kind_of(cond)]


def describe(cond: str) -> str:
    base = cond.replace("val", "")
    tail = " (validation)" if cond.endswith("val") else ""
    if base == "C0":
        return "Single model" + tail
    if base == "C1":
        return "Linear team, no fault" + tail
    if base == "O1":
        return "Orchestrator team, no fault" + tail
    if base.startswith("C2"):
        return f"Linear + fault: {FAULT_NAME[base[-1]]}" + tail
    if base.startswith("C3"):
        return f"Linear + fault {base[-1]} + GNN watchdog" + tail
    if base.startswith("O2"):
        return f"Orchestrator + fault: {FAULT_NAME[base[-1]]}" + tail
    if base == "G0":
        return "Gemma single model" + tail
    if base == "G1":
        return "Gemma linear team" + tail
    return cond


def _layout(fig: go.Figure, title: str = "", height: int = 380) -> go.Figure:
    fig.update_layout(title=dict(text=title, x=0, font=dict(size=15)), height=height,
                      margin=dict(l=10, r=10, t=40 if title else 10, b=10),
                      font=dict(family="Inter, Arial, sans-serif", size=13),
                      hoverlabel=dict(font_size=13), legend=dict(orientation="h", y=-0.18),
                      transition=dict(duration=400, easing="cubic-in-out"))
    return fig


def bar_metric(rows: List[Dict], metric_label: str, ref: Optional[float] = None) -> go.Figure:
    """rows: condition, value, lo, hi -> horizontal bars with CI whiskers, coloured by meaning."""
    d = pd.DataFrame(rows)
    fig = go.Figure()
    for _, r in d.iterrows():
        fig.add_bar(y=[describe(r.condition)], x=[r.value], orientation="h", name=r.condition,
                    marker_color=colour(r.condition), showlegend=False,
                    error_x=dict(type="data", symmetric=False, array=[max(r.hi - r.value, 0)],
                                 arrayminus=[max(r.value - r.lo, 0)], color="#64748B", thickness=1.5)
                    if pd.notna(r.get("lo")) else None,
                    hovertemplate=f"<b>{describe(r.condition)}</b><br>{metric_label} %{{x:.3f}}"
                                  + (f"<br>95% range {r.lo:.3f}–{r.hi:.3f}" if pd.notna(r.get("lo")) else "")
                                  + "<extra></extra>")
    if ref is not None:
        fig.add_vline(x=ref, line_dash="dot", line_color="#64748B")
    fig.update_xaxes(title=metric_label, rangemode="tozero")
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, height=max(240, 34 * len(d) + 80))


def diff_bars(rows: List[Dict], title: str, xlabel: str) -> go.Figure:
    """rows: label, key (colour key), est, lo, hi -> dot-and-whisker difference plot around zero."""
    fig = go.Figure()
    for r in rows:
        sure = r["lo"] > 0 or r["hi"] < 0
        fig.add_scatter(x=[r["est"]], y=[r["label"]], mode="markers",
                        marker=dict(size=16, color=COLOURS.get(r["key"], NAVY), symbol="circle",
                                    line=dict(width=2, color="white")),
                        error_x=dict(type="data", symmetric=False, array=[r["hi"] - r["est"]],
                                     arrayminus=[r["est"] - r["lo"]], thickness=3,
                                     color=COLOURS.get(r["key"], NAVY)),
                        showlegend=False,
                        hovertemplate=f"<b>{r['label']}</b><br>change %{{x:+.3f}}<br>95% range "
                                      f"{r['lo']:+.3f} to {r['hi']:+.3f}<br>"
                                      + ("clear effect" if sure else "can't tell (range crosses 0)")
                                      + "<extra></extra>")
    fig.add_vline(x=0, line_color="#64748B", line_width=1.5)
    fig.update_xaxes(title=xlabel, zeroline=False)
    return _layout(fig, title, height=max(220, 60 * len(rows) + 90))


def confusion(m: Dict) -> go.Figure:
    text = [[f"Caught fraud<br><b>{m['tp']}</b>", f"Missed fraud<br><b>{m['fn']}</b>"],
            [f"False alarm<br><b>{m['fp']}</b>", f"Correctly cleared<br><b>{m['tn']}</b>"]]
    fig = go.Figure(go.Heatmap(z=[[1, 0], [0, 1]], text=text, texttemplate="%{text}", showscale=False,
                               colorscale=[[0, "#FECACA"], [1, "#A7F3D0"]], hoverinfo="skip",
                               xgap=6, ygap=6))
    fig.update_xaxes(showticklabels=False)
    fig.update_yaxes(showticklabels=False, autorange="reversed")
    return _layout(fig, height=260)


def radar(score: pd.DataFrame, dims: List[str]) -> go.Figure:
    fig = go.Figure()
    for _, r in score.iterrows():
        vals = [r[f"{d}_norm"] for d in dims]
        fig.add_scatterpolar(r=vals + vals[:1], theta=dims + dims[:1], fill="toself", name=r.design,
                             line_color=DESIGN.get(r.design, NAVY), opacity=0.75,
                             hovertemplate="%{theta}: %{r:.2f}<extra>" + r.design + "</extra>")
    fig.update_layout(polar=dict(radialaxis=dict(range=[0, 1], showticklabels=False)))
    return _layout(fig, height=420)


def sankey(counts: Dict[str, int]) -> go.Figure:
    """Cases: all -> faulted/clean -> caught/missed -> correct/wrong verdict."""
    labels = ["All cases", "Fault injected", "No fault", "Watchdog flagged the right agent",
              "Not caught", "Correct verdict", "Wrong verdict"]
    col = ["#64748B", COLOURS["c"], COLOURS["clean"], COLOURS["hardened"], "#F97066", "#16A34A", "#DC2626"]
    links = [(0, 1, counts["faulted"]), (0, 2, counts["clean"]), (1, 3, counts["caught"]),
             (1, 4, counts["faulted"] - counts["caught"]), (3, 5, counts["caught_ok"]),
             (3, 6, counts["caught"] - counts["caught_ok"]), (4, 5, counts["missed_ok"]),
             (4, 6, counts["faulted"] - counts["caught"] - counts["missed_ok"]),
             (2, 5, counts["clean_ok"]), (2, 6, counts["clean"] - counts["clean_ok"])]
    links = [l for l in links if l[2] > 0]
    fig = go.Figure(go.Sankey(node=dict(label=labels, color=col, pad=18, thickness=18),
                              link=dict(source=[l[0] for l in links], target=[l[1] for l in links],
                                        value=[l[2] for l in links],
                                        color=["rgba(148,163,184,0.35)"] * len(links))))
    return _layout(fig, height=380)


def gauge(pct: float) -> go.Figure:
    fig = go.Figure(go.Indicator(mode="gauge+number", value=pct, number=dict(suffix="%", font=dict(size=44)),
                                 gauge=dict(axis=dict(range=[0, 100]), bar=dict(color=COLOURS["clean"]),
                                            bgcolor="rgba(148,163,184,0.15)", borderwidth=0)))
    return _layout(fig, height=240).update_layout(margin=dict(l=30, r=30, t=30, b=10))


def progress_grid(df: pd.DataFrame) -> go.Figure:
    d = df.copy()
    d["pct"] = 100 * d.done / d.total.clip(lower=1)
    d["label"] = d.condition + " · seed " + d.seed.astype(str)
    fig = go.Figure()
    fig.add_bar(y=d.label, x=d.total, orientation="h", marker_color="rgba(148,163,184,0.25)",
                hoverinfo="skip", showlegend=False)
    fig.add_bar(y=d.label, x=d.done, orientation="h", marker_color=[colour(c) for c in d.condition],
                showlegend=False, customdata=d[["pct", "total"]],
                hovertemplate="<b>%{y}</b><br>%{x}/%{customdata[1]} cases (%{customdata[0]:.0f}%)<extra></extra>")
    fig.update_layout(barmode="overlay")
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, height=max(200, 28 * len(d) + 60))


def line(df: pd.DataFrame, x: str, y: str, ylabel: str) -> go.Figure:
    fig = go.Figure(go.Scatter(x=df[x], y=df[y], mode="lines+markers", line=dict(color=COLOURS["clean"], width=3),
                               fill="tozeroy", fillcolor="rgba(20,184,166,0.12)"))
    fig.update_yaxes(title=ylabel)
    return _layout(fig, height=260)


def pareto(score: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for _, r in score.iterrows():
        fig.add_scatter(x=[r.calls_per_case], y=[r.detection], mode="markers+text", text=[r.design],
                        textposition="top center", showlegend=False,
                        marker=dict(size=22 if r.get("pareto_front") else 14, color=DESIGN.get(r.design, NAVY),
                                    symbol="star" if r.get("pareto_front") else "circle",
                                    line=dict(width=2, color="white")),
                        hovertemplate=f"<b>{r.design}</b><br>detection %{{y:.3f}}<br>model calls per case "
                                      f"%{{x:.2f}}<br>{'on the best-trade-off front' if r.get('pareto_front') else ''}"
                                      "<extra></extra>")
    fig.update_xaxes(title="Cost: model calls per case (lower is cheaper)")
    fig.update_yaxes(title="Detection (PR-AUC, higher is better)")
    return _layout(fig, height=380)
