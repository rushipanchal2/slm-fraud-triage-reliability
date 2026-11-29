
import numpy as np
import pandas as pd
import streamlit as st

from ui import common, data, pins
from ui.charts import (COLOURS, VERDICT, bar_metric, confusion, describe, diff_bars,
                       pareto, radar, sankey)

common.header("📊 What did we find?")
src = common.source()
c = common.copy()
VIEWS = ["Hypotheses", "Scorecard", "Charts", "Faithfulness", "Cost & speed", "Linear vs orchestrator", "Stability",
         "Watchdog", "Threshold what-if", "Thesis figures"]
ICONS = {"Hypotheses": "🚦", "Scorecard": "🏆", "Charts": "📈", "Faithfulness": "🧾", "Cost & speed": "⏱",
         "Linear vs orchestrator": "🔀", "Stability": "🎲", "Watchdog": "🛡", "Threshold what-if": "🎚",
         "Thesis figures": "🖼"}
st.session_state.setdefault("results_view", "Hypotheses")
view = st.segmented_control("View", VIEWS, key="results_view", format_func=lambda v: f"{ICONS[v]} {v}",
                            label_visibility="collapsed") or "Hypotheses"

# ---------------------------------------------------------------- hypotheses
if view == "Hypotheses":
    f = data.read_findings(src) if src else None
    if not f:
        st.info("No analysis for this source. Smoke and Final have one; simulations show charts only.")
    else:
        cnt = f.get("counts", {})
        common.kpis([common.kpi(f"{VERDICT[v][1]} {v.title()}", str(cnt.get(v, 0)), c["verdicts"][v], VERDICT[v][0])
                     for v in VERDICT])
        fl = pd.DataFrame(f["findings"])
        k1, k2 = st.columns(2)
        dss = k1.multiselect("Dataset", sorted(fl.dataset.dropna().unique()), default=sorted(fl.dataset.dropna().unique()))
        vs = k2.multiselect("Verdict", list(VERDICT), default=list(VERDICT))
        rqs = sorted(fl.rq.dropna().unique())
        pre = st.session_state.pop("results_rq", None)
        if pre in rqs:
            st.session_state["rq_filter"] = [pre]
        elif not set(st.session_state.get("rq_filter") or []) <= set(rqs) or "rq_filter" not in st.session_state:
            st.session_state["rq_filter"] = rqs
        sel_rq = st.multiselect("Research question", rqs, key="rq_filter")
        fl = fl[fl.dataset.isin(dss) & fl.verdict.isin(vs) & fl.rq.isin(sel_rq)]
        from ui.answers import whisker_html
        for _, h in fl.iterrows():
            col, icon = VERDICT.get(h.verdict, ("#64748B", "•"))
            body = h.detail if common.expert() else c["verdicts"].get(h.verdict, "")
            st.html(f'<div class="card" style="--accent:{col}"><span class="pill">{icon} {h.verdict}</span>'
                    f'<b>{h["id"]}</b> · {h.dataset} · {h.rq}<h4>{h.question}</h4>{body}'
                    f'{whisker_html(h.to_dict())}'
                    f'<div style="opacity:.7;font-size:.82rem">Evidence: {h.get("evidence") or "—"}</div></div>')
            pins.button("hypothesis", f'{h["id"]}|{h.dataset}', {"question": h.question, "verdict": h.verdict,
                                                                 "source": src.label})

# ---------------------------------------------------------------- scorecard
if view == "Scorecard":
    sc = data.read_scorecard(src) if src else pd.DataFrame()
    if not len(sc):
        st.info("No scorecard for this source.")
    else:
        ds = st.radio("Dataset", sorted(sc.dataset.unique()), horizontal=True, key="sc_ds")
        s = sc[sc.dataset == ds].copy()
        dims = ["detection", "robustness", "recovery", "faithfulness", "latency_s"]
        names = {"detection": "Detection", "robustness": "Robustness", "recovery": "Recovery",
                 "faithfulness": "Faithful explanations", "latency_s": "Speed"}
        for d in dims:
            v = s[d].astype(float)
            rng = v.max() - v.min()
            norm = (v - v.min()) / rng if rng else v * 0 + 1
            s[f"{names[d]}_norm"] = (1 - norm if d == "latency_s" else norm).fillna(0)
        st.markdown("**What matters to you?** Move the weights; the ranking updates. "
                    "*(Sensitivity view — the thesis reports the pre-registered composite.)*")
        wc = st.columns(5)
        w = {d: wc[i].slider(names[d], 0, 5, 3 if d != "latency_s" else 1, key=f"w_{d}") for i, d in enumerate(dims)}
        tot = sum(w.values()) or 1
        s["your_score"] = sum(s[f"{names[d]}_norm"] * w[d] for d in dims) / tot * 100
        s = s.sort_values("your_score", ascending=False)
        cards = [common.kpi(f"#{i + 1} {r.design}", f"{r.your_score:.0f}", "your weighted score (0–100)",
                            COLOURS["hardened"] if i == 0 else "#94A3B8") for i, (_, r) in enumerate(s.iterrows())]
        common.kpis(cards)
        a, b = st.columns(2)
        with a:
            common.chart(radar(s, [names[d] for d in dims]), key="radar")
        with b:
            common.chart(pareto(s), key="pareto")
            common.how_to_read("pareto")
        show = ["design"] + dims + (["composite_sensitivity", "pareto_front"] if common.expert() else [])
        st.dataframe(s[show].style.background_gradient(cmap="Greens", subset=dims[:4])
                     .background_gradient(cmap="Greens_r", subset=["latency_s"]).format(precision=3),
                     hide_index=True, width="stretch")

from ui.stats import damage_pairs, detection, diffs, recovery_pairs  # noqa: E402


if view == "Charts":
    df = common.need_cases()
    if df is not None:
        ds = st.radio("Dataset", sorted(df.dataset.unique()), horizontal=True, key="ch_ds")
        metric = st.segmented_control("Score", ["pr_auc", "f1", "recall", "precision"], default="pr_auc",
                                      format_func={"pr_auc": "PR-AUC", "f1": "F1", "recall": "Recall",
                                                   "precision": "Precision"}.get, key="metric") or "pr_auc"
        st.markdown("#### How well does each setup catch fraud?")
        common.chart(bar_metric(detection(src.key, ds, metric, data.signature(src)), metric.upper().replace("_", "-")), key="det")
        pins.button("chart", f"detection|{ds}|{metric}", {"title": f"Detection by setup ({metric})", "dataset": ds,
                                                           "source": src.label})
        common.how_to_read("detection")
        conds = set(df[df.dataset == ds].condition)
        dmg = damage_pairs(conds)
        if dmg:
            st.markdown("#### How much damage does each fault do?")
            common.chart(diff_bars(diffs(src.key, ds, tuple(dmg), data.signature(src)), "", "Change in F1 vs no fault"), key="dmg")
            common.how_to_read("damage")
        rec = recovery_pairs(conds)
        if rec:
            st.markdown("#### How much does the GNN watchdog win back?")
            common.chart(diff_bars(diffs(src.key, ds, tuple(rec), data.signature(src)), "", "Change in F1 vs the same fault, no watchdog"),
                         key="rec")
            common.how_to_read("recovery")
            pick = st.selectbox("Follow the cases through one hardened setup",
                                [r[1] for r in rec], format_func=describe)
            th = data.thresholds(src, df, ds)[pick]["value"]
            sub = df[(df.dataset == ds) & (df.condition == pick)]
            ok = (sub.prob >= th).astype(int) == sub.label
            fz = sub.fault_injected.astype(bool)
            caught = fz & (sub.isolated_agent == sub.fault_agent)
            common.chart(sankey({"faulted": int(fz.sum()), "clean": int((~fz).sum()), "caught": int(caught.sum()),
                                 "caught_ok": int((caught & ok).sum()), "missed_ok": int((fz & ~caught & ok).sum()),
                                 "clean_ok": int((~fz & ok).sum())}), key="sankey")

# ---------------------------------------------------------------- threshold what-if
if view == "Threshold what-if":
    df = common.need_cases()
    if df is not None:
        a, b = st.columns(2)
        ds = a.selectbox("Dataset", sorted(df.dataset.unique()), key="th_ds")
        conds = sorted(cn for cn in df[df.dataset == ds].condition.unique() if not cn.endswith("val"))
        cnd = b.selectbox("Setup", conds, format_func=lambda x: f"{x} · {describe(x)}", key="th_c")
        pre = data.thresholds(src, df, ds)[cnd]
        t = st.slider("Decision threshold", 0.0, 1.0, float(pre["value"]), 0.01)
        sub = df[(df.dataset == ds) & (df.condition == cnd)]
        m, m0 = data.metrics(sub, t), data.metrics(sub, pre["value"])
        common.kpis([common.kpi(k.title(), f"{m[k]:.2f}", f"{m[k] - m0[k]:+.2f} vs pre-registered",
                                COLOURS["clean"]) for k in ("precision", "recall", "f1")]
                    + [common.kpi("Pre-registered threshold", f"{pre['value']:.2f}", pre["source"], "#64748B")])
        l, r = st.columns([1, 1])
        with l:
            common.chart(confusion(m), key="cm")
        with r:
            import plotly.graph_objects as go
            grid = np.linspace(0, 1, 101)
            curves = {k: [data.metrics(sub, g)[k] for g in grid] for k in ("precision", "recall", "f1")}
            fig = go.Figure()
            for k, col in (("precision", COLOURS["orchestrator"]), ("recall", COLOURS["b"]), ("f1", COLOURS["hardened"])):
                fig.add_scatter(x=grid, y=curves[k], name=k.title(), line=dict(color=col, width=3))
            fig.add_vline(x=t, line_color="#14213D", annotation_text="you")
            fig.add_vline(x=pre["value"], line_dash="dot", line_color="#64748B", annotation_text="thesis")
            fig.update_layout(height=300, margin=dict(l=10, r=10, t=20, b=10), legend=dict(orientation="h"))
            common.chart(fig, key="curves")
        common.how_to_read("threshold")
        st.caption("Exploratory. The thesis numbers use the pre-registered threshold, fixed on clean validation cases.")

# ---------------------------------------------------------------- static figures
if view == "Thesis figures":
    figs = sorted((src.analysis / "figures").glob("F*.png"), key=lambda p: (int(p.stem.split("_")[0][1:]), p.stem)) \
        if src and src.analysis and (src.analysis / "figures").exists() else []
    if not figs:
        st.info("No thesis figures for this source yet (they are built by the analysis pipeline).")
    else:
        st.caption("The exact figures the thesis uses (300 dpi PNG; SVG next to them).")
        cols = st.columns(2)
        for i, p in enumerate(figs):
            with cols[i % 2]:
                st.image(str(p), caption=p.stem, width="stretch")
                st.download_button("⬇ PNG", p.read_bytes(), file_name=p.name, key=f"dl_{p.stem}")


# ---------------------------------------------------------------- E3: the missing pictures
from ui import more_charts  # noqa: E402

if view in ("Faithfulness", "Cost & speed", "Linear vs orchestrator", "Stability", "Watchdog"):
    df = common.need_cases()
    if df is not None:
        ds = st.radio("Dataset", sorted(df.dataset.unique()), horizontal=True, key="x_ds")
        d = df[df.dataset == ds]
        th = data.thresholds(src, df, ds)
        if view == "Faithfulness":
            fj = data.stage_json(src, "faithfulness", ds)
            if not fj:
                st.info("No faithfulness scores in this source yet (the judge stage runs near the end).")
            else:
                best = max((c for c in fj if not c.endswith("val")), key=lambda c: fj[c].get("faithfulness_mean") or 0)
                st.markdown(f"**Takeaway:** explanations are most often backed by the facts in *{describe(best)}* "
                            f"({fj[best]['faithfulness_mean']:.0%} of claims). Verdicts: H10 on the Hypotheses view.")
                common.chart(more_charts.faithfulness(fj), key="faith")
                st.caption("A judge model checks each claim in the written explanation against the case facts. "
                           "Validity of the judge against human labels: H11.")
        elif view == "Cost & speed":
            lat = data.stage_json(src, "latency", ds)
            st.markdown("**Takeaway:** protection is not free — each re-run or review adds model calls. "
                        "Bars = calls per case, line = seconds per case measured one case at a time.")
            common.chart(more_charts.cost(lat, d), key="cost")
        elif view == "Linear vs orchestrator":
            sc = {c: data.metrics(d[d.condition == c], th[c]["value"])["f1"] for c in d.condition.unique()
                  if not c.endswith("val")}
            if not any(c.startswith("O2") for c in sc):
                st.info("No orchestrator runs in this source yet.")
            else:
                wins = [x for x in "abcd" if f"O2{x}" in sc and f"C3{x}" in sc and sc[f"O2{x}"] > sc[f"C3{x}"]]
                st.markdown(f"**Takeaway (point estimates):** the orchestrator scores higher than the watchdog under "
                            f"{len(wins)} of 4 faults. Whether the difference is real: H8 on the Hypotheses view.")
                common.chart(more_charts.topology(sc), key="topo")
        elif view == "Stability":
            rows = [{"condition": c, "seed": s_, "value": data.metrics(g, th[c]["value"])["f1"]}
                    for (c, s_), g in d.groupby(["condition", "seed"]) if not c.endswith("val")]
            ps = pd.DataFrame(rows)
            spread = ps.groupby("condition").value.agg(lambda v: v.max() - v.min()).max() if len(ps) else 0
            st.markdown(f"**Takeaway:** across repeats the F1 of any setup moves by at most {spread:.3f}. "
                        "Dots close together = the result does not depend on luck.")
            common.chart(more_charts.stability(ps), key="stab")
        elif view == "Watchdog":
            hc = sorted(c for c in d.condition.unique() if c.startswith("C3"))
            if not hc:
                st.info("No watchdog runs in this source yet.")
            else:
                c3 = st.selectbox("Setup", hc, format_func=describe, key="wd_c")
                sub = d[d.condition == c3]
                inj = sub[sub.fault_injected.astype(bool)]
                clean = sub[~sub.fault_injected.astype(bool)]
                hit = (inj.isolated_agent == inj.fault_agent).mean() if len(inj) else float("nan")
                fa = clean.isolated_agent.notna().mean() if len(clean) else float("nan")
                common.kpis([common.kpi("Found the broken agent", f"{hit:.0%}", f"of {len(inj)} faulted cases", COLOURS["hardened"]),
                             common.kpi("False alarms", f"{fa:.0%}", f"of {len(clean)} clean cases", COLOURS["bad"])])
                common.chart(more_charts.watchdog(sub), key="wd")
                st.caption("Rows = which agent was really broken; columns = which agent the watchdog flagged. "
                           "The diagonal is right. Formal test: H6.")
