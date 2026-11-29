import html

import streamlit as st

from ui import common, data
from ui.charts import COLOURS, FAULT_NAME, colour, describe

common.header("🔍 Follow one transaction", "Replay exactly what each agent said. Recorded rows only; no model is called.")
src = common.source()
df = common.need_cases()
if df is None:
    st.stop()
if not src.results:
    st.info("This source only has summaries. Turn-by-turn logs need the raw rows (Smoke, a simulation, or "
            "Final with the raw rows in `results_final/`).")
    st.stop()

ds = st.selectbox("Dataset", sorted(df.dataset.unique()))
d = df[df.dataset == ds]
conds = sorted(c for c in d.condition.unique() if not c.endswith("val"))
c1, c2 = st.columns([2, 1])
cond = c1.selectbox("Setup", conds, index=next((i for i, c in enumerate(conds) if c.startswith("C3")), 0),
                    format_func=lambda c: f"{c} · {describe(c)}")
pick = c2.radio("Which case?", ["Fault fooled it", "Watchdog caught it", "Any fraud", "Any"], horizontal=False)
th = data.thresholds(src, df, ds)[cond]["value"]
sub = d[d.condition == cond].copy()
sub["correct"] = (sub.prob >= th).astype(int) == sub.label
if pick == "Fault fooled it":
    cand = sub[sub.fault_injected & ~sub.correct]
elif pick == "Watchdog caught it":
    cand = sub[sub.fault_injected & (sub.isolated_agent == sub.fault_agent)]
elif pick == "Any fraud":
    cand = sub[sub.label == 1]
else:
    cand = sub
if not len(cand):
    st.warning("No case of that kind in this setup — try another choice.")
    cand = sub
ids = sorted(cand.case_id.unique())
if st.button("🎲 Random case"):
    import random
    st.session_state["case_id"] = random.choice(ids)
cid = st.selectbox("Case", ids, index=ids.index(st.session_state["case_id"]) if st.session_state.get("case_id") in ids else 0)


@st.cache_data(ttl=300)
def rows_for(src_key, ds, cond, graph=False):
    s = next(x for x in data.sources() if x.key == src_key)
    return data.case_rows(s, ds, cond, keep_graph=graph)


rows = [r for r in rows_for(src.key, ds, cond, True) if r["case_id"] == cid]
if not rows:
    st.stop()
seeds = sorted({r["seed"] for r in rows})
seed = st.select_slider("Repeat (seed)", seeds) if len(seeds) > 1 else seeds[0]
r = next(x for x in rows if x["seed"] == seed)

truth = "FRAUD" if r["label"] == 1 else "legitimate"
called = "FRAUD" if r["prob"] >= th else "legitimate"
ok = called.lower() == truth.lower()
common.kpis([
    common.kpi("Truth", truth, f"case {cid}", COLOURS["bad"] if r["label"] else COLOURS["ok"]),
    common.kpi("System said", called, f"score {r['prob']:.2f} vs threshold {th:.2f}", colour(cond)),
    common.kpi("Result", "✅ right" if ok else "❌ wrong", f"{r.get('n_calls', 0)} model calls",
               COLOURS["ok"] if ok else COLOURS["bad"]),
    common.kpi("Fault", FAULT_NAME.get(r.get("fault_class") or "none", "—") if r.get("fault_injected") else "none",
               f"on {r.get('fault_agent')}" if r.get("fault_injected") else "this case ran clean",
               COLOURS.get(r.get("fault_class") or "clean", COLOURS["clean"])),
])
from ui import case_tools  # noqa: E402

THS = data.thresholds(src, df, ds)
REF = {"C3": "C2", "C2": "C1", "O2": "O1"}       # what to compare against: hardened vs faulted, faulted vs clean
ref = (REF[cond[:2]] + (cond[2:] if cond[:2] == "C3" else "")) if cond[:2] in REF else None
ref_row = None
if ref and ref in conds:
    ref_row = next((x for x in rows_for(src.key, ds, ref) if x["case_id"] == cid and x["seed"] == seed), None)
_story = case_tools.story(r, th, ref_row, THS[ref]["value"] if ref_row else None,
                          f"Same case in *{describe(ref)}*" if ref else "")
st.info(_story)
from ui import pins  # noqa: E402
pins.button("case", f"{src.key}|{ds}|{cond}|{cid}|{seed}", {"case_id": cid, "condition": cond, "seed": seed,
                                                            "story": _story.replace("**", ""), "source": src.label})

st.subheader("The conversation")
turns = r.get("turns") or []
step = st.slider("Step through the turns", 1, max(len(turns), 1), len(turns)) if len(turns) > 1 else len(turns)
role_col = {"detector": "#0F766E", "risk": "#0369A1", "justifier": "#7C3AED", "orchestrator": COLOURS["orchestrator"]}
for t in turns[:step]:
    faulty = bool(t.get("fault_label"))
    who = t["agent"].title() + (" — re-run after the flag 🛡" if t.get("rerun") else "")
    badge = " ⚡ fault here" if faulty else ""
    with st.expander(f"{'⚡' if faulty else '💬'} {who}{badge}", expanded=True):
        if common.expert():
            st.caption("Input")
            st.code(t.get("input_text", "")[-1500:], language=None, wrap_lines=True)
        st.html(f'<div class="bubble {"fault" if faulty else ""}" style="--accent:{role_col.get(t["agent"], "#64748B")}">'
                f'<div class="who">{html.escape(who)}</div>{html.escape(t.get("output_text", ""))}</div>')
if r.get("isolated_agent") or r.get("reinvoked_agent"):
    st.success(f"🛡 Flagged agent: **{r.get('isolated_agent') or r.get('reinvoked_agent')}** "
               f"(fault was on **{r.get('fault_agent') or 'none'}**)")
st.markdown(f"**Final explanation:** {r.get('rationale', '')}")

st.subheader("What changed — side by side")
fam = cond[2:] if cond[:2] in ("C2", "C3", "O2") else ""
chain = ([("C1", "No fault"), (f"C2{fam}", "With the fault"), (f"C3{fam}", "With the watchdog")] if cond[:1] == "C" and fam
         else [("O1", "No fault"), (f"O2{fam}", "With the fault")] if cond[:1] == "O" and fam else [])
chain = [(c, n) for c, n in chain if c in conds]
if len(chain) >= 2:
    rows_chain = []
    for c, n in chain:
        rr = r if c == cond else next((x for x in rows_for(src.key, ds, c) if x["case_id"] == cid and x["seed"] == seed), None)
        rows_chain.append((c, n, rr))
    agents = [a for a in ("detector", "risk", "justifier", "orchestrator")
              if any(a in case_tools.first_turns(rr) for _, _, rr in rows_chain if rr)]
    st.caption("Each column is the same case and seed under a different setup. "
               "Struck-through red = gone compared with the column to the left; green = new.")
    cols = st.columns(len(rows_chain))
    for i, (c, n, rr) in enumerate(rows_chain):
        with cols[i]:
            st.markdown(f"**{n}** · `{c}`")
            if not rr:
                st.caption("not run for this case")
                continue
            ft = case_tools.first_turns(rr)
            prev = case_tools.first_turns(rows_chain[i - 1][2]) if i and rows_chain[i - 1][2] else {}
            for a in agents:
                t = ft.get(a)
                if not t:
                    st.html(f'<div class="bubble fault" style="--accent:#DC2626"><div class="who">{a.title()}</div>'
                            "— step skipped —</div>")
                    continue
                body = case_tools.diff_html(prev[a]["output_text"], t["output_text"]) if a in prev else html.escape(t["output_text"])
                st.html(f'<div class="bubble {"fault" if t.get("fault_label") else ""}" '
                        f'style="--accent:{role_col.get(a, "#64748B")}"><div class="who">{a.title()}</div>{body}</div>')
            ok_c = (rr["prob"] >= THS[c]["value"]) == bool(rr["label"])
            st.markdown(f"Verdict: **{'right ✅' if ok_c else 'wrong ❌'}** (score {rr['prob']:.2f})")
else:
    st.caption("Pick a faulted setup (C2x, C3x or O2x) to compare it with the clean run of the same case.")

fig = case_tools.graph_figure(r)
if fig is not None:
    st.subheader("What the watchdog sees")
    st.caption("Each dot is one message; arrows show who passed what to whom. Red ring = where the fault was "
               "injected; green ring = the agent the watchdog flagged; ◆ = a re-run.")
    common.chart(fig, key="graph")

st.subheader("Same case, other setups")
same = d[(d.case_id == cid) & (d.seed == seed) & ~d.condition.str.endswith("val")]
if len(same) > 1:
    show = same[["condition", "prob", "fault_injected"]].copy()
    show["setup"] = show.condition.map(describe)
    show["verdict"] = [("✅" if ((p >= data.thresholds(src, df, ds)[c]["value"]) == bool(r["label"])) else "❌")
                       for c, p in zip(show.condition, show.prob)]
    st.dataframe(show[["condition", "setup", "prob", "fault_injected", "verdict"]], hide_index=True,
                 width="stretch")
