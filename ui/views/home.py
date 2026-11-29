import streamlit as st

from ui import common, data
from ui.charts import COLOURS, VERDICT

common.header("🛡 Can a team of small AIs catch fraud — and survive a broken teammate?",
              "MSc thesis, LJMU · multi-agent small language models · fault injection · GNN hardening")
c = common.copy()

st.markdown(c["story"])

# ---- E2: the answer first, one card per research question (verdicts from findings.json only)
from ui.answers import answers  # noqa: E402

src = common.source()
f = data.read_findings(src) if src else None
st.subheader("What we found")
if not f:
    st.info("No analysed results for this source yet. Pick **Smoke** in the sidebar to see how the answers will "
            "look, or check **Live run** for progress of the real experiment.")
else:
    ans = answers(f)
    cols = st.columns(2)
    for i, a in enumerate(ans):
        with cols[i % 2]:
            lights = "".join(f'<span title="{h["id"]} {h["dataset"]}: {h["verdict"]}" style="background:'
                             f'{VERDICT.get(h["verdict"], ("#94A3B8",))[0]}"></span>' for h in a["hyps"])
            body = "".join(f'<div class="ds">{d}</div><div>{t}</div>' for d, t in a["by_dataset"].items())
            st.html(f'<div class="answer" style="--accent:{COLOURS["clean"] if i % 2 == 0 else COLOURS["orchestrator"]}">'
                    f'<div style="font-size:.8rem;opacity:.7">{a["rq"]}</div><h3>{a["title"]}</h3>{body}'
                    f'<div class="lights" style="margin-top:.5rem">{lights}</div></div>')
            if st.button("Show me the evidence →", key=f"show_{a['rq']}"):
                st.session_state["results_view"] = "Hypotheses"
                st.session_state["results_rq"] = a["rq"]
                st.switch_page("views/results.py")
    cnt = f.get("counts", {})
    st.caption("Coloured dots = the pre-registered hypotheses behind each answer (green supported, red not, grey "
               f"unclear). Totals: {cnt.get('SUPPORTED', 0)} supported · {cnt.get('NOT SUPPORTED', 0)} not supported · "
               f"{cnt.get('INCONCLUSIVE', 0)} inconclusive.")

st.subheader("How it works")

common.pipeline()

step_col = ["#64748B", "#0F766E", "#0369A1", "#7C3AED", COLOURS["c"], COLOURS["hardened"]]
st.html('<div class="kpi-row">' + "".join(f'<div class="card" style="--accent:{k}"><h4>{n}</h4>{t}</div>'
                                         for k, (n, t) in zip(step_col, c["steps"])) + "</div>")

st.subheader("The four ways we break the team")
fc = st.columns(4)
for col, k in zip(fc, "abcd"):
    col.html(f'<div class="card" style="--accent:{COLOURS[k]}"><h4>Fault {k}</h4>{c["faults"][k]}</div>')

st.divider()
st.markdown("**Take the tour:** ① Learn the words → ② Live run → ③ Follow one transaction → "
            "④ Fault lab → ⑤ What did we find? → ⑥ Compare")
