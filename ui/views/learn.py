import streamlit as st

from ui import common
from ui.charts import COLOURS, ICON

common.header("📖 Learn the words", "Every term the app uses, in one sentence.")
c = common.copy()
q = st.text_input("Search", placeholder="e.g. PR-AUC, GNN, seed…")
for word, text in c["glossary"].items():
    if q and q.lower() not in (word + text).lower():
        continue
    st.html(f'<div class="card" style="--accent:#14B8A6"><h4>{word}</h4>{text}</div>')

st.subheader("Colour key (same on every page)")
key = [("clean", "No fault"), ("a", "Fault a · bad prompt"), ("b", "Fault b · lost message"),
       ("c", "Fault c · corrupted score"), ("d", "Fault d · skipped step"), ("hardened", "With GNN watchdog"),
       ("orchestrator", "Orchestrator"), ("single", "Single model")]
st.html('<div class="kpi-row">' + "".join(
    f'<div class="card" style="--accent:{COLOURS[k]}"><span class="pill">{ICON[k]}</span>{label}</div>'
    for k, label in key) + "</div>")

st.subheader("Condition codes")
st.markdown("""
| Code | Meaning |
|---|---|
| C0 | single model |
| C1 | linear team, no fault |
| C2a–d | linear team with fault a–d (half of the cases) |
| C3a–d | as C2, plus the GNN watchdog |
| O1 / O2a–d | orchestrator team, without / with a fault |
| G0 / G1 | the same with Gemma 3 4B (robustness check) |
| …val | the same on validation cases (used to fix thresholds) |
""")
