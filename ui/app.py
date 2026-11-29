"""Experiment app. Run from the repo root:  streamlit run ui/app.py"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from ui import common  # noqa: E402

st.set_page_config(page_title="Fraud-triage experiment", page_icon="🛡", layout="wide",
                   initial_sidebar_state="auto")

V = Path(__file__).parent / "views"
pages = {
    "Understand": [st.Page(V / "home.py", title="The experiment in 60 s", icon=":material/home:", default=True),
                   st.Page(V / "learn.py", title="Learn the words", icon=":material/menu_book:")],
    "Explore": [st.Page(V / "lab.py", title="Fault lab (simulator)", icon=":material/science:"),
                st.Page(V / "case.py", title="Follow one transaction", icon=":material/search:"),
                st.Page(V / "compare.py", title="Compare A vs B", icon=":material/compare_arrows:")],
    "Results": [st.Page(V / "results.py", title="What did we find?", icon=":material/insights:"),
                st.Page(V / "export.py", title="Export", icon=":material/ios_share:")],
}
nav = st.navigation(pages)
common.sidebar()
nav.run()
