"""Shared page pieces: sidebar (source switch, plain/expert), banner, cards, glossary."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st
import yaml

from ui import data
from ui.charts import CONFIG

HERE = Path(__file__).parent


@lru_cache(maxsize=1)
def copy() -> dict:
    return yaml.safe_load((HERE / "copy" / "explain.yaml").read_text())


def css() -> None:
    st.html(f"<style>{(HERE / 'theme.css').read_text()}</style>")


def sidebar() -> None:
    srcs = data.sources()
    with st.sidebar:
        if not srcs:
            st.warning("No results yet. Open **Fault lab** → *Prepare sandbox* to create mock data.")
            st.session_state["source"] = None
        else:
            keys = [s.key for s in srcs]
            if st.session_state.get("source_key") not in keys:
                st.session_state["source_key"] = keys[0]
            cur = next(s for s in srcs if s.key == st.session_state["source_key"])
            col = "#16A34A" if cur.kind == "final" else "#DC2626"
            st.html(f'<div class="srcpill" style="--accent:{col}">Showing: <b>{cur.label}</b></div>')
            with st.popover("Change data source", width="stretch"):
                st.radio("Show results from", keys, key="source_key",
                         format_func=lambda k: next(s.label for s in srcs if s.key == k))
            st.session_state["source"] = next(s for s in srcs if s.key == st.session_state["source_key"])
        st.toggle("Expert mode (statistics)", key="expert",
                  help="Off: plain sentences. On: estimates, confidence intervals, p-values, condition codes.")
        st.caption("Only the **Final** source is thesis evidence. Everything else carries a red banner.")


def source() -> Optional[data.Source]:
    return st.session_state.get("source")


def expert() -> bool:
    return bool(st.session_state.get("expert"))


def banner(src: Optional[data.Source] = None) -> None:
    src = src or source()
    if src and src.banner:
        st.html(f'<div class="banner">⚠ {src.banner}</div>')


def header(title: str, subtitle: str = "") -> None:
    css()
    st.title(title)
    if subtitle:
        st.caption(subtitle)
    banner()


def kpi(label: str, value: str, sub: str = "", colour: str = "#14B8A6") -> str:
    return (f'<div class="kpi" style="--accent:{colour}"><div class="kpi-label">{label}</div>'
            f'<div class="kpi-value">{value}</div><div class="kpi-sub">{sub}</div></div>')


def kpis(cards) -> None:
    st.html('<div class="kpi-row">' + "".join(cards) + "</div>")


def chart(fig, key: Optional[str] = None) -> None:
    st.plotly_chart(fig, config=CONFIG, width="stretch", theme="streamlit", key=key)


def how_to_read(key: str) -> None:
    with st.expander("💡 How to read this"):
        st.write(copy()["how_to_read"][key])


def term(word: str) -> str:
    """Inline glossary term with a hover definition."""
    d = copy()["glossary"].get(word, "")
    return f'<abbr class="term" title="{d}">{word}</abbr>'


@st.cache_data(ttl=60, show_spinner="Loading results…")
def cases(src_key: str) -> pd.DataFrame:
    src = next((s for s in data.sources() if s.key == src_key), None)
    return data.read_cases(src) if src else pd.DataFrame()


def need_cases() -> Optional[pd.DataFrame]:
    src = source()
    if not src:
        st.info("No data yet. Go to **Fault lab** and press *Prepare sandbox*, or wait for the first results.")
        return None
    df = cases(src.key)
    if not len(df):
        st.info("This source has no per-case rows in the public repository (dataset terms). Pick a fault-lab run under "
                "**Change data source** to replay cases.")
        return None
    return df


def pipeline(height: int = 240):
    """Animated pipeline: a transaction travels; a fault sparks on Risk; the watchdog flags it."""
    from ui.charts import COLOURS
    # animated pipeline: a transaction travels; a fault sparks on Risk; the watchdog flags it
    boxes = [("Transaction", 20, "#64748B"), ("Detector", 220, "#0F766E"), ("Risk", 420, "#0F766E"),
             ("Justifier", 620, "#0F766E"), ("Verdict", 820, "#14213D")]
    svg = ['<div class="pipe"><svg viewBox="0 0 980 230" role="img" '
           'aria-label="A transaction passes Detector, Risk and Justifier; a fault hits Risk; the watchdog flags it">']
    for i, (name, x, col) in enumerate(boxes):
        svg.append(f'<rect x="{x}" y="70" width="140" height="64" rx="14" fill="{col}" opacity="0.92"/>'
                   f'<text x="{x + 70}" y="108" text-anchor="middle" fill="#fff" font-size="18" '
                   f'font-weight="700" font-family="Inter,Arial">{name}</text>')
        if i < len(boxes) - 1:
            svg.append(f'<line x1="{x + 140}" y1="102" x2="{x + 200}" y2="102" stroke="#94A3B8" '
                       f'stroke-width="3" marker-end="url(#arr)"/>')
    svg.append('<defs><marker id="arr" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto">'
               '<path d="M0,0 L0,6 L9,3 z" fill="#94A3B8"/></marker></defs>')
    svg.append(f'<circle class="packet" cx="90" cy="102" r="11" fill="{COLOURS["clean"]}" stroke="#fff" stroke-width="3"/>')
    svg.append(f'<g class="spark"><polygon points="490,20 470,58 488,58 476,92 512,46 494,46 506,20" '
               f'fill="{COLOURS["c"]}"/><text x="530" y="45" font-size="15" fill="{COLOURS["c"]}" '
               'font-weight="700" font-family="Inter,Arial">fault injected</text></g>')
    svg.append(f'<g class="flag"><rect x="380" y="160" width="220" height="44" rx="22" fill="{COLOURS["hardened"]}"/>'
               '<text x="490" y="188" text-anchor="middle" fill="#fff" font-size="15" font-weight="700" '
               'font-family="Inter,Arial">🛡 watchdog: redo Risk</text>'
               f'<line x1="490" y1="160" x2="490" y2="138" stroke="{COLOURS["hardened"]}" stroke-width="3"/></g>')
    svg.append("</svg></div>")
    anim = (HERE / "theme.css").read_text()
    anim = anim[anim.index("/* pipeline animation */"):]
    return st.iframe(f"<style>body{{margin:0;background:transparent}}{anim}</style>" + "".join(svg), height=height)  # st.html strips SVG
