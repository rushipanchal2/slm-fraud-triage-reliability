"""E9: pin hypotheses, cases and charts as evidence for Chapter 5; export them as a Markdown list.

Pins live in results_ui/pins.json (local, git-ignored). Exported numbers come from findings.json only.
"""
from __future__ import annotations

import datetime as dt
import json
from typing import Dict, List

import streamlit as st

from ui.data import UI_OUT
from ui.sim import guard

FILE = UI_OUT / "pins.json"


def load() -> List[Dict]:
    try:
        return json.loads(FILE.read_text()) if FILE.exists() else []
    except ValueError:
        return []


def _save(pins: List[Dict]) -> None:
    p = guard(FILE)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(pins, indent=2))


def toggle(kind: str, key: str, payload: Dict) -> bool:
    """Pin if absent, unpin if present; returns the new state."""
    pins = load()
    hit = [p for p in pins if p["kind"] == kind and p["key"] == key]
    if hit:
        _save([p for p in pins if p not in hit])
        return False
    pins.append({"kind": kind, "key": key, "at": dt.datetime.now().isoformat(timespec="minutes"), **payload})
    _save(pins)
    return True


def is_pinned(kind: str, key: str) -> bool:
    return any(p["kind"] == kind and p["key"] == key for p in load())


def button(kind: str, key: str, payload: Dict, label: str = "Pin to Ch 5") -> None:
    on = is_pinned(kind, key)
    if st.button(("📌 Pinned" if on else f"📍 {label}"), key=f"pin_{kind}_{key}",
                 help="Collect this as evidence for the results chapter (Export page)", type="tertiary"):
        toggle(kind, key, payload)
        st.rerun()


def markdown(pins: List[Dict], findings: Dict | None) -> str:
    fmap = {f["id"] + "|" + f["dataset"]: f for f in (findings or {}).get("findings", [])}
    out = ["# Chapter 5 evidence list", "",
           f"_Collected in the experiment UI; exported {dt.date.today()}. Numbers quoted from findings.json._", ""]
    if any(p.get("source") != "Final (thesis)" for p in pins):
        out += ["> ⚠ Some pins come from non-final data (smoke / interim / simulation): NOT THESIS RESULTS.", ""]
    for kind, title in (("hypothesis", "Hypotheses"), ("chart", "Figures / charts"), ("case", "Example cases")):
        items = [p for p in pins if p["kind"] == kind]
        if not items:
            continue
        out += [f"## {title}", ""]
        for p in items:
            if kind == "hypothesis":
                f = fmap.get(p["key"], {})
                out.append(f"- **{p['key'].replace('|', ' · ')}** — {f.get('question', p.get('question', ''))} "
                           f"→ **{f.get('verdict', p.get('verdict', '?'))}**. {f.get('detail') or ''} "
                           f"(evidence: {f.get('evidence') or '—'}; source: {p.get('source', '?')})")
            elif kind == "chart":
                out.append(f"- {p.get('title', p['key'])} — dataset {p.get('dataset', '?')}, source {p.get('source', '?')}")
            else:
                out.append(f"- Case `{p.get('case_id')}` · {p.get('condition')} · seed {p.get('seed')} "
                           f"(source {p.get('source', '?')}): {p.get('story', '')}")
        out.append("")
    return "\n".join(out)
