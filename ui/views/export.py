import datetime as dt
import html

import streamlit as st

from ui import common, data

common.header("📤 Export", "A self-contained snapshot to send to your supervisor, and figures for slides.")
src = common.source()
if not src:
    st.info("No data yet.")
    st.stop()

f = data.read_findings(src)
sc = data.read_scorecard(src)
parts = st.multiselect("Include", ["Hypotheses", "Scorecard", "Figures"], default=["Hypotheses", "Scorecard", "Figures"])
note = st.text_area("Note at the top (optional)")
if st.button("Build snapshot", type="primary"):
    import base64
    from ui.charts import VERDICT
    body = [f"<h1>Fraud-triage experiment — snapshot</h1><p>Source: <b>{html.escape(src.label)}</b> · "
            f"built {dt.datetime.now():%d %b %Y %H:%M}</p>"]
    if src.banner:
        body.append(f'<p style="background:#DC2626;color:#fff;padding:8px 12px;border-radius:8px;font-weight:700">'
                    f"⚠ {html.escape(src.banner)}</p>")
    if note:
        body.append(f"<p>{html.escape(note)}</p>")
    if "Hypotheses" in parts and f:
        body.append("<h2>Hypotheses</h2>")
        for h in f["findings"]:
            col = VERDICT.get(h["verdict"], ("#64748B", ""))[0]
            body.append(f'<div style="border-left:6px solid {col};padding:6px 12px;margin:6px 0">'
                        f'<b>{h["id"]} · {h["verdict"]}</b> — {html.escape(h["question"])}<br>'
                        f'<small>{html.escape(h.get("detail") or "")}</small></div>')
    if "Scorecard" in parts and len(sc):
        body.append("<h2>Scorecard</h2>" + sc.round(3).to_html(index=False, border=0))
    if "Figures" in parts and src.analysis and (src.analysis / "figures").exists():
        body.append("<h2>Figures</h2>")
        for p in sorted((src.analysis / "figures").glob("F*.png")):
            b64 = base64.b64encode(p.read_bytes()).decode()
            body.append(f'<figure><img src="data:image/png;base64,{b64}" style="max-width:100%">'
                        f"<figcaption>{p.stem}</figcaption></figure>")
    page = ('<!doctype html><meta charset="utf-8"><title>Experiment snapshot</title>'
            '<style>body{font-family:Inter,Arial,sans-serif;max-width:960px;margin:24px auto;padding:0 16px;'
            'color:#14213D}table{border-collapse:collapse}td,th{padding:4px 8px;border-bottom:1px solid #ddd}</style>'
            + "".join(body))
    st.download_button("⬇ Download snapshot (HTML, open and print to PDF)", page.encode(),
                       file_name=f"snapshot_{src.key.replace(':', '_')}_{dt.date.today()}.html", mime="text/html")
    st.success("Ready. Open it in a browser and use Print → Save as PDF for a PDF.")

st.divider()
st.subheader("📌 Chapter 5 evidence list")
from ui import pins  # noqa: E402
pl = pins.load()
if not pl:
    st.caption("Nothing pinned yet. Use the 📍 buttons on hypotheses, charts and cases.")
else:
    md = pins.markdown(pl, f)
    st.markdown(md)
    st.download_button("⬇ Download evidence list (Markdown)", md.encode(), file_name="ch5_evidence.md")
    if st.button("Clear all pins"):
        for p in pl:
            pins.toggle(p["kind"], p["key"], {})
        st.rerun()

st.divider()
st.markdown("**Figures for slides:** every interactive chart has a 📷 camera icon (top right on hover) that "
            "saves a high-resolution PNG (3× scale). Thesis figures download from *What did we find? → Thesis figures*.")
