import streamlit as st

from ui import common, data, sim
from ui.charts import COLOURS, FAULT_NAME, bar_metric, describe

common.css()
st.title("🧪 Fault lab — break it yourself")
st.html('<div class="banner">⚠ SIMULATION ON THE MOCK MODEL — NOT THESIS RESULTS</div>')
st.caption("The mock model is a stand-in that follows simple rules. It shows how the machinery works in "
           "seconds, not how good real AI models are. Runs are saved only in results_ui/ on this laptop.")

if data.HOSTED:
    st.info("The fault lab runs the simulator on the laptop version only (it trains a small model on the spot). "
            "Use **Compare A vs B** and **What did we find?** for the results.")
    st.stop()

missing = sim.sandbox_ready("sage")
if missing:
    st.warning(f"Sandbox not ready: missing {missing}.")
    if st.button("🛠 Prepare sandbox (mock data + watchdog, ~1–3 min)"):
        box = st.empty()
        log = []
        for line in sim.prepare_sandbox():
            log.append(line)
            box.code("\n".join(log[-12:]))
        st.cache_data.clear()
        st.rerun()
    st.stop()

presets = sim.load_presets()
if presets:
    p = st.selectbox("Load a saved setup", ["—"] + list(presets))
    if p != "—" and st.button("Load"):
        for k, v in presets[p].items():
            st.session_state[f"lab_{k}"] = v
        st.rerun()

with st.form("lab"):
    mode = st.segmented_control("Mode", ["Single run", "Sweep the fault rate"], default="Single run", key="lab_mode")
    c1, c2, c3 = st.columns(3)
    topo = c1.radio("Team design", list(sim.TOPOLOGIES), index=1, key="lab_topo")
    fault = c2.radio("Fault", list(sim.FAULTS), format_func=sim.FAULTS.get, index=3, key="lab_fault")
    dog = c3.radio("Watchdog", list(sim.WATCHDOGS), format_func=sim.WATCHDOGS.get, index=1, key="lab_dog")
    c4, c5, c6 = st.columns(3)
    rate = c4.slider("Share of cases with the fault", 0, 100, 50, 10, key="lab_rate", format="%d%%",
                     help="Ignored in sweep mode (0 → 100%).")
    n = c5.slider("Cases", 20, 80, 40, 10, key="lab_n", help="The mock test set has 80 cases.")
    nseeds = c6.slider("Repeats (seeds)", 1, 3, 1, key="lab_seeds")
    name = st.text_input("Name this run (optional)", placeholder="e.g. fault c at 50% with GNN")
    go = st.form_submit_button("▶ Run simulation", type="primary", width="stretch")

settings = {"topo": topo, "fault": fault, "dog": dog, "rate": rate, "n": n, "seeds": nseeds, "mode": mode}
with st.popover("💾 Save this setup"):
    pname = st.text_input("Preset name")
    if st.button("Save preset") and pname:
        sim.save_preset(pname, settings)
        st.success("Saved.")


@st.cache_resource
def jobs():
    return {}


problem = sim.validate(sim.TOPOLOGIES[topo], fault, dog)
if mode == "Sweep the fault rate" and fault == "none":
    problem = "Pick a fault to sweep."
if problem:
    st.info(problem)
if go and not problem:
    if dog != "none" and sim.sandbox_ready(dog):
        st.error(f"Missing {sim.sandbox_ready(dog)}; press Prepare sandbox first.")
        st.stop()
    run_dir = sim.new_run(name, settings)
    steps = (sim.sweep_steps(run_dir, sim.TOPOLOGIES[topo], fault, dog) if mode == "Sweep the fault rate"
             else [(run_dir, sim.plan(sim.TOPOLOGIES[topo], fault, dog, rate / 100))])
    jobs()[run_dir.name] = sim.Job(run_dir, steps, n, [11, 22, 33][:nseeds])
    st.session_state["lab_last"] = run_dir.name


@st.fragment(run_every="1s")
def progress():
    job = jobs().get(st.session_state.get("lab_last", ""))
    if not job or job.status != "running":
        if job and st.session_state.get("lab_shown") != job.run_dir.name:
            st.session_state["lab_shown"] = job.run_dir.name
            st.cache_data.clear()
            st.rerun(scope="app")
        return
    a, b = st.columns([5, 1])
    a.progress(job.done / max(job.total, 1), f"Running {job.done}/{job.total} setups… (you can keep using the app)")
    if b.button("■ Cancel", width="stretch"):
        job.cancel()
    st.code("\n".join(job.log[-6:]) or "starting…")


progress()

runs = data.sim_runs()
last = st.session_state.get("lab_last") or (runs[0]["id"] if runs else None)
if last:
    src = next((s for s in data.sources() if s.key == f"sim:{last}"), None)
    df = data.read_cases(src) if src else None
    if df is not None and len(df):
        st.subheader("Result")
        ths = data.thresholds(src, df, "mock")
        rows, f1 = [], {}
        for c in sorted((c for c in df.condition.unique() if not c.endswith("val")),
                        key=lambda c: (c[:2] != "C1" and c[:2] != "O1", c)):
            sub = df[df.condition == c]
            th = ths[c]["value"]
            m = data.metrics(sub, th)
            lo, hi = data.boot_ci(sub, th, "f1", n=200)
            rows.append({"condition": c, "value": m["f1"], "lo": lo, "hi": hi})
            f1[c] = m["f1"]
        base = next((c for c in f1 if c in ("C1", "O1", "C0")), None)
        faulted = next((c for c in f1 if c[:2] in ("C2", "O2")), None)
        hard = next((c for c in f1 if c.startswith("C3")), None)
        cards = [common.kpi("No fault", f"{f1[base]:.2f}", "F1 score of the clean team", COLOURS["clean"])] if base else []
        if faulted:
            dmg = f1[faulted] - f1[base]
            cards.append(common.kpi("With the fault", f"{f1[faulted]:.2f}", f"{dmg:+.2f} vs no fault",
                                    COLOURS[faulted[-1]]))
        if hard:
            rec = f1[hard] - f1[faulted] if faulted else 0
            cards.append(common.kpi("With the watchdog", f"{f1[hard]:.2f}", f"{rec:+.2f} won back", COLOURS["hardened"]))
            caught = df[(df.condition == hard) & df.fault_injected]
            if len(caught):
                share = (caught.isolated_agent == caught.fault_agent).mean()
                cards.append(common.kpi("Watchdog found the broken agent", f"{share:.0%}",
                                        f"of {len(caught)} faulted cases", COLOURS["hardened"]))
        common.kpis(cards)
        if faulted:
            sent = (f"The fault ({FAULT_NAME[faulted[-1]].lower()}) changed the F1 score by "
                    f"{f1[faulted] - f1[base]:+.2f}")
            sent += f"; the watchdog moved it by {f1[hard] - f1[faulted]:+.2f}." if hard else "."
            st.markdown(f"**In one sentence:** {sent} (mock model; threshold {ths[faulted]['value']:.2f}, "
                        f"{ths[faulted]['source']})")
        if len(rows) > 1:
            common.chart(bar_metric(rows, "F1 (0–1, higher is better)"), key="labbar")
        rate_dirs = sorted((data.SIMS / last).glob("rate_*"))
        if rate_dirs:
            import plotly.graph_objects as go_
            from src.analysis.load import load_cases
            pts = []
            for rd in rate_dirs:
                rdf = load_cases(rd, ["mock"])
                for c in rdf.condition.unique():
                    pts.append({"rate": int(rd.name[5:]), "condition": c,
                                "f1": data.metrics(rdf[rdf.condition == c], ths[c]["value"])["f1"]})
            import pandas as pd_
            pt = pd_.DataFrame(pts)
            fig = go_.Figure()
            for c, g in pt.groupby("condition"):
                fig.add_scatter(x=g.rate, y=g.f1, mode="lines+markers", name=describe(c),
                                line=dict(width=4, color=COLOURS["hardened"] if c.startswith("C3") else COLOURS.get(c[-1], "#0EA5E9")))
            base = next((c for c in f1 if c in ("C1", "O1")), None)
            if base:
                fig.add_hline(y=f1[base], line_dash="dot", annotation_text="no fault")
            fig.update_xaxes(title="Share of cases with the fault (%)")
            fig.update_yaxes(title="F1", range=[0, 1.05])
            st.markdown("#### Damage as the fault gets more common")
            common.chart(fig, key="sweep")
        import io
        import zipfile
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            for cfgp in (data.SIMS / last).rglob("configs/*.yaml"):
                z.write(cfgp, cfgp.relative_to(data.SIMS / last))
        st.download_button("⬇ Download the generated configs (YAML)", buf.getvalue(), file_name=f"sim_{last}_configs.zip")

if runs:
    st.subheader("Run history")
    hist = [{"id": r["id"], "name": r.get("name"), "status": r.get("status"),
             "setups": ", ".join(describe(c) for c in r.get("conditions", [])), "created": r.get("created")}
            for r in runs]
    st.dataframe(hist, hide_index=True, width="stretch")
    st.caption("Every run is also a data source in the sidebar, so you can open it in Results, "
               "Follow one transaction and Compare.")
    with st.expander("🗑 Delete a simulation"):
        rid = st.selectbox("Run", [r["id"] for r in runs])
        if st.button("Delete", type="secondary"):
            sim.delete_run(rid)
            st.session_state.pop("lab_last", None)
            st.cache_data.clear()
            st.rerun()
