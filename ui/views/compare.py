import streamlit as st

from ui import common, data
from ui.charts import COLOURS, colour, describe, diff_bars

common.css()
st.title("⚖ Compare A vs B")
st.caption("Pick any two setups (from any source with matching cases). The app pairs the same cases and "
           "estimates the difference with a 95% range.")
srcs = data.sources()
if not srcs:
    st.info("No data yet.")
    st.stop()


def picker(col, tag, default_cond):
    with col:
        st.markdown(f"### {tag}")
        sk = st.selectbox("Source", [s.key for s in srcs], key=f"{tag}_src",
                          format_func=lambda k: next(s.label for s in srcs if s.key == k))
        s = next(x for x in srcs if x.key == sk)
        df = common.cases(sk)
        if not len(df):
            st.warning("No per-case rows in this source.")
            return None
        ds = st.selectbox("Dataset", sorted(df.dataset.unique()), key=f"{tag}_ds")
        conds = sorted(df[df.dataset == ds].condition.unique())
        cnd = st.selectbox("Setup", conds, key=f"{tag}_c", format_func=lambda x: f"{x} · {describe(x)}",
                           index=conds.index(default_cond) if default_cond in conds else 0)
        if s.banner:
            st.caption(f"⚠ {s.banner}")
        return s, df, ds, cnd


a, b = st.columns(2)
A, B = picker(a, "A", "C1"), picker(b, "B", "C2c")
if not (A and B):
    st.stop()
metric = st.segmented_control("Score", ["f1", "pr_auc", "recall", "precision"], default="f1",
                              format_func={"pr_auc": "PR-AUC", "f1": "F1", "recall": "Recall",
                                           "precision": "Precision"}.get) or "f1"
(sa, da, dsa, ca), (sb, db, dsb, cb) = A, B
ta, tb = data.thresholds(sa, da, dsa)[ca]["value"], data.thresholds(sb, db, dsb)[cb]["value"]
ra = da[(da.dataset == dsa) & (da.condition == ca)].to_dict("records")
rb = db[(db.dataset == dsb) & (db.condition == cb)].to_dict("records")


@st.cache_data(ttl=600, show_spinner="Bootstrapping…")
def boot(ka, kb, metric):
    from src.eval.bootstrap import paired_bootstrap
    return paired_bootstrap(ra, rb, ta, tb, metric, n_boot=1000)


try:
    r = boot((sa.key, dsa, ca), (sb.key, dsb, cb), metric)
except ValueError:
    st.error("These two setups share no cases, so they can't be compared fairly. Pick the same dataset / case set.")
    st.stop()
ma, mb = data.metrics(da[(da.dataset == dsa) & (da.condition == ca)], ta), data.metrics(
    db[(db.dataset == dsb) & (db.condition == cb)], tb)
common.kpis([common.kpi(f"A · {ca}", f"{ma[metric]:.3f}", describe(ca), colour(ca)),
             common.kpi(f"B · {cb}", f"{mb[metric]:.3f}", describe(cb), colour(cb)),
             common.kpi("B − A", f"{r['observed_diff']:+.3f}",
                        f"95% range {r['ci_low']:+.3f} to {r['ci_high']:+.3f}", COLOURS["orchestrator"])])
if r["ci_low"] > 0:
    verdict = "**B is better**, and the range stays above zero: we're 95% sure it isn't luck."
elif r["ci_high"] < 0:
    verdict = "**A is better**, and the range stays below zero: we're 95% sure it isn't luck."
else:
    verdict = "**We can't tell them apart**: the range crosses zero."
st.markdown(f"### {verdict}")
common.chart(diff_bars([{"label": f"{cb} − {ca}", "key": "c" if cb[:2] in ("C2", "O2") else "hardened",
                         "est": r["observed_diff"], "lo": r["ci_low"], "hi": r["ci_high"]}],
                       "", f"Difference in {metric.upper()}"), key="cmp")
if common.expert():
    st.json(r)
    st.caption("Paired cluster bootstrap (src/eval/bootstrap.py), 1,000 resamples, clustered by case. "
               "Exploratory: the thesis uses the pre-registered comparisons on the Results page.")
