"""Cached, descriptive statistics shared by Results and Defence mode (disk-persisted per data version)."""
from __future__ import annotations

import streamlit as st

from ui import common, data
from ui.charts import FAULT_NAME


def damage_pairs(conds):
    return tuple((base, f"{p}{x}", f"{FAULT_NAME[x]} ({'linear' if p == 'C2' else 'orchestrator'})", x)
                 for p, base in (("C2", "C1"), ("O2", "O1")) for x in "abcd" if base in conds and f"{p}{x}" in conds)


def recovery_pairs(conds):
    return tuple((f"C2{x}", f"C3{x}", f"{FAULT_NAME[x]} + watchdog", "hardened") for x in "abcd"
                 if f"C2{x}" in conds and f"C3{x}" in conds)


@st.cache_data(persist="disk", show_spinner="Computing confidence ranges (once per data version)…")
def diffs(src_key, ds, pairs, sig, metric="f1"):
    from src.eval.bootstrap import paired_bootstrap
    s = next(x for x in data.sources() if x.key == src_key)
    df = common.cases(src_key)
    th = data.thresholds(s, df, ds)
    out = []
    for a, b, label, key in pairs:
        ra = df[(df.dataset == ds) & (df.condition == a)].to_dict("records")
        rb = df[(df.dataset == ds) & (df.condition == b)].to_dict("records")
        if ra and rb:
            r = paired_bootstrap(ra, rb, th[a]["value"], th[b]["value"], metric, n_boot=300)
            out.append({"label": label, "key": key, "est": r["observed_diff"], "lo": r["ci_low"], "hi": r["ci_high"]})
    return out


@st.cache_data(persist="disk", show_spinner="Computing confidence ranges (once per data version)…")
def detection(src_key, ds, metric, sig):
    s = next(x for x in data.sources() if x.key == src_key)
    df = common.cases(src_key)
    th = data.thresholds(s, df, ds)
    rows = []
    for cnd in sorted(df[df.dataset == ds].condition.unique()):
        if cnd.endswith("val"):
            continue
        sub = df[(df.dataset == ds) & (df.condition == cnd)]
        m = data.metrics(sub, th[cnd]["value"])
        lo, hi = data.boot_ci(sub, th[cnd]["value"], metric)
        rows.append({"condition": cnd, "value": m[metric], "lo": lo, "hi": hi})
    return rows


