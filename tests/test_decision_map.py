"""Decision map T16/F15 (pre-registered 5 Oct 2026): formula, clean/fault parts, bootstrap call, outputs."""
import numpy as np
import pandas as pd
import pytest

from src.analysis import decision_map as dm


def _rows(cond, n, tpr, fpr, lat, injected=None, ds="ieee"):
    """n positives + n negatives with exact TPR/FPR at threshold 0.5."""
    out = []
    for i in range(n):
        out.append({"case_id": f"p{i}", "label": 1, "prob": .9 if i < round(tpr * n) else .1})
        out.append({"case_id": f"n{i}", "label": 0, "prob": .9 if i < round(fpr * n) else .1})
    for k, r in enumerate(out):
        r.update(dataset=ds, condition=cond, split="test", seed=11, latency_s=lat, in_tok=100, out_tok=20,
                 fault_injected=True if injected is None else injected(k))
    return out


def _cases():
    rows = []
    rows += _rows("C1", 100, .80, .20, 5.0)
    for f in "abcd":
        rows += _rows(f"C2{f}", 100, .50, .30, 5.0)                      # fault hurts the chain
        rows += _rows(f"C3{f}", 100, .75, .20, 6.0, injected=lambda k: (k // 2) % 2 == 0)   # GNN recovers, slower
    thr = {c: .5 for c in ["C1"] + [f"C{x}{f}" for x in "23" for f in "abcd"]}
    return pd.DataFrame(rows), {"ieee": thr}


def test_designs_use_injected_pairs_for_faults_and_non_injected_for_c3_clean():
    cases, thr = _cases()
    d = dm.build_designs(cases, "ieee", thr["ieee"])
    assert set(d) == {"C1", "C3"}                                       # O, S, R, O3 absent -> skipped
    assert len(d["C1"].clean.y) == 200 and len(d["C1"].faults["a"].y) == 200
    assert len(d["C3"].clean.y) == 4 * 100 and len(d["C3"].faults["a"].y) == 100


def test_formula_matches_hand_calculation():
    cases, thr = _cases()
    d = dm.build_designs(cases, "ieee", thr["ieee"])
    ec_c, ec_f, l_c, l_f = dm.components(d["C1"], pi=0.1, rho=20)
    assert ec_c == pytest.approx(0.1 * 0.2 * 20 + 0.9 * 0.2)
    assert ec_f == pytest.approx(0.1 * 0.5 * 20 + 0.9 * 0.3)
    assert dm.total((ec_c, ec_f, l_c, l_f), 0.5, 0.01) == pytest.approx(0.5 * ec_c + 0.5 * ec_f + 0.01 * 5.0)


def test_breakeven_p_and_lambda():
    a, b = (1.0, 3.0, 5.0, 5.0), (1.2, 1.4, 6.0, 6.0)   # B costs more when clean, less under faults, slower
    p = dm.breakeven_p(a, b)                              # 1 + 2p = 1.2 + 0.2p -> p = 1/9
    assert p == pytest.approx(1 / 9)
    assert dm.total(a, p, 0) == pytest.approx(dm.total(b, p, 0))
    assert dm.breakeven_lam(a, b, 0.5) == pytest.approx((2.0 - 1.3) / 1.0)
    assert dm.breakeven_p(a, (5.0, 6.0, 1, 1)) is None    # never crosses in [0, 0.5]


def test_map_winner_flips_with_p_and_latency_and_bootstrap_calls():
    cases, thr = _cases()
    d = dm.build_designs(cases, "ieee", thr["ieee"])
    t = dm.map_dataset(d, "ieee", {"headline": 0.035}, n_boot=200)
    h = t[(t.rho == 20) & (t["lambda"] == 0)].set_index("p")
    assert h.loc[0.5, "winner"] == "C3"                   # faults frequent: the safeguard wins
    lat = t[(t.rho == 5) & (t.p == 0.0) & (t["lambda"] == 0.05)]
    assert lat.winner.iloc[0] == "C1"                     # no faults, latency costly: the plain chain
    assert set(t.call) <= {"winner", "tie"} and t.ci_low.notna().all()


def test_tables_and_figures(tmp_path):
    pytest.importorskip("matplotlib")
    cases, thr = _cases()
    res = dm.compute(cases, thr, ["ieee"], None, n_boot=50)
    T = dm.tables(cases, thr, ["ieee"], res=res)
    assert {"T16", "T16b", "T16c", "T16d", "T16e"} <= set(T)
    assert "planned value" in T["T16"][1] and "`final`-only map" in T["T16"][1]
    assert res["pi"]["ieee"][0] == 0.035
    made = dm.figures(res, tmp_path, "SMOKE")
    assert set(made) == {"F15_ieee", "F15_ieee_rho5", "F15_ieee_rho50"}
    assert (tmp_path / "F15_ieee.png").exists()
    assert dm.tables(cases[cases.condition == "C1"], thr, ["ieee"], n_boot=10) == {}   # one design: no map


def test_harness_names_and_cross_profile_map(tmp_path):
    import json
    from src.analysis.load import COND_RE, thresholds
    assert all(COND_RE.match(c) for c in ("S1val", "S2a", "R1", "R2d", "O3c", "C3a", "O2b", "G1val"))
    tab = tmp_path / "res" / "tables" / "ieee"
    tab.mkdir(parents=True)
    tab.joinpath("thresholds.json").write_text(json.dumps({"star": {"threshold": .4}, "linear_guard": {"threshold": .5}}))
    th = thresholds(tmp_path / "res", "ieee")
    assert th["S2a"] == th["S1val"] == .4 and th["R2c"] == .5 and "C1" not in th
    # final rows exported by the final analysis, read back by the harness analysis
    fin, fthr = _cases()
    out = tmp_path / "thesis_results" / "final" / "analysis"
    assert dm.export_rows(fin, out).exists()
    ftab = tmp_path / "thesis_results" / "final" / "tables" / "ieee"
    ftab.mkdir(parents=True)
    ftab.joinpath("thresholds.json").write_text(json.dumps({"linear": {"threshold": .5}}))
    rows = []
    rows += _rows("R1", 100, .80, .15, 5.5)
    for f in "abcd":
        rows += _rows(f"R2{f}", 100, .70, .20, 5.5)
    harness = pd.DataFrame(rows)
    merged, thr = dm.with_final(harness, {"ieee": th}, ["ieee"], tmp_path)
    assert {"C1", "C3a", "R1", "R2a"} <= set(merged.condition) and thr["ieee"]["C1"] == .5 and thr["ieee"]["R1"] == .5
    assert set(dm.build_designs(merged, "ieee", thr["ieee"])) == {"C1", "C3", "R"}
