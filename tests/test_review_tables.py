"""Supervisor-review analyses (pre-registered 4 Oct): LightGBM same-case baseline (T10), scale-confusion
audit (T11), judge overhead (T12), blind κ protocol. Synthetic data with KNOWN answers."""
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ T10 LightGBM same cases
def _llm(cond, n=80, sep=0.05, seeds=(11, 22), ds="syn"):
    rng = np.random.default_rng(len(cond))
    return [{"case_id": f"c{i}", "dataset": ds, "condition": cond, "seed": s, "label": i % 2,
             "prob": float(np.clip(0.5 + sep * (2 * (i % 2) - 1) + rng.normal(0, .15), 0, 1))}
            for s in seeds for i in range(n)]


def _base(n=80, sep=0.4, ds="syn"):
    rng = np.random.default_rng(1)
    rows = []
    for split, pref in (("test", "c"), ("val", "v")):
        for i in range(n):
            y = i % 2
            rows.append({"case_id": f"{pref}{i}", "dataset": ds, "split": split, "label": y, "variant": "all",
                         "prob": float(np.clip(0.5 + sep * (2 * y - 1) + rng.normal(0, .1), 0, 1))})
    return pd.DataFrame(rows)


def test_baseline_compare_finds_a_stronger_lightgbm_and_reports_the_matrix_subset():
    from src.analysis.baseline import compare
    cases = pd.DataFrame(_llm("C0") + _llm("C1") + [r for r in _llm("C2a") if int(r["case_id"][1:]) < 40])
    perf, deltas = compare(cases, _base(), {"syn": {"C0": 0.5, "C1": 0.5}}, ["syn"], n_boot=200)
    assert set(perf.cases) == {"clean (all test cases)", "fault matrix subset"}
    assert perf[perf.cases == "fault matrix subset"].n.iloc[0] == 40
    pr = deltas[(deltas.vs == "C1") & (deltas.metric == "pr_auc")].iloc[0]
    assert pr["Δ (LightGBM − LLM)"] > 0 and pr["ci_low"] > 0 and pr["n_cases"] == 80
    assert set(deltas.vs) == {"C0", "C1"}                 # O1 absent -> skipped, not an error


def test_baseline_tables_empty_until_the_csv_exists(tmp_path):
    from src.analysis.baseline import tables
    assert tables(pd.DataFrame(_llm("C1")), tmp_path / "missing.csv", {}, ["syn"]) == {}
    assert tables(pd.DataFrame(_llm("C1")), tmp_path, {}, ["syn"]) == {}          # empty folder


def test_baseline_load_concatenates_one_file_per_dataset(tmp_path):
    from src.analysis.baseline import load
    _base(ds="a").to_csv(tmp_path / "lgbm_same_cases_a.csv", index=False)
    _base(ds="b").to_csv(tmp_path / "lgbm_same_cases_b.csv", index=False)
    assert set(load(tmp_path).dataset) == {"a", "b"}


def test_baseline_script_scores_exact_case_ids_and_excludes_val_cases(tmp_path, monkeypatch):
    pytest.importorskip("lightgbm")
    from scripts import baseline_same_cases as b
    monkeypatch.setattr(b, "N_JOBS", 1)                  # macOS: multithreaded LightGBM is very slow
    rng = np.random.default_rng(0)
    n = 1200
    df = pd.DataFrame({"txId": np.arange(n), "time_step": np.where(np.arange(n) < 800, 10, 40),
                       "label": rng.integers(0, 2, n)})
    for k in range(1, 4):
        df[f"local_{k}"] = df.label * 1.5 + rng.normal(0, 1, n)
    df["split"] = np.where(df.time_step <= 34, "train_val", "test")
    interim = tmp_path / "interim"; interim.mkdir()
    df.to_parquet(interim / "elliptic_clean.parquet", index=False)
    (interim / "elliptic_top_features.json").write_text(json.dumps({"features": ["local_1", "local_2"]}))
    cases = {"clean": [{"case_id": f"elliptic_te_{i:04d}", "label": int(df.label[i]), "meta": {"source_id": int(i)}}
                       for i in range(800, 900)],
             "val": [{"case_id": f"elliptic_va_{i:04d}", "label": int(df.label[i]), "meta": {"source_id": int(i)}}
                     for i in range(0, 60)]}
    rows, meta = b.score_dataset("elliptic", interim, cases)
    out = pd.DataFrame(rows)
    assert len(out) == 2 * 160 and set(out.variant) == {"all", "topk"}
    assert set(out[out.split == "test"].case_id) == {c["case_id"] for c in cases["clean"]}
    assert meta["variants"]["topk"]["n_features"] == 2
    bad = [dict(c, label=1 - c["label"]) for c in cases["val"]]          # a wrong join must fail loudly
    with pytest.raises(SystemExit):
        b.score_dataset("elliptic", interim, {"clean": cases["clean"], "val": bad})


# ------------------------------------------------------------------ T11 scale audit
def _turn(agent, text, fault=0):
    return {"agent": agent, "output_text": text, "fault_label": fault}


def _write(results, cond, rows, ds="syn"):
    d = results / cond / ds; d.mkdir(parents=True, exist_ok=True)
    (d / "seed11.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def _case(i, fs, rs, prob, fault=False, corrupted=None):
    turns = [_turn("detector", f"fraud_signal: {fs}; key_features: []"),
             _turn("risk", f"risk_score: {rs}; action: review")]
    if corrupted is not None:
        turns[1] = _turn("risk", f"risk_score: {corrupted}; action: block", 1)
        turns.append(_turn("risk", f"risk_score: {rs}; action: review"))      # a later GNN re-run
    turns.append(_turn("justifier", f"label: fraud; prob: {prob}; rationale: x"))
    return {"case_id": f"c{i}", "label": i % 2, "prob": prob, "fault_injected": fault, "turns": turns}


def test_scale_audit_passes_consistent_scores_and_uses_the_injected_turn(tmp_path):
    from src.analysis.scale_audit import audit, collect
    rng = np.random.default_rng(0)
    rows = []
    for i in range(100):
        fs = round(float(rng.uniform(0, 1)), 3)
        rows.append(_case(i, fs, round(min(1, fs + .05), 3), round(min(1, fs + .02), 3)))
    _write(tmp_path, "C1", rows)
    _write(tmp_path, "C2c", [_case(i, .2, .2, .3, True, corrupted=.8) for i in range(20)])
    t = audit(collect(tmp_path, ["syn"]))
    assert t["pass"].all(), t
    assert t[t.check == "S4 fault (c) range"].n.iloc[0] == 20


def test_scale_audit_flags_0_100_leak_and_collapse(tmp_path):
    from src.analysis.scale_audit import audit, collect
    rows = [_case(i, 0.8, 0.008, 0.01) for i in range(30)]          # risk read 0.8 as "0.8 of 100"
    rows += [_case(100, 0.4, 73, 0.6)]                               # unconverted 0-100 value
    _write(tmp_path, "C1", rows)
    t = audit(collect(tmp_path, ["syn"])).set_index(["check", "pair"])
    assert not t.loc[("S1 scores in [0,1]", "all agents"), "pass"]
    assert t.loc[("S2 collapse rate", "detector→risk"), "value"] == 1.0
    assert not t.loc[("S2 collapse rate", "detector→risk"), "pass"]


# ------------------------------------------------------------------ T12 judge overhead
def test_judge_cost_counts_calls_exactly(tmp_path):
    from src.analysis.judge_cost import estimate
    d = tmp_path / "faithfulness" / "syn"; d.mkdir(parents=True)
    per = [{"case_id": "c0", "n_claims": 3, "empty": False}, {"case_id": "c1", "n_claims": 0, "empty": False},
           {"case_id": "c2", "n_claims": 0, "empty": True}]
    (d / "C1.json").write_text(json.dumps({"condition": "C1", "seed_file": "seed11.jsonl", "per_case": per}))
    _write(tmp_path, "C1", [{"case_id": "c0", "rationale": "a" * 40}, {"case_id": "c1", "rationale": "b"}])
    (tmp_path / "pipeline_state_syn.json").write_text(json.dumps(
        {"clean:syn": {"minutes": 90}, "faithfulness:syn": {"minutes": 10}}))
    df, meta = estimate(tmp_path, ["syn"], count=len)
    r = df.iloc[0]
    assert r["judge calls"] == (3 + 2) + (0 + 2)          # empty rationale -> no judge calls
    assert r["rationales"] == 3
    assert meta["stage_minutes"]["syn"]["share"] == pytest.approx(0.1)


# ------------------------------------------------------------------ blind kappa protocol
def _sheet(path, n=6):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, ["item_id", "condition", "case_id", "case_text", "rationale", "human_faithful"])
        w.writeheader()
        for i in range(n):
            w.writerow({"item_id": f"C2a|c{i}", "condition": "C2a", "case_id": f"c{i}",
                        "case_text": f"case {i}", "rationale": f"r {i}", "human_faithful": ""})


def test_kappa_protocol_is_blind_and_detects_tampering(tmp_path):
    from scripts import kappa_protocol as k
    sheet, out = tmp_path / "human_sheet.csv", tmp_path / "kappa"
    _sheet(sheet)
    k.prepare(sheet, out)
    blind = list(csv.DictReader((out / "blind_sheet.csv").open()))
    assert list(blind[0]) == k.BLIND_COLS                       # no condition, case id or judge score
    with pytest.raises(SystemExit):                              # unlabelled -> refuse
        k.merge(sheet, out)
    for r in blind:
        r["human_faithful"] = "1" if r["item_no"] in ("1", "2") else "0"
    k._write(out / "blind_sheet.csv", blind, k.BLIND_COLS)
    rec = k.merge(sheet, out)
    assert rec["n_faithful"] == 2
    labelled = list(csv.DictReader(sheet.open()))
    key = {r["item_no"]: r["item_id"] for r in csv.DictReader((out / "key.csv").open())}
    assert {r["item_id"] for r in labelled if r["human_faithful"] == "1"} == {key["1"], key["2"]}
    blind[0]["rationale"] = "edited"                            # text changed after prepare
    k._write(out / "blind_sheet.csv", blind, k.BLIND_COLS)
    with pytest.raises(SystemExit):
        k.merge(sheet, out)
    with pytest.raises(SystemExit):                              # never overwrite a prepared sheet
        k.prepare(sheet, out)


# ------------------------------------------------------------------ T13 RQ1 vs C0
def test_rq1_table_reports_loss_vs_single_slm_baseline(tmp_path):
    from src.analysis.rq1 import tables
    d = tmp_path / "tables" / "syn"; d.mkdir(parents=True)
    pd.DataFrame([{"fault_class": "c", "n_matrix_cases": 200, "pr_auc_c0": .8, "pr_auc_faulted": .6,
                   "f1_c0": .7, "f1_faulted": .5, "precision_c0": .7, "precision_faulted": .6,
                   "recall_c0": .7, "recall_faulted": .4, "degradation_pr_auc_vs_c0": .2,
                   "degradation_pr_auc_vs_c0_ci_low": .1, "degradation_pr_auc_vs_c0_ci_high": .3,
                   "degradation_f1_vs_c0": .2, "degradation_f1_vs_c0_ci_low": .05,
                   "degradation_f1_vs_c0_ci_high": .35, "degradation_f1_vs_c1": .1,
                   "degradation_f1_vs_c1_ci_low": -.02, "degradation_f1_vs_c1_ci_high": .2,
                   "degradation_faithfulness_vs_c0": .15}]).to_csv(d / "fault_to_impact.csv", index=False)
    t = tables(tmp_path, ["syn", "absent"])["T13"][0].iloc[0]
    assert t["PR-AUC loss vs C0 [CI]"] == "+0.200 [+0.100, +0.300]"
    assert t["recall C0 → faulted"] == "0.700 → 0.400"
    assert t["faithfulness loss vs C1"] == "—"             # missing input shows as a dash, not an error
    assert tables(tmp_path / "none", ["syn"]) == {}


# ------------------------------------------------------------------ T14 injected-only, T15 MDE
def test_mde_formula_and_t15_reading():
    from src.analysis.power import mde, table
    assert mde(0.0, 0.392) == pytest.approx(0.28)
    assert mde(None, 0.1) is None
    spec = {"hypotheses": [{"id": "H2", "kind": "paired_diff"}, {"id": "H4", "kind": "recovery"}]}
    f = [{"id": "H2a", "base": "H2", "estimate": -0.01, "ci_low": -0.05, "ci_high": 0.03, "verdict": "INCONCLUSIVE"},
         {"id": "H2b", "base": "H2", "estimate": -0.2, "ci_low": -0.3, "ci_high": -0.1, "verdict": "SUPPORTED"},
         {"id": "H4a", "base": "H4", "estimate": 0.5, "ci_low": 0.1, "ci_high": 0.9, "verdict": "SUPPORTED"}]
    t = table(f, spec).set_index("id")
    assert list(t.index) == ["H2a", "H2b"]                     # recovery share gets no MDE
    assert t.loc["H2a", "reading"] == f"no effect ≥ {2.8 * 0.08 / 3.92:.3f} found"
    assert t.loc["H2b", "reading"].startswith("effect detected")


def test_injected_only_contrast_isolates_the_faulted_pairs():
    from src.analysis.injected import contrasts
    from src.faults.harness import plan_fault
    rng = np.random.default_rng(3)
    rows = []
    for s in (11, 22, 33):
        for i in range(120):
            cid, y = f"c{i}", i % 2
            good = float(np.clip(0.5 + 0.35 * (2 * y - 1) + rng.normal(0, .05), 0, 1))
            hit = plan_fault(cid, "c", 0.5, s).active
            for cond, p in (("C1", good), ("C2c", 1 - good if hit else good), ("C3c", good)):
                rows.append({"case_id": cid, "dataset": "syn", "condition": cond, "seed": s, "label": y,
                             "prob": p, "fault_injected": hit if cond != "C1" else False})
    cases = pd.DataFrame(rows)
    th = {"syn": {"C1": 0.5, "C2c": 0.5, "C3c": 0.5}}
    t = contrasts(cases, th, ["syn"], n_boot=200, rate=0.5).set_index(["contrast", "metric"])
    deg, rec = t.loc[("degradation C2 − C1", "f1")], t.loc[("recovery C3 − C2", "f1")]
    assert deg["Δ (injected only)"] < -0.9 and deg["ci_high"] < 0      # every injected verdict flipped
    assert rec["Δ (injected only)"] > 0.9 and rec["ci_low"] > 0
    n_hit = sum(plan_fault(f"c{i}", "c", 0.5, s).active for s in (11, 22, 33) for i in range(120))
    assert deg["case×seed pairs"] == n_hit and deg["logged flag agrees"] == 1.0


def test_kappa_label_is_blind_saves_each_answer_and_resumes(tmp_path):
    from scripts import kappa_protocol as k
    sheet, out = tmp_path / "human_sheet.csv", tmp_path / "kappa"
    _sheet(sheet)
    k.prepare(sheet, out)
    n = len(k._read(out / "blind_sheet.csv"))
    shown = []
    answers = iter(["1", "x", "s", "0", "q"])                 # label, junk, skip, label, quit
    res = k.label(out, ask=lambda _: next(answers), show=shown.append)
    assert res["labelled"] == 2
    assert not any("condition" in s.lower() or "case_id" in s for s in shown)   # key never shown
    left = iter(["1"] * n)
    assert k.label(out, ask=lambda _: next(left), show=lambda _: None)["labelled"] == n   # resumes, completes
    rec = k.merge(sheet, out)                                 # text hash still matches after labelling
    assert rec["n_faithful"] >= 1
