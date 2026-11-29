"""Iterate #2: context-aware serialisation, 0-100 contracts, few-shot, threshold guard, variant comparison."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.faults.harness import FaultSpec, Harness
from src.llm.client import LLMClient
from src.pipelines.run import run_linear_pipeline, run_single_pipeline

ROOT = Path(__file__).resolve().parents[1]


def _train():
    rng = np.random.default_rng(0)
    n = 2000
    amt = rng.uniform(0, 1000, n)
    y = (rng.random(n) < np.where(amt > 900, 0.30, 0.03)).astype(int)   # fraud concentrated at high amounts
    card = np.where(rng.random(n) < 0.5, "visa", "mastercard")
    dist = np.where(rng.random(n) < 0.2, np.nan, rng.uniform(0, 50, n))
    return pd.DataFrame({"amt": amt, "card": card, "dist": dist, "y": y})


def test_context_is_fitted_on_training_rows_and_describes_values():
    from src.data.context import describe, fit_context
    ctx = fit_context(_train(), ["amt", "card", "dist"], "y")
    hi, lo = describe(950.0, "amt", ctx), describe(100.0, "amt", ctx)
    assert hi.startswith(" [pct 9") and "fraud x" in hi
    r = lambda s: float(s.split("fraud x")[1].rstrip("]"))
    assert r(hi) > 2 * r(lo)                       # the high-risk range is flagged
    assert "fraud x" in describe("visa", "card", ctx)
    assert describe("amex", "card", ctx) == " [rare value]"
    assert describe(float("nan"), "dist", ctx).startswith(" [missing, fraud x")
    assert describe(1.0, "unknown_feature", ctx) == ""


def test_serialiser_v1_unchanged_and_v2_annotated():
    from src.data.clean_ieee import serialise_row
    from src.data.context import fit_context
    row = {"amt": 950.0, "card": "visa"}
    v1 = serialise_row(row, ["amt", "card"])
    assert "[" not in v1                               # v1 reproducible: no annotations
    v2 = serialise_row(row, ["amt", "card"], fit_context(_train(), ["amt", "card"], "y"))
    assert "[pct" in v2 and "fraud x" in v2


def test_v2_contract_reads_one_as_one_percent_not_certainty():
    from src.llm.schemas import Verdict100, to_unit
    out = to_unit("single", Verdict100(label="legitimate", prob=1).model_dump())
    assert out["prob"] == pytest.approx(0.01)


def test_harness_prompt_set_and_class_a_variant():
    h = Harness(FaultSpec("a", "risk", "", True), 11, "c", prompt_set="v2")
    assert h.prompt_version("risk") == "ambiguous_v2" and h.prompt_faulted("risk")
    assert h.prompt_version("detector") == "v2" and not h.prompt_faulted("detector")


@pytest.mark.parametrize("role", ["single", "detector", "risk", "justifier"])
def test_v2_prompt_files_exist_and_keep_contract(role):
    txt = (ROOT / "src/llm/prompts" / f"{role}_v2.txt").read_text()
    assert "0-100" in txt and "[pct P, fraud xR]" in txt and "Rules:" in txt
    if role != "single":
        amb = (ROOT / "src/llm/prompts" / f"{role}_ambiguous_v2.txt").read_text()
        assert "Rules:" not in amb and "0-100" in amb


def _case(label=1):
    return {"case_id": "v2_0001", "dataset": "mock", "label": label, "meta": {},
            "text": "Card-not-present e-commerce transaction. Feature values:\n"
                    f"- Transaction amount (USD): 1500.00 [pct 97, fraud x2.4]\nMOCKLABEL:{label}"}


def test_v2_pipelines_inject_examples_and_return_unit_scores():
    llm = LLMClient(model="mock", backend="mock")
    shots = "REFERENCE EXAMPLES (past cases with known outcomes):\n\nExample 1: outcome = FRAUD\n- x"
    s = run_single_pipeline(llm, _case(), 11, FaultSpec(), prompt_set="v2", fewshot=shots)
    assert 0.0 <= s["prob"] <= 1.0 and s["prompt_set"] == "v2"
    assert "CASE TO ASSESS" in s["turns"][0]["input_text"] and "REFERENCE EXAMPLES" in s["turns"][0]["input_text"]
    lin = run_linear_pipeline(llm, _case(), 11, FaultSpec(), prompt_set="v2", fewshot=shots)
    det, risk = lin["turns"][0], lin["turns"][1]
    assert "REFERENCE EXAMPLES" in det["input_text"] and "REFERENCE EXAMPLES" not in risk["input_text"]
    assert 0.0 <= lin["prob"] <= 1.0


def test_threshold_guard_rejects_flag_everything():
    from src.eval.metrics import tune_threshold
    y = [0, 1] * 50
    assert tune_threshold(y, [0.9] * 100) == 0.5                  # uninformative -> fallback
    p = [0.2 + 0.6 * v for v in y]
    t = tune_threshold(y, p)
    pred = [int(x >= t) for x in p]
    assert 0.05 <= sum(pred) / len(pred) <= 0.95


def test_compare_variants_applies_the_pre_registered_rule(tmp_path):
    from src.eval.compare_variants import compare
    rng = np.random.default_rng(1)
    for root, sep in (("v1", 0.0), ("v2", 0.35)):
        for ds in ("ieee", "elliptic"):
            for cond in ("C0val", "C1val"):
                d = tmp_path / root / cond / ds
                d.mkdir(parents=True)
                rows = []
                for i in range(100):
                    lab = i % 2
                    p = float(np.clip(0.5 + sep * (lab - 0.5) * 2 + rng.normal(0, 0.15), 0, 1))
                    rows.append({"case_id": f"c{i}", "label": lab, "prob": p, "pred": int(p >= 0.5),
                                 "parse_fail": False})
                (d / "seed11.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    res = compare(tmp_path / "v1", tmp_path / "v2")
    assert res["decision"] == "ADOPT v2"
    assert res["datasets"]["ieee"]["C1val"]["delta_roc_auc"] > 0.2
    worse = compare(tmp_path / "v2", tmp_path / "v1")
    assert worse["decision"].startswith("DO NOT ADOPT")


def test_mock_fewshot_examples_carry_no_label_marker(tmp_path):
    subprocess.run([sys.executable, "-m", "src.data.build_cases", "--dataset", "mock",
                    "--n-clean", "20", "--n-test", "10", "--n-val", "10", "--fewshot", "4",
                    "--out", str(tmp_path)], cwd=ROOT, check=True, capture_output=True)
    ex = json.loads((tmp_path / "mock_fewshot.json").read_text())
    assert len(ex) == 4 and sorted(e["label"] for e in ex) == [0, 0, 1, 1]
    assert all("MOCKLABEL" not in e["text"] for e in ex)


def test_final_profile_runs_v2_and_both_topologies():
    import yaml
    fin = yaml.safe_load((ROOT / "configs" / "profiles.yaml").read_text())["final"]
    assert (fin["prompt_set"], fin["serial"], fin["fewshot"]) == ("v2", "v2", 4)
    assert fin["orchestrator"] == "all"
    st = fin["stages"]
    assert st.index("hardened") < st.index("planb") < st.index("report")
