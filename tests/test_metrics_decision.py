"""Metrics, bootstrap and decision-criterion tests."""
import numpy as np
import pytest

from src.eval.decision import (Config, breakeven_lambda, compare,
                               expected_error_cost, preference_map, total_cost)
from src.eval.metrics import detection_metrics, operational_rates, tune_threshold


def rows(n=100, sep=0.4, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        label = i % 2
        p = float(np.clip(rng.normal(0.5 + sep * (1 if label else -1), 0.15), 0, 1))
        out.append({"case_id": f"c{i}", "label": label, "prob": p,
                    "latency_s": 1.0, "n_calls": 3, "in_tok": 100, "out_tok": 40})
    return out


def test_detection_metrics_sane():
    m = detection_metrics([r["label"] for r in rows()], [r["prob"] for r in rows()], 0.5)
    assert 0.8 < m["pr_auc"] <= 1.0
    assert 0 <= m["tpr"] <= 1 and 0 <= m["fpr"] <= 1
    assert m["tp"] + m["fn"] == 50


def test_tune_threshold_beats_default_on_skewed_scores():
    r = rows(sep=0.1, seed=3)
    y = [x["label"] for x in r]
    p = [min(1.0, x["prob"] * 0.6) for x in r]     # scores squashed downward
    t = tune_threshold(y, p)
    assert detection_metrics(y, p, t)["f1"] >= detection_metrics(y, p, 0.5)["f1"]


def test_operational_rates_counts_interventions():
    r = rows(20)
    for i, x in enumerate(r):
        x["fault_injected"] = i < 10
        x["fault_agent"] = "risk" if i < 10 else None
        x["reinvoked_agent"] = "risk" if i < 6 else "none"      # 4 correct, 2 wrong
    m = operational_rates(r)
    assert m["reinvocation_rate"] == pytest.approx(6 / 20)
    assert m["unnecessary_reinvocation_rate"] == 0.0            # all 6 were faulted
    assert m["intervention_recall"] == pytest.approx(6 / 10)


def test_false_isolation_rate_is_agent_level_as_in_proposal():
    """Proposal Table 4: healthy agents pruned / total healthy agents."""
    r = rows(10)
    for i, x in enumerate(r):
        x["hardened"] = True
        x["fault_injected"] = i < 4
        x["fault_agent"] = "risk" if i < 4 else None
        x["isolated_agent"] = {0: "risk", 1: "detector", 5: "detector"}.get(i, "none")
    m = operational_rates(r)
    # healthy agents: 4 faulted cases x 2 + 6 healthy cases x 3 = 26
    # healthy agents isolated: case 1 (wrong agent) + case 5 (healthy case) = 2
    assert m["false_isolation_rate"] == pytest.approx(2 / 26)
    assert m["false_isolation_rate_case"] == pytest.approx(1 / 6)
    assert m["isolation_recall_exact"] == pytest.approx(1 / 4)
    assert m["isolation_precision"] == pytest.approx(1 / 3)


def test_expected_error_cost_rewards_recall_when_rho_high():
    high_recall = Config("A", tpr=0.95, fpr=0.10, latency_s=1.0)
    low_recall = Config("B", tpr=0.60, fpr=0.01, latency_s=1.0)
    assert expected_error_cost(high_recall, rho=50) < expected_error_cost(low_recall, rho=50)
    assert expected_error_cost(high_recall, rho=1) > expected_error_cost(low_recall, rho=1)


def test_breakeven_lambda_and_rule():
    a = Config("linear", tpr=0.70, fpr=0.05, latency_s=2.0)
    b = Config("orchestrator", tpr=0.85, fpr=0.05, latency_s=5.0)
    lam = breakeven_lambda(a, b, rho=20)
    assert lam > 0
    # below break-even the better-quality system wins; above it, the fast one
    assert total_cost(b, lam=lam * 0.5) < total_cost(a, lam=lam * 0.5)
    assert total_cost(b, lam=lam * 2.0) > total_cost(a, lam=lam * 2.0)
    assert compare(a, b, rho=20)["preferred_at_lambda"] == "orchestrator"


def test_breakeven_none_when_latency_equal():
    a = Config("A", 0.7, 0.05, 2.0)
    b = Config("B", 0.8, 0.05, 2.0)
    assert breakeven_lambda(a, b) is None


def test_preference_map_shape_and_monotonicity():
    a = Config("linear", 0.70, 0.05, 2.0)
    b = Config("orchestrator", 0.85, 0.05, 5.0)
    grid = preference_map(a, b, rhos=np.linspace(5, 100, 10), lams=np.linspace(0, 0.05, 10))
    assert grid.shape == (10, 10)
    assert grid[-1].sum() >= grid[0].sum()      # higher rho favours the accurate arm
