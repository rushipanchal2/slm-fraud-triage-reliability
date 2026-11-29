"""WP-0 run check: truncation signals are counted, nothing else is touched."""
import json

from scripts.check_run import collect, summarise


def _write(tmp, cond, turns):
    d = tmp / cond / "ieee"
    d.mkdir(parents=True)
    rows = [{"case_id": f"c{i}", "prompt_set": "v2", "turns": [t]} for i, t in enumerate(turns)]
    (d / "seed11.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n{torn")


def _turn(in_tok, chars, out_tok=40, agent="detector"):
    return {"agent": agent, "in_tok": in_tok, "out_tok": out_tok, "n_calls": 1,
            "input_text": "x" * chars, "prompt_version": "v2"}


def test_clean_run_has_no_suspects(tmp_path):
    _write(tmp_path, "C1", [_turn(1000, 3000) for _ in range(50)])
    s = summarise(collect(tmp_path), max_tokens=250)
    assert s["totals"]["turns"] == 50 and s["v7_rule"] == "none"


def test_truncation_and_output_cap_are_flagged(tmp_path):
    turns = [_turn(1000, 3000) for _ in range(98)]
    turns += [_turn(4000, 20000), _turn(1000, 3000, out_tok=250)]   # pile-up at the ceiling; output cap
    _write(tmp_path, "C1", turns)
    s = summarise(collect(tmp_path), max_tokens=250)
    assert s["totals"]["near_ceiling"] == 1 and s["totals"]["over_context_est"] == 1
    assert s["totals"]["out_at_cap"] == 1 and s["v7_rule"] == "<=1%"


def test_skipped_steps_are_ignored(tmp_path):
    t = _turn(0, 0)
    t["n_calls"] = 0                                   # fault d: justifier skipped
    _write(tmp_path, "C2d", [t, _turn(900, 2500)])
    assert summarise(collect(tmp_path), max_tokens=250)["totals"]["turns"] == 1
