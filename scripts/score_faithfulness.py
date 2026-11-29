"""Score rationale faithfulness for every condition (proposal Table 4; HB v3 §11.2).

  python scripts/score_faithfulness.py --dataset ieee                 # judge from models.yaml
  python scripts/score_faithfulness.py --dataset mock --mock          # smoke test

Same fixed 150-case subsample of the fault-matrix cases for every condition,
first seed only (bounded cost; the judge is not the object of study).
Writes results/faithfulness/<ds>/<cond>.json and records scores in the registry.
Also exports results/faithfulness/<ds>/human_sheet.csv (50 items) for your own
labels; once you fill the `human_faithful` column, re-run with --kappa.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

DEFAULT_CONDS = (["C0", "C1"] + [f"C2{f}" for f in "abcd"] + [f"C3{f}" for f in "abcd"]
                 + ["O1"] + [f"O2{f}" for f in "abcd"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--results", default="results")
    ap.add_argument("--cases", default=None, help="default data/cases/<ds>_test.jsonl")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--conditions", default=",".join(DEFAULT_CONDS))
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--kappa", action="store_true", help="compute kappa from the filled sheet")
    args = ap.parse_args()

    from src.data.build_cases import read_jsonl
    from src.eval.faithfulness import (export_human_sheet, fixed_sample, judge_validation,
                                       score_condition)
    from src.llm.client import build_client
    from src.obs.scores import record_scores

    root = Path(__file__).resolve().parents[1]
    results = Path(args.results)
    out = results / "faithfulness" / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    sheet = out / "human_sheet.csv"

    if args.kappa:
        per_item = {}
        for f in out.glob("*.json"):
            d = json.loads(f.read_text())
            for s in d.get("per_case", []):
                per_item[f"{d['condition']}|{s['case_id']}"] = s["faithfulness"]
        labels = {}
        with sheet.open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row["human_faithful"].strip() in ("0", "1"):
                    labels[row["item_id"]] = int(row["human_faithful"])
        res = judge_validation(per_item, labels)
        print(json.dumps(res, indent=2))
        (out / "kappa.json").write_text(json.dumps(res, indent=2))
        record_scores("faithfulness", args.dataset, "judge_vs_human", res, results=results)
        return

    judge_cfg = yaml.safe_load((root / "configs" / "models.yaml").read_text())["judge"]
    judge = build_client(judge_cfg, mock=args.mock)
    cases = {c["case_id"]: c for c in read_jsonl(args.cases or
                                                  root / "data" / "cases" / f"{args.dataset}_test.jsonl")}
    sample_ids = fixed_sample(list(cases), args.n)
    print(f"judge={judge_cfg['name']}{' (MOCK)' if args.mock else ''}  "
          f"subsample={len(sample_ids)} cases")

    sheet_items = []
    for cond in args.conditions.split(","):
        d = results / cond / args.dataset
        files = sorted(d.glob("seed*.jsonl"))
        if not files:
            continue
        target = out / f"{cond}.json"
        rows = [json.loads(l) for l in files[0].open(encoding="utf-8") if l.strip()]
        rationale_of = {r["case_id"]: r.get("rationale", "") for r in rows}
        if target.exists():
            print(f"  {cond}: already scored (delete {target.name} to redo)")
            res = json.loads(target.read_text())
        else:
            res = score_condition(judge, rows, cases, sample_ids)
            res.update({"condition": cond, "seed_file": files[0].name,
                        "judge": judge_cfg["name"], "mock": args.mock})
            target.write_text(json.dumps(res, indent=2))
            record_scores("faithfulness", args.dataset, cond,
                          {k: v for k, v in res.items() if k != "per_case"}, results=results)
        print(f"  {cond:5s} faithfulness={res['faithfulness_mean']:.3f}  "
              f"rubric={res['rubric_mean']:.2f}  empty={res['empty_rate']:.2%}")
        for s in res["per_case"]:
            if not s["empty"]:
                sheet_items.append({"item_id": f"{cond}|{s['case_id']}", "condition": cond,
                                    "case_id": s["case_id"],
                                    "case_text": cases[s["case_id"]]["text"],
                                    "rationale": rationale_of.get(s["case_id"], "")})

    if sheet_items and not sheet.exists():
        export_human_sheet(sheet_items, sheet)
        print(f"\nHuman spot-check sheet: {sheet}\n  fill `human_faithful` with 1/0 for all 50 rows, "
              f"then run with --kappa")


if __name__ == "__main__":
    main()
