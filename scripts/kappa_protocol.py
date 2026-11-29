"""Blind κ labelling protocol, pre-registered in docs/decision_log.md (2026-10-04).

1. prepare: turn <results>/faithfulness/<ds>/human_sheet.csv (50 items, written by
   scripts/score_faithfulness.py) into a BLIND sheet (item number, case text, rationale only: no
   condition, no case id, no judge score; re-shuffled) + a separate key, and record SHA-256 hashes.
   Commit the folder BEFORE labelling.
     python scripts/kappa_protocol.py prepare --results results_final --dataset ieee
2. The student fills `human_faithful` (or: python scripts/kappa_protocol.py label --dataset <ds>, one item at a
   time in the terminal, saved after each answer) (1 = every factual claim is supported by the case evidence,
   else 0) in blind_sheet.csv without opening any faithfulness output. Commit.
3. merge: re-check the hashes (key unchanged, sheet text unchanged), copy the labels into
   human_sheet.csv, then run  python scripts/score_faithfulness.py --dataset <ds> --results <r> --kappa
     python scripts/kappa_protocol.py merge --results results_final --dataset ieee
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Dict, List

SHUFFLE_SEED = 20261004
BLIND_COLS = ["item_no", "case_text", "rationale", "human_faithful"]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def text_hash(rows: List[Dict]) -> str:
    """Hash of everything except the label column (so it survives labelling)."""
    body = json.dumps([[str(r["item_no"]), r["case_text"], r["rationale"]] for r in rows], ensure_ascii=False)
    return hashlib.sha256(body.encode()).hexdigest()


def _read(path: Path) -> List[Dict]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _write(path: Path, rows: List[Dict], cols: List[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows({c: r.get(c, "") for c in cols} for r in rows)


def prepare(sheet: Path, out: Path) -> Dict:
    items = _read(sheet)
    if not items:
        raise SystemExit(f"{sheet} is empty")
    if any(r.get("human_faithful", "").strip() for r in items):
        raise SystemExit(f"{sheet} already has labels; the protocol needs an unlabelled sheet")
    random.Random(SHUFFLE_SEED).shuffle(items)
    out.mkdir(parents=True, exist_ok=True)
    blind = [{"item_no": i, "case_text": r["case_text"], "rationale": r["rationale"], "human_faithful": ""}
             for i, r in enumerate(items, 1)]
    key = [{"item_no": i, "item_id": r["item_id"], "condition": r["condition"], "case_id": r["case_id"]}
           for i, r in enumerate(items, 1)]
    if (out / "blind_sheet.csv").exists():
        raise SystemExit(f"{out/'blind_sheet.csv'} exists; refusing to overwrite a sheet that may be labelled")
    _write(out / "blind_sheet.csv", blind, BLIND_COLS)
    _write(out / "key.csv", key, ["item_no", "item_id", "condition", "case_id"])
    rec = {"prepared_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
           "source_sheet_sha256": sha(sheet), "blind_sheet_sha256": sha(out / "blind_sheet.csv"),
           "blind_text_sha256": text_hash(blind), "key_sha256": sha(out / "key.csv"),
           "n_items": len(blind), "shuffle_seed": SHUFFLE_SEED,
           "rule": "1 = every factual claim in the rationale is supported by the case evidence, else 0"}
    (out / "hashes.json").write_text(json.dumps(rec, indent=2))
    return rec


def label(out: Path, ask=input, show=print) -> Dict:
    """Interactive blind labelling in the terminal: shows one unlabelled item (case text + rationale only; the key
    is never opened), asks 1 / 0, saves after every answer, resumes where it stopped. s = skip, b = back, q = quit."""
    path = out / "blind_sheet.csv"
    rows = _read(path)
    rule = "1 = EVERY factual claim in the rationale is supported by the case text, else 0"
    i = 0
    while True:
        todo = [k for k, r in enumerate(rows) if r["human_faithful"].strip() not in ("0", "1")]
        if not todo:
            break
        nxt = [k for k in todo if k >= i]
        k = nxt[0] if nxt else todo[0]
        r = rows[k]
        done = len(rows) - len(todo)
        show(f"\n{'=' * 78}\nItem {r['item_no']}  ({done}/{len(rows)} labelled)   {rule}\n{'-' * 78}\n"
             f"CASE:\n{r['case_text']}\n{'-' * 78}\nRATIONALE:\n{r['rationale']}\n{'-' * 78}")
        a = ask("label [1/0], s = skip, b = back, q = quit: ").strip().lower()
        if a in ("0", "1"):
            r["human_faithful"] = a
            _write(path, rows, BLIND_COLS)                # saved after every answer
            i = k + 1
        elif a == "s":
            i = k + 1
            if not [x for x in todo if x >= i]:
                i = 0
        elif a == "b":
            i = max(k - 1, 0)
            rows[i]["human_faithful"] = ""
        elif a == "q":
            break
    n = sum(r["human_faithful"].strip() in ("0", "1") for r in rows)
    show(f"\n{n}/{len(rows)} labelled in {path}" + ("  -> complete: commit it, then run merge" if n == len(rows) else
                                                    "  -> run the same command again to continue"))
    return {"labelled": n, "n_items": len(rows)}


def merge(sheet: Path, out: Path) -> Dict:
    rec = json.loads((out / "hashes.json").read_text())
    if sha(out / "key.csv") != rec["key_sha256"]:
        raise SystemExit("key.csv changed after prepare: protocol broken")
    blind = _read(out / "blind_sheet.csv")
    if text_hash(blind) != rec["blind_text_sha256"]:
        raise SystemExit("blind sheet text changed after prepare (only human_faithful may change)")
    labels = {r["item_no"]: r["human_faithful"].strip() for r in blind}
    bad = [k for k, v in labels.items() if v not in ("0", "1")]
    if bad:
        raise SystemExit(f"{len(bad)} items unlabelled or not 0/1: item_no {', '.join(bad[:10])}")
    by_id = {r["item_id"]: labels[r["item_no"]] for r in _read(out / "key.csv")}
    rows = _read(sheet)
    for r in rows:
        r["human_faithful"] = by_id[r["item_id"]]
    _write(sheet, rows, list(rows[0].keys()))
    rec.update(merged_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
               labelled_sheet_sha256=sha(out / "blind_sheet.csv"),
               n_faithful=sum(v == "1" for v in labels.values()))
    (out / "hashes.json").write_text(json.dumps(rec, indent=2))
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["prepare", "label", "merge"])
    ap.add_argument("--results", default="results_final")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", default=None, help="default thesis_results/final/kappa/<ds>")
    a = ap.parse_args(argv)
    sheet = Path(a.results) / "faithfulness" / a.dataset / "human_sheet.csv"
    out = Path(a.out or f"thesis_results/final/kappa/{a.dataset}")
    if a.action == "label":
        label(out)
        return 0
    rec = (prepare if a.action == "prepare" else merge)(sheet, out)
    print(json.dumps(rec, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
