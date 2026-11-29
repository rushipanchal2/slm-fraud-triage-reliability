"""Train and evaluate the GNN hardening layer (Step 9; proposal §7.8; HB v3 §9).

Protocol
  train   C2{a-d}val graphs (validation CASES; never a reported case)
          -> case-disjoint 80/20 split: fit fold / threshold-tuning fold
  test    C2{a-d} graphs on the TEST cases (held-out; the detector never saw them)
  ablate  MLP on identical node features without edges; surface heuristic
  general leave-one-fault-class-out AND leave-one-seed-out (on validation graphs)

  python scripts/train_hardening.py --dataset ieee --arch sage
  python scripts/train_hardening.py --dataset ieee --arch gcn       # reported alternative
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

FAULTS = ["a", "b", "c", "d"]


def load_graphs(results: Path, dataset: str, condition: str):
    """Return ({seed: [graphs]}, embed_flag) for one condition."""
    d = results / condition / dataset
    out, embed = {}, None
    if not d.exists():
        return out, embed
    meta = d / "meta.json"
    if meta.exists():
        embed = json.loads(meta.read_text()).get("embed")
    for f in sorted(d.glob("seed*.jsonl")):
        seed = f.stem.replace("seed", "")
        gs = []
        with f.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    g = json.loads(line).get("graph")
                    if g and g["x"]:
                        gs.append(g)
        if gs:
            out[seed] = gs
    return out, embed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--results", default="results")
    ap.add_argument("--arch", default="sage", choices=["sage", "gcn"])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="default results/hardening/<dataset>")
    args = ap.parse_args()

    from src.hardening.gnn import (TurnDetector, detector_quality, fit_tuned,
                                   leave_one_out)
    from src.obs.scores import record_scores

    results = Path(args.results)
    out = Path(args.out) if args.out else results / "hardening" / args.dataset
    out.mkdir(parents=True, exist_ok=True)

    val_by_class, val_by_seed, test_by_class, embeds = {}, {}, {}, set()
    for f in FAULTS:
        by_seed, emb = load_graphs(results, args.dataset, f"C2{f}val")
        if by_seed:
            val_by_class[f] = [g for gs in by_seed.values() for g in gs]
            for s, gs in by_seed.items():
                val_by_seed.setdefault(s, []).extend(gs)
            embeds.add(emb)
        tb, emb_t = load_graphs(results, args.dataset, f"C2{f}")
        if tb:
            test_by_class[f] = [g for gs in tb.values() for g in gs]
            embeds.add(emb_t)
    if not val_by_class:
        raise SystemExit("No C2*val graphs found. Run the C2{a-d}val configs first -- the "
                         "detector must never train on test cases.")
    embeds.discard(None)
    if len(embeds) > 1:
        raise SystemExit("validation and test graphs were logged with different embed "
                         "settings; node features are not comparable.")
    embed = embeds.pop() if embeds else True

    train = [g for gs in val_by_class.values() for g in gs]
    test = [g for gs in test_by_class.values() for g in gs]
    in_dim = len(train[0]["x"][0])
    print(f"train graphs={len(train)} (val cases)  test graphs={len(test)} (test cases)  "
          f"in_dim={in_dim}  embed={embed}  faulty train turns={sum(sum(g['y']) for g in train)}")
    missing = [f for f in val_by_class if not any(sum(g["y"]) for g in val_by_class[f])]
    if missing:
        print(f"WARNING: fault classes with no positive labels: {missing}")

    report = {"dataset": args.dataset, "arch": args.arch, "in_dim": in_dim, "embed": embed,
              "n_train_graphs": len(train), "n_test_graphs": len(test)}

    # ---- primary detector + both ablations, fit on val, tuned on val fold ----
    dets = {
        "gnn": fit_tuned("gnn", train, in_dim, args.arch, args.seed, args.epochs, embed),
        "mlp": fit_tuned("mlp", train, in_dim, seed=args.seed),
        "heuristic": fit_tuned("heuristic", train, in_dim),
    }
    for name, det in dets.items():
        entry = {"threshold": det.threshold}
        if test:
            entry["test_overall"] = detector_quality(test, det.flag)
            entry["test_by_class"] = {f: detector_quality(gs, det.flag)
                                      for f, gs in test_by_class.items()}
        entry["val_in_sample"] = detector_quality(train, det.flag)
        report[name] = entry
        q = entry.get("test_overall", entry["val_in_sample"])
        where = "held-out TEST" if test else "in-sample VAL (no test graphs yet!)"
        print(f"{name:9s} thr={det.threshold:.2f}  {where}: P={q['precision']:.3f} "
              f"R={q['recall']:.3f} F1={q['f1']:.3f}  false-iso(agent)="
              f"{q['false_isolation_rate_agent']:.3f}")
        if test:
            record_scores("hardening", args.dataset, f"detector_{name}_{args.arch}",
                          entry["test_overall"], results=results, note="held-out test graphs")
            for f, m in entry["test_by_class"].items():
                record_scores("hardening", args.dataset, f"detector_{name}_{args.arch}_C2{f}",
                              m, results=results, note="held-out test graphs")

    # ---- generalisation ---------------------------------------------------
    report["leave_one_fault_out"] = leave_one_out(val_by_class, in_dim, "gnn", args.arch,
                                                  args.seed, embed)
    report["leave_one_seed_out"] = (leave_one_out(val_by_seed, in_dim, "gnn", args.arch,
                                                  args.seed, embed)
                                    if len(val_by_seed) > 1 else {})
    for key, label in (("leave_one_fault_out", "fault"), ("leave_one_seed_out", "seed")):
        for held, m in sorted(report[key].items()):
            print(f"leave-out {label} {held}: P={m['precision']:.3f} R={m['recall']:.3f} "
                  f"F1={m['f1']:.3f}")
            record_scores("hardening", args.dataset, f"lo_{label}_{held}_{args.arch}", m,
                          results=results, note=f"leave-one-{label}-out on val graphs")
    if len(val_by_seed) <= 1:
        print("NOTE: leave-one-seed-out needs C2*val runs with >= 2 seeds.")

    ckpt = out / f"gnn_{args.arch}.pt"
    dets["gnn"].save(ckpt, dataset=args.dataset, embed_model="all-MiniLM-L6-v2")
    (out / f"detector_eval_{args.arch}.json").write_text(json.dumps(report, indent=2))
    print(f"\nsaved {ckpt}\nsaved {out / f'detector_eval_{args.arch}.json'}")

    g = report["gnn"].get("test_overall", {}).get("f1", 0)
    m = report["mlp"].get("test_overall", {}).get("f1", 0)
    h = report["heuristic"].get("test_overall", {}).get("f1", 0)
    if max(m, h) >= g - 0.02:
        print(">> An ablation is within 0.02 F1 of the GNN. Report it: 'message passing did "
              "not add value at this pipeline depth' is a legitimate finding.")


if __name__ == "__main__":
    main()
