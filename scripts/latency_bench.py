"""Steady-state latency benchmark (proposal Table 4; HB v3 §11.4).

Sweeps run with several cases in flight, so their per-case wall-clock includes
queueing.  The REPORTED latency comes from here instead: one case at a time
(workers=1), after the model is loaded, with the first 5 cases discarded as
warm-up, reporting mean (proposal) and median (handbook) plus p95.

  python scripts/latency_bench.py --dataset ieee --n 50
  python scripts/latency_bench.py --dataset mock --mock --n 20
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

WARMUP = 5


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--n", type=int, default=50, help="measured cases after warm-up")
    ap.add_argument("--conditions", default="c0,c1,o1,c2a,c2b,c2c,c2d,c3a,c3b,c3c,c3d")
    ap.add_argument("--results", default="results")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--cases-dir", default=None)
    args = ap.parse_args()

    import run_experiment
    from src.obs.scores import record_scores

    root = Path(__file__).resolve().parents[1]
    bench_root = Path(args.results) / "latency_runs"
    out = Path(args.results) / "latency" / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    for c in args.conditions.split(","):
        cfg = root / "configs" / args.dataset / f"{c}_{args.dataset}.yaml"
        if not cfg.exists():
            continue
        argv = ["--config", str(cfg), "--workers", "1", "--limit", str(args.n + WARMUP),
                "--seeds", "11", "--out-root", str(bench_root)]
        if args.mock:
            argv += ["--mock", "--no-embed"]
        if args.cases_dir:
            argv += ["--cases-dir", args.cases_dir]
        if c.startswith("c3"):
            argv += ["--hardening-checkpoint",
                     str(Path(args.results) / "hardening" / args.dataset / "gnn_sage.pt")]
        try:
            run_experiment.main(argv)
        except SystemExit as exc:          # e.g. C3 before the checkpoint exists
            print(f"  skip {c}: {exc}")
            continue
        import yaml
        cond = yaml.safe_load(cfg.read_text())["condition"]
        f = bench_root / cond / args.dataset / "seed11.jsonl"
        rows = [json.loads(l) for l in f.open(encoding="utf-8") if l.strip()]
        rows.sort(key=lambda r: r["turns"][0]["ts"] if r.get("turns") else 0)
        lat = np.array([r["latency_s"] for r in rows[WARMUP:]])
        if not len(lat):
            continue
        res = {"n_measured": int(len(lat)), "warmup_excluded": WARMUP,
               "latency_mean_s": float(lat.mean()), "latency_median_s": float(np.median(lat)),
               "latency_p95_s": float(np.percentile(lat, 95)),
               "latency_sd_s": float(lat.std(ddof=1)) if len(lat) > 1 else 0.0,
               "calls_per_case": float(np.mean([r["n_calls"] for r in rows[WARMUP:]]))}
        (out / f"{cond}.json").write_text(json.dumps(res, indent=2))
        record_scores("latency", args.dataset, cond, res, results=args.results,
                      note="sequential, steady-state, warm-up excluded")
        print(f"  {cond:5s} mean={res['latency_mean_s']:.3f}s  median={res['latency_median_s']:.3f}s  "
              f"p95={res['latency_p95_s']:.3f}s  calls={res['calls_per_case']:.2f}")


if __name__ == "__main__":
    main()
