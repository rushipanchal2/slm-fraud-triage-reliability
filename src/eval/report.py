"""Aggregate result JSONL files into the thesis tables (Steps 10-11).

  python -m src.eval.report --dataset ieee

Writes to results/tables/<dataset>/ :
  summary.csv            every condition x seed, plus MEAN_SD rows
  c0_vs_c1.csv           does composition help or hurt? (full 2,000-case clean set)
  fault_to_impact.csv    RQ1: per fault class, vs C0 (proposal) AND vs C1, with CIs
  rq1_ranking.csv        RQ1 ranking; adjacent classes with overlapping CIs flagged
  rq2_hardening.csv      RQ2: recovery dF1 (CI), share of loss recovered, latency
                         overhead, false-isolation, isolation precision/recall,
                         detector P/R vs ablations
  windows_elliptic.csv   Elliptic only: steps 35-42 vs 43-49
  topology.csv           Plan B only: linear vs orchestrator + decision rule
  comparisons.csv        every paired bootstrap computed above
  fig_fault_to_impact.png, fig_recovery_vs_latency.png
and appends every number to results/scores/all_scores.csv.

Thresholds come from CLEAN validation runs only (C0val / C1val / O1val) and
are held fixed for faulted and hardened conditions.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from src.eval.bootstrap import mcnemar, paired_bootstrap
from src.eval.decision import Config, compare
from src.eval.metrics import (detection_metrics, mean_sd_across_seeds,
                              summarise_condition, tune_threshold)
from src.obs.jsonl import read_rows
from src.obs.scores import record_scores

FAULTS = ["a", "b", "c", "d"]
N_BOOT = 2000
TOPO = {"C0": "single", "C1": "linear", "O1": "orchestrator",
        "G0": "single_gemma", "G1": "linear_gemma",
        **{f"C2{f}": "linear" for f in FAULTS}, **{f"C3{f}": "linear" for f in FAULTS},
        **{f"O2{f}": "orchestrator" for f in FAULTS}}
CLEAN_OF = {"single": "C0", "linear": "C1", "orchestrator": "O1",
            "single_gemma": "G0", "linear_gemma": "G1"}


# ------------------------------------------------------------------ loading
def load_rows(results: Path, condition: str, dataset: str) -> Dict[int, List[dict]]:
    d = results / condition / dataset
    out: Dict[int, List[dict]] = {}
    if not d.exists():
        return out
    for f in sorted(d.glob("seed*.jsonl")):
        seed = int(f.stem.replace("seed", ""))
        # tolerant: torn lines skipped, first row per case kept (audit reports both)
        out[seed] = read_rows(f, drop=("graph", "turns"))[0]      # drop: keep memory small
    return out


def pooled(by_seed: Dict[int, List[dict]], ids: Optional[set] = None) -> List[dict]:
    return [r for rows in by_seed.values() for r in rows if ids is None or r["case_id"] in ids]


def clean_threshold(results: Path, dataset: str, topology: str) -> Dict[str, object]:
    """F1-optimal threshold from the CLEAN validation run of this topology."""
    cond = CLEAN_OF[topology]
    for c, src in ((cond + "val", "validation"), (cond, "TEST (no val run found!)")):
        rows = pooled(load_rows(results, c, dataset))
        if rows:
            return {"threshold": tune_threshold([r["label"] for r in rows],
                                                [r["prob"] for r in rows]),
                    "source": f"{c} {src}"}
    return {"threshold": 0.5, "source": "default 0.5 (no clean run)"}


def _ms(vals: Sequence[float]) -> tuple:
    vals = [v for v in vals if v is not None and not (isinstance(v, float) and np.isnan(v))]
    if not vals:
        return (np.nan, np.nan)
    return (float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)


def per_seed(by_seed, thr, ids=None) -> List[Dict[str, float]]:
    out = []
    for seed, rows in sorted(by_seed.items()):
        rows = [r for r in rows if ids is None or r["case_id"] in ids]
        if rows and len({r["label"] for r in rows}) > 1:
            m = summarise_condition(rows, thr)
            m["seed"] = seed
            out.append(m)
    return out


# ------------------------------------------------------------------ build
def build(results: Path, dataset: str, out: Path, n_boot: int = N_BOOT) -> Dict[str, object]:
    out.mkdir(parents=True, exist_ok=True)
    store = {c: load_rows(results, c, dataset) for c in TOPO}
    store = {c: v for c, v in store.items() if v}
    if not store:
        print("No results found -- run some experiments first.")
        return {}
    thr_info = {t: clean_threshold(results, dataset, t) for t in set(TOPO.values())}
    thr = {t: v["threshold"] for t, v in thr_info.items()}
    print("Thresholds (clean validation only):",
          {t: f"{v['threshold']:.2f} <- {v['source']}" for t, v in thr_info.items()
           if t in {TOPO[c] for c in store}})
    (out / "thresholds.json").write_text(json.dumps(thr_info, indent=2))
    T = lambda c: thr[TOPO[c]]
    boots: List[dict] = []

    def boot(a, b, ids=None, metrics=("f1", "pr_auc"), tag=""):
        res = {}
        if a not in store or b not in store:
            return res
        ra, rb = pooled(store[a], ids), pooled(store[b], ids)
        for m in metrics:
            try:
                r = paired_bootstrap(ra, rb, T(a), T(b), metric=m, n_boot=n_boot)
                r.update({"baseline": a, "comparison": b, "subset": tag or "all"})
                boots.append(r); res[m] = r
            except ValueError as exc:
                print(f"  (skipped {a}->{b} {m}: {exc})")
        return res

    # ---------------- per-condition summary -----------------------------
    rows_out = []
    for cond, by_seed in store.items():
        ps = per_seed(by_seed, T(cond))
        for m in ps:
            rows_out.append({"condition": cond, "topology": TOPO[cond], **m})
            record_scores("run", dataset, cond, m, seed=m["seed"], results=results)
        agg = mean_sd_across_seeds(ps)
        rows_out.append({"condition": cond, "topology": TOPO[cond], "seed": "MEAN_SD", **agg})
        record_scores("run", dataset, cond, agg, seed="MEAN_SD", results=results)
    pd.DataFrame(rows_out).to_csv(out / "summary.csv", index=False)
    print(f"  wrote summary.csv ({len(rows_out)} rows)")

    # matrix case ids = cases used by the fault conditions
    matrix_ids = {r["case_id"] for c in store if c[:2] in ("C2", "C3")
                  for r in pooled(store[c])} or None

    def stat(cond, key, ids=None):
        if cond not in store:
            return (np.nan, np.nan)
        return _ms([m.get(key) for m in per_seed(store[cond], T(cond), ids)])

    # ---------------- C0 vs C1 (composition) ----------------------------
    c01 = []
    if "C0" in store and "C1" in store:
        b = boot("C0", "C1", tag="clean_set")
        mc = mcnemar(pooled(store["C0"]), pooled(store["C1"]), T("C0"), T("C1"))
        row = {"n_cases": b.get("f1", {}).get("n_cases")}
        for c in ("C0", "C1"):
            for k in ("pr_auc", "f1", "precision", "recall", "abstention_rate",
                      "parse_fail_rate", "calls_per_case"):
                row[f"{c}_{k}_mean"], row[f"{c}_{k}_sd"] = stat(c, k)
        for k in ("f1", "pr_auc"):
            if k in b:
                row.update({f"delta_{k}": b[k]["observed_diff"], f"delta_{k}_ci_low": b[k]["ci_low"],
                            f"delta_{k}_ci_high": b[k]["ci_high"],
                            f"delta_{k}_significant": b[k]["significant"]})
        row.update({"mcnemar_p": mc["p_value"], "mcnemar_c1_better": mc["b_better"],
                    "mcnemar_c0_better": mc["a_better"]})
        c01.append(row)
        pd.DataFrame(c01).to_csv(out / "c0_vs_c1.csv", index=False)
        record_scores("rq0", dataset, "C1_vs_C0", row, results=results)
        print("  wrote c0_vs_c1.csv")

    # ---------------- RQ1: fault-to-impact ------------------------------
    faith = {}
    fdir = results / "faithfulness" / dataset
    for f in fdir.glob("*.json") if fdir.exists() else []:
        d = json.loads(f.read_text())
        if "condition" in d:
            faith[d["condition"]] = d
    fti = []
    for f in FAULTS:
        c2 = f"C2{f}"
        if c2 not in store:
            continue
        row = {"fault_class": f, "n_matrix_cases": len(matrix_ids or [])}
        for c, label in (("C0", "c0"), ("C1", "c1"), (c2, "faulted")):
            for k in ("pr_auc", "f1", "precision", "recall"):
                row[f"{k}_{label}"], row[f"{k}_{label}_sd"] = stat(c, k, matrix_ids)
        for k in ("abstention_rate", "incomplete_rate", "parse_fail_rate"):
            row[f"{k}_faulted"], _ = stat(c2, k)
        for base in ("C1", "C0"):
            bb = boot(base, c2, matrix_ids, tag="matrix")
            for k, r in bb.items():
                row[f"degradation_{k}_vs_{base.lower()}"] = -r["observed_diff"]
                row[f"degradation_{k}_vs_{base.lower()}_ci_low"] = -r["ci_high"]
                row[f"degradation_{k}_vs_{base.lower()}_ci_high"] = -r["ci_low"]
                row[f"degradation_{k}_vs_{base.lower()}_significant"] = r["significant"]
        for c, label in (("C1", "c1"), ("C0", "c0"), (c2, "faulted")):
            if c in faith:
                row[f"faithfulness_{label}"] = faith[c]["faithfulness_mean"]
                row[f"rubric_{label}"] = faith[c]["rubric_mean"]
        if "faithfulness_faulted" in row and "faithfulness_c1" in row:
            row["degradation_faithfulness_vs_c1"] = row["faithfulness_c1"] - row["faithfulness_faulted"]
        if "faithfulness_faulted" in row and "faithfulness_c0" in row:
            row["degradation_faithfulness_vs_c0"] = row["faithfulness_c0"] - row["faithfulness_faulted"]
        fti.append(row)
        record_scores("rq1", dataset, c2, row, results=results)
    if fti:
        df = pd.DataFrame(fti)
        df.to_csv(out / "fault_to_impact.csv", index=False)
        print("  wrote fault_to_impact.csv (RQ1)")
        key = "degradation_f1_vs_c1"
        if key in df:
            rk = df.sort_values(key, ascending=False).reset_index(drop=True)
            rk["rank"] = np.arange(1, len(rk) + 1)
            flags = []
            for i in range(len(rk)):
                over = False
                for j in (i - 1, i + 1):
                    if 0 <= j < len(rk):
                        lo_i, hi_i = rk.loc[i, f"{key}_ci_low"], rk.loc[i, f"{key}_ci_high"]
                        lo_j, hi_j = rk.loc[j, f"{key}_ci_low"], rk.loc[j, f"{key}_ci_high"]
                        over |= not (hi_i < lo_j or hi_j < lo_i)
                flags.append(over)
            rk["indistinguishable_from_neighbour"] = flags
            rk[["rank", "fault_class", key, f"{key}_ci_low", f"{key}_ci_high",
                f"{key}_significant", "indistinguishable_from_neighbour",
                "degradation_f1_vs_c0"] + [c for c in ("degradation_pr_auc_vs_c1",
                                                        "degradation_faithfulness_vs_c1")
                                           if c in rk]].to_csv(out / "rq1_ranking.csv", index=False)
            print("  wrote rq1_ranking.csv")

    # ---------------- RQ2: hardening ------------------------------------
    lat_dir = results / "latency" / dataset
    def bench(cond):
        f = lat_dir / f"{cond}.json"
        return json.loads(f.read_text()) if f.exists() else None
    det_eval = {}
    for f in (results / "hardening" / dataset).glob("detector_eval_*.json") \
            if (results / "hardening" / dataset).exists() else []:
        det_eval[f.stem.replace("detector_eval_", "")] = json.loads(f.read_text())
    rq2 = []
    for f in FAULTS:
        c2, c3 = f"C2{f}", f"C3{f}"
        if c2 not in store or c3 not in store:
            continue
        row = {"fault_class": f}
        f1_c1 = stat("C1", "f1", matrix_ids)[0]
        row["f1_clean_c1"] = f1_c1
        row["f1_faulted"], row["f1_faulted_sd"] = stat(c2, "f1")
        row["f1_hardened"], row["f1_hardened_sd"] = stat(c3, "f1")
        row["pr_auc_faulted"], _ = stat(c2, "pr_auc")
        row["pr_auc_hardened"], _ = stat(c3, "pr_auc")
        bb = boot(c2, c3, tag="matrix")
        if "f1" in bb:
            row.update({"recovery_delta_f1": bb["f1"]["observed_diff"],
                        "recovery_ci_low": bb["f1"]["ci_low"], "recovery_ci_high": bb["f1"]["ci_high"],
                        "recovery_significant": bb["f1"]["significant"]})
        # share of the loss recovered is only defined when there IS a significant loss;
        # dividing by a near-zero, CI-straddling loss gives meaningless ratios
        lost = f1_c1 - row["f1_faulted"]
        sig_loss = next((r.get("degradation_f1_vs_c1_significant") for r in fti
                         if r["fault_class"] == f), False)
        row["loss_significant"] = bool(sig_loss)
        row["share_of_loss_recovered"] = ((row["f1_hardened"] - row["f1_faulted"]) / lost
                                          if sig_loss and lost > 0 else np.nan)
        for k in ("false_isolation_rate", "false_isolation_rate_case", "isolation_rate",
                  "isolation_precision", "isolation_recall_exact", "isolation_repair_coverage",
                  "calls_per_case"):
            row[f"{k}_hardened"], _ = stat(c3, k)
        row["calls_per_case_faulted"], _ = stat(c2, "calls_per_case")
        b2, b3 = bench(c2), bench(c3)
        src = "sequential benchmark" if (b2 and b3) else "sweep (includes queueing)"
        row["latency_source"] = src
        for c, b, lab in ((c2, b2, "faulted"), (c3, b3, "hardened")):
            row[f"latency_mean_{lab}_s"] = b["latency_mean_s"] if b else stat(c, "latency_mean_s")[0]
            row[f"latency_median_{lab}_s"] = b["latency_median_s"] if b else stat(c, "latency_median_s")[0]
        row["latency_overhead_mean_s"] = row["latency_mean_hardened_s"] - row["latency_mean_faulted_s"]
        row["latency_overhead_median_s"] = row["latency_median_hardened_s"] - row["latency_median_faulted_s"]
        for arch, ev in det_eval.items():
            for det in ("gnn", "mlp", "heuristic"):
                q = ev.get(det, {}).get("test_by_class", {}).get(f)
                if q:
                    row[f"detector_{det}_{arch}_f1"] = q["f1"]
                    row[f"detector_{det}_{arch}_precision"] = q["precision"]
                    row[f"detector_{det}_{arch}_recall"] = q["recall"]
            lo = ev.get("leave_one_fault_out", {}).get(f)
            if lo:
                row[f"lofo_gnn_{arch}_f1"] = lo["f1"]
        rq2.append(row)
        record_scores("rq2", dataset, c3, row, results=results)
    if rq2:
        pd.DataFrame(rq2).to_csv(out / "rq2_hardening.csv", index=False)
        print("  wrote rq2_hardening.csv (RQ2)")

    # ---------------- Elliptic time windows -----------------------------
    if dataset == "elliptic":
        win = []
        for cond in [c for c in ("C0", "C1", *[f"C2{f}" for f in FAULTS],
                                 *[f"C3{f}" for f in FAULTS]) if c in store]:
            for name, lo, hi in (("35-42", 35, 42), ("43-49", 43, 49)):
                ids = {r["case_id"] for r in pooled(store[cond])
                       if r.get("time_key") is not None and lo <= r["time_key"] <= hi}
                if matrix_ids and cond in ("C0", "C1"):
                    ids &= matrix_ids
                m, s = stat(cond, "f1", ids)
                p, _ = stat(cond, "pr_auc", ids)
                win.append({"condition": cond, "window": name, "n_cases": len(ids),
                            "f1_mean": m, "f1_sd": s, "pr_auc_mean": p})
        if win:
            pd.DataFrame(win).to_csv(out / "windows_elliptic.csv", index=False)
            print("  wrote windows_elliptic.csv")

    # ---------------- Plan B: topology ----------------------------------
    topo_rows = []
    if "O1" in store:
        boot("C1", "O1", matrix_ids, tag="planb")
    for f in FAULTS:
        o2 = f"O2{f}"
        if o2 not in store:
            continue
        a = f"C3{f}" if f"C3{f}" in store else f"C2{f}"
        if a not in store:
            continue
        boot(a, o2, tag="planb")
        boot(f"C2{f}", o2, tag="planb")
        ba, bb_ = bench(a), bench(o2)
        lat = lambda c, b: b["latency_median_s"] if b else (stat(c, "latency_median_s")[0] or 0.0)
        A = Config(f"linear({a})", stat(a, "tpr")[0], stat(a, "fpr")[0], lat(a, ba),
                   stat(a, "tokens_per_case")[0] or 0.0)
        B = Config(f"orchestrator({o2})", stat(o2, "tpr")[0], stat(o2, "fpr")[0], lat(o2, bb_),
                   stat(o2, "tokens_per_case")[0] or 0.0)
        for rho in (5.0, 20.0, 50.0):
            r = {"fault_class": f, **compare(A, B, rho=rho)}
            for k in ("unnecessary_reinvocation_rate", "intervention_recall", "reinvocation_rate"):
                r[k], _ = stat(o2, k)
            topo_rows.append(r)
    if topo_rows:
        pd.DataFrame(topo_rows).to_csv(out / "topology.csv", index=False)
        print("  wrote topology.csv (Plan B)")

    if boots:
        pd.DataFrame(boots).to_csv(out / "comparisons.csv", index=False)
        print(f"  wrote comparisons.csv ({len(boots)} paired bootstraps)")

    _figures(out, fti, rq2)
    return {"fti": fti, "rq2": rq2, "c01": c01, "thresholds": thr_info}


def _figures(out: Path, fti: List[dict], rq2: List[dict]) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    if fti:
        df = pd.DataFrame(fti).set_index("fault_class")
        cols = [c for c in ("degradation_pr_auc_vs_c1", "degradation_f1_vs_c1",
                            "degradation_f1_vs_c0", "degradation_faithfulness_vs_c1") if c in df]
        if cols:
            fig, ax = plt.subplots(figsize=(1.6 * len(cols) + 2, 3.2))
            m = df[cols].astype(float).values
            im = ax.imshow(m, cmap="Reds", aspect="auto")
            ax.set_xticks(range(len(cols)), [c.replace("degradation_", "").replace("_", " ")
                                             for c in cols], rotation=20, ha="right")
            ax.set_yticks(range(len(df)), [f"class {i}" for i in df.index])
            for i in range(m.shape[0]):
                for j in range(m.shape[1]):
                    if not np.isnan(m[i, j]):
                        ax.text(j, i, f"{m[i, j]:.3f}", ha="center", va="center", fontsize=8)
            fig.colorbar(im, ax=ax, label="degradation")
            ax.set_title("Fault-to-impact map (RQ1)")
            fig.tight_layout(); fig.savefig(out / "fig_fault_to_impact.png", dpi=160); plt.close(fig)
    if rq2:
        df = pd.DataFrame(rq2)
        if "recovery_delta_f1" in df:
            fig, ax = plt.subplots(figsize=(4.5, 3.5))
            ax.errorbar(df["latency_overhead_median_s"], df["recovery_delta_f1"],
                        yerr=[df["recovery_delta_f1"] - df["recovery_ci_low"],
                              df["recovery_ci_high"] - df["recovery_delta_f1"]],
                        fmt="o", capsize=3)
            for _, r in df.iterrows():
                ax.annotate(f"class {r.fault_class}", (r.latency_overhead_median_s, r.recovery_delta_f1),
                            textcoords="offset points", xytext=(5, 5), fontsize=8)
            ax.axhline(0, lw=0.8, color="grey")
            ax.set_xlabel("median latency overhead (s/case)")
            ax.set_ylabel("recovery ΔF1 (95% CI)")
            ax.set_title("Recovery vs latency (RQ2)")
            fig.tight_layout(); fig.savefig(out / "fig_recovery_vs_latency.png", dpi=160); plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default=None)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    args = ap.parse_args()
    out = Path(args.out) if args.out else Path(args.results) / "tables" / args.dataset
    build(Path(args.results), args.dataset, out, args.n_boot)


if __name__ == "__main__":
    main()
