"""Turn the result tables into a written, evidence-linked conclusion draft.

  python -m src.eval.conclude --datasets ieee,elliptic

Reads results/tables/<ds>/*.csv (from src.eval.report), the hardening and
faithfulness outputs and the score registry, and writes results/CONCLUSIONS.md.

Every sentence is generated from a number with its interval, using fixed decision
rules stated in the file itself:
  * a difference is called an effect only if its 95% paired-bootstrap CI excludes 0
  * fault classes whose CIs overlap are reported as indistinguishable, not ranked
  * the GNN "adds value" only if it beats BOTH ablations by more than 0.02 F1
    on held-out test graphs
  * "meaningful recovery" means >= 25% of the lost F1 recovered with a CI above 0
These rules are conventions chosen here, not universal standards; state them in
the thesis.  This file is a DRAFT for you to rewrite in your own words, not
thesis prose.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import List

import pandas as pd

MEANINGFUL_SHARE = 0.25
ABLATION_MARGIN = 0.02


def _f(x, nd=3) -> str:
    try:
        if x is None or (isinstance(x, float) and math.isnan(x)):
            return "n/a"
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return str(x)


def _ci(row, base) -> str:
    return f"{_f(row.get(base))} [95% CI {_f(row.get(base + '_ci_low'))}, {_f(row.get(base + '_ci_high'))}]"


def _read(p: Path):
    return pd.read_csv(p) if p.exists() else None


def conclude_dataset(results: Path, ds: str) -> List[str]:
    t = results / "tables" / ds
    L = [f"## Dataset: {ds}", ""]
    thr = t / "thresholds.json"
    if thr.exists():
        th = json.loads(thr.read_text())
        L.append("Thresholds (clean validation only): " + ", ".join(
            f"{k}={_f(v['threshold'], 2)} ({v['source']})" for k, v in th.items()
            if "no clean run" not in v["source"]) + ".")
        if any("TEST" in v["source"] for v in th.values()):
            L.append("**WARNING:** at least one threshold was tuned on test data because "
                     "its validation run is missing. Do not report until the val run exists.")
        L.append("")

    # reference model
    ref = results / "scores" / "all_scores.csv"
    if ref.exists():
        df = pd.read_csv(ref)
        r = df[(df.stage == "reference") & (df.dataset == ds) &
               (df.metric == "reference_pr_auc_true_prevalence")]
        if len(r):
            L.append(f"**Non-LLM reference.** LightGBM PR-AUC at true prevalence = "
                     f"{_f(r.iloc[-1].value)} (the only operational-prevalence figure; every "
                     f"agentic number below is on balanced case sets).")
            L.append("")

    # C0 vs C1
    c01 = _read(t / "c0_vs_c1.csv")
    if c01 is not None and len(c01):
        r = c01.iloc[0].to_dict()
        sig = bool(r.get("delta_f1_significant"))
        direction = "improves" if r.get("delta_f1", 0) > 0 else "reduces"
        L += ["### Does composition help? (C1 vs C0)",
              f"On {int(r.get('n_cases', 0))} paired cases, the three-agent pipeline "
              f"{direction if sig else 'does not measurably change'} F1 relative to the "
              f"single SLM: ΔF1 = {_ci(r, 'delta_f1')}; ΔPR-AUC = {_ci(r, 'delta_pr_auc')}. "
              f"McNemar p = {_f(r.get('mcnemar_p'), 4)}. Composition costs "
              f"{_f(r.get('C1_calls_per_case_mean'), 2)} vs {_f(r.get('C0_calls_per_case_mean'), 2)} "
              f"model calls per case.", ""]

    # RQ1
    rk = _read(t / "rq1_ranking.csv")
    fti = _read(t / "fault_to_impact.csv")
    if rk is not None and len(rk):
        L += ["### RQ1 — which failure class degrades detection most?"]
        for _, r in rk.iterrows():
            r = r.to_dict()
            full = fti[fti.fault_class == r["fault_class"]].iloc[0].to_dict() if fti is not None else {}
            eff = ("a significant" if r.get("degradation_f1_vs_c1_significant")
                   else "no significant")
            L.append(f"{int(r['rank'])}. **Class ({r['fault_class']})** — {eff} F1 loss vs the clean "
                     f"pipeline: {_ci(r, 'degradation_f1_vs_c1')}; vs the single-SLM baseline: "
                     f"{_ci(full, 'degradation_f1_vs_c0')}; abstention "
                     f"{_f(full.get('abstention_rate_faulted'), 3)}"
                     + (f"; faithfulness loss vs C1 {_f(full.get('degradation_faithfulness_vs_c1'))}"
                        if full.get('degradation_faithfulness_vs_c1') is not None
                        and not (isinstance(full.get('degradation_faithfulness_vs_c1'), float)
                                 and math.isnan(full.get('degradation_faithfulness_vs_c1'))) else "")
                     + (" — *CI overlaps a neighbour; ranking against it is not supported*"
                        if r.get("indistinguishable_from_neighbour") else "") + ".")
        top = rk.iloc[0]
        if top.get("degradation_f1_vs_c1_significant") and not top.get("indistinguishable_from_neighbour"):
            L.append(f"\n**Answer (RQ1, {ds}):** class ({top.fault_class}) produces the largest "
                     f"measurable degradation, and it is separable from the next class.")
        else:
            L.append(f"\n**Answer (RQ1, {ds}):** the top-ranked class ({top.fault_class}) is not "
                     f"separable from its neighbour at 95% confidence; report the classes as a tier, "
                     f"not a strict ranking.")
        L.append("")

    # RQ2
    rq2 = _read(t / "rq2_hardening.csv")
    if rq2 is not None and len(rq2):
        L += ["### RQ2 — does GNN hardening recover the loss, and at what cost?"]
        verdicts = []
        for _, r in rq2.iterrows():
            r = r.to_dict()
            share = r.get("share_of_loss_recovered")
            meaningful = (r.get("recovery_significant") and r.get("recovery_delta_f1", 0) > 0
                          and share is not None and not (isinstance(share, float) and math.isnan(share))
                          and share >= MEANINGFUL_SHARE)
            verdicts.append(meaningful)
            L.append(f"- **Class ({r['fault_class']})**: recovery ΔF1 = "
                     f"{_f(r.get('recovery_delta_f1'))} [95% CI {_f(r.get('recovery_ci_low'))}, "
                     f"{_f(r.get('recovery_ci_high'))}]"
                     + f"; share of lost F1 recovered = {_f(share, 2)}; latency overhead "
                     f"{_f(r.get('latency_overhead_median_s'), 3)} s median "
                     f"({r.get('latency_source')}); false-isolation (healthy agents) = "
                     f"{_f(r.get('false_isolation_rate_hardened'))}; isolation precision "
                     f"{_f(r.get('isolation_precision_hardened'))}, exact recall "
                     f"{_f(r.get('isolation_recall_exact_hardened'))}"
                     + (" — **meaningful recovery**" if meaningful else "") + ".")
        n_ok = sum(bool(v) for v in verdicts)
        L.append("(Share of loss recovered is n/a where the fault caused no significant loss.)")
        L.append(f"\n**Answer (RQ2, {ds}):** meaningful recovery (≥{int(MEANINGFUL_SHARE*100)}% of "
                 f"lost F1, CI > 0) in {n_ok} of {len(verdicts)} fault classes.")
        L.append("")

    # detector + ablations
    hd = results / "hardening" / ds
    for f in sorted(hd.glob("detector_eval_*.json")) if hd.exists() else []:
        ev = json.loads(f.read_text())
        q = {k: ev.get(k, {}).get("test_overall") for k in ("gnn", "mlp", "heuristic")}
        if not all(q.values()):
            L.append(f"Detector ({ev['arch']}): no held-out test graphs were evaluated.")
            continue
        g, m, h = q["gnn"]["f1"], q["mlp"]["f1"], q["heuristic"]["f1"]
        L += [f"### Hardening detector ({ev['arch']}) on held-out test graphs",
              f"GNN F1 {_f(g)} (P {_f(q['gnn']['precision'])}, R {_f(q['gnn']['recall'])}, "
              f"false-isolation {_f(q['gnn']['false_isolation_rate_agent'])}); "
              f"MLP-no-edges F1 {_f(m)}; heuristic F1 {_f(h)}."]
        if g > max(m, h) + ABLATION_MARGIN:
            L.append("Message passing adds value over both ablations at this pipeline depth.")
        else:
            L.append("**Finding:** the GNN does not beat both ablations by more than "
                     f"{ABLATION_MARGIN} F1 — topology did not add value at this pipeline depth.")
        lofo = ev.get("leave_one_fault_out", {})
        if lofo:
            L.append("Leave-one-fault-class-out F1: " + ", ".join(
                f"({k}) {_f(v['f1'])}" for k, v in sorted(lofo.items())) + ".")
        loso = ev.get("leave_one_seed_out", {})
        if loso:
            L.append("Leave-one-seed-out F1: " + ", ".join(
                f"seed {k} {_f(v['f1'])}" for k, v in sorted(loso.items())) + ".")
        L.append("")

    # faithfulness validity
    kp = results / "faithfulness" / ds / "kappa.json"
    if kp.exists():
        k = json.loads(kp.read_text())
        L.append(f"Judge validity: Cohen's kappa vs your labels = {_f(k['kappa'])} on "
                 f"{k['n']} rationales.")
    elif (results / "faithfulness" / ds).exists():
        L.append("**Missing:** human spot-check kappa (fill human_sheet.csv, run --kappa).")

    win = _read(t / "windows_elliptic.csv")
    if win is not None and len(win):
        c1 = win[win.condition == "C1"]
        if len(c1) == 2:
            L.append(f"Elliptic drift: C1 F1 {_f(c1.iloc[0].f1_mean)} in steps 35–42 vs "
                     f"{_f(c1.iloc[1].f1_mean)} in 43–49 (dark-market shutdown).")
    L.append("")
    return L


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="ieee,elliptic")
    ap.add_argument("--results", default="results")
    ap.add_argument("--profile", default="final")
    args = ap.parse_args()
    results = Path(args.results)
    L = ["# Conclusions (auto-generated draft)", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} from results/tables and the score "
         "registry. Decision rules: effects need a 95% paired-bootstrap CI excluding 0; "
         "overlapping classes are a tier, not a ranking; meaningful recovery = ≥25% of lost "
         "F1 with CI > 0; GNN adds value only if it beats both ablations by > 0.02 F1.", ""]
    mock = False
    for ds in args.datasets.split(","):
        if (results / "tables" / ds).exists():
            L += conclude_dataset(results, ds)
            mock |= ds == "mock"
    L += ["## Scope (state with every number)",
          "Two public datasets (IEEE-CIS, Elliptic); four MAST-grounded benign fault classes "
          "injected synthetically; one 4B 4-bit-quantised model family; balanced case sets "
          "(absolute precision/PR-AUC are not operational rates; relative comparisons are valid "
          "because prevalence is constant across conditions). This is empirical evidence for "
          "this configuration, not a general law."]
    if args.profile != "final" and not mock:
        L.insert(2, f"> **{args.profile.upper()} PROFILE — small n, development run. Never report "
                    "these numbers; use them to debug and to check effect directions.**\n")
    if mock:
        L.insert(2, "> **MOCK DATA — these sentences exercise the generator only. Never report them.**\n")
    out = results / "CONCLUSIONS.md"
    out.write_text("\n".join(L) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
