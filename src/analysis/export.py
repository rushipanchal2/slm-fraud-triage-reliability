"""Thesis exports: tables T1-T9 (csv/md/tex), FINDINGS.md, SCORECARD.md, RESULTS_DRAFT.md,
INDEX.md, deck/slides_15_17.json, findings.json, scorecard.csv, run_quality.json.

RESULTS_DRAFT.md is scaffolding (structure + numbers); the prose must be rewritten by the student.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

RQ_ORDER = ["RQ0", "RQ1", "RQ2", "Topology", "Validity", "Robustness", "Drift", "Generalisation"]
RQ_TITLES = {"RQ0": "Clean detection: single vs composed", "RQ1": "RQ1: which faults hurt most",
             "RQ2": "RQ2: does GNN hardening recover", "Topology": "Linear vs orchestrator",
             "Validity": "Judge validity", "Robustness": "Backbone robustness",
             "Drift": "Temporal drift (Elliptic)", "Generalisation": "Consistency across datasets"}
ICON = {"SUPPORTED": "✅", "NOT SUPPORTED": "❌", "INCONCLUSIVE": "⚪", "DESCRIPTIVE": "ℹ️"}


# ------------------------------------------------------------------ formatting
def _num(x, nd=3):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "—"
    if isinstance(x, (bool,)):
        return "yes" if x else "no"
    if isinstance(x, (int,)):
        return str(x)
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(_num(r[c]).replace("|", "/") for c in cols) + " |")
    return "\n".join(lines) + "\n"


def tex_table(df: pd.DataFrame, caption: str, label: str) -> str:
    esc = lambda s: (str(s).replace("\\", "\\textbackslash{}").replace("&", "\\&").replace("%", "\\%")
                     .replace("_", "\\_").replace("#", "\\#").replace("Δ", "$\\Delta$")
                     .replace("—", "--").replace("−", "-"))
    cols = list(df.columns)
    out = ["\\begin{table}[ht]", "\\centering", "\\small", f"\\caption{{{esc(caption)}}}",
           f"\\label{{{label}}}", "\\begin{tabular}{" + "l" * len(cols) + "}", "\\hline",
           " & ".join(esc(c) for c in cols) + " \\\\", "\\hline"]
    for _, r in df.iterrows():
        out.append(" & ".join(esc(_num(r[c])) for c in cols) + " \\\\")
    out += ["\\hline", "\\end{tabular}", "\\end{table}"]
    return "\n".join(out) + "\n"


def _ci(f: Dict) -> str:
    if f.get("estimate") is None:
        return "—"
    if f.get("ci_low") is None:
        return _num(f["estimate"])
    return f"{f['estimate']:+.3f} [{f['ci_low']:+.3f}, {f['ci_high']:+.3f}]"


# ------------------------------------------------------------------ tables
def build_tables(results: Path, datasets: List[str], findings: List[Dict], score: pd.DataFrame,
                 quality: Dict) -> Dict[str, tuple]:
    T: Dict[str, tuple] = {}
    # T1 summary per condition (test split, mean ± sd across seeds)
    rows = []
    for ds in datasets:
        p = Path(results) / "tables" / ds / "summary.csv"
        if not p.exists():
            continue
        s = pd.read_csv(p)
        s = s[s["seed"].astype(str) == "MEAN_SD"]
        for _, r in s.iterrows():
            ms = lambda k: (f"{r[k + '_mean']:.3f} ± {r[k + '_sd']:.3f}"
                            if pd.notna(r.get(k + "_mean")) else "—")
            rows.append({"dataset": ds, "condition": r["condition"], "PR-AUC": ms("pr_auc"), "F1": ms("f1"),
                         "precision": ms("precision"), "recall": ms("recall"),
                         "parse-fail": _num(r.get("parse_fail_rate_mean")),
                         "calls/case": _num(r.get("calls_per_case_mean"), 2)})
    T["T1"] = (pd.DataFrame(rows), "Detection per condition (mean ± SD across seeds; clean-validation thresholds).")

    def fx(base, cols):
        out = []
        for f in findings:
            if f["base"] in base:
                row = {"id": f["id"], "dataset": f["dataset"], "verdict": f["verdict"], "estimate [95% CI]": _ci(f)}
                for c in cols:
                    row[c] = f.get(c)
                if "p_holm" in f:
                    row["p (Holm)"] = f.get("p_holm")
                out.append(row)
        return pd.DataFrame(out)
    T["T2"] = (fx(["H2", "H3"], ["p", "n"]), "Fault impact on the linear pipeline (ΔF1 vs C1) and impact tiers.")
    T["T3"] = (fx(["H4"], ["share", "f1_clean", "f1_faulted", "f1_hardened", "n"]),
               "Recovery by GNN hardening (share of lost F1 recovered; ΔF1 C3 − C2).")
    t4 = fx(["H7", "H8", "H9"], ["latency_baseline", "latency_comparison", "calls_baseline", "calls_comparison", "n"])
    T["T4"] = (t4, "Linear vs orchestrator: clean detection, recovery under faults, cost.")
    T["T5"] = (fx(["H10", "H11"], ["n"]), "Faithfulness under faults and judge validity (κ).")
    T["T6"] = (fx(["H5", "H6"], ["precision", "n"]), "GNN detector vs ablations and agent isolation (held-out graphs).")
    cols = ["dataset", "design", "detection", "robustness", "recovery", "faithfulness", "latency_s",
            "calls_per_case", "pareto_front", "composite_sensitivity"]
    T["T7"] = (score[[c for c in cols if c in score]] if len(score) else pd.DataFrame(),
               "Design scorecard (95% CIs in scorecard.csv; composite = sensitivity only).")
    T["T8"] = (pd.DataFrame([quality]), "Run quality (from the automatic audit).")
    T["T9"] = (pd.DataFrame([{"id": f["id"], "dataset": f["dataset"], "rq": f["rq"], "verdict": f["verdict"],
                              "estimate [95% CI]": _ci(f)} for f in findings]),
               "All pre-registered hypotheses and verdicts.")
    return T


def write_tables(T: Dict[str, tuple], out: Path, banner: str) -> None:
    d = out / "tables"
    d.mkdir(parents=True, exist_ok=True)
    for name, (df, cap) in T.items():
        df.to_csv(d / f"{name}.csv", index=False)
        (d / f"{name}.md").write_text((f"> {banner}\n\n" if banner else "") + f"**{name}.** {cap}\n\n" + md_table(df))
        (d / f"{name}.tex").write_text((f"% {banner}\n" if banner else "") + tex_table(df, cap, f"tab:{name.lower()}"))


# ------------------------------------------------------------------ documents
def findings_md(findings: List[Dict], banner: str, counts: Dict) -> str:
    L = [f"> **{banner}**", ""] if banner else []
    L += ["# Findings: pre-registered hypotheses", "",
          "Rules: `configs/hypotheses.yaml` (committed before results). "
          + ", ".join(f"{ICON[k]} {k} {v}" for k, v in counts.items() if v), ""]
    for rq in RQ_ORDER:
        fs = [f for f in findings if f["rq"] == rq]
        if not fs:
            continue
        L += [f"## {RQ_TITLES[rq]}", ""]
        for f in fs:
            holm = f" (Holm p = {f['p_holm']:.3f})" if isinstance(f.get("p_holm"), float) and not math.isnan(f["p_holm"]) else ""
            L.append(f"- {ICON[f['verdict']]} **{f['id']}** · {f['dataset']} · **{f['verdict']}**: "
                     f"{f['question']} {f['detail']}{holm} _Evidence: {f['evidence']}._")
        L.append("")
    return "\n".join(L)


def scorecard_md(score: pd.DataFrame, quality: Dict, banner: str) -> str:
    L = [f"> **{banner}**", ""] if banner else []
    L += ["# Scorecard", "", "Dimensions with 95% bootstrap CIs; ranks share a number when CIs overlap the "
          "tier leader; **Pareto front** = no other design is at least as good on every dimension and "
          "better on one. The composite is an equal-weight min-max sensitivity check, **not** the headline.", ""]
    for ds in score["dataset"].unique() if len(score) else []:
        s = score[score.dataset == ds]
        L += [f"## {ds}", ""]
        rows = []
        for _, r in s.iterrows():
            cell = lambda d: (f"{r[d]:.3f} [{r[d + '_ci_low']:.3f}, {r[d + '_ci_high']:.3f}] (#{int(r[d + '_rank'])})"
                              if pd.notna(r[d]) and pd.notna(r.get(d + "_ci_low")) and pd.notna(r.get(d + "_rank"))
                              else (f"{r[d]:.3f}" if pd.notna(r[d]) else "—"))
            rows.append({"design": r["design"] + (" *" if r["pareto_front"] else ""),
                         "detection": cell("detection"), "robustness": cell("robustness"),
                         "recovery": cell("recovery"), "faithfulness": cell("faithfulness"),
                         "latency (s)": cell("latency_s"), "calls/case": _num(r["calls_per_case"], 2),
                         "composite (sens.)": _num(r["composite_sensitivity"], 1)})
        L += [md_table(pd.DataFrame(rows)), "`*` = Pareto front.", ""]
    L += ["## Run quality", "", md_table(pd.DataFrame([quality]))]
    return "\n".join(L)


def results_draft(findings: List[Dict], figs: Dict, banner: str, quality: Dict, datasets: List[str]) -> str:
    by = lambda bases: [f for f in findings if f["base"] in bases]
    sent = lambda fs: "\n".join(f"- [{f['verdict']}] {f['id']} ({f['dataset']}): {f['detail']}" for f in fs) or "- (no results yet)"
    fig = lambda pref: ", ".join(sorted(k for k in figs if k.split("_")[0] == pref)) or "(not available)"
    L = [f"> **{banner}**", ""] if banner else []
    L += ["# Chapter 5 — Results (DRAFT SKELETON)", "",
          "> Generated from the numbers. **Rewrite every sentence in your own words**; keep the numbers and "
          "the figure/table references. Do not add claims that are not in FINDINGS.md.", "",
          "## 5.1 Run overview", "",
          f"- Datasets: {', '.join(datasets)}. Audit verdict: {quality.get('audit_verdict')}; run quality "
          f"{quality.get('quality_score')} / 100; parse-fail {_num(quality.get('parse_fail_rate'))}; "
          f"{quality.get('n_rows')} case × seed rows (Table T8).", "",
          "## 5.2 Clean detection: does composition help? (Figure F2, Table T1)", "", sent(by(["H1"])), "",
          "## 5.3 RQ1: fault-to-impact (Figures F3, F8; Tables T2, T5)", "", sent(by(["H2", "H3", "H10"])), "",
          "## 5.4 RQ2: GNN hardening (Figures F4–F7; Tables T3, T6)", "", sent(by(["H4", "H5", "H6"])), "",
          "## 5.5 Linear vs orchestrator (Figures F4, F5, F9; Table T4)", "", sent(by(["H7", "H8", "H9"])), "",
          "## 5.6 Validity, robustness and drift (Figures F11, F12; Table T5)", "", sent(by(["H11", "H12", "H13"])), "",
          "## 5.7 Consistency and overall scorecard (Figures F13, F14; Tables T7, T9)", "", sent(by(["H14"])),
          "", "## Figure list", ""]
    L += [f"- **{k}**: {v}" for k, v in sorted(figs.items())]
    return "\n".join(L) + "\n"


def deck_json(findings: List[Dict], figs: Dict, datasets: List[str], banner: str) -> Dict:
    def pick(bases, n=4):
        fs = [f for f in findings if f["base"] in bases and f["verdict"] != "INCONCLUSIVE"] or \
             [f for f in findings if f["base"] in bases]
        return [f"{f['id']} ({f['dataset']}): {f['verdict'].lower()} — {f['detail']}" for f in fs[:n]]
    first = lambda pref: next((f"figures/{k}.png" for k in sorted(figs) if k.split("_")[0] == pref), None)
    return {"banner": banner, "source": "thesis_results/<profile>/analysis (generated)",
            "slides": [
                {"id": "results-rq0", "title": "Clean detection and topology",
                 "bullets": pick(["H1", "H7"]), "figure": first("F2")},
                {"id": "results-rq1", "title": "RQ1: which faults hurt most",
                 "bullets": pick(["H2", "H3", "H10"]), "figure": first("F3")},
                {"id": "results-rq2", "title": "RQ2: recovery: GNN vs orchestrator",
                 "bullets": pick(["H4", "H5", "H8"]), "figure": first("F4")}]}


def index_md(out: Path, figs: Dict, skipped: Dict, T: Dict, banner: str, meta: Dict) -> str:
    L = [f"> **{banner}**", ""] if banner else []
    L += ["# Analysis outputs", "", f"Profile `{meta['profile']}` · datasets {', '.join(meta['datasets'])} · "
          f"generated {meta['generated']} · hypotheses `configs/hypotheses.yaml` v{meta['hypotheses_version']}", "",
          "| File | What it is |", "|---|---|",
          "| `FINDINGS.md` / `findings.json` | Every pre-registered hypothesis with verdict, estimate, 95% CI, evidence |",
          "| `SCORECARD.md` / `scorecard.csv` | Design scorecard, ranks, Pareto front, run quality |",
          "| `RESULTS_DRAFT.md` | Chapter 5 skeleton (rewrite in your own words) |",
          "| `tables/T*.csv/.md/.tex` | Thesis tables |", "| `figures/F*.png/.svg` | Thesis figures (300 dpi) |",
          "| `deck/slides_15_17.json` | Content for deck results slides |",
          "| `cases.parquet` | Tidy per-case table for further analysis |", "| `run_quality.json` | Run quality |", "",
          "## Tables", ""]
    L += [f"- **{k}**: {cap}" for k, (_, cap) in T.items()]
    L += ["", "## Figures", ""] + [f"- **{k}**: {v}" for k, v in sorted(figs.items())]
    if skipped:
        L += ["", "## Not produced or excluded (inputs missing or incomplete)", ""] + [f"- {k}: {v}" for k, v in sorted(skipped.items())]
    return "\n".join(L) + "\n"


def write_all(out: Path, findings: List[Dict], score: pd.DataFrame, quality: Dict, figs: Dict,
              skipped: Dict, T: Dict, banner: str, meta: Dict, counts: Dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    clean = [{k: v for k, v in f.items() if not k.startswith("_")} for f in findings]
    (out / "findings.json").write_text(json.dumps({"meta": meta, "banner": banner, "counts": counts,
                                                   "findings": clean}, indent=1, default=str))
    score.to_csv(out / "scorecard.csv", index=False)
    (out / "run_quality.json").write_text(json.dumps(quality, indent=2, default=str))
    write_tables(T, out, banner)
    (out / "FINDINGS.md").write_text(findings_md(clean, banner, counts))
    (out / "SCORECARD.md").write_text(scorecard_md(score, quality, banner))
    (out / "RESULTS_DRAFT.md").write_text(results_draft(clean, figs, banner, quality, meta["datasets"]))
    (out / "deck").mkdir(exist_ok=True)
    (out / "deck" / "slides_15_17.json").write_text(json.dumps(deck_json(clean, figs, meta["datasets"], banner), indent=2))
    (out / "INDEX.md").write_text(index_md(out, figs, skipped, T, banner, meta))
