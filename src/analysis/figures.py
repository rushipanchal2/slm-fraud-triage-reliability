"""Thesis figures F1-F14 (numbering fixed in docs/ANALYSIS_PIPELINE_PLAN.md §5).

LJMU palette, PNG (300 dpi) + SVG. Per-dataset figures are named F<n>_<dataset>; F1 and F14
are overall. A figure whose inputs are missing is skipped and listed as skipped (never faked).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from src.analysis.load import rows_of, thresholds

NAVY, TEAL, GREY, INK, RED, AMBER = "#00205B", "#2CD5C4", "#DBE2E9", "#14213D", "#C8102E", "#F2A900"
DESIGN_COLOURS = {"Single": GREY, "Linear": NAVY, "Linear+GNN": TEAL, "Orchestrator": AMBER}
VERDICT_COLOURS = {"SUPPORTED": TEAL, "NOT SUPPORTED": RED, "INCONCLUSIVE": GREY, "DESCRIPTIVE": "#9AA6BB"}
FAULTS = ["a", "b", "c", "d"]
FAULT_NAMES = {"a": "a: under-specified prompt", "b": "b: dropped/lossy message",
               "c": "c: corrupted risk score", "d": "d: justifier skipped"}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "font.size": 9, "axes.edgecolor": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.bbox": "tight"})
    return plt


class Figures:
    def __init__(self, cases: pd.DataFrame, results: Path, findings: List[Dict],
                 score: pd.DataFrame, out: Path, banner: str = ""):
        self.df, self.results, self.findings, self.score = cases, Path(results), findings, score
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.banner = banner
        self.plt = _plt()
        self.made: Dict[str, str] = {}
        self.skipped: Dict[str, str] = {}

    # ------------------------------------------------------------ utils
    def _save(self, fig, name, caption):
        if self.banner:
            fig.text(0.99, 0.995, self.banner, ha="right", va="top", fontsize=7, color=RED)
        for ext, kw in (("png", {"dpi": 300}), ("svg", {})):
            fig.savefig(self.out / f"{name}.{ext}", **kw)
        self.plt.close(fig)
        self.made[name] = caption

    def _skip(self, name, why):
        self.skipped[name] = why

    def _find(self, base, ds):
        return [f for f in self.findings if f["base"] == base and f["dataset"] == ds]

    def _rows(self, ds, cond):
        return rows_of(self.df, ds, cond)

    # ------------------------------------------------------------ figures
    def f1_designs(self):
        plt = self.plt
        fig, ax = plt.subplots(figsize=(7.2, 3.0))
        ax.axis("off")
        lanes = [("Single SLM (C0)", ["SLM"]), ("Linear (C1 / C2 / C3)", ["Detector", "Risk", "Justifier"]),
                 ("Orchestrator (O1 / O2)", ["Detector", "Risk", "Justifier", "Hub review"])]
        for li, (name, boxes) in enumerate(lanes):
            y = 2.2 - li * 1.0
            ax.text(0.0, y, name, va="center", fontsize=9, weight="bold", color=NAVY)
            for bi, b in enumerate(boxes):
                x = 3.0 + bi * 1.6
                ax.add_patch(plt.Rectangle((x, y - 0.25), 1.3, 0.5, color=TEAL if b == "Hub review" else NAVY))
                ax.text(x + 0.65, y, b, ha="center", va="center", color="white", fontsize=8)
                if bi:
                    ax.annotate("", (x, y), (x - 0.3, y), arrowprops=dict(arrowstyle="->", color=INK))
        ax.text(3.0, -0.75, "Faults injected between agents: a prompt · b message · c risk score · d justifier skipped. "
                "GNN hardening (C3) inspects the message graph and re-runs one agent.", fontsize=7.5, color=INK)
        ax.set_xlim(0, 10)
        ax.set_ylim(-1, 2.7)
        self._save(fig, "F1", "Pipeline designs and fault injection points.")

    def f2_pr_curves(self, ds):
        from sklearn.metrics import precision_recall_curve
        conds = [c for c in ("C0", "C1", "O1") if self._rows(ds, c)]
        if not conds:
            return self._skip(f"F2_{ds}", "no clean runs")
        fig, ax = self.plt.subplots(figsize=(4.2, 3.4))
        for c, col in zip(conds, (GREY, NAVY, AMBER)):
            r = self._rows(ds, c)
            p, rc, _ = precision_recall_curve([x["label"] for x in r], [x["prob"] for x in r])
            ax.plot(rc, p, color=col, lw=1.6, label=c)
        ax.set_xlabel("recall"); ax.set_ylabel("precision"); ax.legend(frameon=False)
        ax.set_title(f"Clean detection: precision–recall ({ds})")
        self._save(fig, f"F2_{ds}", f"Precision–recall curves of the clean conditions on {ds} (all seeds pooled).")

    def f3_fault_impact(self, ds):
        rows = [f for f in self._find("H2", ds) if f.get("estimate") is not None]
        if not rows:
            return self._skip(f"F3_{ds}", "no H2 estimates")
        fig, ax = self.plt.subplots(figsize=(4.8, 3.0))
        y = np.arange(len(rows))
        est = np.array([r["estimate"] for r in rows])
        err = np.array([[r["estimate"] - r["ci_low"] for r in rows], [r["ci_high"] - r["estimate"] for r in rows]])
        cols = [VERDICT_COLOURS[r["verdict"]] for r in rows]
        ax.barh(y, est, color=cols, xerr=err, ecolor=INK, capsize=3)
        ax.set_yticks(y, [FAULT_NAMES.get(r["fault"], r["fault"]) for r in rows])
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_xlabel("ΔF1 vs clean linear pipeline (95% CI)")
        ax.set_title(f"Fault impact (RQ1, {ds})")
        self._save(fig, f"F3_{ds}", f"Change in F1 per fault class relative to C1 on {ds}; bars coloured by verdict.")

    def f4_recovery(self, ds):
        h4 = {f["fault"]: f for f in self._find("H4", ds) if f.get("f1_faulted") is not None}
        if not h4:
            return self._skip(f"F4_{ds}", "no recovery estimates")
        thr = thresholds(self.results, ds)
        from src.eval.metrics import detection_metrics

        def f1(cond, ids):
            r = [x for x in self._rows(ds, cond) if x["case_id"] in ids]
            return detection_metrics([x["label"] for x in r], [x["prob"] for x in r], thr.get(cond, .5))["f1"] if r else None
        fig, ax = self.plt.subplots(figsize=(4.8, 3.0))
        for i, flt in enumerate(FAULTS):
            if flt not in h4:
                continue
            ids = {x["case_id"] for x in self._rows(ds, f"C2{flt}")}
            vals = {"C1": h4[flt]["f1_clean"], "C2": h4[flt]["f1_faulted"], "C3": h4[flt]["f1_hardened"],
                    "O2": f1(f"O2{flt}", ids)}
            ax.plot([vals["C2"], vals["C3"]], [i + .1, i + .1], color=TEAL, lw=2)
            if vals["O2"] is not None:
                ax.plot([vals["C2"], vals["O2"]], [i - .1, i - .1], color=AMBER, lw=2)
                ax.scatter(vals["O2"], i - .1, color=AMBER, zorder=3, label="orchestrator O2" if i == 0 else None)
            ax.scatter(vals["C2"], i, color=RED, zorder=3, label="faulted C2" if i == 0 else None)
            ax.scatter(vals["C3"], i + .1, color=TEAL, zorder=3, label="GNN C3" if i == 0 else None)
            ax.scatter(vals["C1"], i, color=NAVY, marker="|", s=200, zorder=3, label="clean C1" if i == 0 else None)
        ax.set_yticks(range(len(FAULTS)), [FAULT_NAMES[f] for f in FAULTS])
        ax.set_xlabel("F1")
        ax.legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
        ax.set_title(f"Recovery from faults ({ds})")
        self._save(fig, f"F4_{ds}", f"F1 under each fault (C2), after GNN hardening (C3) and with the orchestrator (O2) on {ds}.")

    def f5_recovery_latency(self, ds):
        pts = []
        for flt in FAULTS:
            base = self._rows(ds, f"C2{flt}")
            if not base:
                continue
            lb = np.median([r["latency_s"] for r in base])
            for cond, col, f in (("C3", TEAL, "H4"), ("O2", AMBER, "H8")):
                r = self._rows(ds, f"{cond}{flt}")
                h4 = [x for x in self._find("H4", ds) if x["fault"] == flt]
                if not r or not h4 or h4[0].get("f1_faulted") is None:
                    continue
                from src.eval.metrics import detection_metrics
                thr = thresholds(self.results, ds).get(f"{cond}{flt}", .5)
                f1 = detection_metrics([x["label"] for x in r], [x["prob"] for x in r], thr)["f1"]
                pts.append((np.median([x["latency_s"] for x in r]) - lb, f1 - h4[0]["f1_faulted"], col, f"{cond}{flt}"))
        if not pts:
            return self._skip(f"F5_{ds}", "no hardened/orchestrator runs")
        fig, ax = self.plt.subplots(figsize=(4.4, 3.2))
        for x, y, c, lab in pts:
            ax.scatter(x, y, color=c)
            ax.annotate(lab, (x, y), textcoords="offset points", xytext=(4, 3), fontsize=7)
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_xlabel("median latency overhead vs C2 (s/case)"); ax.set_ylabel("ΔF1 vs C2")
        ax.set_title(f"Recovery vs latency ({ds})")
        self._save(fig, f"F5_{ds}", f"Recovered F1 against added latency per fault class on {ds} (teal GNN, amber orchestrator).")

    def f6_isolation(self, ds):
        agents = ["detector", "risk", "justifier", "none"]
        panels = []
        for cond, col, title in (("C3", "isolated_agent", "GNN (C3)"), ("O2", "reinvoked_agent", "Orchestrator (O2)")):
            sub = self.df[(self.df.dataset == ds) & self.df.condition.isin([f"{cond}{f}" for f in FAULTS])]
            if len(sub):
                inj = np.where(sub.fault_injected.fillna(False).astype(bool), sub.fault_agent.fillna("none"), "none")
                flag = sub[col].fillna("none").replace("", "none")
                m = pd.crosstab(pd.Categorical(inj, agents), pd.Categorical(flag, agents), dropna=False)
                panels.append((title, m))
        if not panels:
            return self._skip(f"F6_{ds}", "no hardened/orchestrator runs")
        fig, axes = self.plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3.2))
        axes = np.atleast_1d(axes)
        for ax, (title, m) in zip(axes, panels):
            v = m.values.astype(float)
            ax.imshow(v, cmap="Blues")
            ax.set_xticks(range(4), agents, rotation=30); ax.set_yticks(range(4), agents)
            for i in range(4):
                for j in range(4):
                    ax.text(j, i, int(v[i, j]), ha="center", va="center", fontsize=7,
                            color="white" if v[i, j] > v.max() / 2 else INK)
            ax.set_xlabel("flagged / re-run"); ax.set_ylabel("injected"); ax.set_title(title)
        self._save(fig, f"F6_{ds}", f"Which agent was flagged versus which agent was faulted on {ds} (case × seed counts).")

    def f7_ablation(self, ds):
        bars = []
        for arch in ("sage", "gcn"):
            p = self.results / "hardening" / ds / f"detector_eval_{arch}.json"
            if p.exists():
                d = json.loads(p.read_text())
                for k in ("gnn", "mlp", "heuristic"):
                    if k in d:
                        bars.append((f"{arch.upper()}" if k == "gnn" else f"{k} ({arch})", d[k]["test_overall"]["f1"]))
        if not bars:
            return self._skip(f"F7_{ds}", "no detector evaluation")
        bars = list(dict.fromkeys(bars))
        fig, ax = self.plt.subplots(figsize=(4.4, 2.8))
        ax.bar(range(len(bars)), [b[1] for b in bars], color=[TEAL if b[0] in ("SAGE", "GCN") else GREY for b in bars])
        ax.set_xticks(range(len(bars)), [b[0] for b in bars], rotation=20)
        ax.set_ylabel("fault-detection F1 (held-out graphs)"); ax.set_ylim(0, 1)
        ax.set_title(f"GNN vs ablations ({ds})")
        self._save(fig, f"F7_{ds}", f"Fault-detection F1 of the GNN detectors and ablations on held-out test graphs ({ds}).")

    def f8_faithfulness(self, ds):
        vals = []
        for c in ["C0", "C1"] + [f"C2{f}" for f in FAULTS] + [f"C3{f}" for f in FAULTS] + ["O1"] + [f"O2{f}" for f in FAULTS]:
            p = self.results / "faithfulness" / ds / f"{c}.json"
            if p.exists():
                v = [s["faithfulness"] for s in json.loads(p.read_text()).get("per_case", []) if not s.get("empty")]
                if v:
                    v = np.array(v, float)
                    rng = np.random.default_rng(1)
                    d = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(500)]
                    vals.append((c, v.mean(), *np.percentile(d, [2.5, 97.5])))
        if not vals:
            return self._skip(f"F8_{ds}", "no faithfulness scores")
        fig, ax = self.plt.subplots(figsize=(6.0, 2.8))
        x = np.arange(len(vals))
        m = np.array([v[1] for v in vals])
        ax.bar(x, m, yerr=[m - [v[2] for v in vals], [v[3] for v in vals] - m], capsize=2,
               color=[NAVY if v[0].startswith("C") else AMBER for v in vals], ecolor=INK)
        ax.set_xticks(x, [v[0] for v in vals], rotation=45); ax.set_ylim(0, 1)
        ax.set_ylabel("claim-level faithfulness"); ax.set_title(f"Faithfulness under faults ({ds})")
        self._save(fig, f"F8_{ds}", f"Claim-level faithfulness per condition on {ds} (bootstrap 95% CI).")

    def f9_latency(self, ds):
        groups = [("Single", ["C0"]), ("Linear", ["C1"] + [f"C2{f}" for f in FAULTS]),
                  ("Linear+GNN", [f"C3{f}" for f in FAULTS]), ("Orchestrator", ["O1"] + [f"O2{f}" for f in FAULTS])]
        data = [(n, [r["latency_s"] for c in cs for r in self._rows(ds, c)]) for n, cs in groups]
        data = [(n, v) for n, v in data if v]
        if not data:
            return self._skip(f"F9_{ds}", "no latency")
        fig, ax = self.plt.subplots(figsize=(4.6, 3.0))
        bp = ax.boxplot([v for _, v in data], showfliers=False, patch_artist=True)
        for patch, (n, _) in zip(bp["boxes"], data):
            patch.set_facecolor(DESIGN_COLOURS[n])
        ax.set_xticks(range(1, len(data) + 1), [n for n, _ in data])
        ax.set_ylabel("pipeline latency per case (s)")
        ax.set_title(f"Latency by design ({ds}; concurrent runs)")
        self._save(fig, f"F9_{ds}", f"Per-case pipeline latency by design on {ds} (concurrent run; the sequential benchmark is in T4).")

    def f10_calibration(self, ds):
        conds = [c for c in ("C0", "C1", "O1") if self._rows(ds, c)]
        if not conds:
            return self._skip(f"F10_{ds}", "no clean runs")
        fig, ax = self.plt.subplots(figsize=(3.8, 3.4))
        ax.plot([0, 1], [0, 1], color=GREY, ls="--", lw=1)
        for c, col in zip(conds, (GREY, NAVY, AMBER)):
            r = self._rows(ds, c)
            p, y = np.array([x["prob"] for x in r]), np.array([x["label"] for x in r])
            bins = np.clip((p * 10).astype(int), 0, 9)
            xs = [p[bins == b].mean() for b in range(10) if (bins == b).any()]
            ys = [y[bins == b].mean() for b in range(10) if (bins == b).any()]
            brier = float(np.mean((p - y) ** 2))
            ax.plot(xs, ys, marker="o", color=col, lw=1.4, label=f"{c} (Brier {brier:.3f})")
        ax.set_xlabel("predicted fraud probability"); ax.set_ylabel("observed fraud rate")
        ax.legend(frameon=False, fontsize=7); ax.set_title(f"Calibration — exploratory ({ds})")
        self._save(fig, f"F10_{ds}", f"Reliability diagram of the clean conditions on {ds} (exploratory).")

    def f11_drift(self, ds):
        h = self._find("H13", ds)
        if not h or h[0].get("estimate") is None:
            return self._skip(f"F11_{ds}", "Elliptic only / not enough cases")
        thr = thresholds(self.results, ds).get("C1", .5)
        from src.eval.metrics import detection_metrics
        r = self._rows(ds, "C1")
        out = []
        for name, lo, hi in (("35–42", 35, 42), ("43–49", 43, 49)):
            w = [x for x in r if x.get("time_key") is not None and lo <= float(x["time_key"]) <= hi]
            if w:
                out.append((name, detection_metrics([x["label"] for x in w], [x["prob"] for x in w], thr)["f1"]))
        fig, ax = self.plt.subplots(figsize=(3.4, 2.8))
        ax.bar([o[0] for o in out], [o[1] for o in out], color=[NAVY, TEAL])
        ax.set_ylabel("F1 (C1)"); ax.set_ylim(0, 1); ax.set_title("Elliptic temporal drift")
        self._save(fig, f"F11_{ds}", f"Linear-pipeline F1 in two time windows on {ds}; Δ with CI in FINDINGS (H13).")

    def f12_backbone(self, ds):
        from src.eval.metrics import detection_metrics
        thr = thresholds(self.results, ds)
        pairs = [("single", "C0", "G0"), ("linear", "C1", "G1")]
        vals = []
        for name, q, g in pairs:
            rg = self._rows(ds, g)
            if not rg:
                continue
            ids = {x["case_id"] for x in rg}
            rq = [x for x in self._rows(ds, q) if x["case_id"] in ids]
            m = lambda r, c: detection_metrics([x["label"] for x in r], [x["prob"] for x in r], thr.get(c, .5))["pr_auc"]
            vals.append((name, m(rq, q) if rq else float("nan"), m(rg, g)))
        if not vals:
            return self._skip(f"F12_{ds}", "no Gemma runs")
        fig, ax = self.plt.subplots(figsize=(3.8, 2.8))
        x = np.arange(len(vals))
        ax.bar(x - .18, [v[1] for v in vals], .36, color=NAVY, label="Qwen3-4B")
        ax.bar(x + .18, [v[2] for v in vals], .36, color=TEAL, label="Gemma 3 4B")
        ax.set_xticks(x, [v[0] for v in vals]); ax.set_ylim(0, 1); ax.set_ylabel("PR-AUC (same cases)")
        ax.legend(frameon=False, fontsize=7); ax.set_title(f"Backbone robustness ({ds})")
        self._save(fig, f"F12_{ds}", f"PR-AUC of single and linear designs with two backbones on the same {ds} cases.")

    def f13_scorecard(self, ds):
        s = self.score[self.score.dataset == ds]
        if s.empty:
            return self._skip(f"F13_{ds}", "no scorecard")
        dims = [("detection", "higher"), ("robustness", "higher"), ("recovery", "higher"),
                ("faithfulness", "higher"), ("latency_s", "lower")]
        m = np.full((len(s), len(dims)), np.nan)
        for j, (d, sense) in enumerate(dims):
            col = s[d].astype(float).values
            rng = np.nanmax(col) - np.nanmin(col) if np.isfinite(col).any() else np.nan
            n = (col - np.nanmin(col)) / rng if rng and np.isfinite(rng) else np.where(np.isfinite(col), 1.0, np.nan)
            m[:, j] = 1 - n if sense == "lower" else n
        fig, ax = self.plt.subplots(figsize=(5.2, 2.6))
        ax.imshow(np.ma.masked_invalid(m), cmap="GnBu", vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(len(dims)), [d.replace("_s", "") for d, _ in dims])
        ax.set_yticks(range(len(s)), [f"{d}{' *' if p else ''}" for d, p in zip(s.design, s.pareto_front)])
        for i in range(len(s)):
            for j, (d, _) in enumerate(dims):
                v = s.iloc[i][d]
                ax.text(j, i, "—" if pd.isna(v) else f"{v:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if np.isfinite(m[i, j]) and m[i, j] > 0.6 else INK)
        ax.set_title(f"Scorecard ({ds}); * = Pareto front", pad=12)
        self._save(fig, f"F13_{ds}", f"Design scorecard on {ds}: colour = relative position per dimension, * = not dominated (Pareto front).")

    def f14_verdicts(self):
        ids = list(dict.fromkeys(f["id"] for f in self.findings))
        dss = list(dict.fromkeys(f["dataset"] for f in self.findings))
        if not ids:
            return self._skip("F14", "no findings")
        grid = {(f["id"], f["dataset"]): f["verdict"] for f in self.findings}
        fig, ax = self.plt.subplots(figsize=(1.4 + 1.1 * len(dss), 0.22 * len(ids) + 1))
        for i, h in enumerate(ids):
            for j, d in enumerate(dss):
                v = grid.get((h, d))
                if v:
                    ax.add_patch(self.plt.Rectangle((j, i), 1, 1, color=VERDICT_COLOURS[v]))
        ax.set_xlim(0, len(dss)); ax.set_ylim(len(ids), 0)
        ax.set_xticks(np.arange(len(dss)) + .5, dss); ax.set_yticks(np.arange(len(ids)) + .5, ids, fontsize=7)
        handles = [self.plt.Rectangle((0, 0), 1, 1, color=c) for c in VERDICT_COLOURS.values()]
        ax.legend(handles, VERDICT_COLOURS.keys(), fontsize=6, frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
        ax.set_title("Pre-registered hypotheses: verdicts")
        self._save(fig, "F14", "Verdict of every pre-registered hypothesis per dataset.")

    def all(self, datasets: List[str]) -> Dict:
        self.f1_designs()
        for ds in datasets:
            for fn in (self.f2_pr_curves, self.f3_fault_impact, self.f4_recovery, self.f5_recovery_latency,
                       self.f6_isolation, self.f7_ablation, self.f8_faithfulness, self.f9_latency,
                       self.f10_calibration, self.f11_drift, self.f12_backbone, self.f13_scorecard):
                name = f"{fn.__name__.split('_')[0].upper()}_{ds}"
                try:
                    fn(ds)
                except Exception as exc:                 # one bad figure must not stop the rest
                    self._skip(name, f"error: {type(exc).__name__}: {exc}")
        self.f14_verdicts()
        return {"made": self.made, "skipped": self.skipped}
