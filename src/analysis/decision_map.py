"""Decision map T16 / F15 (pre-registered 5 Oct 2026, docs/decision_log.md, A25).

Which design to deploy as a function of the fault probability p, the latency value λ and the cost ratio ρ:

    EC_k(clean), EC_k(f) = π(1 − TPR)ρ + (1 − π)FPR          (src/eval/decision.py)
    EC_k(p) = (1 − p)·EC_k(clean) + p·Σ_f w_f·EC_k(f)
    L_k(p)  = (1 − p)·L_k(clean)  + p·Σ_f w_f·L_k(f)          (mean per-case latency_s from the rows)
    J_k     = EC_k(p) + λ·L_k(p);   winner = argmin_k J_k;   μ = 0 (tokens reported beside)

TPR/FPR at the design's clean-validation threshold. Clean rates come from the design's clean condition; for
safeguarded designs without a clean run (C3, O3) from the (case, seed) pairs of their fault conditions where
the harness injected nothing. Fault rates come from injected pairs only. Datasets are never pooled.
Uncertainty: paired cluster bootstrap over case IDs (2,000, seed 20261004) of ΔJ between the best and the
second-best design at each grid point: "winner" if the 95% CI excludes 0, else "tie". Descriptive, no verdict.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.eval.decision import Config, expected_error_cost

FAULTS = ("a", "b", "c", "d")
P_GRID = (0.0, 0.01, 0.02, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50)
P_FINE = tuple(np.round(np.arange(0, 0.501, 0.01), 2))
LAM_GRID = (0.0, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05)
RHOS = (5.0, 20.0, 50.0)
RHO_HEADLINE = 20.0
PI_SENSITIVITY = (0.01, 0.035, 0.10)
# headline π = true test-split prevalence (reference model metadata). Used only when that file is absent,
# and flagged as such: the values planned in STRENGTHENING_PLAN §4 (4 Oct), before any result.
PI_FALLBACK = {"ieee": 0.035, "elliptic": 0.02}
N_BOOT, SEED = 2000, 20261004

# design -> (clean condition or None, fault condition template); None clean = non-injected fault pairs
DESIGNS: Dict[str, Tuple[Optional[str], str]] = {
    "C1": ("C1", "C2{f}"),           # linear chain
    "C3": (None, "C3{f}"),           # linear + GNN watchdog
    "O": ("O1", "O2{f}"),            # chain + supervisor review
    "O3": (None, "O3{f}"),           # chain + review + GNN
    "S": ("S1", "S2{f}"),            # hub-and-spoke (harness)
    "R": ("R1", "R2{f}"),            # rule guard (harness)
}
LABELS = {"C1": "Linear chain (C1)", "C3": "Linear + GNN (C3)", "O": "Chain + supervisor review (O)",
          "O3": "Review + GNN (O3)", "S": "Hub-and-spoke (S)", "R": "Rule guard (R)"}
COLOURS = {"C1": "#00205B", "C3": "#2CD5C4", "O": "#F2A900", "O3": "#B04A7A", "S": "#7B4FA6", "R": "#4E8A2E"}


@dataclass
class Part:
    """Rows of one component (clean or one fault class) of a design: case ids, labels, predictions, latency."""
    cid: np.ndarray
    y: np.ndarray
    pred: np.ndarray
    lat: np.ndarray
    tokens: float = 0.0


@dataclass
class Design:
    name: str
    clean: Part
    faults: Dict[str, Part] = field(default_factory=dict)


def _part(rows: pd.DataFrame, thr: float) -> Optional[Part]:
    rows = rows.dropna(subset=["prob", "label"])
    if not len(rows) or rows["label"].nunique() < 2:
        return None
    tok = (rows.get("in_tok", 0).fillna(0) + rows.get("out_tok", 0).fillna(0)).mean() if "in_tok" in rows else 0.0
    return Part(rows["case_id"].astype(str).to_numpy(), rows["label"].astype(int).to_numpy(),
                (rows["prob"].astype(float).to_numpy() >= thr).astype(int),
                rows["latency_s"].astype(float).fillna(0).to_numpy(), float(tok))


def _injected(rows: pd.DataFrame) -> pd.Series:
    return rows["fault_injected"].fillna(False).astype(bool)


def build_designs(cases: pd.DataFrame, ds: str, thr: Dict[str, float]) -> Dict[str, Design]:
    """Every design complete for this dataset (clean part + all four fault classes)."""
    sub = cases[(cases.dataset == ds) & (cases.split == "test")]
    out: Dict[str, Design] = {}
    for name, (clean_c, tmpl) in DESIGNS.items():
        conds = [tmpl.format(f=f) for f in FAULTS]
        if any(c not in thr for c in conds) or not all((sub.condition == c).any() for c in conds):
            continue
        faults, nonfault = {}, []
        for f, c in zip(FAULTS, conds):
            r = sub[sub.condition == c]
            faults[f] = _part(r[_injected(r)], thr[c])
            nonfault.append((r[~_injected(r)], thr[c]))
        if clean_c is not None:
            if clean_c not in thr or not (sub.condition == clean_c).any():
                continue
            clean = _part(sub[sub.condition == clean_c], thr[clean_c])
        else:
            parts = [p for p in (_part(r, t) for r, t in nonfault) if p is not None]
            clean = Part(*(np.concatenate([getattr(p, k) for p in parts]) for k in ("cid", "y", "pred", "lat")),
                         float(np.mean([p.tokens for p in parts]))) if parts else None
        if clean is None or any(v is None for v in faults.values()):
            continue
        out[name] = Design(name, clean, faults)
    return out


# ------------------------------------------------------------------ rates and costs
def _rates(part: Part, w: Optional[Dict[str, np.ndarray]] = None) -> Tuple[float, float, float]:
    """TPR, FPR, mean latency; w = {"index": case id -> position, "counts": bootstrap multiplicity} (None = observed)."""
    if w is None:
        m = np.ones(len(part.y))
    else:
        key = id(part)
        if key not in w["pos"]:
            w["pos"][key] = np.array([w["index"][c] for c in part.cid])
        m = w["counts"][w["pos"][key]]
    pos, neg = m * (part.y == 1), m * (part.y == 0)
    tpr = (pos * part.pred).sum() / pos.sum() if pos.sum() else np.nan
    fpr = (neg * part.pred).sum() / neg.sum() if neg.sum() else np.nan
    lat = (m * part.lat).sum() / m.sum() if m.sum() else np.nan
    return tpr, fpr, lat


def design_rates(d: Design, w=None) -> List[Tuple[float, float, float]]:
    """[clean, fault a..d] -> (TPR, FPR, latency)."""
    return [_rates(d.clean, w)] + [_rates(p, w) for p in d.faults.values()]


def components_from_rates(rates, pi: float, rho: float) -> Tuple[float, float, float, float]:
    ec = [expected_error_cost(Config("", t, f, l), pi, rho) for t, f, l in rates]
    return ec[0], float(np.mean(ec[1:])), rates[0][2], float(np.mean([r[2] for r in rates[1:]]))


def components(d: Design, pi: float, rho: float, w=None) -> Tuple[float, float, float, float]:
    """(EC clean, mean-over-faults EC, latency clean, mean-over-faults latency) at equal fault weights."""
    return components_from_rates(design_rates(d, w), pi, rho)


def total(comp, p, lam):
    """J(p, λ) from components; broadcasts over numpy p / λ."""
    ec_c, ec_f, l_c, l_f = comp
    return (1 - p) * ec_c + p * ec_f + lam * ((1 - p) * l_c + p * l_f)


def single_fault_components(d: Design, f: str, pi: float, rho: float) -> Tuple[float, float, float, float]:
    tpr, fpr, l_c = _rates(d.clean)
    tf, ff, l_f = _rates(d.faults[f])
    return (expected_error_cost(Config("", tpr, fpr, l_c), pi, rho),
            expected_error_cost(Config("", tf, ff, l_f), pi, rho), l_c, l_f)


def breakeven_p(ca, cb, lam: float = 0.0) -> Optional[float]:
    """p in [0, 0.5] where J_A = J_B (J is linear in p), else None."""
    ja0, ja1 = total(ca, 0.0, lam), total(ca, 1.0, lam)
    jb0, jb1 = total(cb, 0.0, lam), total(cb, 1.0, lam)
    denom = (ja1 - ja0) - (jb1 - jb0)
    if abs(denom) < 1e-12:
        return None
    p = (jb0 - ja0) / denom
    return float(p) if 0.0 <= p <= 0.5 else None


def breakeven_lam(ca, cb, p: float) -> Optional[float]:
    d_ec = ((1 - p) * ca[0] + p * ca[1]) - ((1 - p) * cb[0] + p * cb[1])
    d_lat = ((1 - p) * cb[2] + p * cb[3]) - ((1 - p) * ca[2] + p * ca[3])
    if abs(d_lat) < 1e-9:
        return None
    lam = d_ec / d_lat
    return float(lam) if lam >= 0 else None


# ------------------------------------------------------------------ prevalence
def headline_prevalence(ds: str, baseline_dir: Optional[Path]) -> Tuple[float, str]:
    """True test-split prevalence from the reference metadata when recorded, else the planned value (flagged)."""
    if baseline_dir is not None:
        p = Path(baseline_dir) / f"lgbm_meta_{ds}.json"
        if p.exists():
            v = json.loads(p.read_text()).get("test_prevalence")
            if v:
                return float(v), "reference metadata (test split)"
    return PI_FALLBACK[ds], "planned value (STRENGTHENING_PLAN §4); test-split prevalence not recorded"


# ------------------------------------------------------------------ the map
def _boot_weights(designs: Dict[str, Design], n_boot: int, seed: int):
    ids = sorted(set().union(*[set(d.clean.cid) | set().union(*[set(p.cid) for p in d.faults.values()])
                               for d in designs.values()]))
    index, pos = {c: i for i, c in enumerate(ids)}, {}
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        counts = np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids)).astype(float)
        yield {"index": index, "pos": pos, "counts": counts}


def map_dataset(designs: Dict[str, Design], ds: str, pis: Dict[str, float], n_boot: int = N_BOOT,
                seed: int = SEED) -> pd.DataFrame:
    """Long table: one row per (ρ, π, p, λ) with winner, runner-up, ΔJ and its bootstrap CI."""
    names = sorted(designs)
    P, L = np.meshgrid(np.array(P_GRID), np.array(LAM_GRID), indexing="ij")
    obs, boots = {}, {}
    for (pl, pi) in pis.items():
        for rho in RHOS:
            obs[(pl, pi, rho)] = {k: components(designs[k], pi, rho) for k in names}
            boots[(pl, pi, rho)] = []
    if len(names) >= 2 and n_boot:
        for w in _boot_weights(designs, n_boot, seed):
            rates = {k: design_rates(designs[k], w) for k in names}      # once per draw, then every (π, ρ)
            for key in obs:
                _, pi, rho = key
                boots[key].append({k: components_from_rates(rates[k], pi, rho) for k in names})
    rows = []
    for (pl, pi, rho), comp in obs.items():
        J = np.stack([total(comp[k], P, L) for k in names])          # design × p × λ
        order = np.argsort(J, axis=0)
        for i, p in enumerate(P_GRID):
            for j, lam in enumerate(LAM_GRID):
                best = names[order[0, i, j]]
                second = names[order[1, i, j]] if len(names) > 1 else None
                r = {"dataset": ds, "rho": rho, "pi_label": pl, "pi": pi, "p": p, "lambda": lam,
                     "winner": best, "J_winner": float(J[order[0, i, j], i, j]), "runner_up": second}
                if second is not None:
                    r["delta_J"] = float(J[order[1, i, j], i, j] - J[order[0, i, j], i, j])
                    d = [total(b[second], p, lam) - total(b[best], p, lam) for b in boots[(pl, pi, rho)]]
                    d = np.array([x for x in d if np.isfinite(x)])
                    lo, hi = (np.percentile(d, [2.5, 97.5]) if len(d) else (np.nan, np.nan))
                    r.update(ci_low=float(lo), ci_high=float(hi),
                             call=("winner" if len(d) and (lo > 0 or hi < 0) else "tie"))
                else:
                    r.update(delta_J=np.nan, ci_low=np.nan, ci_high=np.nan, call="only design")
                rows.append(r)
    return pd.DataFrame(rows)


def breakevens(designs: Dict[str, Design], ds: str, pi: float) -> pd.DataFrame:
    names = sorted(designs)
    rows = []
    for rho in RHOS:
        comp = {k: components(designs[k], pi, rho) for k in names}
        for a_i, a in enumerate(names):
            for b in names[a_i + 1:]:
                rows.append({"dataset": ds, "rho": rho, "pi": pi, "A": a, "B": b,
                             "p* (λ=0)": breakeven_p(comp[a], comp[b]),
                             "λ* (p=0)": breakeven_lam(comp[a], comp[b], 0.0),
                             "λ* (p=0.10)": breakeven_lam(comp[a], comp[b], 0.10),
                             "λ* (p=0.50)": breakeven_lam(comp[a], comp[b], 0.50)})
    return pd.DataFrame(rows)


def single_class_winners(designs: Dict[str, Design], ds: str, pi: float) -> pd.DataFrame:
    """Sensitivity: fault mix = one class only (ρ = 20, headline π)."""
    names = sorted(designs)
    rows = []
    for f in FAULTS:
        comp = {k: single_fault_components(designs[k], f, pi, RHO_HEADLINE) for k in names}
        for p in P_GRID:
            for lam in LAM_GRID:
                J = {k: total(comp[k], p, lam) for k in names}
                rows.append({"dataset": ds, "fault mix": f"only {f}", "p": p, "lambda": lam,
                             "winner": min(J, key=J.get)})
    return pd.DataFrame(rows)


def costs_table(designs: Dict[str, Design], ds: str, pi: float) -> pd.DataFrame:
    rows = []
    for k, d in sorted(designs.items()):
        tpr, fpr, lat = _rates(d.clean)
        row = {"dataset": ds, "design": LABELS[k], "TPR clean": tpr, "FPR clean": fpr,
               "latency clean (s)": lat, "tokens/case clean": d.clean.tokens, "n clean": len(d.clean.y)}
        for f, part in d.faults.items():
            t, fp, la = _rates(part)
            row.update({f"TPR {f}": t, f"FPR {f}": fp, f"latency {f}": la})
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ cross-profile rows
ROW_COLS = ["dataset", "condition", "seed", "case_id", "label", "prob", "fault_injected", "latency_s",
            "in_tok", "out_tok", "split"]
ROWS_FILE = "decision_map_rows.csv.gz"


def design_conditions() -> set:
    return {c for clean, tmpl in DESIGNS.values() for c in ([clean] if clean else []) +
            [tmpl.format(f=f) for f in FAULTS]}


def export_rows(cases: pd.DataFrame, out: Path) -> Optional[Path]:
    """The `final` rows the decision map needs (test split, design conditions only), committed with the analysis so
    the `harness` analysis can build the full map without the `final` results folder (parquet is not committed)."""
    sub = cases[cases.condition.isin(design_conditions()) & (cases.split == "test")]
    if not len(sub):
        return None
    p = Path(out) / ROWS_FILE
    p.parent.mkdir(parents=True, exist_ok=True)
    sub[[c for c in ROW_COLS if c in sub]].to_csv(p, index=False)
    return p


def with_final(cases: pd.DataFrame, thr: Dict[str, Dict[str, float]], datasets: List[str], root: Path
               ) -> Tuple[pd.DataFrame, Dict[str, Dict[str, float]]]:
    """Add the committed `final` rows + thresholds (designs C1, C3, O) to another profile's cases."""
    from src.analysis.load import thresholds as thr_of
    p = Path(root) / "thesis_results" / "final" / "analysis" / ROWS_FILE
    if not p.exists():
        return cases, thr
    fin = pd.read_csv(p, dtype={"case_id": str})
    fin = fin[fin.dataset.isin(datasets) & ~fin.condition.isin(set(cases.condition))]
    merged = {d: {**thr_of(Path(root) / "thesis_results" / "final", d), **thr.get(d, {})} for d in datasets}
    return pd.concat([cases, fin], ignore_index=True), merged


# ------------------------------------------------------------------ entry points
def compute(cases: pd.DataFrame, thresholds: Dict[str, Dict[str, float]], datasets: List[str],
            baseline_dir: Optional[Path] = None, n_boot: int = N_BOOT) -> Dict[str, object]:
    out: Dict[str, object] = {"designs": {}, "long": [], "be": [], "single": [], "costs": [], "pi": {}}
    for ds in datasets:
        designs = build_designs(cases, ds, thresholds.get(ds, {}))
        if len(designs) < 2:
            continue
        pi, src = headline_prevalence(ds, baseline_dir)
        out["designs"][ds] = designs
        out["pi"][ds] = (pi, src)
        pis = {"headline": pi, **{f"{v:g}": v for v in PI_SENSITIVITY}}
        out["long"].append(map_dataset(designs, ds, pis, n_boot))
        out["be"].append(breakevens(designs, ds, pi))
        out["single"].append(single_class_winners(designs, ds, pi))
        out["costs"].append(costs_table(designs, ds, pi))
    return out


def tables(cases: pd.DataFrame, thresholds: Dict[str, Dict[str, float]], datasets: List[str],
           baseline_dir: Optional[Path] = None, n_boot: int = N_BOOT, res: Optional[Dict] = None) -> Dict:
    res = res or compute(cases, thresholds, datasets, baseline_dir, n_boot)
    if not res["long"]:
        return {}
    long = pd.concat(res["long"], ignore_index=True)
    head = long[(long.pi_label == "headline")]
    cell = lambda r: r["winner"] if r["call"] != "tie" else f"tie {r['winner']}/{r['runner_up']}"
    piv = (head.assign(cell=head.apply(cell, axis=1))
           .pivot_table(index=["dataset", "rho", "p"], columns="lambda", values="cell", aggfunc="first")
           .reset_index())
    piv.columns = [c if isinstance(c, str) else f"λ={c:g}" for c in piv.columns]
    designs = ", ".join(f"{ds}: {', '.join(sorted(d))}" for ds, d in res["designs"].items())
    pis = "; ".join(f"{ds} π = {v:.3f} ({s})" for ds, (v, s) in res["pi"].items())
    fin = "" if any(k in d for d in res["designs"].values() for k in ("S", "R", "O3")) else \
        " `final`-only map (harness designs not available yet)."
    return {
        "T16": (piv, "Decision map: design with the lowest expected cost J = EC(p) + λ·latency per fault probability "
                     f"p and latency value λ (false-alarm units per second); 'tie' = bootstrap CI of ΔJ includes 0. "
                     f"Designs {designs}; {pis}; equal fault mix; pre-registered 5 Oct.{fin}"),
        "T16b": (pd.concat(res["be"], ignore_index=True),
                 "Break-even fault probability p* (λ = 0; reported in [0, 0.5]) and latency value λ* per design pair."),
        "T16c": (long, "Decision map, every grid point with ΔJ (runner-up − winner) and its paired cluster bootstrap "
                       "95% CI; π headline and sensitivity values."),
        "T16d": (pd.concat(res["single"], ignore_index=True)
                 .pivot_table(index=["dataset", "fault mix", "p"], columns="lambda", values="winner",
                              aggfunc="first").reset_index()
                 .rename(columns=lambda c: c if isinstance(c, str) else f"λ={c:g}"),
                 "Decision map sensitivity: single-class fault mixes (ρ = 20, headline π)."),
        "T16e": (pd.concat(res["costs"], ignore_index=True),
                 "Decision-map inputs: TPR/FPR at the clean-validation threshold and mean latency per design, clean "
                 "and per fault class (injected pairs only); tokens per case reported, not costed (μ = 0)."),
    }


def figures(res: Dict, out: Path, banner: str = "") -> Dict[str, str]:
    """F15_<ds> (ρ = 20) and F15_<ds>_rho5 / _rho50 (appendix): winner over p (fine grid) × λ."""
    if not res.get("designs"):
        return {}
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    made = {}
    for ds, designs in res["designs"].items():
        pi = res["pi"][ds][0]
        names = sorted(designs)
        for rho in RHOS:
            comp = {k: components(designs[k], pi, rho) for k in names}
            P, L = np.meshgrid(np.array(P_FINE), np.arange(len(LAM_GRID)), indexing="ij")
            J = np.stack([total(comp[k], P, np.array(LAM_GRID)[L]) for k in names])
            win = np.argmin(J, axis=0)
            fig, ax = plt.subplots(figsize=(6.4, 3.6))
            cmap = ListedColormap([COLOURS[k] for k in names])
            ax.imshow(win.T, origin="lower", aspect="auto", cmap=cmap, vmin=-0.5, vmax=len(names) - 0.5,
                      extent=(-0.005, 0.505, -0.5, len(LAM_GRID) - 0.5), interpolation="nearest")
            for j in range(len(LAM_GRID)):                    # direct labels: design code at each run start
                prev = None
                for i, p in enumerate(P_FINE):
                    k = win[i, j]
                    if k != prev:
                        ax.text(p + 0.004, j, names[k], va="center", ha="left", fontsize=7,
                                color="white" if names[k] in ("C1", "S", "O3", "R") else "#14213D")
                        prev = k
            ax.set_yticks(range(len(LAM_GRID)), [f"{v:g}" for v in LAM_GRID])
            ax.set_xlabel("fault probability p")
            ax.set_ylabel("latency value λ (per s)")
            ax.set_title(f"{ds}: lowest expected cost (ρ = {rho:g}, π = {pi:.3f})", fontsize=9, loc="left")
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.legend(handles=[Patch(color=COLOURS[k], label=LABELS[k]) for k in names], fontsize=7,
                      loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
            if banner:
                fig.text(0.99, 0.995, banner, ha="right", va="top", fontsize=7, color="#C8102E")
            fig.tight_layout()
            name = f"F15_{ds}" + ("" if rho == RHO_HEADLINE else f"_rho{rho:g}")
            for ext, kw in (("png", {"dpi": 300}), ("svg", {})):
                fig.savefig(out / f"{name}.{ext}", **kw)
            plt.close(fig)
            made[name] = (f"Decision map on {ds}: design with the lowest expected cost over fault probability p and "
                          f"latency value λ (ρ = {rho:g}; ties in T16)")
    return made
