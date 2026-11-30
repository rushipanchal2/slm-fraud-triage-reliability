"""Generate every experiment config from one table (run after editing this file).

  python configs/generate_configs.py

Writes configs/<dataset>/<name>_<dataset>.yaml (and configs/harness/<dataset>/ for profile `harness`).  Model identity is NOT copied
into each config: configs reference `model_ref: primary|secondary`, resolved at
run time from configs/models.yaml, so the digest lives in exactly one place.

Design matrix (proposal Table 3 + HB v3 §12):
  C0 / C1         clean set (2,000 cases)          3 seeds   + val run for threshold
  C2a-d           fault matrix (subset of clean)   3 seeds
  C2a-d val       validation cases                 2 seeds   (GNN training, seed hold-out)
  C3a-d           fault matrix + GNN               3 seeds
  O1 / O2a-d      orchestrator, all datasets       2 seeds   (was Plan B, IEEE only)
  G0 / G1         Gemma 3 4B robustness, C0 + C1   1 seed    (proposal §7.4)
"""
from __future__ import annotations

from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
FAULTS = "abcd"
SEEDS3, SEEDS2, SEED1 = [11, 22, 33], [11, 22], [11]


def conditions(ds: str, mock: bool = False):
    clean, test, val = (f"data/cases/{ds}_{s}.jsonl" for s in ("clean", "test", "val"))
    s3 = SEEDS2 if mock else SEEDS3
    C = []
    add = lambda name, **kw: C.append((name, kw))
    add("c0", condition="C0", topology="single", cases=clean, seeds=s3)
    add("c0val", condition="C0val", topology="single", cases=val, seeds=SEED1)
    add("c1", condition="C1", topology="linear", cases=clean, seeds=s3)
    add("c1val", condition="C1val", topology="linear", cases=val, seeds=SEED1)
    for f in FAULTS:
        fault = {"class": f, "rate": 0.5}
        add(f"c2{f}", condition=f"C2{f}", topology="linear", cases=test, seeds=s3, fault=fault)
        add(f"c2{f}val", condition=f"C2{f}val", topology="linear", cases=val, seeds=SEEDS2,
            fault=fault)
        add(f"c3{f}", condition=f"C3{f}", topology="linear", cases=test, seeds=s3, fault=fault,
            hardening="gnn", hardening_checkpoint=f"results/hardening/{ds}/gnn_sage.pt")
    if True:                                      # orchestrator on every dataset (decision 3 Oct)
        add("o1", condition="O1", topology="orchestrator", cases=test, seeds=SEEDS2)
        add("o1val", condition="O1val", topology="orchestrator", cases=val, seeds=SEED1)
        for f in FAULTS:
            add(f"o2{f}", condition=f"O2{f}", topology="orchestrator", cases=test,
                seeds=SEEDS2, fault={"class": f, "rate": 0.5})
    for name, cond, topo in (("g0", "G0", "single"), ("g1", "G1", "linear")):
        add(name, condition=cond, topology=topo, cases=test, seeds=SEED1, model_ref="secondary")
        add(name + "val", condition=cond + "val", topology=topo, cases=val, seeds=SEED1,
            model_ref="secondary")
    return C


def ds3_conditions(ds: str, mock: bool = False):
    """Profile `ds3` (PaySim; not run): the core matrix only -- C0, C1, C2a-d, C3a-d (+ val runs),
    no orchestrator and no Gemma; same seeds and fault rate as `final`."""
    return [(n, kw) for n, kw in conditions(ds, mock) if n[0] == "c"]


def harness_conditions(ds: str, mock: bool = False):
    """Profile `harness` (decision log 5 Oct; not run): same fault-matrix cases and fault seeds as
    C2/C3. Written to configs/harness/<ds>/ so the `final` audit and dashboard never see them."""
    test, val = (f"data/cases/{ds}_{s}.jsonl" for s in ("test", "val"))
    s3 = SEEDS2 if mock else SEEDS3
    C = []
    add = lambda name, **kw: C.append((name, kw))
    add("s1val", condition="S1val", topology="star", cases=val, seeds=SEED1)
    add("s1", condition="S1", topology="star", cases=test, seeds=s3)
    for f in FAULTS:
        add(f"s2{f}", condition=f"S2{f}", topology="star", cases=test, seeds=s3,
            fault={"class": f, "rate": 0.5})
    add("r1", condition="R1", topology="linear_guard", cases=test, seeds=s3, hardening="rule")
    for f in FAULTS:
        add(f"r2{f}", condition=f"R2{f}", topology="linear_guard", cases=test, seeds=s3,
            fault={"class": f, "rate": 0.5}, hardening="rule")
    for f in FAULTS:                              # O3 pairs with O2: same two seeds
        add(f"o3{f}", condition=f"O3{f}", topology="orchestrator_gnn", cases=test, seeds=SEEDS2,
            fault={"class": f, "rate": 0.5}, hardening="gnn",
            hardening_checkpoint=f"results/hardening/{ds}/gnn_sage.pt")
    return C


def main() -> None:
    n = 0
    for ds, root, conds in [(d, HERE / d, conditions) for d in ("ieee", "elliptic", "mock")] + \
                           [("paysim", HERE / "paysim", ds3_conditions)] + \
                           [(d, HERE / "harness" / d, harness_conditions) for d in ("ieee", "elliptic", "mock")]:
        d = root
        d.mkdir(parents=True, exist_ok=True)
        for old in d.glob("*.yaml"):
            old.unlink()
        for name, kw in conds(ds, mock=(ds == "mock")):
            cfg = {"condition": kw["condition"], "dataset": ds, "topology": kw["topology"],
                   "cases": kw["cases"], "model_ref": kw.get("model_ref", "primary"),
                   "fault": kw.get("fault", {"class": "none", "rate": 0.0}),
                   "hardening": kw.get("hardening", "none"), "seeds": kw["seeds"]}
            if "hardening_checkpoint" in kw:
                cfg["hardening_checkpoint"] = kw["hardening_checkpoint"]
            (d / f"{name}_{ds}.yaml").write_text(
                "# GENERATED by configs/generate_configs.py -- edit that file, not this one\n"
                + yaml.safe_dump(cfg, sort_keys=False))
            n += 1
    print(f"wrote {n} configs")


if __name__ == "__main__":
    main()
