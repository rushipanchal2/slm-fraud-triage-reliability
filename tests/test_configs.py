"""V4: every generated config and every profile is well-formed, so a typo fails CI, not a Kaggle session."""
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = sorted(p for p in (ROOT / "configs").glob("*/*.yaml"))
PROFILES = yaml.safe_load((ROOT / "configs" / "profiles.yaml").read_text())
MODELS = yaml.safe_load((ROOT / "configs" / "models.yaml").read_text())
STAGES = ["data", "valclean", "pilot", "clean", "faults", "hardening", "hardened", "latency",
          "faithfulness", "report", "planb", "gemma", "hdata", "star", "guard", "o3"]
TOPOLOGIES = {"single", "linear", "orchestrator"}
CASE_SPLITS = {"clean", "test", "val"}


def test_configs_exist():
    assert len(CONFIGS) >= 26 * 3


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: f"{p.parent.name}/{p.stem}")
def test_config_schema(path):
    c = yaml.safe_load(path.read_text())
    ds = path.parent.name
    for k in ("condition", "dataset", "topology", "cases", "seeds"):
        assert k in c, f"missing {k}"
    assert c["dataset"] == ds
    assert path.stem == f"{c['condition'].lower()}_{ds}", "file name must match condition_dataset"
    assert c["topology"] in TOPOLOGIES
    assert c.get("model_ref", "primary") in MODELS or c.get("model")
    split = Path(c["cases"]).stem.split("_")[-1]
    assert Path(c["cases"]).name.startswith(ds + "_") and split in CASE_SPLITS
    if c["condition"].endswith("val"):
        assert split == "val", "validation conditions read the validation case set"
    assert isinstance(c["seeds"], list) and c["seeds"] and all(isinstance(s, int) for s in c["seeds"])
    fault = c.get("fault") or {}
    assert fault.get("class", "none") in ("none", "a", "b", "c", "d")
    if fault.get("class", "none") != "none":
        assert 0.0 < float(fault.get("rate", 0.5)) <= 1.0
    cond = c["condition"]
    if cond.startswith(("C2", "C3", "O2")):
        assert fault.get("class") == cond[2], "fault class must match the condition letter"
    if cond.startswith("C3"):
        assert c.get("hardening") == "gnn"
    else:
        assert c.get("hardening", "none") == "none"


@pytest.mark.parametrize("name", sorted(PROFILES))
def test_profile_schema(name):
    p = PROFILES[name]
    for k in ("datasets", "results", "cases_dir", "stages", "n_clean", "n_test", "n_val", "workers"):
        assert k in p, f"{name}: missing {k}"
    assert set(p["stages"]) <= set(STAGES), f"{name}: unknown stage"
    for ds in p["datasets"].split(","):
        assert (ROOT / p.get("config_dir", "configs") / ds).is_dir(), f"{name}: no configs for {ds}"
    assert p.get("prompt_set", "v1") in ("v1", "v2") and p.get("serial", "v1") in ("v1", "v2")
    if name == "final":
        assert p["cases_dir"].startswith(p["results"] + "/"), "final case sets must persist with results"
