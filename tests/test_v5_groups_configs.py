"""V5 run configs (configs/labutopia/v5/make_configs.py): names match the pipeline, seeds are paired, bases load."""
from __future__ import annotations

import importlib.util
import shutil
import subprocess
from pathlib import Path

import pytest

from rch_pfn.config import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
V5 = REPO_ROOT / "configs" / "labutopia" / "v5"
PIPELINE = REPO_ROOT / "scripts" / "mainline_v5.sh"


def _gen():
    spec = importlib.util.spec_from_file_location("v5_make_configs", V5 / "make_configs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _pipeline_order() -> list[str]:
    return subprocess.run(["bash", "-c", f"eval \"$(sed -n '/^ORDER=()/,/^add \"O5/p' {PIPELINE})\"; printf '%s\\n' \"${{ORDER[@]}}\""],
                          capture_output=True, text=True, check=True).stdout.split()


def _committed_layout() -> str:
    """The layout the committed run configs were written for (provisional until the pilot gate; the pipeline
    regenerates them for logs/mainline/v5/LAYOUT before training)."""
    return (V5 / "runs" / "V5-O1-s0.yaml").read_text().splitlines()[1].removeprefix("# layout: ")


def test_generated_runs_are_exactly_the_pipeline_runs_and_committed_files_match():
    g = _gen()
    names = [name for name, _, _ in g.runs()]
    assert sorted(names) == sorted(_pipeline_order()) and len(names) == 44
    layout = _committed_layout()
    for name, arm, i in g.runs():
        assert (V5 / "runs" / f"{name}.yaml").read_text() == g.config_text(arm, i, layout), name
    assert (V5 / "import.yaml").read_text() == g.IMPORT_TEXT
    assert sorted(p.stem for p in (V5 / "runs").glob("*.yaml")) == sorted(names)  # no stray run config


def test_seeds_are_paired_across_arms_and_fixed():
    g = _gen()
    assert g.TRAIN_SEEDS == [20261212, 20261213, 20261214, 20261215, 20261216]
    for name, _, i in g.runs():
        assert f"  seed: {g.TRAIN_SEEDS[i]}\n" in (V5 / "runs" / f"{name}.yaml").read_text()
        assert name.endswith(f"-s{i}")


def test_configs_load_on_the_method_bases_and_arms_differ_only_where_registered(tmp_path):
    """Load every run whose base exists, in a copy with the method base configs (O2, O3, O5 may still be missing)."""
    bases = REPO_ROOT / "configs" / "labutopia" / "v5base"
    if not (bases / "common.yaml").exists():
        pytest.skip("method base configs (configs/labutopia/v5base) not in this checkout yet")
    root = tmp_path / "labutopia"  # the whole tree: base chains reach v4 and r5
    shutil.copytree(REPO_ROOT / "configs" / "labutopia", root, ignore=shutil.ignore_patterns("__pycache__"))
    loaded = {name: load_config(root / "v5" / "runs" / f"{name}.yaml") for name, arm, _ in _gen().runs()
              if (bases / f"{arm}.yaml").exists()}
    for name in ("V5-M-s0", "V5-O1-s0", "V5-Bonly-s0", "V5-O4b-s0", "V5-Mwide-s0"):
        assert name in loaded, name
    d = {n: c.to_dict() for n, c in loaded.items()}
    # B-only = O1 + the evidence cut; Mwide = M + the wide prior; seed index 1 = seed index 0 + the seed
    o1, bo = d["V5-O1-s0"], d["V5-Bonly-s0"]
    assert o1["model"] == bo["model"] and bo["train"]["history_after_phase_occurrence"] == 2
    m, mw = d["V5-M-s0"], d["V5-Mwide-s0"]
    assert {k for k in m["model"] if m["model"][k] != mw["model"][k]} == {"clearance_prior_mm"}
    assert mw["model"]["clearance_prior_mm"] == [0.17, 1.50] and m["model"]["clearance_prior_mm"] == [0.17, 0.95]
    rng = _gen().readout_range(_committed_layout())
    for n, c in d.items():  # the prior-free read-out loads (validated by rch_pfn.config) in the one-pass family only
        arm = n.split("-")[1]
        assert c["model"]["clearance_readout_mm"] == (rng if arm in _gen().READOUT_ARMS else []), n
    m1 = d["V5-M-s1"]
    assert m1["model"] == m["model"] and m1["train"]["seed"] == 20261213
    imp = load_config(root / "v5" / "import.yaml").to_dict()
    recorder = [k for k in imp["model"] if k.startswith("recorder_")]
    assert "recorder_query_fractions" in recorder
    for c in d.values():  # the importer's fields (recorder layout and queries) are the same in every arm
        assert {k: c["model"][k] for k in recorder} == {k: imp["model"][k] for k in recorder}


def test_clearance_readout_only_in_the_one_pass_family_with_the_training_range():
    g = _gen()
    assert g.readout_range("train-A-E") == [0.245, 0.57] and g.readout_range("train-A-D") == [0.245, 0.445]
    for layout, rng in (("train-A-E", "[0.245, 0.57]"), ("train-A-D", "[0.245, 0.445]")):
        for _, arm, i in g.runs():
            text = g.config_text(arm, i, layout)
            if arm in ("O1", "O2", "O3", "O5", "Bonly"):
                assert f"  clearance_readout_mm: {rng}" in text, (arm, layout)
            else:
                assert arm in ("M", "Mwide", "O4", "O4b", "shared_read") and "clearance_readout" not in text
    with pytest.raises(SystemExit):
        g.readout_range("train-A-F")


def test_generator_reads_the_layout_file_and_check_mode(tmp_path):
    lay = tmp_path / "LAYOUT"
    lay.write_text("layout train-A-E\nmain data/x\n")
    gen = V5 / "make_configs.py"
    import sys
    run = [sys.executable, str(gen), "--layout-file", str(lay), "--check"]
    res = subprocess.run(run, capture_output=True, text=True)
    assert res.returncode == (0 if _committed_layout() == "train-A-E" else 1), res.stdout
    res = subprocess.run([sys.executable, str(gen), "--layout", _committed_layout(), "--check"], capture_output=True, text=True)
    assert res.returncode == 0, res.stdout
    assert "--check" in PIPELINE.read_text() and 'make_configs.py --layout "$lay"' in PIPELINE.read_text()
