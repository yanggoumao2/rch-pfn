"""V5-N1 manifests (scripts/make_system_groups_v5.py, configs/labutopia/v5): main, out-of-range dev, pilot."""
from __future__ import annotations

import ast
import json
import math
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = REPO_ROOT / "scripts"
V5 = REPO_ROOT / "configs" / "labutopia" / "v5"
CONFIG = V5 / "system_groups_v5.json"
FAMILIES = [f"fam-{x}" for x in "ABCDEFG"]


def _generate(out: Path, *extra) -> None:
    subprocess.run([sys.executable, str(SCRIPTS / "make_system_groups_v5.py"), "--config", str(CONFIG),
                    "--output", str(out / "main"), *map(str, extra)], check=True, capture_output=True, cwd=SCRIPTS)


def _load(out: Path, name: str) -> tuple[list[dict], list[dict], dict]:
    groups = json.loads((out / name / "system_groups.json").read_text())
    eps = json.loads((out / name / "episodes.json").read_text())
    return groups["groups"], eps["episodes"], eps["meta"]


@pytest.fixture(scope="module", params=["train-A-D", "train-A-E"])
def built(request, tmp_path_factory):
    out = tmp_path_factory.mktemp(request.param)
    _generate(out, "--dev", out / "dev", "--pilot", out / "pilot", "--layout", request.param)
    return request.param, out


def test_layouts_separate_training_and_out_of_range_families(built):
    layout_name, out = built
    config = json.loads(CONFIG.read_text())
    layout = config["layouts"][layout_name]
    groups, eps, meta = _load(out, "main")
    assert meta["layout"] == layout_name and meta["split_meaning"]["test-composition"] == "out_of_range_clearance"
    train, ood = layout["train_families"], layout["ood_families"]
    assert sorted(train + ood) == FAMILIES
    for split in ("train", "validation", "test-system"):
        assert {e["family"] for e in eps if e["split"] == split} == set(train)
    test = [e for e in eps if e["split"] == "test-composition"]
    assert {e["family"] for e in test} == set(ood)
    assert len(test) == 15 * layout["ood_test_groups_per_family"] * len(ood) == 180
    assert Counter(e["family"] for e in eps if e["split"] == "train") == {f: 15 * layout["per_train_family"]["train"] for f in train}
    # out of range means larger clearances than any training family, by at least 0.1 mm
    assert min(e["radial_clearance_mm"] for e in test) > max(e["radial_clearance_mm"] for e in eps if e["split"] == "train") + 0.1
    # dev: out-of-range families only, own group ids, never in the main manifest
    dev_groups, dev, _ = _load(out, "dev")
    assert {e["family"] for e in dev} == set(ood) and len(dev) == 15 * layout["ood_dev_groups_per_family"] * len(ood)
    assert not {g["system_group_id"] for g in dev_groups} & {g["system_group_id"] for g in groups}
    assert not {e["initial_pose_seed"] for e in dev} & {e["initial_pose_seed"] for e in eps}


def test_every_family_runs_on_its_v5_asset_with_the_common_wall(built):
    _, out = built
    config = json.loads(CONFIG.read_text())
    groups, _, _ = _load(out, "main")
    for g in groups:
        fam = config["families"][g["system_family_id"]]
        assert g["prepared_stage"] == f"{config['asset_root']}/{fam['asset']}/prepared.usda"
        assert g["params"]["liner_outer_diameter_m"] == config["liner_outer_diameter_m"] == 0.026
        assert g["params"]["liner_inner_diameter_m"] == fam["liner_inner_diameter_m"]
    for fam in config["families"].values():  # v2 lip-wall rule: bore/2 + 0.6 mm chamfer stays 0.5 mm inside the wall
        assert fam["liner_inner_diameter_m"] / 2 + 0.0006 < config["liner_outer_diameter_m"] / 2 - 0.0005


def test_episodes_keep_the_v4_distribution_and_structure(built):
    _, out = built
    config = json.loads(CONFIG.read_text())
    v4 = json.loads((REPO_ROOT / "configs" / "system_groups_v4.json").read_text())
    for key in ("shift_max_mm", "turn_max_deg", "hole_offset_max_mm", "friction_scale", "prefix_pair"):
        assert config["episodes"][key] == v4[key]
    region = config["episodes"]["heldout_composition"]
    assert region["turn_deg"] == v4["heldout_composition"]["turn_deg"]
    _, eps, _ = _load(out, "main")
    for e in eps:
        z = e["latent"]
        assert not (region["turn_deg"][0] <= z["rotor_turn_deg"] <= region["turn_deg"][1]
                    and region["friction_scale"][0] <= z["friction_scale"] <= region["friction_scale"][1])
        assert all(math.hypot(*z["hole_offset_uv_mm"][h]) <= 1.5 + 1e-6 for h in "ABC")
    assert set(Counter((e["system_group_id"], e["layer"]) for e in eps).values()) == {9, 2, 4}
    assert len((out / "main" / "runlist.txt").read_text().splitlines()) == len(eps)


def test_pilot_has_three_episodes_per_family_on_both_sides_of_the_knee(built):
    _, out = built
    _, eps, _ = _load(out, "main")
    _, pilot, _ = _load(out, "pilot")
    assert len(pilot) == 21
    assert Counter((e["family"], e["pilot_role"]) for e in pilot) == \
        {**{(f, "small"): 1 for f in FAMILIES}, **{(f, "large"): 2 for f in FAMILIES}}
    for e in pilot:
        ab = [math.hypot(*e["latent"]["hole_offset_uv_mm"][h]) for h in "AB"]
        assert max(ab) <= 0.4 if e["pilot_role"] == "small" else min(ab) >= 1.0
        assert e["touch_uv_mm"] == [[1.2, 0.0], [-1.2, 0.0], [0.0, 1.2], [0.0, -1.2]]
    assert not {e["initial_pose_seed"] for e in pilot} & {e["initial_pose_seed"] for e in eps}
    assert len(list((out / "pilot" / "cases").glob("*.json"))) == 21
    # reviewer 审-design-C2 P-1: no pilot episode runs on a test system (in range or out of range)
    # (dev groups carry the importer's test-composition label but live in their own manifest, never scored)
    main_groups = _load(out, "main")[0]
    test_groups = {g["system_group_id"] for g in main_groups if g["split"] in ("test-composition", "test-system")}
    dev_ids = {g["system_group_id"] for g in _load(out, "dev")[0]}
    train_ids = {g["system_group_id"] for g in main_groups if g["split"] == "train"}
    used = {e["system_group_id"] for e in pilot}
    assert not used & test_groups and used <= dev_ids | train_ids
    layout = json.loads(CONFIG.read_text())["layouts"][built[0]]
    for e in pilot:
        assert ("-d" in e["system_group_id"]) == (e["family"] in layout["ood_families"])


def test_build_script_and_query_take_families_from_the_config():
    for name in ("build_family_layers_v5.py", "query_liner_clearance.py"):
        source = (V5 / name).read_text()
        ast.parse(source)
        assert 'json.loads((HERE / "system_groups_v5.json").read_text())' in source
        assert "FAMILIES = {" not in source  # no second copy of the family table


def test_deterministic_and_refuses_an_unknown_layout(tmp_path):
    _generate(tmp_path / "a")
    _generate(tmp_path / "b")
    assert (tmp_path / "a" / "main" / "episodes.json").read_text() == (tmp_path / "b" / "main" / "episodes.json").read_text()
    with pytest.raises(subprocess.CalledProcessError):
        _generate(tmp_path / "c", "--layout", "train-A-B")
