"""Scale-test manifest (scripts/make_system_groups_v4_scaletest.py) and the v4 generator it reuses.

Needs the frozen v4 manifest: data/system-groups-v4-20261210 under the repository, or the directory
in RCH_V4_MANIFEST; skipped without it (it is not in the repository).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = REPO_ROOT / "scripts"
V4 = Path(os.environ.get("RCH_V4_MANIFEST", REPO_ROOT / "data" / "system-groups-v4-20261210"))
CONFIG = REPO_ROOT / "configs" / "labutopia" / "v4scale" / "scaletest.json"
needs_v4 = pytest.mark.skipif(not (V4 / "episodes.json").exists(), reason="frozen v4 manifest not available")


def _run(script: str, *args) -> str:
    return subprocess.run([sys.executable, str(SCRIPTS / script), *map(str, args)], check=True,
                          capture_output=True, text=True, cwd=SCRIPTS).stdout


@needs_v4
def test_v4_generator_still_reproduces_the_frozen_manifest_byte_for_byte(tmp_path):
    # the v3 base groups are the v4 groups renamed back (make_system_groups_v4.main renames v3- to v4-)
    groups = json.loads((V4 / "system_groups.json").read_text())
    v3 = []
    for g in groups["groups"]:
        g = dict(g)
        g["system_group_id"] = g.pop("base_group_id")
        v3.append(g)
    base = tmp_path / "v3"
    base.mkdir()
    (base / "system_groups.json").write_text(json.dumps({"groups": v3}))
    config = tmp_path / "v4.json"
    config.write_text(json.dumps(json.loads((V4 / "episodes.json").read_text())["meta"]["config"]))
    out = tmp_path / "out"
    _run("make_system_groups_v4.py", "--config", config, "--base", base, "--output", out)
    frozen_meta = json.loads((V4 / "episodes.json").read_text())["meta"]["base"]
    for name in ("episodes.json", "system_groups.json"):
        mine = (out / name).read_text().replace(json.dumps(str(base)), json.dumps(frozen_meta))
        assert mine == (V4 / name).read_text(), name
    assert (out / "runlist.txt").read_bytes() == (V4 / "runlist.txt").read_bytes()
    for case in (V4 / "cases").glob("*.json"):
        assert (out / "cases" / case.name).read_bytes() == case.read_bytes()


@needs_v4
def test_scaletest_follows_the_v4_test_design_with_fresh_draws(tmp_path):
    out = tmp_path / "st"
    _run("make_system_groups_v4_scaletest.py", "--base", V4, "--config", CONFIG, "--output", out)
    new = json.loads((out / "episodes.json").read_text())
    base = json.loads((V4 / "episodes.json").read_text())["episodes"]
    eps = new["episodes"]
    assert new["meta"]["base_test_episodes_reproduced"] == 90 and len(eps) == 90
    tests = [e for e in base if e["split"] in ("test-system", "test-composition")]
    # same groups, splits and layers per group; nothing shared with the v4 episodes
    assert Counter((e["system_group_id"], e["split"], e["layer"]) for e in eps) == \
        Counter((e["system_group_id"], e["split"], e["layer"]) for e in tests)
    assert not {e["initial_pose_seed"] for e in eps} & {e["initial_pose_seed"] for e in base}
    assert all(e["episode_id"].rsplit("-", 1)[1].startswith("t") for e in eps)
    # 3 test-system groups x (1 direction + 2 prefix pairs); partners share start seed and friction;
    # the held-out combination appears only in test-composition
    pairs: dict[str, list[dict]] = {}
    for e in eps:
        for p in e["pair_ids"]:
            pairs.setdefault(p, []).append(e)
    assert len(pairs) == 9 and all(len(v) == 2 for v in pairs.values())
    for a, b in pairs.values():
        assert a["initial_pose_seed"] == b["initial_pose_seed"]
        assert a["latent"]["friction_scale"] == b["latent"]["friction_scale"]
    region = new["meta"]["base_config"]["heldout_composition"]
    for e in eps:
        held = (region["turn_deg"][0] <= e["latent"]["rotor_turn_deg"] <= region["turn_deg"][1]
                and region["friction_scale"][0] <= e["latent"]["friction_scale"] <= region["friction_scale"][1])
        assert held == (e["split"] == "test-composition")
    assert len(list((out / "cases").glob("*.json"))) == 90
    assert len((out / "runlist.txt").read_text().splitlines()) == 90
    # deterministic
    again = tmp_path / "st2"
    _run("make_system_groups_v4_scaletest.py", "--base", V4, "--config", CONFIG, "--output", again)
    assert (again / "episodes.json").read_text() == (out / "episodes.json").read_text()


@needs_v4
def test_scaletest_refuses_the_v4_seed(tmp_path):
    config = json.loads(CONFIG.read_text())
    config["seed"] = json.loads((V4 / "episodes.json").read_text())["meta"]["config"]["seed"]
    path = tmp_path / "c.json"
    path.write_text(json.dumps(config))
    with pytest.raises(subprocess.CalledProcessError):
        _run("make_system_groups_v4_scaletest.py", "--base", V4, "--config", path, "--output", tmp_path / "x")


@needs_v4
def test_scaletest_refuses_to_repeat_a_used_episode_and_exclude_leaves_draws_unchanged(tmp_path):
    plain = tmp_path / "plain"
    _run("make_system_groups_v4_scaletest.py", "--base", V4, "--config", CONFIG, "--output", plain)
    drawn = json.loads((plain / "episodes.json").read_text())["episodes"]
    # an unrelated used manifest: the draws (cases, runlist, episodes) do not change
    other = tmp_path / "other"
    other.mkdir()
    (other / "episodes.json").write_text(json.dumps({"episodes": [{"initial_pose_seed": -1, "case_sha256": "x"}]}))
    checked = tmp_path / "checked"
    _run("make_system_groups_v4_scaletest.py", "--base", V4, "--config", CONFIG, "--output", checked, "--exclude", other)
    assert json.loads((checked / "episodes.json").read_text())["episodes"] == drawn
    assert (checked / "runlist.txt").read_bytes() == (plain / "runlist.txt").read_bytes()
    for case in (plain / "cases").glob("*.json"):
        assert (checked / "cases" / case.name).read_bytes() == case.read_bytes()
    # a used manifest sharing one start seed (or one case): refused, nothing written
    for clash in ({"initial_pose_seed": drawn[5]["initial_pose_seed"], "case_sha256": "x"},
                  {"initial_pose_seed": -1, "case_sha256": drawn[7]["case_sha256"]}):
        (other / "episodes.json").write_text(json.dumps({"episodes": [clash]}))
        out = tmp_path / f"refused-{clash['initial_pose_seed']}"
        with pytest.raises(subprocess.CalledProcessError):
            _run("make_system_groups_v4_scaletest.py", "--base", V4, "--config", CONFIG, "--output", out, "--exclude", other)
        assert not out.exists()


@needs_v4
def test_new_unseen_groups_are_fresh_systems_with_v4_test_episodes(tmp_path):
    config = REPO_ROOT / "configs" / "labutopia" / "v4scale"
    _run("make_system_groups_v4_scaletest.py", "--base", V4, "--config", config / "scaletest.json", "--output", tmp_path / "st")
    _run("make_system_groups_v4_scaletest.py", "--base", V4, "--config", config / "scalenew.json",
         "--output", tmp_path / "sn", "--exclude", tmp_path / "st")
    groups = json.loads((tmp_path / "sn" / "system_groups.json").read_text())["groups"]
    eps = json.loads((tmp_path / "sn" / "episodes.json").read_text())["episodes"]
    base = json.loads((V4 / "system_groups.json").read_text())["groups"]
    new = [g for g in groups if g.get("new_unseen_group")]
    assert groups[:len(base)] == base and len(new) == 6
    assert Counter(g["system_family_id"] for g in new) == {"fam-A": 2, "fam-B": 2, "fam-C": 2}
    by_family = {g["system_family_id"]: g for g in base}
    for g in new:  # a v4 family's stage and bore, fresh parameters
        ref = by_family[g["system_family_id"]]
        assert (g["prepared_stage"], g["params"]["liner_inner_diameter_m"]) == (ref["prepared_stage"], ref["params"]["liner_inner_diameter_m"])
        assert g["group_hash_sha256"] not in {b["group_hash_sha256"] for b in base}
    assert len(eps) == 90 and {e["split"] for e in eps} == {"test-system"}
    assert Counter(e["system_group_id"] for e in eps) == {g["system_group_id"]: 15 for g in new}
    assert Counter(e["layer"] for e in eps) == {"probe": 54, "prefix_pair": 24, "direction_pair": 12}
    used = json.loads((V4 / "episodes.json").read_text())["episodes"] + \
        json.loads((tmp_path / "st" / "episodes.json").read_text())["episodes"]
    assert not {e["initial_pose_seed"] for e in eps} & {e["initial_pose_seed"] for e in used}
    assert len(list((tmp_path / "sn" / "cases").glob("*.json"))) == 90
