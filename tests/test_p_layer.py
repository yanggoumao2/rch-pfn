"""Physics-layer tooling: the protocol v2.2 manifest extension and the resample rule."""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from collections import defaultdict

import pytest
from fixtures import REPO_ROOT

SCRIPTS = REPO_ROOT / "scripts"


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _episodes(manifest) -> list[dict]:
    return json.loads((manifest / "episodes.json").read_text())["episodes"]


@pytest.fixture(scope="module")
def manifests(tmp_path_factory):
    root = tmp_path_factory.mktemp("groups")
    for name in ("v2_1", "v2_2"):
        subprocess.run(
            [sys.executable, str(SCRIPTS / "make_system_groups_v2.py"),
             "--config", str(REPO_ROOT / "configs" / f"system_groups_{name}.json"), "--output", str(root / name)],
            check=True, capture_output=True,
        )
    return root / "v2_1", root / "v2_2"


def test_extension_keeps_the_frozen_block_and_repeats_its_structure(manifests) -> None:
    v21, v22 = manifests
    old, new = _episodes(v21), _episodes(v22)
    assert len(old) == 360 and len(new) == 1800
    assert [ep for ep in new if int(ep["episode_id"][-2:]) <= 10] == old
    for ep in old:
        name = f"{ep['episode_id'].lower()}.json"
        assert (v22 / "cases" / name).read_bytes() == (v21 / "cases" / name).read_bytes()
    groups = json.loads((v22 / "system_groups.json").read_text())
    assert groups["groups"] == json.loads((v21 / "system_groups.json").read_text())["groups"]
    assert groups["meta"]["protocol"] == "v2.2"

    by_group, owners = defaultdict(list), defaultdict(set)
    for ep in new:
        by_group[ep["system_group_id"]].append(ep)
    for group, eps in by_group.items():
        assert len(eps) == 50
        blocks = [eps[i : i + 10] for i in range(0, 50, 10)]
        for index, block in enumerate(blocks):
            assert [e["layer"] for e in block] == [e["layer"] for e in blocks[0]]
            assert block[3]["initial_pose_seed"] == block[0]["initial_pose_seed"]  # 5.2 prefix pair
            if block[6]["layer"] == "direction_pair":
                assert block[7]["initial_pose_seed"] == block[6]["initial_pose_seed"]
                assert block[7]["latent"]["lateral_mm"] == block[6]["latent"]["lateral_mm"]
            if block[0]["split"] == "test-composition":  # unseen combination region
                assert 0.4 <= block[8]["latent"]["lateral_mm"] <= 0.5
            for ep in block:
                for pair in ep["pair_ids"]:
                    owners[pair].add(index)
        starts = [b[0]["initial_pose_seed"] for b in blocks]
        assert len(set(starts)) == len(starts)
    # Every pair lives inside one block (a shared-z pair spans one family's groups in that block).
    assert all(len(blocks) == 1 for blocks in owners.values())


def test_resample_reruns_gate_failures_with_their_seed_partners(manifests, tmp_path) -> None:
    p_layer = _script("p_layer")
    v21, _ = manifests
    layer = tmp_path / "layer"
    (layer / "cases").mkdir(parents=True)
    cases = [ep["episode_id"].lower() for ep in _episodes(v21) if ep["system_group_id"] == "v2-fam-B-g01"]
    slip = {"e01": 0.2}  # gate failure; e04 shares its start seed (prefix pair)
    for case in cases:
        shutil.copy(v21 / "cases" / f"{case}.json", layer / "cases")
        run = layer / "runs" / case / "episode"
        run.mkdir(parents=True)
        if case[-3:] in ("e05", "e08"):  # e05 still running; e08 failed every retry
            continue
        outcome = {"held_relative_slip_m": slip.get(case[-3:], 0.001), "strict_geometry": {"max_raw_excess_m": 0.0},
                   "task_success": True}
        (run / "outcome.json").write_text(json.dumps(outcome))
    for attempt in (1, 2):
        (layer / "failed" / f"{cases[7]}-try{attempt}").mkdir(parents=True)
    (layer / "runlist.txt").write_text("".join(f"{case} /work/stage.usda\n" for case in cases))
    (layer / "status.log").write_text(f"2026-12-04T10:00:00+08:00 end {cases[0]} exit=0 elapsed=600s outcome=yes\n")

    records = p_layer.resample(v21, layer)
    assert [r["resample_id"] for r in records] == [f"{cases[i]}-rs1" for i in (0, 3, 6, 7)]
    seeds = {r["original_case"]: r["new_initial_pose_seed"] for r in records}
    assert seeds[cases[0]] == seeds[cases[3]] == p_layer.resample_seed(cases[0])
    assert seeds[cases[6]] == seeds[cases[7]] == p_layer.resample_seed(cases[7])  # direction pair
    assert [r["role"] for r in records] == ["gate_failure", f"pair_partner_of_{cases[0]}",
                                            f"pair_partner_of_{cases[7]}", "gate_failure"]
    original = json.loads((layer / "cases" / f"{cases[3]}.json").read_text())
    rerun = json.loads((layer / "cases" / f"{cases[3]}-rs1.json").read_text())
    assert rerun == {**original, "case_id": f"{cases[3]}-rs1", "initial_pose_seed": seeds[cases[0]]}
    assert (layer / "runlist.txt").read_text().splitlines()[-1] == f"{cases[7]}-rs1 /work/stage.usda"
    assert p_layer.resample(v21, layer) == []  # idempotent
    assert len(json.loads((layer / "resamples.json").read_text())) == 4
    # The rule's seed as used for the v2.1 layer resample of 2026-12-04.
    assert p_layer.resample_seed("v2-fam-a-g01-e01") == 1140232732

    report = p_layer.status(layer)
    assert report[0].startswith("layer: 8/14 with outcome; driver stopped")
    assert report[-1].startswith("ALERT driver stopped")
