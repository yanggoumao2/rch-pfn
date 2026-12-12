"""Label-as-belief check (scripts/p_layer_v3/plan_label_check.py) and the coordinate identity it relies on."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "p_layer_v3" / "plan_label_check.py"


def test_label_through_hole_plan_is_the_rigid_transform():
    """The importer's hole label (record frame) through plan_insert.hole_plan gives back [R | t]
    with actual mouth = R @ nominal mouth + t and tilt R: the runner's rigid_transform definition."""
    pytest.importorskip("torch")  # plan_insert imports the model reader
    sys.path.insert(0, str(REPO_ROOT / "scripts" / "p_layer_v3"))
    from plan_insert import _planned_hole, hole_plan

    from rch_pfn.data.labutopia import BASE, _BaseFrame, _hole_frames

    rng = np.random.default_rng(3)
    for _ in range(20):
        nominal = np.array([0.45, -0.12, 0.31]) + rng.normal(0, 0.05, 3)
        R = Rotation.from_rotvec(rng.normal(0, 0.03, 3)).as_matrix()  # station tilt and rotor turn
        t = rng.normal(0, 0.004, 3)
        base_q = Rotation.from_rotvec(rng.normal(0, 1.0, 3)).as_quat()  # xyzw
        motion = {"nominal_geometry": {"mouth_world_m": nominal.tolist(), "down_world": [0, 0, -1]},
                  "actual_geometry": {"mouth_world_m": (R @ nominal + t).tolist()},
                  "perturbation": {"u_world": [1, 0, 0], "rotation_world_matrix": R.tolist()},
                  "frames": [{"orientations_wxyz": [[base_q[3], *base_q[:3]]] + [[1, 0, 0, 0]] * 12}]}
        hole = _hole_frames(motion)
        frame = _BaseFrame(hole["nominal_mouth"], motion["frames"][0]["orientations_wxyz"][BASE])
        label = np.r_[frame.points(hole["actual_mouth"]),
                      Rotation.from_matrix(frame.inverse @ hole["tilt"] @ frame.inverse.T).as_rotvec()]
        label = label.astype(np.float32)  # as stored in the record
        M = np.asarray(hole_plan(motion, _planned_hole(label, "belief"))["hole_correction_world"])
        assert np.abs(M[:3, :3] - R).max() < 1e-6 and np.abs(M[:3, 3] - t).max() < 1e-6


def _outcome(layer, case, strategy, matrix, success):
    d = layer / "runs" / f"{case}-ins-{strategy.replace('_', '-')}" / "episode"
    d.mkdir(parents=True)
    (d / "outcome.json").write_text(json.dumps({"success": success, "probe": {"repair": {"resolved": {
        "correction_world": matrix.tolist()}}}}))


def _check(layer, tmp_path):
    out = tmp_path / "c.json"
    code = subprocess.run([sys.executable, str(SCRIPT), "check", "--layer", str(layer), "--output", str(out)],
                          capture_output=True, text=True).returncode
    return code, json.loads(out.read_text())


def test_check_passes_on_equal_transforms_and_success(tmp_path):
    layer = tmp_path / "L"
    (layer / "runs").mkdir(parents=True)
    cases = ["v5-fam-f-d01-e01", "v5-fam-g-d01-e01"]
    (layer / "label-plan.json").write_text(json.dumps({"episodes": [{"case": c} for c in cases]}))
    m = np.eye(4)
    m[:3, 3] = [0.001, -0.002, 0.0]
    for c, s in zip(cases, (True, False)):
        _outcome(layer, c, "oracle_hole", m, s)
        _outcome(layer, c, "label_hole", m + 3e-7, s)
    code, out = _check(layer, tmp_path)
    assert code == 0 and out["pass"] and out["episodes"] == 2


@pytest.mark.parametrize("fault", ["matrix", "success", "missing"])
def test_check_fails_on_a_different_hole_a_different_outcome_or_a_missing_run(tmp_path, fault):
    layer = tmp_path / "L"
    (layer / "runs").mkdir(parents=True)
    cases = ["v5-fam-f-d01-e01", "v5-fam-g-d01-e01"]
    (layer / "label-plan.json").write_text(json.dumps({"episodes": [{"case": c} for c in cases]}))
    m = np.eye(4)
    for k, c in enumerate(cases):
        _outcome(layer, c, "oracle_hole", m, True)
        if fault == "missing" and k == 1:
            continue
        bad = k == 1
        _outcome(layer, c, "label_hole", m + (2e-6 if bad and fault == "matrix" else 0.0),
                 not (bad and fault == "success"))
    code, out = _check(layer, tmp_path)
    assert code == 1 and not out["pass"]
