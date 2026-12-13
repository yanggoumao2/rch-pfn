"""C straightening comparison: the oracle_tip strategy (pre-registration 9fb83063 section 8.3) and its planner.

The three checks the pre-registration asks for:
  1. both arms command the same thing before t_d (static here: the repair branch acts only from insert_start,
     t_d < insert_start, and the two plans differ only in hand_to_tube; at run time replay_check.py compares
     every model-visible number before insert_start between each repair run and its first-half run);
  2. oracle_tip puts the real tube tip on the same target as oracle;
  3. the two arms differ only in the tube axis direction, by the real in-hand tilt at t_d.
Each test is timed and must finish within LIMIT_S.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("RCH_REPO", HERE.parents[0]))
sys.path.insert(0, str(Path(os.environ.get("C_FORK_REPAIR", HERE.parents[0] / "scripts" / "fork_repair"))))
sys.path.insert(0, str(REPO / "scripts" / "p_layer_v3"))
import c_align_plan as c  # noqa: E402
import oracle_tip as p  # noqa: E402

LIMIT_S = 20.0
RNG = np.random.default_rng(20261213)


@pytest.fixture(autouse=True)
def time_limit(request):
    start = time.perf_counter()
    yield
    elapsed = time.perf_counter() - start
    print(f"\n[time] {request.node.name}: {elapsed:.3f} s")
    assert elapsed < LIMIT_S, f"{request.node.name} took {elapsed:.1f} s > {LIMIT_S} s"


def _rigid(rotvec, translation) -> np.ndarray:
    return p._pose(Rotation.from_rotvec(rotvec).as_matrix(), np.asarray(translation, dtype=float))


def _case(tilt_mrad: float):
    """A random calibration, a real grasp tilted by tilt_mrad (random direction) and turned about the tube
    axis, with a ~1 mm tip offset; a random hole correction and tube target."""
    nominal = _rigid(RNG.normal(size=3) * 0.5, RNG.normal(size=3) * 0.05)
    direction = np.r_[RNG.normal(size=2), 0.0]
    direction /= np.linalg.norm(direction)
    relative = Rotation.from_rotvec(direction * tilt_mrad / 1e3) * Rotation.from_rotvec([0, 0, RNG.normal() * 0.05])
    true = nominal @ p._pose(relative.as_matrix(), RNG.normal(size=3) * 1e-3)
    correction = _rigid(RNG.normal(size=3) * 0.01, RNG.normal(size=3) * 2e-3)
    target = _rigid(RNG.normal(size=3), RNG.normal(size=3) * 0.1)
    return nominal, true, correction, target


def _real_tube(correction, target, planned, true) -> np.ndarray:
    """Where the tube really is when the runner commands hand = correction @ target @ inv(planned)."""
    return correction @ target @ np.linalg.inv(planned) @ true


def _tip(pose: np.ndarray) -> np.ndarray:
    return pose[:3, :3] @ p.TIP_IN_TUBE + pose[:3, 3]


def _angle(rotation: np.ndarray) -> float:
    return float(np.linalg.norm(Rotation.from_matrix(rotation).as_rotvec()))


@pytest.mark.parametrize("tilt_mrad", [0.0, 5.0, 9.0, 17.0, 30.0])
def test_2_oracle_tip_puts_the_real_tip_on_the_oracle_target(tilt_mrad):
    for _ in range(50):
        nominal, true, correction, target = _case(tilt_mrad)
        tube_oracle = _real_tube(correction, target, true, true)
        tube_tip = _real_tube(correction, target, p.tip_only_hand_to_tube(true, nominal), true)
        np.testing.assert_allclose(_tip(tube_oracle), _tip(correction @ target), atol=1e-12)
        np.testing.assert_allclose(_tip(tube_tip), _tip(tube_oracle), atol=1e-12)


@pytest.mark.parametrize("tilt_mrad", [0.0, 5.0, 9.0, 17.0, 30.0])
def test_3_the_arms_differ_only_by_the_in_hand_tilt(tilt_mrad):
    for _ in range(50):
        nominal, true, correction, target = _case(tilt_mrad)
        tube_oracle = _real_tube(correction, target, true, true)
        tube_tip = _real_tube(correction, target, p.tip_only_hand_to_tube(true, nominal), true)
        tube_calibration = _real_tube(correction, target, nominal, true)  # the old oracle_hole command
        difference = tube_oracle[:3, :3].T @ tube_tip[:3, :3]
        # a pure tilt: no turn about the tube axis (rotation vector perpendicular to z)
        assert abs(Rotation.from_matrix(difference).as_rotvec()[2]) < 1e-12
        # its size is the real in-hand tilt against the calibration at t_d
        assert _angle(difference) == pytest.approx(tilt_mrad / 1e3, abs=1e-9)
        assert c.in_hand_error(true, nominal)["tilt_mrad"] == pytest.approx(tilt_mrad, abs=1e-6)
        # oracle's axis is the hole axis; oracle_tip's axis is where the calibration would have put it
        np.testing.assert_allclose(tube_oracle[:3, 2], (correction @ target)[:3, 2], atol=1e-12)
        np.testing.assert_allclose(tube_tip[:3, 2], tube_calibration[:3, 2], atol=1e-12)


def _motion(true_at, schedule, hand_at=None):
    """Synthetic motion.json: 480 Hz samples 14-21 s (around t_d and insert_start) with the hand-to-tube
    transform true_at(t)."""
    samples = []
    for t in np.arange(14.0, 21.0, 1 / 480):
        hand = hand_at(t) if hand_at else _rigid([0.1, -0.2, 0.3], [0.5, -0.4, 0.3])
        tube = hand @ true_at(t)
        wxyz = lambda m: np.roll(Rotation.from_matrix(m[:3, :3]).as_quat(), 1).tolist()  # noqa: E731
        samples.append({"time_s": float(t), "hand_position_world_m": hand[:3, 3].tolist(),
                        "hand_orientation_wxyz": wxyz(hand), "tube_position_world_m": tube[:3, 3].tolist(),
                        "tube_orientation_wxyz": wxyz(tube), "phase": "x"})
    return {"actual_pose_samples_480hz": samples, "probe": schedule}


SCHEDULE = {"insert_start_s": 20.0, "schedule": [
    {"phase": "probe_dwell", "hole": "A", "touch": 3, "start_s": 9.0, "end_s": 9.25},
    {"phase": "probe_retreat", "hole": "A", "touch": 3, "start_s": 9.25, "end_s": 9.85},
    {"phase": "probe_dwell", "hole": "B", "touch": 7, "start_s": 15.0, "end_s": 15.25},
    {"phase": "probe_retreat", "hole": "B", "touch": 7, "start_s": 15.25, "end_s": 15.85},
    {"phase": "transfer", "hole": "C", "touch": 8, "start_s": 15.85, "end_s": 19.0}]}


def test_decision_time_is_half_a_second_into_the_last_retreat_and_before_the_insertion():
    t_d, insert_start = c.decision_time({"probe": SCHEDULE}, 0.5)
    assert t_d == pytest.approx(15.75) and insert_start == 20.0
    with pytest.raises(ValueError):
        c.decision_time({"probe": SCHEDULE}, 0.7)  # past the retreat
    late = {"insert_start_s": 15.5, "schedule": SCHEDULE["schedule"]}
    with pytest.raises(ValueError):
        c.decision_time({"probe": late}, 0.5)


def test_true_hand_to_tube_reads_the_window_and_ignores_later_samples():
    base = _rigid([0.01, 0.0, 0.0], [0.0, 0.001, 0.05])
    def true_at(t):  # changes only after t_d: must not leak into the decision-time truth
        return base if t <= 15.75 + 1e-9 else _rigid([0.05, 0.0, 0.0], [0.0, 0.004, 0.05])
    def hand_at(t):  # the hand moves; the transform in the hand does not
        return _rigid([0.1, -0.2, 0.3 + t * 0.01], [0.5, -0.4 + t * 0.001, 0.3])
    motion = _motion(true_at, SCHEDULE, hand_at)
    np.testing.assert_allclose(p.true_hand_to_tube(motion, 15.75, 0.05), base, atol=1e-9)
    np.testing.assert_allclose(p.true_hand_to_tube(motion, 15.75), base, atol=1e-9)


def test_1_the_two_plans_differ_only_in_hand_to_tube_and_act_only_from_insert_start():
    nominal = _rigid([0.0, 0.0, 0.2], [0.0, 0.0, 0.1])
    true = nominal @ _rigid([0.012, -0.005, 0.03], [4e-4, -3e-4, 1e-4])
    motion = _motion(lambda t: true, SCHEDULE)
    motion["hand_error"] = {"believed_hand_to_tube": nominal.tolist()}
    plans, record = c.plans_for(motion, 0.05, 0.5)
    oracle, tip = plans["oracle"], plans["oracle_tip"]
    assert {k: v for k, v in oracle.items() if k != "hand_to_tube"} == {k: v for k, v in tip.items() if k != "hand_to_tube"}
    assert oracle["hole_correction_world"] == "true"
    assert record["decision_time_s"] < record["insert_start_s"]
    axis = Rotation.from_rotvec([0.012, -0.005, 0.03]).as_matrix()[:, 2]  # real axis in the calibrated tube frame
    assert record["in_hand_at_td"]["tilt_mrad"] == pytest.approx(np.arccos(axis[2]) * 1e3, abs=1e-6)
    assert record["drift_td_to_insert_start"]["tilt_mrad"] == pytest.approx(0.0, abs=1e-6)
    # the runner: the plan's hand_to_tube only shapes repair_path, and commanded() runs the unchanged
    # schedule (which returns for every t < insert_start) before the repair branch
    import make_rotor_runner as r
    plan_text = r.REPAIR_PLAN
    uses = [line for line in plan_text.splitlines() if "repair_h2t" in line]
    assert len(uses) == 5 and any("probe_ik(correction @ tube_target @ np.linalg.inv(repair_h2t)" in u for u in uses)
    repaired = r.with_repair(r.ROTOR_PLAN)
    body = repaired[repaired.index("    def commanded(t):\n        if t < 4.5:"):]
    assert body.index("for segment in probe_schedule:") < body.index("if repair is not None:")
    assert "if t < insert_start+realign_s:" in r.REPAIR_COMMAND


def test_the_planning_grasp_must_be_the_nominal_grasp_file():
    nominal = _rigid([0.0, 0.0, 0.2], [0.0, 0.0, 0.1])
    motion = _motion(lambda t: nominal @ _rigid([0.01, 0.0, 0.0], [0.0, 0.0, 0.0]), SCHEDULE)
    motion["hand_error"] = {"believed_hand_to_tube": nominal.tolist()}
    c.plans_for(motion, 0.05, 0.5, nominal.copy())  # the same calibration passes
    other = nominal.copy()
    other[0, 3] += 1e-6
    with pytest.raises(ValueError):
        c.plans_for(motion, 0.05, 0.5, other)
