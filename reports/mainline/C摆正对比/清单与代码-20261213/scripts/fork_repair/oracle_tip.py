"""oracle_tip for the C straightening comparison (pre-registration 9fb83063 section 8.3): numpy/scipy only, so
plan.py (strategy oracle_tip) and c_align_plan.py share it and it is unit-tested without torch."""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def _pose(rotation: np.ndarray, position: np.ndarray) -> np.ndarray:  # as plan._pose
    matrix = np.eye(4)
    matrix[:3, :3], matrix[:3, 3] = rotation, position
    return matrix


def _quat(wxyz) -> np.ndarray:  # as plan._quat
    w, x, y, z = wxyz
    return Rotation.from_quat([x, y, z, w]).as_matrix()


TIP_IN_TUBE = np.array([0.0, 0.0, -0.126])  # the runners' tube tip (TUBE_TIP_FROM_ORIGIN_M) in the tube frame
Z = np.array([0.0, 0.0, 1.0])


def true_hand_to_tube(motion: dict, end: float, window: float = 0.0) -> np.ndarray:
    """Real hand-to-tube transform from the 480 Hz pose samples: the last sample at or before end, or with
    window > 0 the mean over the samples in [end - window, end] (positions averaged, rotations by
    scipy's rotation mean)."""
    samples = [s for s in motion["actual_pose_samples_480hz"] if s["time_s"] <= end + 1e-9]
    if window > 0:
        samples = [s for s in samples if s["time_s"] >= end - window - 1e-9]
    else:
        samples = samples[-1:]
    if not samples:
        raise ValueError(f"no pose sample in [{end - window}, {end}]")
    transforms = []
    for s in samples:
        hand = _pose(_quat(s["hand_orientation_wxyz"]), np.asarray(s["hand_position_world_m"]))
        tube = _pose(_quat(s["tube_orientation_wxyz"]), np.asarray(s["tube_position_world_m"]))
        transforms.append(np.linalg.inv(hand) @ tube)
    rotation = Rotation.from_matrix(np.array([t[:3, :3] for t in transforms])).mean().as_matrix()
    return _pose(rotation, np.mean([t[:3, 3] for t in transforms], axis=0))


def swing(relative: np.ndarray) -> np.ndarray:
    """The tilt part of a tube-frame rotation: the smallest rotation that takes the tube axis (z) where
    relative takes it, i.e. relative without its turn about the axis."""
    axis = relative @ Z
    cross = np.cross(Z, axis)
    angle = float(np.arctan2(np.linalg.norm(cross), float(Z @ axis)))
    if np.linalg.norm(cross) < 1e-15:
        return np.eye(3)
    return Rotation.from_rotvec(cross / np.linalg.norm(cross) * angle).as_matrix()


def tip_only_hand_to_tube(true: np.ndarray, nominal: np.ndarray) -> np.ndarray:
    """The hand-to-tube transform the oracle_tip strategy plans with.

    The runner commands hand = correction @ tube_target @ inv(G); the real tube then sits at
    hand @ true. With G = true (oracle) the real tube lands on tube_target: tip on the hole path, axis on
    the hole axis. Here G keeps the real tip (G maps TIP_IN_TUBE to the real tip in the hand frame), and
    its rotation makes the real tube axis come out where the grasp calibration (nominal) would have put
    it: real tube rotation = target rotation @ S, S = the tilt part of inv(nominal) @ true (its turn
    about the tube axis removed, so oracle and oracle_tip differ by the tilt only)."""
    relative = nominal[:3, :3].T @ true[:3, :3]
    rotation = true[:3, :3] @ swing(relative).T
    tip = true[:3, :3] @ TIP_IN_TUBE + true[:3, 3]
    return _pose(rotation, tip - rotation @ TIP_IN_TUBE)
