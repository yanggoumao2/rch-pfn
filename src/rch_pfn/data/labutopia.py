"""Convert LabUtopia insertion runs (motion.json, outcome.json, optional calibrated RGB HDF5).

Model inputs, by role (robot base axes at the first evidence frame; the origin is the nominal
hole mouth when the run has hole geometry, else the robot base):
  proprioception  robots = joint positions (9) + velocities (9); actions = applied joint
                  targets (9); anchors = base and hand poses (forward kinematics of the joints).
  task            the nominal hole mouth and station axes the controller aims at (the true,
                  perturbed hole is hidden).
  recorder        only the channels the input policy exposes (config.RECORDER_POLICY_CHANNELS):
                  finger-tube contacts and controller phase (sim_force), tube pose and the
                  480 Hz hand/tube trace (recorder_oracle). Deployable datasets carry none.
  cameras         only when an official calibrated RGB recording is supplied.
Targets (privileged, never inputs), at the query time unless stated:
  entities        tube, hole (the true, perturbed liner mouth frame; the controller only knows
                  the nominal one) and hand poses;
  relations       tube-hole pressing wall contact and its onset; tube-hand grip contact and the
                  onset of in-hand slip (the relation change that fails a run);
  future          the robot's response 0.5 s after the query to the planned command then, and
                  task success at the end of the episode.
Not inputs: ``joint_targets`` (identical to ``applied_targets``, max |diff| 1.2e-7 on the v2.1
P layer, 2026-12-04) and the other robot link poses (forward kinematics of the joints). The raw
JSON is archived in every record, so nothing from the source is lost.
"""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

try:
    import h5py
except ModuleNotFoundError:  # pragma: no cover - exercised only without calibrated RGB support
    h5py = None  # type: ignore[assignment]

from ..config import RECORDER_POLICY_CHANNELS, Config
from .dataset import (
    append_episode,
    validate_manifest,
    write_episode,
    write_manifest,
)
from .format import EpisodeArrays, stable_source_id

BACKEND = "labutopia_recorder"
PHASES = (
    "post_reset",
    "grasp_initialization",
    "hold",
    "descend_from_above",
    "insert",
    "seat",
    "release",
    "withdraw",
    "lift_clear",
    "settle",
    # Protocol v3 scripted touches (scripts/p_layer_v3/make_probe_runner.py), appended so the
    # ids of the phases above stay fixed.
    "approach",
    "probe_realign",
    "probe_descend",
    "probe_dwell",
    "probe_retreat",
    # C2 v4 rotor multi-hole runner (scripts/p_layer_v3/make_rotor_runner.py): moves between holes.
    "transfer",
)
HELD_PHASES = ("descend_from_above", "approach", "probe_realign", "probe_descend", "probe_dwell",
               "probe_retreat", "insert", "seat", "transfer")
_PHASE_IDS = {name: index for index, name in enumerate(PHASES)}
JOINTS = [f"panda_joint{i}" for i in range(1, 8)] + ["panda_finger_joint1", "panda_finger_joint2"]
BODY_SUFFIXES = [f"/panda_link{index}" for index in range(9)] + [
    "/panda_hand",
    "/panda_leftfinger",
    "/panda_rightfinger",
    "/TubeReference",
]
BASE, HAND, TUBE = 0, 9, 12
CONTACT_SIDES = ("left", "right")
ENTITIES = ("tube", "hole", "hand")  # target objects; without masks slot i is matched to entity i
TUBE_HOLE, TUBE_HAND = (0, 1), (0, 2)
SLIP_ONSET_M = 0.001  # tube displacement in the hand frame that marks the tube-hand relation change
RESPONSE_HORIZON_S = 0.5
CONTACT_UNKNOWN, CONTACT_NO, CONTACT_YES = 0, 1, 2
# Raw JSON leaves and their role for each policy; everything else is archive only.
PROPRIOCEPTION_PATHS = {
    "/frames/*/joint_positions",
    "/frames/*/joint_velocities",
    "/frames/*/applied_targets",
}
CHANNEL_PATHS = {
    "contact": {
        "/frames/*/grasp_contacts/*/force_world_n",
        "/frames/*/grasp_contacts/*/normal_force_sum_n",
        "/frames/*/grasp_contacts/*/points_world_m/*",
        "/frames/*/grasp_contacts/*/normals_world/*",
        "/frames/*/grasp_contacts/*/separations_m/*",
        "/frames/*/grasp_contacts/*/count",
    },
    "phase": {"/frames/*/phase"},
    "trace": {
        "/actual_pose_samples_480hz/*/hand_position_world_m/*",
        "/actual_pose_samples_480hz/*/hand_orientation_wxyz/*",
        "/actual_pose_samples_480hz/*/tube_position_world_m/*",
        "/actual_pose_samples_480hz/*/tube_orientation_wxyz/*",
    },
}


def check_config(config: Config) -> None:
    m = config.model
    expected = {
        "robot_dim": 2 * len(JOINTS),
        "action_dim": len(JOINTS),
        "recorder_body_count": 1,
        "recorder_contact_pairs": len(CONTACT_SIDES),
    }
    wrong = {name: getattr(m, name) for name, value in expected.items() if getattr(m, name) != value}
    if wrong:
        raise ValueError(f"LabUtopia records need model {expected}; config has {wrong}")


def _field_disposition(path: str, policy: str) -> str:
    path = path.replace("/left/", "/*/").replace("/right/", "/*/")
    if path in PROPRIOCEPTION_PATHS or path in {"/frames/*/positions", "/frames/*/orientations_wxyz"}:
        # Body poses: base/hand feed the anchors; the tube pose is an oracle input and target.
        return "model_input"
    for channel, paths in CHANNEL_PATHS.items():
        if path in paths:
            return "model_input" if channel in RECORDER_POLICY_CHANNELS[policy] else "hidden_by_policy"
    if path == "/frames/*/joint_targets":
        return "duplicate_of_applied_targets"
    if path.startswith(("/result/", "/success", "/experiment_success", "/checks")):
        return "training_target_or_metadata"
    return "archive_only"


def _source_field_manifest(motion: dict, outcome: dict, policy: str, include_outcome: bool) -> list[dict[str, str]]:
    sources = [("motion.json", motion)] + ([("outcome.json", outcome)] if include_outcome else [])
    return [
        {"source": name, "path": path, "disposition": _field_disposition(path, policy)}
        for name, value in sources
        for path in _json_field_paths(value)
    ]


def _rotation(quaternion_wxyz: np.ndarray) -> np.ndarray:
    quaternion = np.asarray(quaternion_wxyz, dtype=np.float64)
    norm = np.linalg.norm(quaternion, axis=-1, keepdims=True)
    if np.any(norm < 1e-8):
        raise ValueError("LabUtopia recorder contains a zero quaternion")
    xyzw = (quaternion / norm)[..., [1, 2, 3, 0]]
    return Rotation.from_quat(xyzw.reshape(-1, 4)).as_matrix().reshape(*xyzw.shape[:-1], 3, 3)


def _wxyz(rotation: np.ndarray) -> np.ndarray:
    return Rotation.from_matrix(rotation.reshape(-1, 3, 3)).as_quat().reshape(*rotation.shape[:-2], 4)[..., [3, 0, 1, 2]]


class _BaseFrame:
    """Robot base axes at the first evidence frame, with its origin at ``origin`` (world).

    Runs with hole geometry put the origin at the nominal hole mouth (the task the controller
    is given), so target positions are centimetres, not the 0.3-0.5 m from the robot base.
    """

    def __init__(self, origin: np.ndarray, quaternion_wxyz: np.ndarray):
        self.position = np.asarray(origin, dtype=np.float64)
        self.inverse = _rotation(quaternion_wxyz).T

    def points(self, world: np.ndarray) -> np.ndarray:
        return (np.asarray(world, dtype=np.float64) - self.position) @ self.inverse.T

    def vectors(self, world: np.ndarray) -> np.ndarray:
        return np.asarray(world, dtype=np.float64) @ self.inverse.T

    def rotations(self, quaternion_wxyz: np.ndarray) -> np.ndarray:
        return self.inverse @ _rotation(quaternion_wxyz)


def _frames(motion: dict) -> list[dict[str, Any]]:
    frames = motion.get("frames")
    if not isinstance(frames, list) or not frames or not all(isinstance(row, dict) for row in frames):
        raise ValueError("motion.json must contain a nonempty frames array")
    paths = [str(value) for value in motion.get("body_paths", [])]
    suffixes = [next((suffix for suffix in BODY_SUFFIXES if path.endswith(suffix)), "") for path in paths]
    if suffixes != BODY_SUFFIXES:
        raise ValueError("body_paths must use the recorder's canonical 13-body identity order")
    return frames


def _contacts(rows: list[dict], frame: _BaseFrame, capacity: int) -> dict[str, np.ndarray]:
    t, p = len(rows), len(CONTACT_SIDES)
    out = {
        "contact_force_base": np.zeros((t, p, 3), np.float32),
        "contact_normal_force": np.zeros((t, p), np.float32),
        "contact_count": np.zeros((t, p), np.int64),
        "contact_valid": np.zeros((t, p), bool),
        "contact_points_base": np.zeros((t, p, capacity, 3), np.float32),
        "contact_normals_base": np.zeros((t, p, capacity, 3), np.float32),
        "contact_separations": np.zeros((t, p, capacity), np.float32),
        "contact_point_valid": np.zeros((t, p, capacity), bool),
    }
    for ti, row in enumerate(rows):
        contacts = row.get("grasp_contacts")
        if not isinstance(contacts, dict):
            continue
        for si, name in enumerate(CONTACT_SIDES):
            side = contacts.get(name)
            if not isinstance(side, dict):
                continue
            force = np.asarray(side.get("force_world_n", [0, 0, 0]), dtype=np.float64)
            points = np.asarray(side.get("points_world_m", []), dtype=np.float64).reshape(-1, 3)
            normals = np.asarray(side.get("normals_world", []), dtype=np.float64).reshape(-1, 3)
            separations = np.asarray(side.get("separations_m", []), dtype=np.float64).reshape(-1)
            count = int(side.get("count", len(points)))
            if force.shape != (3,) or not 0 <= count <= capacity:
                raise ValueError(f"invalid {name} contact force/count at frame {ti}")
            if not len(points) == len(normals) == len(separations) == count:
                raise ValueError(f"{name} contact point arrays disagree with count at frame {ti}")
            if not all(np.isfinite(value).all() for value in (force, points, normals, separations)):
                raise ValueError(f"non-finite {name} contact data at frame {ti}")
            out["contact_force_base"][ti, si] = frame.vectors(force)
            out["contact_normal_force"][ti, si] = float(side.get("normal_force_sum_n", 0.0))
            out["contact_count"][ti, si] = count
            out["contact_valid"][ti, si] = True
            out["contact_points_base"][ti, si, :count] = frame.points(points)
            out["contact_normals_base"][ti, si, :count] = frame.vectors(normals)
            out["contact_separations"][ti, si, :count] = separations
            out["contact_point_valid"][ti, si, :count] = True
    return out


def _trace(motion: dict, frame: _BaseFrame, capacity: int, last_time: float) -> dict[str, np.ndarray]:
    rows = motion.get("actual_pose_samples_480hz", [])
    if not rows:
        return {}
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError("actual_pose_samples_480hz must be an array of objects")
    times = np.asarray([row["time_s"] for row in rows], dtype=np.float64)
    if not np.isfinite(times).all() or np.any(np.diff(times) < 0):
        raise ValueError("480 Hz trace times must be finite and chronological")
    # Only samples available by the latest evidence frame are causal.
    causal = np.flatnonzero(times <= last_time + 1e-6)
    if not causal.size:
        return {}
    keep = causal[np.linspace(0, causal.size - 1, min(causal.size, capacity), dtype=np.int64)]
    positions = np.asarray([[rows[i]["hand_position_world_m"], rows[i]["tube_position_world_m"]] for i in keep])
    orientations = np.asarray([[rows[i]["hand_orientation_wxyz"], rows[i]["tube_orientation_wxyz"]] for i in keep])
    return {
        "trace_times": times[keep].astype(np.float32),
        "trace_body_positions": frame.points(positions).astype(np.float32),
        "trace_body_orientations_wxyz": _wxyz(frame.rotations(orientations)).astype(np.float32),
        "trace_valid": np.ones(len(keep), bool),
    }


def _recorder(motion: dict, rows: list[dict], frame: _BaseFrame, config: Config, last_time: float) -> dict | None:
    """Recorder arrays with every channel the policy hides zeroed and masked out."""
    m = config.model
    channels = RECORDER_POLICY_CHANNELS[m.recorder_policy]
    if not channels:
        return None
    t = len(rows)
    tube_position = frame.points([row["positions"][TUBE] for row in rows])
    tube_rotation = frame.rotations(np.asarray([row["orientations_wxyz"][TUBE] for row in rows]))
    recorder: dict[str, np.ndarray] = {
        "body_positions": tube_position[:, None].astype(np.float32),
        "body_orientations_wxyz": _wxyz(tube_rotation)[:, None].astype(np.float32),
        "body_valid": np.ones((t, 1), bool),
        **_contacts(rows, frame, m.recorder_contact_points),
        "phase_ids": np.asarray([_phase_id(str(row.get("phase", ""))) for row in rows], np.int64),
        "phase_valid": np.ones(t, bool),
    }
    if "trace" in channels:
        recorder.update(_trace(motion, frame, m.recorder_trace_frames, last_time))
    hidden = {
        "body": ("body_positions", "body_orientations_wxyz", "body_valid"),
        "contact": tuple(name for name in recorder if name.startswith("contact_")),
        "phase": ("phase_ids", "phase_valid"),
    }
    for channel, names in hidden.items():
        if channel not in channels:
            for name in names:
                recorder[name] = np.zeros_like(recorder[name])
    return recorder


def _unit(vector) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float64)
    return vector / np.linalg.norm(vector)


def _hole_frames(motion: dict) -> dict[str, np.ndarray] | None:
    """Nominal and actual hole mouth, station axes (columns u, v, down) and the tilt rotation (world)."""
    nominal, actual, perturbation = (motion.get(key) for key in ("nominal_geometry", "actual_geometry", "perturbation"))
    if not all(isinstance(value, dict) for value in (nominal, actual, perturbation)):
        return None
    down = _unit(nominal["down_world"])
    u = _unit(perturbation["u_world"])
    return {
        "nominal_mouth": np.asarray(nominal["mouth_world_m"], dtype=np.float64),
        "axes": np.stack([u, np.cross(down, u), down], 1),
        "actual_mouth": np.asarray(actual["mouth_world_m"], dtype=np.float64),
        "tilt": np.asarray(perturbation["rotation_world_matrix"], dtype=np.float64),
    }


def _task_vector(motion: dict, frame: _BaseFrame, size: int) -> np.ndarray:
    """The task the controller is given: nominal hole mouth and station u/down axes (base frame)."""
    task = np.zeros(size, np.float32)
    hole = _hole_frames(motion)
    if hole is not None:
        values = np.concatenate([frame.points(hole["nominal_mouth"]), (frame.inverse @ hole["axes"][:, [0, 2]]).T.ravel()])
        task[: len(values)] = values
    return task


def _hand_slip(samples: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Tube displacement in the hand frame relative to the end of the hold phase (480 Hz)."""
    phases = [str(row.get("phase", "")) for row in samples]
    if "descend_from_above" not in phases:
        return np.zeros(0), np.zeros(0)
    start = phases.index("descend_from_above")
    hand = np.asarray([row["hand_position_world_m"] for row in samples], dtype=np.float64)
    tube = np.asarray([row["tube_position_world_m"] for row in samples], dtype=np.float64)
    rotation = _rotation(np.asarray([row["hand_orientation_wxyz"] for row in samples]))
    relative = np.einsum("tji,tj->ti", rotation, tube - hand)
    slip = np.linalg.norm(relative - relative[start], axis=1)
    held = np.asarray([name in HELD_PHASES for name in phases])
    times = np.asarray([row["time_s"] for row in samples], dtype=np.float64)
    return times[held], slip[held]


def _phase_slip(samples: list[dict], phases: tuple[str, ...] = ("insert", "seat")) -> float | None:
    """Largest tube displacement in the hand frame during ``phases``, from their first sample (480 Hz).

    The insertion-phase slip separates slip during the insertion from the slow in-hand creep while the
    tube is probed and carried between holes (C2 v4); the task check held_relative_slip counts both.
    """
    rows = [row for row in samples if row.get("phase") in phases]
    if not rows:
        return None
    hand = np.asarray([row["hand_position_world_m"] for row in rows], dtype=np.float64)
    tube = np.asarray([row["tube_position_world_m"] for row in rows], dtype=np.float64)
    rotation = _rotation(np.asarray([row["hand_orientation_wxyz"] for row in rows]))
    relative = np.einsum("tji,tj->ti", rotation, tube - hand)
    return float(np.linalg.norm(relative - relative[0], axis=1).max())


def _wall_contact(samples: list[dict], gap: float) -> tuple[np.ndarray, np.ndarray]:
    """Whether the entered tube presses the liner wall: side gap at or below the rest offset."""
    times, pressing = [], []
    for row in samples:
        geometry = row.get("strict_geometry_sample")
        if not isinstance(geometry, dict):
            continue
        side = geometry.get("max_side_excess_m")
        times.append(row["time_s"])
        pressing.append(bool(geometry.get("entered")) and side is not None and side >= -gap)
    return np.asarray(times, dtype=np.float64), np.asarray(pressing, dtype=bool)


def _change_label(event: float | None, start: float, query: float, bins: int) -> int:
    """0 no change in the evidence window, 1 before it, 2 + bin within it (as the generator)."""
    if event is None or event > query:
        return 0
    if event <= start:
        return 1
    return 2 + min(bins - 1, int((event - start) / max(query - start, 1e-9) * bins))


def _diagnosis(motion: dict, outcome: dict, frames: list[dict], rows: list[dict], frame: _BaseFrame,
               start: float, query: float, config: Config) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Entity, relation and response targets plus the reference values evaluations need."""
    m = config.model
    n = len(ENTITIES)
    last = rows[-1]
    poses = np.zeros((n, 6), np.float32)
    pose_valid = np.zeros((n, 6), bool)
    for index, body in ((0, TUBE), (2, HAND)):
        poses[index, :3] = frame.points(last["positions"][body])
        poses[index, 3:] = Rotation.from_matrix(frame.rotations(np.asarray(last["orientations_wxyz"][body]))).as_rotvec()
        pose_valid[index] = True
    hole = _hole_frames(motion)
    reference: dict[str, Any] = {"entities": list(ENTITIES), "window_start_s": start, "query_time_s": query}
    if hole is not None:
        # The hole entity's orientation is its tilt from nominal, so the chart stays near zero.
        poses[1, :3] = frame.points(hole["actual_mouth"])
        poses[1, 3:] = Rotation.from_matrix(frame.inverse @ hole["tilt"] @ frame.inverse.T).as_rotvec()
        pose_valid[1] = True
        nominal_axes = frame.inverse @ hole["axes"]
        reference.update({
            "nominal_mouth_base_m": frame.points(hole["nominal_mouth"]).tolist(),
            "actual_mouth_base_m": frame.points(hole["actual_mouth"]).tolist(),
            "station_axes_base": {"u": nominal_axes[:, 0].tolist(), "v": nominal_axes[:, 1].tolist(), "down": nominal_axes[:, 2].tolist()},
        })
    case = motion.get("case") if isinstance(motion.get("case"), dict) else {}
    reference.update({key: case.get(key) for key in ("translation_uv_m", "rotation_uv_deg", "friction_static", "friction_dynamic", "initial_pose_seed",
                                                   "hand_tip_offset_uv_m")})
    rotor = (motion.get("perturbation") or {}).get("rotor")
    if isinstance(rotor, dict):
        # C2 v4: the hidden rotor motion and every hole's true mouth offset (its own u/v), for analysis only
        reference.update({"rotor_turn_deg": rotor.get("turn_deg"), "rotor_shift_xy_m": rotor.get("shift_xy_m"),
                          "rotor_hole_offsets_uv_m": {name: hole.get("mouth_offset_uv_m")
                                                      for name, hole in (rotor.get("holes") or {}).items()}})

    contact = np.zeros((n, n), np.int64)
    contact_valid = np.zeros((n, n), bool)
    change = np.zeros((n, n), np.int64)
    change_valid = np.zeros((n, n), bool)
    samples = motion.get("actual_pose_samples_480hz")
    if isinstance(samples, list) and samples:
        times, slip = _hand_slip(samples)
        if np.any(times <= query):
            onset = next((float(t) for t, value in zip(times, slip) if value > SLIP_ONSET_M), None)
            change[TUBE_HAND] = change[TUBE_HAND[::-1]] = _change_label(onset, start, query, m.time_bins)
            change_valid[TUBE_HAND] = change_valid[TUBE_HAND[::-1]] = True
            reference.update({"slip_onset_s": onset, "slip_at_query_m": float(slip[times <= query][-1]),
                              "max_held_slip_m": float(slip.max())})
        reference["insert_phase_slip_m"] = _phase_slip(samples)
        gap = float(outcome.get("liner_rest_offset_m", motion.get("liner_rest_offset_m", 0.00015)))
        wall_times, pressing = _wall_contact(samples, gap)
        causal = np.flatnonzero(wall_times <= query + 1e-9)
        if causal.size:
            touch = next((float(t) for t, value in zip(wall_times, pressing) if value), None)
            contact[TUBE_HOLE] = contact[TUBE_HOLE[::-1]] = CONTACT_YES if pressing[causal[-1]] else CONTACT_NO
            contact_valid[TUBE_HOLE] = contact_valid[TUBE_HOLE[::-1]] = True
            change[TUBE_HOLE] = change[TUBE_HOLE[::-1]] = _change_label(touch, start, query, m.time_bins)
            change_valid[TUBE_HOLE] = change_valid[TUBE_HOLE[::-1]] = True
            reference.update({"wall_contact_onset_s": touch, "wall_contact_gap_m": gap})
    grip = last.get("grasp_contacts")
    if isinstance(grip, dict):
        held = all(float((grip.get(side) or {}).get("normal_force_sum_n", 0.0)) > 0 for side in CONTACT_SIDES)
        contact[TUBE_HAND] = contact[TUBE_HAND[::-1]] = CONTACT_YES if held else CONTACT_NO
        contact_valid[TUBE_HAND] = contact_valid[TUBE_HAND[::-1]] = True

    future = next((row for row in frames if row["time"] >= query + RESPONSE_HORIZON_S - 1e-9), None)
    response_valid = future is not None
    future_actions = np.asarray(future["applied_targets"] if response_valid else np.zeros(m.action_dim), np.float32)
    future_response = np.asarray(
        np.concatenate([future["joint_positions"], future["joint_velocities"]]) if response_valid else np.zeros(m.robot_dim),
        np.float32,
    )
    reference["response_horizon_s"] = RESPONSE_HORIZON_S
    targets = {
        "poses": poses,
        "pose_valid": pose_valid,
        "entity_valid": pose_valid.any(1),
        "change_times": change,
        "change_valid": change_valid,
        "future_actions": future_actions,
        "future_response": future_response,
        "future_response_valid": np.full(m.robot_dim, response_valid),
        "contact_states": contact,
        "contact_valid": contact_valid,
    }
    return targets, reference


def _phase_id(value: str) -> int:
    if value not in _PHASE_IDS:
        raise ValueError(f"unsupported LabUtopia phase {value!r}; add it to the fixed phase registry")
    return _PHASE_IDS[value]


def labutopia_episode(
    motion_path: str | Path,
    config: Config,
    *,
    system_id: str,
    episode_id: str,
    calibrated_rgb_path: str | Path | None = None,
    query_fraction: float | None = None,
) -> tuple[EpisodeArrays, dict[str, Any]]:
    """Convert one run into the episode queried at ``query_fraction`` (one of the config's)."""
    check_config(config)
    m = config.model
    if query_fraction is None:
        if len(m.recorder_query_fractions) != 1:
            raise ValueError("the config has several query fractions; pass query_fraction")
        query_fraction = m.recorder_query_fractions[0]
    if query_fraction not in m.recorder_query_fractions:
        raise ValueError(f"query fraction {query_fraction} is not in model.recorder_query_fractions")
    motion_path = Path(motion_path).resolve()
    if motion_path.name not in {"motion.json", "partial-motion.json"}:
        raise ValueError("motion_path must point to motion.json or partial-motion.json")
    motion_bytes, motion = _json_bytes(motion_path)
    outcome_path = motion_path.with_name("outcome.json")
    outcome_bytes, outcome = (None, motion.get("result", {}))
    if outcome_path.exists():
        outcome_bytes, outcome = _json_bytes(outcome_path)
    if not isinstance(outcome, dict):
        outcome = {}
    frames = _frames(motion)
    rgb = _load_calibrated_rgb(calibrated_rgb_path, motion_bytes, outcome_bytes, motion, outcome) if calibrated_rgb_path else None
    available = None if rgb is None else rgb["source_frame_indices"]
    query_cutoff = None
    if m.recorder_query_phase:
        visible, cutoff_time = _query_cutoff_indices(frames, m.recorder_query_phase, query_fraction)
        available = visible if available is None else np.intersect1d(np.asarray(available, np.int64), visible)
        query_cutoff = {"phase": m.recorder_query_phase, "fraction": query_fraction,
                        "time_s": cutoff_time, "last_visible_frame": int(available[-1])}
    indices = _select_frames(frames, m.max_frames, available, m.recorder_dwell_frames)
    rows = [frames[int(index)] for index in indices]
    count = len(rows)
    times = np.asarray([row["time"] for row in rows], dtype=np.float64)
    if not np.isfinite(times).all() or np.any(np.diff(times) < 0):
        raise ValueError("motion frame times must be finite and chronological")
    joints = {name: np.asarray([row[name] for row in rows], dtype=np.float64) for name in ("joint_positions", "joint_velocities", "applied_targets")}
    if any(value.shape != (count, len(JOINTS)) or not np.isfinite(value).all() for value in joints.values()):
        raise ValueError(f"every motion frame needs {len(JOINTS)} finite joint values")
    hole = _hole_frames(motion)
    origin = hole["nominal_mouth"] if hole is not None else rows[0]["positions"][BASE]
    frame = _BaseFrame(origin, rows[0]["orientations_wxyz"][BASE])

    cameras = None
    if rgb is not None:
        if len(rgb["camera_names"]) > m.max_cameras:
            raise ValueError("calibrated RGB camera count exceeds model.max_cameras")
        capture_rows = {int(source): row for row, source in enumerate(rgb["source_frame_indices"])}
        image_rows = [capture_rows[int(index)] for index in indices]
        # Evidence time is the measured camera clock when images exist.
        times = np.asarray(rgb["timestamps"][image_rows], dtype=np.float64)
        images = np.stack(
            [_resize_rgb_frames(np.asarray(rgb["images"][name][image_rows], np.uint8), m.image_size).transpose(0, 3, 1, 2)
             for name in rgb["camera_names"]],
            axis=1,
        )
        c = len(rgb["camera_names"])
        intrinsics = np.broadcast_to(rgb["intrinsics"][None], (count, c, 3, 3)).reshape(count, c, 9)
        extrinsics = rgb["extrinsics"][:, image_rows].transpose(1, 0, 2, 3).reshape(count, c, 16)
        cameras = {
            "images": images,
            "pixel_valid": np.ones((count, c, m.image_size, m.image_size), bool),
            "camera_valid": np.ones((count, c), bool),
            "calibration": np.concatenate([intrinsics, extrinsics], -1).astype(np.float32),
        }

    anchors = np.repeat(np.eye(4, dtype=np.float32)[None, None], count, 0).repeat(2, 1)
    for slot, body in ((0, BASE), (1, HAND)):
        anchors[:, slot, :3, :3] = frame.rotations(np.asarray([row["orientations_wxyz"][body] for row in rows]))
        anchors[:, slot, :3, 3] = frame.points([row["positions"][body] for row in rows])
    sensor = {
        "frame_valid": np.ones(count, bool),
        "timestamps": times.astype(np.float32),
        "arrival_times": times.astype(np.float32),
        "query_time": np.asarray(times[-1], np.float32),
        "actions": joints["applied_targets"].astype(np.float32),
        "robots": np.concatenate([joints["joint_positions"], joints["joint_velocities"]], -1).astype(np.float32),
        "task": _task_vector(motion, frame, m.task_dim),
        "observed_results": np.zeros((count, m.outcome_dim), np.float32),
        "result_valid": np.zeros((count, m.outcome_dim), bool),
        "segment_ids": np.minimum(np.arange(count) * m.max_segments // count, m.max_segments - 1).astype(np.int64),
        "anchor_poses": anchors,
        "metric_valid": np.asarray(True),
        "source_ids": np.asarray([stable_source_id(system_id, episode_id, int(index)) for index in indices], np.int64),
        "reference_version": np.asarray(0, np.int64),
    }

    # State targets describe the query time; the success label describes the episode end.
    success = task_outcome_success(outcome) if m.recorder_success_label == "task_outcome" else outcome.get(
        "experiment_success", outcome.get("task_success", outcome.get("success"))
    )
    success_valid = isinstance(success, bool)
    targets, diagnosis = _diagnosis(motion, outcome, frames, rows, frame, float(times[0]), float(times[-1]), config)
    targets["future_success"] = np.asarray(float(success) if success_valid else 0.0, np.float32)
    targets["future_success_valid"] = np.asarray(success_valid)
    recorder = _recorder(motion, rows, frame, config, float(times[-1]))
    rgb_manifest = None
    if rgb is not None:
        rgb_manifest = {
            "schema": "labutopia-calibrated-rgb-v2",
            "basename": Path(rgb["path"]).name,
            "sha256": rgb["sha256"],
            "camera_names": rgb["camera_names"],
            "capture_frame_count": int(len(rgb["timestamps"])),
            "camera_to_source_timestamp_max_abs_error_s": float(np.max(np.abs(rgb["timestamps"] - rgb["source_timestamps"]))),
        }
    field_manifest = {
        "schema": "labutopia-insertion-recorder-v2",
        "policy": m.recorder_policy,
        "coordinate_frame": "robot base at the first evidence frame",
        "joint_order": JOINTS,
        "anchor_bodies": ["panda_link0", "panda_hand"],
        "recorder_bodies": ["TubeReference"],
        "contact_pairs": ["left_finger->tube", "right_finger->tube"],
        "selected_frame_indices": indices.tolist(),
        "query_cutoff": query_cutoff,
        "calibrated_rgb": rgb_manifest,
        "all_source_fields": _source_field_manifest(motion, outcome, m.recorder_policy, outcome_bytes is not None),
    }
    archives = _source_archives(motion_path, motion_bytes, outcome_path if outcome_bytes else None, outcome_bytes, field_manifest)
    archives["diagnosis_reference_json"] = np.asarray(json.dumps(diagnosis, sort_keys=True))
    if rgb_manifest is not None:
        archives["rgb_record_manifest_json"] = np.asarray(json.dumps(rgb_manifest, sort_keys=True, ensure_ascii=False))
    episode = EpisodeArrays(sensor=sensor, targets=targets, cameras=cameras, recorder=recorder, archives=archives)
    report = {
        "motion_sha256": hashlib.sha256(motion_bytes).hexdigest(),
        "raw_frames": len(frames),
        "model_frames": count,
        "cameras": rgb["camera_names"] if rgb is not None else [],
        "success": success if success_valid else None,
    }
    return episode, report


def import_labutopia_episode(
    motion_path: str | Path,
    output_root: str | Path,
    *,
    config: Config,
    system_id: str | None = None,
    episode_id: str | None = None,
    split: str = "train",
    calibrated_rgb_path: str | Path | None = None,
) -> dict[str, Any]:
    """Append one run (one record per query fraction) to a dataset (``rch-pfn import-labutopia``)."""
    run = Path(motion_path).resolve().parent
    system_id = system_id or run.name
    episode_id = episode_id or run.name
    for fraction in config.model.recorder_query_fractions:
        name = query_episode_id(episode_id, fraction, config)
        episode, report = labutopia_episode(
            motion_path, config, system_id=system_id, episode_id=name, calibrated_rgb_path=calibrated_rgb_path,
            query_fraction=fraction,
        )
        manifest = append_episode(output_root, episode, config=config, backend=BACKEND, system_id=system_id, episode_id=name, split=split)
    return {**report, "episode": f"{system_id}/{episode_id}", "manifest_episodes": len(manifest["episodes"])}


def query_episode_id(episode_id: str, fraction: float, config: Config) -> str:
    """The record id of a run queried at ``fraction``: suffixed -qNNN (-qmNNN when negative) only
    when there are several."""
    if len(config.model.recorder_query_fractions) == 1:
        return episode_id
    return f"{episode_id}-q{'m' if fraction < 0 else ''}{round(abs(fraction) * 100):03d}"


def split_query_episode_id(record_id: str) -> tuple[str, float | None]:
    """Inverse of ``query_episode_id``: (run episode id, fraction or None)."""
    base, _, suffix = record_id.rpartition("-q")
    sign = -1 if suffix.startswith("m") else 1
    digits = suffix[1:] if sign < 0 else suffix
    return (base, sign * int(digits) / 100) if base and len(digits) == 3 and digits.isdigit() else (record_id, None)


# Protocol v2 split names -> dataset split names (the training loop reads train and val).
PROTOCOL_SPLITS = {"train": "train", "validation": "val", "test-system": "test_system", "test-composition": "test_composition"}


def physics_sanity(outcome: dict) -> str | None:
    """Protocol v2 section 9 gate: a run with slip > 100 mm or penetration > 1 mm is invalid. Penetration
    covers the insertion liner and, for the rotor runner (C2 v4), the liners of the other probed holes."""
    slip = outcome.get("held_relative_slip_m")
    monitors = [outcome.get("strict_geometry") or {}, *(outcome.get("rotor_hole_strict_geometry") or {}).values()]
    penetration = max((monitor or {}).get("max_raw_excess_m") or 0.0 for monitor in monitors)
    if slip is None:
        return "no held_relative_slip_m"
    if slip > 0.1 or penetration > 0.001:
        return f"slip {slip * 1000:.1f} mm, penetration {penetration * 1000:.1f} mm"
    return None


def _resolve_run(case_id: str, runs_dirs: list[Path]) -> Path | None:
    """The run of ``case_id`` with an outcome; a later directory's resample takes precedence."""
    run = None
    for directory in runs_dirs:
        candidates = sorted(directory.glob(f"{case_id}-rs*/episode")) or [directory / case_id / "episode"]
        for candidate in candidates:
            if (candidate / "outcome.json").exists():
                run = candidate
    return run


def _import_run(task: tuple) -> dict[str, str]:
    run, rgb, output_root, config, system_id, episode_id, split, fraction = task
    name = query_episode_id(episode_id, fraction, config)
    episode, _ = labutopia_episode(run / "motion.json", config, system_id=system_id, episode_id=name, calibrated_rgb_path=rgb,
                                   query_fraction=fraction)
    return write_episode(output_root, episode, config=config, backend=BACKEND, system_id=system_id, episode_id=name, split=split)


def import_system_group_runs(
    groups_dir: str | Path,
    runs_dirs: list[str | Path],
    output_root: str | Path,
    *,
    config: Config,
    rgb_dirs: list[str | Path] = (),
    workers: int = 1,
) -> dict[str, Any]:
    """Import the runs of a frozen system-group manifest (protocol v2) as one dataset.

    ``runs_dirs`` hold ``<case_id>/episode/{motion,outcome}.json``; a later directory's
    ``<case_id>-rs<N>`` resample replaces the original. Runs failing the physics-sanity gate
    are left out and reported. ``rgb_dirs`` may supply ``<case_id>/episode_0000.h5`` renders.
    Records are written first (``workers`` processes), the manifest once, then the dataset
    is validated once.
    """
    check_config(config)
    output_root = Path(output_root)
    if (output_root / "manifest.json").exists():
        raise FileExistsError(f"{output_root} already holds a dataset; import into a new directory")
    raw = json.loads((Path(groups_dir) / "episodes.json").read_text(encoding="utf-8"))
    episodes = raw["episodes"] if isinstance(raw, dict) else raw
    report: dict[str, Any] = {"imported": [], "excluded": [], "missing": [], "resampled": []}
    tasks = []
    for spec in episodes:
        case_id = spec["episode_id"].lower()
        run = _resolve_run(case_id, [Path(d) for d in runs_dirs])
        if run is None:
            report["missing"].append(case_id)
            continue
        reason = physics_sanity(json.loads((run / "outcome.json").read_text(encoding="utf-8")))
        if not reason and not (run / "motion.json").exists():
            reason = "no motion.json (the runner ended before writing it)"
        if reason:
            report["excluded"].append({"case": run.parent.name, "reason": reason})
            continue
        if run.parent.name != case_id:
            report["resampled"].append(run.parent.name)
        rgb = next((Path(d) / case_id / "episode_0000.h5" for d in rgb_dirs if (Path(d) / case_id / "episode_0000.h5").exists()), None)
        split = PROTOCOL_SPLITS[spec["split"]]
        tasks += [(run, rgb, output_root, config, spec["system_group_id"], spec["episode_id"].rsplit("-", 1)[-1], split, fraction)
                  for fraction in config.model.recorder_query_fractions]
        report["imported"].append({"case": run.parent.name, "split": split, "cameras": rgb is not None})
    if not tasks:
        raise ValueError("no run passed the import")
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            entries = list(pool.map(_import_run, tasks))
    else:
        entries = [_import_run(task) for task in tasks]
    write_manifest(output_root, config, BACKEND, entries)
    validate_manifest(output_root, config)
    report["counts"] = {split: sum(item["split"] == split for item in report["imported"]) for split in PROTOCOL_SPLITS.values()}
    (output_root / "import_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _json_bytes(path: Path) -> tuple[bytes, dict[str, Any]]:
    payload = path.read_bytes()
    try:
        value = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid LabUtopia JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"LabUtopia JSON root must be an object: {path}")
    return payload, value


def _json_field_paths(value: Any, path: str = "") -> list[str]:
    """Enumerate every JSON leaf using a stable wildcard path for arrays."""
    if isinstance(value, dict):
        paths: list[str] = []
        for key in sorted(value):
            paths.extend(_json_field_paths(value[key], f"{path}/{key}"))
        return paths or [path or "/"]
    if isinstance(value, list):
        if not value:
            return [path or "/"]
        if all(not isinstance(item, (dict, list)) for item in value):
            return [path or "/"]
        if all(_is_numeric_tree(item) for item in value):
            return [path or "/"]
        paths: list[str] = []
        for item in value:
            paths.extend(_json_field_paths(item, f"{path}/*"))
        return sorted(set(paths))
    return [path or "/"]


def _is_numeric_tree(value: Any) -> bool:
    if isinstance(value, list):
        return all(_is_numeric_tree(item) for item in value)
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _select_frames(
    frames: list[dict[str, Any]], capacity: int, available_indices: np.ndarray | None = None,
    dwell_frames: int = 0,
) -> np.ndarray:
    available = (
        np.arange(len(frames), dtype=np.int64)
        if available_indices is None
        else np.asarray(available_indices, dtype=np.int64)
    )
    if (
        available.ndim != 1
        or not len(available)
        or np.any(available < 0)
        or np.any(available >= len(frames))
        or np.any(np.diff(available) <= 0)
    ):
        raise ValueError("available recorder frame indices must be unique and strictly increasing")
    phase_ids = [str(frame.get("phase", "")) for frame in frames]
    # Only boundaries up to the last available frame matter; a query cutoff drops later ones.
    phase_boundaries = {
        index for index in range(1, int(available[-1]) + 1) if phase_ids[index] != phase_ids[index - 1]
    }
    available_set = set(available.tolist())
    if not phase_boundaries <= available_set:
        raise ValueError("RGB recorder did not capture every source phase boundary")
    if len(available) <= capacity:
        return available.copy()
    keep = {int(available[0]), int(available[-1])} | phase_boundaries
    if dwell_frames:
        # every probe_dwell segment keeps dwell_frames evenly spaced frames (all of a shorter one)
        dwell = [int(i) for i in available if phase_ids[int(i)] == "probe_dwell"]
        segments: list[list[int]] = []
        for index in dwell:
            if segments and index == segments[-1][-1] + 1:
                segments[-1].append(index)
            else:
                segments.append([index])
        for segment in segments:
            picks = np.linspace(0, len(segment) - 1, min(dwell_frames, len(segment)))
            keep |= {segment[int(round(p))] for p in picks}
    mandatory = sorted(keep)
    if len(mandatory) > capacity:
        raise ValueError("configured max_frames cannot retain every recorder phase boundary")
    # Greedy farthest-point fill: repeatedly add the available frame farthest from every
    # selected frame (the earliest one on ties).
    distance = np.abs(available[:, None] - np.asarray(mandatory)[None, :]).min(1)
    selected = list(mandatory)
    for _ in range(capacity - len(mandatory)):
        candidate = int(available[int(np.argmax(distance))])
        selected.append(candidate)
        distance = np.minimum(distance, np.abs(available - candidate))
    return np.asarray(sorted(selected), dtype=np.int64)


TASK_OUTCOME_CHECKS = ("insertion_depth", "tube_axis_alignment", "final_translation_settled", "final_rotation_settled")


def task_outcome_success(outcome: dict[str, Any]) -> bool | None:
    """Task success: inserted to depth, aligned and settled; in-hand slip and grip contact are not part of it."""
    checks = outcome.get("checks")
    if not isinstance(checks, dict) or any(type(checks.get(name)) is not bool for name in TASK_OUTCOME_CHECKS):
        return None
    return all(checks[name] for name in TASK_OUTCOME_CHECKS)


def _query_cutoff_indices(frames: list[dict[str, Any]], phase: str, fraction: float) -> tuple[np.ndarray, float]:
    """Raw frame indices visible at the query: those up to start(phase) + fraction * duration(phase).

    A negative fraction is a query between the protocol-v3 scripted touches, before ``phase``:
    with K touches (K contiguous probe_retreat segments), -j/K is the end of the retreat of touch
    K - j, e.g. -0.5 after touch 2 of 4 and -0.25 after touch 3. The tube is then out of the bore,
    so as at 0 % the current frame carries no contact; prefix pairs, identical up to touch 2,
    should not be told apart at -0.5 and should be at -0.25. With the rotor runner (C2 v4: four
    touches at hole A, four at hole B, then the insertion at C) -0.5 is the end of hole A.
    """
    if phase not in _PHASE_IDS:
        raise ValueError(f"recorder_query_phase {phase!r} is not a registered LabUtopia phase")
    phases = [str(row.get("phase", "")) for row in frames]
    times = np.asarray([row["time"] for row in frames], dtype=np.float64)
    if fraction < 0:
        ends = [index for index, name in enumerate(phases)
                if name == "probe_retreat" and (index + 1 == len(phases) or phases[index + 1] != "probe_retreat")]
        touch = len(ends) + fraction * len(ends)
        if not ends or abs(touch - round(touch)) > 1e-6 or round(touch) < 1:
            raise ValueError(f"query fraction {fraction} does not fall after a touch of {len(ends)}")
        last = ends[round(touch) - 1]
        cutoff = float(times[last])
        visible = np.flatnonzero(times <= cutoff + 1e-9)
        return visible.astype(np.int64), cutoff
    members = [index for index, name in enumerate(phases) if name == phase]
    if not members:
        raise ValueError(f"episode has no {phase!r} phase to place the query in")
    first = members[0]
    if any(phases[index] != phase for index in range(first, members[-1] + 1)):
        raise ValueError(f"phase {phase!r} must be one contiguous segment")
    end_time = times[members[-1] + 1] if members[-1] + 1 < len(frames) else times[members[-1]]
    cutoff = float(times[first] + fraction * (end_time - times[first]))
    visible = np.flatnonzero(times <= cutoff + 1e-9)
    if len(visible) < 2:
        raise ValueError("query cutoff leaves fewer than two frames of evidence")
    return visible.astype(np.int64), cutoff


def _decode_h5_text(value: Any) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def _resize_rgb_frames(images: np.ndarray, size: int) -> np.ndarray:
    """Resize recorder RGB frames without adding a PIL/torchvision dependency."""
    frames = np.asarray(images, dtype=np.uint8)
    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError(f"RGB recorder frames must have shape [T,H,W,3], got {frames.shape}")
    if frames.shape[1:3] == (size, size):
        return frames
    row_indices = np.rint(np.linspace(0, frames.shape[1] - 1, size)).astype(np.int64)
    col_indices = np.rint(np.linspace(0, frames.shape[2] - 1, size)).astype(np.int64)
    return frames[:, row_indices][:, :, col_indices]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_calibrated_rgb_outcome_metadata(
    outcome: dict[str, Any],
    recorded_outcome: dict[str, Any],
    outcome_policy: str,
) -> dict[str, Any]:
    """Validate HDF5 outcome metadata without discarding failure-safe records."""
    if outcome_policy not in {"success", "failure-safe"}:
        raise ValueError(f"unsupported calibrated RGB outcome policy: {outcome_policy!r}")
    required = ("success", "task_success", "strict_geometry_pass")
    for key in required:
        if type(outcome.get(key)) is not bool:
            raise ValueError(f"source outcome field {key!r} must be boolean")
        recorded = recorded_outcome.get(key)
        if not isinstance(recorded, (bool, np.bool_)):
            raise ValueError(f"RGB record outcome field {key!r} must be boolean")
        if bool(recorded) != outcome[key]:
            raise ValueError(f"RGB record outcome {key} does not match source outcome")
    if outcome_policy == "success" and not all(outcome[key] for key in required):
        raise ValueError("RGB record requires source outcome success=true")
    return outcome


def _load_calibrated_rgb(
    path: str | Path,
    motion_bytes: bytes,
    outcome_bytes: bytes | None,
    motion: dict[str, Any],
    outcome: dict[str, Any],
) -> dict[str, Any]:
    if h5py is None:
        raise RuntimeError("calibrated RGB import requires the optional h5py dependency")
    path = Path(path).resolve()
    if outcome_bytes is None:
        raise ValueError("calibrated RGB import requires the source outcome.json")
    with h5py.File(path, "r") as h5_file:
        attrs = h5_file.attrs
        if _decode_h5_text(attrs.get("schema", "")) != "labutopia-calibrated-rgb-v2":
            raise ValueError("unsupported LabUtopia calibrated RGB schema")
        if _decode_h5_text(attrs.get("capture_mode", "")) != "isaacsim_pose_replay":
            raise ValueError("RGB record is not marked as an Isaac Sim pose replay")
        expected_motion_hash = hashlib.sha256(motion_bytes).hexdigest()
        expected_outcome_hash = hashlib.sha256(outcome_bytes).hexdigest()
        if _decode_h5_text(attrs.get("source_motion_sha256", "")) != expected_motion_hash:
            raise ValueError("RGB record source motion hash does not match motion.json")
        if _decode_h5_text(attrs.get("source_outcome_sha256", "")) != expected_outcome_hash:
            raise ValueError("RGB record source outcome hash does not match outcome.json")
        task_properties: dict[str, Any] = {}
        if "task_properties" in h5_file:
            try:
                raw_task_properties = h5_file["task_properties"][()]
                task_properties = json.loads(_decode_h5_text(raw_task_properties))
            except (KeyError, TypeError, json.JSONDecodeError) as exc:
                raise ValueError("RGB record has invalid task_properties metadata") from exc
            if not isinstance(task_properties, dict):
                raise ValueError("RGB record task_properties must be a JSON object")
        validate_calibrated_rgb_outcome_metadata(
            outcome,
            {key: attrs.get(key) for key in ("success", "task_success", "strict_geometry_pass")},
            str(task_properties.get("outcome_policy", "success")),
        )

        try:
            camera_names = json.loads(_decode_h5_text(attrs["camera_names"]))
        except (KeyError, json.JSONDecodeError) as exc:
            raise ValueError("RGB record has invalid camera_names metadata") from exc
        if not isinstance(camera_names, list) or not camera_names or any(
            not isinstance(name, str) or not name for name in camera_names
        ):
            raise ValueError("RGB record camera names must be unique nonempty strings")
        if len(set(camera_names)) != len(camera_names):
            raise ValueError("RGB record camera names must be unique nonempty strings")
        if not {"third_person", "wrist"} <= set(camera_names):
            raise ValueError("RGB record must include third_person and wrist cameras")
        if _decode_h5_text(attrs.get("coordinate_convention", "")) != (
            "camera_to_initial_robot_base, meters, USD camera axes"
        ):
            raise ValueError("RGB record camera extrinsic convention is unsupported")
        if _decode_h5_text(attrs.get("timestamp_convention", "")) != (
            "measured Isaac Sim camera rendering_time_s; source motion time is stored separately"
        ):
            raise ValueError("RGB record timestamp convention is unsupported")

        frames = motion.get("frames", [])
        timestamps = np.asarray(h5_file["timestamps"], dtype=np.float64)
        source_timestamps = np.asarray(h5_file["source_timestamps"], dtype=np.float64)
        camera_timestamps = np.asarray(h5_file["camera_timestamps"], dtype=np.float64)
        source_indices = np.asarray(h5_file["source_frame_indices"], dtype=np.int64)
        camera_valid = np.asarray(h5_file["camera_valid"], dtype=bool)
        intrinsics = np.asarray(h5_file["camera_intrinsics"], dtype=np.float64)
        extrinsics = np.asarray(h5_file["camera_extrinsics"], dtype=np.float64)
        render_numbers = np.asarray(h5_file["render_sequence_numbers"], dtype=np.int64)
        render_frame_references = np.asarray(h5_file["render_frame_references"], dtype=np.int64)
        distortion = np.asarray(h5_file["camera_distortion"], dtype=np.float64)
        recorded_agent_pose = np.asarray(h5_file["agent_pose"], dtype=np.float64)
        recorded_actions = np.asarray(h5_file["actions"], dtype=np.float64)
        camera_count, capture_count = len(camera_names), len(timestamps)
        if (
            capture_count < 1
            or timestamps.ndim != 1
            or np.any(~np.isfinite(timestamps))
            or np.any(np.diff(timestamps) <= 0)
        ):
            raise ValueError("RGB capture timestamps must be finite and strictly increasing")
        if source_timestamps.shape != (capture_count,) or not np.isfinite(source_timestamps).all() or np.any(
            np.diff(source_timestamps) <= 0
        ):
            raise ValueError("source motion timestamps must be finite and strictly increasing")
        if camera_timestamps.shape != (camera_count, capture_count):
            raise ValueError("camera timestamp axes do not match the RGB capture")
        if not np.allclose(camera_timestamps, timestamps[None, :], rtol=0, atol=1e-6):
            raise ValueError("camera timestamps are not aligned to source simulation time")
        if source_indices.shape != (capture_count,) or np.any(np.diff(source_indices) <= 0):
            raise ValueError("source frame indices must be unique and strictly increasing")
        if np.any(source_indices < 0) or np.any(source_indices >= len(frames)):
            raise ValueError("source frame index is outside motion.json")
        source_times = np.asarray([frames[int(index)]["time"] for index in source_indices], dtype=np.float64)
        if not np.allclose(source_timestamps, source_times, rtol=0, atol=1e-9):
            raise ValueError("RGB source timestamps do not match their indexed source motion frames")
        expected_agent_pose = np.asarray(
            [frames[int(index)]["joint_positions"] for index in source_indices], dtype=np.float64
        )
        expected_actions = np.asarray(
            [frames[int(index)]["applied_targets"] for index in source_indices], dtype=np.float64
        )
        if recorded_agent_pose.shape != expected_agent_pose.shape or not np.allclose(
            recorded_agent_pose, expected_agent_pose, rtol=0, atol=1e-6
        ):
            raise ValueError("HDF5 joint states do not match their indexed source motion frames")
        if recorded_actions.shape != expected_actions.shape or not np.allclose(
            recorded_actions, expected_actions, rtol=0, atol=1e-6
        ):
            raise ValueError("HDF5 actions do not match their indexed source motion frames")
        if camera_valid.shape != (camera_count, capture_count) or not camera_valid.all():
            raise ValueError("every RGB camera frame must be marked valid")
        if render_numbers.shape != (camera_count, capture_count) or np.any(
            np.diff(render_numbers, axis=1) <= 0
        ) or not np.all(render_numbers == render_numbers[0:1, :]):
            raise ValueError("render sequence axes do not match the RGB capture")
        if render_frame_references.shape != (camera_count, capture_count, 2):
            raise ValueError("Isaac Sim render frame references do not match the RGB capture")
        if np.any(render_frame_references[..., 0] < 0) or np.any(
            render_frame_references[..., 1] <= 0
        ) or not np.all(render_frame_references == render_frame_references[0:1, :, :]):
            raise ValueError("RGB cameras do not share valid Isaac Sim render frame references")
        if intrinsics.shape != (camera_count, 3, 3) or extrinsics.shape != (
            camera_count,
            capture_count,
            4,
            4,
        ):
            raise ValueError("camera calibration axes do not match camera/frame counts")
        if distortion.shape != (camera_count, 5) or not np.isfinite(distortion).all():
            raise ValueError("camera distortion coefficients must have shape [camera,5]")
        if not np.allclose(distortion, 0.0, rtol=0, atol=1e-12):
            raise ValueError("PFN calibration currently supports undistorted pinhole cameras only")
        if not np.isfinite(intrinsics).all() or not np.isfinite(extrinsics).all():
            raise ValueError("camera calibration contains non-finite values")
        if np.any(intrinsics[:, 0, 0] <= 0) or np.any(intrinsics[:, 1, 1] <= 0):
            raise ValueError("camera focal lengths must be positive")
        if not np.allclose(intrinsics[:, 2, :], [0.0, 0.0, 1.0], rtol=0, atol=1e-6):
            raise ValueError("camera intrinsics must use the pinhole K convention")
        if not np.allclose(extrinsics[..., 3, :], [0.0, 0.0, 0.0, 1.0], rtol=0, atol=1e-6):
            raise ValueError("camera extrinsics must be homogeneous camera-to-base transforms")
        rotations = extrinsics[..., :3, :3]
        identity = np.broadcast_to(np.eye(3), rotations.shape)
        if not np.allclose(rotations @ np.swapaxes(rotations, -1, -2), identity, rtol=0, atol=1e-3):
            raise ValueError("camera extrinsic rotations are not orthonormal")

        rgb = {}
        for name in camera_names:
            dataset_name = f"{name}_rgb"
            if dataset_name not in h5_file:
                raise ValueError(f"RGB record is missing dataset {dataset_name}")
            images = h5_file[dataset_name]
            if images.ndim != 4 or images.shape[0] != capture_count or images.shape[-1] != 3:
                raise ValueError(f"invalid RGB frame shape for {name}: {images.shape}")
            if images.dtype != np.dtype(np.uint8):
                raise ValueError(f"RGB dataset {dataset_name} must use uint8 pixels")
            selected_images = np.asarray(images)
            if not selected_images.any() or np.any(
                selected_images.reshape(capture_count, -1).std(axis=1) < 1.0
            ):
                raise ValueError(f"RGB dataset {dataset_name} contains a blank frame")
            rgb[name] = selected_images

    return {
        "path": path,
        "sha256": _sha256_file(path),
        "camera_names": camera_names,
        "timestamps": timestamps,
        "source_timestamps": source_timestamps,
        "camera_timestamps": camera_timestamps,
        "source_frame_indices": source_indices,
        "camera_valid": camera_valid,
        "intrinsics": intrinsics,
        "extrinsics": extrinsics,
        "render_sequence_numbers": render_numbers,
        "render_frame_references": render_frame_references,
        "images": rgb,
    }


def _source_archives(motion_path: Path, motion_bytes: bytes, outcome_path: Path | None, outcome_bytes: bytes | None, field_manifest: dict[str, Any]) -> dict[str, np.ndarray]:
    archives: dict[str, np.ndarray] = {
        "motion_json": np.frombuffer(motion_bytes, dtype=np.uint8).copy(),
        "field_manifest_json": np.asarray(json.dumps(field_manifest, sort_keys=True, ensure_ascii=False)),
    }
    if outcome_bytes is not None:
        archives["outcome_json"] = np.frombuffer(outcome_bytes, dtype=np.uint8).copy()
    source_manifest = []
    source_candidates = sorted(motion_path.parent.glob("*.json"))
    for path in source_candidates:
        if path == motion_path or (outcome_path is not None and path == outcome_path):
            continue
        payload = path.read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        key = f"source_file_{digest}"
        archives[key] = np.frombuffer(payload, dtype=np.uint8).copy()
        source_manifest.append(
            {"name": path.name, "array_key": key, "sha256": digest, "bytes": len(payload)}
        )
    archive_manifest = {
        "artifacts": [
            {"name": motion_path.name, "array_key": "motion_json", "sha256": hashlib.sha256(motion_bytes).hexdigest(), "bytes": len(motion_bytes)},
            *(
                [{"name": outcome_path.name, "array_key": "outcome_json", "sha256": hashlib.sha256(outcome_bytes).hexdigest(), "bytes": len(outcome_bytes)}]
                if outcome_path is not None and outcome_bytes is not None else []
            ),
            *source_manifest,
        ]
    }
    archives["source_manifest_json"] = np.asarray(
        json.dumps(archive_manifest, sort_keys=True, ensure_ascii=False)
    )
    return archives
