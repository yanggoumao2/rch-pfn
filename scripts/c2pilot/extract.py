"""Extract causal features and t1 labels from one C2 pilot episode.

The model-facing features come only from ``motion.json`` frames at or before t1:
grasp force and applied joint targets minus measured joint positions.  The C-hole
geometry and the 480 Hz tube pose are used only for the target labels.  No outcome
file or model-observations log is read.

The eight early bins cover descend, dwell and retreat, clipped at t_d.  ``transfer`` summarizes the three final B-to-C schedule
segments (lift clear of B, arc to C, approach C), one row per interval.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


TIP_IN_TUBE_M = np.array([0.0, 0.0, -0.126], dtype=np.float64)
TD_AFTER_DWELL_S = 0.5
TD_WINDOW_S = 0.05
TIME_EPS_S = 1e-9
JOINT_COUNT = 9


def _finite_scalar(value: Any, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not np.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


def _vector(value: Any, length: int, name: str) -> np.ndarray:
    try:
        result = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite vector of length {length}") from exc
    if result.shape != (length,) or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a finite vector of length {length}")
    return result


def _quat_matrix_wxyz(value: Any, name: str) -> np.ndarray:
    q = _vector(value, 4, name)
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        raise ValueError(f"{name} is a zero quaternion")
    w, x, y, z = q / norm
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def _rotation_mean(rotations: np.ndarray) -> np.ndarray:
    """Chordal L2 mean, matching scipy Rotation.mean() without importing scipy."""
    if rotations.ndim != 3 or rotations.shape[1:] != (3, 3) or not len(rotations):
        raise ValueError("cannot average an empty or malformed rotation sequence")
    u, _, vh = np.linalg.svd(rotations.mean(axis=0))
    correction = np.eye(3)
    correction[2, 2] = 1.0 if np.linalg.det(u @ vh) >= 0.0 else -1.0
    return u @ correction @ vh


def _hand_tube_transform(sample: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    hand_p = _vector(sample.get("hand_position_world_m"), 3, "hand_position_world_m")
    tube_p = _vector(sample.get("tube_position_world_m"), 3, "tube_position_world_m")
    hand_r = _quat_matrix_wxyz(sample.get("hand_orientation_wxyz"), "hand_orientation_wxyz")
    tube_r = _quat_matrix_wxyz(sample.get("tube_orientation_wxyz"), "tube_orientation_wxyz")
    return hand_r.T @ tube_r, hand_r.T @ (tube_p - hand_p)


def _mean_hand_tube(samples: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    if not samples:
        raise ValueError("no 480 Hz pose samples in the requested interval")
    transforms = [_hand_tube_transform(sample) for sample in samples]
    rotation = _rotation_mean(np.asarray([value[0] for value in transforms]))
    position = np.mean([value[1] for value in transforms], axis=0)
    return rotation, position


def _pose_tip_world(sample: dict[str, Any]) -> np.ndarray:
    position = _vector(sample.get("tube_position_world_m"), 3, "tube_position_world_m")
    rotation = _quat_matrix_wxyz(sample.get("tube_orientation_wxyz"), "tube_orientation_wxyz")
    return position + rotation @ TIP_IN_TUBE_M


def _prefix(rows: Any, time_key: str, cutoff_s: float, label: str, *,
            inclusive: bool = False) -> list[tuple[float, dict[str, Any]]]:
    """Read the chronological prefix at/before or strictly before cutoff, then stop."""
    if not isinstance(rows, list):
        raise ValueError(f"motion.{label} must be an array")
    kept: list[tuple[float, dict[str, Any]]] = []
    previous = -np.inf
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"motion.{label}[{index}] must be an object")
        time = _finite_scalar(row.get(time_key), f"motion.{label}[{index}].{time_key}")
        past_cutoff = time > cutoff_s if inclusive else time >= cutoff_s
        if past_cutoff:
            break
        if time < previous:
            raise ValueError(f"motion.{label} times must be chronological before the cutoff")
        kept.append((time, row))
        previous = time
    return kept


def _schedule(motion: dict[str, Any]) -> tuple[list[dict[str, Any]], float, float, int, str]:
    probe = motion.get("probe")
    if not isinstance(probe, dict):
        raise ValueError("motion.probe must be an object")
    insert_start = _finite_scalar(probe.get("insert_start_s"), "probe.insert_start_s")
    rows = probe.get("schedule")
    if not isinstance(rows, list) or not rows:
        raise ValueError("probe.schedule must be a nonempty array")
    schedule: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"probe.schedule[{index}] must be an object")
        start = _finite_scalar(row.get("start_s"), f"probe.schedule[{index}].start_s")
        end = _finite_scalar(row.get("end_s"), f"probe.schedule[{index}].end_s")
        if not start < end:
            raise ValueError(f"probe.schedule[{index}] must have start_s < end_s")
        schedule.append({**row, "start_s": start, "end_s": end})

    if not insert_start > 0:
        raise ValueError("probe.insert_start_s must be positive")
    dwells = [row for row in schedule if row.get("phase") == "probe_dwell" and row["end_s"] < insert_start + TIME_EPS_S]
    if not dwells:
        raise ValueError("probe.schedule has no pre-insert probe_dwell")
    last_dwell = max(dwells, key=lambda row: row["end_s"])
    try:
        touch = int(last_dwell["touch"])
        hole = str(last_dwell["hole"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("last probe_dwell must include an integer touch and hole") from exc
    td = last_dwell["end_s"] + TD_AFTER_DWELL_S
    retreats = [row for row in schedule if row.get("phase") == "probe_retreat"
                and row.get("touch") == last_dwell.get("touch") and row.get("hole") == last_dwell.get("hole")]
    if len(retreats) != 1 or not retreats[0]["start_s"] - TIME_EPS_S <= td <= retreats[0]["end_s"] + TIME_EPS_S:
        raise ValueError(f"t_d={td:.9f}s is not inside the final probe retreat")
    if not td < insert_start:
        raise ValueError("t_d must precede probe.insert_start_s")
    return schedule, insert_start, td, touch, hole


def _probe_intervals(motion: dict[str, Any], schedule: list[dict[str, Any]]) -> list[dict[str, Any]]:
    probe = motion["probe"]
    touch_holes = probe.get("touch_hole")
    offsets = probe.get("touches_uv_m")
    if touch_holes != ["A"] * 4 + ["B"] * 4:
        raise ValueError("C2 extraction requires exactly eight probe.touch_hole entries")
    if not isinstance(offsets, list) or len(offsets) != 8:
        raise ValueError("C2 extraction requires exactly eight probe.touches_uv_m entries")
    out = []
    for touch in range(8):
        phases = {phase: [row for row in schedule if row.get("touch") == touch and row.get("phase") == phase]
                  for phase in ("probe_descend", "probe_dwell", "probe_retreat")}
        if any(len(values) != 1 for values in phases.values()):
            raise ValueError(f"touch {touch} must have one descend, dwell, and retreat interval")
        hole = str(touch_holes[touch])
        if hole not in ("A", "B"):
            raise ValueError(f"touch {touch} must be at hole A or B; got {hole!r}")
        if any(str(values[0].get("hole")) != hole for values in phases.values()):
            raise ValueError(f"touch {touch} schedule hole differs from probe.touch_hole")
        descend, dwell, retreat = (phases[name][0] for name in ("probe_descend", "probe_dwell", "probe_retreat"))
        if not (descend["start_s"] <= descend["end_s"] <= dwell["start_s"] <= dwell["end_s"]
                <= retreat["start_s"] <= retreat["end_s"]):
            raise ValueError(f"touch {touch} probe phase intervals are not chronological")
        out.append({"touch": touch, "hole": hole, "start_s": descend["start_s"], "end_s": retreat["end_s"]})
    return out


def _transfer_intervals(schedule: list[dict[str, Any]], last_touch: int, last_hole: str,
                        insert_start: float) -> list[dict[str, Any]]:
    retreat = [row for row in schedule if row.get("phase") == "probe_retreat"
               and row.get("touch") == last_touch and str(row.get("hole")) == last_hole]
    if len(retreat) != 1:
        raise ValueError("cannot identify the final probe retreat for the B-to-C transfer")
    after = retreat[0]["end_s"]
    intervals = [row for row in schedule
                 if row["start_s"] >= after - TIME_EPS_S and row["end_s"] <= insert_start + TIME_EPS_S
                 and row.get("phase") in ("transfer", "approach")]
    intervals.sort(key=lambda row: row["start_s"])
    signature = [(row.get("phase"), str(row.get("hole"))) for row in intervals]
    if signature != [("transfer", "B"), ("transfer", "C"), ("approach", "C")]:
        raise ValueError(f"expected final B-to-C bins transfer/B, transfer/C, approach/C; found {signature}")
    return intervals


def _force_world_n(frame: dict[str, Any]) -> np.ndarray:
    contacts = frame.get("grasp_contacts") or {}
    if not isinstance(contacts, dict):
        raise ValueError("frame.grasp_contacts must be an object when present")
    total = np.zeros(3, dtype=np.float64)
    for side in ("left", "right"):
        data = contacts.get(side) or {}
        if not isinstance(data, dict):
            raise ValueError(f"grasp_contacts.{side} must be an object when present")
        force = data.get("force_world_n")
        if force is None:
            raise ValueError(f"missing {side} finger force")
        total += _vector(force, 3, f"grasp_contacts.{side}.force_world_n")
    return total


def _summarize_interval(name: str, start: float, end: float,
                        frames: list[tuple[float, dict[str, Any]]]) -> list[float]:
    selected = [(time, row) for time, row in frames if start <= time < end]
    if not selected:
        raise ValueError(f"interval {name!r} [{start:.9f}, {end:.9f}) has no motion frames before t1")
    force = np.asarray([_force_world_n(row) for _, row in selected], dtype=np.float64)
    residual = []
    for index, (_, row) in enumerate(selected):
        actual = _vector(row.get("joint_positions"), JOINT_COUNT, f"joint_positions in {name}[{index}]")
        command = _vector(row.get("applied_targets"), JOINT_COUNT, f"applied_targets in {name}[{index}]")
        residual.append(command - actual)
    residual_array = np.asarray(residual, dtype=np.float64)
    force_norm = np.linalg.norm(force, axis=1)

    # 6 statistics of net grasp force and 3 for each of the 9 joints.
    # No interval metadata or privileged quantities are included.
    return np.concatenate([
        force.mean(axis=0),
        [force_norm.mean(), np.sqrt(np.mean(force_norm ** 2)), force_norm.max()],
        residual_array.mean(axis=0),
        np.sqrt(np.mean(residual_array ** 2, axis=0)),
        np.max(np.abs(residual_array), axis=0),
    ]).tolist()


def _no_c_contact(samples: list[tuple[float, dict[str, Any]]]) -> None:
    for time, sample in samples:
        oracle = sample.get("liner_contact_oracle")
        per_liner = oracle.get("per_liner") if isinstance(oracle, dict) else None
        c = per_liner.get("C") if isinstance(per_liner, dict) else None
        if not isinstance(c, (list, tuple)) or not c:
            raise ValueError(f"missing liner_contact_oracle.per_liner.C at {time:.9f}s")
        try:
            count = float(c[0])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid C liner contact count at {time:.9f}s") from exc
        if not np.isfinite(count) or count != 0.0:
            raise ValueError(f"C liner contact occurred before t1 at {time:.9f}s (count={count})")


def extract(episode: Path) -> dict[str, Any]:
    """Return causal C2 pilot features and labels from ``episode/motion.json``.

    ``episode`` is the directory containing ``motion.json`` (and may also contain
    ``model-observations.jsonl``).  The latter is intentionally not read because it
    carries no measured force in the verified V5 schema.
    """
    episode = Path(episode)
    try:
        motion = json.loads((episode / "motion.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read {episode / 'motion.json'}: {exc}") from exc
    if not isinstance(motion, dict):
        raise ValueError("motion.json root must be an object")

    schedule, insert_start, td_s, last_touch, last_hole = _schedule(motion)
    if last_hole != "B":
        raise ValueError(f"final scripted probe must be at B; found {last_hole!r}")

    trace_prefix = _prefix(motion.get("actual_pose_samples_480hz"), "time_s", insert_start,
                           "actual_pose_samples_480hz")
    if not trace_prefix:
        raise ValueError("actual_pose_samples_480hz has no sample before insert_start_s")
    t1_s, t1_sample = trace_prefix[-1]
    if insert_start - t1_s > 1/480 + TIME_EPS_S or trace_prefix[0][0] > TIME_EPS_S or any(
            abs(t2 - t - 1/480) > TIME_EPS_S for (t, _), (t2, _) in zip(trace_prefix, trace_prefix[1:])):
        raise ValueError("incomplete 480 Hz trajectory")
    if t1_s < td_s:
        raise ValueError("t1 must follow t_d")
    if not any(row.get("phase") == "approach" and row.get("hole") == "C"
               and row["start_s"] <= t1_s < row["end_s"] for row in schedule):
        raise ValueError("last pre-insert 480 Hz sample is not inside the approach to C")
    causal_trace = [(time, sample) for time, sample in trace_prefix if time <= t1_s + TIME_EPS_S]
    _no_c_contact(causal_trace)

    td_samples = [sample for time, sample in trace_prefix
                  if td_s - TD_WINDOW_S - TIME_EPS_S <= time <= td_s + TIME_EPS_S]
    td_rotation, td_position = _mean_hand_tube(td_samples)
    t1_rotation, t1_position = _hand_tube_transform(t1_sample)
    td_tip_hand = td_position + td_rotation @ TIP_IN_TUBE_M
    t1_tip_hand = t1_position + t1_rotation @ TIP_IN_TUBE_M
    # Express lateral slip in the two transverse tube axes at decision time.
    drift = td_rotation[:, :2].T @ (t1_tip_hand - td_tip_hand) * 1000.0

    holes = (((motion.get("perturbation") or {}).get("rotor") or {}).get("holes"))
    hole_c = holes.get("C") if isinstance(holes, dict) else None
    if not isinstance(hole_c, dict):
        raise ValueError("motion.perturbation.rotor.holes.C is required for the target label")
    mouth = _vector(hole_c.get("actual_mouth_world_m"), 3, "C.actual_mouth_world_m")
    u_nominal = _vector(hole_c.get("u_world"), 3, "C.u_world")
    v_nominal = _vector(hole_c.get("v_world"), 3, "C.v_world")
    tip_world = _pose_tip_world(t1_sample)
    target_delta = mouth - tip_world
    target = np.array([target_delta @ u_nominal, target_delta @ v_nominal], dtype=np.float64) * 1000.0

    frames_prefix = _prefix(motion.get("frames"), "time", t1_s, "frames", inclusive=True)
    frames_prefix = [(time, frame) for time, frame in frames_prefix if time < insert_start]
    if not frames_prefix:
        raise ValueError("motion.frames has no rows at or before t1")
    if frames_prefix[0][0] > 1/120 or t1_s - frames_prefix[-1][0] > 1/120 + TIME_EPS_S or any(
            abs(t2 - t - 1/120) > TIME_EPS_S for (t, _), (t2, _) in zip(frames_prefix, frames_prefix[1:])):
        raise ValueError("incomplete 120 Hz command trace")
    commands = []
    for index, (time, frame) in enumerate(frames_prefix):
        command = _vector(frame.get("applied_targets"), JOINT_COUNT, f"frames[{index}].applied_targets")
        commands.append([time, *command.tolist()])
    command_bytes = json.dumps(commands, separators=(",", ":"), allow_nan=False).encode("utf-8")
    commands_sha256 = hashlib.sha256(command_bytes).hexdigest()

    probes = _probe_intervals(motion, schedule)
    early = []
    for item in probes:
        early.extend(_summarize_interval(
            f"probe_{item['touch']}", item["start_s"], min(item["end_s"], td_s), frames_prefix))
    transfer = []
    for item in _transfer_intervals(schedule, last_touch, last_hole, insert_start):
        transfer.extend(_summarize_interval(
            f"{item['phase']}_{item['hole']}", item["start_s"], item["end_s"], frames_prefix))

    return {
        "early": early,
        "transfer": transfer,
        "drift_mm": [float(drift[0]), float(drift[1])],
        "target_mm": [float(target[0]), float(target[1])],
        "commands_sha256": commands_sha256,
        "td_s": float(td_s),
        "t1_s": float(t1_s),
    }
