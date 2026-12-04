"""Shared test builders: configs, synthetic batch-one evidence and LabUtopia source files."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import torch

from rch_pfn.config import Config, ModelConfig, PriorConfig, TrainConfig, load_config
from rch_pfn.schema import CameraEvidence, CameraTargets, EvidenceBatch, TrainingTargets

REPO_ROOT = Path(__file__).resolve().parents[1]
SMOKE = REPO_ROOT / "configs" / "smoke.yaml"


def smoke_config() -> Config:
    return load_config(SMOKE)


def tiny_config() -> Config:
    """Smallest configuration that exercises every code path quickly."""
    return Config(
        model=ModelConfig(
            image_size=32, patch_size=8, vision_dim=32, vision_layers=1, vision_heads=4, dim=32,
            heads=4, slots=8, slot_iterations=1, relation_layers=1, core_layers=1, graph_layers=1,
            prediction_layers=1, predictive_samples=2, ff_multiplier=2, modes=2, covariance_rank=2,
            max_cameras=1, max_frames=8, max_segments=8, time_bins=4,
        ),
        train=TrainConfig(seed=127, steps=2, batch_size=2, eval_every=1, save_every=1),
        prior=PriorConfig(systems=3, episodes_per_system=1, frames=4, min_objects=2, max_objects=3,
                          occlusion_probability=0.5, noise_std=0.005),
    )


def labutopia_config(policy: str, **model) -> Config:
    config = smoke_config()
    values = {"action_dim": 9, "robot_dim": 18, "max_frames": 8, "recorder_policy": policy, **model}
    return replace(config, model=replace(config.model, **values))


def evidence_and_targets(cfg: ModelConfig, *, cameras: bool = True, frames: int = 2, seed: int = 20261025):
    """One synthetic scene with a single object and (optionally) one camera."""
    b, t, c, h = 1, frames, 1, cfg.image_size
    rng = torch.Generator().manual_seed(seed)
    evidence = EvidenceBatch(
        frame_valid=torch.ones((b, t), dtype=torch.bool),
        timestamps=torch.arange(t, dtype=torch.float32)[None],
        arrival_times=torch.arange(t, dtype=torch.float32)[None],
        query_time=torch.tensor([float(t - 1)]),
        actions=torch.rand((b, t, cfg.action_dim), generator=rng),
        robots=torch.rand((b, t, cfg.robot_dim), generator=rng),
        task=torch.rand((b, cfg.task_dim), generator=rng),
        observed_results=torch.zeros((b, t, cfg.outcome_dim)),
        result_valid=torch.zeros((b, t, cfg.outcome_dim), dtype=torch.bool),
        segment_ids=torch.arange(t)[None],
        anchor_poses=torch.eye(4).expand(b, t, 2, 4, 4).clone(),
        metric_valid=torch.tensor([False]),
        source_ids=(100 + torch.arange(t))[None],
        reference_version=torch.tensor([3]),
    )
    targets = TrainingTargets(
        poses=torch.zeros((b, 1, 6)),
        pose_valid=torch.ones((b, 1, 6), dtype=torch.bool),
        entity_valid=torch.ones((b, 1), dtype=torch.bool),
        change_times=torch.zeros((b, 1, 1), dtype=torch.long),
        change_valid=torch.zeros((b, 1, 1), dtype=torch.bool),
        future_actions=torch.rand((b, cfg.action_dim), generator=rng),
        future_response=torch.zeros((b, cfg.robot_dim)),
        future_response_valid=torch.ones((b, cfg.robot_dim), dtype=torch.bool),
        future_success=torch.ones((b,)),
        future_success_valid=torch.ones((b,), dtype=torch.bool),
    )
    if not cameras:
        return evidence, targets
    masks = torch.zeros((b, t, 1, h, h), dtype=torch.bool)
    masks[..., : h // 2, : h // 2] = True
    evidence = replace(
        evidence,
        cameras=CameraEvidence(
            images=torch.rand((b, t, c, 3, h, h), generator=rng),
            pixel_valid=torch.ones((b, t, c, h, h), dtype=torch.bool),
            camera_valid=torch.ones((b, t, c), dtype=torch.bool),
            calibration=torch.zeros((b, t, c, 25)),
        ),
    )
    targets = replace(
        targets,
        cameras=CameraTargets(
            instance_masks=masks,
            visibility=torch.ones((b, t, 1)),
            future_image=torch.zeros((b, c, 3, h, h)),
            future_image_valid=torch.ones((b, c), dtype=torch.bool),
        ),
    )
    return evidence, targets


def write_episode_files(root: Path) -> tuple[Path, bytes, bytes]:
    episode = root / "episode-001"
    episode.mkdir(parents=True)
    body_paths = [f"/World/robot/panda_link{index}" for index in range(9)] + [
        "/World/robot/panda_hand",
        "/World/robot/panda_leftfinger",
        "/World/robot/panda_rightfinger",
        "/World/InsertionStation/SeatFrame/TubeReference",
    ]
    frames = []
    for index, phase in enumerate(("post_reset", "hold", "insert", "insert")):
        positions = [[1.0 + index * 0.01, 2.0 + body * 0.001, 3.0] for body in range(13)]
        contacts = {}
        for side in ("left", "right"):
            count = int(index == 2)
            contacts[side] = {
                "force_world_n": [1.0, 0.0, 0.0] if count else [0.0, 0.0, 0.0],
                "normal_force_sum_n": float(count),
                "points_world_m": [[1.25, 2.5, 3.75]] if count else [],
                "normals_world": [[0.0, 0.0, 1.0]] if count else [],
                "separations_m": [0.001] if count else [],
                "count": count,
            }
        frames.append(
            {
                "time": index * 0.01,
                "phase": phase,
                "positions": positions,
                "orientations_wxyz": [[1.0, 0.0, 0.0, 0.0] for _ in range(13)],
                "joint_positions": [index * 0.01] * 7 + [0.02, 0.03],
                "joint_velocities": [0.1] * 9,
                "joint_targets": [0.2] * 9,
                "applied_targets": [0.15] * 9,
                "grasp_contacts": contacts,
                "future_unknown_frame_field": {"nested": [None, "保留"]},
            }
        )
    trace = [
        {
            "physics_step": index,
            "time_s": index * 0.002,
            "phase": "insert",
            "hand_position_world_m": [1.0 + index * 0.001, 2.0, 3.0],
            "hand_orientation_wxyz": [1.0, 0.0, 0.0, 0.0],
            "tube_position_world_m": [1.1 + index * 0.001, 2.0, 3.0],
            "tube_orientation_wxyz": [1.0, 0.0, 0.0, 0.0],
        }
        for index in range(16)
    ]
    motion = {
        "body_paths": body_paths,
        "frames": frames,
        "actual_pose_samples_480hz": trace,
        "liner_contact_monitor_480hz": {"sample_count": 64, "by_phase": {"insert": {"contact_sample_count": 2}}},
        "unknown_root_field": {"unicode": "完整保留", "null": None},
    }
    outcome = {"experiment_success": True, "failure_reasons": [], "unknown_outcome_field": {"x": 1}}
    motion_bytes = (json.dumps(motion, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
    outcome_bytes = (json.dumps(outcome, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
    motion_path = episode / "motion.json"
    (episode / "outcome.json").write_bytes(outcome_bytes)
    motion_path.write_bytes(motion_bytes)
    return motion_path, motion_bytes, outcome_bytes


def write_calibrated_rgb(
    path: Path,
    motion_path: Path,
    motion_bytes: bytes,
    outcome_bytes: bytes,
    *,
    offset_wrist_timestamp: float = 0.0,
) -> Path:
    motion = json.loads(motion_bytes)
    outcome = json.loads(outcome_bytes)
    outcome.update(success=True, task_success=True, strict_geometry_pass=True)
    outcome_bytes = (json.dumps(outcome, separators=(",", ":")) + "\n").encode()
    motion_path.with_name("outcome.json").write_bytes(outcome_bytes)
    times = np.asarray([frame["time"] for frame in motion["frames"]], dtype=np.float64)
    camera_names = ["third_person", "wrist"]
    intrinsics = np.asarray(
        [[[8.0, 0.0, 2.0], [0.0, 8.0, 2.0], [0.0, 0.0, 1.0]]] * 2,
        dtype=np.float64,
    )
    extrinsics = np.repeat(np.eye(4, dtype=np.float64)[None, None], 2, axis=0)
    extrinsics = np.repeat(extrinsics, len(times), axis=1)
    extrinsics[1, :, 0, 3] = 0.2
    rgb = np.zeros((len(times), 224, 224, 3), dtype=np.uint8)
    rgb[:, :, :, 0] = np.arange(224, dtype=np.uint8)[None, None, :] + 16
    rgb[:, :, :, 1] = np.arange(len(times), dtype=np.uint8)[:, None, None] * 16 + 32
    with h5py.File(path, "w") as h5_file:
        h5_file.attrs["schema"] = "labutopia-calibrated-rgb-v2"
        h5_file.attrs["camera_names"] = json.dumps(camera_names)
        h5_file.attrs["coordinate_convention"] = "camera_to_initial_robot_base, meters, USD camera axes"
        h5_file.attrs["timestamp_convention"] = "measured Isaac Sim camera rendering_time_s; source motion time is stored separately"
        h5_file.attrs["camera_timestamps_are_measured_rendering_time"] = True
        h5_file.attrs["capture_mode"] = "isaacsim_pose_replay"
        h5_file.attrs["source_motion_sha256"] = __import__("hashlib").sha256(motion_bytes).hexdigest()
        h5_file.attrs["source_outcome_sha256"] = __import__("hashlib").sha256(outcome_bytes).hexdigest()
        h5_file.attrs["success"] = True
        h5_file.attrs["task_success"] = True
        h5_file.attrs["strict_geometry_pass"] = True
        h5_file.create_dataset("timestamps", data=times)
        h5_file.create_dataset("source_timestamps", data=times)
        camera_times = np.repeat(times[None, :], 2, axis=0)
        camera_times[1, -1] += offset_wrist_timestamp
        h5_file.create_dataset("camera_timestamps", data=camera_times)
        h5_file.create_dataset(
            "agent_pose",
            data=np.asarray([frame["joint_positions"] for frame in motion["frames"]], dtype=np.float32),
        )
        h5_file.create_dataset(
            "actions",
            data=np.asarray([frame["applied_targets"] for frame in motion["frames"]], dtype=np.float32),
        )
        h5_file.create_dataset("source_frame_indices", data=np.arange(len(times), dtype=np.int64))
        h5_file.create_dataset("camera_valid", data=np.ones((2, len(times)), dtype=bool))
        h5_file.create_dataset("camera_intrinsics", data=intrinsics)
        h5_file.create_dataset("camera_extrinsics", data=extrinsics)
        h5_file.create_dataset("camera_distortion", data=np.zeros((2, 5), dtype=np.float64))
        h5_file.create_dataset("render_sequence_numbers", data=np.tile(np.arange(len(times)) + 1, (2, 1)))
        reference_numerators = np.rint(times * 100).astype(np.int64)
        h5_file.create_dataset(
            "render_frame_references",
            data=np.stack(
                [np.stack([reference_numerators, np.full_like(reference_numerators, 100)], axis=-1)] * 2
            ),
        )
        for index, name in enumerate(camera_names):
            image_data = rgb.copy()
            image_data[:, :, :, 2] = (index + 1) * 32
            h5_file.create_dataset(f"{name}_rgb", data=image_data)
    return path


