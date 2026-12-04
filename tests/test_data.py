from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch
from fixtures import tiny_config

from rch_pfn.config import load_config
from rch_pfn.data import (
    EpisodeDataset,
    collate_episodes,
    export_recorder_npz,
    generate_dataset,
    import_recorder_npz,
    validate_manifest,
)
from rch_pfn.data.dataset import read_record


def test_generation_hashes_and_system_splits_are_deterministic(tmp_path):
    config = tiny_config()
    first = generate_dataset(config, tmp_path / "first")
    second = generate_dataset(config, tmp_path / "second")
    assert first["episodes"] == second["episodes"]
    groups = first["system_splits"]
    assert set(groups) == {"train", "val", "test"} and all(groups.values())
    members = [system for split in groups.values() for system in split]
    assert len(members) == len(set(members))
    assert validate_manifest(tmp_path / "first", config)["backend"] == "procedural_rgb_kinematic"
    with pytest.raises(FileExistsError):
        generate_dataset(config, tmp_path / "first")


def test_episode_round_trip_keeps_future_targets_out_of_evidence_and_points_are_projection(tmp_path):
    config = tiny_config()
    root = tmp_path / "dataset"
    generate_dataset(config, root)
    dataset = EpisodeDataset(root, "train", config)
    evidence, targets = dataset[0]
    assert evidence.cameras.images.ndim == 6 and evidence.batch_size == 1
    assert not hasattr(evidence, "future_actions")
    points = targets.cameras
    calibration = evidence.cameras.calibration[0, -1, 0].numpy()
    intrinsics, base_to_camera = calibration[:9].reshape(3, 3), np.linalg.inv(calibration[9:].reshape(4, 4))
    for entity in np.flatnonzero(points.image_points_valid[0].numpy()):
        camera = base_to_camera @ np.r_[targets.poses[0, entity, :3].numpy(), 1.0]
        projected = intrinsics @ camera[:3]
        np.testing.assert_allclose(points.image_points[0, entity].numpy(), projected[:2] / projected[2], atol=1e-4)
    rows = [dataset[index] for index in range(len(dataset))]
    # Other splits exercise batching across records with distinct frame and object counts.
    rows.extend(EpisodeDataset(root, split, config)[0] for split in ("val", "test"))
    evidence, targets = collate_episodes(rows)
    assert evidence.cameras.images.shape[0] == targets.poses.shape[0] == 3


def test_recorder_npz_export_import_and_manifest_hash_rejection(tmp_path):
    config = tiny_config()
    generate_dataset(config, tmp_path / "source")
    evidence, targets = EpisodeDataset(tmp_path / "source", "train", config)[0]
    recording = tmp_path / "recording.npz"
    export_recorder_npz(recording, evidence, targets, config=config, system_id="recorder-system", episode_id="capture-0001")
    imported = import_recorder_npz(recording, tmp_path / "imported", config=config)
    assert imported["backend"] == "recorder_npz"
    restored, _ = EpisodeDataset(tmp_path / "imported", "train", config)[0]
    torch.testing.assert_close(restored.cameras.images, evidence.cameras.images)
    record = tmp_path / "imported" / imported["episodes"][0]["path"]
    record.write_bytes(record.read_bytes() + b"tamper")
    with pytest.raises(ValueError, match="hash mismatch"):
        validate_manifest(tmp_path / "imported", config)


def test_collate_pads_objects_and_mixed_optional_label_groups(tmp_path):
    config = tiny_config()
    generate_dataset(config, tmp_path / "data")
    evidence, targets = EpisodeDataset(tmp_path / "data", "train", config)[0]
    n = targets.poses.shape[1]
    keep = targets.entity_valid[0].nonzero().flatten()[:1]
    smaller = replace(
        targets,
        poses=targets.poses[:, keep],
        pose_valid=targets.pose_valid[:, keep],
        entity_valid=targets.entity_valid[:, keep],
        change_times=targets.change_times[:, keep][:, :, keep],
        change_valid=targets.change_valid[:, keep][:, :, keep],
        cameras=replace(
            targets.cameras,
            instance_masks=targets.cameras.instance_masks[:, :, keep],
            visibility=targets.cameras.visibility[:, :, keep],
            image_points=None,
            image_points_valid=None,
        ),
    )
    labeled = replace(
        targets,
        contact_states=torch.ones(1, n, n, dtype=torch.long),
        contact_valid=targets.change_valid.clone(),
    )
    _, batch = collate_episodes([(evidence, labeled), (evidence, smaller)])
    assert batch.poses.shape[1] == n
    assert batch.contact_valid[0].any() and not batch.contact_valid[1].any()
    assert batch.cameras.image_points_valid[0].any() and not batch.cameras.image_points_valid[1].any()
    assert not batch.entity_valid[1, 1:].any()


def test_camera_free_records_store_no_image_arrays(tmp_path):
    config = tiny_config()
    generate_dataset(config, tmp_path / "data")
    dataset = EpisodeDataset(tmp_path / "data", "train", config)
    evidence, targets = dataset[0]
    path = tmp_path / "camera-free.npz"
    export_recorder_npz(path, replace(evidence, cameras=None), replace(targets, cameras=None), config=config,
                        system_id="s", episode_id="e")
    manifest = import_recorder_npz(path, tmp_path / "imported", config=config)
    episode, _ = read_record(tmp_path / "imported", manifest["episodes"][0])
    assert episode.cameras is None and episode.camera_targets is None
    assert path.stat().st_size < (tmp_path / "data" / dataset.records[0]["path"]).stat().st_size


def test_config_inheritance_merges_sections(tmp_path):
    (tmp_path / "parent.yaml").write_text("model:\n  dim: 64\n  heads: 4\ntrain:\n  steps: 7\n")
    (tmp_path / "child.yaml").write_text("base: parent.yaml\nmodel:\n  heads: 8\n")
    config = load_config(tmp_path / "child.yaml")
    assert (config.model.dim, config.model.heads, config.train.steps) == (64, 8, 7)
    (tmp_path / "loop.yaml").write_text("base: loop.yaml\n")
    with pytest.raises(ValueError, match="cycle"):
        load_config(tmp_path / "loop.yaml")
