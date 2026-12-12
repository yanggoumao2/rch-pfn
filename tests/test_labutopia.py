from __future__ import annotations

import json
import shutil
from dataclasses import replace

import numpy as np
import pytest
import torch
from fixtures import labutopia_config, write_calibrated_rgb, write_episode_files

from rch_pfn.data import (
    EpisodeDataset,
    collate_episodes,
    import_labutopia_episode,
    import_system_group_runs,
)
from rch_pfn.data.dataset import read_record
from rch_pfn.data.labutopia import _select_frames
from rch_pfn.model import RCHPFN


def _import(tmp_path, policy, **kwargs):
    motion_path, motion_bytes, outcome_bytes = write_episode_files(tmp_path)
    config = labutopia_config(policy, **kwargs.pop("model", {}))
    output = tmp_path / "dataset"
    import_labutopia_episode(motion_path, output, config=config, system_id="system-001", episode_id="episode-001", **kwargs)
    dataset = EpisodeDataset(output, "train", config)
    return config, dataset, dataset.arrays(0), (motion_bytes, outcome_bytes)


def test_import_archives_every_source_byte_and_projects_each_quantity_once(tmp_path):
    config, dataset, _, (motion_bytes, outcome_bytes) = _import(tmp_path, "recorder_oracle")
    episode = dataset.arrays(0, archives=True)
    archives, recorder, sensor = episode.archives, episode.recorder, episode.sensor
    assert np.array_equal(archives["motion_json"], np.frombuffer(motion_bytes, dtype=np.uint8))
    assert np.array_equal(archives["outcome_json"], np.frombuffer(outcome_bytes, dtype=np.uint8))
    # Proprioception lives in sensor only; the recorder holds the tube, contacts, phase, trace.
    assert not {"joint_positions", "joint_velocities", "joint_targets", "applied_targets"} & set(recorder)
    assert recorder["body_positions"].shape == (4, 1, 3)
    np.testing.assert_allclose(sensor["robots"][:, :9], [[i * 0.01] * 7 + [0.02, 0.03] for i in range(4)], atol=1e-7)
    np.testing.assert_allclose(sensor["actions"], np.full((4, 9), 0.15))
    # Anchors: base (link0) and hand, relative to the base at the first frame.
    np.testing.assert_allclose(sensor["anchor_poses"][0, 0, :3, 3], [0.0, 0.0, 0.0], atol=1e-7)
    np.testing.assert_allclose(sensor["anchor_poses"][3, 1, :3, 3], [0.03, 0.009, 0.0], atol=1e-6)
    assert recorder["trace_times"].shape == (16,) and recorder["contact_valid"][2].all()
    np.testing.assert_allclose(recorder["contact_points_base"][2, 0, 0], [0.25, 0.5, 0.75], atol=1e-6)
    assert episode.cameras is None
    fields = {item["path"]: item["disposition"] for item in json.loads(str(archives["field_manifest_json"].item()))["all_source_fields"] if item["source"] == "motion.json"}
    assert fields["/unknown_root_field/unicode"] == "archive_only"
    assert fields["/frames/*/joint_targets"] == "duplicate_of_applied_targets"
    assert fields["/frames/*/grasp_contacts/left/force_world_n"] == "model_input"

    evidence, targets = dataset[0]
    batch, _ = collate_episodes([(evidence, targets), (evidence, targets)])
    with torch.no_grad():
        assert torch.isfinite(RCHPFN(config.model).eval()(batch).final.mean).all()


def test_deployable_datasets_carry_no_recorder(tmp_path):
    config, dataset, episode, _ = _import(tmp_path, "deployable")
    assert episode.recorder is None
    assert not config.model.recorder_enabled
    evidence, _ = dataset[0]
    model = RCHPFN(config.model).eval()
    assert not hasattr(model, "recorder")
    with torch.no_grad():
        assert torch.isfinite(model(evidence).final.mean).all()
    with pytest.raises(ValueError, match="recorder_policy"):
        EpisodeDataset(dataset.root, "train", labutopia_config("recorder_oracle"))


def test_sim_force_hides_the_tube_and_trace_and_masks_are_enforced(tmp_path):
    config, dataset, episode, _ = _import(tmp_path, "sim_force")
    recorder = episode.recorder
    assert recorder["contact_valid"].any() and recorder["phase_valid"].all()
    assert not recorder["body_valid"].any() and not recorder["body_positions"].any()
    assert "trace_times" not in recorder
    evidence, target = collate_episodes([dataset[0]])
    model = RCHPFN(config.model).eval()
    with torch.no_grad():
        reference = model(evidence, target.future_actions)
        moved = replace(evidence.recorder, body_positions=evidence.recorder.body_positions + 0.5)
        unchanged = model(replace(evidence, recorder=moved), target.future_actions)
        force = replace(evidence.recorder, contact_force_base=evidence.recorder.contact_force_base + 5.0)
        pushed = model(replace(evidence, recorder=force), target.future_actions)
    torch.testing.assert_close(unchanged.final.mean, reference.final.mean)
    assert not torch.allclose(pushed.final.mean, reference.final.mean)
    forged = replace(evidence, recorder=replace(evidence.recorder, body_valid=torch.ones_like(evidence.recorder.body_valid)))
    with pytest.raises(ValueError, match="hides"):
        model(forged, target.future_actions)


def test_calibrated_rgb_import_adds_the_camera_group_only(tmp_path):
    motion_path, motion_bytes, outcome_bytes = write_episode_files(tmp_path)
    rgb_path = write_calibrated_rgb(tmp_path / "episode.h5", motion_path, motion_bytes, outcome_bytes)
    config = labutopia_config("sim_force")
    import_labutopia_episode(motion_path, tmp_path / "rgb", config=config, system_id="s", episode_id="e", calibrated_rgb_path=rgb_path)
    dataset = EpisodeDataset(tmp_path / "rgb", "train", config)
    episode = dataset.arrays(0)
    size = config.model.image_size
    assert episode.cameras["images"].shape == (4, 2, 3, size, size)
    np.testing.assert_allclose(episode.cameras["calibration"][0, 0, :9], [8, 0, 2, 0, 8, 2, 0, 0, 1])
    np.testing.assert_allclose(episode.cameras["calibration"][0, 1, 9 + 3], 0.2)
    # No segmentation or next-frame labels exist for LabUtopia renders.
    assert episode.camera_targets is None
    assert dataset.arrays(0).archives is None
    archived = dataset.arrays(0, archives=True).archives
    assert json.loads(str(archived["rgb_record_manifest_json"].item()))["camera_names"] == ["third_person", "wrist"]
    evidence, targets = dataset[0]
    with torch.no_grad():
        output = RCHPFN(config.model).eval()(evidence, targets.future_actions)
    assert output.slot_masks is not None


def test_calibrated_rgb_import_rejects_timestamp_misalignment(tmp_path):
    motion_path, motion_bytes, outcome_bytes = write_episode_files(tmp_path)
    rgb_path = write_calibrated_rgb(tmp_path / "bad.h5", motion_path, motion_bytes, outcome_bytes, offset_wrist_timestamp=1e-4)
    with pytest.raises(ValueError, match="camera timestamps are not aligned"):
        import_labutopia_episode(motion_path, tmp_path / "d", config=labutopia_config("deployable"), calibrated_rgb_path=rgb_path)


def test_import_rejects_unregistered_phase_and_wrong_dimensions(tmp_path):
    motion_path, _, _ = write_episode_files(tmp_path)
    with pytest.raises(ValueError, match="LabUtopia records need model"):
        import_labutopia_episode(motion_path, tmp_path / "d", config=labutopia_config("sim_force", action_dim=16))
    motion = json.loads(motion_path.read_text(encoding="utf-8"))
    motion["frames"][2]["phase"] = "custom_future_phase"
    motion_path.write_text(json.dumps(motion), encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported LabUtopia phase"):
        import_labutopia_episode(motion_path, tmp_path / "d", config=labutopia_config("sim_force"))


def test_query_cutoff_hides_later_frames_and_state_targets_describe_the_query(tmp_path):
    config, dataset, episode, _ = _import(tmp_path, "sim_force", model={"recorder_query_phase": "insert", "recorder_query_fractions": [0.0]})
    # Fixture frames: post_reset 0.00, hold 0.01, insert 0.02, insert 0.03.
    assert episode.sensor["frame_valid"].shape == (3,)
    assert float(episode.sensor["query_time"]) == pytest.approx(0.02)
    # Tube pose at the query frame (0.02), relative to the initial base; the fixture has no hole geometry.
    np.testing.assert_allclose(episode.targets["poses"][0, :3], [0.02, 0.012, 0.0], atol=1e-6)
    assert episode.targets["entity_valid"].tolist() == [True, False, True]
    with pytest.raises(ValueError, match="recorder_query_phase"):
        EpisodeDataset(dataset.root, "train", replace(config, model=replace(config.model, recorder_query_phase="")))


SEATED_BUT_SLIPPED = {"insertion_depth": True, "tube_axis_alignment": True, "held_relative_slip": False,
                      "final_translation_settled": True, "final_rotation_settled": True}


@pytest.mark.parametrize(
    ("checks", "label", "success", "valid"),
    [
        (SEATED_BUT_SLIPPED, "task_outcome", 1.0, True),
        (dict(SEATED_BUT_SLIPPED, insertion_depth=False), "task_outcome", 0.0, True),
        (SEATED_BUT_SLIPPED, "recorded", 0.0, True),
        ({"insertion_depth": True}, "task_outcome", 0.0, False),
    ],
)
def test_success_label_sources(tmp_path, checks, label, success, valid):
    motion_path, _, _ = write_episode_files(tmp_path)
    motion_path.with_name("outcome.json").write_text(json.dumps({"experiment_success": False, "checks": checks}))
    config = labutopia_config("sim_force", recorder_success_label=label)
    import_labutopia_episode(motion_path, tmp_path / "d", config=config, system_id="s", episode_id="e")
    targets = EpisodeDataset(tmp_path / "d", "train", config).arrays(0).targets
    assert float(targets["future_success"]) == success and bool(targets["future_success_valid"]) == valid


def test_system_group_import_uses_protocol_splits_resamples_and_sanity_gate(tmp_path):
    source, _, _ = write_episode_files(tmp_path / "source")
    runs, resamples = tmp_path / "runs", tmp_path / "resample"
    cases = {"v2-fam-a-g01-e01": "train", "v2-fam-a-g01-e02": "train", "v2-fam-b-g02-e01": "validation", "v2-fam-c-g03-e01": "test-system"}
    for case in cases:
        shutil.copytree(source.parent, runs / case / "episode")
    shutil.copytree(source.parent, resamples / "v2-fam-a-g01-e02-rs1" / "episode")
    outcome = json.loads((source.parent / "outcome.json").read_text())
    insane = dict(outcome, held_relative_slip_m=0.5)
    sane = dict(outcome, held_relative_slip_m=0.001)
    for case in cases:
        (runs / case / "episode" / "outcome.json").write_text(json.dumps(sane))
    (runs / "v2-fam-a-g01-e02" / "episode" / "outcome.json").write_text(json.dumps(insane))
    (resamples / "v2-fam-a-g01-e02-rs1" / "episode" / "outcome.json").write_text(json.dumps(sane))
    (runs / "v2-fam-c-g03-e01" / "episode" / "outcome.json").write_text(json.dumps(insane))
    groups = tmp_path / "groups"
    groups.mkdir()
    episodes = [{"episode_id": case.replace("fam-a", "fam-A").replace("fam-b", "fam-B").replace("fam-c", "fam-C"),
                 "system_group_id": case.rsplit("-", 1)[0].replace("fam-a", "fam-A").replace("fam-b", "fam-B").replace("fam-c", "fam-C"),
                 "split": split} for case, split in cases.items()]
    (groups / "episodes.json").write_text(json.dumps({"meta": {}, "episodes": episodes + [dict(episodes[0], episode_id="v2-fam-A-g01-e09")]}))
    config = labutopia_config("sim_force")
    report = import_system_group_runs(groups, [runs, resamples], tmp_path / "dataset", config=config, workers=2)
    assert report["counts"] == {"train": 2, "val": 1, "test_system": 0, "test_composition": 0}
    assert report["resampled"] == ["v2-fam-a-g01-e02-rs1"]
    assert [item["case"] for item in report["excluded"]] == ["v2-fam-c-g03-e01"]
    assert report["missing"] == ["v2-fam-a-g01-e09"]
    dataset = EpisodeDataset(tmp_path / "dataset", "val", config)
    assert dataset.records[0]["system_id"] == "v2-fam-B-g02" and dataset.records[0]["episode_id"] == "e01"
    assert read_record(dataset.root, dataset.records[0])[1]["split"] == "val"
    with pytest.raises(FileExistsError):
        import_system_group_runs(groups, [runs], tmp_path / "dataset", config=config)


def _reference_selection(available, mandatory, capacity):
    """The original pure-Python greedy fill, kept as the specification."""
    selected = set(mandatory)
    while len(selected) < capacity:
        ordered = sorted(selected)
        candidate = max(
            (int(index) for index in available if int(index) not in selected),
            key=lambda index: min(abs(index - known) for known in ordered),
        )
        selected.add(candidate)
    return sorted(selected)


def test_frame_selection_matches_the_reference_greedy_fill():
    rng = np.random.default_rng(0)
    for _ in range(25):
        count = int(rng.integers(30, 300))
        cuts = np.sort(rng.choice(np.arange(1, count), size=int(rng.integers(0, 5)), replace=False))
        phases = np.searchsorted(cuts, np.arange(count), side="right")
        frames = [{"phase": f"p{phase}"} for phase in phases]
        available = np.sort(rng.choice(count, size=int(rng.integers(count // 2, count)), replace=False))
        available = np.union1d(available, np.r_[0, cuts, count - 1]).astype(np.int64)
        capacity = int(rng.integers(len(cuts) + 2, 40))
        mandatory = {int(available[0]), int(available[-1])} | {int(c) for c in cuts}
        expected = available.tolist() if len(available) <= capacity else _reference_selection(available, mandatory, capacity)
        assert _select_frames(frames, capacity, available).tolist() == expected


def test_dwell_quota_keeps_frames_in_every_touch_dwell():
    """A long episode squeezed into few frames still shows each touch dwell (C2 v4 amendment)."""
    pattern = ["transfer"] * 300 + (["probe_descend"] * 70 + ["probe_dwell"] * 30 + ["probe_retreat"] * 70) * 8
    frames = [{"phase": phase} for phase in pattern + ["insert"] * 400]

    def dwell_runs(indices):
        runs, previous = [], None
        for index in indices.tolist():
            if frames[index]["phase"] == "probe_dwell":
                if previous is not None and frames[previous]["phase"] == "probe_dwell":
                    runs[-1] += 1
                else:
                    runs.append(1)
            previous = index
        return runs

    plain = _select_frames(frames, 64, None)
    quota = _select_frames(frames, 64, None, dwell_frames=5)
    assert min(dwell_runs(plain)) < 5
    assert len(dwell_runs(quota)) == 8 and min(dwell_runs(quota)) >= 5 and len(quota) == 64
    assert _select_frames(frames, 64, None, dwell_frames=0).tolist() == plain.tolist()


def test_diagnosis_targets_hole_relations_and_response(tmp_path):
    """Hidden hole pose, wall contact and in-hand slip become query-time targets, never inputs."""
    motion_path, _, _ = write_episode_files(tmp_path)
    motion = json.loads(motion_path.read_text(encoding="utf-8"))
    nominal = [1.5, 2.5, 3.0]
    motion["nominal_geometry"] = {"mouth_world_m": nominal, "down_world": [0.0, 0.0, -1.0]}
    motion["actual_geometry"] = {"mouth_world_m": [1.501, 2.5, 3.0], "down_world": [0.0, 0.0, -1.0]}
    motion["perturbation"] = {"u_world": [1.0, 0.0, 0.0], "rotation_world_matrix": np.eye(3).tolist()}
    motion["case"] = {"translation_uv_m": [0.001, 0.0], "rotation_uv_deg": [0.0, 0.0]}
    for index, sample in enumerate(motion["actual_pose_samples_480hz"]):  # 0.000 ... 0.030 s
        sample["phase"] = "hold" if index < 3 else "descend_from_above" if index < 6 else "insert"
        sample["tube_position_world_m"] = [1.1 + index * 0.001 + (0.002 if index >= 9 else 0.0), 2.0, 3.0]
        sample["strict_geometry_sample"] = {"entered": index >= 7, "max_side_excess_m": -0.001 if index < 8 else -0.0001}
    motion["frames"].append(dict(motion["frames"][-1], time=0.6))  # the 0.5 s response frame
    motion_path.write_text(json.dumps(motion), encoding="utf-8")
    config = labutopia_config("sim_force")
    config = replace(config, model=replace(config.model, recorder_query_phase="insert", recorder_query_fractions=[0.0]))
    output = tmp_path / "dataset"
    import_labutopia_episode(motion_path, output, config=config, system_id="s", episode_id="e")
    episode = EpisodeDataset(output, "train", config).arrays(0, archives=True)
    targets = episode.targets
    # Query at 0.02 s; base axes are the identity and the origin is the nominal mouth (1.5, 2.5, 3).
    np.testing.assert_allclose(targets["poses"][1], [0.001, 0.0, 0.0, 0.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(targets["poses"][0, :3], [1.02 - 1.5, 2.012 - 2.5, 0.0], atol=1e-6)
    np.testing.assert_allclose(episode.sensor["task"][:3], 0.0)
    assert targets["entity_valid"].all()
    bins = config.model.time_bins
    # Slip passes 1 mm at 0.018 s, the wall is pressed from 0.016 s; the window is 0 ... 0.02 s.
    assert targets["change_times"][0, 2] == targets["change_times"][2, 0] == 2 + int(0.018 / 0.02 * bins)
    assert targets["change_times"][0, 1] == 2 + int(0.016 / 0.02 * bins)
    assert targets["contact_states"][0, 1] == 2 and targets["contact_states"][0, 2] == 2  # pressing; gripped at 0.02
    assert not targets["change_valid"][1, 2] and not targets["contact_valid"][1, 2]
    assert targets["future_response_valid"].all()
    np.testing.assert_allclose(targets["future_actions"], [0.15] * 9)
    reference = json.loads(str(episode.archives["diagnosis_reference_json"]))
    assert reference["entities"] == ["tube", "hole", "hand"] and reference["slip_onset_s"] == pytest.approx(0.018)
    # insertion-phase slip: from the first insert sample on only (C2 v4 separates it from the probing creep)
    rows = [sample for sample in motion["actual_pose_samples_480hz"] if sample["phase"] == "insert"]
    relative = np.asarray([np.subtract(r["tube_position_world_m"], r["hand_position_world_m"]) for r in rows])
    assert reference["insert_phase_slip_m"] == pytest.approx(float(np.linalg.norm(relative - relative[0], axis=1).max()))
    offset = np.asarray(reference["actual_mouth_base_m"]) - np.asarray(reference["nominal_mouth_base_m"])
    assert float(offset @ np.asarray(reference["station_axes_base"]["u"])) == pytest.approx(0.001)
    assert all(not name.startswith(("hole", "diagnosis")) for name in episode.sensor)



def test_history_ablation_keeps_last_frames_and_masks_older_trace(tmp_path):
    from rch_pfn.runner import recent_history

    _, dataset, _, _ = _import(tmp_path, "recorder_oracle")
    evidence, target = dataset[0]
    short, same_target = recent_history((evidence, target), 1)
    assert same_target is target and short.frame_valid.shape == (1, 1)
    assert short.timestamps[0, 0] == evidence.timestamps[0, -1] and short.query_time == evidence.query_time
    kept = short.recorder.trace_valid[0]
    assert kept.any() and (short.recorder.trace_times[0][kept] >= short.timestamps[0, 0]).all()
    assert kept.sum() < evidence.recorder.trace_valid[0].sum()


def test_hole_b_only_history_drops_frames_before_the_first_transfer(tmp_path):
    from rch_pfn.config import config_from_dict
    from rch_pfn.data.labutopia import _PHASE_IDS
    from rch_pfn.runner import evidence_window, history_after_phase

    config, dataset, _, _ = _import(tmp_path, "recorder_oracle")
    evidence, target = dataset[0]
    frames = evidence.frame_valid.shape[1]
    assert evidence.frame_valid.all() and frames >= 4
    # no transfer yet (the query after hole A): only the current frame is left
    alone, same_target = history_after_phase((evidence, target), "transfer")
    assert same_target is target and alone.frame_valid.shape == (1, 1)
    assert alone.timestamps[0, 0] == evidence.timestamps[0, -1]
    # frames from the first transfer frame on are kept, the trace before it is masked
    first = frames // 2
    phase_ids = evidence.recorder.phase_ids.clone()
    phase_ids[0, first:] = _PHASE_IDS["transfer"]
    phase_ids[0, first + 1] = _PHASE_IDS["probe_dwell"]  # later phases stay in
    moved = replace(evidence, recorder=replace(evidence.recorder, phase_ids=phase_ids,
                                               phase_valid=torch.ones_like(evidence.recorder.phase_valid)))
    kept, _ = history_after_phase((moved, target), "transfer")
    assert kept.frame_valid.shape == (1, frames - first)
    assert torch.equal(kept.timestamps[0], evidence.timestamps[0, first:])
    trace = kept.recorder.trace_valid[0]
    assert (kept.recorder.trace_times[0][trace] >= kept.timestamps[0, 0]).all()
    assert history_after_phase((moved, target), "")[0] is moved
    # the configured window applies the phase cut, then history_frames
    cfg = config_from_dict({**config.to_dict(), "train": {**config.to_dict()["train"], "history_after_phase": "transfer",
                                                         "history_frames": 2}})
    assert evidence_window((moved, target), cfg)[0].frame_valid.shape == (1, 2)
    with pytest.raises(ValueError, match="not a LabUtopia phase"):
        config_from_dict({**config.to_dict(), "train": {**config.to_dict()["train"], "history_after_phase": "nope"}})
    # rotor episodes: transfer, hole A, transfer, hole B; occurrence 2 keeps only hole B on
    a, b = frames // 4, frames // 2
    phase_ids = torch.full_like(evidence.recorder.phase_ids, _PHASE_IDS["probe_dwell"])
    phase_ids[0, :a] = _PHASE_IDS["transfer"]
    phase_ids[0, b:b + 2] = _PHASE_IDS["transfer"]
    rotor = replace(evidence, recorder=replace(evidence.recorder, phase_ids=phase_ids,
                                               phase_valid=torch.ones_like(evidence.recorder.phase_valid)))
    assert history_after_phase((rotor, target), "transfer")[0].frame_valid.shape == (1, frames)
    only_b, _ = history_after_phase((rotor, target), "transfer", 2)
    assert torch.equal(only_b.timestamps[0], evidence.timestamps[0, b:])
    assert history_after_phase((rotor, target), "transfer", 3)[0].frame_valid.shape == (1, 1)


def test_eval_reads_the_rotor_hole_c_offset_as_truth():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "mainline_eval.py"
    spec = importlib.util.spec_from_file_location("mainline_eval", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    v4 = {"translation_uv_m": [0.0, 0.0], "rotor_hole_offsets_uv_m": {"A": [1e-3, 0], "B": [0, 1e-3], "C": [4e-4, -2e-4]}}
    assert module._true_offset_mm(v4) == pytest.approx([0.4, -0.2])
    assert module._true_offset_mm({"translation_uv_m": [1e-3, 0.0]}) == pytest.approx([1.0, 0.0])
    assert module._family("v4-fam-A-g01") == "A" and module._family("system-001") is None


def test_several_query_fractions_give_one_record_each(tmp_path):
    from rch_pfn.config import config_from_dict
    from rch_pfn.data.labutopia import split_query_episode_id

    motion_path, _, _ = write_episode_files(tmp_path)
    config = labutopia_config("sim_force", recorder_query_phase="insert", recorder_query_fractions=[0.0, 1.0])
    output = tmp_path / "dataset"
    import_labutopia_episode(motion_path, output, config=config, system_id="s", episode_id="e01")
    dataset = EpisodeDataset(output, "train", config)
    ids = sorted(record["episode_id"] for record in dataset.records)
    assert ids == ["e01-q000", "e01-q100"] and split_query_episode_id("e01-q100") == ("e01", 1.0)
    query_times = sorted(float(dataset.arrays(i).sensor["query_time"]) for i in range(len(dataset)))
    assert query_times[0] == pytest.approx(0.02) and query_times[1] > query_times[0]
    # Configs saved with the single-fraction key still load.
    legacy = config.to_dict()
    legacy["model"].pop("recorder_query_fractions")
    legacy["model"]["recorder_query_fraction"] = 0.5
    assert config_from_dict(legacy).model.recorder_query_fractions == [0.5]



def test_negative_query_fractions_cut_between_touches():
    from rch_pfn.data.labutopia import (
        _query_cutoff_indices,
        query_episode_id,
        split_query_episode_id,
    )

    # approach, then 4 touches (descend, dwell, retreat, realign between), then the insert.
    phases = ["approach"] * 2
    for k in range(4):
        if k:
            phases += ["probe_realign"] * 2
        phases += ["probe_descend"] * 2 + ["probe_dwell"] * 2 + ["probe_retreat"] * 2
    phases += ["probe_realign"] * 2 + ["insert"] * 4 + ["seat"] * 2
    frames = [{"phase": name, "time": 0.1 * i} for i, name in enumerate(phases)]
    retreat_ends = [i for i, name in enumerate(phases) if name == "probe_retreat" and phases[i + 1] != "probe_retreat"]
    for fraction, touch in ((-0.75, 1), (-0.5, 2), (-0.25, 3)):
        visible, cutoff = _query_cutoff_indices(frames, "insert", fraction)
        assert visible[-1] == retreat_ends[touch - 1] and cutoff == pytest.approx(frames[retreat_ends[touch - 1]]["time"])
    visible, _ = _query_cutoff_indices(frames, "insert", 0.0)
    assert phases[visible[-1]] == "insert" and visible[-1] > retreat_ends[-1]
    with pytest.raises(ValueError):
        _query_cutoff_indices(frames, "insert", -0.4)  # not after a whole touch
    config = labutopia_config("sim_force", recorder_query_phase="insert", recorder_query_fractions=[-0.5, -0.25, 0.0, 1.0])
    assert query_episode_id("e01", -0.25, config) == "e01-qm025"
    assert split_query_episode_id("e01-qm025") == ("e01", -0.25)
    assert split_query_episode_id("g01-pair-x") == ("g01-pair-x", None)


def test_rotor_runner_phase_query_between_holes_and_sanity_gate():
    from rch_pfn.data.labutopia import (
        HELD_PHASES,
        PHASES,
        _phase_id,
        _query_cutoff_indices,
        physics_sanity,
    )

    # 'transfer' is appended: the ids of the earlier phases (and of datasets imported before) stay fixed
    assert PHASES.index("probe_retreat") == 14 and _phase_id("transfer") == 15 and "transfer" in HELD_PHASES
    # C2 v4: transfer to A, four touches, transfer to B, four touches, transfer back to C, insert
    phases = []
    for hole in range(2):
        phases += ["transfer"] * 3 + ["approach"] * 2
        for k in range(4):
            if k:
                phases += ["probe_realign"] * 2
            phases += ["probe_descend"] * 2 + ["probe_dwell"] * 2 + ["probe_retreat"] * 2
        phases += ["transfer"] * 2
    phases += ["transfer"] * 3 + ["approach"] * 2 + ["insert"] * 4 + ["seat"] * 2
    frames = [{"phase": name, "time": 0.1 * i} for i, name in enumerate(phases)]
    retreat_ends = [i for i, name in enumerate(phases) if name == "probe_retreat" and phases[i + 1] != "probe_retreat"]
    visible, _ = _query_cutoff_indices(frames, "insert", -0.5)
    assert len(retreat_ends) == 8 and visible[-1] == retreat_ends[3]  # the end of hole A
    visible, _ = _query_cutoff_indices(frames, "insert", -0.125)
    assert visible[-1] == retreat_ends[6]
    # the physics gate also covers the rotor holes' liners
    outcome = {"held_relative_slip_m": 0.001, "strict_geometry": {"max_raw_excess_m": None},
               "rotor_hole_strict_geometry": {"A": {"max_raw_excess_m": 0.0002}, "B": {"max_raw_excess_m": None}}}
    assert physics_sanity(outcome) is None
    outcome["rotor_hole_strict_geometry"]["B"]["max_raw_excess_m"] = 0.0015
    assert physics_sanity(outcome) == "slip 1.0 mm, penetration 1.5 mm"
