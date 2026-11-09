"""sim_force must expose finger contacts but never the tube pose; a query cutoff must hide later frames."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from rch_pfn.data import EpisodeDataset, collate_episodes, import_labutopia_episode
from rch_pfn.data.format import read_npz, split_recorder_arrays
from rch_pfn.model import RCHPFN

from test_labutopia import _config, _episode_files


def _import(tmp_path, policy="sim_force", phase="", fraction=0.0):
    motion_path, _, _ = _episode_files(tmp_path)
    base = _config(policy)
    config = replace(base, model=replace(base.model, recorder_query_phase=phase, recorder_query_fraction=fraction))
    output = tmp_path / "dataset"
    result = import_labutopia_episode(
        motion_path, output, config=config, system_id="system-001", episode_id="episode-001", policy=policy,
    )
    return config, output, result


def test_sim_force_exposes_contacts_and_robot_bodies_but_hides_the_tube(tmp_path):
    config, output, result = _import(tmp_path)
    recorder, _ = split_recorder_arrays(read_npz(output / result["episode"]))
    assert recorder["contact_valid"].any() and recorder["contact_point_valid"].any()
    assert recorder["phase_valid"].all()
    assert recorder["body_valid"][:, :-1].all()
    assert not recorder["body_valid"][:, -1].any()
    assert not recorder["trace_valid"].any()

    evidence, target = collate_episodes([EpisodeDataset(output, "train", config)[0]])
    actions = target.future_actions
    torch.manual_seed(0)
    model = RCHPFN(config.model).eval()
    with torch.no_grad():
        reference = model(evidence, actions)
        # Changing the hidden tube pose and trace values must not change any output.
        positions = evidence.recorder.body_positions.clone()
        positions[..., -1, :] += 0.5
        hidden = replace(
            evidence.recorder,
            body_positions=positions,
            trace_body_positions=evidence.recorder.trace_body_positions + 0.5,
        )
        moved = model(replace(evidence, recorder=hidden), actions)
        # Changing a visible finger contact force must change the prediction.
        force = evidence.recorder.contact_force_base.clone()
        force += 5.0
        pushed = model(replace(evidence, recorder=replace(evidence.recorder, contact_force_base=force)), actions)
    torch.testing.assert_close(moved.final.mean, reference.final.mean)
    torch.testing.assert_close(moved.prediction["success_logits"], reference.prediction["success_logits"])
    assert not torch.allclose(pushed.final.mean, reference.final.mean)

    for name in ("body_valid", "trace_valid"):
        mask = getattr(evidence.recorder, name).clone()
        mask[..., -1] = True
        forged = replace(evidence, recorder=replace(evidence.recorder, **{name: mask}))
        with pytest.raises(ValueError, match="sim_force recorder policy forbids"):
            model(forged, actions)


def test_query_cutoff_hides_later_frames_but_targets_keep_the_episode_end(tmp_path):
    config, output, result = _import(tmp_path, phase="insert", fraction=0.0)
    arrays = read_npz(output / result["episode"])
    # Fixture frames: post_reset 0.00, hold 0.01, insert 0.02, insert 0.03.
    assert result["model_frame_count"] == 3
    assert float(arrays["sensor__query_time"]) == pytest.approx(0.02)
    assert float(arrays["sensor__timestamps"][arrays["sensor__frame_valid"]].max()) == pytest.approx(0.02)
    # Tube pose at the last raw frame (0.03), relative to the initial base: x 1.03-1.00, y 2.012-2.000.
    np.testing.assert_allclose(arrays["target__poses"][0, :3], [0.03, 0.012, 0.0], atol=1e-6)
    EpisodeDataset(output, "train", config)
    with pytest.raises(ValueError, match="query cutoff differs"):
        EpisodeDataset(output, "train", replace(config, model=replace(config.model, recorder_query_phase="")))


def test_query_cutoff_fraction_one_keeps_the_whole_final_phase(tmp_path):
    _, _, result = _import(tmp_path, phase="insert", fraction=1.0)
    assert result["model_frame_count"] == 4


def test_query_cutoff_rejects_unknown_phase(tmp_path):
    with pytest.raises(ValueError, match="not a registered LabUtopia phase"):
        _import(tmp_path, phase="no_such_phase")


def _import_with_outcome(tmp_path, checks, label):
    motion_path, _, _ = _episode_files(tmp_path)
    outcome = {"experiment_success": False, "held_relative_slip_m": 0.008, "checks": checks}
    motion_path.with_name("outcome.json").write_text(json.dumps(outcome))
    base = _config("sim_force")
    config = replace(base, model=replace(base.model, recorder_success_label=label))
    output = tmp_path / "dataset"
    result = import_labutopia_episode(
        motion_path, output, config=config, system_id="system-001", episode_id="episode-001", policy="sim_force",
    )
    return config, output, read_npz(output / result["episode"])


SEATED_BUT_SLIPPED = {"insertion_depth": True, "tube_axis_alignment": True, "held_relative_slip": False,
                      "final_translation_settled": True, "final_rotation_settled": True,
                      "bilateral_contact_fraction": False}


def test_task_outcome_label_counts_a_seated_tube_as_success_despite_in_hand_slip(tmp_path):
    config, output, arrays = _import_with_outcome(tmp_path, SEATED_BUT_SLIPPED, "task_outcome")
    assert float(arrays["target__future_success"]) == 1.0 and bool(arrays["target__future_success_valid"])
    EpisodeDataset(output, "train", config)
    with pytest.raises(ValueError, match="success label differs"):
        EpisodeDataset(output, "train", replace(config, model=replace(config.model, recorder_success_label="recorded")))


def test_task_outcome_label_fails_a_jam_and_recorded_label_is_unchanged(tmp_path):
    jam = dict(SEATED_BUT_SLIPPED, insertion_depth=False)
    _, _, arrays = _import_with_outcome(tmp_path / "jam", jam, "task_outcome")
    assert float(arrays["target__future_success"]) == 0.0
    _, _, arrays = _import_with_outcome(tmp_path / "recorded", SEATED_BUT_SLIPPED, "recorded")
    assert float(arrays["target__future_success"]) == 0.0


def test_task_outcome_label_is_invalid_without_checks(tmp_path):
    _, _, arrays = _import_with_outcome(tmp_path, {"insertion_depth": True}, "task_outcome")
    assert not bool(arrays["target__future_success_valid"])
