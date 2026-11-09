"""Input standardization must use training statistics, leave padding alone and survive checkpoints."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from rch_pfn.config import ModelConfig
from rch_pfn.data import EpisodeDataset, collate_episodes, import_labutopia_episode
from rch_pfn.model import RCHPFN
from rch_pfn.normalization import RECORDER_FIELDS, compute_input_statistics

from test_labutopia import _config, _episode_files


def _dataset(tmp_path):
    motion_path, _, _ = _episode_files(tmp_path)
    base = _config("deployable")
    config = replace(base, model=replace(base.model, input_normalization=True))
    output = tmp_path / "dataset"
    import_labutopia_episode(
        motion_path, output, config=config, system_id="system-001", episode_id="episode-001",
        policy="deployable",
    )
    return config, EpisodeDataset(output, "train", config)


def test_statistics_and_scaling_follow_the_training_split(tmp_path):
    config, dataset = _dataset(tmp_path)
    stats = compute_input_statistics(dataset)
    evidence, _ = collate_episodes([dataset[0]])
    robots = evidence.robots[0].double().numpy()
    expected_std = robots.std(0)
    expected_std = np.where(expected_std < 1e-6, 1.0, expected_std)
    np.testing.assert_allclose(stats["robots"][0], robots.mean(0), rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(stats["robots"][1], expected_std, rtol=1e-6, atol=1e-9)

    model = RCHPFN(config.model).eval()
    model.normalizer.set_statistics(stats)
    scaled = model.normalizer(evidence)
    torch.testing.assert_close(
        scaled.robots[0].double(), torch.from_numpy((robots - robots.mean(0)) / expected_std),
        rtol=1e-4, atol=1e-4,
    )
    for name in RECORDER_FIELDS:
        mean, std = (torch.as_tensor(v, dtype=torch.float32) for v in stats[name])
        torch.testing.assert_close(getattr(scaled.recorder, name), (getattr(evidence.recorder, name) - mean) / std)


def test_padding_stays_zero_and_statistics_must_be_fitted(tmp_path):
    config, dataset = _dataset(tmp_path)
    evidence, _ = collate_episodes([dataset[0]])
    model = RCHPFN(config.model).eval()
    with pytest.raises(ValueError, match="no statistics were fitted"):
        model.normalizer(evidence)
    model.normalizer.set_statistics(compute_input_statistics(dataset))
    frame_valid = evidence.frame_valid.clone()
    frame_valid[0, -1] = False
    sample_valid = evidence.recorder.sample_valid.clone()
    sample_valid[0, -1] = False
    padded = replace(
        evidence,
        frame_valid=frame_valid,
        robots=evidence.robots.clone().index_fill_(1, torch.tensor([evidence.robots.shape[1] - 1]), 0.0),
        recorder=replace(evidence.recorder, sample_valid=sample_valid),
    )
    scaled = model.normalizer(padded)
    assert torch.equal(scaled.robots[0, -1], torch.zeros_like(scaled.robots[0, -1]))
    for name in RECORDER_FIELDS:
        assert torch.equal(getattr(scaled.recorder, name)[0, -1], getattr(evidence.recorder, name)[0, -1])


def test_statistics_travel_with_the_checkpoint_and_default_models_are_unchanged(tmp_path):
    config, dataset = _dataset(tmp_path)
    evidence, target = collate_episodes([dataset[0]])
    torch.manual_seed(0)
    model = RCHPFN(config.model).eval()
    model.normalizer.set_statistics(compute_input_statistics(dataset))
    restored = RCHPFN(config.model).eval()
    restored.load_state_dict(model.state_dict(), strict=True)
    assert bool(restored.normalizer.fitted)
    with torch.no_grad():
        a = model(evidence, target.future_actions)
        b = restored(evidence, target.future_actions)
    torch.testing.assert_close(a.prediction["success_logits"], b.prediction["success_logits"])
    torch.testing.assert_close(a.final.mean, b.final.mean)
    # Existing configurations keep the exact old state-dict keys, so old checkpoints load strictly.
    assert not any(key.startswith("normalizer.") for key in RCHPFN(ModelConfig()).state_dict())
