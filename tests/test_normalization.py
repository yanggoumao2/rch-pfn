"""Input standardization must use training statistics, leave padding alone and survive checkpoints."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch
from fixtures import labutopia_config, write_episode_files

from rch_pfn.config import ModelConfig
from rch_pfn.data import EpisodeDataset, collate_episodes, import_labutopia_episode
from rch_pfn.model import RCHPFN
from rch_pfn.normalization import compute_input_statistics


@pytest.fixture
def dataset(tmp_path):
    motion_path, _, _ = write_episode_files(tmp_path)
    config = labutopia_config("deployable", input_normalization=True)
    import_labutopia_episode(motion_path, tmp_path / "dataset", config=config, system_id="s", episode_id="e")
    return EpisodeDataset(tmp_path / "dataset", "train", config)


def test_statistics_and_scaling_follow_the_training_split(dataset):
    stats = compute_input_statistics(dataset)
    assert set(stats) == {"robots", "actions"}
    evidence, _ = collate_episodes([dataset[0]])
    robots = evidence.robots[0].double().numpy()
    std = np.where(robots.std(0) < 1e-6, 1.0, robots.std(0))
    np.testing.assert_allclose(stats["robots"][0], robots.mean(0), rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(stats["robots"][1], std, rtol=1e-6, atol=1e-9)
    model = RCHPFN(dataset.config.model).eval()
    model.normalizer.set_statistics(stats)
    scaled = model.normalizer(evidence)
    torch.testing.assert_close(scaled.robots[0].double(), torch.from_numpy((robots - robots.mean(0)) / std), rtol=1e-4, atol=1e-4)


def test_padding_stays_zero_and_statistics_must_be_fitted(dataset):
    evidence, _ = collate_episodes([dataset[0]])
    model = RCHPFN(dataset.config.model).eval()
    with pytest.raises(ValueError, match="no statistics were fitted"):
        model.normalizer(evidence)
    model.normalizer.set_statistics(compute_input_statistics(dataset))
    frame_valid = evidence.frame_valid.clone()
    frame_valid[0, -1] = False
    robots = evidence.robots.clone()
    robots[0, -1] = 0.0
    scaled = model.normalizer(replace(evidence, frame_valid=frame_valid, robots=robots))
    assert torch.equal(scaled.robots[0, -1], torch.zeros_like(scaled.robots[0, -1]))


def test_statistics_travel_with_the_checkpoint_and_are_absent_when_off(dataset):
    evidence, target = collate_episodes([dataset[0]])
    torch.manual_seed(0)
    model = RCHPFN(dataset.config.model).eval()
    model.normalizer.set_statistics(compute_input_statistics(dataset))
    restored = RCHPFN(dataset.config.model).eval()
    restored.load_state_dict(model.state_dict(), strict=True)
    assert bool(restored.normalizer.fitted)
    with torch.no_grad():
        a, b = model(evidence, target.future_actions), restored(evidence, target.future_actions)
    torch.testing.assert_close(a.prediction["success_logits"], b.prediction["success_logits"])
    torch.testing.assert_close(a.final.mean, b.final.mean)
    assert not any(key.startswith("normalizer.") for key in RCHPFN(ModelConfig()).state_dict())
