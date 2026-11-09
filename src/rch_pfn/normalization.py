"""Per-channel input standardization from training-split statistics (2026-11-09).

Deployable proprioception differs across episodes by roughly 0.1-1% of its magnitude
(finger joints: mean 15.8 mm, std 4.4 mm). Fed raw, the model's success and pose outputs
were input-independent. The statistics are model buffers, so checkpoints carry them and
evaluation uses exactly the training-split values.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from .config import ModelConfig
from .schema import EvidenceBatch

RECORDER_FIELDS = ("joint_positions", "joint_velocities", "joint_targets", "applied_targets")
# Channels whose spread is below this are constant in the training split; leave their scale at 1.
MIN_STD = 1e-6


def _channels(cfg: ModelConfig) -> list[tuple[str, int]]:
    return [("robots", cfg.robot_dim), ("actions", cfg.action_dim)] + [
        (name, cfg.recorder_joint_count) for name in RECORDER_FIELDS
    ]


class InputNormalizer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.names = [name for name, _ in _channels(cfg)]
        for name, width in _channels(cfg):
            self.register_buffer(f"{name}_mean", torch.zeros(width))
            self.register_buffer(f"{name}_std", torch.ones(width))
        self.register_buffer("fitted", torch.tensor(False))

    def set_statistics(self, stats: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
        if set(stats) != set(self.names):
            raise ValueError(f"normalizer statistics must cover exactly {self.names}")
        for name, (mean, std) in stats.items():
            target = getattr(self, f"{name}_mean")
            mean_t = torch.as_tensor(np.asarray(mean), dtype=target.dtype)
            std_t = torch.as_tensor(np.asarray(std), dtype=target.dtype)
            if mean_t.shape != target.shape or std_t.shape != target.shape:
                raise ValueError(f"{name} statistics must have shape {tuple(target.shape)}")
            if not (torch.isfinite(mean_t).all() and torch.isfinite(std_t).all()) or (std_t <= 0).any():
                raise ValueError(f"{name} statistics must be finite with positive std")
            target.copy_(mean_t)
            getattr(self, f"{name}_std").copy_(std_t)
        self.fitted.fill_(True)

    def scale(self, name: str, value: Tensor) -> Tensor:
        return (value - getattr(self, f"{name}_mean")) / getattr(self, f"{name}_std")

    def forward(self, evidence: EvidenceBatch) -> EvidenceBatch:
        if not bool(self.fitted):
            raise ValueError("model.input_normalization is on but no statistics were fitted")
        # Padding stays exactly zero so masks, not values, keep marking missing frames.
        frame = evidence.frame_valid[..., None]
        update = {
            "robots": torch.where(frame, self.scale("robots", evidence.robots), evidence.robots),
            "actions": torch.where(frame, self.scale("actions", evidence.actions), evidence.actions),
        }
        recorder = evidence.recorder
        if recorder is not None:
            valid = recorder.joint_valid & recorder.sample_valid[..., None]
            update["recorder"] = replace(
                recorder,
                **{
                    name: torch.where(valid, self.scale(name, getattr(recorder, name)), getattr(recorder, name))
                    for name in RECORDER_FIELDS
                },
            )
        return replace(evidence, **update)


def compute_input_statistics(dataset) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Mean and std per channel over valid frames of an EpisodeDataset split (float64)."""
    from .data.dataset import _record_path

    cfg = dataset.config.model
    sums: dict[str, list[np.ndarray]] = {name: [] for name, _ in _channels(cfg)}
    for item in dataset.records:
        # Hashes were checked when the dataset was constructed; read only the needed arrays.
        with np.load(_record_path(dataset.root, item["path"])) as arrays:
            frame = np.asarray(arrays["sensor__frame_valid"], dtype=bool)
            sums["robots"].append(np.asarray(arrays["sensor__robots"], dtype=np.float64)[frame])
            sums["actions"].append(np.asarray(arrays["sensor__actions"], dtype=np.float64)[frame])
            if "recorder__joint_valid" in arrays.files:
                valid = np.asarray(arrays["recorder__joint_valid"], dtype=bool) & np.asarray(
                    arrays["recorder__sample_valid"], dtype=bool
                )[:, None]
                for name in RECORDER_FIELDS:
                    values = np.asarray(arrays[f"recorder__{name}"], dtype=np.float64)
                    sums[name].append(np.where(valid, values, np.nan))
    stats = {}
    for name, width in _channels(cfg):
        if not sums[name]:
            stats[name] = (np.zeros(width), np.ones(width))
            continue
        values = np.concatenate(sums[name], 0)
        if values.shape[-1] != width:
            raise ValueError(f"{name} has width {values.shape[-1]}, expected {width}")
        mean = np.nan_to_num(np.nanmean(values, 0), nan=0.0)
        std = np.nan_to_num(np.nanstd(values, 0), nan=1.0)
        std = np.where(std < MIN_STD, 1.0, std)
        stats[name] = (mean, std)
    return stats


def statistics_summary(stats: dict[str, tuple[np.ndarray, np.ndarray]]) -> dict:
    return {name: {"mean": mean.tolist(), "std": std.tolist()} for name, (mean, std) in stats.items()}
