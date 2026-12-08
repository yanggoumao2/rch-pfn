"""Per-channel standardization of proprioception and commands from training-split statistics.

Proprioception differs across episodes by roughly 0.1-1% of its magnitude (finger joints:
mean 15.8 mm, std 4.4 mm). Fed raw, the model's success and pose outputs were
input-independent (2026-11-09). The statistics are model buffers, so checkpoints carry them
and evaluation uses exactly the training-split values.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import torch
from torch import Tensor, nn

from .config import ModelConfig
from .schema import EvidenceBatch

# Channels whose spread is below this are constant in the training split; their scale stays 1.
MIN_STD = 1e-6


EVIDENCE_CHANNELS = ("robots", "actions")


def _channels(cfg: ModelConfig) -> dict[str, int]:
    channels = {"robots": cfg.robot_dim, "actions": cfg.action_dim}
    if cfg.tracking_residual:
        channels["residual"] = cfg.action_dim
    return channels


def tracking_residual(actions, robots):
    """Command minus measured joint position: actions minus the first action_dim robot channels."""
    return actions - robots[..., : actions.shape[-1]]


class InputNormalizer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        for name, width in _channels(cfg).items():
            self.register_buffer(f"{name}_mean", torch.zeros(width))
            self.register_buffer(f"{name}_std", torch.ones(width))
        self.register_buffer("fitted", torch.tensor(False))
        self.names = tuple(_channels(cfg))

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
        return replace(
            evidence,
            **{name: torch.where(frame, self.scale(name, getattr(evidence, name)), getattr(evidence, name))
               for name in self.names if name in EVIDENCE_CHANNELS},
        )

    def residual(self, evidence: EvidenceBatch) -> Tensor:
        """Standardized tracking residual of raw (not yet normalized) evidence; padding stays zero."""
        if not bool(self.fitted):
            raise ValueError("model.input_normalization is on but no statistics were fitted")
        frame = evidence.frame_valid[..., None]
        value = tracking_residual(evidence.actions, evidence.robots)
        return torch.where(frame, self.scale("residual", value), torch.zeros_like(value))


def compute_input_statistics(dataset) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Mean and std per channel over the valid frames of an EpisodeDataset split (float64)."""
    rows: dict[str, list[np.ndarray]] = {name: [] for name in _channels(dataset.config.model)}
    for index in range(len(dataset)):
        sensor = dataset.arrays(index).sensor
        frame = np.asarray(sensor["frame_valid"], dtype=bool)
        for name in rows:
            if name == "residual":
                value = tracking_residual(np.asarray(sensor["actions"], np.float64), np.asarray(sensor["robots"], np.float64))
            else:
                value = np.asarray(sensor[name], dtype=np.float64)
            rows[name].append(value[frame])
    stats = {}
    for name, values in rows.items():
        stacked = np.concatenate(values, 0)
        std = stacked.std(0)
        stats[name] = (stacked.mean(0), np.where(std < MIN_STD, 1.0, std))
    return stats


def statistics_summary(stats: dict[str, tuple[np.ndarray, np.ndarray]]) -> dict:
    return {name: {"mean": mean.tolist(), "std": std.tolist()} for name, (mean, std) in stats.items()}
