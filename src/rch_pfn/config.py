"""Strict, serializable experiment configuration. Unknown keys are errors."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import yaml

# deployable: robot joints and commands only.
# sim_force: deployable plus simulator finger contacts (force, points, normals, separations),
#   robot body poses and controller phase; the tube pose and the hand/tube trace stay hidden,
#   because the success label is computed from the tube pose relative to the hand.
# recorder_oracle: every recorder stream, including the tube pose.
RECORDER_POLICIES = frozenset({"deployable", "sim_force", "recorder_oracle"})


@dataclass
class ModelConfig:
    image_size: int = 224
    patch_size: int = 16
    vision_dim: int = 384
    vision_layers: int = 12
    vision_heads: int = 6
    # Pretrained visual backbone (2026-11-08). "" keeps the independently initialized ViT.
    # "dinov2_vits14" adds a class token, ImageNet pixel normalization and LayerNorm eps 1e-6,
    # so the encoder computes exactly the official DINOv2 ViT-S/14 forward pass.
    vision_backbone: str = ""
    vision_freeze: bool = False
    dim: int = 256
    heads: int = 8
    slots: int = 32
    slot_iterations: int = 3
    relation_layers: int = 2
    core_layers: int = 6
    graph_layers: int = 3
    prediction_layers: int = 2
    predictive_samples: int = 4
    ff_multiplier: int = 4
    modes: int = 8
    covariance_rank: int = 8
    max_cameras: int = 2
    max_frames: int = 132
    max_segments: int = 36
    action_dim: int = 8
    robot_dim: int = 16
    task_dim: int = 16
    outcome_dim: int = 8
    time_bins: int = 16
    dropout: float = 0.0
    bias_bound: float = 4.0
    min_std: float = 0.01
    translation_scale: float = 0.1
    rotation_scale: float = 1.0
    edge_chunk_size: int = 128
    rounds: int = 2
    condition_history: bool = True
    recorder_body_count: int = 13
    recorder_joint_count: int = 9
    recorder_contact_pairs: int = 2
    recorder_contact_points: int = 128
    recorder_trace_frames: int = 256
    recorder_enabled: bool = False
    recorder_policy: str = "deployable"
    recorder_force_scale: float = 10.0
    recorder_velocity_scale: float = 2.0
    # Per-channel standardization of proprioception and actions with training-split
    # statistics stored as model buffers (2026-11-09). Without it, deployable inputs differ
    # across episodes by ~0.1-1% of their magnitude and the model ignored them.
    input_normalization: bool = False
    # Query cutoff for LabUtopia import (2026-11-09). "" keeps every frame, so the query is at
    # the end of the episode. Otherwise evidence stops at the start of this phase plus
    # recorder_query_fraction of its duration; the success and final-pose targets still
    # describe the end of the episode.
    recorder_query_phase: str = ""
    recorder_query_fraction: float = 0.0
    # Success label source for LabUtopia import (2026-11-10). "recorded" keeps the outcome
    # file's success flag, which also fails runs whose tube slid > 3 mm in the hand.
    # "task_outcome" counts only the task: inserted to depth, aligned, settled.
    recorder_success_label: str = "recorded"

    def validate(self) -> None:
        for f in fields(self):
            v = getattr(self, f.name)
            if (
                isinstance(v, int)
                and not isinstance(v, bool)
                and v < 1
            ):
                raise ValueError(f"model.{f.name} must be positive")
        if self.dim % self.heads or self.vision_dim % self.vision_heads:
            raise ValueError("attention widths must be divisible by head counts")
        if self.image_size % self.patch_size:
            raise ValueError("image_size must be divisible by patch_size")
        if self.vision_backbone not in ("", "dinov2_vits14"):
            raise ValueError("vision_backbone must be '' or 'dinov2_vits14'")
        if self.vision_backbone == "dinov2_vits14" and (
            self.patch_size, self.vision_dim, self.vision_layers, self.vision_heads, self.ff_multiplier
        ) != (14, 384, 12, 6, 4):
            raise ValueError("dinov2_vits14 needs patch 14, width 384, 12 layers, 6 heads, ff 4")
        if self.vision_freeze and not self.vision_backbone:
            raise ValueError("vision_freeze only applies to a pretrained vision_backbone")
        if self.rounds not in (1, 2):
            raise ValueError("rounds must be 1 or 2")
        if self.recorder_policy not in RECORDER_POLICIES:
            raise ValueError(f"recorder_policy must be one of {sorted(RECORDER_POLICIES)}")
        if not 0 <= self.recorder_query_fraction <= 1:
            raise ValueError("recorder_query_fraction must be in [0, 1]")
        if self.recorder_query_fraction and not self.recorder_query_phase:
            raise ValueError("recorder_query_fraction needs recorder_query_phase")
        if self.recorder_success_label not in ("recorded", "task_outcome"):
            raise ValueError("recorder_success_label must be 'recorded' or 'task_outcome'")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        for name in ("min_std", "translation_scale", "rotation_scale", "bias_bound"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.recorder_force_scale <= 0 or self.recorder_velocity_scale <= 0:
            raise ValueError("recorder normalization scales must be positive")


@dataclass
class TrainConfig:
    seed: int = 20261025
    steps: int = 10000
    batch_size: int = 4
    learning_rate: float = 0.0001
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    device: str = "cpu"
    num_workers: int = 0
    cpu_threads: int = 4
    # Checkpoint for model.vision_backbone, loaded once before a fresh run (not on resume/init-from).
    vision_weights: str = ""
    ema_decay: float = 0.99
    eval_every: int = 200
    save_every: int = 200
    vision_weight: float = 1.0
    state_weight: float = 1.0
    prediction_weight: float = 1.0
    geometry_weight: float = 0.1
    round1_weight: float = 0.25
    # Direct log score of the mixture's marginal success probability (2026-11-12).
    # 0 keeps the earlier objective; round 1 gets it scaled by round1_weight.
    success_marginal_weight: float = 0.0


@dataclass
class PriorConfig:
    systems: int = 100
    episodes_per_system: int = 4
    frames: int = 8
    min_objects: int = 2
    max_objects: int = 4
    dt: float = 0.1
    position_range: float = 0.12
    rotation_range: float = 0.6
    change_probability: float = 0.6
    occlusion_probability: float = 0.15
    noise_std: float = 0.015
    train_fraction: float = 0.7
    val_fraction: float = 0.15


@dataclass
class Config:
    model: ModelConfig
    train: TrainConfig
    prior: PriorConfig

    def to_dict(self) -> dict:
        return asdict(self)

    def validate(self) -> None:
        self.model.validate()
        t, p = self.train, self.prior
        if min(t.steps, t.batch_size, t.eval_every, t.save_every) < 1:
            raise ValueError("training counts must be positive")
        if t.num_workers != 0:
            raise ValueError("step-exact sampler currently supports num_workers=0 only")
        if (
            t.cpu_threads < 1
            or not 0 <= t.ema_decay < 1
            or t.learning_rate <= 0
            or t.grad_clip <= 0
        ):
            raise ValueError("invalid optimizer/worker configuration")
        if (
            min(
                t.vision_weight,
                t.state_weight,
                t.prediction_weight,
                t.geometry_weight,
                t.round1_weight,
                t.success_marginal_weight,
                t.weight_decay,
            )
            < 0
        ):
            raise ValueError("loss weights and weight decay must be nonnegative")
        if not 1 <= p.min_objects <= p.max_objects <= self.model.slots:
            raise ValueError("prior object count must fit the visual slot budget")
        if not 2 <= p.frames <= self.model.max_frames or p.systems < 3:
            raise ValueError("invalid prior frames/systems")
        if p.episodes_per_system < 1 or p.dt <= 0 or p.noise_std < 0:
            raise ValueError("invalid prior sampling parameters")
        if not 0 < p.train_fraction < 1 or not 0 < p.val_fraction < 1:
            raise ValueError("split fractions must be inside (0, 1)")
        if p.train_fraction + p.val_fraction >= 1:
            raise ValueError("test split must be nonempty")
        for v in (p.change_probability, p.occlusion_probability):
            if not 0 <= v <= 1:
                raise ValueError("prior probabilities must be in [0, 1]")


def config_from_dict(raw: dict[str, Any]) -> Config:
    unknown = set(raw) - {"model", "train", "prior"}
    if unknown:
        raise ValueError(f"unknown config sections: {sorted(unknown)}")
    result = Config(
        ModelConfig(**raw.get("model", {})),
        TrainConfig(**raw.get("train", {})),
        PriorConfig(**raw.get("prior", {})),
    )
    result.validate()
    return result


def load_config(path: str | Path) -> Config:
    with Path(path).open(encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)
    if not isinstance(raw, dict):
        raise ValueError("configuration must be a YAML mapping")
    return config_from_dict(raw)
