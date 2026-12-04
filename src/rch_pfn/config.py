"""Strict, serializable experiment configuration. Unknown keys are errors.

A YAML file may name a parent with ``base: <relative path>``; its sections are merged key by
key, so an experiment file states only what differs from its parent.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

# Which simulator-only recorder channels each input policy may expose to the model.
# Proprioception (joint positions/velocities, commanded joint targets and the forward-kinematics
# base/hand poses) is part of every policy and never travels through the recorder.
#   deployable:      proprioception only; datasets carry no recorder.
#   sim_force:       + finger contacts and the controller phase. The tube pose stays hidden,
#                    because the success label is computed from it.
#   recorder_oracle: + object body poses and the 480 Hz hand/tube trace (upper bound, ablations).
RECORDER_POLICY_CHANNELS: dict[str, frozenset[str]] = {
    "deployable": frozenset(),
    "sim_force": frozenset({"contact", "phase"}),
    "recorder_oracle": frozenset({"contact", "phase", "body", "trace"}),
}
RECORDER_POLICIES = frozenset(RECORDER_POLICY_CHANNELS)


@dataclass
class ModelConfig:
    # Camera input. False builds no image encoder; datasets must then carry no camera group.
    vision: bool = True
    image_size: int = 224
    patch_size: int = 16
    vision_dim: int = 384
    vision_layers: int = 12
    vision_heads: int = 6
    # Pretrained visual backbone. "" keeps the independently initialized ViT. "dinov2_vits14"
    # adds a class token, ImageNet pixel normalization and LayerNorm eps 1e-6, so the encoder
    # computes exactly the official DINOv2 ViT-S/14 forward pass.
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
    recorder_policy: str = "deployable"
    # Object bodies in the recorder (robot links are proprioception, not recorder bodies).
    recorder_body_count: int = 1
    recorder_contact_pairs: int = 2
    recorder_contact_points: int = 128
    recorder_trace_frames: int = 256
    recorder_force_scale: float = 10.0
    # Per-channel standardization of robots and actions with training-split statistics stored
    # as model buffers. Without it, proprioception differs across episodes by ~0.1-1% of its
    # magnitude and the model ignored it (2026-11-09).
    input_normalization: bool = False
    # LabUtopia query cutoffs. "" keeps every frame, so the query is the end of the episode.
    # Otherwise each run gives one record per fraction: evidence stops at the start of this
    # phase plus that fraction of its duration (episode id suffix -qNNN when there are several);
    # state targets describe that moment and the success label the end of the episode.
    recorder_query_phase: str = ""
    recorder_query_fractions: list[float] = field(default_factory=lambda: [0.0])
    # LabUtopia success label. "recorded" keeps the outcome file's flag, which also fails runs
    # whose tube slid > 3 mm in the hand; "task_outcome" counts only inserted, aligned, settled.
    recorder_success_label: str = "recorded"

    @property
    def recorder_enabled(self) -> bool:
        return bool(RECORDER_POLICY_CHANNELS[self.recorder_policy])

    def validate(self) -> None:
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, int) and not isinstance(v, bool) and v < 1:
                raise ValueError(f"model.{f.name} must be positive")
        if self.dim % self.heads or self.vision_dim % self.vision_heads:
            raise ValueError("attention widths must be divisible by head counts")
        if self.image_size % self.patch_size:
            raise ValueError("image_size must be divisible by patch_size")
        if self.vision_backbone not in ("", "dinov2_vits14"):
            raise ValueError("vision_backbone must be '' or 'dinov2_vits14'")
        if self.vision_backbone and not self.vision:
            raise ValueError("vision_backbone needs model.vision=true")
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
        fractions = self.recorder_query_fractions
        if not fractions or list(fractions) != sorted(set(fractions)) or not all(0 <= f <= 1 for f in fractions):
            raise ValueError("recorder_query_fractions must be distinct, increasing values in [0, 1]")
        if not self.recorder_query_phase and list(fractions) != [0.0]:
            raise ValueError("recorder_query_fractions need recorder_query_phase")
        if self.recorder_success_label not in ("recorded", "task_outcome"):
            raise ValueError("recorder_success_label must be 'recorded' or 'task_outcome'")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        for name in ("min_std", "translation_scale", "rotation_scale", "bias_bound", "recorder_force_scale"):
            if getattr(self, name) <= 0:
                raise ValueError(f"model.{name} must be positive")


@dataclass
class TrainConfig:
    seed: int = 20261025
    steps: int = 10000
    batch_size: int = 4
    learning_rate: float = 0.0001
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    device: str = "cpu"
    cpu_threads: int = 4
    # Checkpoint for model.vision_backbone, loaded once before a fresh run (not on resume/init-from).
    vision_weights: str = ""
    # Probability of removing a training sample's camera group, so one model serves camera and
    # camera-free inputs. Evaluation never drops cameras unless asked (evaluate --without-cameras).
    camera_dropout: float = 0.0
    # Evidence ablation: keep only the last N frames of every sample in training and
    # evaluation (0 keeps the whole history). Recorder trace samples before them are masked.
    history_frames: int = 0
    ema_decay: float = 0.99
    eval_every: int = 200
    save_every: int = 200
    vision_weight: float = 1.0
    state_weight: float = 1.0
    prediction_weight: float = 1.0
    geometry_weight: float = 0.1
    round1_weight: float = 0.25
    # Direct log score of the mixture's marginal success probability (2026-11-12).
    # 0 keeps the joint mixture objective only; round 1 gets it scaled by round1_weight.
    success_marginal_weight: float = 0.0


@dataclass
class PriorConfig:
    """Procedural kinematic prior used by ``rch-pfn generate``."""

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
        if min(t.steps, t.batch_size, t.eval_every, t.save_every, t.cpu_threads) < 1:
            raise ValueError("training counts must be positive")
        if not 0 <= t.ema_decay < 1 or t.learning_rate <= 0 or t.grad_clip <= 0:
            raise ValueError("invalid optimizer configuration")
        if t.history_frames < 0:
            raise ValueError("train.history_frames must be >= 0 (0 keeps the whole history)")
        if not 0 <= t.camera_dropout < 1:
            raise ValueError("train.camera_dropout must be in [0, 1)")
        if t.camera_dropout and not self.model.vision:
            raise ValueError("train.camera_dropout needs model.vision=true")
        weights = (
            t.vision_weight, t.state_weight, t.prediction_weight, t.geometry_weight,
            t.round1_weight, t.success_marginal_weight, t.weight_decay,
        )
        if min(weights) < 0:
            raise ValueError("loss weights and weight decay must be nonnegative")
        if not 1 <= p.min_objects <= p.max_objects <= self.model.slots:
            raise ValueError("prior object count must fit the slot budget")
        if not 2 <= p.frames <= self.model.max_frames or p.systems < 3:
            raise ValueError("invalid prior frames/systems")
        numeric = (p.dt, p.position_range, p.rotation_range, p.noise_std, p.change_probability, p.occlusion_probability)
        if not all(math.isfinite(value) for value in numeric):
            raise ValueError("prior parameters must be finite")
        if p.episodes_per_system < 1 or p.dt <= 0 or p.noise_std < 0 or p.position_range <= 0 or p.rotation_range < 0:
            raise ValueError("invalid prior sampling parameters")
        if not 0 < p.train_fraction < 1 or not 0 < p.val_fraction < 1:
            raise ValueError("split fractions must be inside (0, 1)")
        if p.train_fraction + p.val_fraction >= 1:
            raise ValueError("test split must be nonempty")
        for v in (p.change_probability, p.occlusion_probability):
            if not 0 <= v <= 1:
                raise ValueError("prior probabilities must be in [0, 1]")


SECTIONS = {"model": ModelConfig, "train": TrainConfig, "prior": PriorConfig}


def config_from_dict(raw: dict[str, Any]) -> Config:
    unknown = set(raw) - set(SECTIONS)
    if unknown:
        raise ValueError(f"unknown config sections: {sorted(unknown)}")
    model = dict(raw.get("model", {}))
    if "recorder_query_fraction" in model:  # checkpoints and datasets written before 2026-12-05
        model["recorder_query_fractions"] = [model.pop("recorder_query_fraction")]
    raw = {**raw, "model": model}
    result = Config(**{name: cls(**raw.get(name, {})) for name, cls in SECTIONS.items()})
    result.validate()
    return result


def _read_yaml(path: Path, seen: tuple[Path, ...] = ()) -> dict[str, Any]:
    path = path.resolve()
    if path in seen:
        raise ValueError(f"config inheritance cycle through {path}")
    with path.open(encoding="utf-8") as stream:
        raw = yaml.safe_load(stream) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"configuration must be a YAML mapping: {path}")
    parent = raw.pop("base", None)
    if parent is None:
        return raw
    merged = _read_yaml(path.parent / parent, (*seen, path))
    for section, values in raw.items():
        if not isinstance(values, dict):
            raise ValueError(f"config section {section!r} must be a mapping: {path}")
        merged.setdefault(section, {}).update(values)
    return merged


def load_config(path: str | Path) -> Config:
    return config_from_dict(_read_yaml(Path(path)))
