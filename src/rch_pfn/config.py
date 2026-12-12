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
    # Per-slot translation charts (metres per unit), slot i first; slots beyond the list use
    # translation_scale. Camera-free only, where slot i is entity i: a sub-millimetre hole offset
    # needs a millimetre chart while the tube moves centimetres (2026-12-05 R2: one 5 cm chart
    # left the hole offset below the noise floor of the joint state score).
    slot_translation_scales: list[float] = field(default_factory=list)
    rotation_scale: float = 1.0
    edge_chunk_size: int = 128
    rounds: int = 2
    condition_history: bool = True
    # Second pass as hypothesis testing (claim C2): a forward model predicts, from each first-pass
    # hypothesis's explicit state alone (entity poses, relation change timing) plus the commands
    # and times, the evidence tokens that hypothesis implies. The reread conditions on the
    # residual between that prediction and the actual history, and each mode's weight moves by how
    # well its prediction fits. The forward model also learns from the true state (an auxiliary
    # score against the detached evidence tokens), so it is a predictor of evidence, not a copy.
    reread_forward_model: bool = False
    # Where second-pass hypotheses come from (team 2026-12-12, hypothesis collapse: the 8 first-pass
    # modes were copies, spread 0.01-0.02 mm against a ~0.25 mm posterior). "modes" (default) copies
    # the first-pass modes. "draws" takes candidates along the first-pass covariance: candidate 0 a
    # component mean, then antithetic pairs, all detached, one shared mode token, so their spread
    # is the first pass's own uncertainty and their number can change at test time.
    hypothesis_source: str = "modes"
    # Candidates per scene with hypothesis_source=draws (0 = modes). RCHPFN.forward(candidates=K)
    # overrides it at evaluation (candidate count vs error curve).
    hypothesis_candidates: int = 0
    # Second pass. "hypothesis" (default): conditioned on first-pass hypotheses. "recurrent" (control
    # for depth at equal reads): the conditioner sees learned constants instead of any first-pass
    # belief, and the second read continues from the first read's output (a weight-shared second
    # loop through the core), so it uses no hypothesis while keeping the same reads and modules.
    second_pass: str = "hypothesis"
    # "score" (control O4, generate-and-select without rereading): the final belief is the drawn
    # candidates themselves (each with its component's covariance), weighted only by how well the
    # forward model's predicted evidence fits the history. Needs hypothesis_source=draws and
    # reread_forward_model; no second read through the core.
    # Change A (needs second_pass=hypothesis): the second pass reads, per hypothesis, the history
    # tokens plus a learned map of [residual, expected] (expected = what that hypothesis predicts
    # each segment should read; the forward model of reread_forward_model when that is on). Without
    # it every hypothesis reads the same values and only the query and attention bias differ.
    reread_values: bool = False
    # second_pass=late_fusion (control "read, then combine", reviewer 2026-12-12): number of
    # hypothesis-free reread loops; 0 = hypothesis_candidates (or modes), the training K, so the
    # reads match change A's per-candidate reads. Fixed by the config, never by a test-time K.
    late_fusion_loops: int = 0
    # second_pass=recurrent (control O2): total number of rereads in the second pass; 1 = one
    # reread (the v4 loop arm). V5 sets it so that inference FLOPs match M at the training K.
    recurrent_loops: int = 1
    # Anchored second pass (method 2026-12-12, 方案-第二遍不跟随候选.md change 1; reviewer: O4b gets
    # the same decoding): final component k's pose = drawn candidate k (detached) + the graph
    # decoder's output read as a correction. Following the candidate is then the default and the
    # reread shows as how much the correction pulls a candidate back (gate 1: beta < 1 and falling
    # with evidence). Poses only; clearance, covariance and weights are decoded as before.
    second_pass_anchor: bool = False
    # Radial clearance of the hole (reviewer Q-1, 2026-12-12): a hidden scalar of the explicit state,
    # supervised by targets.clearance (mm, never an input). Both passes predict it per mode; drawn
    # candidates vary it with their pose; the forward model and hypothesis embedding read it. Every
    # clearance_prior_every-th candidate (0 = none) instead takes a clearance from the written-down
    # physical prior clearance_prior_mm (also the chart: centre and half width), so candidates reach
    # clearances outside the training range (v5 E/F/G families).
    clearance_state: bool = False
    # Written before any v5 result (design, V5 pre-registration draft section 5): 0.17 mm jams (v2
    # measurement), and the v5 liner wall rule caps the clearance below 0.945 mm.
    clearance_prior_mm: list[float] = field(default_factory=lambda: [0.17, 0.95])
    clearance_prior_every: int = 0
    # Prior-free clearance readout (V5 controls O1-O3, O5, Bonly; lead 2026-12-12, pending the
    # reviewer): [low, high] mm = the TRAINING families' clearance range, used only to normalize a
    # clearance head (centre, half width) that is supervised like M's (train.clearance_weight) but
    # feeds nothing: no explicit-state column, no candidates. [] = off. Gives the controls the same
    # auxiliary clearance supervision as M without the written-down prior.
    clearance_readout_mm: list[float] = field(default_factory=list)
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
    # Tracking residual (command minus measured joint position, the first action_dim robot
    # channels) as an extra input channel standardized with its own training-split statistics.
    # A wall contact moves the joints by ~1e-3 of their range over an episode, which the
    # robots/actions standardization leaves near zero; in the residual it is the signal itself.
    # R4 (2026-12-08): every model predicted the nominal hole while a linear readout of the
    # pooled residual read the v3 hole offset to 0.18 mm (val). Needs input_normalization.
    tracking_residual: bool = False
    # LabUtopia query cutoffs. "" keeps every frame, so the query is the end of the episode.
    # Otherwise each run gives one record per fraction: evidence stops at the start of this
    # phase plus that fraction of its duration (episode id suffix -qNNN when there are several);
    # state targets describe that moment and the success label the end of the episode.
    recorder_query_phase: str = ""
    recorder_query_fractions: list[float] = field(default_factory=lambda: [0.0])
    # Evidence frames kept in every probe_dwell segment when max_frames forces subsampling
    # (evenly spaced, kept like phase boundaries). 0 = plain farthest-point fill. C2 v4 amendment
    # 2026-12-11: the 3x longer rotor episodes kept a median of 2 dwell frames per touch (v3: 5).
    recorder_dwell_frames: int = 0
    # LabUtopia success label. "recorded" keeps the outcome file's flag, which also fails runs
    # whose tube slid > 3 mm in the hand; "task_outcome" counts only inserted, aligned, settled.
    recorder_success_label: str = "recorded"

    @property
    def recorder_enabled(self) -> bool:
        return bool(RECORDER_POLICY_CHANNELS[self.recorder_policy])

    def validate(self) -> None:
        for f in fields(self):
            v = getattr(self, f.name)
            if f.name in ("recorder_dwell_frames", "hypothesis_candidates", "clearance_prior_every", "late_fusion_loops"):
                if not isinstance(v, int) or isinstance(v, bool) or v < 0:
                    raise ValueError(f"model.{f.name} must be a non-negative integer")
                continue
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
        if self.reread_forward_model and self.rounds != 2:
            raise ValueError("reread_forward_model needs rounds=2")
        if self.hypothesis_source not in ("modes", "draws"):
            raise ValueError("hypothesis_source must be 'modes' or 'draws'")
        if self.second_pass not in ("hypothesis", "recurrent", "score", "shared_read", "late_fusion"):
            raise ValueError("second_pass must be 'hypothesis', 'recurrent', 'score', 'shared_read' or 'late_fusion'")
        if self.second_pass == "late_fusion" and (
            self.hypothesis_source != "draws" or self.reread_values or not self.reread_forward_model
        ):
            raise ValueError("second_pass=late_fusion needs hypothesis_source=draws, reread_forward_model and no reread_values")
        if self.recurrent_loops < 1 or (self.recurrent_loops > 1 and self.second_pass != "recurrent"):
            raise ValueError("recurrent_loops must be >= 1, and > 1 only with second_pass=recurrent")
        if self.late_fusion_loops and self.second_pass != "late_fusion":
            raise ValueError("late_fusion_loops needs second_pass=late_fusion")
        if self.second_pass_anchor and not (
            self.rounds == 2 and self.hypothesis_source == "draws" and self.second_pass in ("hypothesis", "late_fusion")
        ):
            raise ValueError("second_pass_anchor needs rounds=2, hypothesis_source=draws and second_pass hypothesis or late_fusion")
        if self.second_pass == "shared_read" and self.hypothesis_source != "draws":
            raise ValueError("second_pass=shared_read needs hypothesis_source=draws")
        if len(self.clearance_prior_mm) != 2 or not 0 <= self.clearance_prior_mm[0] < self.clearance_prior_mm[1]:
            raise ValueError("clearance_prior_mm must be [low, high] with 0 <= low < high")
        if self.clearance_readout_mm:
            low_high = self.clearance_readout_mm
            if len(low_high) != 2 or not 0 <= low_high[0] < low_high[1]:
                raise ValueError("clearance_readout_mm must be [] or [low, high] with 0 <= low < high")
            if self.clearance_state or self.hypothesis_source != "modes":
                raise ValueError("clearance_readout_mm is for models without clearance_state and drawn candidates")
        if self.clearance_prior_every and not (self.clearance_state and self.hypothesis_source == "draws"):
            raise ValueError("clearance_prior_every needs clearance_state and hypothesis_source=draws")
        if self.second_pass == "score" and (self.hypothesis_source != "draws" or not self.reread_forward_model):
            raise ValueError("second_pass=score needs hypothesis_source=draws and reread_forward_model")
        if (self.hypothesis_source != "modes" or self.second_pass != "hypothesis") and self.rounds != 2:
            raise ValueError("hypothesis_source/second_pass need rounds=2")
        if self.second_pass == "recurrent" and (self.hypothesis_source != "modes" or self.reread_forward_model):
            raise ValueError("second_pass=recurrent uses no hypotheses: keep hypothesis_source=modes, no reread_forward_model")
        if self.reread_values and (self.rounds != 2 or self.second_pass != "hypothesis"):
            raise ValueError("reread_values needs rounds=2 and second_pass=hypothesis")
        if self.hypothesis_candidates and self.hypothesis_source != "draws":
            raise ValueError("hypothesis_candidates needs hypothesis_source=draws")
        if self.tracking_residual and (not self.input_normalization or self.action_dim > self.robot_dim):
            raise ValueError("tracking_residual needs input_normalization and action_dim <= robot_dim")
        if self.recorder_policy not in RECORDER_POLICIES:
            raise ValueError(f"recorder_policy must be one of {sorted(RECORDER_POLICIES)}")
        fractions = self.recorder_query_fractions
        # Negative values are queries between scripted touches (data/labutopia.py, _query_cutoff_indices).
        if not fractions or list(fractions) != sorted(set(fractions)) or not all(-1 < f <= 1 for f in fractions):
            raise ValueError("recorder_query_fractions must be distinct, increasing values in (-1, 1]")
        if not self.recorder_query_phase and list(fractions) != [0.0]:
            raise ValueError("recorder_query_fractions need recorder_query_phase")
        if self.recorder_success_label not in ("recorded", "task_outcome"):
            raise ValueError("recorder_success_label must be 'recorded' or 'task_outcome'")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        for name in ("min_std", "translation_scale", "rotation_scale", "bias_bound", "recorder_force_scale"):
            if getattr(self, name) <= 0:
                raise ValueError(f"model.{name} must be positive")
        if self.slot_translation_scales:
            if self.vision:
                raise ValueError("slot_translation_scales need model.vision=false (slot i is entity i)")
            if len(self.slot_translation_scales) > self.slots or min(self.slot_translation_scales) <= 0:
                raise ValueError("slot_translation_scales must be positive, at most one per slot")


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
    # Evidence ablation (C2 v4 "hole B only"): keep only frames from the first one in this recorder
    # phase on, in training and evaluation ("" keeps all; applied before history_frames).
    history_after_phase: str = ""
    # Which contiguous segment of that phase starts the kept history (1 = the first). C2 v4
    # amendment 2 (2026-12-12): rotor episodes begin with a rack-to-hole-A transfer, so the
    # "hole B only" baseline needs the second transfer (A to B); with 1 it kept hole A's touches.
    history_after_phase_occurrence: int = 1
    # Data scaling (claim C4): train on a seeded subset of the training split, this many systems
    # and this many runs per system (0 keeps all; the query records of a run stay together).
    # Validation and test splits are never subsampled.
    train_systems: int = 0
    train_runs_per_system: int = 0
    # Explicit training systems (system ids of the training split); overrides train_systems.
    # Scale curve (2026-12-12): family-balanced, nested 6 within 12 within 24.
    train_system_ids: list[str] = field(default_factory=list)
    ema_decay: float = 0.99
    eval_every: int = 200
    save_every: int = 200
    vision_weight: float = 1.0
    state_weight: float = 1.0
    prediction_weight: float = 1.0
    geometry_weight: float = 0.1
    round1_weight: float = 0.25
    # Weight of the forward model's true-state evidence score (model.reread_forward_model).
    forward_model_weight: float = 1.0
    # Direct log score of the mixture's marginal success probability (2026-11-12).
    # 0 keeps the joint mixture objective only; round 1 gets it scaled by round1_weight.
    success_marginal_weight: float = 0.0
    # Extra log score of the hole's lateral offset alone (slot 1 translation x, y; slot order
    # tube, hole, hand), mode mixture kept, final pass only. In the joint pose score these are
    # 2 of 18 dimensions (R5, 2026-12-08). 0 keeps the joint objective only.
    hole_offset_weight: float = 0.0
    # The same hole-offset score on the first pass (scaled by round1_weight like the rest of it), so
    # the first-pass hole uncertainty that sets the drawn candidates' spread is calibrated too.
    hole_offset_first_weight: float = 0.0
    # Log score of the radial clearance (model.clearance_state), mode mixture kept; the first pass
    # gets it scaled by round1_weight.
    clearance_weight: float = 1.0
    # Per-candidate supervision (method 2026-12-12, 方案-第二遍不跟随候选.md change 2): each final
    # component also scored on its own, weighted by how close its drawn candidate is to the truth
    # (softmax of -d^2 / (temperature * mean d^2), dimensionless). 0 = off, the mixture score only.
    per_candidate_weight: float = 0.0
    per_candidate_temperature: float = 0.5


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
        if t.history_after_phase_occurrence < 1:
            raise ValueError("train.history_after_phase_occurrence must be >= 1")
        if t.history_after_phase:
            from .data.labutopia import PHASES  # deferred: the importer imports this module

            if t.history_after_phase not in PHASES:
                raise ValueError(f"train.history_after_phase {t.history_after_phase!r} is not a LabUtopia phase")
        if t.train_systems < 0 or t.train_runs_per_system < 0:
            raise ValueError("train.train_systems and train.train_runs_per_system must be >= 0")
        if t.train_system_ids and t.train_systems:
            raise ValueError("give train.train_system_ids or train.train_systems, not both")
        if not 0 <= t.camera_dropout < 1:
            raise ValueError("train.camera_dropout must be in [0, 1)")
        if t.camera_dropout and not self.model.vision:
            raise ValueError("train.camera_dropout needs model.vision=true")
        weights = (
            t.vision_weight, t.state_weight, t.prediction_weight, t.geometry_weight,
            t.round1_weight, t.success_marginal_weight, t.weight_decay, t.forward_model_weight,
            t.hole_offset_first_weight, t.clearance_weight,
        )
        if min(weights) < 0:
            raise ValueError("loss weights and weight decay must be nonnegative")
        if t.per_candidate_weight < 0 or not t.per_candidate_temperature > 0:
            raise ValueError("train.per_candidate_weight must be >= 0 and per_candidate_temperature > 0")
        if t.per_candidate_weight and not (self.model.rounds == 2 and self.model.hypothesis_source == "draws"):
            # Every arm with one final component per drawn candidate shares the switch (reviewer
            # 2026-12-12). For score/shared_read the components ARE the detached candidates and
            # the term has no gradient (a constant); O1-O3, O5 have no candidates.
            raise ValueError("train.per_candidate_weight needs drawn candidates, one per final component "
                             "(rounds=2, hypothesis_source=draws)")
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
