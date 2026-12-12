"""The data contract: sensor-only model inputs and separately typed training targets.

Every tensor field declares its kind (``bool``, ``int``, ``float`` or ``rgb``) and whether its
first non-batch axis is evidence time. Storage, batching, slicing and validation all read these
declarations, so the field list exists exactly once.

Input groups:
  core      always present: proprioception, commands, timing, task, FK base/hand anchors.
  cameras   optional, all-or-none: RGB, pixel/camera masks, calibration.
  recorder  simulator-only channels, present iff the input policy exposes any (config.py).
Targets: core supervision plus optional image-space label groups (segmentation, next frame,
image points), each present only where it was actually labeled.
"""

from __future__ import annotations

from dataclasses import Field, dataclass, field, fields, replace
from typing import Any, Iterator

import torch
from torch import Tensor

from .config import RECORDER_POLICY_CHANNELS, ModelConfig

KINDS = ("bool", "int", "float", "rgb")
TORCH_DTYPES = {"bool": torch.bool, "int": torch.long, "float": torch.float32, "rgb": torch.float32}


def tensor(kind: str, *, time: bool = False, group: str | None = None) -> Any:
    """Declare a tensor field. ``group`` marks an optional set supplied all-or-none."""
    if kind not in KINDS:
        raise ValueError(f"unknown field kind {kind!r}")
    metadata = {"kind": kind, "time": time, "group": group}
    return field(default=None, metadata=metadata) if group else field(metadata=metadata)


def nested() -> Any:
    return field(default=None, metadata={"nested": True})


def tensor_fields(cls) -> Iterator[Field]:
    return (f for f in fields(cls) if "kind" in f.metadata)


def groups(cls) -> dict[str, tuple[str, ...]]:
    result: dict[str, list[str]] = {}
    for f in tensor_fields(cls):
        if f.metadata["group"]:
            result.setdefault(f.metadata["group"], []).append(f.name)
    return {name: tuple(members) for name, members in result.items()}


class TensorRecord:
    """Dataclass mixin: device transfer and time slicing driven by the field declarations."""

    def to(self, device: str | torch.device):
        updates = {}
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, (Tensor, TensorRecord)):
                updates[f.name] = value.to(device)
        return replace(self, **updates)

    def select_time(self, keep: Tensor):
        """Keep evidence frames ``keep`` (index tensor) on every time-axis field."""
        updates = {}
        for f in fields(self):
            value = getattr(self, f.name)
            if value is None:
                continue
            if f.metadata.get("nested"):
                updates[f.name] = value.select_time(keep)
            elif f.metadata.get("time"):
                updates[f.name] = value[:, keep]
        return replace(self, **updates)

    def check_fields(self, shapes: dict[str, tuple[int | None, ...]], batch: int, prefix: str) -> None:
        for name, groups_members in groups(type(self)).items():
            present = [getattr(self, member) is not None for member in groups_members]
            if any(present) and not all(present):
                raise ValueError(f"{prefix}{name} fields must be supplied together: {groups_members}")
        for f in tensor_fields(type(self)):
            value = getattr(self, f.name)
            if value is None:
                if not f.metadata["group"]:
                    raise ValueError(f"{prefix}{f.name} is required")
                continue
            expected = (batch, *shapes[f.name])
            if value.ndim != len(expected) or any(
                size is not None and actual != size for actual, size in zip(value.shape, expected)
            ):
                raise ValueError(f"{prefix}{f.name}: expected {expected}, got {tuple(value.shape)}")
            if value.dtype != TORCH_DTYPES[f.metadata["kind"]]:
                raise ValueError(f"{prefix}{f.name} must be {f.metadata['kind']}, got {value.dtype}")
            if value.is_floating_point() and not torch.isfinite(value).all():
                raise ValueError(f"{prefix}{f.name} contains nonfinite values; use masks, not NaN")
            if f.metadata["kind"] == "rgb" and value.numel() and (value.min() < 0 or value.max() > 1):
                raise ValueError(f"{prefix}{f.name} RGB values must be in [0, 1]")


@dataclass
class CameraEvidence(TensorRecord):
    images: Tensor = tensor("rgb", time=True)  # [B,T,C,3,H,W]
    pixel_valid: Tensor = tensor("bool", time=True)  # [B,T,C,H,W]
    camera_valid: Tensor = tensor("bool", time=True)  # [B,T,C]
    calibration: Tensor = tensor("float", time=True)  # [B,T,C,25]: K (9) + camera-to-base (16)

    def visible(self, frame_valid: Tensor) -> Tensor:
        """[B,T,C] frames that actually carry pixels."""
        return self.camera_valid & frame_valid[..., None] & self.pixel_valid.flatten(-2).any(-1)

    def validate(self, cfg: ModelConfig, b: int, t: int) -> None:
        c = self.images.shape[2] if self.images.ndim == 6 else 0
        if not 1 <= c <= cfg.max_cameras:
            raise ValueError("camera count must be in [1, model.max_cameras]")
        h = cfg.image_size
        self.check_fields(
            {
                "images": (t, c, 3, h, h),
                "pixel_valid": (t, c, h, h),
                "camera_valid": (t, c),
                "calibration": (t, c, 25),
            },
            b,
            "cameras.",
        )


# Recorder channel -> the validity masks that expose it. A policy hides a channel by keeping
# these masks false (the importer also zeroes the values; raw sources stay in the archive).
RECORDER_CHANNEL_MASKS = {
    "body": ("body_valid",),
    "contact": ("contact_valid", "contact_point_valid"),
    "phase": ("phase_valid",),
    "trace": ("trace_valid",),
}


def hidden_channel_leaks(masks: dict[str, Any], policy: str) -> list[str]:
    """Mask names that expose a channel the policy hides. Works for tensors and arrays."""
    allowed = RECORDER_POLICY_CHANNELS[policy]
    return [
        name
        for channel, names in RECORDER_CHANNEL_MASKS.items()
        if channel not in allowed
        for name in names
        if masks.get(name) is not None and bool(masks[name].any())
    ]


@dataclass
class RecorderEvidence(TensorRecord):
    """Simulator-only channels aligned to the evidence frames, in the initial robot-base frame."""

    body_positions: Tensor = tensor("float", time=True)  # [B,T,Nb,3] object bodies
    body_orientations_wxyz: Tensor = tensor("float", time=True)  # [B,T,Nb,4]
    body_valid: Tensor = tensor("bool", time=True)  # [B,T,Nb]
    contact_force_base: Tensor = tensor("float", time=True)  # [B,T,P,3]
    contact_normal_force: Tensor = tensor("float", time=True)  # [B,T,P]
    contact_count: Tensor = tensor("int", time=True)  # [B,T,P]
    contact_valid: Tensor = tensor("bool", time=True)  # [B,T,P]
    contact_points_base: Tensor = tensor("float", time=True)  # [B,T,P,K,3]
    contact_normals_base: Tensor = tensor("float", time=True)  # [B,T,P,K,3]
    contact_separations: Tensor = tensor("float", time=True)  # [B,T,P,K]
    contact_point_valid: Tensor = tensor("bool", time=True)  # [B,T,P,K]
    phase_ids: Tensor = tensor("int", time=True)  # [B,T]
    phase_valid: Tensor = tensor("bool", time=True)  # [B,T]
    # High-rate hand/tube trace on its own clock (not the evidence frame axis).
    trace_times: Tensor | None = tensor("float", group="trace")  # [B,H]
    trace_body_positions: Tensor | None = tensor("float", group="trace")  # [B,H,2,3]
    trace_body_orientations_wxyz: Tensor | None = tensor("float", group="trace")  # [B,H,2,4]
    trace_valid: Tensor | None = tensor("bool", group="trace")  # [B,H]

    def validate(self, cfg: ModelConfig, b: int, t: int, timestamps: Tensor, query_time: Tensor) -> None:
        nb, p, k = cfg.recorder_body_count, cfg.recorder_contact_pairs, cfg.recorder_contact_points
        h = self.trace_times.shape[1] if self.trace_times is not None else 0
        self.check_fields(
            {
                "body_positions": (t, nb, 3),
                "body_orientations_wxyz": (t, nb, 4),
                "body_valid": (t, nb),
                "contact_force_base": (t, p, 3),
                "contact_normal_force": (t, p),
                "contact_count": (t, p),
                "contact_valid": (t, p),
                "contact_points_base": (t, p, k, 3),
                "contact_normals_base": (t, p, k, 3),
                "contact_separations": (t, p, k),
                "contact_point_valid": (t, p, k),
                "phase_ids": (t,),
                "phase_valid": (t,),
                "trace_times": (h,),
                "trace_body_positions": (h, 2, 3),
                "trace_body_orientations_wxyz": (h, 2, 4),
                "trace_valid": (h,),
            },
            b,
            "recorder.",
        )
        leaks = hidden_channel_leaks({f.name: getattr(self, f.name) for f in fields(self)}, cfg.recorder_policy)
        if leaks:
            raise ValueError(f"recorder policy {cfg.recorder_policy} hides {leaks}")
        if (self.contact_count < 0).any() or (self.contact_count > k).any():
            raise ValueError("recorder.contact_count outside [0, recorder_contact_points]")
        if (self.contact_point_valid & ~self.contact_valid[..., None]).any():
            raise ValueError("contact points cannot be valid when their contact pair is missing")
        if (self.contact_valid & (self.contact_point_valid.sum(-1) != self.contact_count)).any():
            raise ValueError("valid contact point count disagrees with contact_count")
        if (self.phase_ids < 0).any() or (self.phase_ids >= 64).any():
            raise ValueError("phase IDs must be in [0, 64)")
        if self.trace_times is not None:
            if cfg.recorder_trace_frames and h > cfg.recorder_trace_frames:
                raise ValueError("recorder trace exceeds configured capacity")
            for row in range(b):
                times = self.trace_times[row, self.trace_valid[row]]
                if (times[1:] < times[:-1]).any():
                    raise ValueError("recorder trace must be chronological")
                if (times > query_time[row]).any():
                    raise ValueError("future recorder trace sample in current-state evidence")


@dataclass
class EvidenceBatch(TensorRecord):
    frame_valid: Tensor = tensor("bool", time=True)  # [B,T]
    timestamps: Tensor = tensor("float", time=True)  # [B,T] exposure time
    arrival_times: Tensor = tensor("float", time=True)  # [B,T]
    query_time: Tensor = tensor("float")  # [B]
    actions: Tensor = tensor("float", time=True)  # [B,T,action_dim] commanded targets
    robots: Tensor = tensor("float", time=True)  # [B,T,robot_dim] measured proprioception
    task: Tensor = tensor("float")  # [B,task_dim]
    observed_results: Tensor = tensor("float", time=True)  # [B,T,outcome_dim]
    result_valid: Tensor = tensor("bool", time=True)  # [B,T,outcome_dim]
    segment_ids: Tensor = tensor("int", time=True)  # [B,T]
    anchor_poses: Tensor = tensor("float", time=True)  # [B,T,2,4,4] base and hand (FK)
    metric_valid: Tensor = tensor("bool")  # [B]
    source_ids: Tensor = tensor("int", time=True)  # [B,T]
    reference_version: Tensor = tensor("int")  # [B]
    cameras: CameraEvidence | None = nested()
    recorder: RecorderEvidence | None = nested()

    @property
    def batch_size(self) -> int:
        return self.frame_valid.shape[0]

    def validate(self, cfg: ModelConfig) -> None:
        if self.frame_valid.ndim != 2:
            raise ValueError("frame_valid must have shape [B,T]")
        b, t = self.frame_valid.shape
        if min(b, t) < 1 or t > cfg.max_frames:
            raise ValueError("evidence capacity exceeded; explicitly select a causal window")
        self.check_fields(
            {
                "frame_valid": (t,),
                "timestamps": (t,),
                "arrival_times": (t,),
                "query_time": (),
                "actions": (t, cfg.action_dim),
                "robots": (t, cfg.robot_dim),
                "task": (cfg.task_dim,),
                "observed_results": (t, cfg.outcome_dim),
                "result_valid": (t, cfg.outcome_dim),
                "segment_ids": (t,),
                "anchor_poses": (t, 2, 4, 4),
                "metric_valid": (),
                "source_ids": (t,),
                "reference_version": (),
            },
            b,
            "",
        )
        if self.cameras is not None:
            if not cfg.vision:
                raise ValueError("camera evidence requires model.vision=true")
            self.cameras.validate(cfg, b, t)
        if (self.recorder is not None) != cfg.recorder_enabled:
            raise ValueError(f"recorder_policy {cfg.recorder_policy} requires recorder evidence iff it exposes channels")
        if self.recorder is not None:
            self.recorder.validate(cfg, b, t, self.timestamps, self.query_time)
        valid = self.frame_valid
        if not valid.any(-1).all():
            raise ValueError("each item needs at least one observed frame")
        if ((self.timestamps > self.query_time[:, None]) & valid).any():
            raise ValueError("future exposure in current-state evidence")
        if ((self.arrival_times > self.query_time[:, None]) & valid).any():
            raise ValueError("unarrived sensor observation in evidence")
        if ((self.arrival_times < self.timestamps) & valid).any():
            raise ValueError("arrival cannot precede exposure")
        for row in range(b):
            times, ids = self.timestamps[row, valid[row]], self.source_ids[row, valid[row]]
            segments = self.segment_ids[row, valid[row]]
            if (times[1:] < times[:-1]).any() or (segments[1:] < segments[:-1]).any():
                raise ValueError("evidence must be chronological")
            if ids.unique().numel() != ids.numel():
                raise ValueError("duplicate observation source; deduplicate latest/context")
            if segments.min() < 0 or segments.max() >= cfg.max_segments:
                raise ValueError("segment index out of configured bounds")


@dataclass
class CameraTargets(TensorRecord):
    """Image-space supervision. Each group exists only where that label was produced."""

    instance_masks: Tensor | None = tensor("bool", time=True, group="segmentation")  # [B,T,N,H,W] camera 0
    visibility: Tensor | None = tensor("float", time=True, group="segmentation")  # [B,T,N] visible fraction
    future_image: Tensor | None = tensor("rgb", group="future")  # [B,C,3,H,W] next frame
    future_image_valid: Tensor | None = tensor("bool", group="future")  # [B,C]
    image_points: Tensor | None = tensor("float", group="image_points")  # [B,N,2] camera-0 pixels
    image_points_valid: Tensor | None = tensor("bool", group="image_points")  # [B,N]

    def validate(self, cfg: ModelConfig, b: int, t: int, n: int) -> None:
        h = cfg.image_size
        c = self.future_image.shape[1] if self.future_image is not None and self.future_image.ndim == 5 else None
        self.check_fields(
            {
                "instance_masks": (t, n, h, h),
                "visibility": (t, n),
                "future_image": (c, 3, h, h),
                "future_image_valid": (c,),
                "image_points": (n, 2),
                "image_points_valid": (n,),
            },
            b,
            "target.cameras.",
        )
        if all(getattr(self, f.name) is None for f in tensor_fields(type(self))):
            raise ValueError("target.cameras must hold at least one label group")
        if self.visibility is not None and self.visibility.numel() and (self.visibility.min() < 0 or self.visibility.max() > 1):
            raise ValueError("visibility must be a fraction in [0, 1]")


@dataclass
class TrainingTargets(TensorRecord):
    poses: Tensor = tensor("float")  # [B,N,6] xyz + rotvec, robot base frame
    pose_valid: Tensor = tensor("bool")  # [B,N,6]
    entity_valid: Tensor = tensor("bool")  # [B,N]
    change_times: Tensor = tensor("int")  # [B,N,N] 0 none, 1 before window, 2+ window bin
    change_valid: Tensor = tensor("bool")  # [B,N,N]
    future_actions: Tensor = tensor("float")  # [B,action_dim]
    future_response: Tensor = tensor("float")  # [B,robot_dim]
    future_response_valid: Tensor = tensor("bool")  # [B,robot_dim]
    future_success: Tensor = tensor("float")  # [B] in [0, 1]
    future_success_valid: Tensor = tensor("bool")  # [B]
    equivalent_poses: Tensor | None = tensor("float", group="equivalent")  # [B,L,N,6]
    equivalent_valid: Tensor | None = tensor("bool", group="equivalent")  # [B,L]
    relation_relevance: Tensor | None = tensor("float", group="relevance")  # [B,N,N] in [0,1]
    relation_relevance_valid: Tensor | None = tensor("bool", group="relevance")
    contact_states: Tensor | None = tensor("int", group="contact")  # [B,N,N] 0 unknown/1 no/2 yes
    contact_valid: Tensor | None = tensor("bool", group="contact")
    # Radial clearance of the inserted hole (mm), a supervised hidden state (model.clearance_state).
    clearance: Tensor | None = tensor("float", group="clearance")  # [B]
    clearance_valid: Tensor | None = tensor("bool", group="clearance")  # [B]
    cameras: CameraTargets | None = nested()

    def validate(self, cfg: ModelConfig, t: int) -> None:
        if self.poses.ndim != 3:
            raise ValueError("poses must have shape [B,N,6]")
        b, n = self.poses.shape[:2]
        if not 1 <= n <= cfg.slots:
            raise ValueError("target object count must be in [1, model.slots]")
        self.check_fields(
            {
                "poses": (n, 6),
                "pose_valid": (n, 6),
                "entity_valid": (n,),
                "change_times": (n, n),
                "change_valid": (n, n),
                "future_actions": (cfg.action_dim,),
                "future_response": (cfg.robot_dim,),
                "future_response_valid": (cfg.robot_dim,),
                "future_success": (),
                "future_success_valid": (),
                "equivalent_poses": (None, n, 6),
                "equivalent_valid": (None,),
                "relation_relevance": (n, n),
                "relation_relevance_valid": (n, n),
                "contact_states": (n, n),
                "contact_valid": (n, n),
                "clearance": (),
                "clearance_valid": (),
            },
            b,
            "target.",
        )
        if self.cameras is not None:
            self.cameras.validate(cfg, b, t, n)
        entity = self.entity_valid
        pair = entity[:, :, None] & entity[:, None, :]
        if (self.pose_valid & ~entity[..., None]).any():
            raise ValueError("padded entities cannot have valid pose coordinates")
        if (self.change_valid & ~pair).any():
            raise ValueError("change_valid refers to a padded entity")
        if self.change_valid.diagonal(dim1=1, dim2=2).any():
            raise ValueError("self-relations cannot have change labels")
        if (self.change_times < 0).any() or (self.change_times > cfg.time_bins + 1).any():
            raise ValueError("change_times outside [0, time_bins + 1]")
        if (self.future_success < 0).any() or (self.future_success > 1).any():
            raise ValueError("future_success must be in [0, 1]")
        if self.relation_relevance is not None:
            if (self.relation_relevance_valid & ~pair).any():
                raise ValueError("relation_relevance_valid refers to a padded entity")
            if self.relation_relevance.numel() and (
                self.relation_relevance.min() < 0 or self.relation_relevance.max() > 1
            ):
                raise ValueError("relation_relevance must be in [0, 1]")
        if self.contact_states is not None:
            if (self.contact_valid & ~pair).any():
                raise ValueError("contact_valid refers to a padded entity")
            if (self.contact_states < 0).any() or (self.contact_states > 2).any():
                raise ValueError("contact_states must use 0=unknown, 1=no, 2=yes")
            if (self.contact_valid & (self.contact_states == 0)).any():
                raise ValueError("valid contact annotations cannot use the unknown state")
        cameras = self.cameras
        if cameras is not None and cameras.image_points_valid is not None:
            if (cameras.image_points_valid & ~entity).any():
                raise ValueError("image_points_valid refers to a padded entity")


@dataclass
class JointBelief:
    """Density in a fixed xyz/rotation-vector chart; modes share low-rank covariance."""

    logits: Tensor  # [B,K]
    mean: Tensor  # [B,K,S,6], normalized chart
    diagonal: Tensor  # [B,K,S*6], strictly positive variance
    factor: Tensor  # [B,K,S*6,rank]
    node_features: Tensor  # [B,K,S+2,D]
    change_logits: Tensor  # [B,K,E,time_bins+2]
    relevance_logits: Tensor  # [B,K,E]
    contact_logits: Tensor  # [B,K,E,3], unknown/no/yes
    # model.clearance_state only: radial clearance of the hole per mode (mm), mean and std.
    clearance_mean: Tensor | None = None  # [B,K]
    clearance_std: Tensor | None = None  # [B,K]

    @property
    def weights(self) -> Tensor:
        return self.logits.softmax(-1)


@dataclass
class ModelOutput:
    first: JointBelief
    final: JointBelief
    edge_index: Tensor
    presence_logits: Tensor  # [B,T,S]
    association_logits: Tensor  # [B,T,S,S+1], last=new/unmatched
    background: Tensor  # [B,D]
    evidence_mask: Tensor  # [B,L]
    read_bias: Tensor | None = None  # [B,K,E,L]
    reconstruction_error: Tensor | None = None  # [B,K,E,L]
    # Present only when the batch carries camera evidence.
    slot_masks: Tensor | None = None  # [B,T,S+1,C,P], includes background
    reconstruction: Tensor | None = None  # [B,T,C,3,H,W]
    prediction: dict[str, Tensor] | None = None
    first_prediction: dict[str, Tensor] | None = None
    # model.reread_forward_model only: the evidence predictor (explicit state [B,K,E,X], segment
    # actions, segment times -> tokens [B,K,E,L,D]) and the detached tokens, actions, times and
    # validity it is scored against.
    evidence_model: Any = None
    evidence_targets: tuple | None = None
    # Two passes except second_pass=recurrent: the explicit candidate poses [B,K,S,6] (normalized
    # chart) the second pass conditioned on (first-pass mode means, or model.hypothesis_source=draws).
    hypotheses: Tensor | None = None
    # model.clearance_state: the candidates' clearances (mm) [B,K].
    hypothesis_clearance: Tensor | None = None


