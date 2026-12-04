"""Fixed-weight inference and append-only sensor history; no control is auto-executed."""

from __future__ import annotations

from dataclasses import fields, replace

import torch

from .config import ModelConfig
from .geometry import pose_to_matrix, relative_transform
from .losses import scales
from .model import RCHPFN
from .schema import EvidenceBatch, ModelOutput, RecorderEvidence, groups


@torch.no_grad()
def belief_to_dict(output: ModelOutput, evidence: EvidenceBatch, cfg: ModelConfig) -> dict:
    if evidence.batch_size != 1:
        raise ValueError("JSON inference exports one scene at a time")
    belief = output.final
    physical_mean = belief.mean[0] * scales(cfg, belief.mean.device)
    latest = evidence.frame_valid[0].nonzero()[-1, 0]
    visual_transforms = pose_to_matrix(physical_mean)
    anchors = evidence.anchor_poses[0, latest][None].expand(cfg.modes, -1, -1, -1)
    nodes = torch.cat([visual_transforms, anchors], 1)
    edges = output.edge_index
    relations = relative_transform(nodes[:, edges[0]], nodes[:, edges[1]])
    scale_vector = scales(cfg, belief.mean.device).repeat(cfg.slots)
    result = {
        "schema_version": 1,
        "observation_cutoff_s": float(evidence.query_time[0]),
        "latest_exposure_s": float(evidence.timestamps[0, latest]),
        "reference_version": int(evidence.reference_version[0]),
        "coordinate_frame": "robot_base",
        "translation_unit": "m",
        "rotation_unit": "rad",
        "density_coordinates": "fixed xyz + principal local rotvec chart, not SE3 Haar",
        "calibrated": False,
        "control_ready": False,
        "metric_source_available": bool(evidence.metric_valid[0]),
        "next_action": "observe_or_review",
        "slot_ids_are_persistent_entity_ids": False,
        "mode_weights": belief.weights[0].tolist(),
        "node_pose_chart_mean": physical_mean.tolist(),
        "covariance_diagonal": (belief.diagonal[0] * scale_vector.square()).tolist(),
        "covariance_factor": (belief.factor[0] * scale_vector[None, :, None]).tolist(),
        "covariance_convention": "cov(xyz,rotvec)=diag(diagonal)+factor@factor.T; not tangent covariance",
        "edge_index": edges.T.tolist(),
        "relative_transforms": relations.tolist(),
        "change_probabilities": belief.change_logits[0].softmax(-1).tolist(),
        "change_class_order": ["no_event", "before_window"]
        + [f"window_bin_{i}" for i in range(cfg.time_bins)],
        "task_relevance_scores": None,
        "contact_probabilities": None,
        "auxiliary_head_status": "withheld until supervision and calibration provenance are supplied",
        "slot_presence": output.presence_logits[0, latest].sigmoid().tolist(),
        "association_probabilities": output.association_logits[0, latest].softmax(-1).tolist(),
        "source_ids": evidence.source_ids[0, evidence.frame_valid[0]].tolist(),
    }
    if output.prediction is not None:
        result["prediction"] = {key: value[0].tolist() for key, value in output.prediction.items()}
    return result


def _concat_time(left, right, trace_capacity: int):
    """Concatenate two records along evidence time; untimed fields come from ``right``."""
    values = {}
    for f in fields(left):
        a, b = getattr(left, f.name), getattr(right, f.name)
        if f.metadata.get("nested"):
            if (a is None) != (b is None):
                raise ValueError(f"{f.name} evidence must be present in every appended observation or none")
            values[f.name] = None if a is None else _concat_time(a, b, trace_capacity)
        elif f.metadata.get("time"):
            values[f.name] = torch.cat([a, b], 1)
        else:
            values[f.name] = b
    if isinstance(left, RecorderEvidence):
        values.update(_merge_traces(left, right, trace_capacity))
    return type(left)(**values)


def _merge_traces(left: RecorderEvidence, right: RecorderEvidence, capacity: int) -> dict:
    """Union of both high-rate traces, chronological, deduplicated by time, newest kept."""
    traced = [row for row in (left, right) if row.trace_times is not None]
    names = groups(RecorderEvidence)["trace"]
    if not traced:
        return dict.fromkeys(names)
    merged = {name: torch.cat([getattr(row, name) for row in traced], 1) for name in names}
    valid = merged["trace_valid"][0].nonzero().flatten()
    if not valid.numel():
        return dict.fromkeys(names)
    times = merged["trace_times"][0, valid]
    ordered = valid[torch.argsort(times, stable=True)]
    ordered_times = merged["trace_times"][0, ordered]
    distinct = torch.ones_like(ordered_times, dtype=torch.bool)
    distinct[:-1] = ordered_times[:-1] != ordered_times[1:]
    keep = ordered[distinct][-capacity:]
    return {name: value[:, keep] for name, value in merged.items()}


class StreamingSession:
    """Append actual observations, keep a bounded causal window, recompute belief.

    Entity/reference resets start a new session. This class does not multiply a prior
    posterior by evidence already used. Source IDs prevent double-counting latest frames.
    """

    def __init__(self, model: RCHPFN):
        self.model = model.eval()
        self.evidence: EvidenceBatch | None = None
        self._external_segments: torch.Tensor | None = None

    def append(self, observation: EvidenceBatch) -> None:
        if observation.batch_size != 1:
            raise ValueError("one scene per streaming session")
        keep = observation.frame_valid[0].nonzero().flatten()
        if not keep.numel():
            raise ValueError("cannot append an empty observed prefix")
        observation = observation.select_time(keep)
        # Stable external segment IDs can exceed the model's local window capacity.
        original_segments = observation.segment_ids.clone()
        if original_segments.min() < 0 or (original_segments[:, 1:] < original_segments[:, :-1]).any():
            raise ValueError("external segment IDs must be chronological and nonnegative")
        _, local = original_segments.unique_consecutive(return_inverse=True)
        observation = replace(observation, segment_ids=local)
        observation.validate(self.model.cfg)
        if self.evidence is None:
            self.evidence = observation
            self._external_segments = original_segments
            return
        previous = self.evidence
        if original_segments[0, 0] < self._external_segments[0, -1]:
            raise ValueError("external segment IDs moved backwards")
        if not torch.equal(previous.reference_version, observation.reference_version):
            raise ValueError("reference changed; create a new session with explicit entity mapping")
        if not torch.equal(previous.task, observation.task):
            raise ValueError("task changed; create a new session")
        if observation.timestamps[0].min() < previous.timestamps[0].max():
            raise ValueError("late data must be aligned into a new causal prefix before append")
        if set(previous.source_ids[0].tolist()).intersection(observation.source_ids[0].tolist()):
            raise ValueError("duplicate observed source ID")
        merged = _concat_time(previous, observation, self.model.cfg.recorder_trace_frames)
        external = torch.cat([self._external_segments, original_segments], 1)
        # Enforce segment and frame budgets, preserving chronological source IDs.
        cfg = self.model.cfg
        unique = external[0].unique_consecutive()
        cutoff = unique[max(0, unique.numel() - cfg.max_segments)]
        keep = (external[0] >= cutoff).nonzero().flatten()[-cfg.max_frames :]
        merged = merged.select_time(keep)
        external = external[:, keep]
        _, remapped = external.unique_consecutive(return_inverse=True)
        merged = replace(merged, segment_ids=remapped)
        merged.validate(cfg)
        self.evidence = merged
        self._external_segments = external

    @torch.no_grad()
    def infer(self, future_actions=None) -> ModelOutput:
        if self.evidence is None:
            raise ValueError("no observations")
        return self.model(self.evidence, future_actions)
