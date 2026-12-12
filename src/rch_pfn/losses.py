"""Proper joint mixture scoring, masked marginals and permutation-aware vision targets."""

from __future__ import annotations

import math

import torch
from scipy.optimize import linear_sum_assignment
from torch import Tensor, nn
from torch.nn import functional as F

from .config import Config, ModelConfig
from .schema import EvidenceBatch, JointBelief, ModelOutput, TrainingTargets


def scales(cfg: ModelConfig, device) -> Tensor:
    """[slots, 6] chart units: translation (m) then rotation (rad) per slot."""
    translation = list(cfg.slot_translation_scales) + [cfg.translation_scale] * (cfg.slots - len(cfg.slot_translation_scales))
    return torch.tensor([[t] * 3 + [cfg.rotation_scale] * 3 for t in translation], device=device)


def object_scales(cfg: ModelConfig, count: int, device) -> Tensor:
    """[count, 6] chart units of target objects 0..count-1 (slot i is object i when per-slot
    charts are set; otherwise every slot shares one chart)."""
    table = scales(cfg, device)
    if count <= cfg.slots:
        return table[:count]
    if cfg.slot_translation_scales:
        raise ValueError("more target objects than slots")
    return table[:1].expand(count, -1)


def mixture_log_prob(logits: Tensor, component_log_prob: Tensor) -> Tensor:
    return torch.logsumexp(logits.log_softmax(-1) + component_log_prob, -1)


def lowrank_marginal_log_prob(
    mean: Tensor, diagonal: Tensor, factor: Tensor, value: Tensor, valid: Tensor
) -> Tensor:
    """Exact marginal over labeled dimensions, retaining covariance across all nodes.

    Returns [K]. An empty target contributes zero (no spurious log-weight penalty).
    Inputs are one scene's [K,D], [K,D], [K,D,R], [D], [D].
    """
    selected = valid.bool()
    if not selected.any():
        return mean.sum(-1) * 0
    distribution = torch.distributions.LowRankMultivariateNormal(
        mean[:, selected].float(), factor[:, selected].float(), diagonal[:, selected].float()
    )
    return distribution.log_prob(value[selected].float())


def camera_frames(evidence: EvidenceBatch) -> Tensor | None:
    """[B,T] frames whose camera 0 carries pixels (instance masks supervise camera 0)."""
    if evidence.cameras is None:
        return None
    return evidence.cameras.visible(evidence.frame_valid)[:, :, 0]


def mask_supervised(output: ModelOutput, evidence: EvidenceBatch, targets: TrainingTargets) -> Tensor:
    """[B] samples with camera-0 pixels, slot masks and instance-mask targets."""
    frames = camera_frames(evidence)
    if frames is None or output.slot_masks is None or targets.cameras is None or targets.cameras.instance_masks is None:
        return torch.zeros(targets.poses.shape[0], dtype=torch.bool, device=targets.poses.device)
    return frames.any(1)


def _camera_pixels(evidence: EvidenceBatch) -> Tensor:
    """[B,T,H,W] valid camera-0 pixels of valid frames."""
    return evidence.cameras.pixel_valid[:, :, 0] & camera_frames(evidence)[..., None, None]


@torch.no_grad()
def match_entities(
    output: ModelOutput, evidence: EvidenceBatch, targets: TrainingTargets, cfg: ModelConfig
) -> list[tuple[Tensor, Tensor]]:
    """Slot-object assignment that never changes online slot state or input tokens.

    With camera-0 masks: whole-prefix Dice assignment. Without them the slots are the learned
    prior, which has no image to bind to, so slot i is assigned object i.
    """
    supervised = mask_supervised(output, evidence, targets)
    if supervised.any():
        b, t, _, _, p = output.slot_masks.shape
        grid = int(math.sqrt(p))
        predicted = output.slot_masks[:, :, : cfg.slots, 0].reshape(b, t, cfg.slots, grid, grid)
        valid_pixels = _camera_pixels(evidence)
        weights = F.adaptive_avg_pool2d(valid_pixels.float().flatten(0, 1)[:, None], (grid, grid)).reshape(b, t, grid, grid)
        masked = targets.cameras.instance_masks.float() * valid_pixels[:, :, None]
        actual = F.adaptive_avg_pool2d(masked.flatten(0, 2)[:, None], (grid, grid)).reshape(b, t, -1, grid, grid)
    matches = []
    for i in range(targets.poses.shape[0]):
        obj = targets.entity_valid[i].nonzero().flatten()
        if obj.numel() > cfg.slots:
            raise ValueError("target objects exceed slot capacity; do not silently truncate")
        if obj.numel() == 0 or not supervised[i]:
            matches.append((torch.arange(obj.numel(), device=obj.device), obj))
            continue
        pred = predicted[i].transpose(0, 1).flatten(1)
        truth = actual[i, :, obj].transpose(0, 1).flatten(1)
        weighted_pred = (predicted[i] * weights[i, :, None]).transpose(0, 1).flatten(1)
        cost = 1 - (2 * (pred @ truth.T) + 1) / (weighted_pred.sum(-1)[:, None] + truth.sum(-1)[None] + 1)
        slots_idx, objects_idx = linear_sum_assignment(cost.cpu().numpy())
        matches.append((torch.as_tensor(slots_idx, device=pred.device), obj[objects_idx]))
    return matches


def aligned_pose_targets(targets: TrainingTargets, matches, cfg: ModelConfig):
    b = targets.poses.shape[0]
    values = targets.poses.new_zeros(b, cfg.slots, 6)
    valid = torch.zeros_like(values, dtype=torch.bool)
    for i, (slots, objects) in enumerate(matches):
        values[i, slots] = targets.poses[i, objects]
        valid[i, slots] = targets.pose_valid[i, objects]
    return values / scales(cfg, values.device), valid


def state_nll(
    belief: JointBelief, targets: TrainingTargets, matches, cfg: ModelConfig, dims: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    """Joint pose log score per labeled dimension; ``dims`` [slots, 6] restricts the labels scored."""
    values, valid = aligned_pose_targets(targets, matches, cfg)
    if dims is not None:
        valid = valid & dims
    scene_losses, counts = [], []
    for i, (slots, objects) in enumerate(matches):
        count = valid[i].sum()
        if not count:
            scene_losses.append(belief.mean[i].sum() * 0)
            counts.append(count)
            continue
        alternatives = _target_alternatives(values, valid, i, slots, objects, targets, cfg)
        component = _component_log_prob(belief, i, alternatives, valid[i])
        scene_losses.append(-mixture_log_prob(belief.logits[i], component) / count.clamp_min(1))
        counts.append(count)
    return torch.stack(scene_losses).mean(), torch.stack(counts).sum()


def _target_alternatives(values: Tensor, valid: Tensor, i: int, slots, objects, targets: TrainingTargets,
                         cfg: ModelConfig) -> list[Tensor]:
    """Scene i's target in the chart, one entry per distinct symmetry representative."""
    alternatives = [values[i]]
    if targets.equivalent_poses is not None:
        if targets.equivalent_valid is None:
            raise ValueError("equivalent poses require an explicit validity mask")
        alternatives = []
        complete_representatives = []
        for j in targets.equivalent_valid[i].nonzero().flatten():
            alt = values[i].clone()
            alt[slots] = targets.equivalent_poses[i, j, objects] / scales(cfg, values.device)[slots]
            if any(torch.allclose(alt, prior) for prior in complete_representatives):
                raise ValueError("duplicate symmetry alternative would inflate probability")
            complete_representatives.append(alt)
            # Distinct full states can have the same marginal on observed coordinates.
            if not any(
                torch.allclose(alt[valid[i]], prior[valid[i]]) for prior in alternatives
            ):
                alternatives.append(alt)
        if not alternatives:
            raise ValueError("empty equivalence class")
    return alternatives


def _component_log_prob(belief: JointBelief, i: int, alternatives: list[Tensor], valid: Tensor) -> Tensor:
    """[K] log density of scene i's target under each component (symmetry representatives summed)."""
    log_prob = torch.stack(
        [
            lowrank_marginal_log_prob(
                belief.mean[i].flatten(-2),
                belief.diagonal[i],
                belief.factor[i],
                alt.flatten(),
                valid.flatten(),
            )
            for alt in alternatives
        ]
    )
    # Sum over explicitly disjoint symmetry representatives in this local chart.
    return torch.logsumexp(log_prob, 0)


def candidate_assignment(hypotheses: Tensor, alternatives: list[Tensor], valid: Tensor, temperature: float) -> Tensor:
    """[K] soft assignment of the target to scene's drawn candidates [K,S,6] (chart units).

    d_k^2 = mean squared chart distance over the labeled dimensions to the nearest symmetry
    representative; a = softmax(-d^2 / (temperature * mean_k d^2)), so the temperature is
    dimensionless (scale-free across scenes and query times). Detached: it only says which
    component should answer for the truth, it is not itself trained.
    """
    hyp = hypotheses.detach().flatten(-2)[:, valid.flatten()]  # [K, labeled]
    d2 = torch.stack([(hyp - alt.flatten()[valid.flatten()]).square().mean(-1) for alt in alternatives]).min(0).values
    return torch.softmax(-d2 / (temperature * d2.mean().clamp_min(1e-12)), -1)


def per_candidate_nll(
    belief: JointBelief, hypotheses: Tensor, targets: TrainingTargets, matches, cfg: ModelConfig, temperature: float
) -> Tensor:
    """Per-candidate supervision (method, 2026-12-12, train.per_candidate_weight; 方案-第二遍不跟随候选.md
    change 2). The mixture score never ties final component k to drawn candidate k: nine copies of
    one answer score as well. Here each final component is scored on its own (its log density of
    the target, per labeled dimension), weighted by how close ITS candidate is to the truth
    (``candidate_assignment``): the component whose candidate is near the truth must be sharp
    there, a component whose candidate is far is barely constrained. So what component k should
    output depends on candidate k, and the second pass has to read it. Requires final component k
    to be decoded from candidate k (hypothesis_source=draws; second_pass hypothesis/late_fusion); on
    score/shared_read the components are the detached candidates and the term is a constant."""
    if hypotheses is None or hypotheses.shape[:2] != belief.mean.shape[:2]:
        raise ValueError("per-candidate supervision needs one drawn candidate per final component")
    values, valid = aligned_pose_targets(targets, matches, cfg)
    scene_losses = []
    for i, (slots, objects) in enumerate(matches):
        count = valid[i].sum()
        if not count:
            scene_losses.append(belief.mean[i].sum() * 0)
            continue
        alternatives = _target_alternatives(values, valid, i, slots, objects, targets, cfg)
        component = _component_log_prob(belief, i, alternatives, valid[i])
        weight = candidate_assignment(hypotheses[i], alternatives, valid[i], temperature)
        scene_losses.append(-(weight * component).sum() / count.clamp_min(1))
    return torch.stack(scene_losses).mean()


def change_loss(
    belief: JointBelief, edge_index: Tensor, targets: TrainingTargets, matches
) -> tuple[Tensor, int]:
    # Conditional per-edge proper scores; not a claim of independent physical events.
    terms = []
    for b, (slots, objects) in enumerate(matches):
        mapping = dict(zip(slots.tolist(), objects.tolist()))
        for e, (left, right) in enumerate(edge_index.T.tolist()):
            if left not in mapping or right not in mapping:
                continue
            i, j = mapping[left], mapping[right]
            if targets.change_valid[b, i, j]:
                label = targets.change_times[b, i, j]
                if label < 0 or label >= belief.change_logits.shape[-1]:
                    raise ValueError("change time class out of range")
                lp = belief.change_logits[b, :, e].log_softmax(-1)[:, label]
                terms.append(-mixture_log_prob(belief.logits[b], lp))
    return (torch.stack(terms).mean(), len(terms)) if terms else (belief.logits.sum() * 0, 0)


def normal_log_prob(mean: Tensor, std: Tensor, value: Tensor) -> Tensor:
    return -0.5 * ((value - mean) / std).square() - std.log() - 0.5 * math.log(2 * math.pi)


def relation_attribute_loss(
    belief: JointBelief, edge_index: Tensor, targets: TrainingTargets, matches
) -> tuple[Tensor, int]:
    terms = []
    for b, (slots, objects) in enumerate(matches):
        mapping = dict(zip(slots.tolist(), objects.tolist()))
        for e, (left, right) in enumerate(edge_index.T.tolist()):
            if left not in mapping or right not in mapping:
                continue
            i, j = mapping[left], mapping[right]
            if (
                targets.relation_relevance is not None
                and targets.relation_relevance_valid is not None
                and targets.relation_relevance_valid[b, i, j]
            ):
                score = belief.relevance_logits[b, :, e]
                label = targets.relation_relevance[b, i, j].to(score.dtype).expand_as(score)
                component = -F.binary_cross_entropy_with_logits(score, label, reduction="none")
                terms.append(-mixture_log_prob(belief.logits[b], component))
            if (
                targets.contact_states is not None
                and targets.contact_valid is not None
                and targets.contact_valid[b, i, j]
            ):
                label = targets.contact_states[b, i, j]
                if label < 0 or label > 2:
                    raise ValueError("contact target must be unknown/no/yes")
                component = belief.contact_logits[b, :, e].log_softmax(-1)[:, label]
                terms.append(-mixture_log_prob(belief.logits[b], component))
    return (torch.stack(terms).mean(), len(terms)) if terms else (belief.logits.sum() * 0, 0)


def prediction_nll(
    pred: dict | None,
    belief: JointBelief,
    targets: TrainingTargets,
    appearance_target: Tensor | None,
) -> tuple[Tensor, Tensor]:
    if pred is None:
        return belief.logits.sum() * 0, belief.logits.new_zeros(())
    response = normal_log_prob(pred["response_mean"], pred["response_std"], targets.future_response[:, None])
    valid = targets.future_response_valid
    components = (response * valid[:, None]).sum(-1)
    counts = valid.sum(-1)
    if appearance_target is not None and "appearance_mean" in pred:
        visual_ok = targets.cameras.future_image_valid.any(-1)
        appearance = normal_log_prob(pred["appearance_mean"], pred["appearance_std"], appearance_target[:, None]).sum(-1)
        components = components + appearance * visual_ok[:, None]
        counts = counts + visual_ok * appearance_target.shape[-1]
    success = -F.binary_cross_entropy_with_logits(
        pred["success_logits"],
        targets.future_success[:, None].to(pred["success_logits"].dtype).expand_as(pred["success_logits"]),
        reduction="none",
    )
    components = components + success * targets.future_success_valid[:, None]
    counts = counts + targets.future_success_valid
    loss = -mixture_log_prob(pred["mixture_logits"], components) / counts.clamp_min(1)
    return loss.mean(), counts.sum()


def success_marginal_loss(pred: dict | None, targets: TrainingTargets, like: Tensor) -> Tensor:
    """Log score of the marginal p(success) = sum_k w_k sigmoid(l_k), the number we report.

    The joint mixture score lets component weights stay near the prior while components
    specialise; this term scores the marginal directly. Computed in log space.
    """
    if pred is None:
        return like.sum() * 0
    log_w = pred["mixture_logits"].log_softmax(-1)
    logits = pred["success_logits"]
    log_p = torch.logsumexp(log_w + F.logsigmoid(logits), -1)
    log_q = torch.logsumexp(log_w + F.logsigmoid(-logits), -1)
    y = targets.future_success.to(log_p.dtype)
    valid = targets.future_success_valid.to(log_p.dtype)
    nll = -(y * log_p + (1 - y) * log_q) * valid
    return nll.sum() / valid.sum().clamp_min(1)


def vision_loss(
    output: ModelOutput,
    evidence: EvidenceBatch,
    targets: TrainingTargets,
    matches,
    cfg: ModelConfig,
) -> Tensor:
    """Segmentation, presence, RGB reconstruction and association, on camera samples only."""
    supervised = mask_supervised(output, evidence, targets)
    if not supervised.any():
        return output.presence_logits.sum() * 0
    b, t, _, _, p = output.slot_masks.shape
    grid = int(math.sqrt(p))
    frames = camera_frames(evidence)
    valid_pixels = _camera_pixels(evidence)
    pixel_weight = F.adaptive_avg_pool2d(valid_pixels.float().flatten(0, 1)[:, None], (grid, grid)).reshape(b, t, p)
    masked = targets.cameras.instance_masks.float() * valid_pixels[:, :, None]
    truth = F.adaptive_avg_pool2d(masked.flatten(0, 2)[:, None], (grid, grid)).reshape(b, t, -1, p)
    truth = truth / pixel_weight[:, :, None].clamp_min(1e-8)
    pred = output.slot_masks[:, :, :, 0].clamp_min(1e-8)
    desired = torch.zeros_like(pred)
    presence = torch.zeros_like(output.presence_logits)
    for i, (slots, objects) in enumerate(matches):
        if supervised[i]:
            desired[i, :, slots] = truth[i, :, objects]
            presence[i, :, slots] = targets.cameras.visibility[i, :, objects].float()
    desired[:, :, -1] = (1 - desired[:, :, :-1].sum(2)).clamp_min(0)
    # Instance masks describe a visible partition. Reject overlapping labels.
    if (desired.sum(2) > 1.001).any():
        raise ValueError("instance supervision must use non-overlapping visible masks")
    segmentation = (-(desired * pred.log()).sum(2) * pixel_weight).sum() / pixel_weight.sum().clamp_min(1)
    seen = frames[..., None].expand_as(presence)
    presence_loss = (
        F.binary_cross_entropy_with_logits(output.presence_logits, presence, reduction="none") * seen
    ).sum() / seen.sum().clamp_min(1)
    cameras = evidence.cameras
    valid_rgb = (cameras.pixel_valid & cameras.camera_valid[..., None, None] & evidence.frame_valid[..., None, None, None]).unsqueeze(3)
    reconstruction = ((output.reconstruction - cameras.images).square() * valid_rgb).sum() / (valid_rgb.sum() * 3).clamp_min(1)
    association_terms = []
    for i, (slots, objects) in enumerate(matches):
        if not supervised[i]:
            continue
        for time in range(1, t):
            if not frames[i, time] or not frames[i, time - 1]:
                continue
            visible = targets.cameras.visibility[i, time, objects].bool()
            if visible.any():
                previous_visible = targets.cameras.visibility[i, time - 1, objects].bool()
                labels = torch.where(previous_visible, slots, cfg.slots)
                association_terms.append(F.cross_entropy(output.association_logits[i, time, slots[visible]], labels[visible]))
    association = torch.stack(association_terms).mean() if association_terms else segmentation * 0
    return segmentation + presence_loss + reconstruction + association


def geometry_loss(
    belief: JointBelief,
    evidence: EvidenceBatch,
    targets: TrainingTargets,
    matches,
    cfg: ModelConfig,
) -> tuple[Tensor, int]:
    """Reprojection of predicted object positions onto labeled camera-0 image points."""
    cameras = targets.cameras
    frames = camera_frames(evidence)
    if cameras is None or cameras.image_points is None or frames is None:
        return belief.logits.sum() * 0, 0
    terms = []
    scale = scales(cfg, belief.mean.device)
    for b, (slots, objects) in enumerate(matches):
        latest = evidence.frame_valid[b].nonzero()[-1, 0]
        if not evidence.metric_valid[b] or not frames[b, latest]:
            continue
        ok = cameras.image_points_valid[b, objects]
        if not ok.any():
            continue
        calibration = evidence.cameras.calibration[b, latest, 0]
        intrinsic = calibration[:9].reshape(3, 3)
        base_to_camera = torch.linalg.inv(calibration[9:].reshape(4, 4))
        points = belief.mean[b, :, slots[ok], :3] * scale[slots[ok], :3]
        cam = points @ base_to_camera[:3, :3].T + base_to_camera[:3, 3]
        image = cam @ intrinsic.T
        projected = image[..., :2] / image[..., 2:].clamp_min(1e-5)
        # Auxiliary reprojection score in normalized image units, mode mixture preserved.
        error = ((projected - cameras.image_points[b, objects[ok]]) / cfg.image_size).square().sum((-1, -2))
        error = error + (cam[..., 2] <= 0).float().sum(-1) * 100
        terms.append(-mixture_log_prob(belief.logits[b], -error) / ok.sum())
    return (torch.stack(terms).mean(), len(terms)) if terms else (belief.logits.sum() * 0, 0)


def evidence_model_loss(output: ModelOutput, targets: TrainingTargets, matches, cfg: ModelConfig) -> Tensor:
    """Forward model of the reread (model.reread_forward_model): the evidence tokens the TRUE
    explicit state implies, scored against the detached actual tokens (mean square relative to
    the tokens' own mean square). Entities without labels keep zero poses; edges without a change
    label get the uniform timing distribution, as a hypothesis with no opinion."""
    if output.evidence_model is None:
        return output.final.logits.sum() * 0
    context, actions, times, valid = output.evidence_targets
    values, mask = aligned_pose_targets(targets, matches, cfg)
    poses = F.pad(values * mask, (0, 0, 0, 2))
    edge = output.edge_index
    b, edges = poses.shape[0], edge.shape[1]
    bins = cfg.time_bins + 2
    change = poses.new_full((b, edges, bins), 1.0 / bins)
    for i, (slots, objects) in enumerate(matches):
        mapping = dict(zip(slots.tolist(), objects.tolist()))
        for e, (left, right) in enumerate(edge.T.tolist()):
            if left in mapping and right in mapping and targets.change_valid[i, mapping[left], mapping[right]]:
                change[i, e] = F.one_hot(targets.change_times[i, mapping[left], mapping[right]], bins).to(change.dtype)
    parts = [poses[:, edge[0]], poses[:, edge[1]], change]
    if cfg.clearance_state:
        # The true clearance in the explicit-state chart; 0 (the prior centre) when unlabeled.
        low, high = cfg.clearance_prior_mm
        column = poses.new_zeros(b)
        if targets.clearance is not None and targets.clearance_valid is not None:
            column = torch.where(targets.clearance_valid, (targets.clearance - (low + high) / 2) / ((high - low) / 2), column)
        parts.append(column[:, None, None].expand(-1, edges, -1))
    explicit = torch.cat(parts, -1)[:, None]
    predicted = output.evidence_model(explicit, actions, times)[:, 0]
    support = valid[:, None].expand(-1, edges, -1).to(context.dtype)
    error = ((predicted - context).square().mean(-1) * support).sum() / support.sum().clamp_min(1)
    scale = (context.square().mean(-1) * support).sum() / support.sum().clamp_min(1)
    return error / scale.clamp_min(1e-6)


def clearance_nll(belief: JointBelief, targets: TrainingTargets) -> tuple[Tensor, Tensor]:
    """Mixture log score of the radial clearance (mm) on labeled samples (model.clearance_state)."""
    if belief.clearance_mean is None or targets.clearance is None or targets.clearance_valid is None:
        return belief.logits.sum() * 0, belief.logits.new_zeros(())
    valid = targets.clearance_valid
    component = normal_log_prob(belief.clearance_mean, belief.clearance_std, targets.clearance[:, None].to(belief.clearance_mean.dtype))
    nll = -mixture_log_prob(belief.logits, component)
    return (nll * valid).sum() / valid.sum().clamp_min(1), valid.sum()


class ResearchLoss(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg

    def forward(
        self,
        output: ModelOutput,
        evidence: EvidenceBatch,
        targets: TrainingTargets,
        appearance_target: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, float]]:
        cfg, weights = self.cfg.model, self.cfg.train
        matches = match_entities(output, evidence, targets, cfg)
        final_state, state_count = state_nll(output.final, targets, matches, cfg)
        first_state, _ = state_nll(output.first, targets, matches, cfg)
        final_change, change_count = change_loss(output.final, output.edge_index, targets, matches)
        first_change, _ = change_loss(output.first, output.edge_index, targets, matches)
        attributes, attribute_count = relation_attribute_loss(
            output.final, output.edge_index, targets, matches
        )
        first_attributes, _ = relation_attribute_loss(
            output.first, output.edge_index, targets, matches
        )
        prediction, prediction_count = prediction_nll(
            output.prediction, output.final, targets, appearance_target
        )
        first_prediction, _ = prediction_nll(
            output.first_prediction, output.first, targets, appearance_target
        )
        success_marginal = success_marginal_loss(output.prediction, targets, output.final.logits)
        first_success_marginal = success_marginal_loss(
            output.first_prediction, targets, output.first.logits
        )
        vision = vision_loss(output, evidence, targets, matches, cfg)
        evidence_model = evidence_model_loss(output, targets, matches, cfg)
        geometry, geometry_count = geometry_loss(output.final, evidence, targets, matches, cfg)
        hole_offset = final_state * 0
        if weights.hole_offset_weight:
            dims = torch.zeros(cfg.slots, 6, dtype=torch.bool, device=final_state.device)
            dims[1, :2] = True
            hole_offset, _ = state_nll(output.final, targets, matches, cfg, dims)
        hole_offset_first = final_state * 0
        if weights.hole_offset_first_weight:
            dims = torch.zeros(cfg.slots, 6, dtype=torch.bool, device=final_state.device)
            dims[1, :2] = True
            hole_offset_first, _ = state_nll(output.first, targets, matches, cfg, dims)
        clearance, clearance_count = clearance_nll(output.final, targets)
        first_clearance, _ = clearance_nll(output.first, targets)
        first_loss = first_state + first_change + first_attributes + first_prediction
        total = (
            weights.state_weight * (final_state + final_change + attributes)
            + weights.prediction_weight * prediction
            + weights.vision_weight * vision
            + weights.geometry_weight * geometry
            + weights.round1_weight * first_loss
            + weights.success_marginal_weight
            * (success_marginal + weights.round1_weight * first_success_marginal)
            + weights.forward_model_weight * evidence_model
            + weights.hole_offset_weight * hole_offset
        )
        # New terms (team 2026-12-12) are added only when switched on, so a default run sums the
        # same floating-point terms in the same order as before.
        if weights.hole_offset_first_weight:
            total = total + weights.round1_weight * weights.hole_offset_first_weight * hole_offset_first
        if cfg.clearance_state or cfg.clearance_readout_mm:
            total = total + weights.clearance_weight * (clearance + weights.round1_weight * first_clearance)
        per_candidate = None
        if weights.per_candidate_weight:
            per_candidate = per_candidate_nll(
                output.final, output.hypotheses, targets, matches, cfg, weights.per_candidate_temperature
            )
            total = total + weights.per_candidate_weight * per_candidate
        terms = {
            "loss": total,
            "state_nll": final_state,
            "change_nll": final_change,
            "prediction_nll": prediction,
            "vision": vision,
            "geometry": geometry,
            "round1": first_loss,
            "success_marginal": success_marginal,
            "round1_success_marginal": first_success_marginal,
            "evidence_model": evidence_model,
            "hole_offset_nll": hole_offset,
            "state_dimensions": state_count,
            "change_labels": change_count,
            "prediction_dimensions": prediction_count,
            "geometry_labels": geometry_count,
        }
        terms.update(
            {"relation_attributes": attributes, "relation_attribute_labels": attribute_count}
        )
        if weights.hole_offset_first_weight:
            terms["hole_offset_first_nll"] = hole_offset_first
        if per_candidate is not None:
            terms["per_candidate_nll"] = per_candidate
        if cfg.clearance_state or cfg.clearance_readout_mm:
            terms.update({"clearance_nll": clearance, "round1_clearance_nll": first_clearance, "clearance_labels": clearance_count})
        return total, {
            name: float(value.detach()) if isinstance(value, Tensor) else float(value)
            for name, value in terms.items()
        }
