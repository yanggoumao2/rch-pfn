"""Shared two-pass relation inference over object slots, robot anchors and recorder channels.

The context/query split prevents queries from writing answers into evidence. Modes remain
separate through conditioning and the second shared graph decoder. Camera input is optional:
without it the object slots are a learned prior and the belief rests on proprioception,
commands and (policy permitting) recorder channels.
"""

from __future__ import annotations

import math
from dataclasses import replace

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .config import ModelConfig
from .normalization import InputNormalizer
from .recorder_encoder import RecorderEncoder
from .schema import CameraEvidence, EvidenceBatch, JointBelief, ModelOutput


def mlp(in_dim: int, hidden: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, out_dim))


def encoder(dim: int, heads: int, layers: int, multiplier: int, dropout: float, eps: float = 1e-5):
    layer = nn.TransformerEncoderLayer(
        dim, heads, dim * multiplier, dropout, activation="gelu", layer_norm_eps=eps,
        batch_first=True, norm_first=True,
    )
    return nn.TransformerEncoder(layer, layers, nn.LayerNorm(dim, eps=eps), enable_nested_tensor=False)


def time_features(times: Tensor) -> Tensor:
    return torch.stack([times, times.sin(), times.cos(), torch.log1p(times.abs())], -1)


class ImageEncoder(nn.Module):
    """Frame-local ViT producing patch tokens; the appearance teacher is an EMA copy of it."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        v = cfg.vision_dim
        pretrained = bool(cfg.vision_backbone)
        self.patch = nn.Conv2d(3, v, cfg.patch_size, stride=cfg.patch_size)
        self.positions = nn.Parameter(torch.randn(1, (cfg.image_size // cfg.patch_size) ** 2, v) * 0.02)
        self.vision = encoder(
            v, cfg.vision_heads, cfg.vision_layers, cfg.ff_multiplier,
            0.0 if pretrained else cfg.dropout, 1e-6 if pretrained else 1e-5,
        )
        # Random-init ViT: a learned null token keeps attention finite. Pretrained ViT: the class
        # token (with its position) takes that role, so the token set matches the original model.
        self.null_patch = nn.Parameter(torch.zeros(1, 1, v))
        if pretrained:
            self.register_buffer("pixel_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            self.register_buffer("pixel_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.to_dim = nn.Linear(v, cfg.dim)
        if cfg.vision_freeze:
            for parameter in self.backbone_parameters():
                parameter.requires_grad_(False)

    def backbone_parameters(self) -> list[nn.Parameter]:
        """Parameters that a pretrained vision_backbone checkpoint provides."""
        return [self.positions, self.null_patch, *self.patch.parameters(), *self.vision.parameters()]

    def backbone_tokens(self, images: Tensor, valid_pixels: Tensor) -> tuple[Tensor, Tensor]:
        """ViT patch tokens [N,P,vision_dim] for RGB [N,3,H,W] in [0,1] and pixel masks [N,H,W]."""
        cfg = self.cfg
        h, w = images.shape[-2:]
        if cfg.vision_backbone:
            images = (images - self.pixel_mean) / self.pixel_std
        patches = self.patch(images * valid_pixels[:, None]).flatten(2).transpose(1, 2)
        mask = F.avg_pool2d(valid_pixels.float().reshape(-1, 1, h, w), cfg.patch_size).flatten(1) > 0
        augmented = torch.cat([patches + self.positions, self.null_patch.expand(patches.shape[0], -1, -1)], 1)
        augmented_mask = torch.cat([mask, torch.ones_like(mask[:, :1])], 1)
        return self.vision(augmented, src_key_padding_mask=~augmented_mask)[:, :-1], mask

    def forward(self, images: Tensor, pixel_valid: Tensor, camera_valid: Tensor) -> tuple[Tensor, Tensor]:
        """[B,T,C,3,H,W] -> tokens [B,T,C,P,D] and token validity [B,T,C,P]."""
        b, t, c, _, h, w = images.shape
        valid_pixels = pixel_valid & camera_valid[..., None, None]
        tokens, mask = self.backbone_tokens(images.reshape(-1, 3, h, w), valid_pixels.reshape(-1, h, w))
        return self.to_dim(tokens).reshape(b, t, c, -1, self.cfg.dim), mask.reshape(b, t, c, -1)


@torch.no_grad()
def appearance_embedding(images: ImageEncoder, future_image: Tensor, future_valid: Tensor) -> Tensor:
    """Mean patch token of the next frame [B,D]; the prediction head's appearance target."""
    b, c, _, h, w = future_image.shape
    tokens, valid = images(
        future_image[:, None],
        torch.ones(b, 1, c, h, w, dtype=torch.bool, device=future_image.device),
        future_valid[:, None],
    )
    return (tokens * valid[..., None]).sum((1, 2, 3)) / valid.sum((1, 2, 3)).clamp_min(1)[:, None]


class SlotEncoder(nn.Module):
    """Object slots: causal recurrent soft slots over image tokens, or the learned prior.

    Frames (or whole samples) without camera pixels keep the previous slot state, starting
    from the prior, so a camera-free sample is represented identically in any batch.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        d, s = cfg.dim, cfg.slots
        self.initial = nn.Parameter(torch.randn(1, s, d) * 0.02)
        self.background = nn.Parameter(torch.zeros(1, 1, d))
        self.presence = nn.Linear(d, 1)
        self.association_q = nn.Linear(d, d)
        self.association_k = nn.Linear(d, d)
        self.unmatched = nn.Linear(d, 1)
        self.images = ImageEncoder(cfg) if cfg.vision else None
        if cfg.vision:
            self.camera_embedding = nn.Embedding(cfg.max_cameras, d)
            self.calibration = mlp(25, d, d)
            self.cross = nn.MultiheadAttention(d, cfg.heads, cfg.dropout, batch_first=True)
            self.norm = nn.LayerNorm(d)
            self.update = nn.GRUCell(d, d)
            self.refine = mlp(d, d * 2, d)
            self.mask_q = nn.Linear(d, d)
            self.mask_k = nn.Linear(d, d)
            self.pixel_decoder = mlp(d, d * 2, 3 * cfg.patch_size**2)

    def _association(self, current: Tensor, previous: Tensor) -> Tensor:
        logits = self.association_q(current) @ self.association_k(previous).transpose(-1, -2)
        return torch.cat([logits / math.sqrt(self.cfg.dim), self.unmatched(current)], -1)

    def forward(self, evidence: EvidenceBatch) -> dict[str, Tensor | None]:
        b, t = evidence.frame_valid.shape
        cameras = evidence.cameras
        if cameras is None or not cameras.visible(evidence.frame_valid).any():
            prior = self.initial.expand(b * t, -1, -1)
            return {
                "slots": self.initial[:, None].expand(b, t, -1, -1),
                "presence": self.presence(prior).squeeze(-1).reshape(b, t, -1),
                "association": self._association(prior, prior).reshape(b, t, self.cfg.slots, -1),
                "background": self.background.expand(b, t, -1),
                "masks": None,
                "reconstruction": None,
            }
        return self._track(evidence, cameras)

    def _track(self, evidence: EvidenceBatch, cameras: CameraEvidence) -> dict[str, Tensor]:
        cfg, d = self.cfg, self.cfg.dim
        frame_cameras = cameras.camera_valid & evidence.frame_valid[..., None]
        patches, patch_valid = self.images(cameras.images, cameras.pixel_valid, frame_cameras)
        b, t, c, p, _ = patches.shape
        cam = self.camera_embedding(torch.arange(c, device=patches.device))
        patches = patches + cam[None, None, :, None] + self.calibration(cameras.calibration)[..., None, :]
        previous = self.initial.expand(b, -1, -1)
        outputs: dict[str, list[Tensor]] = {name: [] for name in ("slots", "masks", "presence", "association", "reconstruction", "background")}
        for index in range(t):
            context = patches[:, index].reshape(b, c * p, d)
            valid = patch_valid[:, index].reshape(b, c * p)
            # The background entry keeps attention finite when a camera is missing.
            context_null = torch.cat([context, self.background.expand(b, -1, -1)], 1)
            valid_null = torch.cat([valid, valid.new_ones(b, 1)], 1)
            current = previous
            for _ in range(cfg.slot_iterations):
                read = self.cross(self.norm(current), context_null, context_null, key_padding_mask=~valid_null, need_weights=False)[0]
                current = self.update(read.reshape(-1, d), current.reshape(-1, d)).reshape(b, -1, d)
                current = current + self.refine(self.norm(current))
            association = self._association(current, previous)
            # Recurrent slots carry identity; the unmatched column can suppress it.
            current = current + association.softmax(-1)[..., :-1] @ previous
            frame_ok = evidence.frame_valid[:, index] & valid.any(-1)
            current = torch.where(frame_ok[:, None, None], current, previous)
            # A frame without pixels keeps the previous state; report that state's association.
            association = torch.where(frame_ok[:, None, None], association, self._association(previous, previous))
            all_slots = torch.cat([current, self.background.expand(b, -1, -1)], 1)
            weights = (self.mask_q(all_slots) @ self.mask_k(context).transpose(-1, -2) / math.sqrt(d)).softmax(1)
            rgb = F.fold(
                self.pixel_decoder(weights.transpose(1, 2) @ all_slots).reshape(b * c, p, -1).transpose(1, 2),
                (cfg.image_size, cfg.image_size), cfg.patch_size, stride=cfg.patch_size,
            ).sigmoid().reshape(b, c, 3, cfg.image_size, cfg.image_size)
            bg_weight = weights[:, -1] * valid
            observed = (context * bg_weight[..., None]).sum(1) / bg_weight.sum(1).clamp_min(1)[:, None]
            background = torch.where(bg_weight.sum(1, keepdim=True) > 0, observed, self.background[:, 0])
            outputs["slots"].append(current)
            outputs["masks"].append(weights.reshape(b, cfg.slots + 1, c, p))
            outputs["presence"].append(self.presence(current).squeeze(-1))
            outputs["association"].append(association)
            outputs["reconstruction"].append(rgb)
            outputs["background"].append(background)
            previous = current
        return {name: torch.stack(values, 1) for name, values in outputs.items()}


class ContextBlock(nn.Module):
    """Pre-normalized context self-attention and read-only query cross-attention."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d = cfg.dim
        self.heads = cfg.heads
        self.attention = nn.MultiheadAttention(d, cfg.heads, cfg.dropout, batch_first=True)
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ffn = mlp(d, d * cfg.ff_multiplier, d)

    def context(self, x: Tensor, valid: Tensor) -> Tensor:
        n = self.norm1(x)
        x = x + self.attention(n, n, n, key_padding_mask=~valid, need_weights=False)[0]
        return x + self.ffn(self.norm2(x))

    def query(self, q: Tensor, context: Tensor, valid: Tensor, bias: Tensor | None) -> Tensor:
        n = self.norm1(context)
        mask = torch.zeros(q.shape[0], q.shape[1], context.shape[1], device=q.device, dtype=q.dtype)
        mask = mask.masked_fill(~valid[:, None], float("-inf"))
        if bias is not None:
            mask = mask + bias
        mask = mask.repeat_interleave(self.heads, 0)
        q = q + self.attention(self.norm1(q), n, n, attn_mask=mask, need_weights=False)[0]
        return q + self.ffn(self.norm2(q))


class SharedContextCore(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.blocks = nn.ModuleList([ContextBlock(cfg) for _ in range(cfg.core_layers)])
        self.norm = nn.LayerNorm(cfg.dim)

    def forward(self, context: Tensor, valid: Tensor, query: Tensor, bias: Tensor | None = None) -> Tensor:
        for block in self.blocks:
            # Queries cannot alter evidence, including on the next layer.
            query = block.query(query, context, valid, bias)
            context = block.context(context, valid)
        return self.norm(query)


class SceneDecoder(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.graph = encoder(cfg.dim, cfg.heads, cfg.graph_layers, cfg.ff_multiplier, cfg.dropout)
        self.modes = nn.Parameter(torch.randn(cfg.modes, cfg.dim) * 0.02)
        self.pose = nn.Linear(cfg.dim, 6)
        self.variance = nn.Linear(cfg.dim, 6)
        self.factor = nn.Linear(cfg.dim, 6 * cfg.covariance_rank)
        self.score = nn.Linear(cfg.dim, 1)
        self.relations = mlp(cfg.dim * 2, cfg.dim, cfg.dim)
        self.change = nn.Linear(cfg.dim, cfg.time_bins + 2)
        self.relevance = nn.Linear(cfg.dim, 1)
        self.contact = nn.Linear(cfg.dim, 3)
        if cfg.clearance_state or cfg.clearance_readout_mm:
            # Radial clearance of the hole (mm), a hidden scalar of the explicit state (Q-1), or a
            # supervised readout only (model.clearance_readout_mm).
            self.clearance = nn.Linear(cfg.dim, 2)

    def forward(self, edge_features: Tensor, latest_nodes: Tensor, background: Tensor, edge_index: Tensor,
                mode: Tensor | None = None) -> JointBelief:
        # edge_features [B,K,E,D]; both passes call exactly this same decoder. ``mode`` [B,K,1,D]
        # replaces the learned mode tokens (exchangeable candidates, model.hypothesis_source=draws).
        b, k, _, d = edge_features.shape
        n, s, cfg = latest_nodes.shape[1], self.cfg.slots, self.cfg
        nodes = latest_nodes[:, None].expand(-1, k, -1, -1).clone()
        aggregate = torch.zeros_like(nodes)
        aggregate.index_add_(2, edge_index[0], edge_features)
        aggregate.index_add_(2, edge_index[1], edge_features)
        nodes = nodes + aggregate / (2 * (n - 1))
        if mode is None:
            mode = self.modes[None, :k, None].expand(b, -1, -1, -1)
        bg = background[:, None, None].expand(-1, k, -1, -1)
        decoded = self.graph(torch.cat([nodes, mode, bg], 2).reshape(b * k, n + 2, d)).reshape(b, k, n + 2, d)
        nodes = decoded[:, :, :n]
        diagonal = (F.softplus(self.variance(nodes[:, :, :s])) + cfg.min_std).square().flatten(-2)
        factor = self.factor(nodes[:, :, :s]).reshape(b, k, s * 6, cfg.covariance_rank) / math.sqrt(cfg.covariance_rank)
        relation = self.relations(torch.cat([nodes[:, :, edge_index[0]], nodes[:, :, edge_index[1]]], -1))
        clearance_mean = clearance_std = None
        if cfg.clearance_state or cfg.clearance_readout_mm:
            centre, half = clearance_chart(cfg)
            raw = self.clearance(decoded[:, :, n])
            clearance_mean = centre + half * raw[..., 0]
            clearance_std = half * F.softplus(raw[..., 1]) + 0.01
        return JointBelief(
            self.score(decoded[:, :, n]).squeeze(-1),
            self.pose(nodes[:, :, :s]),
            diagonal,
            factor,
            nodes,
            self.change(relation),
            self.relevance(relation).squeeze(-1),
            self.contact(relation),
            clearance_mean,
            clearance_std,
        )


class HistoryConditioner(nn.Module):
    """Mode-specific reconstruction/temporal consistency, never a fresh observation."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d = cfg.dim
        self.cfg = cfg
        self.expected = mlp(d * 2 + cfg.action_dim + 4, d, d)
        self.condition = mlp(d * 3 + 4, d, d + 1)
        if cfg.reread_forward_model:
            # Evidence implied by an explicit state (two node poses + change timing per edge).
            self.observe = mlp(12 + cfg.time_bins + 2 + int(cfg.clearance_state) + cfg.action_dim + 4, d, d)
        if cfg.reread_values:
            # Change A: the reread's values are the history as seen under each hypothesis, the
            # tokens plus a map of [residual, expected]. Zero start: the first step reads the
            # plain history, so the values channel opens only as far as training pays for it.
            self.values = nn.Linear(d * 2, d)
            nn.init.zeros_(self.values.weight)
            nn.init.zeros_(self.values.bias)

    def predict_evidence(self, explicit: Tensor, actions: Tensor, times: Tensor) -> Tensor:
        """[B,K,E,X] explicit states, [B,L,A] segment actions, [B,L] times -> [B,K,E,L,D]."""
        b, k, e, _ = explicit.shape
        length = actions.shape[1]
        state = explicit[..., None, :].expand(-1, -1, -1, length, -1)
        tf = time_features(times)[:, None, None].expand(-1, k, e, -1, -1)
        act = actions[:, None, None].expand(-1, k, e, -1, -1)
        return self.observe(torch.cat([state, act, tf], -1))

    def forward(self, hypothesis: Tensor, context: Tensor, actions: Tensor, times: Tensor, valid: Tensor,
                explicit: Tensor | None = None):
        # [B,K,E,2D] hypothesis; [B,E,L,D] original evidence tokens; [B,K,E,X] explicit state.
        b, k, e, _ = hypothesis.shape
        length, d = context.shape[-2:]
        hyp = hypothesis[..., None, :].expand(-1, -1, -1, length, -1)
        tf = time_features(times)[:, None, None].expand(-1, k, e, -1, -1)
        act = actions[:, None, None].expand(-1, k, e, -1, -1)
        if self.cfg.reread_forward_model:
            expected = self.predict_evidence(explicit, actions, times)
        else:
            expected = self.expected(torch.cat([hyp, act, tf], -1))
        residual = context[:, None] - expected
        conditioned = self.condition(torch.cat([hyp, residual, tf], -1))
        support = valid[:, None, None, :, None]
        delta = (conditioned[..., :d] * support).sum(-2) / support.sum(-2).clamp_min(1)
        bias = (self.cfg.bias_bound * conditioned[..., -1].tanh()).masked_fill(~valid[:, None, None], 0)
        error = residual.square().mean(-1).masked_fill(~valid[:, None, None], 0)
        tokens = None
        if self.cfg.reread_values:
            tokens = context[:, None] + self.values(torch.cat([residual, expected], -1))  # [B,K,E,L,D]
        return delta, bias, error, tokens


def _van_der_corput(count: int, device) -> Tensor:
    """Base-2 radical inverse 0, 1/2, 1/4, 3/4, ...: a nested low-discrepancy grid on [0, 1)."""
    values = []
    for index in range(count):
        value, denominator = 0.0, 1.0
        while index:
            denominator *= 2
            value += (index % 2) / denominator
            index //= 2
        values.append(value)
    return torch.tensor(values, device=device)


def clearance_chart(cfg: ModelConfig) -> tuple[float, float]:
    """Centre and half width (mm) of the written-down clearance prior; the explicit state carries
    (clearance - centre) / half width. A readout-only model uses the training range instead."""
    low, high = cfg.clearance_prior_mm if cfg.clearance_state else cfg.clearance_readout_mm
    return (low + high) / 2, (high - low) / 2


@torch.no_grad()
def draw_hypotheses(
    belief: JointBelief, count: int, training: bool, seed: int = 0,
    prior_mm: tuple[float, float] | None = None, prior_every: int = 0,
) -> tuple[Tensor, Tensor, Tensor | None]:
    """Candidate states along the first-pass belief (model.hypothesis_source=draws).

    Returns parent components [B,K], poses [B,K,S,6] (normalized chart) and, when the belief has a
    clearance head, clearances [B,K] (mm); all detached, so the second pass cannot narrow the
    first-pass belief to make its own job easier: the spread of the candidates is the first pass's
    own uncertainty. Candidate 0 is a component mean; candidates 2j-1 and 2j are an antithetic pair
    (mean +- the same correlated draw, clearance included) of one component, so every set is
    centred. Components are chosen by inverse CDF of a van der Corput grid. With ``prior_every``
    n > 0, candidates n, 2n, ... take their clearance from the written-down prior range instead
    (nested grid over it): the candidates then cover clearances the training data never showed
    (reviewer C-9 / Q-1). At evaluation the noise and grid offset are fixed by ``seed`` (seed 0:
    streams 1729, 1730, 1731, offset 0.5), so a set of K candidates is a prefix of any larger set
    and a scene never depends on its batch.
    """
    b, m, s, _ = belief.mean.shape
    device, dims, rank = belief.mean.device, s * 6, belief.factor.shape[-1]
    groups = count // 2 + 1  # candidate 0, then pairs
    if training:
        offset = torch.rand(b, 1, device=device)
        diag_noise = torch.randn(b, groups, dims, device=device)
        shared_noise = torch.randn(b, groups, rank, device=device)
        clearance_noise = torch.randn(b, groups, device=device)
    else:
        offset = torch.full((b, 1), (0.5 + 0.6180339887 * seed) % 1.0, device=device)
        # One row per call from one stream: the draws of a smaller K are a prefix of a larger K's.
        generators = [torch.Generator(device=device).manual_seed(1729 + 3 * seed + i) for i in range(3)]
        diag_noise = torch.stack([torch.randn(dims, device=device, generator=generators[0]) for _ in range(groups)])
        shared_noise = torch.stack([torch.randn(rank, device=device, generator=generators[1]) for _ in range(groups)])
        clearance_noise = torch.stack([torch.randn((), device=device, generator=generators[2]) for _ in range(groups)])
        diag_noise, shared_noise = diag_noise.expand(b, -1, -1), shared_noise.expand(b, -1, -1)
        clearance_noise = clearance_noise.expand(b, -1)
    cdf = belief.weights.float().cumsum(-1)
    # Inverse CDF on the open interval, so a grid point at exactly 0 cannot pick a weightless mode.
    grid = ((_van_der_corput(groups, device)[None] + offset) % 1.0).to(cdf.dtype) * (1 - 2e-4) + 1e-4
    group_parent = torch.searchsorted(cdf.contiguous(), grid.contiguous()).clamp_max(m - 1)
    # Candidate k belongs to group ceil(k/2); its sign is + for odd k, - for even k > 0, 0 for k = 0.
    index = torch.arange(count, device=device)
    group = (index + 1) // 2
    sign = torch.where(index == 0, 0.0, torch.where(index % 2 == 1, 1.0, -1.0)).to(belief.mean.dtype)
    parent = group_parent[:, group]
    rows = torch.arange(b, device=device)[:, None]
    mean = belief.mean.flatten(-2)[rows, parent]
    std = belief.diagonal[rows, parent].sqrt()
    factor = belief.factor[rows, parent]
    noise = std * diag_noise[:, group] + (factor @ shared_noise[:, group, :, None]).squeeze(-1)
    poses = mean + sign[None, :, None] * noise
    clearance = None
    if belief.clearance_mean is not None:
        clearance = belief.clearance_mean[rows, parent] + sign * belief.clearance_std[rows, parent] * clearance_noise[:, group]
        if prior_every and prior_mm is not None:
            prior = (index >= prior_every) & (index % prior_every == 0)
            if prior.any():
                low, high = prior_mm
                ordinal = index[prior] // prior_every - 1
                # Nested grid 1/2, 1/4, 3/4, 1/8, ... of the range: never an endpoint, never aligned
                # to a family value, and the prior values of a smaller K are a prefix of a larger K's.
                values = low + (high - low) * _van_der_corput(int(ordinal.max()) + 2, device)[ordinal + 1]
                clearance = clearance.clone()
                clearance[:, prior] = values.to(clearance.dtype)
    return parent, poses.reshape(b, count, s, 6), clearance


def ab_segment_weights(evidence: EvidenceBatch, length: int) -> Tensor:
    """[B,2,length] fraction of each pooled segment's valid frames that belong to hole A and to hole
    B of a rotor episode (transfer to A, A's touches, transfer to B, B's touches, transfer to C):
    frames from the first transfer up to the second are A's, from the second up to the third B's.
    Zeros without recorder phases. The last segment (the null-evidence token) is never A or B."""
    from .data.labutopia import _PHASE_IDS  # deferred: the data package imports the model config

    b = evidence.frame_valid.shape[0]
    weights = evidence.frame_valid.new_zeros(b, 2, length, dtype=torch.float32)
    recorder = evidence.recorder
    if recorder is None or recorder.phase_ids is None:
        return weights
    transfer = (recorder.phase_ids == _PHASE_IDS["transfer"]) & recorder.phase_valid & evidence.frame_valid
    start = transfer & ~F.pad(transfer[:, :-1], (1, 0), value=False)
    hole = start.long().cumsum(1)  # 1 = A (from the first transfer on), 2 = B, 3 = C
    segments = evidence.segment_ids.clamp(0, length - 2)
    counts = torch.zeros(b, length, device=weights.device).scatter_add_(1, segments, evidence.frame_valid.float())
    for index, value in enumerate((1, 2)):
        member = ((hole == value) & evidence.frame_valid).float()
        weights[:, index] = torch.zeros(b, length, device=weights.device).scatter_add_(1, segments, member)
    return weights / counts[:, None].clamp_min(1)


def residual_summary(residual: Tensor, context: Tensor, valid: Tensor, ab: Tensor) -> Tensor:
    """[B,K,4] per candidate: residual mean square and mean (relative to the evidence tokens' own
    scale), averaged over edges and over hole A's and hole B's segments ([B,K,E,L,D] residual)."""
    scale = ((context.detach().square().mean(-1) * valid[:, None]).sum((-1, -2))
             / (valid.sum(-1) * context.shape[1]).clamp_min(1)).clamp_min(1e-6)  # [B], as change B's fit
    square = residual.square().mean(-1).mean(2) / scale[:, None, None]  # [B,K,L]
    mean = residual.mean(-1).mean(2) / scale.sqrt()[:, None, None]
    w = ab * valid[:, None].float()
    w = w / w.sum(-1, keepdim=True).clamp_min(1e-6)  # [B,2,L]
    return torch.cat([square @ w.transpose(1, 2), mean @ w.transpose(1, 2)], -1)  # [B,K,4]


def _keep_modes(belief: JointBelief, count: int) -> JointBelief:
    """The first ``count`` modes of a belief (weights renormalized by the softmax)."""
    return JointBelief(*(None if value is None else value[:, :count] for value in vars(belief).values()))


class ActionPredictor(nn.Module):
    """Conditional output densities read the same joint belief; no future action in state."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.action = mlp(cfg.action_dim, cfg.dim, cfg.dim)
        self.pose = nn.Linear(6, cfg.dim)
        self.blocks = nn.ModuleList(
            [nn.MultiheadAttention(cfg.dim, cfg.heads, cfg.dropout, batch_first=True) for _ in range(cfg.prediction_layers)]
        )
        self.norm = nn.LayerNorm(cfg.dim)
        # Appearance outputs exist only when there is an image encoder to supply their target.
        self.appearance = cfg.vision
        width = cfg.robot_dim * 2 + (cfg.dim * 2 if cfg.vision else 0) + 1
        self.head = mlp(cfg.dim, cfg.dim * 2, width)

    def _noise(self, b: int, k: int, m: int, device) -> tuple[Tensor, Tensor]:
        """Training: fresh draws. Evaluation: the same fixed quadrature for every scene, so a
        scene's prediction never depends on which other scenes share its batch."""
        shapes = ((k, m, self.cfg.covariance_rank, 1), (k, m, self.cfg.slots * 6))
        if self.training:
            return tuple(torch.randn(b, *shape, device=device) for shape in shapes)
        generator = torch.Generator(device=device).manual_seed(1729)
        scene = [torch.randn(*shape, device=device, generator=generator) for shape in shapes]
        return tuple(value.expand(b, *value.shape) for value in scene)

    def forward(self, belief: JointBelief, action: Tensor) -> dict[str, Tensor]:
        b, k, n, d = belief.node_features.shape
        cfg = self.cfg
        # Joint samples preserve low-rank dependence. A fixed quadrature seed at evaluation
        # makes reports reproducible without replacing uncertain states by their means.
        m = cfg.predictive_samples
        shared, eps = self._noise(b, k, m, action.device)
        sample = (
            belief.mean.flatten(-2)[:, :, None]
            + belief.diagonal.sqrt()[:, :, None] * eps
            + (belief.factor[:, :, None] @ shared).squeeze(-1)
        )
        poses = sample.reshape(b, k * m, cfg.slots, 6)
        pose_features = F.pad(self.pose(poses), (0, 0, 0, n - cfg.slots))
        repeated_nodes = belief.node_features[:, :, None].expand(-1, -1, m, -1, -1).reshape(b, k * m, n, d)
        context = (repeated_nodes + pose_features).reshape(b * k * m, n, d)
        q = self.action(action)[:, None, None].expand(-1, k * m, -1, -1).reshape(b * k * m, 1, d)
        for attention in self.blocks:
            q = q + attention(self.norm(q), context, context, need_weights=False)[0]
        values = self.head(self.norm(q[:, 0])).reshape(b, k * m, -1)
        r = cfg.robot_dim
        result = {
            "mixture_logits": belief.logits[..., None].expand(-1, -1, m).reshape(b, k * m) - math.log(m),
            "response_mean": values[..., :r],
            "response_std": F.softplus(values[..., r : 2 * r]) + cfg.min_std,
            "success_logits": values[..., -1],
        }
        if self.appearance:
            result["appearance_mean"] = values[..., 2 * r : 2 * r + d]
            result["appearance_std"] = F.softplus(values[..., 2 * r + d : 2 * r + 2 * d]) + cfg.min_std
        return result


class RCHPFN(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        d = cfg.dim
        self.slot_encoder = SlotEncoder(cfg)
        self.anchor = mlp(16, d, d)
        residual = cfg.action_dim if cfg.tracking_residual else 0
        self.robot = mlp(cfg.robot_dim + cfg.action_dim + residual + 2 * cfg.outcome_dim + 4, d, d)
        self.task = mlp(cfg.task_dim, d, d)
        self.relation = mlp(d * 2, d, d)
        self.relation_quality = mlp(6, d, d)
        self.relation_blocks = nn.ModuleList([mlp(d, d * 2, d) for _ in range(cfg.relation_layers)])
        self.relation_norm = nn.LayerNorm(d)
        self.query = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.null_evidence = nn.Parameter(torch.zeros(1, 1, d))
        self.core = SharedContextCore(cfg)
        self.graph = SceneDecoder(cfg)
        self.conditioner = HistoryConditioner(cfg)
        self.hypothesis_state = mlp(12 + cfg.time_bins + 3 + int(cfg.clearance_state), d, d * 2)
        if cfg.reread_forward_model:
            # How strongly evidence fit moves the mode weights; softplus(-2) = 0.13 at start.
            self.fit_scale = nn.Parameter(torch.tensor(-2.0))
        self.predictor = ActionPredictor(cfg)
        if cfg.recorder_enabled:
            self.recorder = RecorderEncoder(cfg)
            self.recorder_attention = nn.MultiheadAttention(d, cfg.heads, cfg.dropout, batch_first=True)
            self.recorder_null = nn.Parameter(torch.zeros(1, 1, d))
        self.normalizer = InputNormalizer(cfg) if cfg.input_normalization else None
        n = cfg.slots + 2
        edge = torch.ones(n, n, dtype=torch.bool).fill_diagonal_(False).nonzero().T
        self.register_buffer("edge_index", edge, persistent=False)
        # New parameters are created last and only when switched on, so a default configuration
        # initializes, and loads, exactly as before.
        if cfg.second_pass == "recurrent":
            # Control (same reads, near-same parameters): the conditioner sees learned constants
            # in place of first-pass hypotheses; the second read continues from the first read.
            self.blind_hypothesis = nn.Parameter(torch.randn(1, cfg.modes, 1, d * 2) * 0.02)
        if cfg.hypothesis_source == "draws":
            # One token for every candidate: candidates are exchangeable, so K can change at test time.
            self.candidate_mode = nn.Parameter(torch.randn(1, 1, 1, d) * 0.02)
        if cfg.second_pass == "shared_read":
            # Control O4b: one hypothesis-free reread shared by all candidates, then a scorer of
            # [shared read, candidate] pairs; candidates are kept as drawn.
            self.shared_scorer = mlp(d * 3, d, 1)
        if cfg.second_pass == "late_fusion":
            # Change A's values map (conditioner.values) is Linear(2d, d); this one also takes the
            # 4-number residual summary, so the control has 4*d more parameters than M.
            self.late_fuse = nn.Linear(d * 2 + 4, d)

    def _pool_segments(self, features: Tensor, evidence: EvidenceBatch) -> tuple:
        length = int(evidence.segment_ids[evidence.frame_valid].max()) + 1
        weights = F.one_hot(evidence.segment_ids.clamp(0, length - 1), length).to(features.dtype)
        weights = weights * evidence.frame_valid[..., None]
        counts = weights.sum(1)
        weights = weights / counts[:, None].clamp_min(1)
        context = torch.einsum("btl,bted->beld", weights, features)
        actions = torch.einsum("btl,bta->bla", weights, evidence.actions)
        times = torch.einsum("btl,bt->bl", weights, evidence.timestamps - evidence.query_time[:, None])
        return context, actions, times, counts > 0

    def _read(self, context: Tensor, valid: Tensor, queries: Tensor, bias: Tensor | None = None) -> Tensor:
        b, e, length, d = context.shape
        k = queries.shape[1]
        chunks = []
        for start in range(0, e, self.cfg.edge_chunk_size):
            end = min(e, start + self.cfg.edge_chunk_size)
            count = end - start
            ctx = context[:, start:end].reshape(b * count, length, d)
            ok = valid[:, None].expand(-1, count, -1).reshape(b * count, length)
            q = queries[:, :, start:end].permute(0, 2, 1, 3).reshape(b * count, k, d)
            local_bias = None if bias is None else bias[:, :, start:end].permute(0, 2, 1, 3).reshape(b * count, k, length)
            chunks.append(self.core(ctx, ok, q, local_bias).reshape(b, count, k, d).permute(0, 2, 1, 3))
        return torch.cat(chunks, 2)

    def _explicit_state(self, poses: Tensor, change: Tensor, clearance: Tensor | None, weights: Tensor) -> Tensor:
        """[B,K,E,X] per-edge explicit state: both node poses (anchors zero), change timing, the
        normalized clearance (model.clearance_state) and, last, the hypothesis weight."""
        edge, edges = self.edge_index, self.edge_index.shape[1]
        pose_chart = F.pad(poses, (0, 0, 0, 2))
        parts = [pose_chart[:, :, edge[0]], pose_chart[:, :, edge[1]], change]
        if self.cfg.clearance_state:
            centre, half = clearance_chart(self.cfg)
            parts.append(((clearance - centre) / half)[:, :, None, None].expand(-1, -1, edges, -1))
        parts.append(weights[:, :, None, None].expand(-1, -1, edges, -1))
        return torch.cat(parts, -1)

    def _read_each(self, tokens: Tensor, valid: Tensor, queries: Tensor, bias: Tensor) -> Tensor:
        """One read per hypothesis of its own history tokens [B,K,E,L,D] (model.reread_values)."""
        b, k, e, length, d = tokens.shape
        queries = queries.expand(b, k, -1, -1)
        read = self._read(
            tokens.reshape(b * k, e, length, d), valid.repeat_interleave(k, 0),
            queries.reshape(b * k, 1, e, d), bias.reshape(b * k, 1, e, length),
        )
        return read.reshape(b, k, e, d)

    def _read_recorder(self, relation: Tensor, tokens: Tensor, valid: Tensor) -> Tensor:
        """Every relation attends to the frame's recorder tokens (plus a null token)."""
        b, t, e, d = relation.shape
        tokens = torch.cat([tokens, self.recorder_null[:, :, None].expand(b, t, -1, -1)], -2)
        valid = torch.cat([valid, valid.new_ones(b, t, 1)], -1)
        memory = tokens.reshape(b * t, -1, d)
        read = self.recorder_attention(
            relation.reshape(b * t, e, d), memory, memory, key_padding_mask=~valid.reshape(b * t, -1), need_weights=False
        )[0]
        return read.reshape(b, t, e, d)

    def forward(self, evidence: EvidenceBatch, future_actions: Tensor | None = None,
                candidates: int | None = None, candidate_seed: int = 0) -> ModelOutput:
        """``candidates`` overrides the number of second-pass hypotheses and ``candidate_seed`` picks
        another fixed evaluation draw (hypothesis_source=draws; seed 0 is the default draw)."""
        if not isinstance(evidence, EvidenceBatch):
            raise TypeError("model requires EvidenceBatch, never a dictionary containing GT")
        evidence.validate(self.cfg)
        # The residual is taken from the raw channels, then standardized on its own scale.
        residual = self.normalizer.residual(evidence) if self.cfg.tracking_residual else None
        if self.normalizer is not None:
            evidence = self.normalizer(evidence)
            if future_actions is not None:
                future_actions = self.normalizer.scale("actions", future_actions)
        cfg, edge = self.cfg, self.edge_index
        visual = self.slot_encoder(evidence)
        nodes = torch.cat([visual["slots"], self.anchor(evidence.anchor_poses.flatten(-2))], 2)
        b, t = nodes.shape[:2]
        telemetry = torch.cat(
            [
                evidence.actions,
                evidence.robots,
                *([residual] if residual is not None else []),
                evidence.observed_results * evidence.result_valid,
                evidence.result_valid.float(),
                time_features(evidence.timestamps - evidence.query_time[:, None]),
            ],
            -1,
        )
        task = self.task(evidence.task)
        presence = F.pad(visual["presence"].sigmoid(), (0, 2), value=1)
        association = F.pad(visual["association"].softmax(-1)[..., :-1].diagonal(dim1=-2, dim2=-1), (0, 2), value=1)
        anchor_flags = torch.zeros_like(presence)
        anchor_flags[..., cfg.slots :] = 1
        quality = torch.stack(
            [presence[..., edge[0]], presence[..., edge[1]], association[..., edge[0]],
             association[..., edge[1]], anchor_flags[..., edge[0]], anchor_flags[..., edge[1]]],
            -1,
        )
        recorder = evidence.recorder
        if recorder is not None:
            # Recorder state informs every node before relation construction, so contact
            # evidence remains available when RGB is absent or occluded.
            summary, tokens, token_valid = self.recorder(recorder, evidence.timestamps, evidence.frame_valid)
            nodes = nodes + summary[:, :, None]
        relation = self.relation(torch.cat([nodes[:, :, edge[0]], nodes[:, :, edge[1]]], -1))
        relation = relation + self.relation_quality(quality) + self.robot(telemetry)[:, :, None] + task[:, None, None]
        if recorder is not None:
            relation = relation + self._read_recorder(relation, tokens, token_valid)
        for block in self.relation_blocks:
            relation = relation + block(self.relation_norm(relation))
        context, actions, times, valid = self._pool_segments(relation, evidence)
        edges = context.shape[1]
        # Missing history is explicit; a learned prior token is shared by both passes.
        context = torch.cat([context, self.null_evidence[:, None].expand(b, edges, -1, -1)], 2)
        valid = torch.cat([valid, valid.new_ones(b, 1)], 1)
        actions = F.pad(actions, (0, 0, 0, 1))
        times = F.pad(times, (0, 1))
        positions = torch.arange(t, device=context.device)
        latest_index = positions[None].masked_fill(~evidence.frame_valid, -1).max(-1).values
        rows = torch.arange(b, device=context.device)
        latest_nodes = nodes[rows, latest_index]
        background = visual["background"][rows, latest_index]
        initial_query = self.query.expand(b, edges, -1) + task[:, None]
        first_read = self._read(context, valid, initial_query[:, None])
        first = self.graph(first_read.expand(-1, cfg.modes, -1, -1), latest_nodes, background, edge)
        read_bias = reconstruction_error = hypotheses = hypothesis_clearance = None
        evidence_targets = None
        final = first
        draws = cfg.rounds == 2 and cfg.hypothesis_source == "draws"
        if candidate_seed and not draws:
            raise ValueError("candidate_seed needs model.hypothesis_source=draws (two passes)")
        if candidates is not None and not draws:
            # Models without drawn candidates (one pass, modes, recurrent control): K keeps the
            # first K learned modes of the final belief, renormalized, after the full computation;
            # the first pass and every kept mode are exactly the full model's, nothing else enters.
            # Only 1..modes is defined (K-curve controls, diagnose gate 4).
            if not 1 <= candidates <= cfg.modes:
                raise ValueError(f"candidates must be in 1..{cfg.modes} without hypothesis_source=draws")
        if cfg.rounds == 2:
            mode = query = None
            explicit_state = hypothesis_clearance = None
            if cfg.second_pass == "recurrent":
                hyp = self.blind_hypothesis.expand(b, -1, edges, -1)
                query = first_read
            elif cfg.hypothesis_source == "draws":
                count = candidates or cfg.hypothesis_candidates or cfg.modes
                parent, hypotheses, hypothesis_clearance = draw_hypotheses(
                    first, count, self.training, candidate_seed, tuple(cfg.clearance_prior_mm), cfg.clearance_prior_every
                )
                rows = torch.arange(b, device=context.device)[:, None]
                parent_nodes = first.node_features[rows, parent]
                hyp = torch.cat([parent_nodes[:, :, edge[0]], parent_nodes[:, :, edge[1]]], -1)
                explicit_state = self._explicit_state(
                    hypotheses, first.change_logits.softmax(-1)[rows, parent].detach(), hypothesis_clearance,
                    first.weights.detach()[rows, parent],
                )
                hyp = hyp + self.hypothesis_state(explicit_state)
                mode = self.candidate_mode.expand(b, count, -1, -1)
            else:
                hyp = torch.cat([first.node_features[:, :, edge[0]], first.node_features[:, :, edge[1]]], -1)
                hypotheses, hypothesis_clearance = first.mean, first.clearance_mean
                explicit_state = self._explicit_state(first.mean, first.change_logits.softmax(-1), first.clearance_mean, first.weights)
                hyp = hyp + self.hypothesis_state(explicit_state)
            delta, read_bias, reconstruction_error, tokens = self.conditioner(
                hyp, context, actions, times, valid, None if explicit_state is None else explicit_state[..., :-1]
            )
            if not cfg.condition_history:
                delta, read_bias = torch.zeros_like(delta), torch.zeros_like(read_bias)
            if query is None:
                query = initial_query[:, None]
            if cfg.second_pass in ("score", "shared_read"):
                # Controls O4/O4b: no reread under each hypothesis. The candidates themselves, each
                # with its component's covariance and relation outputs (clearance std likewise).
                pick = lambda value: None if value is None else value.detach()[rows, parent]  # noqa: E731
                logits = torch.zeros_like(first.logits[:, :1]).expand(-1, hypotheses.shape[1])
                if cfg.second_pass == "shared_read":
                    shared = self._read(context, valid, first_read).mean(2)  # [B,1,D], no hypothesis input
                    pair = torch.cat([shared.expand(-1, hypotheses.shape[1], -1), hyp.mean(2)], -1)
                    logits = self.shared_scorer(pair).squeeze(-1)
                final = JointBelief(
                    logits, hypotheses, pick(first.diagonal), pick(first.factor), parent_nodes,
                    pick(first.change_logits), pick(first.relevance_logits), pick(first.contact_logits),
                    hypothesis_clearance, pick(first.clearance_std),
                )
            elif cfg.second_pass == "late_fusion":
                # Control "read, then combine": the reads never see a candidate. A hypothesis-free
                # recurrent reread (late_fusion_loops loops of the shared core, starting from the
                # first read) matches the read budget of change A; the candidates enter only
                # afterwards, through the same graph decoder, so each is decoded (and can be
                # refined) on its own. Differs from M only in when the hypothesis enters.
                shared = first_read
                for _ in range(cfg.late_fusion_loops or cfg.hypothesis_candidates or cfg.modes):
                    shared = self._read(context, valid, shared)
                # Fixed residual summary (reviewer F-3): per candidate, the forward model's residual
                # mean square and mean over hole A's and hole B's segments; computed after the reads
                # and concatenated, never attended.
                residual = context[:, None] - self.conditioner.predict_evidence(explicit_state[..., :-1], actions, times)
                summary = residual_summary(residual, context, valid, ab_segment_weights(evidence, context.shape[2]))
                fused = self.late_fuse(torch.cat([hyp, summary[:, :, None].expand(-1, -1, edges, -1)], -1))
                final = self.graph(shared + fused, latest_nodes, background, edge, mode)
            elif tokens is None:
                read = self._read(context, valid, query + delta, read_bias)
                if cfg.second_pass == "recurrent":
                    # Control O2 (V5): recurrent_loops - 1 further rereads of the same core, each
                    # continuing from the previous read-out (no hypothesis), to match M's compute.
                    for _ in range(cfg.recurrent_loops - 1):
                        read = self._read(context, valid, read, read_bias)
                final = self.graph(read, latest_nodes, background, edge, mode)
            else:
                final = self.graph(self._read_each(tokens, valid, query + delta, read_bias), latest_nodes, background, edge, mode)
            if cfg.second_pass_anchor:
                # Change 1 (anchored): the decoder's pose output is a correction to candidate k.
                final = replace(final, mean=hypotheses + final.mean)
            if cfg.reread_forward_model:
                # Mode weights move by how well each hypothesis predicts the history it explains
                # (mean squared residual relative to the evidence tokens' own mean square).
                support = valid[:, None, None].to(context.dtype)
                count = (support.sum((-1, -2)) * edges).clamp_min(1)
                scale = (context.detach().square().mean(-1) * valid[:, None]).sum((-1, -2)) / count[:, 0]
                fit = -reconstruction_error.sum((-1, -2)) / count / scale[:, None].clamp_min(1e-6)
                final = replace(final, logits=final.logits + F.softplus(self.fit_scale) * (fit - fit.mean(-1, keepdim=True)))
                evidence_targets = (context.detach(), actions, times, valid)
        if candidates is not None and not draws:
            final = _keep_modes(final, candidates)
            hypotheses = None if hypotheses is None else hypotheses[:, :candidates]
            hypothesis_clearance = None if hypothesis_clearance is None else hypothesis_clearance[:, :candidates]
            read_bias = None if read_bias is None else read_bias[:, :candidates]
            reconstruction_error = None if reconstruction_error is None else reconstruction_error[:, :candidates]
        output = ModelOutput(
            first=first,
            final=final,
            edge_index=edge,
            presence_logits=visual["presence"],
            association_logits=visual["association"],
            background=background,
            evidence_mask=valid,
            read_bias=read_bias,
            reconstruction_error=reconstruction_error,
            slot_masks=visual["masks"],
            reconstruction=visual["reconstruction"],
            evidence_model=self.conditioner.predict_evidence if evidence_targets is not None else None,
            evidence_targets=evidence_targets,
            hypotheses=hypotheses,
            hypothesis_clearance=hypothesis_clearance,
        )
        if future_actions is not None:
            if future_actions.shape != (b, cfg.action_dim) or not torch.isfinite(future_actions).all():
                raise ValueError("future action shape/values are invalid")
            output.prediction = self.predictor(final, future_actions)
            output.first_prediction = self.predictor(first, future_actions)
        return output
