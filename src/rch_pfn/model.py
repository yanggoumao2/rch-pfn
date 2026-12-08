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

    def forward(self, edge_features: Tensor, latest_nodes: Tensor, background: Tensor, edge_index: Tensor) -> JointBelief:
        # edge_features [B,K,E,D]; both passes call exactly this same decoder.
        b, k, _, d = edge_features.shape
        n, s, cfg = latest_nodes.shape[1], self.cfg.slots, self.cfg
        nodes = latest_nodes[:, None].expand(-1, k, -1, -1).clone()
        aggregate = torch.zeros_like(nodes)
        aggregate.index_add_(2, edge_index[0], edge_features)
        aggregate.index_add_(2, edge_index[1], edge_features)
        nodes = nodes + aggregate / (2 * (n - 1))
        mode = self.modes[None, :k, None].expand(b, -1, -1, -1)
        bg = background[:, None, None].expand(-1, k, -1, -1)
        decoded = self.graph(torch.cat([nodes, mode, bg], 2).reshape(b * k, n + 2, d)).reshape(b, k, n + 2, d)
        nodes = decoded[:, :, :n]
        diagonal = (F.softplus(self.variance(nodes[:, :, :s])) + cfg.min_std).square().flatten(-2)
        factor = self.factor(nodes[:, :, :s]).reshape(b, k, s * 6, cfg.covariance_rank) / math.sqrt(cfg.covariance_rank)
        relation = self.relations(torch.cat([nodes[:, :, edge_index[0]], nodes[:, :, edge_index[1]]], -1))
        return JointBelief(
            self.score(decoded[:, :, n]).squeeze(-1),
            self.pose(nodes[:, :, :s]),
            diagonal,
            factor,
            nodes,
            self.change(relation),
            self.relevance(relation).squeeze(-1),
            self.contact(relation),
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
            self.observe = mlp(12 + cfg.time_bins + 2 + cfg.action_dim + 4, d, d)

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
        return delta, bias, error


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
        self.hypothesis_state = mlp(12 + cfg.time_bins + 3, d, d * 2)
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

    def forward(self, evidence: EvidenceBatch, future_actions: Tensor | None = None) -> ModelOutput:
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
        first = self.graph(self._read(context, valid, initial_query[:, None]).expand(-1, cfg.modes, -1, -1), latest_nodes, background, edge)
        read_bias = reconstruction_error = None
        evidence_targets = None
        final = first
        if cfg.rounds == 2:
            hyp = torch.cat([first.node_features[:, :, edge[0]], first.node_features[:, :, edge[1]]], -1)
            pose_chart = F.pad(first.mean, (0, 0, 0, 2))
            explicit_state = torch.cat(
                [pose_chart[:, :, edge[0]], pose_chart[:, :, edge[1]], first.change_logits.softmax(-1),
                 first.weights[:, :, None, None].expand(-1, -1, edges, -1)],
                -1,
            )
            delta, read_bias, reconstruction_error = self.conditioner(
                hyp + self.hypothesis_state(explicit_state), context, actions, times, valid, explicit_state[..., :-1]
            )
            if not cfg.condition_history:
                delta, read_bias = torch.zeros_like(delta), torch.zeros_like(read_bias)
            final = self.graph(self._read(context, valid, initial_query[:, None] + delta, read_bias), latest_nodes, background, edge)
            if cfg.reread_forward_model:
                # Mode weights move by how well each hypothesis predicts the history it explains
                # (mean squared residual relative to the evidence tokens' own mean square).
                support = valid[:, None, None].to(context.dtype)
                count = (support.sum((-1, -2)) * edges).clamp_min(1)
                scale = (context.detach().square().mean(-1) * valid[:, None]).sum((-1, -2)) / count[:, 0]
                fit = -reconstruction_error.sum((-1, -2)) / count / scale[:, None].clamp_min(1e-6)
                final = replace(final, logits=final.logits + F.softplus(self.fit_scale) * (fit - fit.mean(-1, keepdim=True)))
                evidence_targets = (context.detach(), actions, times, valid)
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
        )
        if future_actions is not None:
            if future_actions.shape != (b, cfg.action_dim) or not torch.isfinite(future_actions).all():
                raise ValueError("future action shape/values are invalid")
            output.prediction = self.predictor(final, future_actions)
            output.first_prediction = self.predictor(first, future_actions)
        return output
