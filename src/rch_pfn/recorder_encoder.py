"""Structured fusion of the simulator-only recorder channels.

Proprioception is not encoded here: joint states and commands enter the model once, through
``EvidenceBatch.robots`` and ``EvidenceBatch.actions``.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .config import ModelConfig
from .schema import RecorderEvidence

CHANNELS = ("body", "contact", "phase", "trace")


def _mlp(in_dim: int, hidden: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, out_dim))


class RecorderEncoder(nn.Module):
    """Per-frame tokens for object bodies, finger contacts, controller phase and the trace.

    Channels stay distinct (identity and modality embeddings) until the main model fuses
    them by attention. Hidden channels arrive with false masks and contribute nothing.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d = cfg.dim
        self.cfg = cfg
        self.body = _mlp(3 + 4, d, d)
        self.contact = _mlp(3 + 1 + 1 + 3 + 3 + 1, d, d)
        self.phase = nn.Embedding(64, d)
        self.trace = _mlp(2 * (3 + 4) + 1, d, d)
        self.body_id = nn.Embedding(cfg.recorder_body_count, d)
        self.contact_id = nn.Embedding(cfg.recorder_contact_pairs, d)
        self.modality = nn.Embedding(len(CHANNELS), d)
        self.summary = _mlp(d * len(CHANNELS), d * 2, d)

    def forward(
        self, recorder: RecorderEvidence, timestamps: Tensor, frame_valid: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Returns a per-frame summary [B,T,D], tokens [B,T,M,D] and token validity [B,T,M]."""
        cfg = self.cfg
        b, t = frame_valid.shape
        frame = frame_valid[..., None]

        body_valid = recorder.body_valid & frame
        quaternion = recorder.body_orientations_wxyz / recorder.body_orientations_wxyz.norm(
            dim=-1, keepdim=True
        ).clamp_min(1e-6)
        body = self.body(torch.cat([recorder.body_positions / cfg.translation_scale, quaternion], -1))
        body = (body + self.body_id.weight) * body_valid[..., None]

        contact_valid = recorder.contact_valid & frame
        point_valid = recorder.contact_point_valid & contact_valid[..., None]
        count = point_valid.sum(-1).clamp_min(1).to(recorder.contact_points_base.dtype)
        point_mean = (recorder.contact_points_base * point_valid[..., None]).sum(-2) / count[..., None]
        normal_mean = (recorder.contact_normals_base * point_valid[..., None]).sum(-2) / count[..., None]
        separation_mean = (recorder.contact_separations * point_valid).sum(-1) / count
        contact = self.contact(
            torch.cat(
                [
                    recorder.contact_force_base / cfg.recorder_force_scale,
                    recorder.contact_normal_force[..., None] / cfg.recorder_force_scale,
                    recorder.contact_count[..., None].float() / cfg.recorder_contact_points,
                    point_mean / cfg.translation_scale,
                    normal_mean,
                    (separation_mean / cfg.translation_scale)[..., None],
                ],
                -1,
            )
        )
        contact = (contact + self.contact_id.weight) * contact_valid[..., None]

        phase_valid = recorder.phase_valid & frame_valid
        phase = self.phase(recorder.phase_ids.clamp(0, 63)) * phase_valid[..., None]

        if recorder.trace_times is not None:
            points = self.trace(
                torch.cat(
                    [
                        (recorder.trace_body_positions / cfg.translation_scale).flatten(-2),
                        recorder.trace_body_orientations_wxyz.flatten(-2),
                        (recorder.trace_times - recorder.trace_times[..., :1])[..., None],
                    ],
                    -1,
                )
            )
            # A frame reads only trace samples available by its exposure time (causal prefix).
            causal = recorder.trace_valid[:, None, :] & (recorder.trace_times[:, None, :] <= timestamps[:, :, None])
            weights = causal.to(points.dtype)
            trace = torch.einsum("bth,bhd->btd", weights, points) / weights.sum(-1, keepdim=True).clamp_min(1)
            trace_valid = causal.any(-1) & frame_valid
        else:
            trace = body.new_zeros(b, t, cfg.dim)
            trace_valid = torch.zeros_like(frame_valid)

        summary = self.summary(
            torch.cat(
                [
                    body.sum(-2) / body_valid.sum(-1, keepdim=True).clamp_min(1),
                    contact.sum(-2) / contact_valid.sum(-1, keepdim=True).clamp_min(1),
                    phase,
                    trace,
                ],
                -1,
            )
        ) * frame
        tokens = torch.cat([body, contact, phase[..., None, :], trace[..., None, :]], -2)
        valid = torch.cat([body_valid, contact_valid, phase_valid[..., None], trace_valid[..., None]], -1)
        modality = torch.cat(
            [
                torch.full((cfg.recorder_body_count,), 0, dtype=torch.long, device=tokens.device),
                torch.full((cfg.recorder_contact_pairs,), 1, dtype=torch.long, device=tokens.device),
                torch.tensor([2, 3], dtype=torch.long, device=tokens.device),
            ]
        )
        return summary, tokens + self.modality(modality), valid
