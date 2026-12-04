"""Load public pretrained weights into RCH-PFN modules (2026-11-08).

Only exact transfers live here: after loading, the module computes the same function as the
original network (checked against the official implementation in tests/test_pretrained.py).
Interpolating to a new token grid follows the original model's own rule.

DINOv2 ViT-S/14 (facebookresearch/dinov2, Apache-2.0):
  checkpoint  dinov2_vits14_pretrain.pth, official pre-norm blocks with LayerScale
  mapping     qkv -> self_attn.in_proj, proj -> self_attn.out_proj, fc1/fc2 -> linear1/linear2;
              LayerScale gamma is folded into out_proj and linear2 (exact: it scales their output);
              cls_token + pos_embed[0] -> null_patch (the extra token that every patch may attend);
              pos_embed[1:] bicubic-resized like DinoVisionTransformer.interpolate_pos_encoding
              (offset 0.1, no antialias); mask_token is unused because no patches are masked in.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import torch
from torch.nn import functional as F

DINOV2_INTERPOLATE_OFFSET = 0.1


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resize_dinov2_positions(pos_embed: torch.Tensor, grid: int) -> torch.Tensor:
    """Patch position embeddings for a grid x grid input, as the official model computes them."""
    patch = pos_embed[:, 1:].float()
    n = patch.shape[1]
    m = int(math.sqrt(n))
    if m * m != n:
        raise ValueError("position table is not square")
    if grid == m:
        return patch.to(pos_embed.dtype)
    scale = float(grid + DINOV2_INTERPOLATE_OFFSET) / m
    resized = F.interpolate(
        patch.reshape(1, m, m, -1).permute(0, 3, 1, 2),
        scale_factor=(scale, scale), mode="bicubic", antialias=False,
    )
    if resized.shape[-2:] != (grid, grid):
        raise ValueError("position interpolation produced the wrong grid")
    return resized.permute(0, 2, 3, 1).reshape(1, grid * grid, -1).to(pos_embed.dtype)


@torch.no_grad()
def load_dinov2_vits14(visual, path: str | Path) -> dict:
    """Copy an official DINOv2 ViT-S/14 checkpoint into an ImageEncoder; return provenance."""
    cfg = visual.cfg
    if cfg.vision_backbone != "dinov2_vits14":
        raise ValueError("model.vision_backbone must be dinov2_vits14")
    path = Path(path)
    state = torch.load(path, map_location="cpu", weights_only=True)
    used = {"mask_token"}

    def take(key: str) -> torch.Tensor:
        used.add(key)
        return state[key]

    def copy(target: torch.Tensor, value: torch.Tensor) -> None:
        if target.shape != value.shape:
            raise ValueError(f"shape mismatch {tuple(target.shape)} vs {tuple(value.shape)}")
        target.copy_(value)

    copy(visual.patch.weight, take("patch_embed.proj.weight"))
    copy(visual.patch.bias, take("patch_embed.proj.bias"))
    pos = take("pos_embed")
    copy(visual.null_patch, take("cls_token") + pos[:, :1])
    copy(visual.positions, resize_dinov2_positions(pos, cfg.image_size // cfg.patch_size))
    layers = visual.vision.layers
    blocks = {int(k.split(".")[1]) for k in state if k.startswith("blocks.")}
    if blocks != set(range(len(layers))):
        raise ValueError(f"checkpoint has blocks {sorted(blocks)}, model has {len(layers)}")
    for i, layer in enumerate(layers):
        p = f"blocks.{i}."
        ls1, ls2 = take(p + "ls1.gamma"), take(p + "ls2.gamma")
        copy(layer.norm1.weight, take(p + "norm1.weight"))
        copy(layer.norm1.bias, take(p + "norm1.bias"))
        copy(layer.self_attn.in_proj_weight, take(p + "attn.qkv.weight"))
        copy(layer.self_attn.in_proj_bias, take(p + "attn.qkv.bias"))
        copy(layer.self_attn.out_proj.weight, take(p + "attn.proj.weight") * ls1[:, None])
        copy(layer.self_attn.out_proj.bias, take(p + "attn.proj.bias") * ls1)
        copy(layer.norm2.weight, take(p + "norm2.weight"))
        copy(layer.norm2.bias, take(p + "norm2.bias"))
        copy(layer.linear1.weight, take(p + "mlp.fc1.weight"))
        copy(layer.linear1.bias, take(p + "mlp.fc1.bias"))
        copy(layer.linear2.weight, take(p + "mlp.fc2.weight") * ls2[:, None])
        copy(layer.linear2.bias, take(p + "mlp.fc2.bias") * ls2)
    copy(visual.vision.norm.weight, take("norm.weight"))
    copy(visual.vision.norm.bias, take("norm.bias"))
    unused = sorted(set(state) - used)
    if unused:
        raise ValueError(f"checkpoint keys not transferred: {unused}")
    return {"backbone": "dinov2_vits14", "path": str(path), "sha256": _sha256(path),
            "tensors": len(state), "frozen": bool(cfg.vision_freeze)}
