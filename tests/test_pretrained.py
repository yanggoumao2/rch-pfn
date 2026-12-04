"""The pretrained vision backbone must compute the official DINOv2 function, not just load.

Needs the official checkpoint and source tree (facebookresearch/dinov2, Apache-2.0):
  RCH_PFN_DINOV2_WEIGHTS=/path/dinov2_vits14_pretrain.pth
  RCH_PFN_DINOV2_REPO=/path/to/dinov2 checkout (reference implementation only)
The comparison tests skip when these are absent; the config checks always run.
"""

from __future__ import annotations

import os
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from rch_pfn.config import ModelConfig
from rch_pfn.model import RCHPFN, ImageEncoder
from rch_pfn.pretrained import load_dinov2_vits14

WEIGHTS = os.environ.get("RCH_PFN_DINOV2_WEIGHTS", "")
REPO = os.environ.get("RCH_PFN_DINOV2_REPO", "")
needs_official = pytest.mark.skipif(
    not (WEIGHTS and REPO and Path(WEIGHTS).exists() and Path(REPO).exists()),
    reason="official DINOv2 weights/source not configured",
)


def _cfg(**kw) -> ModelConfig:
    return ModelConfig(patch_size=14, vision_backbone="dinov2_vits14", **kw)


def _official():
    os.environ["XFORMERS_DISABLED"] = "1"
    sys.path.insert(0, REPO)
    from dinov2.models.vision_transformer import vit_small

    ref = vit_small(patch_size=14, img_size=518, init_values=1.0, block_chunks=0,
                    interpolate_antialias=False, interpolate_offset=0.1)
    ref.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    return ref.eval()


def test_backbone_config_is_checked() -> None:
    with pytest.raises(ValueError):
        ModelConfig(vision_backbone="dinov2_vits14").validate()  # patch 16
    with pytest.raises(ValueError):
        ModelConfig(vision_freeze=True).validate()
    _cfg().validate()


@needs_official
def test_patch_tokens_match_official_dinov2() -> None:
    torch.manual_seed(0)
    visual = ImageEncoder(_cfg()).eval()
    load_dinov2_vits14(visual, WEIGHTS)
    ref = _official()
    images = torch.rand(2, 3, 224, 224)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    with torch.no_grad():
        ours, mask = visual.backbone_tokens(images, torch.ones(2, 224, 224, dtype=torch.bool))
        theirs = ref.forward_features((images - mean) / std)["x_norm_patchtokens"]
    assert mask.all() and ours.shape == theirs.shape == (2, 256, 384)
    error = (ours - theirs).abs().max().item()
    assert error < 1e-4, error
    # Guard against a trivially passing comparison: a random ViT must disagree.
    with torch.no_grad():
        random = ImageEncoder(_cfg()).eval().backbone_tokens(images, torch.ones(2, 224, 224, dtype=torch.bool))[0]
    assert (random - theirs).abs().max().item() > 0.1


@needs_official
def test_frozen_backbone_gets_no_gradient_but_slots_do() -> None:
    cfg = _cfg(vision_freeze=True, dim=32, heads=4, slots=4, modes=2, core_layers=1, graph_layers=1,
               prediction_layers=1, relation_layers=1, slot_iterations=1, covariance_rank=2)
    model = RCHPFN(cfg)
    load_dinov2_vits14(model.slot_encoder.images, WEIGHTS)
    frozen = {id(p) for p in model.slot_encoder.images.backbone_parameters()}
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert all(id(p) not in frozen for p in model.parameters() if p.requires_grad)
    assert any(n.startswith("slot_encoder.images.to_dim") for n in trainable)
    tokens, _ = model.slot_encoder.images.backbone_tokens(torch.rand(1, 3, 224, 224), torch.ones(1, 224, 224, dtype=torch.bool))
    model.slot_encoder.images.to_dim(tokens).sum().backward()
    assert all(p.grad is None for p in model.slot_encoder.images.backbone_parameters())
    assert model.slot_encoder.images.to_dim.weight.grad is not None


def test_random_init_path_is_unchanged_by_the_backbone_option() -> None:
    torch.manual_seed(1)
    cfg = replace(ModelConfig(), vision_layers=2)
    visual = ImageEncoder(cfg).eval()
    images = torch.rand(1, 3, 224, 224)
    valid = torch.ones(1, 224, 224, dtype=torch.bool)
    with torch.no_grad():
        tokens, _ = visual.backbone_tokens(images, valid)
        manual = visual.patch(images).flatten(2).transpose(1, 2) + visual.positions
        manual = torch.cat([manual, visual.null_patch], 1)
        manual = visual.vision(manual, src_key_padding_mask=torch.zeros(1, manual.shape[1], dtype=torch.bool))[:, :-1]
    assert torch.allclose(tokens, manual, atol=1e-6)
