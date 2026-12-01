"""Marginal success score matches BCE of the reported probability and moves the mixture weights."""
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from rch_pfn.losses import success_marginal_loss


def test_matches_bce_of_reported_probability_and_trains_weights():
    torch.manual_seed(0)
    w = torch.randn(5, 3, requires_grad=True)
    logits = torch.randn(5, 3) * 4
    targets = SimpleNamespace(
        future_success=torch.tensor([1, 0, 1, 0, 1]),
        future_success_valid=torch.tensor([1, 1, 1, 0, 1], dtype=torch.bool),
    )
    loss = success_marginal_loss({"mixture_logits": w, "success_logits": logits}, targets, w)
    p = (w.softmax(-1) * logits.sigmoid()).sum(-1)
    keep = targets.future_success_valid
    ref = F.binary_cross_entropy(p[keep], targets.future_success[keep].float())
    assert torch.allclose(loss, ref, atol=1e-5)
    loss.backward()
    assert w.grad.abs().sum() > 0
    assert w.grad[3].abs().sum() == 0  # invalid label contributes nothing


def test_none_prediction_is_zero():
    like = torch.zeros(2, 3, requires_grad=True)
    assert float(success_marginal_loss(None, None, like)) == 0.0
