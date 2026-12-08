from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from fixtures import REPO_ROOT, evidence_and_targets, smoke_config

from rch_pfn.config import load_config
from rch_pfn.data import collate_episodes
from rch_pfn.losses import ResearchLoss, match_entities
from rch_pfn.model import RCHPFN


@pytest.fixture(scope="module")
def cfg():
    return smoke_config()


def _assert_finite_nonzero_module_grad(module: torch.nn.Module) -> None:
    gradients = [parameter.grad for parameter in module.parameters() if parameter.grad is not None]
    assert gradients, "expected a gradient path into this module"
    assert all(torch.isfinite(gradient).all() for gradient in gradients)
    assert any(gradient.abs().sum() > 0 for gradient in gradients)


def test_two_pass_loss_backward_reaches_conditioner_and_image_encoder(cfg) -> None:
    evidence, targets = evidence_and_targets(cfg.model)
    model = RCHPFN(cfg.model).train()
    output = model(evidence, targets.future_actions)
    assert output.read_bias is not None and output.reconstruction_error is not None

    loss, metrics = ResearchLoss(cfg)(output, evidence, targets)
    assert torch.isfinite(loss)
    assert torch.isfinite(torch.tensor(list(metrics.values()))).all()
    (first_pose_grad,) = torch.autograd.grad(output.final.mean.square().sum(), output.first.mean, retain_graph=True)
    assert torch.isfinite(first_pose_grad).all() and first_pose_grad.abs().sum() > 0

    loss.backward()
    _assert_finite_nonzero_module_grad(model.conditioner)
    _assert_finite_nonzero_module_grad(model.slot_encoder.images)


def test_masked_padded_pixels_do_not_change_inference(cfg) -> None:
    evidence, _ = evidence_and_targets(cfg.model)
    model = RCHPFN(cfg.model).eval()
    cameras = evidence.cameras
    padded = cameras.pixel_valid.clone()
    padded[:, :, :, : cfg.model.patch_size, : cfg.model.patch_size] = False
    masked = replace(evidence, cameras=replace(cameras, pixel_valid=padded))
    images = cameras.images.clone().masked_fill_(~padded.unsqueeze(3), 1.0)
    changed = replace(evidence, cameras=replace(cameras, pixel_valid=padded, images=images))
    with torch.no_grad():
        baseline, other = model(masked), model(changed)
    for name in ("slot_masks", "reconstruction"):
        torch.testing.assert_close(getattr(baseline, name), getattr(other, name))
    torch.testing.assert_close(baseline.final.mean, other.final.mean)
    torch.testing.assert_close(baseline.final.logits, other.final.logits)


def test_future_actions_change_prediction_input_without_changing_state(cfg) -> None:
    evidence, _ = evidence_and_targets(cfg.model)
    model = RCHPFN(cfg.model).eval()
    action = torch.zeros((1, cfg.model.action_dim))
    with torch.no_grad():
        output_a, output_b = model(evidence, action), model(evidence, action + 1)
    for belief_a, belief_b in ((output_a.first, output_b.first), (output_a.final, output_b.final)):
        for name in ("logits", "mean", "diagonal", "factor", "node_features", "change_logits", "relevance_logits", "contact_logits"):
            torch.testing.assert_close(getattr(belief_a, name), getattr(belief_b, name))


def test_evidence_rejects_unarrived_frames_and_duplicate_sources(cfg) -> None:
    evidence, _ = evidence_and_targets(cfg.model)
    with pytest.raises(ValueError, match="unarrived sensor observation"):
        replace(evidence, arrival_times=torch.tensor([[1.1, 1.0]])).validate(cfg.model)
    with pytest.raises(ValueError, match="duplicate observation source"):
        replace(evidence, source_ids=torch.tensor([[101, 101]])).validate(cfg.model)


def test_invalid_pixel_labels_cannot_change_matching_or_loss(cfg) -> None:
    evidence, targets = evidence_and_targets(cfg.model)
    valid = evidence.cameras.pixel_valid.clone()
    valid[..., :13, :] = False  # deliberately cuts through patch boundaries
    evidence = replace(evidence, cameras=replace(evidence.cameras, pixel_valid=valid))
    output = RCHPFN(cfg.model).eval()(evidence, targets.future_actions)
    poisoned = targets.cameras.instance_masks.clone()
    poisoned[..., :13, :] = ~poisoned[..., :13, :]
    altered = replace(targets, cameras=replace(targets.cameras, instance_masks=poisoned))
    for left, right in zip(match_entities(output, evidence, targets, cfg.model), match_entities(output, evidence, altered, cfg.model)):
        for a, b in zip(left, right):
            torch.testing.assert_close(a, b)
    torch.testing.assert_close(ResearchLoss(cfg)(output, evidence, targets)[0], ResearchLoss(cfg)(output, evidence, altered)[0])


def test_camera_free_model_has_no_image_encoder_and_trains(cfg) -> None:
    low_dim = replace(cfg, model=replace(cfg.model, vision=False))
    model = RCHPFN(low_dim.model).train()
    assert model.slot_encoder.images is None
    assert not any(name.startswith("slot_encoder.images") for name, _ in model.named_parameters())
    evidence, targets = evidence_and_targets(low_dim.model, cameras=False)
    output = model(evidence, targets.future_actions)
    assert output.slot_masks is None and output.reconstruction is None
    assert "appearance_mean" not in output.prediction
    loss, metrics = ResearchLoss(low_dim)(output, evidence, targets)
    assert metrics["vision"] == 0.0
    loss.backward()
    _assert_finite_nonzero_module_grad(model.robot)
    camera_evidence, _ = evidence_and_targets(cfg.model)
    with pytest.raises(ValueError, match="model.vision=true"):
        model(camera_evidence)


def test_camera_free_sample_is_represented_identically_in_any_batch(cfg) -> None:
    """Mixing camera and camera-free samples must not change the camera-free result."""
    model = RCHPFN(cfg.model).eval()
    alone = evidence_and_targets(cfg.model, cameras=False, seed=1)
    with_camera = evidence_and_targets(cfg.model, cameras=True, seed=2, frames=3)
    with torch.no_grad():
        single = model(alone[0], alone[1].future_actions)
        evidence, targets = collate_episodes([alone, with_camera])
        mixed = model(evidence, targets.future_actions)
    torch.testing.assert_close(mixed.final.mean[:1], single.final.mean, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(mixed.final.logits[:1], single.final.logits, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(
        mixed.prediction["success_logits"][:1], single.prediction["success_logits"], rtol=1e-4, atol=1e-5
    )


def test_vision_loss_ignores_camera_free_samples(cfg) -> None:
    model = RCHPFN(cfg.model).eval()
    camera = evidence_and_targets(cfg.model, seed=3)
    camera_free = evidence_and_targets(cfg.model, cameras=False, seed=4)
    criterion = ResearchLoss(cfg)
    with torch.no_grad():
        evidence, targets = collate_episodes([camera])
        _, alone = criterion(model(evidence, targets.future_actions), evidence, targets)
        evidence, targets = collate_episodes([camera, camera_free])
        output = model(evidence, targets.future_actions)
        _, mixed = criterion(output, evidence, targets)
    assert mixed["vision"] == pytest.approx(alone["vision"], rel=1e-4, abs=1e-6)
    # Without masks the slot prior is assigned objects in order.
    slots, objects = match_entities(output, evidence, targets, cfg.model)[1]
    assert slots.tolist() == objects.tolist() == [0]


def test_full_default_configuration_forward_is_finite() -> None:
    """The full architecture (configs/default.yaml) on CPU, camera and camera-free."""
    cfg = load_config(REPO_ROOT / "configs" / "default.yaml").model
    torch.manual_seed(7)
    model = RCHPFN(cfg).eval()
    for cameras in (True, False):
        evidence, targets = evidence_and_targets(cfg, cameras=cameras)
        with torch.no_grad():
            result = model(evidence, targets.future_actions)
        assert result.final.mean.shape == (1, cfg.modes, cfg.slots, 6)
        assert torch.isfinite(result.final.mean).all() and torch.isfinite(result.final.factor).all()
        assert torch.isfinite(result.prediction["response_mean"]).all()


def test_forward_model_reread_trains_evidence_predictor_and_moves_mode_weights(cfg) -> None:
    fm = replace(cfg, model=replace(cfg.model, reread_forward_model=True))
    evidence, targets = evidence_and_targets(fm.model)
    model = RCHPFN(fm.model).train()
    output = model(evidence, targets.future_actions)
    assert output.evidence_model is not None and output.evidence_targets is not None
    # The evidence targets are detached: the auxiliary score cannot reshape the evidence tokens.
    assert not output.evidence_targets[0].requires_grad
    loss, metrics = ResearchLoss(fm)(output, evidence, targets)
    assert torch.isfinite(loss) and metrics["evidence_model"] > 0
    loss.backward()
    _assert_finite_nonzero_module_grad(model.conditioner.observe)
    assert model.fit_scale.grad is not None and torch.isfinite(model.fit_scale.grad)
    # The predictor reads only the explicit state: other true poses give another score.
    moved = replace(targets, poses=targets.poses + 0.5)
    with torch.no_grad():
        again = model(evidence, targets.future_actions)
        assert ResearchLoss(fm)(again, evidence, moved)[1]["evidence_model"] != ResearchLoss(fm)(again, evidence, targets)[1]["evidence_model"]


def test_slot_translation_scales_need_camera_free_slots(cfg) -> None:
    with pytest.raises(ValueError, match="vision=false"):
        replace(cfg.model, vision=True, slot_translation_scales=[0.05, 0.001]).validate()
    camera_free = replace(cfg.model, vision=False, slot_translation_scales=[0.05, 0.001])
    camera_free.validate()
    from rch_pfn.losses import object_scales, scales

    table = scales(camera_free, "cpu")
    assert table.shape == (camera_free.slots, 6)
    assert torch.allclose(table[1, :3], torch.tensor(0.001)) and torch.allclose(table[2:, :3], torch.tensor(camera_free.translation_scale))
    assert torch.equal(object_scales(camera_free, 2, "cpu"), table[:2])


def test_training_subset_keeps_query_records_of_a_run_together(cfg) -> None:
    from types import SimpleNamespace

    from rch_pfn.runner import subsample_training

    records = [{"system_id": f"s{s}", "episode_id": f"e{r:02d}-q{q:03d}"} for s in range(4) for r in range(5) for q in (0, 50, 100)]
    small = replace(cfg, train=replace(cfg.train, train_systems=2, train_runs_per_system=3))
    data = SimpleNamespace(records=list(records))
    chosen = subsample_training(data, small)
    assert chosen["systems"] == 2 and chosen["runs"] == 6 and len(data.records) == 18
    runs = {(r["system_id"], r["episode_id"][:3]) for r in data.records}
    assert all(sum((r["system_id"], r["episode_id"][:3]) == run for r in data.records) == 3 for run in runs)
    again = SimpleNamespace(records=list(records))
    assert subsample_training(again, small)["selection"] == chosen["selection"]
    with pytest.raises(ValueError):
        subsample_training(SimpleNamespace(records=list(records)), replace(cfg, train=replace(cfg.train, train_systems=5)))
