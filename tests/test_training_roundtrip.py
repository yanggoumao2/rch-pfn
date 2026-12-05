import copy
import json

import pytest
import torch
from fixtures import smoke_config

from rch_pfn.data import EpisodeDataset, generate_dataset
from rch_pfn.runner import (
    binary_auroc,
    build_model,
    evaluate,
    evaluate_model,
    load_checkpoint,
    train,
)


def test_train_resume_is_identical_and_test_split_evaluates(tmp_path):
    cfg = smoke_config()
    cfg.prior.systems = 6
    cfg.prior.episodes_per_system = 1
    cfg.train.steps = 2
    cfg.train.eval_every = 2
    cfg.train.save_every = 1
    cfg.train.camera_dropout = 0.5
    data = tmp_path / "data"
    generate_dataset(cfg, data)
    full, interrupted = tmp_path / "full", tmp_path / "interrupted"
    train(cfg, data, full)
    one = copy.deepcopy(cfg)
    one.train.steps = 1
    train(one, data, interrupted)
    # A lock file left by a dead process does not own the OS lock.
    (interrupted / ".training.lock").write_text("orphaned marker")
    train(cfg, data, interrupted, resume=interrupted / "last.pt")
    continuous, resumed = load_checkpoint(full / "last.pt"), load_checkpoint(interrupted / "last.pt")
    assert continuous["step"] == resumed["step"] == 2
    for name, parameter in continuous["model"].items():
        torch.testing.assert_close(parameter, resumed["model"][name], rtol=0, atol=0)

    report = evaluate(interrupted / "last.pt", data, "test", "cpu")
    assert report["examples"] > 0 and report["without_cameras"] is False
    assert report["physical_closed_loop_evaluation"] is False and report["calibrated"] is False
    assert {"success_brier", "success_positive_rate", "success_auroc"} <= report.keys()
    provenance = json.loads((interrupted / "provenance.json").read_text())
    assert 0 < provenance["target_chart_max_abs"] < 20
    camera_free = evaluate(interrupted / "last.pt", data, "test", "cpu", cameras=False)
    assert camera_free["without_cameras"] is True and camera_free["vision"] == 0.0

    model, teacher = build_model(cfg, resumed)
    dataset = EpisodeDataset(data, "train", cfg)
    single, grouped = copy.deepcopy(cfg), copy.deepcopy(cfg)
    single.train.batch_size, grouped.train.batch_size = 1, 3
    first = evaluate_model(model, teacher, dataset, single, torch.device("cpu"))
    second = evaluate_model(model, teacher, dataset, grouped, torch.device("cpu"))
    for key in first:
        if key != "elapsed_seconds":
            assert first[key] == second[key], key
    assert first["state_dimensions"] == sum(int(dataset[i][1].pose_valid.sum()) for i in range(len(dataset)))


def test_camera_free_model_rejects_camera_datasets(tmp_path):
    cfg = smoke_config()
    cfg.prior.systems, cfg.prior.episodes_per_system = 4, 1
    generate_dataset(cfg, tmp_path / "data")
    cfg.model.vision = False
    with pytest.raises(ValueError, match="model.vision=true"):
        train(cfg, tmp_path / "data", tmp_path / "run")


def test_binary_auroc_counts_ties_half() -> None:
    assert binary_auroc([0.9, 0.1, 0.5, 0.5], [True, False, True, False]) == 0.875
    assert binary_auroc([0.3, 0.4], [True, True]) is None
