"""Reproducible training, exact step resume, held-out evaluation and checkpoints."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import platform
import random
import re
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock

from .config import Config, config_from_dict
from .data import EpisodeDataset, collate_episodes
from .losses import ResearchLoss, aligned_pose_targets, match_entities, object_scales, scales
from .model import RCHPFN, appearance_embedding
from .normalization import compute_input_statistics, statistics_summary
from .pretrained import load_dinov2_vits14

# Train fields a resumed run may change without altering the optimization it continues.
RESUMABLE_TRAIN_FIELDS = {"steps", "device", "cpu_threads", "eval_every", "save_every", "vision_weights"}


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def device_for(name: str) -> torch.device:
    if name == "auto":
        raise ValueError("select cpu or an explicit cuda:N after checking workstation occupancy")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable; refusing silent CPU fallback")
    return device


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def environment_report() -> dict:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "hostname": platform.node(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_runtime": torch.version.cuda,
    }


def source_fingerprint() -> str:
    digest = hashlib.sha256()
    root = Path(__file__).parent
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


CHECKPOINT_VERSION = 3


def load_checkpoint(path: str | Path, device="cpu") -> dict:
    # No arbitrary pickle globals accepted. Only use provenance-checked project weights.
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get("format_version") != CHECKPOINT_VERSION:
        raise ValueError(f"checkpoint format must be {CHECKPOINT_VERSION}; older checkpoints predate the input contract")
    config_from_dict(checkpoint["config"])
    return checkpoint


def build_model(cfg: Config, checkpoint: dict | None = None, device="cpu"):
    """Model and (with vision) its EMA appearance teacher, optionally restored from a checkpoint."""
    model = RCHPFN(cfg.model)
    teacher = None if model.slot_encoder.images is None else copy.deepcopy(model.slot_encoder.images)
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model"], strict=True)
        if teacher is not None:
            teacher.load_state_dict(checkpoint["teacher"], strict=True)
    model = model.to(device)
    if teacher is not None:
        teacher = teacher.to(device).eval().requires_grad_(False)
    return model, teacher


def appearance(teacher, target) -> torch.Tensor | None:
    if teacher is None or target.cameras is None or target.cameras.future_image is None:
        return None
    if not target.cameras.future_image_valid.any():
        return None
    return appearance_embedding(teacher, target.cameras.future_image, target.cameras.future_image_valid)


def save_checkpoint(path: Path, model, teacher, optimizer, cfg, step, manifest_hash, best) -> None:
    numpy_rng = np.random.get_state()
    payload = {
        "format_version": CHECKPOINT_VERSION,
        "config": cfg.to_dict(),
        "model": model.state_dict(),
        "teacher": teacher.state_dict() if teacher is not None else None,
        "optimizer": optimizer.state_dict(),
        "step": step,
        "manifest_sha256": manifest_hash,
        "best_validation": best,
        "source_sha256": source_fingerprint(),
        "environment": environment_report(),
        "rng": {
            "torch": torch.get_rng_state(),
            "python": random.getstate(),
            "numpy": [
                numpy_rng[0],
                numpy_rng[1].tolist(),
                numpy_rng[2],
                numpy_rng[3],
                numpy_rng[4],
            ],
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        },
        "calibrated": False,
        "density_coordinates": "fixed xyz + local rotvec chart; not Haar density",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def without_cameras(sample):
    evidence, target = sample
    return replace(evidence, cameras=None), replace(target, cameras=None)


def target_chart_extent(dataset, cfg, samples: int = 64) -> float:
    """Largest |pose / scale| over the first training targets: the output range the state head
    must reach. Tens of units mean the chart scale does not fit the data's coordinates."""
    largest = 0.0
    for index in range(min(samples, len(dataset))):
        target = dataset[index][1]
        values = (target.poses / object_scales(cfg.model, target.poses.shape[-2], target.poses.device)).abs()[target.pose_valid]
        largest = max(largest, float(values.max()) if values.numel() else 0.0)
    return largest


def subsample_training(training, cfg) -> dict | None:
    """Restrict the training records to a seeded subset of systems and runs (train config)."""
    systems_wanted, runs_wanted = cfg.train.train_systems, cfg.train.train_runs_per_system
    ids = list(getattr(cfg.train, "train_system_ids", None) or [])
    if not systems_wanted and not runs_wanted and not ids:
        return None
    runs: dict[str, dict[str, list]] = {}
    for record in training.records:
        run = re.sub(r"-q\d{3}$", "", record["episode_id"])
        runs.setdefault(record["system_id"], {}).setdefault(run, []).append(record)
    rng = np.random.default_rng(cfg.train.seed)
    systems = sorted(runs)
    if ids:
        missing = sorted(set(ids) - set(systems))
        if missing:
            raise ValueError(f"train.train_system_ids not in the training split: {missing}")
        systems = sorted(set(ids))
    elif systems_wanted:
        if systems_wanted > len(systems):
            raise ValueError(f"train.train_systems={systems_wanted} exceeds the {len(systems)} training systems")
        systems = sorted(rng.choice(systems, systems_wanted, replace=False).tolist())
    chosen = {}
    for system in systems:
        names = sorted(runs[system])
        if runs_wanted:
            if runs_wanted > len(names):
                raise ValueError(f"system {system} has {len(names)} runs, fewer than train_runs_per_system")
            names = sorted(rng.choice(names, runs_wanted, replace=False).tolist())
        chosen[system] = names
    training.records = [r for s in systems for n in chosen[s] for r in runs[s][n]]
    return {"systems": len(chosen), "runs": sum(map(len, chosen.values())), "records": len(training.records),
            "selection": chosen}


def recent_history(sample, frames: int):
    """Keep the last ``frames`` valid evidence frames of a batch-one sample (0 keeps all)."""
    if frames <= 0:
        return sample
    evidence, target = sample
    evidence = evidence.select_time(evidence.frame_valid[0].nonzero().flatten()[-frames:])
    recorder = evidence.recorder
    if recorder is not None and recorder.trace_valid is not None:
        kept = recorder.trace_valid & (recorder.trace_times >= evidence.timestamps[:, :1])
        evidence = replace(evidence, recorder=replace(recorder, trace_valid=kept))
    return evidence, target


def history_after_phase(sample, phase: str, occurrence: int = 1):
    """Keep the valid evidence frames from the start of the ``occurrence``-th contiguous segment of
    recorder phase ``phase`` on ("" keeps all).

    C2 v4 "hole B only" baseline (reports/mainline/C2rotor/预注册.md, amendment 2): rotor episodes
    run transfer (rack to A), hole A's touches, transfer (A to B), hole B's touches, so ``transfer``
    with occurrence 2 drops every frame of hole A, as are recorder trace samples before the first
    kept frame. A query before that segment keeps only its last frame (the current state, no history).
    """
    if not phase:
        return sample
    from .data.labutopia import _PHASE_IDS

    evidence, target = sample
    recorder = evidence.recorder
    if recorder is None or recorder.phase_ids is None:
        raise ValueError("train.history_after_phase needs recorder phase ids")
    valid = evidence.frame_valid[0].nonzero().flatten()
    member = ((recorder.phase_ids[0, valid] == _PHASE_IDS[phase]) & recorder.phase_valid[0, valid]).tolist()
    starts = [valid[i] for i, m in enumerate(member) if m and (i == 0 or not member[i - 1])]
    keep = valid[valid >= starts[occurrence - 1]] if len(starts) >= occurrence else valid[-1:]
    evidence = evidence.select_time(keep)
    recorder = evidence.recorder
    if recorder.trace_valid is not None:
        kept = recorder.trace_valid & (recorder.trace_times >= evidence.timestamps[:, :1])
        evidence = replace(evidence, recorder=replace(recorder, trace_valid=kept))
    return evidence, target


def evidence_window(sample, cfg):
    """The evidence a model trained with ``cfg`` sees: train.history_after_phase, then train.history_frames."""
    t = cfg.train
    return recent_history(history_after_phase(sample, t.history_after_phase, t.history_after_phase_occurrence),
                          t.history_frames)


def evaluation_sample(dataset, index: int, cfg, cameras: bool = True):
    """The sample a model trained with ``cfg`` is scored on."""
    sample = dataset[index] if cameras else without_cameras(dataset[index])
    return evidence_window(sample, cfg)


def binary_auroc(scores: list[float], labels: list[bool]) -> float | None:
    """Probability that a random positive outranks a random negative (ties count half)."""
    positives = [s for s, y in zip(scores, labels) if y]
    negatives = [s for s, y in zip(scores, labels) if not y]
    if not positives or not negatives:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in positives for n in negatives)
    return wins / (len(positives) * len(negatives))


@torch.no_grad()
def evaluate_model(model, teacher, dataset, cfg, device, limit: int | None = None, cameras: bool = True) -> dict:
    """Scene-balanced held-out metrics; ``cameras=False`` scores the camera-free input path."""
    model.eval()
    criterion = ResearchLoss(cfg)
    total: dict[str, float] = {}
    examples = 0
    pose_squared, pose_count, success_brier = 0.0, 0, 0.0
    success_scores: list[float] = []
    success_labels: list[bool] = []
    stop = len(dataset) if limit is None else min(len(dataset), limit)
    if stop < 1:
        raise ValueError("evaluation split is empty")
    start = time.perf_counter()
    # A fixed scene-balanced estimator avoids dependence on padding, MC batch grouping
    # and differing label counts. Training batch size does not change evaluation.
    for offset in range(stop):
        batch = [evaluation_sample(dataset, offset, cfg, cameras)]
        evidence, target = collate_episodes(batch)
        evidence, target = evidence.to(device), target.to(device)
        output = model(evidence, target.future_actions)
        _, metrics = criterion(output, evidence, target, appearance(teacher, target))
        count = len(batch)
        for key, value in metrics.items():
            total[key] = total.get(key, 0) + value * count
        matches = match_entities(output, evidence, target, cfg.model)
        values, mask = aligned_pose_targets(target, matches, cfg.model)
        # MAP-mode point diagnostic only; joint NLL remains primary. Never execute this estimate.
        mode = output.final.weights.argmax(-1)
        mean = output.final.mean[torch.arange(count, device=device), mode]
        errors = (mean - values) * scales(cfg.model, device)
        translation_mask = mask[..., :3]
        pose_squared += float((errors[..., :3].square() * translation_mask).sum())
        pose_count += int(translation_mask.sum())
        pred = output.prediction
        probability = (pred["mixture_logits"].softmax(-1) * pred["success_logits"].sigmoid()).sum(
            -1
        )
        success_brier += float(
            (
                (probability - target.future_success.float()).square() * target.future_success_valid
            ).sum()
        )
        labelled = target.future_success_valid.bool()
        success_scores += probability[labelled].tolist()
        success_labels += target.future_success[labelled].bool().tolist()
        examples += count
    report = {
        key: value if key.endswith(("_labels", "_dimensions")) else value / examples
        for key, value in total.items()
    }
    report.update(
        {
            "examples": examples,
            "elapsed_seconds": time.perf_counter() - start,
            "translation_coordinate_rmse_m": (pose_squared / pose_count) ** 0.5
            if pose_count
            else None,
            "success_brier": success_brier / len(success_labels) if success_labels else None,
            # Brier of always predicting this rate is rate * (1 - rate).
            "success_positive_rate": sum(success_labels) / len(success_labels) if success_labels else None,
            "success_auroc": binary_auroc(success_scores, success_labels),
            "without_cameras": not cameras,
            "calibrated": False,
            "physical_closed_loop_evaluation": False,
            "aggregation": "scene-balanced; counts summed; one scene per predictive quadrature",
        }
    )
    return report


def train(
    cfg: Config,
    data_root: Path,
    run_dir: Path,
    resume: Path | None = None,
    init_from: Path | None = None,
) -> dict:
    cfg.validate()
    device = device_for(cfg.train.device)
    # On shared workstations, bounded CPU threads avoid saturating simulator/training hosts.
    torch.set_num_threads(min(cfg.train.cpu_threads, os.cpu_count() or 1))
    if run_dir.exists() and any(run_dir.iterdir()) and resume is None:
        raise FileExistsError("run directory is nonempty; choose a new run or explicit --resume")
    run_dir.mkdir(parents=True, exist_ok=True)
    # OS advisory lock is released on process exit/crash; an inert file is not ownership.
    with FileLock(str(run_dir / ".training.lock"), timeout=0):
        return _train_locked(cfg, data_root, run_dir, device, resume, init_from)


def _train_locked(cfg, data_root, run_dir, device, resume, init_from):
    seed_everything(cfg.train.seed)
    training = EpisodeDataset(data_root, "train", cfg)
    subset = subsample_training(training, cfg)
    validation = EpisodeDataset(data_root, "val", cfg)
    if len(training) == 0:
        raise ValueError("training split is empty")
    manifest_hash = sha256(data_root / "manifest.json")
    if resume and init_from:
        raise ValueError("resume and initialization are distinct; specify only one")
    restored = load_checkpoint(resume or init_from) if (resume or init_from) else None
    if restored is not None and config_from_dict(restored["config"]).model != cfg.model:
        raise ValueError("resume/initialization requires an identical model configuration")
    model, teacher = build_model(cfg)
    backbone = None
    if cfg.model.vision_backbone:
        if restored is not None:
            backbone = {"backbone": cfg.model.vision_backbone, "source": "restored checkpoint"}
        elif not cfg.train.vision_weights:
            raise ValueError("model.vision_backbone needs train.vision_weights for a fresh run")
        else:
            backbone = load_dinov2_vits14(model.slot_encoder.images, cfg.train.vision_weights)
    normalization = None
    if model.normalizer is not None:
        if restored is not None:
            normalization = "restored checkpoint"
        else:
            stats = compute_input_statistics(training)
            model.normalizer.set_statistics(stats)
            normalization = {"source": "train split", **statistics_summary(stats)}
    if restored is not None:
        model, teacher = build_model(cfg, restored)
    elif teacher is not None:
        # The appearance teacher starts as the (possibly pretrained) image encoder.
        teacher.load_state_dict(model.slot_encoder.images.state_dict())
    model = model.to(device)
    if teacher is not None:
        teacher = teacher.to(device).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.train.learning_rate, weight_decay=cfg.train.weight_decay,
    )
    criterion = ResearchLoss(cfg)
    first_step, best = 0, float("inf")
    if resume:
        checkpoint = restored
        previous = config_from_dict(checkpoint["config"])
        if previous.prior != cfg.prior:
            raise ValueError("resume prior configuration mismatch")
        changed = [
            name for name in vars(cfg.train) if name not in RESUMABLE_TRAIN_FIELDS and getattr(previous.train, name) != getattr(cfg.train, name)
        ]
        if changed:
            raise ValueError(f"resume changes optimization semantics: {changed}")
        if checkpoint["manifest_sha256"] != manifest_hash:
            raise ValueError("resume dataset changed")
        if checkpoint["source_sha256"] != source_fingerprint():
            raise ValueError("resume source changed; use --init-from for a new experiment")
        optimizer.load_state_dict(checkpoint["optimizer"])
        first_step, best = checkpoint["step"], checkpoint["best_validation"]
        rng = checkpoint["rng"]
        torch.set_rng_state(rng["torch"].cpu())
        random.setstate(rng["python"])
        n = rng["numpy"]
        np.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), n[2], n[3], n[4]))
        if rng["cuda"] and device.type == "cuda":
            torch.cuda.set_rng_state_all(rng["cuda"])
    if first_step >= cfg.train.steps:
        raise ValueError("resume checkpoint already reached requested steps")
    write_json(run_dir / "config.json", cfg.to_dict())
    write_json(
        run_dir / "provenance.json",
        {
            "environment": environment_report(),
            "dataset_manifest_sha256": manifest_hash,
            "source_sha256": source_fingerprint(),
            "parameters": sum(p.numel() for p in model.parameters()),
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "vision_backbone": backbone,
            "input_normalization": normalization,
            "target_chart_max_abs": target_chart_extent(training, cfg),
            "device": str(device),
            "resume": str(resume) if resume else None,
            "initialization": str(init_from) if init_from else "random",
            "training_subset": subset,
        },
    )
    start = time.perf_counter()
    last_validation = None
    for step in range(first_step, cfg.train.steps):
        model.train()
        # Sampling depends only on seed and step, so the resumed loader has the exact next batch.
        generator = torch.Generator().manual_seed(cfg.train.seed + step)
        indices = torch.randint(len(training), (cfg.train.batch_size,), generator=generator).tolist()
        drop = (torch.rand(cfg.train.batch_size, generator=generator) < cfg.train.camera_dropout).tolist()
        samples = [
            evidence_window(without_cameras(training[i]) if dropped else training[i], cfg)
            for i, dropped in zip(indices, drop)
        ]
        evidence, target = collate_episodes(samples)
        evidence, target = evidence.to(device), target.to(device)
        optimizer.zero_grad(set_to_none=True)
        output = model(evidence, target.future_actions)
        loss, metrics = criterion(output, evidence, target, appearance(teacher, target))
        if not torch.isfinite(loss):
            raise FloatingPointError(f"nonfinite loss at step {step + 1}")
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), cfg.train.grad_clip, error_if_nonfinite=True
        )
        optimizer.step()
        if teacher is not None:
            with torch.no_grad():
                for ema, live in zip(teacher.parameters(), model.slot_encoder.images.parameters(), strict=True):
                    ema.lerp_(live, 1 - cfg.train.ema_decay)
        metrics.update(
            {
                "step": step + 1,
                "gradient_norm": float(grad_norm),
                "elapsed_seconds": time.perf_counter() - start,
            }
        )
        with (run_dir / "train.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(metrics, allow_nan=False) + "\n")
        if (step + 1) % cfg.train.eval_every == 0 or step + 1 == cfg.train.steps:
            last_validation = evaluate_model(model, teacher, validation, cfg, device)
            write_json(run_dir / f"validation-{step + 1:06d}.json", last_validation)
            if last_validation["loss"] < best:
                best = last_validation["loss"]
                save_checkpoint(
                    run_dir / "best.pt",
                    model,
                    teacher,
                    optimizer,
                    cfg,
                    step + 1,
                    manifest_hash,
                    best,
                )
        if (step + 1) % cfg.train.save_every == 0 or step + 1 == cfg.train.steps:
            save_checkpoint(
                run_dir / "last.pt", model, teacher, optimizer, cfg, step + 1, manifest_hash, best
            )
        print(json.dumps({"step": step + 1, "loss": metrics["loss"]}), flush=True)
    summary = {
        "completed_steps": cfg.train.steps,
        "validation": last_validation,
        "elapsed_seconds": time.perf_counter() - start,
        "device": str(device),
        "checkpoint_sha256": sha256(run_dir / "last.pt"),
        "purpose": "engineering verification unless a research protocol states otherwise",
    }
    write_json(run_dir / "summary.json", summary)
    return summary


def evaluate(checkpoint_path: Path, data_root: Path, split: str, device_name: str, cameras: bool = True) -> dict:
    checkpoint = load_checkpoint(checkpoint_path)
    cfg = config_from_dict(checkpoint["config"])
    torch.set_num_threads(min(cfg.train.cpu_threads, os.cpu_count() or 1))
    device = device_for(device_name)
    model, teacher = build_model(cfg, checkpoint, device)
    dataset = EpisodeDataset(data_root, split, cfg)
    report = evaluate_model(model, teacher, dataset, cfg, device, cameras=cameras)
    report.update(
        {
            "split": split,
            "checkpoint_sha256": sha256(checkpoint_path),
            "dataset_manifest_sha256": sha256(data_root / "manifest.json"),
            "source_sha256": source_fingerprint(),
        }
    )
    return report
