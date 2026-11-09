"""Overfit gate (2026-11-09): can the full model memorize success on a few training episodes?

Diagnostic, not a result. Uses the real RCHPFN, ResearchLoss and input normalizer (statistics
from the whole training split), trains on N class-balanced training episodes and reports the
success Brier on those same episodes. Gate passes when that Brier is below --pass-brier.
A model that cannot pass this should not be trained on the full split.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from rch_pfn.config import load_config
from rch_pfn.data.dataset import EpisodeDataset, _record_path, collate_episodes
from rch_pfn.losses import ResearchLoss
from rch_pfn.model import RCHPFN
from rch_pfn.normalization import compute_input_statistics


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--episodes", type=int, default=16)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--every", type=int, default=100)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--prediction-weight", type=float, default=None)
    p.add_argument("--learning-rate", type=float, default=None)
    p.add_argument("--pass-brier", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--set", action="append", default=[], metavar="TRAIN_FIELD=FLOAT",
                   help="override a float train field, e.g. state_weight=0")
    a = p.parse_args()
    cfg = load_config(a.config)
    train = cfg.train
    if a.prediction_weight is not None:
        train = replace(train, prediction_weight=a.prediction_weight)
    if a.learning_rate is not None:
        train = replace(train, learning_rate=a.learning_rate)
    overrides = {}
    for item in a.set:
        key, value = item.split("=", 1)
        if not hasattr(train, key):
            raise ValueError(f"unknown train field {key}")
        overrides[key] = float(value)
    train = replace(train, **overrides)
    cfg = replace(cfg, train=train)
    torch.manual_seed(a.seed)
    device = torch.device(a.device)

    dataset = EpisodeDataset(a.data, "train", cfg)
    labels = []
    for item in dataset.records:
        with np.load(_record_path(dataset.root, item["path"])) as arrays:
            labels.append(float(arrays["target__future_success"]))
    labels = np.asarray(labels)
    half = a.episodes // 2
    chosen = list(np.flatnonzero(labels == 1)[:half]) + list(np.flatnonzero(labels == 0)[:half])
    items = [dataset[int(i)] for i in chosen]
    y = labels[chosen]
    names = [str(dataset.records[int(i)]["path"]) for i in chosen]
    last_probs: list[float] = []

    model = RCHPFN(cfg.model)
    if model.normalizer is not None:
        model.normalizer.set_statistics(compute_input_statistics(dataset))
    model = model.to(device)
    criterion = ResearchLoss(cfg)
    optimizer = torch.optim.AdamW(
        [q for q in model.parameters() if q.requires_grad],
        lr=cfg.train.learning_rate, weight_decay=cfg.train.weight_decay,
    )

    def probe() -> dict:
        model.eval()
        probs = []
        with torch.no_grad():
            for item in items:
                evidence, target = collate_episodes([item])
                evidence, target = evidence.to(device), target.to(device)
                pred = model(evidence, target.future_actions).prediction
                probs.append(float((pred["mixture_logits"].softmax(-1) * pred["success_logits"].sigmoid()).sum(-1)))
        model.train()
        last_probs[:] = probs
        probs = np.asarray(probs)
        return {
            "brier": float(((probs - y) ** 2).mean()),
            "p_std": float(probs.std()),
            "p_success_mean": float(probs[y == 1].mean()),
            "p_failure_mean": float(probs[y == 0].mean()),
            "accuracy_at_0.5": float(((probs > 0.5) == (y == 1)).mean()),
        }

    generator = torch.Generator().manual_seed(a.seed)
    history, start = [], time.perf_counter()
    model.train()
    for step in range(1, a.steps + 1):
        index = torch.randint(len(items), (cfg.train.batch_size,), generator=generator).tolist()
        evidence, target = collate_episodes([items[i] for i in index])
        evidence, target = evidence.to(device), target.to(device)
        output = model(evidence, target.future_actions)
        loss, metrics = criterion(output, evidence, target, None)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
        optimizer.step()
        if step % a.every == 0 or step == a.steps:
            row = {"step": step, "loss": float(loss), "prediction_nll": float(metrics["prediction_nll"]),
                   "state_nll": float(metrics["state_nll"]), "gradient_norm": float(grad),
                   "elapsed_seconds": time.perf_counter() - start, **probe()}
            history.append(row)
            print(json.dumps(row), flush=True)
    final = history[-1]
    report = {
        "purpose": "overfit gate diagnostic; train-set memorization, not generalization",
        "config": str(a.config), "data": str(a.data), "episodes": len(items),
        "successes": int(y.sum()), "steps": a.steps, "batch_size": cfg.train.batch_size,
        "learning_rate": cfg.train.learning_rate, "prediction_weight": cfg.train.prediction_weight,
        "input_normalization": cfg.model.input_normalization, "overrides": overrides, "pass_brier": a.pass_brier,
        "passed": final["brier"] < a.pass_brier, "history": history,
        # Final per-episode success probability, to see which episodes stay unresolved.
        "samples": [{"episode": n, "label": int(t), "p_success": p, "correct_at_0.5": (p > 0.5) == (t == 1)}
                    for n, t, p in zip(names, y.tolist(), last_probs)],
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2) + "\n")
    print("PASSED" if report["passed"] else "FAILED", "brier %.4f" % final["brier"])


if __name__ == "__main__":
    main()
