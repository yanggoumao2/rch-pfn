"""Command-line project entrypoints. Paths and experiment sizes are configuration inputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .config import config_from_dict, load_config
from .data import (
    EpisodeDataset,
    generate_dataset,
    import_labutopia_episode,
    import_system_group_runs,
    validate_manifest,
)
from .inference import belief_to_dict
from .runner import (
    build_model,
    device_for,
    environment_report,
    evaluate,
    load_checkpoint,
    train,
    write_json,
)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="RCH-PFN research project")
    commands = result.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate", help="procedural kinematic RGB dataset (new directory)")
    generate.add_argument("--config", type=Path, required=True)
    generate.add_argument("--output", type=Path, required=True)
    labutopia = commands.add_parser("import-labutopia", help="append one LabUtopia run to a dataset")
    labutopia.add_argument("--motion", type=Path, required=True)
    labutopia.add_argument("--config", type=Path, required=True)
    labutopia.add_argument("--output", type=Path, required=True)
    labutopia.add_argument("--system-id")
    labutopia.add_argument("--episode-id")
    labutopia.add_argument("--split", default="train")
    labutopia.add_argument("--calibrated-rgb", type=Path, help="official calibrated RGB episode HDF5")
    groups = commands.add_parser("import-system-groups", help="import the runs of a frozen system-group manifest")
    groups.add_argument("--groups", type=Path, required=True, help="frozen manifest directory (episodes.json)")
    groups.add_argument("--runs", type=Path, nargs="+", required=True, help="run directories; later ones supply -rsN resamples")
    groups.add_argument("--rgb", type=Path, nargs="*", default=[], help="directories of <case>/episode_0000.h5 renders")
    groups.add_argument("--config", type=Path, required=True)
    groups.add_argument("--output", type=Path, required=True)
    groups.add_argument("--workers", type=int, default=4, help="import processes (CPU only)")
    validate = commands.add_parser("validate-data")
    validate.add_argument("--data", type=Path, required=True)
    training = commands.add_parser("train")
    training.add_argument("--config", type=Path, required=True)
    training.add_argument("--data", type=Path, required=True)
    training.add_argument("--run", type=Path, required=True)
    training.add_argument("--resume", type=Path)
    training.add_argument("--init-from", type=Path)
    training.add_argument("--steps", type=int)
    training.add_argument("--device")
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("--checkpoint", type=Path, required=True)
    evaluation.add_argument("--data", type=Path, required=True)
    evaluation.add_argument("--split", default="test")
    evaluation.add_argument("--without-cameras", action="store_true", help="score the camera-free input path")
    evaluation.add_argument("--device", default="cpu")
    evaluation.add_argument("--output", type=Path, required=True)
    inference = commands.add_parser("infer")
    inference.add_argument("--checkpoint", type=Path, required=True)
    inference.add_argument("--data", type=Path, required=True)
    inference.add_argument("--split", default="test")
    inference.add_argument("--index", type=int, default=0)
    inference.add_argument("--device", default="cpu")
    inference.add_argument("--output", type=Path, required=True)
    commands.add_parser("environment")
    return result


def main(argv=None) -> None:
    args = parser().parse_args(argv)
    if args.command == "environment":
        payload = environment_report()
    elif args.command == "generate":
        manifest = generate_dataset(load_config(args.config), args.output)
        payload = {"output": str(args.output), "episodes": len(manifest["episodes"]), "backend": manifest["backend"]}
    elif args.command == "import-labutopia":
        payload = import_labutopia_episode(
            args.motion,
            args.output,
            config=load_config(args.config),
            system_id=args.system_id,
            episode_id=args.episode_id,
            split=args.split,
            calibrated_rgb_path=args.calibrated_rgb,
        )
    elif args.command == "import-system-groups":
        report = import_system_group_runs(args.groups, args.runs, args.output, config=load_config(args.config), rgb_dirs=args.rgb, workers=args.workers)
        payload = {key: report[key] if key == "counts" else len(report[key]) for key in ("counts", "excluded", "missing", "resampled")}
    elif args.command == "validate-data":
        manifest = validate_manifest(args.data)
        payload = {"valid": True, "episodes": len(manifest["episodes"]), "splits": {k: len(v) for k, v in manifest["system_splits"].items()}}
    elif args.command == "train":
        cfg = load_config(args.config)
        if args.steps is not None:
            cfg.train.steps = args.steps
        if args.device is not None:
            cfg.train.device = args.device
        payload = train(cfg, args.data, args.run, args.resume, args.init_from)
    elif args.command == "evaluate":
        payload = evaluate(args.checkpoint, args.data, args.split, args.device, cameras=not args.without_cameras)
        write_json(args.output, payload)
    else:
        checkpoint = load_checkpoint(args.checkpoint)
        cfg = config_from_dict(checkpoint["config"])
        torch.set_num_threads(cfg.train.cpu_threads)
        device = device_for(args.device)
        model, _ = build_model(cfg, checkpoint, device)
        evidence = EpisodeDataset(args.data, args.split, cfg)[args.index][0].to(device)
        with torch.no_grad():
            output = model.eval()(evidence)
        result = belief_to_dict(output, evidence, cfg.model)
        write_json(args.output, result)
        payload = {"output": str(args.output), "control_ready": result["control_ready"], "mode_weights": result["mode_weights"]}
    print(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
