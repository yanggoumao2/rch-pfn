"""Generate the protocol-v2 system-group and episode manifests (sections 3-5).

Deterministic from the config seed. Writes, under --output:
  system_groups.json   36 groups: family, split, group parameters, group hash
  episodes.json        episode specs: layer, latent z, start seed, pair ids
  cases/<episode>.json generator case files (insertion_perturbation_pilot v2)

Each group's episodes come in blocks of ten with the section 5 layer and pair structure.
Block 1 (e01-e10) is the frozen v2.1 manifest and is drawn from the main random stream;
``episodes_per_group`` > 10 (protocol v2.2) appends blocks 2.. from random streams keyed by
the group and block, so earlier episodes never change. A config may name a ``base`` config
that it extends.

Calibrated ranges come from --config. While any range is still marked
"pending_calibration" the script runs in draft mode and refuses --freeze.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

FAMILIES = {  # protocol v2 section 3.1, relabelled 2026-11-06: bores tighter than 22.40 mm jam (fam-A 22.10, fam-A2 22.25)
    "fam-A": {"liner_inner_diameter_m": 0.02240,
              "prepared": "/work/artifacts/real-tube-station-check/prepared.usdc",
              "photo_scene": "/work/artifacts/insertion-occlusion-fix/scene.usdc"},
    "fam-B": {"liner_inner_diameter_m": 0.02255,
              "prepared": "/work/artifacts/geometry-families-20261106/fam-M/prepared.usda",
              "photo_scene": "/work/artifacts/geometry-families-20261106/fam-M/photo-scene.usda"},
    "fam-C": {"liner_inner_diameter_m": 0.02270,
              "prepared": "/work/artifacts/geometry-families-20261106/fam-C/prepared.usda",
              "photo_scene": "/work/artifacts/geometry-families-20261106/fam-C/photo-scene.usda"},
}
GROUPS_PER_FAMILY = 12
SPLITS_PER_FAMILY = ["train"] * 8 + ["validation"] * 2 + ["test-system"] + ["test-composition"]
NOMINAL_MU_RATIO = 0.83  # dynamic / static, from the 0.9 / 0.75 nominal
LAYERS = (["start_only"] * 3 + ["single_offset_tilt"] * 3 + ["low_friction"] * 2 + ["composition"] * 2)


def canonical_hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load_config(path: Path) -> dict:
    config = json.loads(path.read_text())
    if "base" in config:
        config = {**load_config(path.parent / config.pop("base")), **config}
    for key in ("seed", "lateral_max_mm", "tilt_max_deg", "low_friction_scale", "composition_friction_scale",
                "composition_lateral_max_mm", "test_composition"):
        if key not in config:
            raise KeyError(f"config is missing {key}")
    return config


def pending(config: dict) -> list[str]:
    return [k for k, v in config.items() if v == "pending_calibration"]


def number(value, fallback):
    return fallback if value == "pending_calibration" else value


def per_family(value, family):
    """A range shared by all families, or a dict of family -> range (protocol v2.1)."""
    return value[family] if isinstance(value, dict) else value


def name_hash(name: str) -> int:
    return int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)


def shared_latents(rng, ranges: dict) -> dict:
    """One cross-group latent per family (section 5.3)."""
    return {family: {"lateral_mm": float(rng.uniform(0, ranges["comp_lateral_max"])),
                     "lateral_dir_rad": float(rng.uniform(0, 2 * math.pi)),
                     "friction_scale": float(rng.uniform(*per_family(ranges["comp_f"], family)))}
            for family in FAMILIES}


def sample_block(rng, direction_rng, *, group_id: str, family: str, split: str, block: int,
                 shared_z: dict, ranges: dict, config: dict) -> list[dict]:
    """Ten episodes with the section 5 layers and pairs; ``block`` 1 is e01-e10."""
    tag = "" if block == 1 else f"-b{block}"
    first = (block - 1) * len(LAYERS)
    test_comp = ranges["test_comp"]
    start_seeds = [int(rng.integers(0, 2**31)) for _ in range(3)]
    g_eps = []
    for index, layer in enumerate(LAYERS):
        ep = {"episode_id": f"{group_id}-e{first + index + 1:02d}", "system_group_id": group_id,
              "split": split, "layer": layer, "pair_ids": []}
        lateral_mm, lateral_dir, tilt_deg, tilt_dir, f_scale = 0.0, 0.0, 0.0, 0.0, 1.0
        if layer == "start_only":
            ep["initial_pose_seed"] = start_seeds[index]
        else:
            ep["initial_pose_seed"] = int(rng.integers(0, 2**31))
        if layer == "single_offset_tilt":
            if rng.random() < 0.5:
                lateral_mm, lateral_dir = float(rng.uniform(0, ranges["lateral_max"])), float(rng.uniform(0, 2 * math.pi))
            else:
                tilt_deg, tilt_dir = float(rng.uniform(0, ranges["tilt_max"])), float(rng.uniform(0, 2 * math.pi))
        elif layer == "low_friction":
            f_scale = float(rng.uniform(*per_family(ranges["low_f"], family)))
        elif layer == "composition":
            lateral_mm, lateral_dir = float(rng.uniform(0, ranges["comp_lateral_max"])), float(rng.uniform(0, 2 * math.pi))
            f_scale = float(rng.uniform(*per_family(ranges["comp_f"], family)))
            if split == "test-composition":  # unseen combination region (section 4)
                lateral_mm = float(rng.uniform(test_comp["lateral_min_mm"], test_comp["lateral_max_mm"]))
                f_scale = float(rng.uniform(*per_family(test_comp["friction_scale"], family)))
        ep["latent"] = {"lateral_mm": lateral_mm, "lateral_dir_rad": lateral_dir,
                        "tilt_deg": tilt_deg, "tilt_dir_rad": tilt_dir, "friction_scale": f_scale}
        g_eps.append(ep)
    # 5.2 same opening, different latent: first single-factor episode reuses start seed 0.
    g_eps[3]["initial_pose_seed"] = g_eps[0]["initial_pose_seed"]
    pair = f"{group_id}{tag}-pair-prefix"
    g_eps[0]["pair_ids"].append(pair)
    g_eps[3]["pair_ids"].append(pair)
    g_eps[3]["pair_divergence"] = "insert phase contact; only the hole pose differs"
    # 5.1 same system, different history: the three start-only episodes.
    for e in g_eps[:3]:
        e["pair_ids"].append(f"{group_id}{tag}-same-system")
    # 5.3 cross-group shared latent on the last composition episode.
    g_eps[-1]["latent"] = dict(shared_z[family])
    g_eps[-1]["latent"].update({"tilt_deg": 0.0, "tilt_dir_rad": 0.0})
    g_eps[-1]["pair_ids"].append(f"{family}{tag}-shared-z")
    # v2.1 (approved 2026-11-08): in the looser bores the low-friction layer almost always succeeds,
    # so e07/e08 become a direction pair: same start seed, same magnitude, hole offset +u vs -u.
    dp = config.get("direction_pair")
    if dp and family in dp["families"]:
        magnitude = float(direction_rng.uniform(*dp["lateral_mm"]))
        plus, minus = g_eps[6], g_eps[7]
        minus["initial_pose_seed"] = plus["initial_pose_seed"]
        pair = f"{group_id}{tag}-pair-direction"
        for e, direction in ((plus, 0.0), (minus, math.pi)):
            e["layer"] = "direction_pair"
            e["latent"] = {"lateral_mm": magnitude, "lateral_dir_rad": direction, "tilt_deg": 0.0,
                           "tilt_dir_rad": 0.0, "friction_scale": float(dp["friction_scale"])}
            e["pair_ids"].append(pair)
        minus["pair_divergence"] = "insert phase contact; only the sign of the u offset differs"
    return g_eps


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--freeze", action="store_true", help="refuse unless every range is calibrated")
    args = parser.parse_args()
    config = load_config(args.config)
    missing = pending(config)
    if args.freeze and missing:
        raise SystemExit(f"cannot freeze: pending calibration for {missing}")
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite {args.output}")
    per_group = int(config.get("episodes_per_group", len(LAYERS)))
    if per_group < len(LAYERS) or per_group % len(LAYERS):
        raise SystemExit(f"episodes_per_group must be a positive multiple of {len(LAYERS)}, got {per_group}")
    blocks = range(1, per_group // len(LAYERS) + 1)
    seed = config["seed"]
    rng = np.random.default_rng(seed)
    # Draft placeholders are deliberately the measured safe values, not guesses at the boundary.
    ranges = {
        "lateral_max": number(config["lateral_max_mm"], 0.25),
        "tilt_max": number(config["tilt_max_deg"], 0.10),
        "low_f": number(config["low_friction_scale"], [0.45, 0.75]),
        "comp_f": number(config["composition_friction_scale"], [0.55, 0.85]),
        "comp_lateral_max": number(config["composition_lateral_max_mm"], 0.25),
        "test_comp": number(config["test_composition"],
                            {"lateral_min_mm": 0.20, "lateral_max_mm": 0.25, "friction_scale": [0.55, 0.60]}),
    }
    shared_z = {block: shared_latents(rng if block == 1 else np.random.default_rng([seed, block]), ranges)
                for block in blocks}

    groups, episodes = [], []
    for family, fam in FAMILIES.items():
        splits = list(SPLITS_PER_FAMILY)
        order = rng.permutation(GROUPS_PER_FAMILY)
        for slot in range(GROUPS_PER_FAMILY):
            mu_s = float(rng.uniform(0.75, 0.95))
            params = {
                "family": family,
                "liner_inner_diameter_m": fam["liner_inner_diameter_m"],
                "friction_static": round(mu_s, 4),
                "friction_dynamic": round(mu_s * NOMINAL_MU_RATIO, 4),
                "tube_mass_kg": round(0.055 * float(rng.uniform(0.8, 1.2)), 5),
                "third_person_offset_m": [round(float(x), 4) for x in rng.uniform(-0.03, 0.03, 3)],
                "third_person_rotation_deg": [round(float(x), 3) for x in rng.uniform(-2.0, 2.0, 3)],
                "scene_seed": int(rng.integers(0, 2**31)),
                "robot_initial_joint_offset": "not_implemented",  # v2 3.2 item deferred; see protocol notes
            }
            group_hash = canonical_hash({**params, "prepared": fam["prepared"], "photo_scene": fam["photo_scene"]})
            group_id = f"v2-{family}-g{slot + 1:02d}"
            split = splits[int(order[slot])]
            groups.append({"system_group_id": group_id, "system_family_id": family, "split": split,
                           "group_hash_sha256": group_hash, "params": params,
                           "prepared_stage": fam["prepared"], "photo_scene": fam["photo_scene"]})
            key = name_hash(group_id)
            for block in blocks:
                if block == 1:  # v2.1: main stream; the direction pair has its own stream keyed by the group
                    block_rng, direction_rng = rng, np.random.default_rng([seed, key])
                else:
                    block_rng = direction_rng = np.random.default_rng([seed, key, block])
                episodes += sample_block(block_rng, direction_rng, group_id=group_id, family=family, split=split,
                                         block=block, shared_z=shared_z[block], ranges=ranges, config=config)

    group_by_id = {g["system_group_id"]: g for g in groups}
    args.output.mkdir(parents=True)
    (args.output / "cases").mkdir()
    for ep in episodes:
        g = group_by_id[ep["system_group_id"]]["params"]
        z = ep["latent"]
        case = {
            "case_id": ep["episode_id"].lower(),
            "family": ep["layer"],
            "repeat": 1,
            "translation_uv_m": [round(z["lateral_mm"] / 1000 * math.cos(z["lateral_dir_rad"]), 7),
                                 round(z["lateral_mm"] / 1000 * math.sin(z["lateral_dir_rad"]), 7)],
            "rotation_uv_deg": [round(z["tilt_deg"] * math.cos(z["tilt_dir_rad"]), 4),
                                round(z["tilt_deg"] * math.sin(z["tilt_dir_rad"]), 4)],
            "friction_static": round(g["friction_static"] * z["friction_scale"], 4),
            "friction_dynamic": round(g["friction_dynamic"] * z["friction_scale"], 4),
            "initial_pose_seed": ep["initial_pose_seed"],
            "tube_mass_kg": g["tube_mass_kg"],
        }
        ep["case_sha256"] = canonical_hash(case)
        (args.output / "cases" / f"{case['case_id']}.json").write_text(json.dumps(case, indent=2) + "\n")
    protocol = config.get("protocol") or ("v2.1" if config.get("direction_pair") else "v2")
    meta = {"protocol": protocol, "config": config, "draft": bool(missing), "pending_calibration": missing,
            "group_count": len(groups), "episode_count": len(episodes)}
    (args.output / "system_groups.json").write_text(json.dumps({"meta": meta, "groups": groups}, indent=2) + "\n")
    (args.output / "episodes.json").write_text(json.dumps({"meta": meta, "episodes": episodes}, indent=2) + "\n")
    print(json.dumps(meta))
    for split in ("train", "validation", "test-system", "test-composition"):
        fams = sorted({g["system_family_id"] for g in groups if g["split"] == split})
        print(split, sum(g["split"] == split for g in groups), "groups, families", fams)


if __name__ == "__main__":
    main()
