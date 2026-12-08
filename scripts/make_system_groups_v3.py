"""Generate the protocol-v3 system-group and episode manifests (docs/主线实验体系.md, "数据设计 v3").

  python scripts/make_system_groups_v3.py --config configs/system_groups_v3.json --output DIR

Groups are the protocol-v2 groups: three liner families (bore 22.40 / 22.55 / 22.70 mm), twelve
groups per family with their own friction, tube mass and camera jitter, split 8 train, 2
validation, 1 test-system and 1 test-composition per family. Episodes differ from v2 so that
the hole can only be located from the scripted touches (runner insertion_probe_v3):

  probe          hole offset uniform on the disk r <= hole_radius_mm, small random tilt,
                 per-episode friction scale; no offset-free layer.
  direction pair same start seed and friction, hole h and -h.
  prefix pair    same start seed and friction, hole (u, v) and (u, -v) with the first two
                 touches (on the u axis) out of reach for both, so the two episodes share the
                 evidence of touches 1-2 and separate from touch 3 on.
A held-out combination region (large offset in one sector together with low friction) never
appears in train, validation or test-system episodes; the test-composition groups draw all their
episodes from it.

Writes system_groups.json, episodes.json and cases/<episode>.json (runner case files). Blocks of
``block_size`` episodes are drawn from random streams keyed by group and block, so adding blocks
never changes earlier episodes. runlist.txt orders episodes block-major and then by episode
index across groups, so any finished prefix of a run covers every group and layer.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from make_system_groups_v2 import FAMILIES, GROUPS_PER_FAMILY, NOMINAL_MU_RATIO, SPLITS_PER_FAMILY, \
    canonical_hash, name_hash

LAYERS = ["probe"] * 6 + ["direction_pair"] * 2 + ["prefix_pair"] * 2


def in_heldout(r_mm: float, theta: float, f_scale: float, region: dict) -> bool:
    sector = math.radians(region["sector_half_width_deg"])
    centre = math.radians(region["sector_centre_deg"])
    d = (theta - centre + math.pi) % (2 * math.pi) - math.pi
    return (r_mm >= region["r_min_mm"] and abs(d) <= sector and
            region["friction_scale"][0] <= f_scale <= region["friction_scale"][1])


def draw_direction_pair(rng, config: dict) -> tuple[float, float, float, int]:
    """(r_mm, theta, friction scale, shared start seed) of a direction pair h / -h; neither
    hole lies in the held-out region."""
    region = config["heldout_composition"]
    f_lo, f_hi = config["friction_scale"]
    while True:
        r_mm = float(rng.uniform(*config["direction_pair_mm"]))
        theta = float(rng.uniform(0, 2 * math.pi))
        f_scale = float(rng.uniform(f_lo, f_hi))
        if not (in_heldout(r_mm, theta, f_scale, region) or in_heldout(r_mm, theta + math.pi, f_scale, region)):
            return r_mm, theta, f_scale, int(rng.integers(0, 2**31))


def draw_prefix_pair(rng, config: dict) -> tuple[float, float, float, int]:
    """(r_mm, theta, friction scale, shared start seed) of a prefix pair (u, v) / (u, -v); touches
    1-2 (on the u axis) stay out of reach for both, and neither hole lies in the held-out region."""
    region = config["heldout_composition"]
    f_lo, f_hi = config["friction_scale"]
    p = config["prefix_pair"]
    while True:
        hu = float(rng.uniform(-p["u_max_mm"], p["u_max_mm"]))
        hv = float(rng.uniform(*p["v_abs_mm"]))
        f_scale = float(rng.uniform(f_lo, f_hi))
        r_mm, theta = math.hypot(hu, hv), math.atan2(hv, hu)
        if not (in_heldout(r_mm, theta, f_scale, region) or in_heldout(r_mm, -theta, f_scale, region)):
            return r_mm, theta, f_scale, int(rng.integers(0, 2**31))


def runner_case(ep: dict, params: dict) -> dict:
    """The runner case file of one episode of a group with ``params``."""
    z = ep["latent"]
    return {
        "case_id": ep["episode_id"].lower(),
        "family": ep["layer"],
        "repeat": 1,
        "translation_uv_m": [round(z["lateral_mm"] / 1000 * math.cos(z["lateral_dir_rad"]), 7),
                             round(z["lateral_mm"] / 1000 * math.sin(z["lateral_dir_rad"]), 7)],
        "rotation_uv_deg": [round(z["tilt_deg"] * math.cos(z["tilt_dir_rad"]), 4),
                            round(z["tilt_deg"] * math.sin(z["tilt_dir_rad"]), 4)],
        "friction_static": round(params["friction_static"] * z["friction_scale"], 4),
        "friction_dynamic": round(params["friction_dynamic"] * z["friction_scale"], 4),
        "initial_pose_seed": ep["initial_pose_seed"],
        "tube_mass_kg": params["tube_mass_kg"],
    }


def sample_block(rng, *, group_id: str, split: str, block: int, config: dict) -> list[dict]:
    r_max = config["hole_radius_mm"]
    f_lo, f_hi = config["friction_scale"]
    region = config["heldout_composition"]
    first = (block - 1) * len(LAYERS)
    episodes = []

    def episode(index: int, layer: str, r_mm: float, theta: float, tilt: float, tilt_dir: float,
                f_scale: float, seed: int) -> dict:
        return {"episode_id": f"{group_id}-e{first + index + 1:02d}", "system_group_id": group_id,
                "split": split, "layer": layer, "block": block, "pair_ids": [],
                "initial_pose_seed": seed,
                "latent": {"lateral_mm": r_mm, "lateral_dir_rad": theta % (2 * math.pi),
                           "tilt_deg": tilt, "tilt_dir_rad": tilt_dir, "friction_scale": f_scale}}

    def free_sample():
        while True:
            r_mm = r_max * math.sqrt(float(rng.random()))
            theta = float(rng.uniform(0, 2 * math.pi))
            f_scale = float(rng.uniform(f_lo, f_hi))
            if not in_heldout(r_mm, theta, f_scale, region):
                return r_mm, theta, f_scale

    def heldout_sample():
        while True:
            r_mm = float(np.sqrt(rng.uniform(region["r_min_mm"] ** 2, r_max ** 2)))
            half = math.radians(region["sector_half_width_deg"])
            theta = math.radians(region["sector_centre_deg"]) + float(rng.uniform(-half, half))
            f_scale = float(rng.uniform(*region["friction_scale"]))
            if in_heldout(r_mm, theta, f_scale, region):
                return r_mm, theta, f_scale

    tilt_max = config["tilt_max_deg"]
    if split == "test-composition":
        for index in range(len(LAYERS)):
            r_mm, theta, f_scale = heldout_sample()
            episodes.append(episode(index, "heldout_composition", r_mm, theta, float(rng.uniform(0, tilt_max)),
                                    float(rng.uniform(0, 2 * math.pi)), f_scale, int(rng.integers(0, 2**31))))
        return episodes

    for index in range(6):
        r_mm, theta, f_scale = free_sample()
        episodes.append(episode(index, "probe", r_mm, theta, float(rng.uniform(0, tilt_max)),
                                float(rng.uniform(0, 2 * math.pi)), f_scale, int(rng.integers(0, 2**31))))
    r_mm, theta, f_scale, seed = draw_direction_pair(rng, config)
    pair = f"{group_id}-b{block}-pair-direction"
    for index, angle in ((6, theta), (7, theta + math.pi)):
        ep = episode(index, "direction_pair", r_mm, angle, 0.0, 0.0, f_scale, seed)
        ep["pair_ids"].append(pair)
        episodes.append(ep)
    episodes[-1]["pair_divergence"] = "every touch; only the sign of the hole offset differs"
    r_mm, theta, f_scale, seed = draw_prefix_pair(rng, config)
    pair = f"{group_id}-b{block}-pair-prefix"
    for index, angle in ((8, theta), (9, -theta)):
        ep = episode(index, "prefix_pair", r_mm, angle, 0.0, 0.0, f_scale, seed)
        ep["pair_ids"].append(pair)
        episodes.append(ep)
    episodes[-1]["pair_divergence"] = "touch 3 (+v) and touch 4 (-v); touches 1-2 identical by symmetry"
    return episodes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite {args.output}")
    seed = config["seed"]
    blocks = range(1, config["blocks"] + 1)
    rng = np.random.default_rng(seed)

    groups, episodes = [], []
    for family, fam in FAMILIES.items():
        order = rng.permutation(GROUPS_PER_FAMILY)
        for slot in range(GROUPS_PER_FAMILY):
            mu_s = float(rng.uniform(*config["group_mu_static"]))
            params = {
                "family": family,
                "liner_inner_diameter_m": fam["liner_inner_diameter_m"],
                "friction_static": round(mu_s, 4),
                "friction_dynamic": round(mu_s * NOMINAL_MU_RATIO, 4),
                "tube_mass_kg": round(0.055 * float(rng.uniform(0.8, 1.2)), 5),
                "third_person_offset_m": [round(float(x), 4) for x in rng.uniform(-0.03, 0.03, 3)],
                "third_person_rotation_deg": [round(float(x), 3) for x in rng.uniform(-2.0, 2.0, 3)],
                "scene_seed": int(rng.integers(0, 2**31)),
            }
            group_id = f"v3-{family}-g{slot + 1:02d}"
            split = SPLITS_PER_FAMILY[int(order[slot])]
            groups.append({"system_group_id": group_id, "system_family_id": family, "split": split,
                           "group_hash_sha256": canonical_hash({**params, "prepared": fam["prepared"]}),
                           "params": params, "prepared_stage": fam["prepared"], "photo_scene": fam["photo_scene"]})
            for block in blocks:
                block_rng = np.random.default_rng([seed, name_hash(group_id), block])
                episodes += sample_block(block_rng, group_id=group_id, split=split, block=block, config=config)

    group_by_id = {g["system_group_id"]: g for g in groups}
    args.output.mkdir(parents=True)
    (args.output / "cases").mkdir()
    for ep in episodes:
        case = runner_case(ep, group_by_id[ep["system_group_id"]]["params"])
        ep["case_sha256"] = canonical_hash(case)
        (args.output / "cases" / f"{case['case_id']}.json").write_text(json.dumps(case, indent=2) + "\n")
    order = sorted(episodes, key=lambda ep: (ep["block"], ep["episode_id"].rsplit("-e", 1)[1], ep["episode_id"]))
    (args.output / "runlist.txt").write_text("".join(
        f"{ep['episode_id'].lower()} {group_by_id[ep['system_group_id']]['prepared_stage']}\n" for ep in order))
    meta = {"protocol": "v3", "config": config, "group_count": len(groups), "episode_count": len(episodes)}
    (args.output / "system_groups.json").write_text(json.dumps({"meta": meta, "groups": groups}, indent=2) + "\n")
    (args.output / "episodes.json").write_text(json.dumps({"meta": meta, "episodes": episodes}, indent=2) + "\n")
    print(json.dumps(meta))
    for split in ("train", "validation", "test-system", "test-composition"):
        n = sum(ep["split"] == split for ep in episodes)
        print(split, sum(g["split"] == split for g in groups), "groups,", n, "episodes")


if __name__ == "__main__":
    main()
