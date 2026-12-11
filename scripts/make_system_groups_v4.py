"""Generate the protocol-v4 episode manifest: C2 rotor multi-hole data (reports/mainline/C2rotor/设计.md).

  python scripts/make_system_groups_v4.py --config configs/system_groups_v4.json \
      --base data/system-groups-v3-20261207 --output DIR

The physical system groups are the protocol-v3 groups of ``--base`` (same parameters, prepared stages
and splits), renamed v4-... Episodes run with scripts/p_layer_v3/make_rotor_runner.py: four touches
at rotor hole A (-45 deg), four at hole B (+45 deg), the insertion at hole C (the original hole). The
hidden state of an episode is a rigid motion of the rotor, a turn theta about its axis and a
horizontal shift t, plus a friction scale. Per group and block (15 episodes):

  probe          9: t uniform on the disk |t| <= shift_max_mm, theta uniform on +-turn_max_deg,
                 rejected unless every hole's mouth offset is <= hole_offset_max_mm;
  direction pair 2: (t, theta) and (-t, -theta), same start seed and friction;
  prefix pair    2 x 2: the same mouth offset at A from two splits of shift and turn (turns at least
                 min_turn_difference_deg apart), same start seed and friction. The touches at A meet
                 the same mouth (A's axis direction differs by the turn difference times sin 35.9 deg);
                 at B the mouths differ by about 1.4 mm per degree of turn difference.

A held-out combination (a large positive turn together with low friction) never appears in train,
validation or test-system episodes; the test-composition groups draw all their episodes from it.
Blocks are drawn from random streams keyed by group and block; runlist.txt orders episodes block-major
and then by episode index across groups, so any finished prefix covers every group.
Writes system_groups.json, episodes.json, cases/<episode>.json and runlist.txt.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from make_system_groups_v2 import canonical_hash, name_hash

sys.path.insert(0, str(Path(__file__).resolve().parent / "p_layer_v3"))
from rotor_probe import mouth_offset, rotor_geometry  # noqa: E402  (scripts/p_layer_v3)

LAYERS = ["probe"] * 9 + ["direction_pair"] * 2 + ["prefix_pair"] * 4
HOLES = ("A", "B", "C")


def hole_offsets(geo: dict, shift_mm: np.ndarray, turn_deg: float) -> dict[str, np.ndarray]:
    shift = np.r_[shift_mm, 0.0] / 1000
    return {hole: mouth_offset(geo, hole, shift, turn_deg) * 1000 for hole in HOLES}


def valid(geo: dict, shift_mm: np.ndarray, turn_deg: float, config: dict) -> bool:
    return (float(np.linalg.norm(shift_mm)) <= config["shift_max_mm"] + 1e-12 and abs(turn_deg) <= config["turn_max_deg"]
            and all(np.linalg.norm(o) <= config["hole_offset_max_mm"] for o in hole_offsets(geo, shift_mm, turn_deg).values()))


def in_heldout(turn_deg: float, f_scale: float, region: dict) -> bool:
    return (region["turn_deg"][0] <= turn_deg <= region["turn_deg"][1] and
            region["friction_scale"][0] <= f_scale <= region["friction_scale"][1])


def disk(rng, radius: float) -> np.ndarray:
    r, phi = radius * math.sqrt(float(rng.random())), float(rng.uniform(0, 2 * math.pi))
    return np.array([r * math.cos(phi), r * math.sin(phi)])


def draw_prefix_pair(rng, geo: dict, config: dict) -> tuple[np.ndarray, float, np.ndarray, float, float]:
    """Two shift/turn splits with the same mouth offset at hole A (turns at least
    min_turn_difference_deg apart), both valid and outside the held-out combination, one friction."""
    region, (f_lo, f_hi) = config["heldout_composition"], config["friction_scale"]

    def a_turn(turn: float) -> np.ndarray:  # hole A's mouth offset from a pure turn, mm
        return mouth_offset(geo, "A", np.zeros(3), turn)[:2] * 1000

    while True:
        f_scale = float(rng.uniform(f_lo, f_hi))
        turn1 = float(rng.uniform(-config["turn_max_deg"], config["turn_max_deg"]))
        turn2 = float(rng.uniform(-config["turn_max_deg"], config["turn_max_deg"]))
        if abs(turn1 - turn2) < config["prefix_pair"]["min_turn_difference_deg"]:
            continue
        shift1 = disk(rng, config["shift_max_mm"])
        shift2 = shift1 + a_turn(turn1) - a_turn(turn2)
        if (valid(geo, shift1, turn1, config) and valid(geo, shift2, turn2, config) and
                not in_heldout(turn1, f_scale, region) and not in_heldout(turn2, f_scale, region)):
            return shift1, turn1, shift2, turn2, f_scale


def sample_block(rng, geo: dict, *, group_id: str, split: str, block: int, config: dict) -> list[dict]:
    region = config["heldout_composition"]
    f_lo, f_hi = config["friction_scale"]
    first = (block - 1) * len(LAYERS)
    episodes = []

    def episode(index: int, layer: str, shift_mm: np.ndarray, turn_deg: float, f_scale: float, seed: int) -> dict:
        offsets = hole_offsets(geo, shift_mm, turn_deg)
        return {"episode_id": f"{group_id}-e{first + index + 1:02d}", "system_group_id": group_id, "split": split,
                "layer": layer, "block": block, "pair_ids": [], "initial_pose_seed": seed,
                "latent": {"rotor_turn_deg": round(turn_deg, 6), "rotor_shift_mm": [round(float(x), 6) for x in shift_mm],
                           "friction_scale": f_scale,
                           "hole_offset_uv_mm": {h: [round(float(offsets[h] @ geo["holes"][h]["u"]), 6),
                                                     round(float(offsets[h] @ geo["holes"][h]["v"]), 6)] for h in HOLES}}}

    def free(heldout: bool = False) -> tuple[np.ndarray, float, float]:
        while True:
            shift = disk(rng, config["shift_max_mm"])
            if heldout:
                turn, f_scale = float(rng.uniform(*region["turn_deg"])), float(rng.uniform(*region["friction_scale"]))
            else:
                turn, f_scale = float(rng.uniform(-config["turn_max_deg"], config["turn_max_deg"])), float(rng.uniform(f_lo, f_hi))
            if valid(geo, shift, turn, config) and in_heldout(turn, f_scale, region) == heldout:
                return shift, turn, f_scale

    if split == "test-composition":
        for index in range(len(LAYERS)):
            shift, turn, f_scale = free(heldout=True)
            episodes.append(episode(index, "heldout_composition", shift, turn, f_scale, int(rng.integers(0, 2**31))))
        return episodes

    for index in range(9):
        shift, turn, f_scale = free()
        episodes.append(episode(index, "probe", shift, turn, f_scale, int(rng.integers(0, 2**31))))
    while True:  # direction pair: every offset mirrored
        shift, turn, f_scale = free()
        if valid(geo, -shift, -turn, config) and not in_heldout(-turn, f_scale, region):
            break
    seed, pair = int(rng.integers(0, 2**31)), f"{group_id}-b{block}-pair-direction"
    for index, sign in ((9, 1.0), (10, -1.0)):
        ep = episode(index, "direction_pair", sign * shift, sign * turn, f_scale, seed)
        ep["pair_ids"].append(pair)
        episodes.append(ep)
    episodes[-1]["pair_divergence"] = "every touch; the rotor motion is mirrored"

    for k in range(2):  # prefix pairs: the same mouth offset at A from two shift/turn splits
        shift1, turn1, shift2, turn2, f_scale = draw_prefix_pair(rng, geo, config)
        seed, pair_id = int(rng.integers(0, 2**31)), f"{group_id}-b{block}-p{k + 1}-pair-prefix"
        for index, (shift, turn) in ((11 + 2 * k, (shift1, turn1)), (12 + 2 * k, (shift2, turn2))):
            ep = episode(index, "prefix_pair", shift, turn, f_scale, seed)
            ep["pair_ids"].append(pair_id)
            episodes.append(ep)
        episodes[-1]["pair_divergence"] = "touches 1-4 (hole A) meet the same mouth; touches 5-8 (hole B) differ"
    return episodes


def runner_case(ep: dict, params: dict) -> dict:
    z = ep["latent"]
    return {
        "case_id": ep["episode_id"].lower(), "family": ep["layer"], "repeat": 1,
        "translation_uv_m": [0.0, 0.0], "rotation_uv_deg": [0.0, 0.0],
        "friction_static": round(params["friction_static"] * z["friction_scale"], 4),
        "friction_dynamic": round(params["friction_dynamic"] * z["friction_scale"], 4),
        "initial_pose_seed": ep["initial_pose_seed"], "tube_mass_kg": params["tube_mass_kg"],
        "rotor_shift_xy_m": [round(x / 1000, 9) for x in z["rotor_shift_mm"]], "rotor_turn_deg": z["rotor_turn_deg"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True, help="protocol-v3 manifest directory (system_groups.json)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite {args.output}")
    base = json.loads((args.base / "system_groups.json").read_text())["groups"]
    geo = rotor_geometry()
    groups, episodes = [], []
    for g in base:
        if not g["system_group_id"].startswith("v3-"):
            raise SystemExit(f"unexpected base group {g['system_group_id']}")
        group_id = "v4-" + g["system_group_id"][3:]
        groups.append({**g, "system_group_id": group_id, "base_group_id": g["system_group_id"]})
        for block in range(1, config["blocks"] + 1):
            block_rng = np.random.default_rng([config["seed"], name_hash(group_id), block])
            episodes += sample_block(block_rng, geo, group_id=group_id, split=g["split"], block=block, config=config)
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
    meta = {"protocol": "v4", "config": config, "base": str(args.base), "group_count": len(groups),
            "episode_count": len(episodes)}
    (args.output / "system_groups.json").write_text(json.dumps({"meta": meta, "groups": groups}, indent=2) + "\n")
    (args.output / "episodes.json").write_text(json.dumps({"meta": meta, "episodes": episodes}, indent=2) + "\n")
    print(json.dumps({k: v for k, v in meta.items() if k != "config"}))
    for split in ("train", "validation", "test-system", "test-composition"):
        eps = [ep for ep in episodes if ep["split"] == split]
        c = [math.hypot(*ep["latent"]["hole_offset_uv_mm"]["C"]) for ep in eps]
        print(f"{split:17s} {sum(g['split'] == split for g in groups):2d} groups, {len(eps):3d} episodes, "
              f"C offset mm median {np.median(c):.2f} max {max(c):.2f}, "
              f"pairs {len({p for ep in eps for p in ep['pair_ids']})}")


if __name__ == "__main__":
    main()
