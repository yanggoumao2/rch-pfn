"""Generate the protocol-v5 (V5-N1) manifests: main set, out-of-range dev set and pilot (configs/labutopia/v5).

  python scripts/make_system_groups_v5.py --config configs/labutopia/v5/system_groups_v5.json \
      --output data/system-groups-v5-YYYYMMDD [--dev data/system-groups-v5dev-YYYYMMDD] \
      [--pilot data/system-groups-v5pilot-YYYYMMDD] [--layout train-A-D|train-A-E]

V5-N1: the rotor multi-hole episodes of v4 (touches at holes A and B, insertion at C) with an unknown
and widened liner clearance. Seven liner families A-G differ only in the bore; all have the same 26 mm
outer wall and 0.6 mm mouth chamfer (LabUtopia override layers under the config's asset_root, built by
configs/labutopia/v5/build_family_layers_v5.py; reviewer C-1). The layout (config "layout", or
--layout) picks the training families (small clearances) and the out-of-range families, tested only,
under the importer's test-composition split (split_meaning: out_of_range_clearance; v5 has no turn x
friction held-out test). The runner is the v4 rotor runner built with 1.2 mm touch offsets.

Groups: training families get per_train_family groups per split, out-of-range families
ood_test_groups_per_family test groups in the main manifest and ood_dev_groups_per_family groups in
the separate dev manifest (--dev; gates and debugging only, never scored, own data directory).
Group parameters (friction, tube mass, camera jitter, scene seed) are drawn as in
make_system_groups_v3 from one stream seeded by the config seed, families in config order, main
groups before dev groups. Episodes: one v4 block per group, drawn by make_system_groups_v4.sample_block
with the config's episode distribution (the v4 one) as for a test-system group, from the stream
(seed, group, block), then labelled with the group's split. Every episode also records its family's
bore, radial clearance (bore minus the tube's effective diameter 21.91 mm, halved; diagnose r3), the
expected knee of the push reading (clearance + 0.73 mm, reference only) and the touch offsets.

--pilot writes the pilot: per family (all seven) one probe episode per pilot role (one small: holes A
and B offsets <= 0.4 mm; two large: both >= 1.0 mm), from the stream (seed, group, pilot stream block);
ids <group>-sNN. No test system is touched before unblinding (reviewer 审-design-C2 P-1): a training
family's pilot uses its first training group (by id), an out-of-range family its first dev group (d01). Pilot episodes never enter training or
evaluation.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from make_system_groups_v2 import NOMINAL_MU_RATIO, canonical_hash, name_hash
from make_system_groups_v4 import disk, hole_offsets, in_heldout, runner_case, sample_block, valid

sys.path.insert(0, str(Path(__file__).resolve().parent / "p_layer_v3"))
from rotor_probe import rotor_geometry  # noqa: E402  (scripts/p_layer_v3)

SPLITS = ("train", "validation", "test-system", "test-composition")
HOLES = ("A", "B", "C")


def family_record(config: dict, family: str) -> dict:
    fam = config["families"][family]
    clearance = (fam["liner_inner_diameter_m"] * 1000 - config["tube_effective_od_mm"]) / 2
    return {"family": family, "liner_inner_diameter_m": fam["liner_inner_diameter_m"],
            "radial_clearance_mm": round(clearance, 4), "expected_knee_mm": round(clearance + config["knee_offset_mm"], 4),
            "touch_uv_mm": config["touch_uv_mm"]}


def layout_of(config: dict, name: str | None = None) -> dict:
    name = name or config["layout"]
    layout = config["layouts"][name]
    if set(layout["train_families"]) & set(layout["ood_families"]) or \
            set(layout["train_families"]) | set(layout["ood_families"]) != set(config["families"]):
        raise SystemExit(f"layout {name}: every family must be either training or out of range")
    return {**layout, "name": name}


def family_splits(config: dict, layout: dict, family: str, dev: bool) -> list[str]:
    if family in layout["train_families"]:
        return [] if dev else [s for s in SPLITS for _ in range(layout["per_train_family"].get(s, 0))]
    count = layout["ood_dev_groups_per_family" if dev else "ood_test_groups_per_family"]
    return ["test-composition"] * count


def prepared(config: dict, family: str, name: str = "prepared") -> str:
    return f"{config['asset_root']}/{config['families'][family]['asset']}/{name}.usda"


def make_groups(config: dict, layout: dict) -> tuple[list[dict], list[dict]]:
    """(main groups, dev groups), one parameter stream in config family order, main before dev."""
    rng = np.random.default_rng(config["seed"])
    out: dict[bool, list[dict]] = {False: [], True: []}
    for dev in (False, True):
        for family, fam in config["families"].items():
            splits = family_splits(config, layout, family, dev)
            order = rng.permutation(len(splits))
            for slot in range(len(splits)):
                mu_s = float(rng.uniform(*config["group_mu_static"]))
                params = {
                    "family": family,
                    "liner_inner_diameter_m": fam["liner_inner_diameter_m"],
                    "liner_outer_diameter_m": config["liner_outer_diameter_m"],
                    "friction_static": round(mu_s, 4),
                    "friction_dynamic": round(mu_s * NOMINAL_MU_RATIO, 4),
                    "tube_mass_kg": round(0.055 * float(rng.uniform(0.8, 1.2)), 5),
                    "third_person_offset_m": [round(float(x), 4) for x in rng.uniform(-0.03, 0.03, 3)],
                    "third_person_rotation_deg": [round(float(x), 3) for x in rng.uniform(-2.0, 2.0, 3)],
                    "scene_seed": int(rng.integers(0, 2**31)),
                }
                gid = f"v5-{family}-{'d' if dev else 'g'}{slot + 1:02d}"
                out[dev].append({"system_group_id": gid, "system_family_id": family, "split": splits[int(order[slot])],
                                 "family_role": "train" if family in layout["train_families"] else "out-of-range",
                                 "group_hash_sha256": canonical_hash({**params, "prepared": prepared(config, family)}),
                                 "params": params, "prepared_stage": prepared(config, family),
                                 "photo_scene": prepared(config, family, "photo-scene")})
    ids = [g["system_group_id"] for g in out[False] + out[True]]
    if len(set(ids)) != len(ids):
        raise AssertionError("group ids collide")
    return out[False], out[True]


def main_episodes(geo: dict, groups: list[dict], config: dict) -> list[dict]:
    episodes = []
    for g in groups:
        rng = np.random.default_rng([config["seed"], name_hash(g["system_group_id"]), 1])
        eps = sample_block(rng, geo, group_id=g["system_group_id"], split="test-system", block=1, config=config["episodes"])
        for ep in eps:
            ep["split"] = g["split"]
            ep.update(family_record(config, g["system_family_id"]))
        episodes += eps
    return episodes


def pilot_episode(rng, geo: dict, group: dict, index: int, role: str, config: dict) -> dict:
    """A probe episode (v4 probe distribution) whose hole A and B offsets meet the role's bound."""
    dist, bound = config["episodes"], config["pilot"]["per_role"][role]
    region, (f_lo, f_hi) = dist["heldout_composition"], dist["friction_scale"]
    for _ in range(200000):
        shift = disk(rng, dist["shift_max_mm"])
        turn, f_scale = float(rng.uniform(-dist["turn_max_deg"], dist["turn_max_deg"])), float(rng.uniform(f_lo, f_hi))
        if not valid(geo, shift, turn, dist) or in_heldout(turn, f_scale, region):
            continue
        offsets = hole_offsets(geo, shift, turn)
        uv = {h: [float(offsets[h] @ geo["holes"][h]["u"]), float(offsets[h] @ geo["holes"][h]["v"])] for h in HOLES}
        ab = [math.hypot(*uv[h]) for h in ("A", "B")]  # in each hole's own u/v plane, where the touches act
        if (max(ab) <= bound["max_offset_mm"]) if role == "small" else (min(ab) >= bound["min_offset_mm"]):
            gid = group["system_group_id"]
            return {"episode_id": f"{gid}-s{index:02d}", "system_group_id": gid, "split": group["split"],
                    "layer": "pilot_probe", "pilot_role": role, "block": config["pilot"]["stream_block"], "pair_ids": [],
                    "initial_pose_seed": int(rng.integers(0, 2**31)),
                    "latent": {"rotor_turn_deg": round(turn, 6), "rotor_shift_mm": [round(float(x), 6) for x in shift],
                               "friction_scale": f_scale,
                               "hole_offset_uv_mm": {h: [round(x, 6) for x in uv[h]] for h in HOLES}},
                    **family_record(config, group["system_family_id"])}
    raise RuntimeError(f"no {role} pilot episode found for {group['system_group_id']}")


def pilot_group(family: str, groups: list[dict], dev_groups: list[dict], layout: dict) -> dict:
    """A training group of a training family, the first dev group of an out-of-range one; never a test group."""
    pool = [g for g in groups if g["split"] == "train"] if family in layout["train_families"] else dev_groups
    return min((g for g in pool if g["system_family_id"] == family), key=lambda g: g["system_group_id"])


def pilot_episodes(geo: dict, groups: list[dict], dev_groups: list[dict], config: dict, layout: dict) -> list[dict]:
    out = []
    for family in config["families"]:
        group = pilot_group(family, groups, dev_groups, layout)
        rng = np.random.default_rng([config["seed"], name_hash(group["system_group_id"]), config["pilot"]["stream_block"]])
        out += [pilot_episode(rng, geo, group, k + 1, role, config) for k, role in enumerate(config["pilot"]["roles"])]
    return out


def write(output: Path, meta: dict, groups: list[dict], episodes: list[dict], index_sep: str) -> None:
    group_by_id = {g["system_group_id"]: g for g in groups}
    output.mkdir(parents=True)
    (output / "cases").mkdir()
    for ep in episodes:
        case = runner_case(ep, group_by_id[ep["system_group_id"]]["params"])
        ep["case_sha256"] = canonical_hash(case)
        (output / "cases" / f"{case['case_id']}.json").write_text(json.dumps(case, indent=2) + "\n")
    order = sorted(episodes, key=lambda ep: (ep["block"], ep["episode_id"].rsplit(index_sep, 1)[1], ep["episode_id"]))
    (output / "runlist.txt").write_text("".join(
        f"{ep['episode_id'].lower()} {group_by_id[ep['system_group_id']]['prepared_stage']}\n" for ep in order))
    meta = {**meta, "group_count": len(groups), "episode_count": len(episodes)}
    (output / "system_groups.json").write_text(json.dumps({"meta": meta, "groups": groups}, indent=2) + "\n")
    (output / "episodes.json").write_text(json.dumps({"meta": meta, "episodes": episodes}, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dev", type=Path, help="also write the out-of-range development manifest here")
    parser.add_argument("--pilot", type=Path, help="also write the pilot manifest here")
    parser.add_argument("--layout", help="override the config's layout")
    args = parser.parse_args()
    for path in (args.output, args.dev, args.pilot):
        if path is not None and path.exists():
            raise SystemExit(f"refusing to overwrite {path}")
    config = json.loads(args.config.read_text())
    if config.get("protocol") != "v5" or config["split_meaning"].get("test-composition") != "out_of_range_clearance":
        raise SystemExit("not a protocol-v5 config (test-composition must mean out_of_range_clearance)")
    layout = layout_of(config, args.layout)
    geo = rotor_geometry()
    groups, dev_groups = make_groups(config, layout)
    meta = {"protocol": "v5", "layout": layout["name"], "split_meaning": config["split_meaning"], "config": config}
    episodes = main_episodes(geo, groups, config)
    write(args.output, {**meta, "manifest": "main"}, groups, episodes, "-e")
    print(json.dumps({"protocol": "v5", "layout": layout["name"], "groups": len(groups), "episodes": len(episodes)}))
    for split in SPLITS:
        eps = [ep for ep in episodes if ep["split"] == split]
        c = [math.hypot(*ep["latent"]["hole_offset_uv_mm"]["C"]) for ep in eps]
        print(f"{split:17s} {sum(g['split'] == split for g in groups):2d} groups, {len(eps):3d} episodes, "
              f"families {dict(sorted(Counter(ep['family'] for ep in eps).items()))}, "
              f"C offset mm median {np.median(c):.2f} max {max(c):.2f}")
    if args.dev is not None:
        dev = main_episodes(geo, dev_groups, config)
        write(args.dev, {**meta, "manifest": "out_of_range_dev", "main_manifest": str(args.output)}, dev_groups, dev, "-e")
        print(f"dev {len(dev_groups)} groups, {len(dev)} episodes, families {dict(sorted(Counter(e['family'] for e in dev).items()))}")
    if args.pilot is not None:
        pilot = pilot_episodes(geo, groups, dev_groups, config, layout)
        write(args.pilot, {**meta, "manifest": "pilot", "main_manifest": str(args.output)}, groups + dev_groups, pilot, "-s")
        for ep in pilot:
            ab = [math.hypot(*ep["latent"]["hole_offset_uv_mm"][h]) for h in ("A", "B")]
            print(f"pilot {ep['episode_id']:20s} {ep['pilot_role']:5s} clearance {ep['radial_clearance_mm']:.3f} "
                  f"knee {ep['expected_knee_mm']:.2f} |A| {ab[0]:.2f} |B| {ab[1]:.2f}")


if __name__ == "__main__":
    main()
