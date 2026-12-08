"""Extend the protocol-v3 evaluation splits; training episodes stay as they are.

  python scripts/make_system_groups_v3_ext.py --base data/system-groups-v3-20261207 \
      --config configs/system_groups_v3_ext.json --output EXT_DIR --combined COMBINED_DIR

Round 4 left two evaluation gaps (reports/mainline/R4/结果说明.md, next steps 4 and 5):

  pairs  C2 was scored on 6 validation and 3 test-system pairs of each kind. Every validation
         and test-system group gets more direction pairs (h, -h) and prefix pairs ((u, v), (u, -v)),
         drawn with the base generator's own draws (make_system_groups_v3.draw_direction_pair,
         draw_prefix_pair) and the base manifest's config, so they pool with the base pairs.
  mid    Nominal insertion failed on 29 of the 30 test-composition episodes, so success scores
         there rested on one positive. Every test-composition group gets a block in the held-out
         sector and friction band with an offset just below the held-out radius (layer
         mid_composition). The offset range comes from train and validation episodes only: in the
         +u sector nominal insertion succeeds on about a third of them at 0.6-1.1 mm and on almost
         none from 1.1 mm. These episodes are not a held-out combination (the training split holds
         a few episodes in this cell); they are reported apart from the held-out ones.

Each addition draws from its own random stream keyed by the base seed, the group and a block
number the base manifest does not use. Episode ids get their own letters (pNN pairs, mNN mid) so
they never collide with the base eNN ids, also after the base grows by blocks.

--output gets the extension alone (system_groups.json, episodes.json, cases/, runlist.txt) for a
P-layer directory; runlist.txt goes round-robin over groups and keeps pair partners together, so a
finished prefix covers every group. --combined gets the base validation and test episodes together
with the extension, no training episodes, for import-system-groups (with both layers' runs) and
mainline_eval.py --groups.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from make_system_groups_v2 import canonical_hash, name_hash
from make_system_groups_v3 import draw_direction_pair, draw_prefix_pair, in_heldout, runner_case


def episode(group: dict, short: str, layer: str, block: int, r_mm: float, theta: float, tilt: float,
            tilt_dir: float, f_scale: float, seed: int) -> dict:
    return {"episode_id": f"{group['system_group_id']}-{short}", "system_group_id": group["system_group_id"],
            "split": group["split"], "layer": layer, "block": block, "pair_ids": [], "initial_pose_seed": seed,
            "latent": {"lateral_mm": r_mm, "lateral_dir_rad": theta % (2 * math.pi), "tilt_deg": tilt,
                       "tilt_dir_rad": tilt_dir, "friction_scale": f_scale}}


def pair_block(rng, group: dict, base_config: dict, spec: dict) -> list[dict]:
    """``direction_pairs`` direction pairs, then ``prefix_pairs`` prefix pairs, ids p01, p02, ..."""
    gid, block, out = group["system_group_id"], spec["stream_block"], []
    kinds = [("direction", draw_direction_pair)] * spec["direction_pairs"] + [("prefix", draw_prefix_pair)] * spec["prefix_pairs"]
    counts = {"direction": 0, "prefix": 0}
    for kind, draw in kinds:
        r_mm, theta, f_scale, seed = draw(rng, base_config)
        counts[kind] += 1
        pair = f"{gid}-x{counts[kind]}-pair-{kind}"
        partner = theta + math.pi if kind == "direction" else -theta
        for angle in (theta, partner):
            ep = episode(group, f"p{len(out) + 1:02d}", f"{kind}_pair", block, r_mm, angle, 0.0, 0.0, f_scale, seed)
            ep["pair_ids"].append(pair)
            out.append(ep)
    return out


def mid_block(rng, group: dict, base_config: dict, spec: dict) -> list[dict]:
    """``episodes`` episodes, offset uniform over the annulus r_mm in the sector, ids m01, m02, ..."""
    r_lo, r_hi = spec["r_mm"]
    centre, half = math.radians(spec["sector_centre_deg"]), math.radians(spec["sector_half_width_deg"])
    out = []
    for index in range(spec["episodes"]):
        r_mm = float(np.sqrt(rng.uniform(r_lo ** 2, r_hi ** 2)))
        theta = centre + float(rng.uniform(-half, half))
        f_scale = float(rng.uniform(*spec["friction_scale"]))
        tilt, tilt_dir = float(rng.uniform(0, spec["tilt_max_deg"])), float(rng.uniform(0, 2 * math.pi))
        seed = int(rng.integers(0, 2**31))
        if in_heldout(r_mm, theta, f_scale, base_config["heldout_composition"]):
            raise AssertionError("a mid_composition episode fell in the held-out region")
        out.append(episode(group, f"m{index + 1:02d}", "mid_composition", spec["stream_block"], r_mm, theta, tilt,
                           tilt_dir, f_scale, seed))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", type=Path, required=True, help="base protocol-v3 manifest directory")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--combined", type=Path, required=True)
    args = parser.parse_args()
    for path in (args.output, args.combined):
        if path.exists():
            raise SystemExit(f"refusing to overwrite {path}")
    config = json.loads(args.config.read_text())
    base_groups = json.loads((args.base / "system_groups.json").read_text())
    base_eps = json.loads((args.base / "episodes.json").read_text())
    base_config = base_eps["meta"]["config"]
    if base_config.get("protocol") != "v3":
        raise SystemExit("the base manifest is not protocol v3")
    used_blocks = {ep["block"] for ep in base_eps["episodes"]}
    seed = base_config["seed"]

    per_group = []
    for group in base_groups["groups"]:
        eps = []
        for name, build in (("pairs", pair_block), ("mid", mid_block)):
            spec = config[name]
            if group["split"] not in spec["splits"]:
                continue
            if spec["stream_block"] in used_blocks:
                raise SystemExit(f"stream block {spec['stream_block']} is used by the base manifest")
            rng = np.random.default_rng([seed, name_hash(group["system_group_id"]), spec["stream_block"]])
            eps += build(rng, group, base_config, spec)
        if eps:
            per_group.append((group, eps))
    episodes = [ep for _, eps in per_group for ep in eps]
    base_ids = {ep["episode_id"] for ep in base_eps["episodes"]}
    ids = [ep["episode_id"] for ep in episodes]
    if len(set(ids)) != len(ids) or base_ids & set(ids):
        raise AssertionError("episode ids collide")

    group_by_id = {g["system_group_id"]: g for g in base_groups["groups"]}
    args.output.mkdir(parents=True)
    (args.output / "cases").mkdir()
    for ep in episodes:
        case = runner_case(ep, group_by_id[ep["system_group_id"]]["params"])
        ep["case_sha256"] = canonical_hash(case)
        (args.output / "cases" / f"{case['case_id']}.json").write_text(json.dumps(case, indent=2) + "\n")
    order = sorted(((index, group["system_group_id"], ep) for group, eps in per_group for index, ep in enumerate(eps)),
                   key=lambda item: (item[0], item[1]))
    (args.output / "runlist.txt").write_text("".join(
        f"{ep['episode_id'].lower()} {group_by_id[ep['system_group_id']]['prepared_stage']}\n" for _, _, ep in order))
    meta = {"protocol": "v3-ext", "config": config, "base": str(args.base), "base_config": base_config,
            "base_episodes_sha256": canonical_hash(base_eps), "group_count": len(per_group), "episode_count": len(episodes)}
    (args.output / "system_groups.json").write_text(json.dumps({"meta": meta, "groups": base_groups["groups"]}, indent=2) + "\n")
    (args.output / "episodes.json").write_text(json.dumps({"meta": meta, "episodes": episodes}, indent=2) + "\n")

    kept = [ep for ep in base_eps["episodes"] if ep["split"] != "train"] + episodes
    combined_meta = {**meta, "protocol": "v3-combined", "episode_count": len(kept),
                     "note": "base validation/test episodes plus the extension; no training episodes"}
    args.combined.mkdir(parents=True)
    (args.combined / "system_groups.json").write_text(json.dumps({"meta": combined_meta, "groups": base_groups["groups"]}, indent=2) + "\n")
    (args.combined / "episodes.json").write_text(json.dumps({"meta": combined_meta, "episodes": kept}, indent=2) + "\n")

    print(json.dumps({key: meta[key] for key in ("protocol", "group_count", "episode_count")}))
    for split in ("validation", "test-system", "test-composition"):
        ext = [ep for ep in episodes if ep["split"] == split]
        both = [ep for ep in kept if ep["split"] == split]
        pairs = {kind: len({p for ep in both for p in ep["pair_ids"] if p.endswith(f"-pair-{kind}")})
                 for kind in ("direction", "prefix")}
        print(f"{split}: +{len(ext)} episodes, combined {len(both)}, pairs {pairs}")


if __name__ == "__main__":
    main()
