"""Gap-sweep manifests, version 3 (configs/labutopia/v5/gap_sweep_v5.json; design 2026-12-13).

  python scripts/make_gap_sweep_v5.py --config configs/labutopia/v5/gap_sweep_v5.json \
      --layer main-open|main-sealed|touch09-open|touch06-open --output data/gap-sweep-v5-<layer>-YYYYMMDD

Does the touch reading carry clearance information? One training-family system of the V5 main manifest
(config base_system: its group parameters and two of its episodes, "small" and "large" hole offsets) is
re-run with only the liner bore changed, along the config's clearance grid. Each repeat keeps one
initial_pose_seed at every clearance (repeat 1: the episode's own; repeats 2..n: drawn once from the sweep
stream), so along the grid only the bore changes. One group per clearance; its prepared stage is the sweep
asset of that bore (build_family_layers_v5.py run with this config copied as system_groups_v5.json into the
config's asset_root). A layer holds the clearances of its part (open: <= 0.57 mm label clearance; sealed:
above); the runner of a layer is built with that layer's --touch-uv-mm. Raw per-step signals are saved by the
runner as in every V5 episode. Not part of V5: no F/G family, no test system, no V5 result is read.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from make_system_groups_v2 import canonical_hash, name_hash  # noqa: E402
from make_system_groups_v5 import write  # noqa: E402


def clearance_of(config: dict, fam: dict) -> float:
    """V5 LABEL clearance (bore - 21.91)/2: the grid, the family names and the open/sealed split use it."""
    return round((fam["liner_inner_diameter_m"] * 1000 - config["label_tube_od_mm"]) / 2, 4)


def physical_clearance_of(config: dict, fam: dict) -> float:
    """(bore - tube body OD 21.62)/2 = label + 0.145 (preregistration correction 2)."""
    return round((fam["liner_inner_diameter_m"] * 1000 - config["tube_body_od_mm"]) / 2, 4)


def in_part(config: dict, part: str, c: float) -> bool:
    edge = config["parts"]["open"]["max_label_clearance_mm"]
    return c <= edge if part == "open" else c > edge


def base_system(config: dict, root: Path) -> tuple[dict, dict]:
    """(group, {"small": episode, "large": episode}) of the V5 main manifest, by the config's rule."""
    bs = config["base_system"]
    man = root / bs["manifest"]
    groups = json.loads((man / "system_groups.json").read_text())["groups"]
    pool = sorted((g for g in groups if g["system_family_id"] == bs["family"] and g["split"] == bs["split"]
                   and g["system_group_id"] not in bs["exclude_groups"]),
                  key=lambda g: g["system_group_id"])
    if not pool or bs["split"] != "train" or bs["family"] not in ("fam-A", "fam-B", "fam-C", "fam-D"):
        raise SystemExit("the base system must be a training group of a family A-D")
    group = pool[0]
    eps = [e for e in json.loads((man / "episodes.json").read_text())["episodes"]
           if e["system_group_id"] == group["system_group_id"]]
    ab = {e["episode_id"]: [math.hypot(*e["latent"]["hole_offset_uv_mm"][h]) for h in ("A", "B")] for e in eps}
    small = min(eps, key=lambda e: (max(ab[e["episode_id"]]), e["episode_id"]))
    large = max(eps, key=lambda e: (min(ab[e["episode_id"]]), e["episode_id"]))
    if small["episode_id"] == large["episode_id"]:
        raise SystemExit("small and large picked the same episode")
    return group, {"small": small, "large": large}


def sweep(config: dict, root: Path, layer: str) -> tuple[list[dict], list[dict]]:
    spec = config["layers"][layer]
    base_group, picks = base_system(config, root)
    rng = np.random.default_rng([config["seed"], name_hash("v5-sweep-repeats")])
    extra = [int(rng.integers(0, 2**31)) for _ in range(config["repeats"]["count"] - 1)]  # same for every layer
    groups, episodes = [], []
    for fam_id, fam in config["families"].items():
        c = clearance_of(config, fam)
        if not in_part(config, spec["part"], c):
            continue
        params = {**base_group["params"], "family": fam_id, "liner_inner_diameter_m": fam["liner_inner_diameter_m"],
                  "liner_outer_diameter_m": config["liner_outer_diameter_m"]}
        prepared = f"{config['asset_root']}/{fam['asset']}/prepared.usda"
        gid = f"v5-sw-{layer}-{fam_id}"  # runner accepts case ids starting with v5-
        groups.append({"system_group_id": gid, "system_family_id": fam_id, "split": "test-composition",
                       "family_role": "gap-sweep", "radial_clearance_mm": c, "base_group_id": base_group["system_group_id"],
                       "group_hash_sha256": canonical_hash({**params, "prepared": prepared}),
                       "params": params, "prepared_stage": prepared,
                       "photo_scene": f"{config['asset_root']}/{fam['asset']}/photo-scene.usda"})
        for role in ("small", "large"):
            src = picks[role]
            for k in range(spec["repeats"]):
                seed = src["initial_pose_seed"] if k == 0 else extra[k - 1]
                episodes.append({"episode_id": f"{gid}-x{role[0]}{k + 1}", "system_group_id": gid,
                                 "split": "test-composition", "layer": "gap_sweep", "sweep_role": role, "repeat": k + 1,
                                 "base_episode_id": src["episode_id"], "block": src["block"], "pair_ids": [],
                                 "initial_pose_seed": seed, "latent": src["latent"], "family": fam_id,
                                 "liner_inner_diameter_m": fam["liner_inner_diameter_m"], "radial_clearance_mm": c,
                                 "radial_clearance_label_mm": c,
                                 "radial_clearance_physical_mm": physical_clearance_of(config, fam),
                                 "expected_knee_mm": round(physical_clearance_of(config, fam) + config["knee_offset_mm_physical"], 4),
                                 "touch_uv_mm": spec["touch_uv_mm"]})
    return groups, episodes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--layer", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite {args.output}")
    config = json.loads(args.config.read_text())
    if config.get("protocol") != "v5-gap-sweep" or config.get("version") != 3:
        raise SystemExit("not a version-3 gap-sweep config")
    if args.layer not in config["layers"]:
        raise SystemExit(f"layer must be one of {sorted(config['layers'])}")
    root = HERE.parent
    base = json.loads((root / config["base_config"]).read_text())
    if base["tube_effective_od_mm"] != config["label_tube_od_mm"]:
        raise SystemExit("label OD differs from the V5 config's label convention")
    for fam in config["families"].values():
        if not fam["liner_inner_diameter_m"] / 2 + 0.0006 < config["liner_outer_diameter_m"] / 2 - 0.0005:
            raise SystemExit(f"{fam['asset']}: violates the liner wall rule of build_family_layers_v5.py")
    groups, episodes = sweep(config, root, args.layer)
    write(args.output, {"protocol": "v5-gap-sweep", "layer": args.layer, "config": config}, groups, episodes, "-x")
    seen = {}
    for e in episodes:
        seen.setdefault((e["sweep_role"], e["repeat"]), e)
    for (role, k), e in sorted(seen.items()):
        ab = [math.hypot(*e["latent"]["hole_offset_uv_mm"][h]) for h in ("A", "B")]
        print(f"{role:5s} r{k} from {e['base_episode_id']} |A| {ab[0]:.2f} |B| {ab[1]:.2f} seed {e['initial_pose_seed']}")
    print(json.dumps({"layer": args.layer, "groups": len(groups), "episodes": len(episodes),
                      "clearances": [g["radial_clearance_mm"] for g in groups]}))


if __name__ == "__main__":
    main()
