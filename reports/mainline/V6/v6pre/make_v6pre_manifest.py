"""V6 pre-check manifest (design3, HP 2026-12-13; NOT RUN by design3; the lead runs it via hp_v6pre.sh).

  python make_v6pre_manifest.py --project /home/yxy/data/projects/rch-pfn --config v6pre_config.json \
      --output /home/yxy/data/projects/rch-pfn-team/design3/v6pre/manifest-YYYYMMDD [--fallback]

Twelve episodes (V6-里程碑1-判据-第2版-追加2.md section A): the gap sweep's base system v5-fam-C-g03 (a V5
TRAINING group), label clearances 0.20 / 0.30 / 0.45 / 0.55 (sweep assets v5sw-c0200/0300/0450/0550, already built),
the sweep's "small" hole-offset episode (e13) only, repeats 1..3 with exactly the gap sweep's seeds, so every
pre-check episode has a twin (same seed, same in-hand start, V5 touches) in p-layer-sweep-main-open-20261213.
--fallback: 0.20 / 0.30 / 0.55 x 3 = 9 episodes (never fewer). make_gap_sweep_v5.sweep() is reused unchanged;
only the families, the layer name and the touch list differ. No sealed family (label > 0.57) is accepted.
Writes only under --output (refuses to overwrite).
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--project", type=Path, required=True)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--fallback", action="store_true", help="3 levels x 3 repeats = 9 episodes")
    a = ap.parse_args()
    if a.output.exists():
        raise SystemExit(f"refusing to overwrite {a.output}")
    if "sealed" in str(a.output):
        raise SystemExit("refuse: output path mentions sealed")
    sys.path.insert(0, str(a.project / "scripts"))
    import make_gap_sweep_v5 as gs  # unchanged gap-sweep functions (read-only import)
    from make_system_groups_v5 import write

    pc = json.loads(a.config.read_text())
    if pc.get("protocol") != "v6-precheck-ding-uv" or pc.get("version") != 1:
        raise SystemExit("not the v6 pre-check config version 1")
    fams = pc["fallback_families"] if a.fallback else pc["families"]
    n_exp = pc["fallback_episodes_expected"] if a.fallback else pc["episodes_expected"]
    base = json.loads((a.project / "configs/labutopia/v5/gap_sweep_v5.json").read_text())
    if base.get("protocol") != "v5-gap-sweep" or base.get("version") != 3:
        raise SystemExit("gap-sweep config is not version 3")
    for k in fams:
        if k not in base["families"]:
            raise SystemExit(f"{k} not in the gap-sweep families")
        if not gs.in_part(base, "open", gs.clearance_of(base, base["families"][k])):
            raise SystemExit(f"{k} is in the sealed part; never used")
    cfg = copy.deepcopy(base)
    cfg["families"] = {k: base["families"][k] for k in fams}
    layer = pc["layer"]
    # same seed stream as the sweep: sweep() draws the extra seeds from config["repeats"]["count"] (3, unchanged)
    cfg["layers"] = {layer: {"part": "open", "touch_uv_mm": pc["action"]["touch_uv_mm"],
                             "repeats": pc["repeats"], "role": "V6 pre-check (ding-uv, open loop, small only)"}}
    groups, episodes = gs.sweep(cfg, a.project, layer)
    episodes = [e for e in episodes if e["sweep_role"] == pc["role"]]
    if len(episodes) != n_exp:
        raise SystemExit(f"expected {n_exp} episodes, got {len(episodes)}")
    for e in episodes:
        want = pc["expected_seeds_by_repeat"][str(e["repeat"])]
        if e["initial_pose_seed"] != want:
            raise SystemExit(f"{e['episode_id']}: seed {e['initial_pose_seed']} != gap-sweep seed {want}")
        if not e["base_episode_id"].endswith("-e13"):
            raise SystemExit(f"{e['episode_id']}: small episode is not e13 ({e['base_episode_id']})")
        e["layer"] = "v6_precheck"
        e["twin_episode_id"] = e["episode_id"].replace(f"v5-sw-{layer}-", "v5-sw-main-open-")
    write(a.output, {"protocol": "v6-precheck-ding-uv", "layer": layer, "config": pc, "gap_sweep_config": cfg},
          groups, episodes, "-x")
    for e in episodes:
        print(e["episode_id"], e["base_episode_id"], e["radial_clearance_label_mm"], "seed", e["initial_pose_seed"],
              "twin", e["twin_episode_id"])
    print(json.dumps({"layer": layer, "groups": len(groups), "episodes": len(episodes), "fallback": a.fallback}))


if __name__ == "__main__":
    main()
