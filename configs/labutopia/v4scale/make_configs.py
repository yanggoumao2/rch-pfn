"""Write the v4 scaling-curve configs (C4; reports/mainline/C2rotor, team design 2026-12-12).

  python configs/labutopia/v4scale/make_configs.py          # rewrites the runs/ YAML files

Arms: twopass (../v4/sim_force.yaml), onepass (../v4/rounds1.yaml), loop (loop.yaml: same
parameters and forward passes as twopass, second pass without hypotheses; the field comes from
the method member). Training systems 6 and 12 are family-stratified and nested subsets of the 24
v4 training systems (8 per family): for seed index i and family f the 8 groups are permuted with
numpy default_rng([SUBSET_SEED, i, f]); 6 systems = the first 2 per family, 12 = the first 4. The
same seed index gives the same subset and the same training seed in every arm (paired). 24 systems =
all, no subset field: the twopass and onepass 24-system runs are the v4 runs V4-sim_force-s0..2 and
V4-rounds1-s0..2 (identical config, data and seeds), so only loop needs new 24-system runs.
Steps stay 15000 (v4) at every size: same compute, best.pt by validation loss guards overfitting.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

SUBSET_SEED = 20261212
TRAIN_SEEDS = [20261025, 20261026, 20261027, 20261028, 20261029]  # s0-s2 = the v4 seeds
FAMILIES = {  # v4 training groups (data/system-groups-v4-20261210, split train), code-verified
    "A": ["g01", "g02", "g03", "g04", "g05", "g07", "g08", "g10"],
    "B": ["g01", "g02", "g03", "g04", "g08", "g09", "g11", "g12"],
    "C": ["g01", "g03", "g05", "g06", "g08", "g10", "g11", "g12"],
}
ARMS = {"twopass": "../../v4/sim_force.yaml", "onepass": "../../v4/rounds1.yaml", "loop": "../loop.yaml"}
# (systems, seed indices) per arm; 6 systems is the key point (5 seeds)
GRID = {6: range(5), 12: range(3), 24: range(3)}
REUSED_V4 = {("twopass", 24): "V4-sim_force-s{i}", ("onepass", 24): "V4-rounds1-s{i}"}


def subset(systems: int, seed_index: int) -> list[str]:
    per_family = systems // 3
    out = []
    for f_index, (family, groups) in enumerate(FAMILIES.items()):
        order = np.random.default_rng([SUBSET_SEED, seed_index, f_index]).permutation(len(groups))
        out += [f"v4-fam-{family}-{groups[k]}" for k in order[:per_family]]
    return sorted(out)


def runs() -> list[tuple[str, str, int, int]]:
    """(run name, arm, systems, seed index) of every grid cell, reused v4 runs included."""
    return [(f"V4S-{arm}-n{n}-s{i}", arm, n, i) for arm in ARMS for n, seeds in GRID.items() for i in seeds]


def config_text(arm: str, systems: int, i: int) -> str:
    lines = [f"# v4 scaling curve: {arm}, {systems} training systems, seed index {i} (make_configs.py).",
             f"base: {ARMS[arm]}", "train:", f"  seed: {TRAIN_SEEDS[i]}"]
    if systems < 24:
        lines.append("  train_system_ids:")
        lines += [f"    - {s}" for s in subset(systems, i)]
    return "\n".join(lines) + "\n"


def main() -> None:
    out = Path(__file__).resolve().parent / "runs"
    out.mkdir(exist_ok=True)
    for name, arm, n, i in runs():
        if (arm, n) in REUSED_V4:
            continue
        (out / f"{name}.yaml").write_text(config_text(arm, n, i))


if __name__ == "__main__":
    main()
