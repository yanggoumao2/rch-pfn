"""Write the V5-N1 run configs (team design 2026-12-12; V5 pre-registration, formal version).

  python configs/labutopia/v5/make_configs.py          # (re)writes runs/*.yaml and import.yaml

One config per run, configs/labutopia/v5/runs/V5-<arm>-s<i>.yaml = the arm's base config from method
(configs/labutopia/v5base/<arm>.yaml) plus the training seed. The same seed index gives the same seed in
every arm (paired comparisons). Training systems: every system of the imported training split (the
chosen layout's training families), so no train_system_ids. import.yaml (the importer's config) is the
common base: arms differ only in model fields and, for Bonly, in the evidence window, never in the data.
Run names are the ones scripts/mainline_v5.sh trains and configs/labutopia/v5/sample_size.py reads.
"""
from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).resolve().parent
BASES = HERE.parent / "v5base"
TRAIN_SEEDS = [20261212, 20261213, 20261214, 20261215, 20261216]  # seed index 0-4 (reviewer: fixed in advance)
# arm -> seed indices (pre-registration: M, O1-O4, O4b and B-only 5 seeds; O5 and the others 3)
ARMS = {"O1": 5, "O2": 5, "M": 5, "O4b": 5, "O4": 5, "O3": 5, "Bonly": 5, "O5": 3, "shared_read": 3, "Mwide": 3}


def runs() -> list[tuple[str, str, int]]:
    return [(f"V5-{arm}-s{i}", arm, i) for arm, n in ARMS.items() for i in range(n)]


def config_text(arm: str, i: int) -> str:
    return "\n".join([f"# V5-{arm}-s{i} (configs/labutopia/v5/make_configs.py): base {arm}.yaml (method), seed index {i}.",
                      f"base: ../../v5base/{arm}.yaml", "train:", f"  seed: {TRAIN_SEEDS[i]}"]) + "\n"


IMPORT_TEXT = ("# V5 import config (make_configs.py): the common base of every arm (method v5base/common.yaml);\n"
               "# the importer reads the data fields only, which no arm changes.\nbase: ../v5base/common.yaml\n")


def main() -> None:
    out = HERE / "runs"
    out.mkdir(exist_ok=True)
    for name, arm, i in runs():
        (out / f"{name}.yaml").write_text(config_text(arm, i))
    (HERE / "import.yaml").write_text(IMPORT_TEXT)
    missing = sorted({arm for _, arm, _ in runs() if not (BASES / f"{arm}.yaml").exists()})
    print(f"{len(runs())} run configs written; base configs still missing in {BASES}: {missing or 'none'}")


if __name__ == "__main__":
    main()
