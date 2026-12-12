"""Write the V5-N1 run configs (team design 2026-12-12; V5 pre-registration, formal version).

  python configs/labutopia/v5/make_configs.py [--layout train-A-E | --layout-file logs/mainline/v5/LAYOUT] [--check]

Writes runs/*.yaml and import.yaml for the layout chosen after the pilot gate (default: the "layout" line of
logs/mainline/v5/LAYOUT under the repository root); --check only compares and exits 1 on a difference.
Must run before V5 training (scripts/mainline_v5.sh checks it in its preflight).

One config per run, configs/labutopia/v5/runs/V5-<arm>-s<i>.yaml = the arm's base config from method
(configs/labutopia/v5base/<arm>.yaml) plus the training seed. The same seed index gives the same seed in
every arm (paired comparisons). Training systems: every system of the imported training split (the
chosen layout's training families), so no train_system_ids. import.yaml (the importer's config) is the
common base: arms differ only in model fields and, for Bonly, in the evidence window, never in the data.
Run names are the ones scripts/mainline_v5.sh trains and configs/labutopia/v5/sample_size.py reads.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASES = HERE.parent / "v5base"
TRAIN_SEEDS = [20261212, 20261213, 20261214, 20261215, 20261216]  # seed index 0-4 (reviewer: fixed in advance)
# arm -> seed indices (pre-registration: M, O1-O4, O4b and B-only 5 seeds; O5 and the others 3)
ARMS = {"O1": 5, "O2": 5, "M": 5, "O4b": 5, "O4": 5, "O3": 5, "Bonly": 5, "O5": 3, "shared_read": 3, "Mwide": 3}


# Prior-free clearance read-out for the one-pass family (reviewer, 审-method-v5配置.md; lead 2026-12-12):
# model.clearance_readout_mm = the radial clearance range of the chosen layout's TRAINING families only.
READOUT_ARMS = ("O1", "O2", "O3", "O5", "Bonly")  # M, Mwide, O4, O4b, shared_read: none
GROUPS_CONFIG = HERE / "system_groups_v5.json"
LAYOUT_FILE = HERE.parents[2] / "logs" / "mainline" / "v5" / "LAYOUT"


def readout_range(layout: str) -> list[float]:
    """[min, max] radial clearance (mm) of the layout's training families: (liner ID - tube OD) / 2."""
    cfg = json.loads(GROUPS_CONFIG.read_text())
    if layout not in cfg["layouts"]:
        raise SystemExit(f"unknown layout {layout!r}; known: {sorted(cfg['layouts'])}")
    od = float(cfg["tube_effective_od_mm"])
    radial = [round((cfg["families"][f]["liner_inner_diameter_m"] * 1e3 - od) / 2, 4)
              for f in cfg["layouts"][layout]["train_families"]]
    return [min(radial), max(radial)]


def layout_from(path: Path) -> str:
    values = [line.split(None, 1)[1].strip() for line in path.read_text().splitlines() if line.startswith("layout ")]
    if len(values) != 1:
        raise SystemExit(f"{path}: expected one 'layout <name>' line")
    return values[0]


def runs() -> list[tuple[str, str, int]]:
    return [(f"V5-{arm}-s{i}", arm, i) for arm, n in ARMS.items() for i in range(n)]


def config_text(arm: str, i: int, layout: str) -> str:
    lines = [f"# V5-{arm}-s{i} (configs/labutopia/v5/make_configs.py): base {arm}.yaml (method), seed index {i}.",
             f"# layout: {layout}", f"base: ../../v5base/{arm}.yaml", "train:", f"  seed: {TRAIN_SEEDS[i]}"]
    if arm in READOUT_ARMS:
        lo, hi = readout_range(layout)
        lines += ["model:", f"  clearance_readout_mm: [{lo}, {hi}]  # training families of {layout} only"]
    return "\n".join(lines) + "\n"


IMPORT_TEXT = ("# V5 import config (make_configs.py): the common base of every arm (method v5base/common.yaml);\n"
               "# the importer reads the data fields only, which no arm changes.\nbase: ../v5base/common.yaml\n")


def expected(layout: str) -> dict[Path, str]:
    files = {HERE / "runs" / f"{name}.yaml": config_text(arm, i, layout) for name, arm, i in runs()}
    files[HERE / "import.yaml"] = IMPORT_TEXT
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--layout", help="train-A-D or train-A-E (default: read from --layout-file)")
    parser.add_argument("--layout-file", type=Path, default=LAYOUT_FILE)
    parser.add_argument("--check", action="store_true", help="compare only; exit 1 if any file differs")
    args = parser.parse_args()
    layout = args.layout or layout_from(args.layout_file)
    files = expected(layout)
    stray = sorted(p.name for p in (HERE / "runs").glob("*.yaml") if p not in files)
    if args.check:
        bad = sorted(p.name for p, text in files.items() if not p.exists() or p.read_text() != text)
        print(f"layout {layout}: {len(bad)} config(s) differ {bad[:5]}; stray {stray}")
        sys.exit(1 if bad or stray else 0)
    (HERE / "runs").mkdir(exist_ok=True)
    for path, text in files.items():
        path.write_text(text)
    print(f"layout {layout}, clearance read-out {readout_range(layout)} mm for {', '.join(READOUT_ARMS)}")
    missing = sorted({arm for _, arm, _ in runs() if not (BASES / f"{arm}.yaml").exists()})
    print(f"{len(runs())} run configs written; base configs still missing in {BASES}: {missing or 'none'}")


if __name__ == "__main__":
    main()
