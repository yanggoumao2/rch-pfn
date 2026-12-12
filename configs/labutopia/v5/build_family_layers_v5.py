"""Build the V5-N1 liner families v5-A..v5-G (run inside the Isaac runtime; reviewer 审-design-C.md C-1, C-2).

  cp configs/labutopia/v5/{build_family_layers_v5.py,system_groups_v5.json} ASSET_ROOT/   # ASSET_ROOT = config asset_root
  (flock 9; runtime_enter.sh -c "/work/runtime/venv/bin/python ASSET_ROOT/build_family_layers_v5.py") 9>kit-startup.lock

Derived from geometry-families-20261106/build_family_layers.py (2026-11-06). Every family gets two small
.usda layers that sublayer the accepted physics and photographic stages and override only the liner
mesh: the inner ring (11.2 mm in the source) moves to the family's bore radius, the lip ring keeps the
+0.6 mm chamfer offset, and the outer ring (12.5 mm) moves to the common v5 outer radius (13.0 mm,
config liner_outer_diameter_m), so the seven families differ only in the bore. Depth, bottom and every
other prim are untouched. The station reservation JSON records the inner and outer diameters. Families
and paths come from system_groups_v5.json next to this script (one source of truth with the manifests).
The build report checks that every family moved the same numbers of inner, lip and outer points.
Re-runnable: a family directory listed (both layers) in an earlier build-report.json is kept and its
entries carried over; a family directory that exists but is not in the report (an interrupted build)
stops the script, so it is never silently reused: remove that directory and run again.
"""
from isaacsim import SimulationApp

app = SimulationApp({"headless": True})
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from pxr import Gf, Sdf, Usd, Vt  # noqa: E402

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "system_groups_v5.json").read_text())
ROOT = Path(CONFIG["asset_root"])
SOURCES = {
    "prepared": "/work/artifacts/real-tube-station-check/prepared.usdc",
    "photo-scene": "/work/artifacts/insertion-occlusion-fix/scene.usdc",
}
OLD_INNER, OLD_LIP, OLD_OUTER, CHAMFER, MIN_WALL = 0.0112, 0.0118, 0.0125, 0.0006, 0.0005
LINER = "/World/InsertionStation/SeatFrame/Liner"
if ROOT.resolve() != HERE:
    raise SystemExit(f"run the copy in {ROOT} (asset_root), not {HERE}")
new_outer = CONFIG["liner_outer_diameter_m"] / 2
old_report = json.loads((ROOT / "build-report.json").read_text()) if (ROOT / "build-report.json").exists() else {}
report = {}
for family, fam in CONFIG["families"].items():
    inner_d, out_dir = fam["liner_inner_diameter_m"], ROOT / fam["asset"]
    if out_dir.exists():
        done = [f"{fam['asset']}/{name}" for name in SOURCES]
        if not all(k in old_report and old_report[k]["liner_inner_diameter_m"] == inner_d for k in done):
            raise SystemExit(f"{out_dir} exists but is not a complete build in build-report.json: remove it and rerun")
        report.update({k: old_report[k] for k in done})
        print("PFN kept", fam["asset"], flush=True)
        continue
    new_inner = inner_d / 2
    if not new_inner + CHAMFER < new_outer - MIN_WALL:
        raise ValueError(f"{family}: lip ring would come within {MIN_WALL} m of the outer wall")
    out_dir.mkdir(parents=True, exist_ok=False)
    for name, source in SOURCES.items():
        layer_path = out_dir / f"{name}.usda"
        layer = Sdf.Layer.CreateNew(str(layer_path))
        layer.subLayerPaths.append(source)
        layer.Save()
        stage = Usd.Stage.Open(str(layer_path))
        stage.SetEditTarget(stage.GetRootLayer())
        liner = stage.GetPrimAtPath(LINER)
        points = np.asarray(liner.GetAttribute("points").Get(), dtype=np.float64)
        radius = np.linalg.norm(points[:, :2], axis=1)
        inner_mask = np.abs(radius - OLD_INNER) < 1e-6
        lip_mask = np.abs(radius - OLD_LIP) < 1e-6
        outer_mask = np.abs(radius - OLD_OUTER) < 1e-6
        known = inner_mask | lip_mask | outer_mask | (radius < 1e-9)
        if not known.all():
            raise RuntimeError(f"{name}: unexpected liner radii {sorted(set(np.round(radius[~known], 6)))}")
        scale = np.ones(len(points))
        scale[inner_mask] = new_inner / radius[inner_mask]
        scale[lip_mask] = (new_inner + CHAMFER) / radius[lip_mask]
        scale[outer_mask] = new_outer / radius[outer_mask]
        points[:, 0] *= scale
        points[:, 1] *= scale
        liner.GetAttribute("points").Set(Vt.Vec3fArray([Gf.Vec3f(*p) for p in points]))
        station = stage.GetPrimAtPath("/World/InsertionStation")
        meta = json.loads(station.GetAttribute("station:reservationJson").Get())
        meta.update({"liner_inner_diameter_m": inner_d, "liner_outer_diameter_m": CONFIG["liner_outer_diameter_m"],
                     "geometry_family": fam["asset"], "geometry_family_source": source})
        station.GetAttribute("station:reservationJson").Set(json.dumps(meta))
        stage.GetRootLayer().Save()
        check = Usd.Stage.Open(str(layer_path))
        r = np.linalg.norm(np.asarray(check.GetPrimAtPath(LINER).GetAttribute("points").Get())[:, :2], axis=1)
        m = json.loads(check.GetPrimAtPath("/World/InsertionStation").GetAttribute("station:reservationJson").Get())
        report[f"{fam['asset']}/{name}"] = {"radii_m": sorted(set(np.round(r, 6).tolist())),
                                             "liner_inner_diameter_m": m["liner_inner_diameter_m"],
                                             "liner_outer_diameter_m": m["liner_outer_diameter_m"],
                                             "moved": [int(inner_mask.sum()), int(lip_mask.sum()), int(outer_mask.sum())]}
        print("PFN", fam["asset"], name, report[f"{fam['asset']}/{name}"], flush=True)
counts = {tuple(v["moved"]) for v in report.values()}
report["same_point_counts_in_every_family"] = len(counts) == 1
(ROOT / "build-report.json").write_text(json.dumps(report, indent=2))
print("PFN same point counts", len(counts) == 1, sorted(counts), flush=True)
app.close()
