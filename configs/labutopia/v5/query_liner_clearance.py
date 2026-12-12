"""Read-only geometry query for the v5 26 mm liner wall (reviewer 审-design-C.md C-1; run inside the Isaac runtime).

  /work/runtime/venv/bin/python query_liner_clearance.py [STAGE ...] | grep ^PFNJSON | cut -c9- > report.json
  (default stages: the source stage and every family's prepared.usda from system_groups_v5.json next to
  this script; nothing is written to any stage)

For each stage and each rotor hole (C from the station reservation JSON; A and B are C turned about the
vertical rotor axis by -45 / +45 deg, as scripts/p_layer_v3/make_rotor_runner.py does at run time) it
reads every collision mesh except the liner, puts its world vertices into the hole frame (depth s along
the insertion axis from the nominal mouth, positive into the hole; radial distance rho from the axis)
and reports, per prim:
  wall_overlap   vertices with rho < the liner outer radius and 0 <= s <= liner depth: bodies the
                 enlarged wall would cut into (static colliders overlapping usually produce no force,
                 but check the prim is static);
  above_top      vertices with rho < REACH (14.0 mm: tube effective radius 10.955 + 1.2 mm touch + 1.5 mm
                 hole offset, plus margin) and -ABOVE <= s < liner top: colliders the tube rim can meet
                 before the liner top;
  aabb_hits      the prim's world bounding box meets the query cylinder (catches large triangles without
                 vertices inside it).
Reading above_top: only prims that are new against the 25 mm source stage matter; a prim that is
already above the top there has been so for every v4 episode and is not a v5 change (reviewer 审-design-C2).
It also reports the liner's own top depth and outer radius per hole, so the new and the 25 mm source
stage can be compared side by side.
"""
from isaacsim import SimulationApp

app = SimulationApp({"headless": True})
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from pxr import Usd, UsdGeom, UsdPhysics  # noqa: E402

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "system_groups_v5.json").read_text())
LINER = "/World/InsertionStation/SeatFrame/Liner"
ROTOR_CENTRE_XY = np.array([0.567663, -0.461904])  # make_rotor_runner.py
HOLES_DEG = {"C": 0.0, "A": -45.0, "B": 45.0}
REACH, ABOVE, DEPTH = 0.014, 0.03, 0.128


def turned(point: np.ndarray, deg: float, about_xy: np.ndarray) -> np.ndarray:
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    p = np.array(point, dtype=float)
    p[:2] = about_xy + np.array([[c, -s], [s, c]]) @ (p[:2] - about_xy)
    return p


def world_points(prim, cache) -> np.ndarray:
    pts = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get() or [], dtype=float)
    if not len(pts):
        return pts.reshape(0, 3)
    m = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=float)  # row-vector convention
    return pts @ m[:3, :3] + m[3, :3]


def has_collision(prim) -> bool:
    p = prim
    while p and p.GetPath() != p.GetPath().absoluteRootPath:
        if p.HasAPI(UsdPhysics.CollisionAPI):
            return True
        p = p.GetParent()
    return False


def query(stage_path: str) -> dict:
    stage = Usd.Stage.Open(stage_path)
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    meta = json.loads(stage.GetPrimAtPath("/World/InsertionStation").GetAttribute("station:reservationJson").Get())
    mouth, down = np.array(meta["mouth_world_m"]), np.array(meta["insertion_axis_world"])
    liner_world = world_points(stage.GetPrimAtPath(LINER), cache)
    meshes = [(str(p.GetPath()), world_points(p, cache), p) for p in stage.Traverse()
              if p.IsA(UsdGeom.Mesh) and has_collision(p) and not str(p.GetPath()).startswith(LINER)]
    out = {"stage": stage_path, "liner_inner_diameter_m": meta.get("liner_inner_diameter_m"),
           "liner_outer_diameter_m": meta.get("liner_outer_diameter_m"), "holes": {}}
    for hole, deg in HOLES_DEG.items():
        m, d = turned(mouth, deg, ROTOR_CENTRE_XY), turned(mouth + down, deg, ROTOR_CENTRE_XY) - turned(mouth, deg, ROTOR_CENTRE_XY)

        def frame(points):
            rel = points - m
            s = rel @ d
            return s, np.linalg.norm(rel - s[:, None] * d, axis=1)
        ls, lr = frame(liner_world if hole == "C" else np.array([turned(p, deg, ROTOR_CENTRE_XY) for p in liner_world]))
        top, outer = float(ls.min()), float(lr.max())
        lo, hi = m - ABOVE * d - REACH, m + DEPTH * d + REACH
        box_lo, box_hi = np.minimum(lo, hi) - REACH, np.maximum(lo, hi) + REACH
        rows = {}
        for path, pts, prim in meshes:
            if not len(pts):
                continue
            s, rho = frame(pts)
            overlap = int(np.sum((rho < outer) & (s >= top) & (s <= DEPTH)))
            above = int(np.sum((rho < REACH) & (s >= top - ABOVE) & (s < top)))
            aabb = bool(np.all(pts.max(0) >= box_lo) and np.all(pts.min(0) <= box_hi))
            if overlap or above or aabb:
                rigid = prim.HasAPI(UsdPhysics.RigidBodyAPI) or any(
                    a.HasAPI(UsdPhysics.RigidBodyAPI) for a in [prim.GetParent(), prim.GetParent().GetParent()] if a)
                rows[path] = {"wall_overlap": overlap, "above_top": above, "aabb_hits": aabb,
                              "min_rho_mm": round(1000 * float(rho.min()), 3),
                              "min_s_mm_near_axis": None if not np.any(rho < REACH) else round(1000 * float(s[rho < REACH].min()), 3),
                              "rigid_body_ancestor": bool(rigid)}
        out["holes"][hole] = {"liner_top_s_mm": round(1000 * top, 3), "liner_outer_radius_mm": round(1000 * outer, 3),
                              "prims": rows}
    return out


stages = sys.argv[1:] or ["/work/artifacts/real-tube-station-check/prepared.usdc"] + [
    f"{CONFIG['asset_root']}/{fam['asset']}/prepared.usda" for fam in CONFIG["families"].values()]
print("PFNJSON " + json.dumps([query(s) for s in stages]), flush=True)  # one line among the Kit log
app.close()
