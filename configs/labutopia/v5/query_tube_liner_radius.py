"""Read-only query: the tube's collision radius and the liner bore radius (design 2026-12-13; lead: settle 21.91 vs
21.62 mm from the geometry; diagnose/核实-管有效外径21.91来源.md). Run inside the Isaac runtime; writes nothing.

  /work/runtime/venv/bin/python query_tube_liner_radius.py STAGE [STAGE ...] | grep ^PFNJSON | cut -c8- > radius.json

Per stage:
  tube: every collision mesh whose path contains "tube" (case-insensitive) and not "liner"/"rack"; its world
        vertices are put in the frame of the mesh's own long axis (first principal axis of the vertices, tip =
        the end with the smaller cross-section) and the radial distance from that axis is reported as the
        maximum per 1 mm band of distance from the tip, 0-30 mm. Also the collision approximation attribute
        (physics:approximation) and the contact/rest offsets if authored. The insertion section is the band
        around 11 mm (the protocol's touch depth).
  liner: radial distance of the liner vertices from the hole axis (station reservation JSON mouth and axis,
        hole C), reported as the minimum per 1 mm depth band 0-20 mm below the mouth: the bore radius and the
        chamfer (lip) profile.
Untested here (no pxr outside the runtime): if a path pattern matches nothing, the output says so; nothing is
guessed.
"""
from isaacsim import SimulationApp

app = SimulationApp({"headless": True})
import json  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402
from pxr import Usd, UsdGeom, UsdPhysics  # noqa: E402

LINER = "/World/InsertionStation/SeatFrame/Liner"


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


def attr(prim, name):
    a = prim.GetAttribute(name)
    return a.Get() if a and a.HasAuthoredValue() else None


def tube_profile(points: np.ndarray) -> dict:
    centre = points.mean(0)
    _, _, vt = np.linalg.svd(points - centre, full_matrices=False)
    axis = vt[0]
    s = (points - centre) @ axis
    rho = np.linalg.norm((points - centre) - np.outer(s, axis), axis=1)
    lo, hi = s.min(), s.max()
    # tip: the end whose 3 mm end band has the smaller mean radius
    tip_low = rho[s < lo + 0.003].mean() < rho[s > hi - 0.003].mean()
    dist = (s - lo) if tip_low else (hi - s)
    bands = {}
    for mm in range(0, 30):
        sel = (dist >= mm / 1000) & (dist < (mm + 1) / 1000)
        if sel.any():
            bands[mm] = round(float(rho[sel].max()) * 1000, 4)
    return {"length_mm": round(float(hi - lo) * 1000, 3), "max_radius_mm_by_mm_from_tip": bands}


def query(stage_path: str) -> dict:
    stage = Usd.Stage.Open(stage_path)
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    out = {"stage": stage_path, "tube": {}, "liner": None}
    for p in stage.Traverse():
        path = str(p.GetPath())
        low = path.lower()
        if p.IsA(UsdGeom.Mesh) and has_collision(p) and "tube" in low and "liner" not in low and "rack" not in low:
            pts = world_points(p, cache)
            if len(pts) >= 10:
                out["tube"][path] = {**tube_profile(pts), "vertices": len(pts),
                                     "approximation": attr(p, "physics:approximation"),
                                     "contact_offset": attr(p, "physxCollision:contactOffset"),
                                     "rest_offset": attr(p, "physxCollision:restOffset")}
    if not out["tube"]:
        out["tube"] = "no collision mesh with 'tube' in its path"
    meta = json.loads(stage.GetPrimAtPath("/World/InsertionStation").GetAttribute("station:reservationJson").Get())
    mouth, down = np.array(meta["mouth_world_m"]), np.array(meta["insertion_axis_world"])
    down = down / np.linalg.norm(down)
    liner = world_points(stage.GetPrimAtPath(LINER), cache)
    s = (liner - mouth) @ down
    rho = np.linalg.norm((liner - mouth) - np.outer(s, down), axis=1)
    bands = {}
    for mm in range(-2, 20):
        sel = (s >= mm / 1000) & (s < (mm + 1) / 1000)
        if sel.any():
            bands[mm] = round(float(rho[sel].min()) * 1000, 4)
    out["liner"] = {"reservation_inner_diameter_m": meta.get("liner_inner_diameter_m"),
                    "min_radius_mm_by_mm_below_mouth": bands}
    return out


for stage_path in sys.argv[1:]:
    print("PFNJSON" + json.dumps(query(stage_path)), flush=True)
app.close()
