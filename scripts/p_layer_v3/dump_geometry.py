"""Dump the tube and liner meshes of prepared LabUtopia insertion stages (no simulation).

Run inside the LabUtopia runtime (Kit provides pxr):
  bash scripts/runtime_enter.sh -c "/work/runtime/venv/bin/python DUMP.py OUT_DIR NAME=STAGE ..."

For every stage it writes OUT_DIR/NAME.npz with the tube mesh in its prim frame, the seated
tube pose (TubeReference world matrix, the runner's desired_tube), the nominal liner mesh in
world coordinates and the nominal mouth and insertion axis from the station reservation. The
runner builds its strict geometry monitor from exactly these arrays, so a sweep over tube
poses with insertion_geometry.LinerGeometryMonitor reproduces its clearance numbers without
running physics.
"""
import json
import sys
from pathlib import Path

from isaacsim import SimulationApp

app = SimulationApp({'headless': True, 'disable_viewport_updates': True,
                     'renderer': 'RaytracedLighting', 'multi_gpu': False,
                     'extra_args': ['--allow-root', '--/app/renderer/enabled=false']})
try:
    import numpy as np
    from pxr import Usd, UsdGeom

    TUBE = '/World/InsertionStation/SeatFrame/TubeReference'
    LINER = '/World/InsertionStation/SeatFrame/Liner'
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for item in sys.argv[2:]:
        name, path = item.split('=', 1)
        stage = Usd.Stage.Open(path)
        cache = UsdGeom.XformCache()
        meta = json.loads(stage.GetPrimAtPath('/World/InsertionStation')
                          .GetAttribute('station:reservationJson').Get())
        tube_prim = stage.GetPrimAtPath(TUBE)
        tube = UsdGeom.Mesh(tube_prim)
        parts, counts, indices, offset = [], [], [], 0
        for prim in Usd.PrimRange(stage.GetPrimAtPath(LINER)):
            if not prim.IsA(UsdGeom.Mesh):
                continue
            mesh = UsdGeom.Mesh(prim)
            points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
            world = np.asarray(cache.GetLocalToWorldTransform(prim)).T
            parts.append(points @ world[:3, :3].T + world[:3, 3])
            counts.append(np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int32))
            indices.append(np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int32) + offset)
            offset += len(points)
        np.savez(out / f'{name}.npz',
                 tube_points=np.asarray(tube.GetPointsAttr().Get(), dtype=float),
                 tube_counts=np.asarray(tube.GetFaceVertexCountsAttr().Get(), dtype=np.int32),
                 tube_indices=np.asarray(tube.GetFaceVertexIndicesAttr().Get(), dtype=np.int32),
                 tube_world=np.asarray(cache.GetLocalToWorldTransform(tube_prim)).T,
                 liner_points=np.concatenate(parts), liner_counts=np.concatenate(counts),
                 liner_indices=np.concatenate(indices),
                 mouth=np.asarray(meta['mouth_world_m'], dtype=float),
                 down=np.asarray(meta['insertion_axis_world'], dtype=float),
                 meters_per_unit=float(UsdGeom.GetStageMetersPerUnit(stage)),
                 stage=path)
        print('dumped', name, path, flush=True)
finally:
    app.close()
