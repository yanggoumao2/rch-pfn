"""Pure-geometry sweep for the P-layer v3 touches (no physics).

  python scripts/p_layer_v3/geometry_sweep.py --geometry-source LAYER/source \
      --output OUT.json GEOM/famA_real.npz GEOM/famM.npz ...

Inputs are the meshes dumped by dump_geometry.py. For every geometry it reports
  profile      the tube's radius against height above its tip (from the mesh);
  rings        the liner mouth, chamfer-end and bore radii and the chamfer depth;
  first_touch  for a tube translated laterally by e (relative to the hole axis, several
               directions) the tip depth below the mouth at which the strict checker's radial
               overlap first reaches -gap, for gap 0 (geometric touch) and the physics rest
               offset, and where on the liner that happens (top/chamfer/bore).
The runner's probe moves the tube tip from ``clear`` above the nominal mouth to ``touch`` below
it, so a touch at relative offset e makes contact iff touch >= first_touch(e), and the
commanded overtravel past contact is touch - first_touch(e).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

TIP_FROM_ORIGIN_M = .126  # the runner's tube tip definition


def quat_wxyz(matrix: np.ndarray) -> np.ndarray:
    m = matrix
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0:
        s = math.sqrt(trace + 1.) * 2
        q = [.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1. + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [(m[2, 1] - m[1, 2]) / s, .25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1. + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, .25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = math.sqrt(1. + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, .25 * s]
    q = np.asarray(q)
    return q / np.linalg.norm(q)


class Sweep:
    def __init__(self, npz: Path, monitor_cls):
        g = np.load(npz)
        self.name = npz.stem
        self.monitor = monitor_cls(g['tube_points'], g['tube_counts'], g['tube_indices'],
                                   g['liner_points'], g['liner_counts'], g['liner_indices'],
                                   g['mouth'], g['down'], tolerance_m=5e-6)
        self.tube_points = g['tube_points']
        self.mouth = g['mouth']
        self.down = g['down'] / np.linalg.norm(g['down'])
        u = np.cross(self.down, np.array([0., 0., 1.]))
        self.u = u / np.linalg.norm(u)
        self.v = np.cross(self.down, self.u)
        world = g['tube_world']
        self.rotation = world[:3, :3]
        self.origin = world[:3, 3]
        self.quat = quat_wxyz(self.rotation)
        tip = self.origin + self.rotation @ np.array([0., 0., -TIP_FROM_ORIGIN_M])
        self.seated_tip_depth = float((tip - self.mouth) @ self.down)
        self.tip = tip

    def tube_axis_error_deg(self) -> float:
        axis = self.rotation @ np.array([0., 0., -1.])
        return math.degrees(math.acos(float(np.clip(axis @ self.down, -1, 1))))

    def profile(self) -> dict:
        world = self.tube_points @ self.rotation.T + self.origin
        rel = world - self.tip
        height = -(rel @ self.down)  # above the runner's tip, along the tube axis
        radial = np.linalg.norm(rel - np.outer(rel @ self.down, self.down), axis=1)
        out = {'lowest_vertex_height_mm': round(float(height.min()) * 1e3, 3)}
        for h in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 20, 30):
            band = np.abs(height - h / 1e3) <= .00051
            out[f'{h}mm'] = round(float(radial[band].max()) * 1e3, 3) if band.any() else None
        out['max_radius_mm'] = round(float(radial[height < .1].max()) * 1e3, 3)
        return out

    def rings(self) -> dict:
        m = self.monitor
        r = lambda ring: [round(float(np.linalg.norm(ring, axis=1).min()) * 1e3, 3),
                          round(float(np.linalg.norm(ring, axis=1).max()) * 1e3, 3)]
        return {'mouth_radius_mm': r(m.ring_top), 'chamfer_end_radius_mm': r(m.ring_chamfer_end),
                'floor_radius_mm': r(m.ring_floor),
                'chamfer_depth_mm': round((m.depth_chamfer - m.depth_mouth) * 1e3, 3)}

    def excess(self, depth_m: float, e_m: float, angle_rad: float) -> tuple[float, float | None]:
        lateral = e_m * (math.cos(angle_rad) * self.u + math.sin(angle_rad) * self.v)
        position = self.origin - self.down * (self.seated_tip_depth - depth_m) + lateral
        g = self.monitor._geometry_at(position, self.quat)
        side = g['side_excess_m']
        witness = g['side_witness']['depth_m'] if g['side_witness'] else None
        return (-math.inf if side is None else side), witness

    def first_touch(self, e_m: float, angle_rad: float, gap_m: float, max_depth_m: float = .03):
        grid = np.arange(-.002, max_depth_m + 1e-9, .0005)
        previous = None
        for depth in grid:
            side, _ = self.excess(float(depth), e_m, angle_rad)
            if side >= -gap_m:
                if previous is None:
                    return float(depth), None
                low, high = previous, float(depth)
                for _ in range(14):
                    mid = .5 * (low + high)
                    if self.excess(mid, e_m, angle_rad)[0] >= -gap_m:
                        high = mid
                    else:
                        low = mid
                return high, self.excess(high, e_m, angle_rad)[1]
            previous = float(depth)
        return None, None


def where(witness_depth_m: float | None, chamfer_m: float) -> str | None:
    if witness_depth_m is None:
        return None
    if witness_depth_m < 2e-5:
        return 'top/rim'
    return 'chamfer' if witness_depth_m < chamfer_m - 2e-5 else 'bore'


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('geometry', nargs='+', type=Path)
    parser.add_argument('--geometry-source', type=Path, required=True,
                        help='directory holding the runner\'s insertion_geometry.py')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--rest-offset-mm', type=float, default=.15)
    parser.add_argument('--angles-deg', type=float, nargs='+', default=[0., 45., 90., 180., 270.])
    parser.add_argument('--e-max-mm', type=float, default=3.)
    parser.add_argument('--e-step-mm', type=float, default=.1)
    args = parser.parse_args()
    sys.path.insert(0, str(args.geometry_source))
    from insertion_geometry import LinerGeometryMonitor

    report = {}
    for path in args.geometry:
        s = Sweep(path, LinerGeometryMonitor)
        rings = s.rings()
        chamfer = rings['chamfer_depth_mm'] / 1e3
        entry = {'seated_tip_depth_mm': round(s.seated_tip_depth * 1e3, 3),
                 'tube_axis_error_deg': round(s.tube_axis_error_deg(), 4),
                 'profile': s.profile(), 'rings': rings, 'first_touch': []}
        es = np.round(np.arange(0., args.e_max_mm + 1e-9, args.e_step_mm), 4)
        for e_mm in es:
            row = {'e_mm': float(e_mm)}
            for gap_name, gap in (('touch', 0.), ('rest', args.rest_offset_mm / 1e3)):
                depths, places = [], []
                for angle in args.angles_deg:
                    d, w = s.first_touch(e_mm / 1e3, math.radians(angle), gap)
                    depths.append(None if d is None else round(d * 1e3, 3))
                    places.append(where(w, chamfer))
                row[gap_name] = {'depth_mm_by_angle': depths, 'where_by_angle': places}
            entry['first_touch'].append(row)
            print(s.name, row['e_mm'], row['touch']['depth_mm_by_angle'], row['touch']['where_by_angle'],
                  '| rest', row['rest']['depth_mm_by_angle'], flush=True)
        report[s.name] = entry
        print(s.name, json.dumps({k: v for k, v in entry.items() if k != 'first_touch'}), flush=True)
    args.output.write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
