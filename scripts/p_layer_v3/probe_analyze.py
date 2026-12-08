"""Check a P-layer v3 probing layer against the pure-geometry prediction (physics vs geometry).

  python scripts/p_layer_v3/probe_analyze.py LAYER --sweep-dir GEOM_DIR [--out report.json]

For every finished run and every scripted touch it reports, from the 480 Hz truth samples in
motion.json:
  rel_mm            tube-touch offset relative to the true hole axis (touch minus hole), mm;
  predicted         the geometry sweep's contact depth for that |rel| (rest-offset gap) and
                    whether the commanded touch depth reaches it, with the lateral overtravel;
  onset_depth_mm    the tip depth below the true mouth when the liner normal force first
                    exceeds 0.05 N (None: no contact), and the peak normal force;
  force_uv_n        mean liner force during the dwell in the nominal hole frame;
  slip_mm           tube displacement in the hand frame since the approach began, at the end
                    of this touch's retreat;
  clear_contact     whether the tube still touches the liner at the end of the retreat.
Per run: success, failed checks, final held slip, slip accumulated over all touches.
The geometry for a run is chosen from its prepared stage in runlist.txt.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

STAGE_GEOMETRY = {'real-tube-station-check': 'famA_real', 'fam-M': 'famM', 'fam-C': 'famC',
                  'fam-A2': 'famA2', 'fam-A': 'famA'}
TIP_M = .126
FORCE_ON_N = .05


def rotation(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def frame(down) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    down = np.asarray(down, dtype=float)
    down /= np.linalg.norm(down)
    u = np.cross(down, [0., 0., 1.])
    u /= np.linalg.norm(u)
    v = np.cross(down, u)
    return down, u, v / np.linalg.norm(v)


def contact_table(sweep: dict) -> tuple[np.ndarray, np.ndarray]:
    """|rel| (mm) -> tip depth (mm) at which the rest-offset gap closes (mean over angles)."""
    es, depths = [], []
    for row in sweep['first_touch']:
        values = [d for d in row['rest']['depth_mm_by_angle'] if d is not None]
        es.append(row['e_mm'])
        depths.append(np.mean(values) if len(values) == len(row['rest']['depth_mm_by_angle']) else np.inf)
    return np.asarray(es), np.asarray(depths)


def predict(table, rel_mm: float, touch_depth_mm: float) -> dict:
    es, depths = table
    finite = np.isfinite(depths)
    if rel_mm < es[finite][0]:
        return {'contact_depth_mm': None, 'contact': False, 'lateral_overtravel_mm': None}
    depth = float(np.interp(rel_mm, es[finite], depths[finite]))
    # lateral clearance at the touch depth: the |rel| whose contact depth equals the touch depth
    order = np.argsort(depths[finite])
    clearance = float(np.interp(touch_depth_mm, depths[finite][order], es[finite][order]))
    return {'contact_depth_mm': round(depth, 2), 'contact': bool(depth <= touch_depth_mm),
            'lateral_overtravel_mm': round(rel_mm - clearance, 3)}


def analyse(run: Path, tables: dict, geometry: str | None) -> dict | None:
    episode = run / 'episode'
    if not (episode / 'outcome.json').exists():
        return None
    motion = json.loads((episode / 'motion.json').read_text())
    outcome = json.loads((episode / 'outcome.json').read_text())
    probe = motion.get('probe')
    if probe is None:
        return None
    _, u, v = frame(motion['nominal_geometry']['down_world'])
    actual = motion['actual_geometry']
    mouth = np.asarray(actual['mouth_world_m'], dtype=float)
    down = np.asarray(actual['down_world'], dtype=float)
    down /= np.linalg.norm(down)
    hole_mm = np.asarray(motion['case']['translation_uv_m']) * 1e3
    samples = motion['actual_pose_samples_480hz']
    times = np.asarray([s['time_s'] for s in samples])
    tube = np.asarray([s['tube_position_world_m'] for s in samples])
    hand = np.asarray([s['hand_position_world_m'] for s in samples])
    tube_r = np.stack([rotation(np.asarray(s['tube_orientation_wxyz'])) for s in samples])
    hand_r = np.stack([rotation(np.asarray(s['hand_orientation_wxyz'])) for s in samples])
    tip = tube + np.einsum('tij,j->ti', tube_r, np.array([0., 0., -TIP_M]))
    depth_mm = (tip - mouth) @ down * 1e3
    oracle = [s['liner_contact_oracle'] for s in samples]
    normal = np.asarray([o.get('normal_force_sum_n') or 0. for o in oracle])
    force = np.asarray([o.get('force_world_n') or [0., 0., 0.] for o in oracle], dtype=float)
    in_hand = np.einsum('tji,tj->ti', hand_r, tube - hand)

    def idx(t: float) -> int:
        return int(np.clip(np.searchsorted(times, t), 0, len(times) - 1))

    approach = next(s for s in probe['schedule'] if s['phase'] == 'approach')
    i_start = idx(approach['start_s'])
    touch_depth_mm = probe['touch_below_mouth_m'] * 1e3
    table = tables.get(geometry)
    touches = []
    for k, touch_uv in enumerate(probe['touches_uv_m']):
        seg = {s['phase']: s for s in probe['schedule'] if s['touch'] == k and s['phase'] in
               ('probe_descend', 'probe_dwell', 'probe_retreat')}
        a, b = idx(seg['probe_descend']['start_s']), idx(seg['probe_dwell']['end_s'])
        d0, d1 = idx(seg['probe_dwell']['start_s']), b
        i_clear = idx(seg['probe_retreat']['end_s']) - 1
        rel = np.asarray(touch_uv) * 1e3 - hole_mm
        on = np.nonzero(normal[a:b] > FORCE_ON_N)[0]
        mean_force = force[d0:d1].mean(axis=0)
        row = {'touch_uv_mm': (np.asarray(touch_uv) * 1e3).round(3).tolist(),
               'rel_mm': rel.round(3).tolist(), 'rel_abs_mm': round(float(np.linalg.norm(rel)), 3),
               'predicted': predict(table, float(np.linalg.norm(rel)), touch_depth_mm) if table else None,
               'onset_depth_mm': round(float(depth_mm[a + on[0]]), 2) if len(on) else None,
               'max_depth_mm': round(float(depth_mm[a:b].max()), 2),
               'peak_normal_n': round(float(normal[a:b].max()), 3),
               'force_uv_n': [round(float(mean_force @ u), 3), round(float(mean_force @ v), 3)],
               'force_axial_n': round(float(mean_force @ down), 3),
               'slip_mm': round(float(np.linalg.norm(in_hand[i_clear] - in_hand[i_start]) * 1e3), 3),
               'clear_contact': bool(normal[i_clear] > FORCE_ON_N)}
        touches.append(row)
    i_insert = idx(probe['insert_start_s'])
    result = outcome.get('result', outcome)
    checks = result.get('legacy_task_checks', {})
    return {'case': run.name, 'geometry': geometry, 'hole_uv_mm': hole_mm.round(3).tolist(),
            'friction_static': motion['case'].get('friction_static'),
            'success': result.get('success'), 'failed_checks': [k for k, ok in checks.items() if not ok],
            'probe_slip_mm': round(float(np.linalg.norm(in_hand[i_insert] - in_hand[i_start]) * 1e3), 3),
            'held_relative_slip_mm': round(float(result.get('held_relative_slip_m', np.nan)) * 1e3, 3),
            'touch_depth_mm': touch_depth_mm, 'touches': touches}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('layer', type=Path)
    parser.add_argument('--sweep-dir', type=Path, required=True)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    tables = {}
    for path in args.sweep_dir.glob('sweep-*.json'):
        for name, sweep in json.loads(path.read_text()).items():
            tables[name] = contact_table(sweep)
    stages = {}
    for line in (args.layer / 'runlist.txt').read_text().splitlines():
        if line.strip():
            case, stage = line.split()[:2]
            stages[case] = next((g for key, g in STAGE_GEOMETRY.items() if f'/{key}/' in stage), None)
    reports = []
    for run in sorted((args.layer / 'runs').iterdir()):
        r = analyse(run, tables, stages.get(run.name))
        if r is None:
            continue
        reports.append(r)
        print(f"{r['case']} [{r['geometry']}] hole {r['hole_uv_mm']} mu {r['friction_static']} "
              f"success {r['success']} failed {r['failed_checks']} probe_slip {r['probe_slip_mm']} mm "
              f"held_slip {r['held_relative_slip_mm']} mm")
        for t in r['touches']:
            p = t['predicted'] or {}
            print(f"   touch {t['touch_uv_mm']} |rel| {t['rel_abs_mm']:.2f} pred {p.get('contact')} "
                  f"@{p.get('contact_depth_mm')} over {p.get('lateral_overtravel_mm')} | onset {t['onset_depth_mm']} "
                  f"max_depth {t['max_depth_mm']} peakN {t['peak_normal_n']} F_uv {t['force_uv_n']} "
                  f"F_ax {t['force_axial_n']} slip {t['slip_mm']} clear_contact {t['clear_contact']}")
    if args.out:
        args.out.write_text(json.dumps(reports, indent=1))


if __name__ == '__main__':
    main()
