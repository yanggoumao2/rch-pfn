"""Build the fork-repair runner from the pinned LabUtopia insertion runner (protocol v2 section 7).

  python scripts/fork_repair/make_runner.py SOURCE/insertion_perturbation_pilot.py OUT.py

The output equals the input except for the patches below, each of which must apply exactly
once. Without ``--repair`` the patched runner commands the same trajectory for the same 17 s.
With ``--repair plan.json`` the episode is identical up to ``fork_time_s`` (the simulation is
deterministic), then the hand retreats ``retreat_m`` along the insertion axis, realigns to the
insertion path re-planned in a corrected hole frame, reinserts, seats, releases and withdraws:

  {"fork_time_s": 6.752, "retreat_m": 0.005,
   "hole_correction_world": 4x4 | "true" (the run's real hole) | omitted (nominal plan),
   "hand_to_tube": 4x4 | omitted (the grasp-time calibration)}

The correction maps the nominal hole frame to the believed one, as the runner's own
rigid_transform maps it to the real one. The plan is stored in motion.json and outcome.json.
"""
from __future__ import annotations

import argparse
from pathlib import Path

HELD = "'hold', 'descend_from_above', 'insert', 'seat'"
REPAIR_PHASES = "'retreat', 'realign', 'reinsert'"

REPAIR_PLAN = '''
    # --- fork repair (patched in by rch-pfn scripts/fork_repair/make_runner.py) ---
    EPISODE_S = 17.
    repair = None
    if args.repair is not None:
        repair = json.loads(args.repair.read_text(encoding='utf-8'))
        fork_t, retreat = float(repair['fork_time_s']), float(repair['retreat_m'])
        if not 4.5 < fork_t < 9. or not 0. <= retreat <= .02:
            raise RuntimeError('Repair fork must lie inside the insert phase and retreat within 20 mm')
        frame = repair.get('hole_correction_world')
        correction = (rigid_transform.copy() if frame == 'true' else
                      np.eye(4) if frame is None else np.asarray(frame, dtype=float))
        repair_h2t = (hand_to_tube if repair.get('hand_to_tube') is None else
                      np.asarray(repair['hand_to_tube'], dtype=float))
        if correction.shape != (4, 4) or repair_h2t.shape != (4, 4) or not (
                np.all(np.isfinite(correction)) and np.all(np.isfinite(repair_h2t))):
            raise RuntimeError('Repair plan needs finite 4x4 transforms')

        def repair_ik(target, seed_q):
            def pose_error(q):
                actual = forward(q)[ARM+'/panda_hand']
                return np.r_[actual[:3, 3]-target[:3, 3],
                             Rotation.from_matrix(target[:3, :3].T@actual[:3, :3]).as_rotvec()]
            fit = least_squares(lambda q: np.r_[pose_error(q), .001*(q-seed_q)], seed_q,
                                bounds=(lower+1e-6, upper-1e-6), max_nfev=300,
                                xtol=1e-10, ftol=1e-10, gtol=1e-10)
            if np.linalg.norm(pose_error(fit.x)) > 2e-5:
                raise RuntimeError('Repair IK failed')
            return fit.x

        def path_q(path, index):
            i = min(int(index), len(path)-2)
            return path[i]*(1-(index-i))+path[i+1]*(index-i)

        fork_q = commanded(fork_t)[0][:7]
        retreat_hand = forward(fork_q)[ARM+'/panda_hand'].copy()
        retreat_hand[:3, 3] += outward*retreat
        retreat_q = repair_ik(retreat_hand, fork_q)
        repair_path, seed_q = [], trajectory[VERTICAL_POINTS-1]
        for depth in np.linspace(AXIAL_TRAVEL, 0., AXIAL_POINTS):
            tube_target = desired_tube.copy()
            tube_target[:3, 3] += outward*depth
            seed_q = repair_ik(correction @ tube_target @ np.linalg.inv(repair_h2t), seed_q)
            repair_path.append(seed_q)
        repair_path = np.array(repair_path)
        fork_depth = AXIAL_TRAVEL*(1-smooth((fork_t-4.5)/4.5))
        start_index = (AXIAL_POINTS-1)*max(0., 1-(fork_depth+retreat)/AXIAL_TRAVEL)
        reinsert_s = 4.5*min(1., (fork_depth+retreat)/AXIAL_TRAVEL)
        ends = {'retreat': fork_t+.5}
        ends['realign'] = ends['retreat']+.5
        ends['reinsert'] = ends['realign']+reinsert_s
        ends['seat'] = ends['reinsert']+.75
        ends['release'] = ends['seat']+1.
        ends['withdraw'] = ends['release']+2.75
        ends['lift_clear'] = ends['withdraw']+2.5
        EPISODE_S = round((ends['lift_clear']+1.)/DT)*DT
        repair['resolved'] = {'correction_world': correction.tolist(), 'hand_to_tube': repair_h2t.tolist(),
                              'phase_ends_s': ends, 'episode_s': EPISODE_S}
        report('repair-planned', repair=repair)
        nominal_commanded = commanded
        corner_offset = repair_path[0]-trajectory[VERTICAL_POINTS-1]

        def commanded(t):
            if t < fork_t:
                return nominal_commanded(t)
            last = AXIAL_POINTS-1
            if t < ends['retreat']:
                q, finger, phase = fork_q+(retreat_q-fork_q)*smooth((t-fork_t)/.5), close_q, 'retreat'
            elif t < ends['realign']:
                target = path_q(repair_path, start_index)
                q, finger, phase = retreat_q+(target-retreat_q)*smooth((t-ends['retreat'])/.5), close_q, 'realign'
            elif t < ends['reinsert']:
                index = start_index+(last-start_index)*smooth((t-ends['realign'])/reinsert_s)
                q, finger, phase = path_q(repair_path, index), close_q, 'reinsert'
            elif t < ends['seat']:
                q, finger, phase = repair_path[-1], close_q, 'seat'
            elif t < ends['release']:
                q, phase = repair_path[-1], 'release'
                finger = close_q+(release_q-close_q)*smooth(t-ends['seat'])
            elif t < ends['withdraw']:
                q = path_q(repair_path, last*(1-smooth((t-ends['release'])/2.75)))
                finger, phase = release_q, 'withdraw'
            elif t < ends['lift_clear']:
                s = smooth((t-ends['withdraw'])/2.5)
                q = path_q(trajectory, (VERTICAL_POINTS-1)*(1-s))+corner_offset*(1-s)
                finger, phase = release_q, 'lift_clear'
            else:
                q, finger, phase = trajectory[0], release_q, 'settle'
            return np.r_[q, finger, finger], phase

    records = []
'''

PATCHES = [
    ("parser.add_argument('--prepare-only', action='store_true',\n",
     "parser.add_argument('--repair', type=Path,\n"
     "                    help='Fork repair plan JSON (rch-pfn scripts/fork_repair)')\n"
     "parser.add_argument('--prepare-only', action='store_true',\n"),
    ("        return np.r_[q, finger, finger], phase\n\n    records = []\n",
     "        return np.r_[q, finger, finger], phase\n" + REPAIR_PLAN),
    ("    for tick in range(round(17/DT)):\n", "    for tick in range(round(EPISODE_S/DT)):\n"),
    ("tick == round(17/DT)-1:", "tick == round(EPISODE_S/DT)-1:"),
    ("expected_online_samples = 1 + round(1/DT) + round(17/DT)", "expected_online_samples = 1 + round(1/DT) + round(EPISODE_S/DT)"),
    ("observed_times[-1] != 17. or", "not math.isclose(observed_times[-1], round(EPISODE_S/DT)*DT, abs_tol=1e-9) or"),
    ("expected_action_samples = round(1/DT) + round(17/DT)", "expected_action_samples = round(1/DT) + round(EPISODE_S/DT)"),
    (f"if phase in ({HELD}):", f"if phase in ({HELD}, {REPAIR_PHASES}):"),
    ("r['phase'] in ('hold','descend_from_above','insert','seat')]",
     "r['phase'] in ('hold','descend_from_above','insert','seat','retreat','realign','reinsert')]"),
    ("    result = {\n        'success': experiment_success,\n",
     "    result = {\n        'repair': repair,\n        'success': experiment_success,\n"),
    ("    motion = {\n", "    motion = {\n        'repair': repair,\n"),
]


def build(source: str) -> str:
    for old, new in PATCHES:
        count = source.count(old)
        if count != 1:
            raise SystemExit(f"patch anchor found {count} times, expected once: {old[:60]!r}")
        source = source.replace(old, new)
    return source


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite {args.output}")
    args.output.write_text(build(args.source.read_text(encoding="utf-8")), encoding="utf-8")


if __name__ == "__main__":
    main()
