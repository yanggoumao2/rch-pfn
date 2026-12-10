"""Build the P-layer v3 probing runner from the pinned LabUtopia insertion runner.

  python scripts/p_layer_v3/make_probe_runner.py SOURCE/insertion_perturbation_pilot.py OUT.py \
      [--touch-uv-mm 0.7,0 -0.7,0 0,0.7 0,-0.7] [--clear-mm 3] [--touch-mm 5]

Protocol v3 (docs/主线实验体系.md, "数据设计 v3"). The commanded motion is scripted and does
not depend on the hidden hole pose, so paired cases still receive identical commands. After
the descent from above, the tube approaches the nominal mouth and touches it K times: each
touch realigns the tube axis laterally by a fixed offset (u, v) in the nominal hole frame,
lowers the tube tip from ``clear`` above the nominal mouth to ``touch`` below it, dwells and
retreats to ``clear`` again. Then the tube returns to the nominal axis and the original
insertion, seat, release, withdraw and lift-clear follow. Between a retreat and the next
descent the tube is out of the bore, so the current frame carries no contact: where the hole
is can only come from the interaction history.

Each touch's force response depends on the hole offset relative to that touch, through
the radial clearance (no contact inside it), the chamfer and the system's unknown friction
and compliance; the scripted offsets between touches are known. Locating the hole therefore
needs several touches together.

With ``--repair plan.json`` (E5 v3) the episode is identical up to the end of the touches; the
tube then moves at clear height onto the believed hole axis and inserts along it:

  {"hole_correction_world": 4x4 | "true" (the run's real hole) | omitted (nominal),
   "hand_to_tube": 4x4 | omitted (the grasp-time calibration)}

Hidden grasp error (protocol v3h): a case may carry ``hand_tip_offset_uv_m`` [a, b]. The tube
spawns between the open fingers tilted about the grasp centre (the point between the finger
pads, about 157 mm above the tip), so that once gripped its tip is off by (a, b) in the nominal
hole u/v axes at the insertion pose; the controller plans every motion with the grasp it
believes (the measured hand-to-tube pose with the spawn tilt removed), so its commands do not
depend on the tilt, the tip is off and the tube axis is tilted against the bore (0.1 deg per
0.27 mm). How much of the tilt survives the grip is in the outputs (hand_error). A touch at
one depth sees only the tip-to-hole offset, which mixes the hole offset and the tilt; the
depth-dependent wall contact of the insertion separates them, so the early touches have to be
reread under the inferred tilt. Without the key nothing changes.

The first v3h build planned with the measured grasp minus the spawn tilt; the probe of
2026-12-09 showed that the grip only partly keeps the tilt (and turns it), so that belief still
varied with the tilt and leaked it into the commands. With ``--nominal-grasp`` (from
nominal_grasp.py: the mean measured grasp of the v3 runs) every run plans with that one fixed
calibration instead; the hidden in-hand error is then the measured grasp relative to it, written
to hand_error (tip_error_uv_m, tip_error_axial_m, axis_tilt_deg) for the labels.

Wrist turn (2026-12-10, C2 reversal design): a touch given as "u,v,deg" is made with the hand
turned by deg about the believed tube axis (the believed tip stays put). The hole offset is fixed
in the world while an in-hand error turns with the hand, so touches before and after a turn
separate the two, which a single orientation cannot (it only sees the tip-to-hole offset). The
realign into or out of a turn takes .4 s plus 1.5 s per 90 deg; the tube returns to the nominal
orientation before the insertion. Without any turn the schedule is the same as before.

In-hand shift (protocol v3h, reversal design): a case may carry ``hand_shift_m`` [x, y], a
translation of the spawned tube in its own frame. The tube x axis is the hand x axis (along the
finger pads, which do not centre the tube); y is the closing direction, where the grip should
centre it again. The realized error after the grip is in hand_error, as for the tilt.

The output equals the input except for the patches below, each of which must apply exactly
once. The schedule (and any repair plan) is stored in motion.json and outcome.json under "probe".
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

HELD = "'hold', 'descend_from_above', 'insert', 'seat'"
PROBE_PHASES = "'approach', 'probe_realign', 'probe_descend', 'probe_dwell', 'probe_retreat'"

PROBE_PLAN = '''
    # --- P-layer v3 probing (patched in by rch-pfn scripts/p_layer_v3/make_probe_runner.py) ---
    PROBE_TOUCHES_UV_M = np.asarray(__TOUCHES__, dtype=float)
    PROBE_WRIST_DEG = np.asarray(__WRIST__, dtype=float)  # hand turn about the tube axis, per touch
    PROBE_CLEAR_M, PROBE_TOUCH_M = __CLEAR__, __TOUCH__
    PROBE_DURATIONS_S = {'approach': 1.0, 'probe_realign': .4, 'probe_descend': .6,
                         'probe_dwell': .25, 'probe_retreat': .6}
    PROBE_TURN_S_PER_90 = 1.5
    TUBE_TIP_FROM_ORIGIN_M = .126  # the runner's own tip definition (depth metric below)

    def probe_ik(target, seed_q):
        def pose_error(q):
            actual = forward(q)[ARM+'/panda_hand']
            return np.r_[actual[:3, 3]-target[:3, 3],
                         Rotation.from_matrix(target[:3, :3].T@actual[:3, :3]).as_rotvec()]
        fit = least_squares(lambda q: np.r_[pose_error(q), .001*(q-seed_q)], seed_q,
                            bounds=(lower+1e-6, upper-1e-6), max_nfev=300,
                            xtol=1e-10, ftol=1e-10, gtol=1e-10)
        if np.linalg.norm(pose_error(fit.x)) > 2e-5:
            raise RuntimeError('Probe IK failed')
        return fit.x

    def path_q(path, index):
        i = min(int(index), len(path)-2)
        return path[i]*(1-(index-i))+path[i+1]*(index-i)

    # Axial offset (outward from seated, as in the nominal path) at which the nominal tube tip
    # sits at a given depth below the nominal mouth.
    seated_tip = desired_tube[:3, 3]+desired_tube[:3, :3]@np.array([0., 0., -TUBE_TIP_FROM_ORIGIN_M])
    seated_tip_depth = float((seated_tip-nominal_mouth)@nominal_down)
    d_clear = seated_tip_depth+PROBE_CLEAR_M
    d_touch = seated_tip_depth-PROBE_TOUCH_M
    if not 0. < d_touch < d_clear < AXIAL_TRAVEL:
        raise RuntimeError('Probe depths fall outside the axial path')

    def probe_q(uv, axial, seed_q, wrist_deg=0.):
        tube_target = desired_tube.copy()
        if wrist_deg:  # turn about the believed tube axis (local z), so the believed tip stays put
            tube_target[:3, :3] = desired_tube[:3, :3] @ Rotation.from_rotvec(
                [0., 0., np.radians(wrist_deg)]).as_matrix()
        tube_target[:3, 3] += outward*axial+u_axis*uv[0]+v_axis*uv[1]
        target = tube_target @ np.linalg.inv(hand_to_tube)
        if not wrist_deg:
            return probe_ik(target, seed_q)
        # Seed the last joint both ways (and as is) and keep the solution that moves the first six
        # joints least, i.e. the turn made by the wrist.
        best = None
        for turn in (np.radians(wrist_deg), -np.radians(wrist_deg), 0.):
            seed = seed_q.copy()
            seed[6] = np.clip(seed[6]+turn, lower[6]+1e-3, upper[6]-1e-3)
            try:
                q = probe_ik(target, seed)
            except RuntimeError:
                continue
            if best is None or np.abs(q[:6]-seed_q[:6]).sum() < np.abs(best[:6]-seed_q[:6]).sum():
                best = q
        if best is None:
            raise RuntimeError('Probe IK failed for the wrist turn')
        return best

    corner = VERTICAL_POINTS-1
    nominal_clear_index = corner+(AXIAL_POINTS-1)*(1-d_clear/AXIAL_TRAVEL)
    seed_q = path_q(trajectory, nominal_clear_index)
    probe_clear_q, probe_touch_q = [], []
    for uv, wrist in zip(PROBE_TOUCHES_UV_M, PROBE_WRIST_DEG):
        probe_clear_q.append(probe_q(uv, d_clear, seed_q, wrist))
        probe_touch_q.append(probe_q(uv, d_touch, probe_clear_q[-1], wrist))
    nominal_clear_q = path_q(trajectory, nominal_clear_index)

    def move_s(name, turn_deg=0.):
        return PROBE_DURATIONS_S[name]+PROBE_TURN_S_PER_90*abs(turn_deg)/90.

    segments = [('approach', trajectory[corner], probe_clear_q[0], 0, move_s('approach', PROBE_WRIST_DEG[0]))]
    for k in range(len(PROBE_TOUCHES_UV_M)):
        if k:
            segments.append(('probe_realign', probe_clear_q[k-1], probe_clear_q[k], k,
                             move_s('probe_realign', PROBE_WRIST_DEG[k]-PROBE_WRIST_DEG[k-1])))
        segments.append(('probe_descend', probe_clear_q[k], probe_touch_q[k], k, move_s('probe_descend')))
        segments.append(('probe_dwell', probe_touch_q[k], probe_touch_q[k], k, move_s('probe_dwell')))
        segments.append(('probe_retreat', probe_touch_q[k], probe_clear_q[k], k, move_s('probe_retreat')))
    segments.append(('probe_realign', probe_clear_q[-1], nominal_clear_q, len(PROBE_TOUCHES_UV_M),
                     move_s('probe_realign', PROBE_WRIST_DEG[-1])))
    probe_schedule, t0 = [], 4.5
    for name, q_from, q_to, k, duration in segments:
        probe_schedule.append({'phase': name, 'touch': k, 'start_s': t0,
                               'end_s': t0+duration, 'q_from': q_from, 'q_to': q_to})
        t0 += duration
    insert_start = t0
    insert_s = 4.5*d_clear/AXIAL_TRAVEL  # same average axial speed as the nominal insert
    ends = {'insert': insert_start+insert_s}
    ends['seat'] = ends['insert']+.75
    ends['release'] = ends['seat']+1.
    ends['withdraw'] = ends['release']+2.75
    ends['lift_clear'] = ends['withdraw']+2.5
    EPISODE_S = round((ends['lift_clear']+1.)/DT)*DT
    probe = {'protocol': 'p-layer-v3 scripted touches',
             'touches_uv_m': PROBE_TOUCHES_UV_M.tolist(),
             'touch_wrist_deg': PROBE_WRIST_DEG.tolist(),
             'clear_above_mouth_m': PROBE_CLEAR_M, 'touch_below_mouth_m': PROBE_TOUCH_M,
             'seated_tip_depth_m': seated_tip_depth, 'axial_clear_m': d_clear,
             'axial_touch_m': d_touch,
             'schedule': [{k: v for k, v in s.items() if k not in ('q_from', 'q_to')}
                          for s in probe_schedule],
             'insert_start_s': insert_start, 'phase_ends_s': ends, 'episode_s': EPISODE_S}
    repair = None
    if args.repair is not None:
        # E5 v3: after the touches, insert along the believed hole axis instead of the nominal
        # one. hole_correction_world maps the nominal hole frame to the believed one ("true" =
        # the run's real hole, omitted = nominal); the tube-in-hand pose defaults to the
        # grasp-time calibration. Everything before insert_start is unchanged.
        repair = json.loads(args.repair.read_text(encoding='utf-8'))
        frame = repair.get('hole_correction_world')
        correction = (rigid_transform.copy() if frame == 'true' else
                      np.eye(4) if frame is None else np.asarray(frame, dtype=float))
        repair_h2t = (hand_to_tube if repair.get('hand_to_tube') is None else
                      np.asarray(repair['hand_to_tube'], dtype=float))
        if correction.shape != (4, 4) or repair_h2t.shape != (4, 4) or not (
                np.all(np.isfinite(correction)) and np.all(np.isfinite(repair_h2t))):
            raise RuntimeError('Repair plan needs finite 4x4 transforms')
        repair_path, seed = [], trajectory[corner]
        for axial in np.linspace(AXIAL_TRAVEL, 0., AXIAL_POINTS):
            tube_target = desired_tube.copy()
            tube_target[:3, 3] += outward*axial
            seed = probe_ik(correction @ tube_target @ np.linalg.inv(repair_h2t), seed)
            repair_path.append(seed)
        repair_path = np.array(repair_path)
        repair_start_index = (AXIAL_POINTS-1)*(1-d_clear/AXIAL_TRAVEL)
        realign_s = .4
        ends = {'insert': insert_start+realign_s+insert_s}
        ends['seat'] = ends['insert']+.75
        ends['release'] = ends['seat']+1.
        ends['withdraw'] = ends['release']+2.75
        ends['lift_clear'] = ends['withdraw']+2.5
        EPISODE_S = round((ends['lift_clear']+1.)/DT)*DT
        repair['resolved'] = {'correction_world': correction.tolist(), 'hand_to_tube': repair_h2t.tolist()}
        probe['schedule'].append({'phase': 'probe_realign', 'touch': len(PROBE_TOUCHES_UV_M)+1,
                                  'start_s': insert_start, 'end_s': insert_start+realign_s})
        probe.update({'repair': repair, 'phase_ends_s': ends, 'episode_s': EPISODE_S})
    report('probe-planned', probe=probe)
    nominal_commanded = commanded
    last_index = len(trajectory)-1.

    def commanded(t):
        if t < 4.5:
            return nominal_commanded(t)
        for segment in probe_schedule:
            if t < segment['end_s']:
                s = smooth((t-segment['start_s'])/(segment['end_s']-segment['start_s']))
                q = segment['q_from']+(segment['q_to']-segment['q_from'])*s
                return np.r_[q, close_q, close_q], segment['phase']
        if repair is not None:
            last = AXIAL_POINTS-1
            if t < insert_start+realign_s:
                target = path_q(repair_path, repair_start_index)
                s = smooth((t-insert_start)/realign_s)
                q, finger, phase = nominal_clear_q+(target-nominal_clear_q)*s, close_q, 'probe_realign'
            elif t < ends['insert']:
                index = repair_start_index+(last-repair_start_index)*smooth(
                    (t-insert_start-realign_s)/insert_s)
                q, finger, phase = path_q(repair_path, index), close_q, 'insert'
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
                q = path_q(trajectory, corner*(1-s))+(repair_path[0]-trajectory[corner])*(1-s)
                finger, phase = release_q, 'lift_clear'
            else:
                q, finger, phase = trajectory[0], release_q, 'settle'
            return np.r_[q, finger, finger], phase
        if t < ends['insert']:
            index = nominal_clear_index+(last_index-nominal_clear_index)*smooth((t-insert_start)/insert_s)
            q, finger, phase = path_q(trajectory, index), close_q, 'insert'
        elif t < ends['seat']:
            q, finger, phase = trajectory[-1], close_q, 'seat'
        elif t < ends['release']:
            q, phase = trajectory[-1], 'release'
            finger = close_q+(release_q-close_q)*smooth(t-ends['seat'])
        elif t < ends['withdraw']:
            q = path_q(trajectory, corner+(AXIAL_POINTS-1)*(1-smooth((t-ends['release'])/2.75)))
            finger, phase = release_q, 'withdraw'
        elif t < ends['lift_clear']:
            q = path_q(trajectory, corner*(1-smooth((t-ends['withdraw'])/2.5)))
            finger, phase = release_q, 'lift_clear'
        else:
            q, finger, phase = trajectory[0], release_q, 'settle'
        return np.r_[q, finger, finger], phase

    records = []
'''

HAND_SPAWN = """    initial_tube_world = start_perturbation @ initial_tube_world
    # --- P-layer v3h hidden grasp error (rch-pfn scripts/p_layer_v3/make_probe_runner.py) ---
    # The tube spawns between the open fingers tilted about the grasp centre (tube frame; the
    # point between the pads, measured on the v3 runs) so that at the insertion pose (the
    # orientation of nominal_initial_tube_world, kept by every planned motion) its tip is off by
    # hand_tip_offset_uv_m in the nominal hole u/v axes. The fingers then close on it as usual.
    hand_error_matrix = np.eye(4)
    hand_error = None
    if case.get('hand_tip_offset_uv_m') is not None:
        grasp_centre = np.array([0., 0., .031])
        tip = np.array([0., 0., -.126, 1.])
        lever = float(np.linalg.norm(tip[:3]-grasp_centre))
        tube_rotation = nominal_initial_tube_world[:3, :3]
        tip_offset = u_axis*case['hand_tip_offset_uv_m'][0]+v_axis*case['hand_tip_offset_uv_m'][1]
        rotvec_world = np.cross(tip_offset, tube_rotation[:, 2])/lever
        hand_error_matrix[:3, :3] = Rotation.from_rotvec(tube_rotation.T@rotvec_world).as_matrix()
        hand_error_matrix[:3, 3] = grasp_centre-hand_error_matrix[:3, :3]@grasp_centre
        initial_tube_world = initial_tube_world @ hand_error_matrix
        actual_offset = tube_rotation@(hand_error_matrix@tip-tip)[:3]
        hand_error = {'hand_tip_offset_uv_m': list(case['hand_tip_offset_uv_m']),
                      'tilt_deg': float(np.degrees(np.linalg.norm(rotvec_world))),
                      'grasp_centre_tube_m': grasp_centre.tolist(), 'grasp_to_tip_m': lever,
                      'spawn_tip_offset_uv_m': [float(actual_offset@u_axis), float(actual_offset@v_axis)],
                      'spawn_tip_offset_axial_m': float(actual_offset@nominal_down),
                      'hand_error_tube': hand_error_matrix.tolist()}
    if case.get('hand_shift_m') is not None:
        # In-hand shift: translate the spawned tube in its own frame (x along the finger pads, y the
        # closing direction); the axis stays parallel, so the tip is off by the same amount.
        shift_matrix = np.eye(4)
        shift_matrix[:2, 3] = case['hand_shift_m']
        hand_error_matrix = hand_error_matrix @ shift_matrix
        initial_tube_world = initial_tube_world @ shift_matrix
        world_shift = nominal_initial_tube_world[:3, :3] @ shift_matrix[:3, 3]
        hand_error = dict(hand_error or {})
        hand_error.update({'hand_shift_m': list(case['hand_shift_m']),
                           'spawn_shift_uv_m': [float(world_shift@u_axis), float(world_shift@v_axis)],
                           'tube_x_uv': [float(nominal_initial_tube_world[:3, 0]@u_axis),
                                         float(nominal_initial_tube_world[:3, 0]@v_axis)],
                           'hand_error_tube': hand_error_matrix.tolist()})
"""

HAND_ERROR = """    hand_to_tube = np.linalg.inv(observed_matrix(-4)) @ observed_matrix(-1)
    # --- P-layer v3h: the grasp the controller plans with. With a nominal grasp built in
    # (--nominal-grasp) every run plans with that one fixed calibration, so the commands depend
    # neither on the spawn tilt nor on how the grip settled; the hidden in-hand error is the
    # measured grasp relative to it. Otherwise (first v3h build) the measured grasp with the spawn
    # tilt removed, which still let the commands vary with the tilt (probe of 2026-12-09).
    # Without the case key and without a nominal grasp nothing changes.
    measured_hand_to_tube = hand_to_tube.copy()
    NOMINAL_HAND_TO_TUBE = __NOMINAL_GRASP__
    if NOMINAL_HAND_TO_TUBE is not None:
        hand_to_tube = np.asarray(NOMINAL_HAND_TO_TUBE, dtype=float)
    else:
        hand_to_tube = measured_hand_to_tube @ np.linalg.inv(hand_error_matrix)
    if hand_error is not None or NOMINAL_HAND_TO_TUBE is not None:
        # tip error at the insertion pose (tube orientation of nominal_initial_tube_world under the
        # planning grasp), in the nominal hole u/v/down axes
        grasp_tip = np.array([0., 0., -.126, 1.])
        hand_rotation = nominal_initial_tube_world[:3, :3] @ hand_to_tube[:3, :3].T
        tip_error = hand_rotation @ (measured_hand_to_tube @ grasp_tip - hand_to_tube @ grasp_tip)[:3]
        axis_cos = float(np.clip(measured_hand_to_tube[:3, 2] @ hand_to_tube[:3, 2], -1., 1.))
        hand_error = dict(hand_error or {})
        hand_error.update({'planning_grasp': 'nominal' if NOMINAL_HAND_TO_TUBE is not None else 'measured_without_spawn_tilt',
                           'measured_hand_to_tube': measured_hand_to_tube.tolist(),
                           'believed_hand_to_tube': hand_to_tube.tolist(),
                           'tip_error_uv_m': [float(tip_error @ u_axis), float(tip_error @ v_axis)],
                           'tip_error_axial_m': float(tip_error @ nominal_down),
                           'axis_tilt_deg': float(np.degrees(np.arccos(axis_cos)))})
    report('hand-error', hand_error=hand_error)
"""

PATCHES = [
    ("    hand_to_tube = np.linalg.inv(observed_matrix(-4)) @ observed_matrix(-1)\n", HAND_ERROR),
    ("    initial_tube_world = start_perturbation @ initial_tube_world\n", HAND_SPAWN),
    ("               'friction_static', 'friction_dynamic', 'initial_pose_seed', 'tube_mass_kg'}\n"
     "    required = allowed - {'friction_static', 'friction_dynamic', 'initial_pose_seed', 'tube_mass_kg'}\n",
     "               'friction_static', 'friction_dynamic', 'initial_pose_seed', 'tube_mass_kg',\n"
     "               'hand_tip_offset_uv_m', 'hand_shift_m'}\n"
     "    required = allowed - {'friction_static', 'friction_dynamic', 'initial_pose_seed', 'tube_mass_kg',\n"
     "                          'hand_tip_offset_uv_m', 'hand_shift_m'}\n"),
    ("    if 'initial_pose_seed' in value:\n",
     "    if 'hand_tip_offset_uv_m' in value:\n"
     "        result['hand_tip_offset_uv_m'] = pair('hand_tip_offset_uv_m', .003)\n"
     "    if 'hand_shift_m' in value:\n"
     "        result['hand_shift_m'] = pair('hand_shift_m', .003)\n"
     "    if 'initial_pose_seed' in value:\n"),
    ("parser.add_argument('--prepare-only', action='store_true',\n",
     "parser.add_argument('--repair', type=Path,\n"
     "                    help='E5 v3 insertion plan JSON (rch-pfn scripts/p_layer_v3)')\n"
     "parser.add_argument('--prepare-only', action='store_true',\n"),
    ("if not case['case_id'].startswith(('sweep-', 'v2-'))",
     "if not case['case_id'].startswith(('sweep-', 'v2-', 'v3-'))"),
    ("        return np.r_[q, finger, finger], phase\n\n    records = []\n",
     "        return np.r_[q, finger, finger], phase\n" + PROBE_PLAN),
    ("    for tick in range(round(17/DT)):\n", "    for tick in range(round(EPISODE_S/DT)):\n"),
    ("tick == round(17/DT)-1:", "tick == round(EPISODE_S/DT)-1:"),
    ("expected_online_samples = 1 + round(1/DT) + round(17/DT)",
     "expected_online_samples = 1 + round(1/DT) + round(EPISODE_S/DT)"),
    ("observed_times[-1] != 17. or",
     "not math.isclose(observed_times[-1], round(EPISODE_S/DT)*DT, abs_tol=1e-9) or"),
    ("expected_action_samples = round(1/DT) + round(17/DT)",
     "expected_action_samples = round(1/DT) + round(EPISODE_S/DT)"),
    (f"if phase in ({HELD}):", f"if phase in ({HELD}, {PROBE_PHASES}):"),
    ("r['phase'] in ('hold','descend_from_above','insert','seat')]",
     "r['phase'] in ('hold','descend_from_above','insert','seat','approach','probe_realign',"
     "'probe_descend','probe_dwell','probe_retreat')]"),
    ("    result = {\n        'success': experiment_success,\n",
     "    result = {\n        'probe': probe,\n        'hand_error': hand_error,\n        'success': experiment_success,\n"),
    ("    motion = {\n", "    motion = {\n        'probe': probe,\n        'hand_error': hand_error,\n"),
]


def build(source: str, touches_uv_m: list[list[float]], clear_m: float, touch_m: float,
          nominal_grasp: list[list[float]] | None = None, wrist_deg: list[float] | None = None) -> str:
    wrist_deg = wrist_deg or [0.0] * len(touches_uv_m)
    if len(wrist_deg) != len(touches_uv_m):
        raise SystemExit("one wrist angle per touch")
    plan = (PROBE_PLAN.replace("__TOUCHES__", json.dumps(touches_uv_m)).replace("__WRIST__", json.dumps(wrist_deg))
            .replace("__CLEAR__", repr(clear_m)).replace("__TOUCH__", repr(touch_m)))
    hand_error = HAND_ERROR.replace("__NOMINAL_GRASP__", json.dumps(nominal_grasp) if nominal_grasp else "None")
    patches = [(old, new.replace(PROBE_PLAN, plan).replace(HAND_ERROR, hand_error)) for old, new in PATCHES]
    for old, new in patches:
        count = source.count(old)
        if count != 1:
            raise SystemExit(f"patch anchor found {count} times, expected once: {old[:60]!r}")
        source = source.replace(old, new)
    return source


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--touch-uv-mm", nargs="+", default=["0.7,0", "-0.7,0", "0,0.7", "0,-0.7"],
                        help="lateral offset of each touch in the nominal hole frame, u,v in mm; an optional "
                             "third value turns the hand by that many degrees about the tube axis for the touch")
    parser.add_argument("--clear-mm", type=float, default=3.0, help="tip height above the mouth between touches")
    parser.add_argument("--touch-mm", type=float, default=5.0, help="tip depth below the mouth at a touch")
    parser.add_argument("--nominal-grasp", type=Path,
                        help="JSON with hand_to_tube (4x4, scripts/p_layer_v3/nominal_grasp.py): plan every "
                             "run with this fixed grasp calibration instead of the measured one (protocol v3h)")
    args = parser.parse_args()
    nominal = None
    if args.nominal_grasp:
        nominal = json.loads(args.nominal_grasp.read_text())["hand_to_tube"]
        if len(nominal) != 4 or any(len(row) != 4 for row in nominal) or nominal[3] != [0.0, 0.0, 0.0, 1.0]:
            raise SystemExit("nominal grasp must be a homogeneous 4x4 matrix")
    items = [[float(x) for x in item.split(",")] for item in args.touch_uv_mm]
    if not items or any(len(t) not in (2, 3) for t in items):
        raise SystemExit("each touch needs u,v[,deg]")
    touches = [[t[0] / 1000, t[1] / 1000] for t in items]
    wrist = [t[2] if len(t) == 3 else 0.0 for t in items]
    if any(max(map(abs, t)) > .002 for t in touches) or any(abs(w) > 180 for w in wrist):
        raise SystemExit("each touch needs u,v within 2 mm and a wrist turn within 180 deg")
    if not (0 < args.clear_mm <= 10 and 0 < args.touch_mm <= 20):
        raise SystemExit("clear must be in (0, 10] mm and touch in (0, 20] mm")
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite {args.output}")
    args.output.write_text(build(args.source.read_text(encoding="utf-8"), touches,
                                 args.clear_mm / 1000, args.touch_mm / 1000, nominal, wrist), encoding="utf-8")


if __name__ == "__main__":
    main()
