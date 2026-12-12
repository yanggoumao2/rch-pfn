"""Build the C2 v4 rotor multi-hole runner from the pinned LabUtopia insertion runner.

  python scripts/p_layer_v3/make_rotor_runner.py SOURCE/insertion_perturbation_pilot.py OUT.py \
      [--touch-uv-mm 0.8,0 -0.8,0 0,0.8 0,-0.8] [--clear-mm 3] [--touch-mm 11] [--holes A=-45 B=45] \
      --nominal-grasp nominal_grasp.json

Data design v4 (reports/mainline/C2rotor/设计.md). The insertion hole C is one of the eight holes of
the centrifuge's fixed-angle rotor (45 deg apart; the rotor axis is vertical through ROTOR_CENTRE_XY,
fitted offline to the eight hole walls of the prepared stage, ring radius spread < 0.02 mm). Holes A
and B are C turned about that axis by the given angles; each gets a copy of the liner mesh with the
same collision, contact offsets and material as the original liner. Because the axis is vertical,
the hand meets every hole in the same pose relative to the hole and to gravity, so the v3 touches
and insertion carry over unchanged.

Hidden state (case keys, both optional): ``rotor_turn_deg``, a turn of the whole rotor about its
axis, then ``rotor_shift_xy_m``, a horizontal shift; together they move the centrifuge and all
three liners rigidly (on top of the station perturbation translation_uv_m / rotation_uv_deg, zero
in v4 cases). Hole k's mouth moves by the shift plus the turn along that hole's tangent, so one
hole cannot tell a shift along its tangent from a turn; a second hole with another tangent can.
The truth for every hole (nominal and actual mouth, axis, offset in its own u/v) is written to
perturbation.rotor; the station's actual geometry stays hole C, the hole of the insertion.

Episode: the nominal hold and descent to the top of C's axial path (as v3); then, at that height,
an arc about the rotor axis to hole A (IK continuation every 2.5 deg), down A's axis and the v3
touches at A (offsets in A's own u/v axes), up again, an arc to B and the same touches there, up,
an arc back to C, down to the v3 clear height and the v3 insertion. New phase 'transfer' (the arcs
and the lifts); 'approach' starts each hole. Everything is planned with the nominal holes and the
nominal grasp, so the commands do not depend on the hidden rotor motion.

Geometry checks: the strict liner monitor models its liner as the bore plus everything outside it
within the liner's depth range, which is right only near that hole. Each hole's monitor here first
tests two enclosing cylinders (one around the tube mesh, one around that liner mesh); if they are
apart the pose cannot touch that liner and is reported clear, otherwise the original computation
runs. Hole C keeps the primary strict_geometry; A and B are reported under rotor_hole_strict_geometry.
The liner contact oracle sums the three liners and lists each under per_liner.

Repair mode (--repair-mode; closed-loop insertion, V5 pre-registration revision 2): the runner then accepts
--repair plan.json as the v3 runner does (E5). The episode is commanded exactly as without it up to the end
of the approach back to C (the whole schedule, touches at A and B included, is the same deterministic plan);
then, instead of the nominal insertion, the tube realigns (0.4 s) to the clear height on the believed hole C
axis and inserts along it. hole_correction_world maps the nominal hole C frame to the believed one ("true" =
the run's real hole C, i.e. the rigid motion of station and rotor; omitted = nominal); hand_to_tube defaults
to the grasp-time calibration. Without --repair-mode the output is unchanged (tests/test_rotor_runner_repair.py).

The patches of make_probe_runner.py apply (grasp error keys, nominal grasp, episode length, held
phases), with the probe plan replaced by the rotor plan; every patch must apply exactly once.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import make_probe_runner as v3  # same directory

# Fitted offline (Documents/Codex/2026-12-07/rchpfn-v3/ops/rotor_plan_check.py on the stage dump
# rotor.npz): centre of the eight rotor-hole walls, and the mouth-to-axis distance of hole C.
ROTOR_CENTRE_XY = [0.567663, -0.461904]
MOUTH_TO_AXIS_M = 0.071572
NOMINAL_MOUTH = [0.5169023354216913, -0.41144704629513923, 0.9242580104172287]  # station reservation
NOMINAL_DOWN = [-0.4059145753371576, 0.4229800345054005, -0.8101365612899254]
DEFAULT_HOLES = {"A": -45.0, "B": 45.0}

HELD_V4 = v3.PROBE_PHASES + ", 'transfer'"

ROTOR_GEOMETRY = '''    rigid_transform[:3, 3] = actual_mouth - geometry_rotation @ nominal_mouth
    # --- C2 v4 rotor multi-hole (rch-pfn scripts/p_layer_v3/make_rotor_runner.py) ---
    # Hole C is one of the eight holes of the fixed-angle rotor; holes A and B are C turned about
    # the vertical rotor axis and get copies of the liner. The hidden perturbation is a rigid motion
    # of the whole rotor (a turn about its axis, then a horizontal shift) applied to the centrifuge
    # and all three liners, on top of the station perturbation above. The controller only knows
    # the nominal holes.
    ROTOR_CENTRE_XY = np.asarray(__CENTRE__, dtype=float)
    ROTOR_HOLES_DEG = __HOLES__
    ROTOR_LINERS = {name: LINER + name for name in ROTOR_HOLES_DEG}

    def rotor_turn(deg):
        turn = np.eye(4)
        turn[:3, :3] = Rotation.from_euler('z', float(deg), degrees=True).as_matrix()
        centre = np.r_[ROTOR_CENTRE_XY, 0.]
        turn[:3, 3] = centre - turn[:3, :3] @ centre
        return turn

    if abs(float(np.linalg.norm(nominal_mouth[:2] - ROTOR_CENTRE_XY)) - __RADIUS__) > 5e-4:
        raise RuntimeError('Rotor centre does not match the station mouth')
    rotor_motion = rotor_turn(case.get('rotor_turn_deg', 0.))
    rotor_motion[:2, 3] += np.asarray(case.get('rotor_shift_xy_m', [0., 0.]), dtype=float)
    rigid_transform = rotor_motion @ rigid_transform
    geometry_rotation = rigid_transform[:3, :3].copy()
    actual_mouth = geometry_rotation @ nominal_mouth + rigid_transform[:3, 3]
    actual_down = geometry_rotation @ nominal_down
    shift = actual_mouth - nominal_mouth
    rotor_holes = {}
    for hole_name, hole_deg in (('C', 0.),) + tuple(ROTOR_HOLES_DEG.items()):
        hole_turn = rotor_turn(hole_deg)
        hole_mouth = hole_turn[:3, :3] @ nominal_mouth + hole_turn[:3, 3]
        hole_down = hole_turn[:3, :3] @ nominal_down
        hole_u, hole_v = hole_turn[:3, :3] @ u_axis, hole_turn[:3, :3] @ v_axis
        moved_mouth = geometry_rotation @ hole_mouth + rigid_transform[:3, 3]
        moved_down = geometry_rotation @ hole_down
        rotor_holes[hole_name] = {
            'turn_deg': float(hole_deg),
            'nominal_mouth_world_m': hole_mouth.tolist(), 'nominal_down_world': hole_down.tolist(),
            'u_world': hole_u.tolist(), 'v_world': hole_v.tolist(),
            'actual_mouth_world_m': moved_mouth.tolist(), 'actual_down_world': moved_down.tolist(),
            'mouth_offset_world_m': (moved_mouth - hole_mouth).tolist(),
            'mouth_offset_uv_m': [float((moved_mouth - hole_mouth) @ hole_u),
                                  float((moved_mouth - hole_mouth) @ hole_v)],
            'axis_change_deg': float(np.degrees(np.arccos(np.clip(moved_down @ hole_down, -1., 1.)))),
        }
'''

ROTOR_TRUTH = '''    geometry['perturbation']['rotor'] = {
        'centre_xy_m': ROTOR_CENTRE_XY.tolist(), 'axis_world': [0., 0., 1.],
        'turn_deg': float(case.get('rotor_turn_deg', 0.)),
        'shift_xy_m': [float(x) for x in case.get('rotor_shift_xy_m', [0., 0.])],
        'rigid_world_matrix': rotor_motion.tolist(),
        'liner_paths': {'C': LINER, **ROTOR_LINERS},
        'holes': rotor_holes,
        'centre_fit': 'centre of the eight rotor-hole walls of the prepared stage (rch-pfn C2rotor)',
    }
    source_root = Path(__file__).resolve().parent
'''

LINER_COPIES = '''    # C2 v4: copies of the liner at the rotor holes (same mesh; the collision, contact offsets and
    # material are applied below exactly as for the original liner).
    liner_source = stage.GetPrimAtPath(LINER)
    if not liner_source or not liner_source.IsA(UsdGeom.Mesh):
        raise RuntimeError('Expected the liner to be a single mesh prim')
    liner_source_world = world_matrix(liner_source)
    for name, path in ROTOR_LINERS.items():
        liner_copy = UsdGeom.Mesh.Define(stage, path).GetPrim()
        for attribute_name in ('points', 'faceVertexCounts', 'faceVertexIndices', 'holeIndices',
                               'orientation', 'subdivisionScheme', 'doubleSided', 'extent'):
            attribute = liner_source.GetAttribute(attribute_name)
            if attribute and attribute.HasAuthoredValue():
                liner_copy.GetAttribute(attribute_name).Set(attribute.Get())
        _set_world_matrix(stage, liner_copy, rotor_turn(ROTOR_HOLES_DEG[name]) @ liner_source_world)
    transformed_paths = ('/World/Showcase/Centrifuge', LINER) + tuple(ROTOR_LINERS.values())
'''

ROTOR_LINER_MESHES = '''    liner_face_indices = np.concatenate(liner_face_indices_parts)
    rotor_liner_meshes = {}
    for name, path in ROTOR_LINERS.items():
        rotor_liner_prim = stage.GetPrimAtPath(path)
        rotor_liner_mesh = UsdGeom.Mesh(rotor_liner_prim)
        rotor_liner_world = world_matrix(rotor_liner_prim)
        rotor_liner_points = np.asarray(rotor_liner_mesh.GetPointsAttr().Get(), dtype=float)
        rotor_liner_meshes[name] = (
            rotor_liner_points @ rotor_liner_world[:3, :3].T + rotor_liner_world[:3, 3],
            np.asarray(rotor_liner_mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int32),
            np.asarray(rotor_liner_mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int32))
        # the copy must be the actual liner carried to its hole by the (perturbed) rotor turn
        expected = rigid_transform @ rotor_turn(ROTOR_HOLES_DEG[name]) @ np.linalg.inv(rigid_transform)
        expected_points = liner_points_world @ expected[:3, :3].T + expected[:3, 3]
        if (len(liner_mesh_paths) != 1 or rotor_liner_meshes[name][0].shape != expected_points.shape or
                float(np.max(np.abs(rotor_liner_meshes[name][0] - expected_points))) > 1e-7):
            raise RuntimeError(f'Rotor liner copy {name} is not the liner turned to its hole')
'''

LINER_CONTACT_OLD_HEAD = "    def liner_contact_sample():\n"
LINER_CONTACT_OLD_TAIL = ("        return {'force_world_n': matrix[0, 0].tolist(),\n"
                          "                'contact_count': count, 'normal_force_sum_n': normal_force_sum,\n"
                          "                'minimum_separation_m': min_separation}\n")
LINER_CONTACT_NEW = '''    def liner_contact_sample():
        # C2 v4: one sensor (the tube) filtered by every liner; the totals cover all liners (only the
        # one at the tube can touch it), per_liner lists [contact count, normal force sum] per hole.
        names = ['C'] + list(ROTOR_LINERS)
        matrix = np.asarray(liner_contacts.get_contact_force_matrix(dt=DT), dtype=float)
        forces, points, normals, separations, counts, starts = liner_contacts.get_contact_force_data(dt=DT)
        forces = np.asarray(forces, dtype=float)
        points = np.asarray(points, dtype=float)
        normals = np.asarray(normals, dtype=float)
        separations = np.asarray(separations, dtype=float).reshape(-1)
        counts, starts = np.asarray(counts), np.asarray(starts)
        arrays = [matrix, forces, points, normals, separations, counts, starts]
        if (matrix.shape != (1, len(names), 3) or counts.shape != (1, len(names)) or
                starts.shape != (1, len(names)) or not all(np.all(np.isfinite(item)) for item in arrays)):
            raise RuntimeError('Tube-liner contact view has unexpected sensor/filter data')
        total_count, total_force, total_separation, per_liner = 0, 0., None, {}
        for column, name in enumerate(names):
            count, start = int(counts[0, column]), int(starts[0, column])
            if count < 0 or start < 0 or count and any(
                    start + count > len(array) for array in (forces, points, normals, separations)):
                raise RuntimeError('Tube-liner contact sensor returned an invalid contact span: ' +
                                   repr({'liner': name, 'count': count, 'start': start,
                                         'buffer_lengths': [len(array) for array in
                                                            (forces, points, normals, separations)]}))
            selection = slice(start, start + count)
            selected_forces = forces[selection]
            if not count:
                normal_force_sum = 0.
                min_separation = None
            elif (selected_forces.ndim == 1 or
                  (selected_forces.ndim == 2 and selected_forces.shape[1] == 1)):
                normal_force_sum = float(np.abs(selected_forces).sum())
                min_separation = float(np.min(separations[selection]))
            elif selected_forces.ndim == 2 and selected_forces.shape[1] == 3:
                selected_normals = normals[selection]
                if selected_normals.shape != selected_forces.shape:
                    raise RuntimeError('Tube-liner contact force/normal shapes do not match')
                normal_force_sum = float(np.abs(np.sum(selected_forces * selected_normals, axis=1)).sum())
                min_separation = float(np.min(separations[selection]))
            else:
                raise RuntimeError('Tube-liner contact force data has an unsupported shape: ' +
                                   str(selected_forces.shape))
            per_liner[name] = [count, normal_force_sum]
            total_count += count
            total_force += normal_force_sum
            if min_separation is not None:
                total_separation = (min_separation if total_separation is None else
                                    min(total_separation, min_separation))
        return {'force_world_n': matrix[0].sum(axis=0).tolist(),
                'contact_count': total_count, 'normal_force_sum_n': total_force,
                'minimum_separation_m': total_separation, 'per_liner': per_liner}
'''

MONITORS_OLD = ("    geometry_monitor = LinerGeometryMonitor(\n"
                "        tube_points, tube_face_counts, tube_face_indices,\n"
                "        liner_points_world, liner_face_counts, liner_face_indices,\n"
                "        actual_mouth, actual_down, tolerance_m=5e-6)\n")
MONITORS_NEW = '''    def segment_distance(p0, p1, q0, q1):
        d1, d2, r = p1 - p0, q1 - q0, p0 - q0
        a, e, f, c, b = d1 @ d1, d2 @ d2, d2 @ r, d1 @ r, d1 @ d2
        denominator = a * e - b * b
        s = float(np.clip((b * f - c * e) / denominator, 0., 1.)) if denominator > 1e-15 else 0.
        t = (b * s + f) / e
        if t < 0.:
            t, s = 0., float(np.clip(-c / a, 0., 1.))
        elif t > 1.:
            t, s = 1., float(np.clip((b - c) / a, 0., 1.))
        return float(np.linalg.norm(p0 + d1 * s - q0 - d2 * t))

    class HoleLinerMonitor(LinerGeometryMonitor):
        """LinerGeometryMonitor of one rotor hole (C2 v4, rch-pfn make_rotor_runner.py).

        The original models its liner as the bore plus everything outside the bore within the liner's
        depth range, which is right only near that hole: with the tube at another hole, inside this
        hole's depth range but far to the side, it would report an overlap and an entry. So a pose is
        first tested with two enclosing cylinders, one around the tube mesh (about the tube's local z
        axis) and one around this liner mesh (about its axis). If their axis segments are farther
        apart than the two radii plus FAR_MARGIN_M (plus the sweep padding) the tube cannot touch
        this liner: the pose is clear, not entered, with that gap as its clearance bound. Otherwise
        the original computation runs unchanged.
        """
        FAR_MARGIN_M = .001

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.tube_radius_m = float(np.max(np.linalg.norm(self.tube_points[:, :2], axis=1)))
            self.tube_z_m = (float(np.min(self.tube_points[:, 2])), float(np.max(self.tube_points[:, 2])))
            axis_point = self.mouth + self.u * self.center_xy[0] + self.v * self.center_xy[1]
            delta = self.liner_points - axis_point
            depth = delta @ self.down
            self.liner_radius_m = float(np.max(np.linalg.norm(delta - depth[:, None] * self.down, axis=1)))
            self.liner_segment = (axis_point + float(np.min(depth)) * self.down,
                                  axis_point + float(np.max(depth)) * self.down)
            self.far_evaluations = 0
            self.near_evaluations = 0

        def _geometry_at(self, position, quaternion, depth_padding=0.):
            rotation = Rotation.from_quat(np.asarray(quaternion, dtype=float)[[1, 2, 3, 0]]).as_matrix()
            position = np.asarray(position, dtype=float)
            gap = segment_distance(position + rotation[:, 2] * self.tube_z_m[0],
                                   position + rotation[:, 2] * self.tube_z_m[1],
                                   *self.liner_segment) - self.tube_radius_m - self.liner_radius_m
            if gap < depth_padding + self.FAR_MARGIN_M:
                self.near_evaluations += 1
                return super()._geometry_at(position, quaternion, depth_padding)
            self.far_evaluations += 1
            world = self.tube_points @ rotation.T + position
            return {'side_excess_m': None, 'floor_excess_m': None, 'side_witness': None,
                    'floor_witness': None, 'entry': False,
                    'max_depth_m': float(np.max((world - self.mouth) @ self.down)),
                    'raw_no_overlap': True, 'clearance_lower_bound_m': float(gap), 'tube_local': None}

        def summarize(self):
            summary = super().summarize()
            summary['far_test'] = {
                'tube_radius_m': self.tube_radius_m, 'tube_z_m': list(self.tube_z_m),
                'liner_radius_m': self.liner_radius_m,
                'liner_segment_world_m': [p.tolist() for p in self.liner_segment],
                'far_margin_m': self.FAR_MARGIN_M, 'far_evaluations': self.far_evaluations,
                'near_evaluations': self.near_evaluations,
                'method': 'enclosing cylinders of tube and liner apart: clear; else the original check'}
            return summary

    geometry_monitor = HoleLinerMonitor(
        tube_points, tube_face_counts, tube_face_indices,
        liner_points_world, liner_face_counts, liner_face_indices,
        actual_mouth, actual_down, tolerance_m=5e-6)
    rotor_monitors = {
        name: HoleLinerMonitor(
            tube_points, tube_face_counts, tube_face_indices, *rotor_liner_meshes[name],
            np.asarray(rotor_holes[name]['actual_mouth_world_m']),
            np.asarray(rotor_holes[name]['actual_down_world']), tolerance_m=5e-6)
        for name in ROTOR_LINERS}
'''

RECORD_OLD = ("            tube_position, tube_orientation, float(time_s), phase)\n"
              "        sample = liner_contact_sample()\n")
RECORD_NEW = ("            tube_position, tube_orientation, float(time_s), phase)\n"
              "        rotor_hole_geometry = {}\n"
              "        for hole_name, hole_monitor in rotor_monitors.items():\n"
              "            hole_sample = hole_monitor.update(tube_position, tube_orientation, float(time_s), phase)\n"
              "            rotor_hole_geometry[hole_name] = [bool(hole_sample['entered']), hole_sample['max_side_excess_m'],\n"
              "                                              bool(hole_sample['raw_no_overlap'])]\n"
              "        sample = liner_contact_sample()\n")

SUMMARY_OLD = "    strict_geometry_summary = geometry_monitor.summarize()\n"
SUMMARY_NEW = ("    strict_geometry_summary = geometry_monitor.summarize()\n"
               "    rotor_hole_strict_geometry = {name: monitor.summarize() for name, monitor in rotor_monitors.items()}\n"
               "    rotor_holes_geometry_safety_pass = bool(all(\n"
               "        summary.get('raw_no_overlap_all_samples') is True and\n"
               "        summary.get('all_interpose_sweeps_certified') is True and\n"
               "        summary.get('invalid_reason') is None for summary in rotor_hole_strict_geometry.values()))\n")

REPAIR_REFUSE = """    if args.repair is not None:
        raise RuntimeError('The rotor runner has no repair mode')
"""
PLANNED_ANCHOR = "    report('probe-planned', probe=probe)\n"
COMMAND_ANCHOR = ("        if t < ends['insert']:\n"
                  "            index = nominal_clear_index+(last_index-nominal_clear_index)*smooth((t-insert_start)/insert_s)\n")
# Repair mode (--repair-mode): the v3 E5 repair (make_probe_runner.py), at hole C after the rotor schedule.
REPAIR_PLAN = """    repair = None
    if args.repair is not None:
        # Closed-loop insertion (V5 revision 2): after the rotor schedule (touches at A and B, the arc back
        # to C and the approach, all unchanged), insert along the believed hole C axis instead of the
        # nominal one. hole_correction_world maps the nominal hole C frame to the believed one ("true" =
        # the run's real hole C; omitted = nominal); hand_to_tube defaults to the grasp-time calibration.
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
        probe['schedule'].append({'phase': 'probe_realign', 'hole': 'C', 'touch': touch,
                                  'start_s': insert_start, 'end_s': insert_start+realign_s})
        probe.update({'repair': repair, 'phase_ends_s': ends, 'episode_s': EPISODE_S})
"""
REPAIR_COMMAND = """        if repair is not None:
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
"""


def with_repair(plan: str) -> str:
    """The rotor plan with the repair mode: the refusal removed, the repair plan and its commands inserted."""
    for anchor in (REPAIR_REFUSE, PLANNED_ANCHOR, COMMAND_ANCHOR):
        if plan.count(anchor) != 1:
            raise SystemExit(f"repair anchor found {plan.count(anchor)} times, expected once: {anchor[:60]!r}")
    return (plan.replace(REPAIR_REFUSE, "").replace(PLANNED_ANCHOR, REPAIR_PLAN + PLANNED_ANCHOR)
            .replace(COMMAND_ANCHOR, REPAIR_COMMAND + COMMAND_ANCHOR))


ROTOR_PLAN = '''
    # --- C2 v4 rotor multi-hole probing (patched in by rch-pfn scripts/p_layer_v3/make_rotor_runner.py) ---
    # From the top of C's axial path the tube moves at that height about the rotor axis to each
    # visited hole, goes down its axis and touches it as in protocol v3 (offsets in that hole's own
    # u/v axes), goes back up and moves on; finally it comes back to C, goes down to the v3 clear
    # height and inserts along the nominal path. Planned with the nominal holes and the nominal grasp.
    if args.repair is not None:
        raise RuntimeError('The rotor runner has no repair mode')
    PROBE_TOUCHES_UV_M = np.asarray(__TOUCHES__, dtype=float)  # per visited hole, in its own u/v
    PROBE_CLEAR_M, PROBE_TOUCH_M = __CLEAR__, __TOUCH__
    PROBE_DURATIONS_S = {'approach': 1.0, 'probe_realign': .4, 'probe_descend': .6,
                         'probe_dwell': .25, 'probe_retreat': .6, 'lift': 1.0}
    TRANSFER_S, TRANSFER_S_PER_45_DEG = .75, .75  # arc between holes at the top of the axial path
    ARC_STEP_DEG = 2.5
    ROTOR_VISITS = __VISITS__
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
            raise RuntimeError('Rotor probe IK failed')
        return fit.x

    def path_q(path, index):
        i = min(int(index), len(path)-2)
        return path[i]*(1-(index-i))+path[i+1]*(index-i)

    seated_tip = desired_tube[:3, 3]+desired_tube[:3, :3]@np.array([0., 0., -TUBE_TIP_FROM_ORIGIN_M])
    seated_tip_depth = float((seated_tip-nominal_mouth)@nominal_down)
    d_clear = seated_tip_depth+PROBE_CLEAR_M
    d_touch = seated_tip_depth-PROBE_TOUCH_M
    if not 0. < d_touch < d_clear < AXIAL_TRAVEL:
        raise RuntimeError('Probe depths fall outside the axial path')

    def hole_q(deg, axial, uv, seed_q):
        tube_target = desired_tube.copy()
        tube_target[:3, 3] += outward*axial+u_axis*uv[0]+v_axis*uv[1]
        return probe_ik(rotor_turn(deg) @ tube_target @ np.linalg.inv(hand_to_tube), seed_q)

    def arc(from_deg, to_deg, seed_q):
        steps = max(1, int(np.ceil(abs(to_deg-from_deg)/ARC_STEP_DEG-1e-9)))
        path = [np.asarray(seed_q, dtype=float).copy()]
        for deg in np.linspace(from_deg, to_deg, steps+1)[1:]:
            path.append(hole_q(deg, AXIAL_TRAVEL, (0., 0.), path[-1]))
        return np.array(path)

    corner = VERTICAL_POINTS-1
    nominal_clear_index = corner+(AXIAL_POINTS-1)*(1-d_clear/AXIAL_TRAVEL)
    nominal_clear_q = path_q(trajectory, nominal_clear_index)
    segments, visits, touch = [], [], 0
    here_deg, here_q = 0., trajectory[corner]
    for hole_name in ROTOR_VISITS:
        hole_deg = ROTOR_HOLES_DEG[hole_name]
        path = arc(here_deg, hole_deg, here_q)
        segments.append(('transfer', hole_name, touch, path,
                         TRANSFER_S+TRANSFER_S_PER_45_DEG*abs(hole_deg-here_deg)/45.))
        hole_corner_q = path[-1]
        seed_q = hole_corner_q  # down this hole's axis to the clear height, as the nominal path
        for axial in np.linspace(AXIAL_TRAVEL, d_clear, 30)[1:]:
            seed_q = hole_q(hole_deg, axial, (0., 0.), seed_q)
        clear_q = [hole_q(hole_deg, d_clear, uv, seed_q) for uv in PROBE_TOUCHES_UV_M]
        touch_q = [hole_q(hole_deg, d_touch, uv, q) for uv, q in zip(PROBE_TOUCHES_UV_M, clear_q)]
        segments.append(('approach', hole_name, touch, np.array([hole_corner_q, clear_q[0]]),
                         PROBE_DURATIONS_S['approach']))
        for k in range(len(PROBE_TOUCHES_UV_M)):
            if k:
                segments.append(('probe_realign', hole_name, touch+k, np.array([clear_q[k-1], clear_q[k]]),
                                 PROBE_DURATIONS_S['probe_realign']))
            segments.append(('probe_descend', hole_name, touch+k, np.array([clear_q[k], touch_q[k]]),
                             PROBE_DURATIONS_S['probe_descend']))
            segments.append(('probe_dwell', hole_name, touch+k, np.array([touch_q[k], touch_q[k]]),
                             PROBE_DURATIONS_S['probe_dwell']))
            segments.append(('probe_retreat', hole_name, touch+k, np.array([touch_q[k], clear_q[k]]),
                             PROBE_DURATIONS_S['probe_retreat']))
        visits.append({'hole': hole_name, 'turn_deg': float(hole_deg),
                       'touches': list(range(touch, touch+len(PROBE_TOUCHES_UV_M)))})
        touch += len(PROBE_TOUCHES_UV_M)
        segments.append(('transfer', hole_name, touch, np.array([clear_q[-1], hole_corner_q]),
                         PROBE_DURATIONS_S['lift']))
        here_deg, here_q = hole_deg, hole_corner_q
    path = arc(here_deg, 0., here_q)
    segments.append(('transfer', 'C', touch, path, TRANSFER_S+TRANSFER_S_PER_45_DEG*abs(here_deg)/45.))
    segments.append(('approach', 'C', touch, np.array([path[-1], nominal_clear_q]), PROBE_DURATIONS_S['approach']))
    probe_schedule, t0 = [], 4.5
    for phase_name, hole_name, k, path, duration in segments:
        probe_schedule.append({'phase': phase_name, 'hole': hole_name, 'touch': k, 'start_s': t0,
                               'end_s': t0+duration, 'path': path})
        t0 += duration
    insert_start = t0
    insert_s = 4.5*d_clear/AXIAL_TRAVEL  # same average axial speed as the nominal insert
    ends = {'insert': insert_start+insert_s}
    ends['seat'] = ends['insert']+.75
    ends['release'] = ends['seat']+1.
    ends['withdraw'] = ends['release']+2.75
    ends['lift_clear'] = ends['withdraw']+2.5
    EPISODE_S = round((ends['lift_clear']+1.)/DT)*DT
    probe = {'protocol': 'p-layer-v4 rotor multi-hole scripted touches',
             'touches_uv_m': [uv.tolist() for _ in ROTOR_VISITS for uv in PROBE_TOUCHES_UV_M],
             'touch_hole': [name for name in ROTOR_VISITS for _ in PROBE_TOUCHES_UV_M],
             'touch_wrist_deg': [0.]*(len(ROTOR_VISITS)*len(PROBE_TOUCHES_UV_M)),
             'touch_frame': "each touch offset is in its own hole's u/v axes (perturbation.rotor.holes)",
             'clear_above_mouth_m': PROBE_CLEAR_M, 'touch_below_mouth_m': PROBE_TOUCH_M,
             'seated_tip_depth_m': seated_tip_depth, 'axial_clear_m': d_clear,
             'axial_touch_m': d_touch,
             'rotor': {'centre_xy_m': ROTOR_CENTRE_XY.tolist(), 'holes_deg': {'C': 0., **ROTOR_HOLES_DEG},
                       'visits': visits, 'insert_hole': 'C', 'arc_step_deg': ARC_STEP_DEG,
                       'transfer_s': [TRANSFER_S, TRANSFER_S_PER_45_DEG]},
             'schedule': [{k: v for k, v in s.items() if k != 'path'} for s in probe_schedule],
             'insert_start_s': insert_start, 'phase_ends_s': ends, 'episode_s': EPISODE_S}
    report('probe-planned', probe=probe)
    nominal_commanded = commanded
    last_index = len(trajectory)-1.

    def commanded(t):
        if t < 4.5:
            return nominal_commanded(t)
        for segment in probe_schedule:
            if t < segment['end_s']:
                s = smooth((t-segment['start_s'])/(segment['end_s']-segment['start_s']))
                q = path_q(segment['path'], (len(segment['path'])-1)*s)
                return np.r_[q, close_q, close_q], segment['phase']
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


def rotor_patches(source: str, geometry: str) -> list[tuple[str, str]]:
    """The rotor patches (``geometry``: ROTOR_GEOMETRY filled in). The liner contact function is
    replaced whole, so its exact text is read from the source between its first line and its return."""
    head = source.find(LINER_CONTACT_OLD_HEAD)
    tail = source.find(LINER_CONTACT_OLD_TAIL)
    if head < 0 or tail < head:
        raise SystemExit("liner_contact_sample not found in the source")
    contact_old = source[head:tail + len(LINER_CONTACT_OLD_TAIL)]
    return [
        ("    rigid_transform[:3, 3] = actual_mouth - geometry_rotation @ nominal_mouth\n", geometry),
        ("    source_root = Path(__file__).resolve().parent\n", ROTOR_TRUTH),
        ("    transformed_paths = ('/World/Showcase/Centrifuge',\n"
         "                         '/World/InsertionStation/SeatFrame/Liner')\n", LINER_COPIES),
        ("                    'paths': [LINER],\n", "                    'paths': [LINER] + list(ROTOR_LINERS.values()),\n"),
        ("    for path in ('/World/Showcase/Centrifuge', '/World/table', LINER):\n",
         "    for path in ('/World/Showcase/Centrifuge', '/World/table', LINER) + tuple(ROTOR_LINERS.values()):\n"),
        ("                if path == LINER:\n", "                if path == LINER or path in ROTOR_LINERS.values():\n"),
        ("    liner_face_indices = np.concatenate(liner_face_indices_parts)\n", ROTOR_LINER_MESHES),
        ("filter_paths_expr=[[LINER]],", "filter_paths_expr=[[LINER] + list(ROTOR_LINERS.values())],"),
        (contact_old, LINER_CONTACT_NEW),
        (MONITORS_OLD, MONITORS_NEW),
        (RECORD_OLD, RECORD_NEW),
        ("            'strict_geometry_sample': strict_geometry_sample,\n",
         "            'strict_geometry_sample': strict_geometry_sample,\n"
         "            'rotor_hole_geometry': rotor_hole_geometry,\n"),
        (SUMMARY_OLD, SUMMARY_NEW),
    ]


def build(source: str, touches_uv_m: list[list[float]], clear_m: float, touch_m: float,
          nominal_grasp: list[list[float]], holes: dict[str, float], extra_case_prefixes: tuple[str, ...] = (),
          repair: bool = False) -> str:
    plan = (ROTOR_PLAN.replace("__TOUCHES__", json.dumps(touches_uv_m)).replace("__CLEAR__", repr(clear_m))
            .replace("__TOUCH__", repr(touch_m)).replace("__VISITS__", json.dumps(list(holes))))
    if repair:
        plan = with_repair(plan)
    geometry = (ROTOR_GEOMETRY.replace("__CENTRE__", json.dumps(ROTOR_CENTRE_XY)).replace("__HOLES__", json.dumps(holes))
                .replace("__RADIUS__", repr(MOUTH_TO_AXIS_M)))
    hand_error = v3.HAND_ERROR.replace("__NOMINAL_GRASP__", json.dumps(nominal_grasp))
    patches = []
    for old, new in v3.PATCHES:
        if new.startswith("        return np.r_[q, finger, finger], phase\n" + v3.PROBE_PLAN[:40]):
            new = "        return np.r_[q, finger, finger], phase\n" + plan
        elif old.startswith("               'friction_static', 'friction_dynamic', 'initial_pose_seed', 'tube_mass_kg'}"):
            new = ("               'friction_static', 'friction_dynamic', 'initial_pose_seed', 'tube_mass_kg',\n"
                   "               'hand_tip_offset_uv_m', 'hand_shift_m', 'rotor_shift_xy_m', 'rotor_turn_deg'}\n"
                   "    required = allowed - {'friction_static', 'friction_dynamic', 'initial_pose_seed', 'tube_mass_kg',\n"
                   "                          'hand_tip_offset_uv_m', 'hand_shift_m', 'rotor_shift_xy_m', 'rotor_turn_deg'}\n")
        elif new.startswith("    if 'hand_tip_offset_uv_m' in value:"):
            new = ("    if 'rotor_shift_xy_m' in value:\n"
                   "        result['rotor_shift_xy_m'] = pair('rotor_shift_xy_m', .003)\n"
                   "    if 'rotor_turn_deg' in value:\n"
                   "        turn = value['rotor_turn_deg']\n"
                   "        if (isinstance(turn, bool) or not isinstance(turn, (int, float)) or\n"
                   "                not math.isfinite(float(turn)) or abs(float(turn)) > 3.):\n"
                   "            raise ValueError('rotor_turn_deg must be a finite number within +/-3')\n"
                   "        result['rotor_turn_deg'] = float(turn)\n" + new)
        elif new == "if not case['case_id'].startswith(('sweep-', 'v2-', 'v3-'))":
            # v5 cases are v5-...: with no extra prefix the output is byte-identical to the v4 runner
            new = f"if not case['case_id'].startswith({('sweep-', 'v2-', 'v3-', 'v4-') + tuple(extra_case_prefixes)!r})"
        elif old.startswith("if phase in ("):
            new = f"if phase in ({v3.HELD}, {HELD_V4}):"
        elif old.startswith("r['phase'] in ('hold'"):
            new = new.replace("'probe_retreat')]", "'probe_retreat','transfer')]")
        elif old.startswith("    result = {\n"):
            new = new.replace("        'hand_error': hand_error,\n",
                              "        'hand_error': hand_error,\n"
                              "        'rotor_hole_strict_geometry': rotor_hole_strict_geometry,\n"
                              "        'rotor_holes_geometry_safety_pass': rotor_holes_geometry_safety_pass,\n")
        elif old.startswith("    motion = {\n"):
            new = new.replace("        'hand_error': hand_error,\n",
                              "        'hand_error': hand_error,\n"
                              "        'rotor_hole_strict_geometry': rotor_hole_strict_geometry,\n")
        patches.append((old, new.replace(v3.HAND_ERROR, hand_error)))
    patches += rotor_patches(source, geometry)
    for old, new in patches:
        count = source.count(old)
        if count != 1:
            raise SystemExit(f"patch anchor found {count} times, expected once: {old[:70]!r}")
        source = source.replace(old, new)
    for marker in ("__TOUCHES__", "__CLEAR__", "__TOUCH__", "__VISITS__", "__CENTRE__", "__HOLES__", "__RADIUS__",
                   "__NOMINAL_GRASP__", "__WRIST__"):
        if marker in source:
            raise SystemExit(f"unfilled template marker {marker}")
    return source


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--touch-uv-mm", nargs="+", default=["0.8,0", "-0.8,0", "0,0.8", "0,-0.8"],
                        help="lateral offset of each touch at every visited hole, in that hole's u,v, mm")
    parser.add_argument("--clear-mm", type=float, default=3.0, help="tip height above the mouth between touches")
    parser.add_argument("--touch-mm", type=float, default=11.0, help="tip depth below the mouth at a touch")
    parser.add_argument("--holes", nargs="+", default=[f"{k}={v:g}" for k, v in DEFAULT_HOLES.items()],
                        help="visited holes in order, NAME=turn in deg from hole C about the rotor axis")
    parser.add_argument("--nominal-grasp", type=Path, required=True,
                        help="JSON with hand_to_tube (4x4, scripts/p_layer_v3/nominal_grasp.py)")
    parser.add_argument("--repair-mode", action="store_true",
                        help="accept --repair plan.json (closed-loop insertion at C); off keeps the runner unchanged")
    parser.add_argument("--extra-case-prefix", nargs="*", default=[],
                        help="also accept case ids with these prefixes (v5: v5-); none keeps the v4 runner unchanged")
    args = parser.parse_args()
    if any(not re.fullmatch(r"v[0-9]+-", p) for p in args.extra_case_prefix):
        raise SystemExit("a case prefix looks like v5-")
    nominal = json.loads(args.nominal_grasp.read_text())["hand_to_tube"]
    if len(nominal) != 4 or any(len(row) != 4 for row in nominal) or nominal[3] != [0.0, 0.0, 0.0, 1.0]:
        raise SystemExit("nominal grasp must be a homogeneous 4x4 matrix")
    items = [[float(x) for x in item.split(",")] for item in args.touch_uv_mm]
    if not items or any(len(t) != 2 for t in items) or any(max(map(abs, t)) > 2 for t in items):
        raise SystemExit("each touch needs u,v within 2 mm")
    holes = {}
    for item in args.holes:
        name, _, deg = item.partition("=")
        if not name.isalpha() or not name.isupper() or name == "C" or name in holes:
            raise SystemExit("hole names are distinct capital letters other than C")
        value = float(deg)
        if not 0 < abs(value) <= 180 or abs(value / 45 - round(value / 45)) > 1e-9:
            raise SystemExit("a hole turn is a non-zero multiple of 45 deg (the rotor's hole spacing)")
        holes[name] = value
    if not (0 < args.clear_mm <= 10 and 0 < args.touch_mm <= 20):
        raise SystemExit("clear must be in (0, 10] mm and touch in (0, 20] mm")
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite {args.output}")
    touches = [[t[0] / 1000, t[1] / 1000] for t in items]
    args.output.write_text(build(args.source.read_text(encoding="utf-8"), touches, args.clear_mm / 1000,
                                 args.touch_mm / 1000, nominal, holes, tuple(args.extra_case_prefix),
                                 args.repair_mode), encoding="utf-8")


if __name__ == "__main__":
    main()
