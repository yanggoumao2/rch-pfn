"""C replay check by the sealed rule (main 4571e68). Read-only, in memory; eligibility only (no outcome).
v3 (final seal 4162a15): last-step tube pose at end = insert_start_s.
v2: a replay without episode/motion.json gets its tube-pose rows marked UNVERIFIED (no other source is used).
Run on the HP via stdin from c-align/bin/scripts/fork_repair."""
import json, math, re, sys
from collections import Counter
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from oracle_tip import true_hand_to_tube
from c_align_plan import drift

T = Path("/home/yxy/data/projects/rch-pfn-team/diagnose/c-align")
E = Path("/home/yxy/data/projects/labutopia-20261021/artifacts/p-layer-c-align-20261214")
TOL_Q, TOL_F, TOL_T, TILT, TIP, WIN = 1e-5, 1e-5, 1e-6, 1.0, 0.02, 0.05

def leaves(v, p=""):
    if isinstance(v, bool) or v is None or isinstance(v, str): return {}
    if isinstance(v, (int, float)): return {p: float(v)}
    out = {}
    if isinstance(v, dict):
        for k, x in v.items(): out.update(leaves(x, f"{p}/{k}"))
    elif isinstance(v, list):
        for i, x in enumerate(v): out.update(leaves(x, f"{p}[{i}]"))
    return out

def tstart(r): return (r.get("action_start") or {}).get("time_s", r.get("time_s"))

def rows(run, t_end):
    out = []
    for line in (run / "episode" / "model-observations.jsonl").open():
        r = json.loads(line); t = tstart(r)
        if t is not None and t >= t_end: break
        out.append(r)
    return out

def category(name):
    base = re.sub(r"\[\d+\]$", "", name).rsplit("/", 1)[-1]
    if base.endswith("_rad_s") or base.endswith("_m_s"): return "velocity"
    if base == "time_s": return "time"
    if base == "physics_step": return "step"
    if base.endswith("_rad"): return "arm_position"
    if base.endswith("_m"): return "finger_position"
    return "other"

GROUPS = [("action_start", "arm_joint_positions_rad", "arm"), ("action_end", "arm_joint_positions_rad", "arm"),
          ("action_start", "target_arm_joint_positions_rad", "arm"), ("action_start", "finger_joint_positions_m", "finger"),
          ("action_end", "finger_joint_positions_m", "finger"), ("action_start", "target_finger_joint_positions_m", "finger")]

def state(rs):
    return {f"{b}.{f}": np.mean([r[b][f] for r in rs], axis=0) for b, f, _ in GROUPS}

def judge(sa, sb, where, fails, worst):
    for b, f, kind in GROUPS:
        d = np.abs(np.asarray(sa[f"{b}.{f}"]) - np.asarray(sb[f"{b}.{f}"]))
        val, tol = (float(d.sum()), TOL_Q) if kind == "arm" else (float(d.max()), TOL_F)
        key = f"{where} {b}.{f} ({'sum|dq| rad' if kind == 'arm' else 'max finger m'})"
        worst[key] = max(worst.get(key, 0.0), val)
        if val > tol: fails.append(f"{key} = {val:.3g} > {tol:g}")

plan = json.load(open(E / "c-plan.json"))
rec_of = {e["case"]: e for e in plan["episodes"]}
pairs = json.load(open(T / "replay-check.json"))["pairs"]
result, unver, worst, report = {}, {}, {}, {}
for p in pairs:
    orig, rep = Path(p["original"]), Path(p["repair"])
    case = orig.name
    t_end, t_d = float(rec_of[case]["insert_start_s"]), float(rec_of[case]["decision_time_s"])
    a, b = rows(orig, t_end), rows(rep, t_end)
    fails, note = [], ""
    if len(a) != len(b) or not a:
        fails.append(f"steps {len(a)} vs {len(b)}")
    else:
        missing = 0
        for ra, rb in zip(a, b):
            la, lb = leaves(ra), leaves(rb); missing += len(set(la) ^ set(lb))
            if ra.get("physics_step") != rb.get("physics_step"): fails.append("physics_step differs"); break
            for k in set(la) & set(lb):
                d = abs(la[k] - lb[k]) if math.isfinite(la[k]) and math.isfinite(lb[k]) else math.inf
                c = category(k)
                report[c] = max(report.get(c, 0.0), d)
                if c == "time" and d > TOL_T and "time" not in " ".join(fails): fails.append(f"time {k} = {d:.3g}")
        if missing: fails.append(f"missing_fields {missing}")
        win_a = [r for r in a[1:] if t_d - WIN - 1e-9 <= tstart(r) <= t_d + 1e-9]
        win_b = [r for r in b[1:] if t_d - WIN - 1e-9 <= tstart(r) <= t_d + 1e-9]
        if not win_a or len(win_a) != len(win_b): fails.append(f"t_d window rows {len(win_a)} vs {len(win_b)}")
        else: judge(state(win_a), state(win_b), "t_d", fails, worst)
        judge(state(a[-1:]), state(b[-1:]), "last", fails, worst)
        if not (orig / "episode" / "motion.json").exists() or not (rep / "episode" / "motion.json").exists():
            note = "tube pose UNVERIFIED: no episode/motion.json (" + ", ".join(sorted(f.name for f in (rep / "episode").glob("*motion*.json"))) + ")"
            unver[case] = note
        else:
            ma = json.load(open(orig / "episode" / "motion.json")); mb = json.load(open(rep / "episode" / "motion.json"))
            dr = drift(true_hand_to_tube(ma, t_d, WIN), true_hand_to_tube(mb, t_d, WIN))
            tip = math.hypot(dr["lateral_mm"], dr["axial_mm"])
            worst["t_d tube tilt mrad"] = max(worst.get("t_d tube tilt mrad", 0.0), dr["tilt_mrad"])
            worst["t_d tube tip mm"] = max(worst.get("t_d tube tip mm", 0.0), tip)
            if dr["tilt_mrad"] > TILT: fails.append(f"tube tilt {dr['tilt_mrad']:.3g} mrad > 1")
            if tip > TIP: fails.append(f"tube tip {tip:.3g} mm > 0.02")
            dl = drift(true_hand_to_tube(ma, t_end), true_hand_to_tube(mb, t_end))  # bd736c3a: end = insert_start_s, as plans_for line 85
            report["last-step tube tilt mrad (report only)"] = max(report.get("last-step tube tilt mrad (report only)", 0.0), dl["tilt_mrad"])
            report["last-step tube tip mm (report only)"] = max(report.get("last-step tube tip mm (report only)", 0.0), math.hypot(dl["lateral_mm"], dl["axial_mm"]))
    arm = rep.name[len(case) + 5:]
    result.setdefault(case, {})[arm] = fails
    print(rep.name, ("PASS" if not fails else "FAIL: " + "; ".join(fails[:4]) + (f" (+{len(fails)-4})" if len(fails) > 4 else "")) + (f" | {note}" if note else ""), flush=True)

ok = sorted(c for c, r in result.items() if len(r) == 2 and not any(r.values()) and c not in unver)
pend = sorted(c for c, r in result.items() if len(r) == 2 and not any(r.values()) and c in unver)
bad = sorted(set(result) - set(ok) - set(pend))
fam = lambda c: c.split("-")[3]
print("\n== pairs with both replays:", len(result), "| checkable:", len(ok), "| excluded:", len(bad), "| joint/finger pass but tube pose unverified:", len(pend))
print("checkable:", ok); print("excluded:", bad); print("unverified:", pend, unver)
print("checkable by family:", dict(sorted(Counter(map(fam, ok)).items())), "excluded by family:", dict(sorted(Counter(map(fam, bad)).items())))
print("== criterion maxima:"); [print(f"  {k}: {v:.3g}") for k, v in sorted(worst.items())]
print("== report-only maxima (all steps before insert_start, by category):"); [print(f"  {k}: {v:.3g}") for k, v in sorted(report.items())]
