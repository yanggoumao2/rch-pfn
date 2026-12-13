"""design3 (HP 2026-12-13; not committed): V6 pre-check gates and cross-check. Read-only, CPU, numpy only.
Rules: team-20261212/design/V6-里程碑1-判据-第2版-追加2.md (cb955941) sections D and E.
The FINAL verdict is diagnose2's v6m1_judge.py. This file is an independent re-implementation of the same written
rules, used only for G2 (two scripts agree) and for (d) while the judge lacks it; plus G3 (geometry) and the
results-only summary (reviewer2 R4).

  mirror    EXTRACT.json --config judge-v6pre.json --out mirror.json
  cross     JUDGE_OUT.json MIRROR.json --out cross.json              -> G2 (exit 0 pass, 4 fail)
  g1        JUDGE_OUT.json                                           -> G1 (exit 0 pass, 4 fail)
  g3        TWIN_MANIFEST_DIR TWIN_LAYER_DIR --levels 0.2,0.3,0.45,0.55 --out g3.json  -> G3 (exit 0 / 4)
  summarize JUDGE_OUT.json MIRROR.json                               -> prints only pass/fail and counts

Input formats: EXTRACT.json is v6_force_extract.py output {"episodes": [...]}; JUDGE_OUT.json is v6m1_judge.py --out.
Any path containing "sealed" is refused.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

PHYS_MINUS_LABEL_MM = 0.145   # physical radial clearance = label + 0.145 (gap_sweep_v5.json, correction 2)


def _refuse_sealed(*paths):
    for p in paths:
        if p is not None and "sealed" in str(p):
            raise SystemExit(f"refuse sealed: {p}")


# ---------------------------------------------------------------- per-stroke primitives (written rules, D.2-D.6)
def first_run(mask, m):
    """index where the first run of >= m consecutive True starts, else None"""
    n = 0
    for i, v in enumerate(mask):
        n = n + 1 if v else 0
        if n >= m:
            return i - m + 1
    return None


def reaction(stroke, mode):
    f = np.asarray(stroke["force"], float).reshape(-1, 3)
    if mode == "signed_stroke":
        d = np.asarray(stroke["dir"], float)
        return -(f @ (d / np.linalg.norm(d)))[:, None]
    if mode == "norm":
        return f
    raise ValueError(mode)


def scalar(v):
    v = np.asarray(v, float)
    return float(v[0]) if v.size == 1 else float(np.linalg.norm(v))


def contact_delta(t, r, tf, retreat, cfg):
    """(t0 or None, delta or None, reason). t0 = truth onset (truth_min_run cycles); delta over the (a) window."""
    i0 = first_run(tf > 0, cfg["truth_min_run"])
    if i0 is None:
        return None, None, "no contact"
    t0 = t[i0]
    b = (t >= t0 + cfg["baseline_s"][0]) & (t < t0 + cfg["baseline_s"][1])
    if b.sum() < 3 or np.any(tf[b] > 0):
        return t0, None, "baseline missing or touched"
    if cfg["window_mode"] == "plateau":
        if retreat is None:
            return t0, None, "no retreat_s"
        w = (t >= retreat - cfg["plat_s"]) & (t < retreat)
    elif cfg["window_mode"] == "onset":
        end = t0 + cfg["win_s"] if retreat is None else min(t0 + cfg["win_s"], retreat)
        w = (t >= t0) & (t < end)
    else:
        raise ValueError(cfg["window_mode"])
    if w.sum() < 2:
        return t0, None, "window empty"
    return t0, scalar(r[w].mean(0) - r[b].mean(0)), "ok"


def null_windows(t, r, tf, cfg):
    """(b): consecutive non-overlapping windows of the (a) window length, no truth contact within the guard."""
    L = cfg["plat_s"] if cfg["window_mode"] == "plateau" else cfg["win_s"]
    b0, b1 = cfg["baseline_s"]
    g = cfg["null_guard_s"]
    touched = t[tf > 0]
    out = []
    s = t[0] - b0
    while s + L <= t[-1]:
        if not np.any((touched >= s + b0 - g) & (touched <= s + L + g)):
            b = (t >= s + b0) & (t < s + b1)
            w = (t >= s) & (t < s + L)
            if b.sum() >= 3 and w.sum() >= 2:
                out.append(scalar(r[w].mean(0) - r[b].mean(0)))
        s += L
    return out


def detect(t, r, cfg):
    """noisy-channel detector (D.3): index of the first run of detect_m samples >= detect_k*sigma above the
    mean of the first detect_baseline_s of the stroke; None if none."""
    base = t < t[0] + cfg["detect_baseline_s"]
    cand = ~base
    if not cand.any() or not base.any():
        return None
    dev = r - r[base].mean(0)
    dev = dev[:, 0] if dev.shape[1] == 1 else np.linalg.norm(dev, axis=1)
    return first_run((dev >= cfg["detect_k"] * cfg["sigma_n"]) & cand, cfg["detect_m"])


def free_width(touches, step):
    """[(offset_mm, detected)] -> largest contiguous (in offset order) run without detection: span + step;
    0.0 if every touch detected; None if fewer than 3 touches."""
    if len(touches) < 3:
        return None
    best, run = 0.0, []
    for off, hit in sorted(touches):
        if hit:
            run = []
        else:
            run.append(off)
            best = max(best, run[-1] - run[0] + step)
    return float(best)


# ---------------------------------------------------------------- episode and aggregate
def mirror(eps, cfg):
    thr = cfg["k_sigma"] * cfg["sigma_n"]
    tol0, tol1 = cfg.get("d_tol_s", [-1 / 96, 0.10])
    per, nulls = [], []
    d_num = d_den = 0
    for ep in eps:
        deltas, invalid, lines, pairs = [], 0, {}, {}
        e_num = e_den = 0
        lags = []
        for s in ep.get("strokes", []):
            t = np.asarray(s["t"], float)
            tf = np.asarray(s["truth_force"], float)
            r = reaction(s, cfg["delta_mode"])
            t0, dl, why = contact_delta(t, r, tf, s.get("retreat_s"), cfg)
            if dl is not None:
                deltas.append(dl)
            elif t0 is not None:
                invalid += 1
            nulls += null_windows(t, r, tf, cfg)
            i = detect(t, r, cfg)
            if t0 is not None:
                e_den += 1
                if i is not None:
                    lags.append(float(t[i] - t0))
                    if t0 + tol0 - 1e-9 <= t[i] <= t0 + tol1 + 1e-9:
                        e_num += 1
            key = (s["axis"], int(s.get("pass", 0)))
            if cfg["c_mode"] == "free_width":
                lines.setdefault(key, []).append((float(s["offset_mm"]), i is not None))
            elif cfg["c_mode"] == "pair" and i is not None:
                pairs.setdefault(key, {})[int(np.sign(s["side"]))] = float(np.asarray(s["pos"], float)[i])
        widths = {}
        if cfg["c_mode"] == "free_width":
            for (ax, _), v in lines.items():
                w = free_width(v, cfg["c_step_mm"])
                if w is not None:
                    widths.setdefault(ax, []).append(w)
        elif cfg["c_mode"] == "pair":
            for (ax, _), v in pairs.items():
                if 1 in v and -1 in v:
                    widths.setdefault(ax, []).append(v[1] - v[-1])
        else:
            raise ValueError(cfg["c_mode"])
        axw = {ax: float(np.mean(v)) for ax, v in widths.items()}
        med = float(np.median(deltas)) if deltas else None
        per.append({"episode": ep["episode"], "gap_mm": ep["gap_mm"], "hole_pos": ep.get("hole_pos"),
                    "error": ep.get("error"), "contacts": len(deltas), "invalid": invalid, "median_delta_n": med,
                    "a_pass": bool(len(deltas) >= cfg["min_contacts"] and med is not None and med >= thr),
                    "width_mm": float(np.mean(list(axw.values()))) if axw else None, "axis_width_mm": axw,
                    "d_detected": e_num, "d_strokes_with_truth": e_den, "detect_lag_s": lags})
        d_num += e_num
        d_den += e_den
    n_exp = max(len(per), cfg.get("a_expected_episodes") or 0)
    a_ok = sum(p["a_pass"] for p in per)
    A = {"passed": int(a_ok), "of": n_exp, "rate": a_ok / n_exp if n_exp else 0.0, "need": cfg["a_frac"]}
    A["pass"] = bool(per) and A["rate"] >= cfg["a_frac"] - 1e-12
    over = int(sum(abs(x) >= thr for x in nulls))
    B = {"null_windows": len(nulls), "over_thr": over, "frac_over_thr": over / len(nulls) if nulls else None,
         "max_allowed": cfg["b_max_frac"], "min_windows": cfg["b_min_windows"]}
    B["pass"] = bool(nulls) and B["frac_over_thr"] <= cfg["b_max_frac"] and len(nulls) >= cfg["b_min_windows"]
    D = {"detected": d_num, "strokes_with_truth": d_den, "rate": d_num / d_den if d_den else None,
         "need": cfg.get("d_min_rate", 0.90), "tol_s": [tol0, tol1]}
    D["pass"] = D["rate"] is not None and D["rate"] >= D["need"] - 1e-12
    C = c_aggregate(per, cfg)
    return {"label": cfg.get("label"), "threshold_n": thr, "a": A, "b": B, "c": C, "d": D,
            "all_pass": bool(A["pass"] and B["pass"] and C["pass"] and D["pass"]), "episodes": per,
            "null_deltas_n": nulls}


def c_aggregate(per, cfg):
    est = [(p["gap_mm"], p["hole_pos"], p["width_mm"]) for p in per if p["width_mm"] is not None]
    if cfg.get("c_hole_pos_only"):
        est = [e for e in est if e[1] in cfg["c_hole_pos_only"]]
    lo_l, hi_l = cfg["levels_mm"]
    lo = np.array([w for g, _, w in est if abs(g - lo_l) < 1e-9])
    hi = np.array([w for g, _, w in est if abs(g - hi_l) < 1e-9])
    need = cfg.get("c_min_per_level", 3)
    C = {"levels_mm": [lo_l, hi_l], "n_lo": len(lo), "n_hi": len(hi), "min_per_level": need, "pass": False,
         "dropped": [{"episode": p["episode"], "gap_mm": p["gap_mm"], "why": p.get("error") or "no width"}
                     for p in per if p["width_mm"] is None]}
    by_level = {}
    for g, _, w in est:
        by_level.setdefault(g, []).append(w)
    lv = sorted(by_level)
    means = [float(np.mean(by_level[g])) for g in lv]
    C["monotonic_report_only"] = {"levels": lv, "mean_width_mm": means,
                                  "non_decreasing": bool(all(b >= a for a, b in zip(means, means[1:]))),
                                  "spearman": spearman([e[0] for e in est], [e[2] for e in est])}
    if len(lo) < need or len(hi) < need:
        C["note"] = f"fewer than {need} episodes with an estimate at a main level"
        return C
    true = cfg["true_width_diff_mm"]
    diff = float(hi.mean() - lo.mean())
    sp = float(np.sqrt((lo.var(ddof=1) + hi.var(ddof=1)) / 2))
    dp = diff / sp if sp > 0 else (math.inf if diff > 0 else (-math.inf if diff < 0 else 0.0))
    pos = {}
    for h in sorted({e[1] for e in est}, key=str):
        l = [w for g, hh, w in est if hh == h and abs(g - lo_l) < 1e-9]
        u = [w for g, hh, w in est if hh == h and abs(g - hi_l) < 1e-9]
        pos[str(h)] = float(np.mean(u) - np.mean(l)) if l and u else None
    c1 = dp >= cfg["c_dprime"]
    c2 = bool(pos) and all(v is not None and v > 0 for v in pos.values())
    c3 = cfg["c_scale"][0] * true <= diff <= cfg["c_scale"][1] * true
    C.update(mean_lo=float(lo.mean()), mean_hi=float(hi.mean()), diff_mm=diff, true_diff_mm=true, pooled_sd=sp,
             dprime=float(dp), diff_by_hole_pos=pos, c1_dprime=bool(c1), c2_direction=bool(c2), c3_scale=bool(c3))
    C["pass"] = bool(c1 and c2 and c3)
    return C


def spearman(x, y):
    if len(x) < 3:
        return None
    rx = np.argsort(np.argsort(x, kind="stable"), kind="stable").astype(float)
    ry = np.argsort(np.argsort(y, kind="stable"), kind="stable").astype(float)
    # average ranks for ties
    for arr, src in ((rx, np.asarray(x, float)), (ry, np.asarray(y, float))):
        for v in np.unique(src):
            m = src == v
            arr[m] = arr[m].mean()
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


# ---------------------------------------------------------------- G1, G2
def g1(judge_out):
    b = judge_out["b"]
    ok = b.get("frac_over_thr") is not None and b["frac_over_thr"] <= 0.05 and b["null_windows"] >= 64
    return {"gate": "G1", "pass": bool(ok), "null_windows": b["null_windows"], "frac_over_thr": b["frac_over_thr"],
            "rule": "(b) frac |delta0| >= 0.30 N <= 5% and >= 64 null windows (twin episodes, precheck algorithm)"}


def cross(judge_out, mine, tol_n=0.01, tol_d=0.01):
    J = {e["episode"]: e for e in judge_out["episodes"]}
    M = {e["episode"]: e for e in mine["episodes"]}
    issues = []
    if set(J) != set(M):
        issues.append(f"episode sets differ: {sorted(set(J) ^ set(M))}")
    for k in sorted(set(J) & set(M)):
        j, m = J[k], M[k]
        if j["a_pass"] != m["a_pass"]:
            issues.append(f"{k}: a_pass judge {j['a_pass']} mine {m['a_pass']}")
        if j["contacts"] != m["contacts"]:
            issues.append(f"{k}: contacts judge {j['contacts']} mine {m['contacts']}")
        jm, mm = j["median_delta_n"], m["median_delta_n"]
        if (jm is None) != (mm is None) or (jm is not None and abs(jm - mm) >= tol_n):
            issues.append(f"{k}: median delta judge {jm} mine {mm}")
    jb, mb = judge_out["b"], mine["b"]
    if jb["null_windows"] != mb["null_windows"]:
        issues.append(f"(b) windows judge {jb['null_windows']} mine {mb['null_windows']}")
    jf, mf = jb.get("frac_over_thr"), mb.get("frac_over_thr")
    if (jf is None) != (mf is None) or (jf is not None and abs(jf - mf) > 1e-12):
        issues.append(f"(b) frac judge {jf} mine {mf}")
    for key in ("a", "b"):
        if judge_out[key]["pass"] != mine[key]["pass"]:
            issues.append(f"({key}) verdict judge {judge_out[key]['pass']} mine {mine[key]['pass']}")
    d_note = "judge has no (d): G2 compares (a)(b) only (recorded)"
    if "d" in judge_out:
        d_note = "compared"
        jr, mr = judge_out["d"].get("rate"), mine["d"].get("rate")
        if (jr is None) != (mr is None) or (jr is not None and abs(jr - mr) >= tol_d):
            issues.append(f"(d) rate judge {jr} mine {mr}")
    return {"gate": "G2", "pass": not issues, "issues": issues, "d": d_note,
            "rule": "same per-episode (a) verdict and contact count, |median delta diff| < 0.01 N, same (b) window "
                    "count and fraction, same (a)(b) verdicts, (d) rate diff < 0.01 when the judge has (d)"}


# ---------------------------------------------------------------- G3 geometry (追加2 E)
def chord(c, d):
    return 2 * math.sqrt(c * c - d * d) if d < c else 0.0


def g3_episode(motion, label_mm, min_chord=0.25):
    """per hole A/B: perpendicular offset of the u line (|dv|) and of the v line (|du|) between the tube tip and the
    actual hole axis; main = |tip_error_perp - mouth_offset_perp| with tip_error_uv (hole C frame) mapped through
    world into A/B axes; conservative = |mouth_offset_perp| + |tip_error|."""
    holes = motion["perturbation"]["rotor"]["holes"]
    te = np.asarray(motion["hand_error"]["tip_error_uv_m"], float) * 1000
    C = holes["C"]
    e_w = te[0] * np.asarray(C["u_world"], float) + te[1] * np.asarray(C["v_world"], float)
    c = label_mm + PHYS_MINUS_LABEL_MM
    out = {}
    for h in ("A", "B"):
        H = holes[h]
        off = np.asarray(H["mouth_offset_uv_m"], float) * 1000
        eu, ev = float(e_w @ np.asarray(H["u_world"], float)), float(e_w @ np.asarray(H["v_world"], float))
        d_u_line = abs(ev - off[1]); d_v_line = abs(eu - off[0])
        cons_u = abs(off[1]) + float(np.linalg.norm(te)); cons_v = abs(off[0]) + float(np.linalg.norm(te))
        rec = {"c_mm": c, "d_u_line_mm": d_u_line, "d_v_line_mm": d_v_line,
               "chord_u_mm": chord(c, d_u_line), "chord_v_mm": chord(c, d_v_line),
               "cons_chord_u_mm": chord(c, cons_u), "cons_chord_v_mm": chord(c, cons_v)}
        rec["measurable"] = rec["chord_u_mm"] >= min_chord and rec["chord_v_mm"] >= min_chord
        rec["measurable_conservative"] = rec["cons_chord_u_mm"] >= min_chord and rec["cons_chord_v_mm"] >= min_chord
        rec["measurable_0p5_report"] = rec["chord_u_mm"] >= 0.5 and rec["chord_v_mm"] >= 0.5
        out[h] = rec
    return out


def g3(manifest_dir: Path, layer_dir: Path, levels, main_levels=(0.2, 0.55), role_tag="-xs"):
    eps = json.loads((manifest_dir / "episodes.json").read_text())["episodes"]
    rows = []
    for e in eps:
        g = e["radial_clearance_label_mm"]
        if role_tag not in e["episode_id"] or not any(abs(g - x) < 1e-9 for x in levels):
            continue
        mp = layer_dir / "runs" / e["episode_id"].lower() / "episode" / "motion.json"
        if not mp.exists():
            rows.append({"episode": e["episode_id"], "level": g, "error": "missing twin run"}); continue
        holes = g3_episode(json.loads(mp.read_text()), g)
        rows.append({"episode": e["episode_id"], "level": g, "repeat": e.get("repeat"), "holes": holes,
                     "ok": any(holes[h]["measurable"] for h in holes),
                     "ok_conservative_report": any(holes[h]["measurable_conservative"] for h in holes)})
    main = [r for r in rows if any(abs(r["level"] - x) < 1e-9 for x in main_levels)]
    n_need = 3 * len(main_levels)
    ok = len(main) >= n_need and all(r.get("ok") for r in main)
    return {"gate": "G3", "pass": bool(ok), "main_levels": list(main_levels), "episodes_checked_main": len(main),
            "episodes_ok_main": int(sum(bool(r.get("ok")) for r in main)), "rows": rows,
            "rule": "every episode at 0.20 and 0.55 (3 each): at least one of holes A/B has predicted free chord "
                    ">= 0.25 mm on BOTH its u and v line (static in-hand error only; tracking error not included)"}


# ---------------------------------------------------------------- results-only summary (R4)
def summarize(judge_out, mine):
    """prints pass/fail and counts only; no widths, no forces (reviewer2 R4)."""
    d = judge_out.get("d", mine["d"])
    d_src = "judge" if "d" in judge_out else "g_checks (judge lacks (d))"
    c = judge_out["c"]
    # c_min_per_level: judge may still use >= 2; apply the written >= 3 here as well
    n_ok = c.get("n_lo", 0) >= 3 and c.get("n_hi", 0) >= 3
    c_pass = bool(c.get("pass")) and n_ok
    # 追加2 D.8: geometry no-conclusion rule (written before data)
    lo = judge_out["config"]["levels_mm"][0]
    zero_eps = sum(1 for e in mine["episodes"] if abs(e["gap_mm"] - lo) < 1e-9
                   and sum(1 for w in e["axis_width_mm"].values() if w == 0.0) >= 2)
    verdict_c = "预检无结论（几何）" if (not c_pass and zero_eps > 1) else ("过" if c_pass else "不过")
    lines = [
        f"label: {judge_out.get('label')}",
        f"(a) {'过' if judge_out['a']['pass'] else '不过'}  回合 {judge_out['a']['passed']}/{max(judge_out['a']['episodes'], judge_out['a'].get('expected') or 0)}",
        f"(b) {'过' if judge_out['b']['pass'] else '不过'}  对照窗口 {judge_out['b']['null_windows']}",
        f"(c) {verdict_c}  有估计回合 低档 {c.get('n_lo', 0)} 高档 {c.get('n_hi', 0)}（每档需 ≥3）",
        f"(d) {'过' if d['pass'] else '不过'}  来源 {d_src}",
        f"四项全过: {bool(judge_out['a']['pass'] and judge_out['b']['pass'] and c_pass and d['pass'])}（预检，不作里程碑判定）",
    ]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("mirror"); p.add_argument("extract", type=Path); p.add_argument("--config", type=Path, required=True); p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("cross"); p.add_argument("judge", type=Path); p.add_argument("mine", type=Path); p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("g1"); p.add_argument("judge", type=Path); p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("g3"); p.add_argument("manifest", type=Path); p.add_argument("layer", type=Path)
    p.add_argument("--levels", required=True); p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("summarize"); p.add_argument("judge", type=Path); p.add_argument("mine", type=Path)
    a = ap.parse_args()
    _refuse_sealed(*[v for v in vars(a).values() if isinstance(v, Path)])
    rc = 0
    if a.cmd == "mirror":
        cfg = json.loads(a.config.read_text())
        r = mirror(json.loads(a.extract.read_text())["episodes"], cfg)
        a.out.write_text(json.dumps(r, ensure_ascii=False) + "\n")
        print("mirror written (no numbers printed)")
    elif a.cmd in ("cross", "g1", "g3"):
        if a.cmd == "cross":
            r = cross(json.loads(a.judge.read_text()), json.loads(a.mine.read_text()))
        elif a.cmd == "g1":
            r = g1(json.loads(a.judge.read_text()))
        else:
            r = g3(a.manifest, a.layer, [float(x) for x in a.levels.split(",")])
        a.out.write_text(json.dumps(r, ensure_ascii=False, indent=1) + "\n")
        print(f"{r['gate']}: {'PASS' if r['pass'] else 'FAIL'}")
        rc = 0 if r["pass"] else 4
    else:
        print(summarize(json.loads(a.judge.read_text()), json.loads(a.mine.read_text())))
    sys.exit(rc)


if __name__ == "__main__":
    main()
