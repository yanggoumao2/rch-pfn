"""diagnose3: V6 milestone-1 judge, FINAL (read-only, CPU, numpy only). Successor of diagnose2's v6m1_judge.py
(6d3c1c6c -> 7cb1954d -> local 372e18b8); not committed. Rules: design2 《V6-里程碑1-判据-第2版.md》 (4c858d6c) sec. 5,
追加1 (dc6eeb7b), reviewer2 R3/R4/R7/N5 and the lead's rulings (HP 2026-12-13). All constants live in CONFIG and the two
fixed config files judge-final-d1.json (milestone, D1) / judge-final-ding-precheck.json (pre-check, ding-uv, small only).

Episode:  {"episode", "gap_mm", "hole_pos", "strokes": [...], optional "physics_ok", "error"}
Stroke:   {"axis": "<hole>-u|v", "side": +1|-1, "pass", "dir": [3] unit motion direction (world),
           "t": [s], "force": [[fx,fy,fz]] noisy sensor force (96 Hz), "truth_force": [N] (0 = no truth contact in the
           sensor cycle; the >=3-physics-steps rule is applied by the extractor), "pos": [mm] hand along the axis,
           "retreat_s", optional "offset_mm" (ding), "t_det" (controller detection, smoke)}

delta_mode  "signed_stroke": Delta of the reaction -F.dir (wall-ward positive; D1)
            "norm": modulus of the 3-D mean difference (ding)
(a) per episode: >= min_contacts truth-contact strokes and median Delta >= k_sigma*sigma_n; need >= a_frac of episodes
    (denominator max(present, a_expected_episodes)).
(b) non-overlapping null windows, length = (a) window (win_s for onset, plat_n samples for plateau), no truth contact within
    null_guard_s; |Delta| >= thr in <= b_max_frac, and >= b_min_windows windows.
(c) noisy-force detector (stroke-start baseline detect_baseline_s, >= detect_k*sigma for detect_m samples);
      c_mode "pair": width per (axis, pass) = pos(+) - pos(-), mean over passes, episode = mean over axes (D1)
      c_mode "free_width": per line (<hole>-u, <hole>-v, all passes pooled) width = span of the longest run of touches
        without detection + c_step_mm; a line where every touch is detected has width 0 (still an estimate, 追加2 D.7);
        a line with < 3 touches has no estimate; a touch whose detector baseline already touches truth is counted as
        "contact" (conservative: it can only shorten a free run) and reported; episode = mean over lines (ding)
    levels lo/hi: each needs >= c_min_per_level episodes with an estimate (R3) else (c) fails; d' >= c_dprime;
    diff > 0 at every hole_pos; diff within c_scale x true_width_diff_mm.
    c_geom_inconclusive (追加2 D.8, pre-check): if (c) fails and more than 1 episode of the low level has >= 2 lines of
    width 0, the verdict is "预检无结论（几何）" instead of "不过".
    Monotonic report (per-level means non-decreasing, slope, Spearman): report only, written ONLY to --report-out.
(d) detection rate (N5, 追加2 D.4, FIXED): denominator = every stroke with a truth onset t0 (a stroke whose detector
    baseline already touches truth stays in the denominator as a miss and is counted); numerator = detector onset in
    [t0 - 1/96 s, t0 + 0.10 s]; need >= 0.90.
milestone_pass = a and b and c (and d if d_required).
"auto" defaults (so that design3's v6pre/judge-v6pre.json works unchanged): for c_mode free_width (ding, open loop,
no detector control) d_required = false (lead ruling HP 2026-12-13, made after seeing the twin 66 %),
output_mode = three_only, c_geom_inconclusive = true; for c_mode pair (D1) d_required = true, output_mode = full,
c_geom_inconclusive = false.
output_mode "three_only" (R4, reviewer3): --out and stdout carry only pass flags, the counts the criteria use and the
reasons for dropped episodes - no widths, Deltas, d', slope. --full-out (optional) writes the full detail for the
lead/reviewer; --report-out the monotonic report. mode "smoke": only the three D1 smoke items, no report.
"""
import argparse, json
from pathlib import Path
import numpy as np

CONFIG = {
    "label": None, "mode": "milestone", "output_mode": "auto",
    "delta_mode": "signed_stroke",
    "sigma_n": 0.1, "k_sigma": 3.0,
    "truth_min_run": 1,
    "baseline_s": [-0.10, -0.02],
    "window_mode": "plateau", "win_s": 0.05, "plat_s": 0.02, "plat_n": 2,   # plateau = last plat_n sensor samples
                                                                         # before retreat_s (96 Hz: 2 samples ~ 20 ms)
    "min_contacts": 8, "a_frac": 7 / 8, "a_expected_episodes": None,
    "b_max_frac": 0.05, "b_min_windows": 64, "null_guard_s": 0.02,
    "detect_k": 5.0, "detect_m": 3, "detect_baseline_s": 0.10,
    "c_mode": "pair", "c_step_mm": 0.25,
    "levels_mm": [0.2, 0.55], "true_width_diff_mm": 0.70, "c_dprime": 2.0, "c_scale": [0.5, 1.5],
    "c_min_per_level": 3, "c_hole_pos_only": None, "c_geom_inconclusive": "auto",
    "d_required": "auto", "d_min_rate": 0.90, "d_tol_s": [-1 / 96, 0.10],   # [early, late] relative to t0, fixed (追加2 D.4)
    "smoke_min_strokes": 6, "smoke_strokes_per_hole": 8,
}


def dval(v):
    return float(v[0]) if len(v) == 1 else float(np.linalg.norm(v))


def runs_start(mask, m):
    c = 0
    for i, v in enumerate(mask):
        c = c + 1 if v else 0
        if c >= m:
            return i - m + 1
    return None


def react_of(s, cfg):
    f = np.asarray(s["force"], float).reshape(-1, 3); d = np.asarray(s["dir"], float)
    return -(f @ (d / np.linalg.norm(d)))[:, None] if cfg["delta_mode"] == "signed_stroke" else f


def stroke_delta(s, t, react, tf, cfg):
    i0 = runs_start(tf > 0, cfg["truth_min_run"])
    res = {"contact": i0 is not None}
    if i0 is None:
        return res
    t0 = t[i0]; res["t0"] = float(t0)
    b = (t >= t0 + cfg["baseline_s"][0]) & (t < t0 + cfg["baseline_s"][1])
    if b.sum() < 3 or (tf[b] > 0).any():
        res["invalid"] = "baseline missing or touched"; return res
    r = s.get("retreat_s")
    if cfg["window_mode"] == "plateau":
        if r is None:
            res["invalid"] = "no retreat_s for plateau window"; return res
        idx = np.where(t < r - 1e-9)[0][-cfg["plat_n"]:]
        w = np.zeros(len(t), bool); w[idx] = True
        if len(idx) < cfg["plat_n"]:
            res["invalid"] = "window empty"; return res
    else:
        end = t0 + cfg["win_s"] if r is None else min(t0 + cfg["win_s"], r)
        w = (t >= t0) & (t < end)
    if w.sum() < 2:
        res["invalid"] = "window empty"; return res
    res.update(delta=dval(react[w].mean(0) - react[b].mean(0)), n_win=int(w.sum()), n_base=int(b.sum()))
    return res


def null_deltas(t, react, tf, cfg):
    b0, b1 = cfg["baseline_s"]; g = cfg["null_guard_s"]
    touched = t[tf > 0]
    if cfg["window_mode"] == "plateau":   # windows of plat_n consecutive samples, same as the (a) window
        out, n = [], cfg["plat_n"]
        i = int(np.searchsorted(t, t[0] - b0 - 1e-9))
        while i + n <= len(t):
            lo, hi = t[i] + b0 - g, t[i + n - 1] + g
            if not ((touched >= lo) & (touched <= hi)).any():
                b = (t >= t[i] + b0) & (t < t[i] + b1)
                if b.sum() >= 3:
                    out.append(dval(react[i:i + n].mean(0) - react[b].mean(0)))
            i += n
        return out
    out, L = [], cfg["win_s"]
    t0 = t[0] - b0
    while t0 + L <= t[-1] + 1e-12:
        lo, hi = t0 + b0 - g, t0 + L + g
        if not ((touched >= lo) & (touched <= hi)).any():
            b = (t >= t0 + b0) & (t < t0 + b1); w = (t >= t0) & (t < t0 + L)
            if b.sum() >= 3 and w.sum() >= 2:
                out.append(dval(react[w].mean(0) - react[b].mean(0)))
        t0 += L
    return out


def detect(react, t, tf, cfg):
    """index of the detector onset or None; 'bad_baseline' if the stroke-start baseline touches truth."""
    base = t < t[0] + cfg["detect_baseline_s"]
    if base.sum() < 3 or base.all():
        return None, "baseline too short"
    if (tf[base] > 0).any():
        return None, "baseline touched"
    dev = react - react[base].mean(0)
    dev = dev[:, 0] if dev.shape[1] == 1 else np.linalg.norm(dev, axis=1)
    return runs_start((dev >= cfg["detect_k"] * cfg["sigma_n"]) & ~base, cfg["detect_m"]), None


def free_width(touches, step):
    """touches [(offset_mm, detected)] -> width of the longest run without detection (+ one step); None if none free."""
    touches = sorted(touches)
    best, cur = 0.0, []
    for off, hit in touches:
        cur = [] if hit else cur + [off]
        if cur:
            best = max(best, cur[-1] - cur[0] + step)
    return float(best) if best > 0 else None


def ranks(x):
    x = np.asarray(x, float); o = np.argsort(x, kind="mergesort"); r = np.empty(len(x)); r[o] = np.arange(len(x))
    for v in np.unique(x):
        k = x == v; r[k] = r[k].mean()
    return r


def spearman(x, y):
    if len(x) < 3:
        return None
    rx, ry = ranks(x), ranks(y)
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def resolve(cfg):
    cfg = dict(cfg)
    ding = cfg["c_mode"] == "free_width"
    if cfg["d_required"] == "auto":
        cfg["d_required"] = not ding
    if cfg["output_mode"] == "auto":
        cfg["output_mode"] = "three_only" if (ding or cfg["mode"] == "smoke") else "full"
    if cfg["c_geom_inconclusive"] == "auto":
        cfg["c_geom_inconclusive"] = ding
    t = cfg["d_tol_s"]
    cfg["d_tol_s"] = [float(t[0]), float(t[1])] if isinstance(t, (list, tuple)) else [-float(cfg.get("d_early_s", 1 / 96)), float(t)]
    return cfg


def judge(eps, cfg):
    cfg = resolve(cfg)
    thr = cfg["k_sigma"] * cfg["sigma_n"]
    per_ep, nulls, est = [], [], []
    d_hit = d_n = d_bt = 0
    for ep in eps:
        deltas, invalid, det, lines, smoke, fw_bt = [], 0, {}, {}, {}, 0
        e_hit = e_n = e_bt = 0
        for s in ep.get("strokes", []):
            t = np.asarray(s["t"], float); tf = np.asarray(s["truth_force"], float); react = react_of(s, cfg)
            res = stroke_delta(s, t, react, tf, cfg)
            if res.get("invalid"):
                invalid += 1
            elif res["contact"]:
                deltas.append(res["delta"])
            nulls += null_deltas(t, react, tf, cfg)
            i, why = detect(react, t, tf, cfg)
            p = None if i is None else float(np.asarray(s["pos"], float)[i])
            if res["contact"]:
                e_n += 1
                if why is not None:
                    e_bt += 1
                elif i is not None and res["t0"] + cfg["d_tol_s"][0] - 1e-9 <= t[i] <= res["t0"] + cfg["d_tol_s"][1] + 1e-9:
                    e_hit += 1
            hole = s["axis"].split("-")[0]
            sm = smoke.setdefault(hole, [0, 0]); sm[0] += 1
            sm[1] += int(s.get("t_det") is not None and s.get("retreat_s") is not None)
            if cfg["c_mode"] == "free_width":
                lines.setdefault(s["axis"], []).append((float(s["offset_mm"]), p is not None or why is not None))
                fw_bt += int(why is not None)
            elif p is not None:
                det.setdefault((s["axis"], s.get("pass", 0)), {})[int(np.sign(s["side"]))] = p
        widths, no_w = {}, []
        if cfg["c_mode"] == "free_width":
            for ax, v in sorted(lines.items()):
                if len(v) < 3:
                    no_w.append(f"{ax}: fewer than 3 touches")
                else:
                    widths.setdefault(ax, []).append(free_width(v, cfg["c_step_mm"]) or 0.0)
        else:
            for (ax, ps), v in sorted(det.items()):
                if 1 in v and -1 in v:
                    widths.setdefault(ax, []).append(v[1] - v[-1])
                else:
                    no_w.append(f"{ax} pass {ps}: one side not detected")
        d_hit += e_hit; d_n += e_n; d_bt += e_bt
        med = float(np.median(deltas)) if deltas else None
        ok = len(deltas) >= cfg["min_contacts"] and med is not None and med >= thr
        w = float(np.mean([np.mean(x) for x in widths.values()])) if widths else None
        reason = None
        if w is None:
            reason = ep.get("error") or ("no strokes" if not ep.get("strokes") else "no line/axis with a width: " + "; ".join(no_w))
        per_ep.append({"episode": ep["episode"], "gap_mm": ep["gap_mm"], "hole_pos": ep.get("hole_pos"),
                       "contacts": len(deltas), "invalid": invalid, "median_delta_n": med, "a_pass": bool(ok),
                       "width_mm": w, "widths_by_line": {k: float(np.mean(v)) for k, v in widths.items()},
                       "no_width": no_w, "no_estimate_reason": reason,
                       "detect_hits": e_hit, "detect_strokes": e_n, "detect_baseline_touched": e_bt,
                       "free_width_baseline_touched_as_contact": fw_bt,
                       "zero_width_lines": int(sum(1 for v in widths.values() if v and v[0] == 0.0)) if cfg["c_mode"] == "free_width" else None,
                       "smoke": smoke, "physics_ok": ep.get("physics_ok")})
        if w is not None:
            est.append((ep["gap_mm"], ep.get("hole_pos"), w))
    n_a = max(len(per_ep), cfg["a_expected_episodes"] or 0)
    a_rate = float(sum(e["a_pass"] for e in per_ep) / n_a) if n_a else 0.0
    A = {"episodes": len(per_ep), "expected": cfg["a_expected_episodes"], "passed": int(sum(e["a_pass"] for e in per_ep)),
         "rate": a_rate, "need": cfg["a_frac"], "pass": bool(per_ep) and a_rate >= cfg["a_frac"] - 1e-12}
    nf = float(np.mean([abs(x) >= thr for x in nulls])) if nulls else None
    B = {"null_windows": len(nulls), "frac_over_thr": nf, "max_allowed": cfg["b_max_frac"], "min_windows": cfg["b_min_windows"],
         "abs_delta_p50_p95": [float(np.percentile(np.abs(nulls), q)) for q in (50, 95)] if nulls else None,
         "pass": nf is not None and nf <= cfg["b_max_frac"] and len(nulls) >= cfg["b_min_windows"]}
    d_rate = d_hit / d_n if d_n else None
    D = {"truth_contact_strokes": d_n, "detected_in_tolerance": d_hit, "baseline_touched_counted_as_miss": d_bt,
         "rate": d_rate, "need": cfg["d_min_rate"], "tol_s": cfg["d_tol_s"], "required": cfg["d_required"],
         "pass": d_rate is not None and d_rate >= cfg["d_min_rate"] - 1e-12}
    pool = [e for e in per_ep if cfg["c_hole_pos_only"] is None or e["hole_pos"] in cfg["c_hole_pos_only"]]
    if cfg["c_hole_pos_only"] is not None:
        est = [e for e in est if e[1] in cfg["c_hole_pos_only"]]
    lv = cfg["levels_mm"]
    by_level = {}
    for e in pool:
        k = f"{e['gap_mm']:g}"; c = by_level.setdefault(k, {"episodes": 0, "with_estimate": 0})
        c["episodes"] += 1; c["with_estimate"] += int(e["width_mm"] is not None)
    C = {"levels_mm": lv, "hole_pos_only": cfg["c_hole_pos_only"], "min_per_level": cfg["c_min_per_level"],
         "valid_episodes_by_level": by_level,
         "dropped": [{"episode": e["episode"], "gap_mm": e["gap_mm"], "reason": e["no_estimate_reason"]} for e in pool if e["width_mm"] is None],
         "pass": False}
    lo = np.array([w for g, _, w in est if abs(g - lv[0]) < 1e-9]); hi = np.array([w for g, _, w in est if abs(g - lv[1]) < 1e-9])
    C.update(n_lo=len(lo), n_hi=len(hi))
    if len(lo) >= cfg["c_min_per_level"] and len(hi) >= cfg["c_min_per_level"] and len(lo) >= 2 and len(hi) >= 2:
        true = cfg["true_width_diff_mm"] or 2 * (lv[1] - lv[0])
        diff = float(hi.mean() - lo.mean()); sp = float(np.sqrt((lo.var(ddof=1) + hi.var(ddof=1)) / 2))
        dp = diff / sp if sp > 0 else (float("inf") * np.sign(diff) if diff else 0.0)
        pos = {}
        for h in sorted({e[1] for e in est}, key=str):
            l = [w for g, hh, w in est if hh == h and abs(g - lv[0]) < 1e-9]; u = [w for g, hh, w in est if hh == h and abs(g - lv[1]) < 1e-9]
            pos[str(h)] = float(np.mean(u) - np.mean(l)) if l and u else None
        c1 = dp >= cfg["c_dprime"]; c2 = bool(pos) and all(v is not None and v > 0 for v in pos.values())
        c3 = cfg["c_scale"][0] * true <= diff <= cfg["c_scale"][1] * true
        C.update(mean_lo=float(lo.mean()), mean_hi=float(hi.mean()), diff_mm=diff, true_diff_mm=true, pooled_sd=sp,
                 dprime=float(dp), diff_by_hole_pos=pos, c1_dprime=bool(c1), c2_direction=bool(c2), c3_scale=bool(c3))
        C["pass"] = bool(c1 and c2 and c3)
    else:
        C["note"] = f"fewer than {cfg['c_min_per_level']} episodes with an estimate at a level (R3) -> (c) fails"
    C["verdict"] = "过" if C["pass"] else "不过"
    if cfg["c_geom_inconclusive"]:
        nz = sum(1 for e in pool if abs(e["gap_mm"] - lv[0]) < 1e-9 and (e["zero_width_lines"] or 0) >= 2)
        C["geom_low_level_episodes_with_2plus_zero_lines"] = nz
        if not C["pass"] and nz > 1:
            C["verdict"] = "预检无结论（几何）"
    g_all = np.array([e[0] for e in est]); w_all = np.array([e[2] for e in est])
    lvls = sorted({float(g) for g in g_all})
    means = [float(w_all[np.abs(g_all - g) < 1e-9].mean()) for g in lvls]
    C["monotonic_report_only"] = {
        "levels": lvls, "n": int(len(est)), "level_means_mm": means,
        "non_decreasing": bool(all(b >= a for a, b in zip(means, means[1:]))) if len(means) >= 2 else None,
        "slope_width_per_gap": float(np.polyfit(g_all, w_all, 1)[0]) if len(set(g_all.tolist())) >= 2 else None,
        "spearman": spearman(g_all, w_all)}
    S = None
    if cfg["mode"] == "smoke":
        S = []
        for e in per_ep:
            holes = e["smoke"]
            S.append({"episode": e["episode"],
                      "1_physics_ok": e["physics_ok"],
                      "2_both_holes_entered": len(holes) >= 2 and all(v[0] > 0 for v in holes.values()),
                      "3_strokes_detected_and_retreated": {h: f"{v[1]}/{cfg['smoke_strokes_per_hole']}" for h, v in holes.items()},
                      "3_pass": len(holes) >= 2 and all(v[1] >= cfg["smoke_min_strokes"] for v in holes.values())})
    passed = A["pass"] and B["pass"] and C["pass"] and (D["pass"] or not cfg["d_required"])
    return {"label": cfg["label"], "config": cfg, "threshold_n": thr, "a": A, "b": B, "c": C, "d": D, "smoke": S,
            "milestone_pass": bool(passed), "episodes": per_ep}


def three_only(r):
    """R4 (reviewer3): pass flags, the counts the criteria use, reasons for dropped episodes. No widths, Deltas, d',
    slope or monotonic report."""
    a, b, c, d = r["a"], r["b"], r["c"], r["d"]
    if r["smoke"] is not None:
        return {"label": r["label"], "output_mode": "three_only", "smoke": r["smoke"]}
    n_over = None if b["frac_over_thr"] is None else int(round(b["frac_over_thr"] * b["null_windows"]))
    return {"label": r["label"], "output_mode": "three_only",
            "a": {"passed_episodes": a["passed"], "episodes": a["episodes"], "expected": a["expected"], "need_frac": a["need"], "pass": a["pass"]},
            "b": {"null_windows": b["null_windows"], "windows_over_thr": n_over, "min_windows": b["min_windows"],
                  "max_frac": b["max_allowed"], "pass": b["pass"]},
            "c": {k: c.get(k) for k in ("levels_mm", "hole_pos_only", "min_per_level", "valid_episodes_by_level", "dropped",
                                         "n_lo", "n_hi", "c1_dprime", "c2_direction", "c3_scale", "note",
                                         "geom_low_level_episodes_with_2plus_zero_lines", "pass", "verdict")},
            "d": {k: d[k] for k in ("truth_contact_strokes", "detected_in_tolerance", "baseline_touched_counted_as_miss",
                                    "need", "tol_s", "required", "pass")},
            "milestone_pass": r["milestone_pass"]}


def report(r):
    return {"label": r["label"], "report_only": "monotonic (not part of any verdict)", "monotonic": r["c"]["monotonic_report_only"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", type=Path)
    ap.add_argument("--config", type=Path); ap.add_argument("--out", type=Path)
    ap.add_argument("--full-out", type=Path, help="full detail (widths, Deltas) for the lead / reviewer only")
    ap.add_argument("--report-out", type=Path, help="monotonic report (report only; not written in smoke mode)")
    a = ap.parse_args()
    cfg = dict(CONFIG)
    if a.config:
        cfg.update(json.loads(a.config.read_text()))
    eps = []
    for p in a.inputs:
        assert "sealed" not in str(p), "sealed data refused"
        files = sorted(p.glob("*.json")) if p.is_dir() else [p]
        for f in files:
            d = json.loads(f.read_text()); eps += d["episodes"] if isinstance(d, dict) and "episodes" in d else (d if isinstance(d, list) else [d])
    r = judge(eps, cfg)
    if a.full_out:
        a.full_out.write_text(json.dumps(r, indent=1, ensure_ascii=False) + "\n")
    if a.report_out and r["smoke"] is None:
        a.report_out.write_text(json.dumps(report(r), indent=1, ensure_ascii=False) + "\n")
    if r["config"]["output_mode"] == "three_only" or r["smoke"] is not None:
        res = show = three_only(r)
    else:
        res = r
        show = {"label": r["label"], "a": r["a"], "b": r["b"], "d": r["d"],
                "c": {k: v for k, v in r["c"].items() if k not in ("diff_by_hole_pos", "dropped")}, "milestone_pass": r["milestone_pass"]}
    if a.out:
        a.out.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(show, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
