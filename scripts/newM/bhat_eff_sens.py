"""b_hat effective-clearance sensitivity (report only; lead 2026-12-13, reviewer 审-diagnose落点与漂移核实.md 补记 2).

The frozen b_hat (reports/mainline/V5/bhat/geometry-bias-prediction.json 3f6d3d88, code geometry_bias.py 0bfef989)
fits and evaluates the forward at the PHYSICAL clearance, label + 0.145 mm. In the simulator the tube and liner
keep a 0.15 mm rest offset, so the clearance the hand can actually use is physical - 0.15 = label - 0.005 mm
(the "effective" clearance). This script reruns the frozen code unchanged with only that one constant changed:
PHYS_OFFSET_MM 0.145 -> 0.145 - 0.150 = -0.005. Everything else is the frozen method: same three input files,
same 255 test episodes, same 7 manifest fields, same touch set, h, forward (linear, face terms, ridge 1), grid.
The face's outer edge (2.19 mm, a lateral overhang of the rim past the liner's outer edge, not a contact
distance) is left unchanged. The output does not replace the frozen b_hat and enters no criterion.

Reads: the three inputs of the frozen run (through the frozen code, whose own files_read assertion holds) and
the frozen output itself (our own pre-unblinding file, for the comparison). No test-episode simulation output.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

REST_OFFSET_MM = 0.150
FROZEN_OUTPUT_SHA = "3f6d3d88d5b09812771d620296d521e60e1335075e7111d55c19361810cda21b"
FROZEN_CODE_SHA = "0bfef989c9cc26c5a3978c5ee190a4d14700f3e1828f50b082ba6c0b5dc6dc53"


def sha256(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_frozen(code: Path):
    if sha256(code) != FROZEN_CODE_SHA:
        raise SystemExit(f"refusing: {code} is not the frozen geometry_bias.py")
    spec = importlib.util.spec_from_file_location("geometry_bias_frozen", code)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def compare(frozen_rows: list[dict], eff_rows: list[dict]) -> dict:
    fz = {r["episode"]: r for r in frozen_rows}
    if set(fz) != {r["episode"] for r in eff_rows}:
        raise SystemExit("episode sets differ between frozen and effective runs")
    out = {}
    for rng in ("out", "in", "all"):
        sel = [r for r in eff_rows if rng == "all" or r["range"] == rng]
        a = np.array([fz[r["episode"]]["b_hat_mm"] for r in sel])
        b = np.array([r["b_hat_mm"] for r in sel])
        na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
        ok = (na > 0.02) & (nb > 0.02)
        cos = (a[ok] * b[ok]).sum(1) / (na[ok] * nb[ok])
        ang = np.degrees(np.arccos(np.clip(cos, -1, 1)))
        out[rng] = {"n": len(sel), "median_norm_frozen_mm": float(np.median(na)),
                    "median_norm_effective_mm": float(np.median(nb)),
                    "median_norm_change_mm": float(np.median(nb - na)),
                    "max_abs_vector_diff_mm": float(np.linalg.norm(b - a, axis=1).max()),
                    "median_angle_deg_both_ge_0.02": float(np.median(ang)) if ok.any() else None,
                    "max_angle_deg_both_ge_0.02": float(ang.max()) if ok.any() else None,
                    "n_both_ge_0.02": int(ok.sum()),
                    "n_below_0.02_frozen": int((na < 0.02).sum()), "n_below_0.02_effective": int((nb < 0.02).sum())}
    for f in ("F", "G", "A", "B", "C", "D", "E"):
        sel = [r for r in eff_rows if r["family"] == f]
        na = np.array([np.linalg.norm(fz[r["episode"]]["b_hat_mm"]) for r in sel])
        nb = np.array([r["b_hat_norm_mm"] for r in sel])
        out[f"family_{f}"] = {"n": len(sel), "median_norm_frozen_mm": float(np.median(na)),
                              "median_norm_effective_mm": float(np.median(nb))}
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--code", type=Path, required=True, help="frozen geometry_bias.py (0bfef989)")
    p.add_argument("--frozen-output", type=Path, required=True, help="geometry-bias-prediction.json (3f6d3d88)")
    p.add_argument("--train-touches", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--grid-axes", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--rest-offset", type=float, default=REST_OFFSET_MM,
                   help="0.15 (the sensitivity); 0.0 only as the harness check: must reproduce 3f6d3d88 exactly")
    a = p.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"refusing: {a.out} exists")
    for q in (a.frozen_output, a.train_touches, a.manifest, a.grid_axes):
        if "sealed" in str(q):
            raise SystemExit("refusing: a sealed path")
    if sha256(a.frozen_output) != FROZEN_OUTPUT_SHA:
        raise SystemExit(f"refusing: {a.frozen_output} is not the frozen b_hat output")
    gb = load_frozen(a.code)
    phys = gb.PHYS_OFFSET_MM
    gb.PHYS_OFFSET_MM = phys - a.rest_offset          # the one change: effective = physical - rest offset
    res = gb.run(a.train_touches, a.manifest, a.grid_axes)  # frozen run(); asserts its own files_read
    frozen = json.loads(a.frozen_output.read_text())
    assert res["inputs"] == frozen["inputs"], "inputs differ from the frozen run"
    assert res["code"]["geometry_bias.py"] == FROZEN_CODE_SHA
    assert res["forward"]["phys_offset_mm"] == phys - a.rest_offset
    res["sensitivity"] = {
        "what": "effective-clearance sensitivity, report only; does not replace the frozen b_hat, enters no criterion",
        "clearance_used": f"label + {phys} - {a.rest_offset} mm (rest offset 0.15: effective = physical - 0.15 = label - 0.005; rest offset 0.0: the frozen physical clearance, harness check only)",
        "rest_offset_mm": a.rest_offset, "frozen_phys_offset_mm": phys,
        "outer_edge_mm_unchanged": res["forward"]["outer_edge_mm"],
        "frozen_output": str(a.frozen_output), "frozen_output_sha256": FROZEN_OUTPUT_SHA,
        "sens_code": {"bhat_eff_sens.py": sha256(Path(__file__))},
        "files_read_total": sorted(set(res["files_read"]) | {str(a.frozen_output)}),
        "comparison_vs_frozen": compare(frozen["per_episode"], res["per_episode"])}
    a.out.write_text(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
