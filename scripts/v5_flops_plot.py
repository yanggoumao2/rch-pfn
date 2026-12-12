"""H-C2b companion figure: out-of-range error against measured inference FLOPs, per K (reported only).

  python scripts/v5_flops_plot.py --runs runs/mainline --flops FLOPS.json [FLOPS.json ...] --output reports/mainline/V5/flops-plot

Pre-registration (revision 1, section 7 note): M, O4b and O4 at every test-time K, x = measured inference FLOPs
per query record (GFLOP, method's measurement files, the first file that has the arm at that K), y = mean
out-of-range error at the 0 % query (eval-test-ood-k summary k_curve, mean over the run's seeds). O5 is added
with x = K x its measured single forward (K dropout forwards; marked "derived"). A K without a measured FLOPs
value is left out of the figure and listed. Not part of any verdict. Writes points.json, points.md and
flops-vs-error.svg (no plotting library: a plain SVG, log2 x axis).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ARMS = ("M", "O4b", "O4", "O5")
KS = (1, 3, 5, 9, 17, 33)
COLOURS = {"M": "#1f4e79", "O4b": "#c0504d", "O4": "#9bbb59", "O5": "#8064a2"}


def errors(runs: Path, arm: str) -> dict[int, float]:
    """K -> mean over seeds of the 0 % query mean error (k_curve.by_query_fraction['0.00'].k_err_mm)."""
    per_k: dict[int, list[float]] = {}
    for run in sorted(runs.glob(f"V5-{arm}-s*")):
        path = run / "eval-test-ood-k" / "summary.json"
        if not run.name.rsplit("-s", 1)[-1].isdigit() or not path.exists():
            continue
        block = json.loads(path.read_text())["k_curve"]["by_query_fraction"]["0.00"]["k_err_mm"]
        for k, v in block.items():
            per_k.setdefault(int(k), []).append(float(v))
    return {k: sum(v) / len(v) for k, v in sorted(per_k.items())}


def flops(files: list[dict], arm: str, k: int) -> tuple[float | None, str]:
    for f in files:
        entry = f["arms"].get(arm, {})
        if f"K={k}" in entry:
            return float(entry[f"K={k}"]), "measured"
    if arm == "O5":  # K forwards of the one-pass network
        for f in files:
            single = f["arms"].get("O5", {}).get("K=8")  # one forward (K=8 is the learned-mode count, not a K)
            if single is not None:
                return k * float(single), "derived"
    return None, "unmeasured"


def points(runs: Path, files: list[dict]) -> dict:
    out = {"points": [], "unmeasured": []}
    for arm in ARMS:
        for k, err in errors(runs, arm).items():
            x, source = flops(files, arm, k)
            if x is None:
                out["unmeasured"].append(f"{arm} K={k}")
                continue
            out["points"].append({"arm": arm, "k": k, "gflop": x, "error_mm": err, "flops_source": source})
    return out


def svg(pts: list[dict], width: int = 640, height: int = 420) -> str:
    if not pts:
        return f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}"><text x="20" y="40">no points</text></svg>\n'
    left, right, top, bottom = 70, 130, 30, 50
    xs, ys = [math.log2(p["gflop"]) for p in pts], [p["error_mm"] for p in pts]
    x0, x1 = min(xs) - 0.2, max(xs) + 0.2
    y0, y1 = min(ys) * 0.95, max(ys) * 1.05
    px = lambda v: left + (math.log2(v) - x0) / (x1 - x0) * (width - left - right)  # noqa: E731
    py = lambda v: height - bottom - (v - y0) / (y1 - y0) * (height - top - bottom)  # noqa: E731
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" font-family="sans-serif" font-size="12">',
             f'<line x1="{left}" y1="{height - bottom}" x2="{width - right}" y2="{height - bottom}" stroke="black"/>',
             f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height - bottom}" stroke="black"/>',
             f'<text x="{(width - right + left) / 2}" y="{height - 12}" text-anchor="middle">measured inference GFLOP per query record (log2)</text>',
             f'<text x="16" y="{(height) / 2}" transform="rotate(-90 16 {height / 2})" text-anchor="middle">out-of-range error at 0 % (mm)</text>']
    for e in range(math.ceil(x0), math.floor(x1) + 1):
        x = left + (e - x0) / (x1 - x0) * (width - left - right)
        parts.append(f'<text x="{x:.1f}" y="{height - bottom + 16}" text-anchor="middle">{2 ** e:g}</text>')
    for i in range(5):
        v = y0 + (y1 - y0) * i / 4
        parts.append(f'<text x="{left - 6}" y="{py(v) + 4:.1f}" text-anchor="end">{v:.3f}</text>')
    for n, arm in enumerate(ARMS):
        ap = sorted((p for p in pts if p["arm"] == arm), key=lambda p: p["gflop"])
        if not ap:
            continue
        c = COLOURS[arm]
        parts.append('<polyline fill="none" stroke="{}" points="{}"/>'.format(
            c, " ".join(f"{px(p['gflop']):.1f},{py(p['error_mm']):.1f}" for p in ap)))
        for p in ap:
            dash = ' stroke-dasharray="2,2"' if p["flops_source"] == "derived" else ""
            parts.append(f'<circle cx="{px(p["gflop"]):.1f}" cy="{py(p["error_mm"]):.1f}" r="3.5" fill="white" stroke="{c}"{dash}/>')
            parts.append(f'<text x="{px(p["gflop"]) + 5:.1f}" y="{py(p["error_mm"]) - 5:.1f}" fill="{c}" font-size="10">K{p["k"]}</text>')
        parts.append(f'<text x="{width - right + 12}" y="{top + 18 * n + 10}" fill="{c}">{arm}</text>')
    return "\n".join(parts + ["</svg>"]) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, default=Path("runs/mainline"))
    parser.add_argument("--flops", type=Path, nargs="+", required=True, help="method's FLOPs files, first match wins")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    files = [json.loads(p.read_text()) for p in args.flops]
    out = points(args.runs, files)
    out["flops_files"] = [str(p) for p in args.flops]
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "points.json").write_text(json.dumps(out, indent=1) + "\n")
    rows = ["| 臂 | K | GFLOP | 误差 (mm) | FLOPs 来源 |", "|---|---|---|---|---|"]
    rows += [f"| {p['arm']} | {p['k']} | {p['gflop']:.1f} | {p['error_mm']:.4f} | {p['flops_source']} |" for p in out["points"]]
    if out["unmeasured"]:
        rows += ["", "未测 FLOPs、未画的点：" + "、".join(out["unmeasured"])]
    (args.output / "points.md").write_text("\n".join(rows) + "\n")
    (args.output / "flops-vs-error.svg").write_text(svg(out["points"]))
    print(json.dumps({"points": len(out["points"]), "unmeasured": out["unmeasured"]}))


if __name__ == "__main__":
    main()
