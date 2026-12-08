"""Summaries of the extended v3 evaluation (scripts/mainline_v3x.sh) by episode block and layer.

  python scripts/mainline_v3x_summary.py --runs runs/mainline --out runs/mainline/V3X-summary.json RUN [RUN ...]

Reads <RUN>/evalx-<split>/episodes.jsonl (mainline_eval.py on the combined manifest
data/system-groups-v3x-20261208) and applies mainline_eval.summarize per query fraction to
  all                   every episode of the split (the numbers of evalx-<split>/summary.json);
  base                  the base block (eNN), i.e. the episodes the round's own eval-<split> scored;
  extension             the added episodes (pNN pairs, mNN mid_composition);
  layer:<name>          test_composition only, heldout_composition and mid_composition apart.
Pair metrics count only pairs with both members in the subset. Every subset also gets the
positive counts of the success, slip and wall-began labels, so that an AUROC resting on a
handful of positives or negatives is visible.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from mainline_eval import summarize

SPLITS = ("val", "test_system", "test_composition")


def counted(rows: list[dict]) -> dict:
    summary = summarize(rows)
    began = [r["wall_began"] for r in rows if r.get("wall_began") is not None]
    summary["positives"] = {"success": int(sum(r["success"] for r in rows)),
                            "slip_in_window": int(sum(r["slip_in_window"] for r in rows)),
                            "wall_began": int(sum(began)), "wall_began_scored": len(began)}
    return summary


def by_fraction(rows: list[dict]) -> dict:
    fractions = sorted({r["query_fraction"] for r in rows})
    return {f"{f:.2f}": counted([r for r in rows if r["query_fraction"] == f]) for f in fractions}


def subsets(rows: list[dict], split: str) -> dict[str, list[dict]]:
    out = {"all": rows,
           "base": [r for r in rows if r["episode_id"].startswith("e")],
           "extension": [r for r in rows if not r["episode_id"].startswith("e")]}
    if split == "test_composition":
        for layer in sorted({r["layer"] for r in rows if r.get("layer")}):
            out[f"layer:{layer}"] = [r for r in rows if r.get("layer") == layer]
    return {name: subset for name, subset in out.items() if subset}


def line(run: str, split: str, name: str, s: dict) -> str:
    q0, q1 = s.get("q0", {}), s.get("q1", {})
    def fmt(value, spec=".3f"):
        return "-" if value is None else format(value, spec)
    pairs = " ".join(f"{kind[:3]} n={s.get(f'{kind}_pairs', 0)} acc {fmt(q0.get(f'{kind}_pair_order_accuracy'), '.2f')}/"
                     f"{fmt(q1.get(f'{kind}_pair_order_accuracy'), '.2f')} gap {fmt(q0.get(f'{kind}_pair_mean_gap_mm'))}/"
                     f"{fmt(q1.get(f'{kind}_pair_mean_gap_mm'))}" for kind in ("direction", "prefix"))
    p = s["positives"]
    return (f"{run} {split} {name} n={s['episodes']}: hole {fmt(q1.get('hole_error_mm'))} (nominal {fmt(s['nominal_hole_error_mm'])}); "
            f"{pairs}; success AUROC {fmt(q1.get('success_auroc'))} ({p['success']}+); slip {fmt(q1.get('slip_in_window_auroc'))} "
            f"({p['slip_in_window']}+)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prefix", default="evalx", help="evaluation directory prefix (<prefix>-<split>)")
    parser.add_argument("names", nargs="+")
    args = parser.parse_args()
    result: dict = {}
    for run in args.names:
        for split in SPLITS:
            path = args.runs / run / f"{args.prefix}-{split}" / "episodes.jsonl"
            if not path.exists():
                print(f"{run} {split}: no {path}")
                continue
            rows = [json.loads(text) for text in path.read_text().splitlines() if text.strip()]
            result.setdefault(run, {})[split] = {name: by_fraction(subset) for name, subset in subsets(rows, split).items()}
            for name, fractions in result[run][split].items():
                for fraction in ("0.00", "0.75"):
                    if fraction in fractions:
                        print(f"[{fraction}] " + line(run, split, name, fractions[fraction]))
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
