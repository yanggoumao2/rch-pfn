"""Compare stability probes: train spikes, grad norms, validation trajectory (2026-11-11)."""
import json
import statistics as st
import sys
from pathlib import Path

for run in sys.argv[1:]:
    p = Path(run)
    rows = [json.loads(l) for l in open(p / "train.jsonl")]
    print(f"== {p.name}  steps={len(rows)}")
    for lo in range(0, len(rows), 200):
        w = rows[lo:lo + 200]
        med = st.median(r["loss"] for r in w)
        spikes = sum(r["loss"] > med + 3 for r in w)
        print(f"  {lo + 1:4d}-{lo + len(w):4d} loss med {med:6.2f} max {max(r['loss'] for r in w):6.2f}"
              f" spikes(>med+3) {spikes:3d} state med {st.median(r['state_nll'] for r in w):6.2f}"
              f" pred med {st.median(r['prediction_nll'] for r in w):5.2f}"
              f" grad med {st.median(r['gradient_norm'] for r in w):7.1f} max {max(r['gradient_norm'] for r in w):7.1f}")
    for f in sorted(p.glob("validation-*.json")):
        d = json.load(open(f))
        v = d.get("validation", d)
        print(f"  val {f.stem[-6:]}: loss {v['loss']:.3f} state {v['state_nll']:.3f}"
              f" pred {v['prediction_nll']:.3f} round1 {v['round1']:.3f} brier {v['success_brier']:.3f}"
              f" rmse_m {v['translation_coordinate_rmse_m']:.4f}")
