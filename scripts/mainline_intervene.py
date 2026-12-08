"""History interventions (experiment E3): which part of the history a judgment rests on.

For every episode of a split, queried late enough to have interaction history, the evidence
frames of one time window are deleted (and the recorder trace samples inside it) and the model is
read again. Windows slide over the whole history, so each episode gets a sensitivity profile:
how much P(success), P(slip in window), P(wall contact) and the believed hole offset move when
that window is missing. Two summaries per event (in-hand slip onset, wall contact onset):

  key vs control   deleting the window around the true event onset against deleting windows of
                   the same length elsewhere in the history (same episode, fixed seed);
  localization     the window whose deletion moves the judgment most, against the event onset,
                   with the distance a uniformly placed window would have as reference.

Both passes are read; q1 is the reported belief. The evidence itself is never altered except by
masking: frames keep their times and the query time is unchanged.

  python scripts/mainline_intervene.py --checkpoint RUN/best.pt --data DATA --split val \
      --output RUN/intervene-val [--fractions 0.75 1.0] [--window 0.5]
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mainline_eval import PASSES, _edge, _offset_mm, _read  # noqa: E402

from rch_pfn.config import config_from_dict  # noqa: E402
from rch_pfn.data import EpisodeDataset, collate_episodes  # noqa: E402
from rch_pfn.data.labutopia import TUBE_HAND, TUBE_HOLE, split_query_episode_id  # noqa: E402
from rch_pfn.runner import build_model, device_for, evaluation_sample, load_checkpoint  # noqa: E402

KEYS = ("p_success", "p_slip_in_window", "p_wall_contact")


def _masked(evidence, start: float, stop: float):
    """The evidence with frames (and trace samples) whose time lies in [start, stop) removed."""
    inside = (evidence.timestamps >= start) & (evidence.timestamps < stop)
    evidence = replace(evidence, frame_valid=evidence.frame_valid & ~inside)
    recorder = evidence.recorder
    if recorder is not None and recorder.trace_valid is not None:
        trace_inside = (recorder.trace_times >= start) & (recorder.trace_times < stop)
        evidence = replace(evidence, recorder=replace(recorder, trace_valid=recorder.trace_valid & ~trace_inside))
    return evidence


def _beliefs(model, evidence, target, cfg, reference) -> dict:
    output = model(evidence, target.future_actions)
    edges = {"tube_hole": _edge(output.edge_index, TUBE_HOLE), "tube_hand": _edge(output.edge_index, TUBE_HAND)}
    result = {}
    for name, (belief, prediction) in PASSES.items():
        values = _read(getattr(output, belief), getattr(output, prediction), edges, cfg.model)
        values["offset_u_mm"] = _offset_mm(values.pop("hole_position_base_m"), reference)[0]
        values.pop("tube_position_base_m")
        result[name] = values
    return result


def _shift(a: dict, b: dict) -> dict:
    return {key: abs(b["q1"][key] - a["q1"][key]) for key in (*KEYS, "offset_u_mm")}


def run(checkpoint: Path, data: Path, split: str, fractions: list[float], window: float, controls: int,
        device: str) -> tuple[list[dict], dict]:
    state = load_checkpoint(checkpoint)
    cfg = config_from_dict(state["config"])
    if cfg.train.history_frames:
        raise ValueError("interventions need a model that reads the whole history")
    torch.set_num_threads(cfg.train.cpu_threads)
    run_device = device_for(device)
    model, _ = build_model(cfg, state, run_device)
    model.eval()
    dataset = EpisodeDataset(data, split, cfg)
    rng = np.random.default_rng(20261205)
    rows = []
    with torch.no_grad():
        for index in range(len(dataset)):
            record = dataset.records[index]
            run_id, fraction = split_query_episode_id(record["episode_id"])
            if fraction is None or not any(abs(fraction - f) < 1e-9 for f in fractions):
                continue
            reference = json.loads(str(dataset.arrays(index, archives=True).archives["diagnosis_reference_json"]))
            evidence, target = collate_episodes([evaluation_sample(dataset, index, cfg)])
            evidence, target = evidence.to(run_device), target.to(run_device)
            times = evidence.timestamps[0, evidence.frame_valid[0]].cpu().numpy()
            first, last = float(times.min()), float(times.max())
            base = _beliefs(model, evidence, target, cfg, reference)
            # Sliding profile: windows of `window` seconds every half window.
            starts = np.arange(first, last - window / 2 + 1e-9, window / 2)
            profile = []
            for start in starts:
                shifted = _beliefs(model, _masked(evidence, start, start + window), target, cfg, reference)
                profile.append({"start_s": float(start), **_shift(base, shifted)})
            events = {}
            for name, key in (("slip", "slip_onset_s"), ("wall", "wall_contact_onset_s")):
                onset = reference.get(key)
                if onset is None or not first + window / 2 <= onset <= last:
                    continue
                key_start = onset - window / 2
                key_shift = _shift(base, _beliefs(model, _masked(evidence, key_start, key_start + window), target, cfg, reference))
                # Controls: same length, inside the history, not overlapping the key window.
                candidates = [s for s in starts if s + window <= key_start or s >= key_start + window]
                picks = rng.choice(len(candidates), size=min(controls, len(candidates)), replace=False) if candidates else []
                control = [_shift(base, _beliefs(model, _masked(evidence, candidates[i], candidates[i] + window), target, cfg, reference))
                           for i in picks]
                events[name] = {"onset_s": onset, "key": key_shift,
                                "control": {k: float(np.mean([c[k] for c in control])) for k in key_shift} if control else None}
            rows.append({
                "system_id": record["system_id"], "episode_id": run_id, "query_fraction": fraction,
                "history_s": [first, last], "success": bool(target.future_success[0] > 0.5),
                "base": base, "profile": profile, "events": events,
            })
    return rows, summarize(rows, window)


def summarize(rows: list[dict], window: float) -> dict:
    summary: dict = {"episodes": len(rows), "window_s": window}
    for event, judged in (("slip", ("p_slip_in_window", "p_success")), ("wall", ("p_wall_contact", "p_success"))):
        with_event = [r for r in rows if event in r["events"] and r["events"][event]["control"] is not None]
        block: dict = {"episodes": len(with_event)}
        for key in judged:
            key_shift = np.asarray([r["events"][event]["key"][key] for r in with_event])
            control = np.asarray([r["events"][event]["control"][key] for r in with_event])
            # Localization: centre of the most influential window against the onset.
            hits, chance = [], []
            for r in with_event:
                centres = np.asarray([p["start_s"] + window / 2 for p in r["profile"]])
                effect = np.asarray([p[key] for p in r["profile"]])
                onset = r["events"][event]["onset_s"]
                if effect.max() <= 0:
                    continue
                hits.append(abs(centres[effect.argmax()] - onset))
                chance.append(float(np.mean(np.abs(centres - onset))))
            block[key] = {
                "key_mean_shift": float(key_shift.mean()) if len(key_shift) else None,
                "control_mean_shift": float(control.mean()) if len(control) else None,
                "key_exceeds_control": float((key_shift > control).mean()) if len(key_shift) else None,
                "peak_to_onset_median_s": float(np.median(hits)) if hits else None,
                "uniform_to_onset_median_s": float(np.median(chance)) if chance else None,
            }
        summary[event] = block
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--fractions", type=float, nargs="+", default=[0.75, 1.0])
    parser.add_argument("--window", type=float, default=0.5, help="deleted window length (s)")
    parser.add_argument("--controls", type=int, default=4, help="control windows per event")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows, summary = run(args.checkpoint, args.data, args.split, args.fractions, args.window, args.controls, args.device)
    summary.update({"checkpoint": str(args.checkpoint), "data": str(args.data), "split": args.split})
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
