"""Dataset manifests, episode loading, tensor conversion and batching.

A dataset directory holds ``manifest.json`` and ``episodes/<system>/<episode>.npz``. Splits
are assigned per system (never per episode or frame) and may use any identifier; the
training loop reads ``train`` and ``val``.
"""

from __future__ import annotations

import json
import re
from dataclasses import fields, replace
from hashlib import sha256
from io import BytesIO
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import Tensor

from ..config import Config, config_from_dict
from ..schema import (
    TORCH_DTYPES,
    CameraEvidence,
    CameraTargets,
    EvidenceBatch,
    RecorderEvidence,
    TrainingTargets,
    tensor_fields,
)
from .format import (
    EpisodeArrays,
    build_record_arrays,
    parse_record_arrays,
    safe_identifier,
    write_npz,
)

MANIFEST_VERSION = 3
BACKENDS = ("procedural_rgb_kinematic", "recorder_npz", "labutopia_recorder")
# Model fields that change what an imported record contains; a dataset only serves configs
# that agree on them.
DATA_DEFINING_FIELDS = (
    "recorder_policy",
    "recorder_query_phase",
    "recorder_query_fractions",
    "recorder_success_label",
    "recorder_dwell_frames",
)
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_ENTRY_KEYS = {"path", "split", "system_id", "episode_id", "sha256"}


# --- numpy <-> tensor ---------------------------------------------------------------------


def _array_kind_ok(kind: str, array: np.ndarray) -> bool:
    k = array.dtype.kind
    return {
        "bool": k == "b",
        "int": k in "iu",
        "float": k in "fiu",
        "rgb": array.dtype == np.uint8 or k == "f",
    }[kind]


def _to_tensors(cls, values: Mapping[str, np.ndarray] | None, prefix: str) -> dict[str, Tensor | None] | None:
    if values is None:
        return None
    result: dict[str, Tensor | None] = {}
    for f in tensor_fields(cls):
        if f.name not in values:
            result[f.name] = None
            continue
        array = np.asarray(values[f.name])
        kind = f.metadata["kind"]
        if array.dtype.hasobject or not _array_kind_ok(kind, array):
            raise ValueError(f"{prefix}{f.name} must hold {kind} values, got {array.dtype}")
        value = torch.from_numpy(np.array(array, copy=True))
        value = value.float() / 255.0 if kind == "rgb" and array.dtype == np.uint8 else value.to(TORCH_DTYPES[kind])
        result[f.name] = value.unsqueeze(0)
    return result


def episode_tensors(episode: EpisodeArrays, config: Config) -> tuple[EvidenceBatch, TrainingTargets]:
    """Batch-one tensors for an episode, validated against the full data contract."""
    cameras = _to_tensors(CameraEvidence, episode.cameras, "cameras.")
    recorder = _to_tensors(RecorderEvidence, episode.recorder, "recorder.")
    camera_targets = _to_tensors(CameraTargets, episode.camera_targets, "target.cameras.")
    evidence = EvidenceBatch(
        **_to_tensors(EvidenceBatch, episode.sensor, ""),
        cameras=CameraEvidence(**cameras) if cameras is not None else None,
        recorder=RecorderEvidence(**recorder) if recorder is not None else None,
    )
    targets = TrainingTargets(
        **_to_tensors(TrainingTargets, episode.targets, "target."),
        cameras=CameraTargets(**camera_targets) if camera_targets is not None else None,
    )
    evidence.validate(config.model)
    targets.validate(config.model, evidence.frame_valid.shape[1])
    return evidence, targets


def _to_arrays(record) -> dict[str, np.ndarray] | None:
    if record is None:
        return None
    result = {}
    for f in tensor_fields(type(record)):
        value = getattr(record, f.name)
        if value is not None:
            if value.shape[0] != 1:
                raise ValueError(f"export expects a batch-one {f.name} tensor")
            result[f.name] = value[0].detach().cpu().numpy()
    return result


def episode_arrays(evidence: EvidenceBatch, targets: TrainingTargets) -> EpisodeArrays:
    return EpisodeArrays(
        sensor=_to_arrays(evidence),
        targets=_to_arrays(targets),
        cameras=_to_arrays(evidence.cameras),
        camera_targets=_to_arrays(targets.cameras),
        recorder=_to_arrays(evidence.recorder),
    )


# --- batching -----------------------------------------------------------------------------


def _stack(values: Sequence[Tensor]) -> Tensor:
    """Concatenate batch-one tensors, zero-padding every axis to the largest item.

    Zero padding is always "invalid": masks pad to False, so padded frames, cameras,
    entities and trace samples never count as evidence or supervision.
    """
    first = values[0]
    shape = [len(values)] + [max(value.shape[axis] for value in values) for axis in range(1, first.ndim)]
    output = first.new_zeros(shape)
    for index, value in enumerate(values):
        if value.shape[0] != 1 or value.ndim != first.ndim or value.dtype != first.dtype:
            raise ValueError("collate expects batch-one tensors with matching rank and dtype")
        output[(index, *(slice(0, size) for size in value.shape[1:]))] = value[0]
    return output


def _empty_like(value: Tensor, time: int | None) -> Tensor:
    """A batch-one tensor that pads to all-zero (invalid) under _stack.

    Time-axis fields keep the sample's evidence length so every time axis in a batch agrees.
    """
    extent = [0] * (value.ndim - 1)
    if time is not None:
        extent[0] = time
    return value.new_zeros((1, *extent))


def _stack_records(cls, rows: Sequence[Any], times: Sequence[int] | None = None):
    """Stack optional records; absent items become fully masked rows of their own length."""
    present = [row for row in rows if row is not None]
    if not present:
        return None
    values: dict[str, Any] = {}
    for f in fields(cls):
        items = [None if row is None else getattr(row, f.name) for row in rows]
        if f.metadata.get("nested"):
            values[f.name] = None  # nested groups are stacked separately by collate_episodes
            continue
        available = [item for item in items if item is not None]
        if not available:
            values[f.name] = None
            continue
        template = available[0]
        values[f.name] = _stack(
            [
                item if item is not None else _empty_like(template, times[index] if times is not None and f.metadata["time"] else None)
                for index, item in enumerate(items)
            ]
        )
    return cls(**values)


def collate_episodes(
    samples: Sequence[tuple[EvidenceBatch, TrainingTargets]],
) -> tuple[EvidenceBatch, TrainingTargets]:
    """Concatenate batch-one episodes, padding history, cameras, entities and traces."""
    if not samples:
        raise ValueError("collate_episodes requires at least one sample")
    evidence_rows, target_rows = zip(*samples)
    if len({row.recorder is None for row in evidence_rows}) > 1:
        raise ValueError("a batch cannot mix episodes with and without recorder evidence")
    # Segmentation labels are per sample only through camera visibility; a camera sample
    # without them would otherwise pad to "nothing visible".
    labeled = {
        target.cameras is not None and target.cameras.instance_masks is not None
        for evidence, target in zip(evidence_rows, target_rows)
        if evidence.cameras is not None
    }
    if len(labeled) > 1:
        raise ValueError("a batch cannot mix camera samples with and without segmentation labels")
    # Symmetry alternatives: an episode without them has exactly its own pose as the class.
    if any(row.equivalent_poses is not None for row in target_rows):
        target_rows = [
            row
            if row.equivalent_poses is not None
            else replace(
                row,
                equivalent_poses=row.poses[:, None],
                equivalent_valid=torch.ones(1, 1, dtype=torch.bool, device=row.poses.device),
            )
            for row in target_rows
        ]
    evidence = _stack_records(EvidenceBatch, evidence_rows)
    targets = _stack_records(TrainingTargets, target_rows)
    times = [row.frame_valid.shape[1] for row in evidence_rows]
    evidence = replace(
        evidence,
        cameras=_stack_records(CameraEvidence, [row.cameras for row in evidence_rows], times),
        recorder=_stack_records(RecorderEvidence, [row.recorder for row in evidence_rows], times),
    )
    targets = replace(targets, cameras=_stack_records(CameraTargets, [row.cameras for row in target_rows], times))
    return evidence, targets


# --- manifests ----------------------------------------------------------------------------


def episode_path(system_id: str, episode_id: str) -> str:
    return f"episodes/{system_id}/{episode_id}.npz"


def record_path(root: Path, relative: str) -> Path:
    if not isinstance(relative, str) or "\\" in relative:
        raise ValueError("episode paths must be portable POSIX relative paths")
    path = PurePosixPath(relative)
    if path.is_absolute() or any(part in ("", ".", "..") for part in path.parts):
        raise ValueError("episode path escapes the dataset root")
    if len(path.parts) != 3 or path.parts[0] != "episodes" or path.suffix != ".npz":
        raise ValueError("episode path must be episodes/<system>/<episode>.npz")
    resolved_root = root.resolve()
    resolved_file = (root / Path(*path.parts)).resolve()
    if resolved_root not in resolved_file.parents:
        raise ValueError("episode path escapes the dataset root")
    return resolved_file


def read_record(root: Path, entry: Mapping[str, Any], *, archives: bool = False) -> tuple[EpisodeArrays, dict[str, str]]:
    """Read one record, checking its hash and its identity against the manifest entry.

    Raw-source archives are decompressed only when ``archives`` is true.
    """
    payload = record_path(root, entry["path"]).read_bytes()
    if sha256(payload).hexdigest() != entry["sha256"]:
        raise ValueError(f"episode hash mismatch: {entry['path']}")
    with np.load(BytesIO(payload), allow_pickle=False) as archive:
        arrays = {
            name: np.array(archive[name], copy=True)
            for name in archive.files
            if archives or not name.startswith("archive__")
        }
    episode, meta = parse_record_arrays(arrays)
    if (meta["system_id"], meta["episode_id"], meta["split"]) != (
        entry["system_id"],
        entry["episode_id"],
        entry["split"],
    ):
        raise ValueError(f"record identity differs from its manifest entry: {entry['path']}")
    return episode, meta


def write_episode(
    root: str | Path,
    episode: EpisodeArrays,
    *,
    config: Config,
    backend: str,
    system_id: str,
    episode_id: str,
    split: str,
) -> dict[str, str]:
    """Validate and write one record; return its manifest entry (the manifest is not touched)."""
    episode_tensors(episode, config)
    relative = episode_path(safe_identifier(system_id, "system_id"), safe_identifier(episode_id, "episode_id"))
    destination = record_path(Path(root), relative)
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite existing episode file: {relative}")
    arrays = build_record_arrays(episode, system_id=system_id, episode_id=episode_id, split=split, backend=backend)
    digest = write_npz(destination, arrays)
    return {"path": relative, "split": split, "system_id": system_id, "episode_id": episode_id, "sha256": digest}


def _splits_from_entries(entries: Sequence[Mapping[str, str]]) -> dict[str, list[str]]:
    assigned: dict[str, str] = {}
    for entry in entries:
        previous = assigned.setdefault(entry["system_id"], entry["split"])
        if previous != entry["split"]:
            raise ValueError(f"system {entry['system_id']} appears in splits {previous} and {entry['split']}")
    splits: dict[str, list[str]] = {}
    for system_id, split in assigned.items():
        splits.setdefault(split, []).append(system_id)
    return {split: sorted(members) for split, members in sorted(splits.items())}


def write_manifest(root: str | Path, config: Config, backend: str, entries: Sequence[Mapping[str, str]]) -> dict:
    if backend not in BACKENDS:
        raise ValueError(f"unsupported dataset backend: {backend}")
    keys = [(entry["system_id"], entry["episode_id"]) for entry in entries]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate episode identity")
    manifest = {
        "schema_version": MANIFEST_VERSION,
        "backend": backend,
        "config": config.to_dict(),
        "system_splits": _splits_from_entries(entries),
        "episodes": sorted((dict(entry) for entry in entries), key=lambda item: (item["system_id"], item["episode_id"])),
    }
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    temporary = root / ".manifest.json.tmp"
    temporary.write_text(json.dumps(manifest, sort_keys=True, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(root / "manifest.json")
    return manifest


def load_manifest(root: str | Path, config: Config | None = None) -> tuple[dict, Config]:
    """Read the manifest and check its structure; returns it with the effective config."""
    path = Path(root) / "manifest.json"
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read dataset manifest at {path}: {exc}") from exc
    if not isinstance(manifest, dict) or manifest.get("schema_version") != MANIFEST_VERSION:
        raise ValueError(f"dataset manifest must use schema version {MANIFEST_VERSION}; re-import or regenerate")
    if manifest.get("backend") not in BACKENDS:
        raise ValueError(f"unsupported dataset backend: {manifest.get('backend')}")
    stored = config_from_dict(manifest["config"])
    effective = config if config is not None else stored
    effective.validate()
    for name in DATA_DEFINING_FIELDS:
        if getattr(stored.model, name) != getattr(effective.model, name):
            raise ValueError(f"dataset was built with model.{name}={getattr(stored.model, name)!r}")
    episodes = manifest.get("episodes")
    if not isinstance(episodes, list) or not episodes:
        raise ValueError("manifest must list at least one episode")
    for entry in episodes:
        if not isinstance(entry, dict) or set(entry) != _ENTRY_KEYS:
            raise ValueError("malformed manifest episode entry")
        for name in ("system_id", "episode_id", "split"):
            safe_identifier(entry[name], name)
        if entry["path"] != episode_path(entry["system_id"], entry["episode_id"]):
            raise ValueError("episode path does not match its source identity")
        if not isinstance(entry["sha256"], str) or not _SHA256.fullmatch(entry["sha256"]):
            raise ValueError("malformed episode SHA-256")
    if manifest.get("system_splits") != _splits_from_entries(episodes):
        raise ValueError("system_splits disagree with the episode entries")
    if len({(entry["system_id"], entry["episode_id"]) for entry in episodes}) != len(episodes):
        raise ValueError("duplicate episode identity")
    return manifest, effective


def validate_manifest(root: str | Path, config: Config | None = None, splits: Sequence[str] | None = None) -> dict:
    """Check every record (or those of ``splits``): hash, identity, backend, tensor contract."""
    root = Path(root)
    manifest, effective = load_manifest(root, config)
    for entry in manifest["episodes"]:
        if splits is not None and entry["split"] not in splits:
            continue
        episode, meta = read_record(root, entry, archives=True)
        if meta["backend"] != manifest["backend"]:
            raise ValueError(f"record backend differs from the manifest: {entry['path']}")
        episode_tensors(episode, effective)
    return manifest


def append_episode(
    root: str | Path, episode: EpisodeArrays, *, config: Config, backend: str, system_id: str, episode_id: str, split: str
) -> dict:
    """Add one episode to a (possibly new) dataset. Existing records are not re-read."""
    root = Path(root)
    entries: list[dict] = []
    if (root / "manifest.json").exists():
        manifest, _ = load_manifest(root, config)
        if manifest["backend"] != backend or manifest["config"] != config.to_dict():
            raise ValueError("appended episode must use the dataset's backend and config")
        entries = manifest["episodes"]
    entry = write_episode(
        root, episode, config=config, backend=backend, system_id=system_id, episode_id=episode_id, split=split
    )
    try:
        return write_manifest(root, config, backend, [*entries, entry])
    except ValueError:
        record_path(root, entry["path"]).unlink()
        raise


class EpisodeDataset(torch.utils.data.Dataset):
    """One split of a validated dataset, yielding batch-one evidence and targets."""

    def __init__(self, root: str | Path, split: str, config: Config):
        self.root = Path(root)
        self.config = config
        # Hash and contract validation of this split is part of loader construction.
        self.manifest = validate_manifest(self.root, config, splits=[split])
        self.records = [entry for entry in self.manifest["episodes"] if entry["split"] == split]
        if not self.records:
            raise ValueError(f"dataset split {split!r} is empty; available: {sorted(self.manifest['system_splits'])}")

    def __len__(self) -> int:
        return len(self.records)

    def arrays(self, index: int, *, archives: bool = False) -> EpisodeArrays:
        return read_record(self.root, self.records[index], archives=archives)[0]

    def __getitem__(self, index: int) -> tuple[EvidenceBatch, TrainingTargets]:
        return episode_tensors(self.arrays(index), self.config)


def export_recorder_npz(
    path: str | Path,
    evidence: EvidenceBatch,
    targets: TrainingTargets,
    *,
    config: Config,
    system_id: str,
    episode_id: str,
    split: str = "train",
) -> dict[str, Any]:
    """Export one batch-one episode in the ``recorder_npz`` interchange contract."""
    episode = episode_arrays(evidence, targets)
    episode_tensors(episode, config)
    arrays = build_record_arrays(episode, system_id=system_id, episode_id=episode_id, split=split, backend="recorder_npz")
    digest = write_npz(path, arrays)
    return {"sha256": digest, "bytes": Path(path).stat().st_size}


def import_recorder_npz(source: str | Path, output_root: str | Path, *, config: Config) -> dict:
    """Append one ``recorder_npz`` export to a manifest-backed dataset under its own identity."""
    payload = Path(source).read_bytes()
    with np.load(BytesIO(payload), allow_pickle=False) as archive:
        arrays = {name: np.array(archive[name], copy=True) for name in archive.files}
    episode, meta = parse_record_arrays(arrays)
    if meta["backend"] != "recorder_npz":
        raise ValueError("input must use the recorder_npz export contract")
    return append_episode(
        output_root,
        episode,
        config=config,
        backend="recorder_npz",
        system_id=meta["system_id"],
        episode_id=meta["episode_id"],
        split=meta["split"],
    )
