"""Safe, versioned NPZ episode records shared by the generator and the importers.

A record is a flat NPZ whose member names carry a namespace prefix:

  sensor__        EvidenceBatch core fields (always)
  camera__        CameraEvidence fields (optional group)
  recorder__      RecorderEvidence fields (iff the input policy exposes recorder channels)
  target__        TrainingTargets fields
  camera_target__ CameraTargets label groups (optional)
  archive__       raw source bytes and provenance JSON (never model input)
  meta__          format version and source identity

Field names and kinds come from ``rch_pfn.schema``; this module adds no second field list.
Semantic validation happens on tensors (``rch_pfn.data.dataset.episode_tensors``).
"""

from __future__ import annotations

import re
import zipfile
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from ..schema import (
    CameraEvidence,
    CameraTargets,
    EvidenceBatch,
    RecorderEvidence,
    TrainingTargets,
    tensor_fields,
)

# 4 (2026-12-04): LabUtopia targets describe the query time: tube, hole and hand poses,
# tube-hole and tube-hand relations, the 0.5 s robot response; 3 had the final tube pose only.
# 5 (2026-12-05): LabUtopia coordinates have their origin at the nominal hole mouth.
FORMAT_VERSION = 5
NAMESPACES = {
    "sensor": EvidenceBatch,
    "camera": CameraEvidence,
    "recorder": RecorderEvidence,
    "target": TrainingTargets,
    "camera_target": CameraTargets,
}
ARCHIVE_FIELDS = (
    "motion_json",
    "outcome_json",
    "field_manifest_json",
    "source_manifest_json",
    "rgb_record_manifest_json",
    "diagnosis_reference_json",  # evaluation references (nominal hole, true perturbation); never input
)
_SOURCE_FILE = re.compile(r"source_file_[0-9a-f]{64}")
_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
META_FIELDS = ("format_version", "system_id", "episode_id", "split", "backend")


@dataclass
class EpisodeArrays:
    """One unbatched episode as numpy arrays, grouped like the schema."""

    sensor: dict[str, np.ndarray]
    targets: dict[str, np.ndarray]
    cameras: dict[str, np.ndarray] | None = None
    camera_targets: dict[str, np.ndarray] | None = None
    recorder: dict[str, np.ndarray] | None = None
    archives: dict[str, np.ndarray] | None = None

    def namespaced(self) -> dict[str, dict[str, np.ndarray] | None]:
        return {
            "sensor": self.sensor,
            "camera": self.cameras,
            "recorder": self.recorder,
            "target": self.targets,
            "camera_target": self.camera_targets,
        }


def safe_identifier(value: str, field: str) -> str:
    if not isinstance(value, str) or not _IDENTIFIER.fullmatch(value) or ".." in value:
        raise ValueError(f"{field} must be a short path-safe identifier")
    return value


def stable_seed(*parts: object) -> int:
    raw = "\0".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(sha256(raw).digest()[:8], "little") & ((1 << 63) - 1)


def stable_source_id(system_id: str, episode_id: str, frame_index: int) -> int:
    return stable_seed("source", system_id, episode_id, frame_index)


def _check_namespace(namespace: str, values: Mapping[str, Any]) -> None:
    declared = {f.name: f for f in tensor_fields(NAMESPACES[namespace])}
    unknown = set(values) - set(declared)
    missing = {name for name, f in declared.items() if not f.metadata["group"]} - set(values)
    if unknown or missing:
        raise ValueError(f"{namespace} fields mismatch; missing={sorted(missing)}, unknown={sorted(unknown)}")


def _check_archives(archives: Mapping[str, Any]) -> None:
    unknown = {name for name in archives if name not in ARCHIVE_FIELDS and not _SOURCE_FILE.fullmatch(name)}
    if unknown:
        raise ValueError(f"unknown archive fields: {sorted(unknown)}")


def build_record_arrays(
    episode: EpisodeArrays, *, system_id: str, episode_id: str, split: str, backend: str
) -> dict[str, np.ndarray]:
    safe_identifier(system_id, "system_id")
    safe_identifier(episode_id, "episode_id")
    safe_identifier(split, "split")
    arrays: dict[str, np.ndarray] = {}
    for namespace, values in episode.namespaced().items():
        if values is None:
            continue
        _check_namespace(namespace, values)
        arrays.update({f"{namespace}__{name}": np.asarray(value) for name, value in values.items()})
    if episode.archives:
        _check_archives(episode.archives)
        arrays.update({f"archive__{name}": np.asarray(value) for name, value in episode.archives.items()})
    arrays.update(
        {
            "meta__format_version": np.asarray(FORMAT_VERSION, dtype=np.int64),
            "meta__system_id": np.asarray(system_id),
            "meta__episode_id": np.asarray(episode_id),
            "meta__split": np.asarray(split),
            "meta__backend": np.asarray(backend),
        }
    )
    for name, array in arrays.items():
        if array.dtype.hasobject:
            raise ValueError(f"object arrays are forbidden: {name}")
    return arrays


def parse_record_arrays(arrays: Mapping[str, np.ndarray]) -> tuple[EpisodeArrays, dict[str, str]]:
    meta_names = {key.removeprefix("meta__") for key in arrays if key.startswith("meta__")}
    if meta_names != set(META_FIELDS):
        raise ValueError(f"invalid record metadata fields: {sorted(meta_names)}")
    version = np.asarray(arrays["meta__format_version"])
    if version.shape != () or int(version) != FORMAT_VERSION:
        raise ValueError(f"unsupported record format version {version}; re-import or regenerate the dataset")
    meta: dict[str, str] = {}
    for name in META_FIELDS[1:]:
        item = np.asarray(arrays[f"meta__{name}"])
        if item.shape != () or item.dtype.kind not in "US":
            raise ValueError(f"meta__{name} must be a scalar string")
        meta[name] = str(item.item())
    safe_identifier(meta["system_id"], "system_id")
    safe_identifier(meta["episode_id"], "episode_id")
    safe_identifier(meta["split"], "split")
    grouped: dict[str, dict[str, np.ndarray]] = {}
    for key, value in arrays.items():
        namespace, separator, name = key.partition("__")
        if not separator or namespace not in (*NAMESPACES, "archive", "meta"):
            raise ValueError(f"unrecognized NPZ member: {key}")
        if namespace != "meta":
            grouped.setdefault(namespace, {})[name] = value
    for namespace in NAMESPACES:
        if namespace in grouped:
            _check_namespace(namespace, grouped[namespace])
    if "archive" in grouped:
        _check_archives(grouped["archive"])
    if "sensor" not in grouped or "target" not in grouped:
        raise ValueError("record must contain sensor and target namespaces")
    episode = EpisodeArrays(
        sensor=grouped["sensor"],
        targets=grouped["target"],
        cameras=grouped.get("camera"),
        camera_targets=grouped.get("camera_target"),
        recorder=grouped.get("recorder"),
        archives=grouped.get("archive"),
    )
    return episode, meta


def canonical_npz_bytes(arrays: Mapping[str, Any]) -> bytes:
    """Serialize arrays without pickle and with fixed ZIP metadata for stable hashes."""
    stream = BytesIO()
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name in sorted(arrays):
            if not isinstance(name, str) or not name or "/" in name or "\\" in name:
                raise ValueError(f"invalid NPZ member name: {name!r}")
            array = np.asarray(arrays[name])
            if array.dtype.hasobject:
                raise ValueError(f"object arrays are forbidden: {name}")
            # np.ascontiguousarray promotes shape () to (1,), which would change scalar fields.
            array = np.ascontiguousarray(array) if array.ndim else np.array(array, copy=True, order="C")
            payload = BytesIO()
            np.lib.format.write_array(payload, array, version=(1, 0), allow_pickle=False)
            info = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o600 << 16
            archive.writestr(info, payload.getvalue(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
    return stream.getvalue()


def write_npz(path: str | Path, arrays: Mapping[str, Any]) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    contents = canonical_npz_bytes(arrays)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        temporary.write_bytes(contents)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return sha256(contents).hexdigest()


def read_npz(path: str | Path) -> dict[str, np.ndarray]:
    try:
        with np.load(Path(path), allow_pickle=False) as archive:
            return {name: np.array(archive[name], copy=True) for name in archive.files}
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        raise ValueError(f"cannot safely read NPZ record {path}: {exc}") from exc


def file_sha256(path: str | Path) -> str:
    digest = sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
