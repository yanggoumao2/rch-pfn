# Dataset format and import

The data package offers a deterministic procedural RGB kinematic generator, LabUtopia
importers (one run, or a whole frozen system-group manifest), a strict NPZ interchange
contract, a manifest-validated PyTorch dataset and variable-length collation. The
synthetic backend is a renderer with commanded object motion and simple hidden kinematic
relations; it is not contact physics.

```python
from rch_pfn.config import load_config
from rch_pfn.data import EpisodeDataset, collate_episodes, generate_dataset

config = load_config("configs/smoke.yaml")
generate_dataset(config, "data/smoke")          # refuses an existing dataset directory
train = EpisodeDataset("data/smoke", "train", config)
evidence, targets = collate_episodes([train[0], train[1]])
```

## Input groups and modalities

The contract (`src/rch_pfn/schema.py`) declares every field once, with its kind and
whether its first axis is evidence time. Storage, batching, slicing and validation read
these declarations.

| Group | Presence | Contents |
|---|---|---|
| core | always | timing, `actions` (commanded targets), `robots` (measured proprioception), task, observed results, segments, `anchor_poses` (robot base and hand), source IDs |
| cameras | optional, all-or-none | `images`, `pixel_valid`, `camera_valid`, `calibration` |
| recorder | iff the input policy exposes recorder channels | object body poses, finger contacts, controller phase, high-rate trace |

`model.vision=false` builds no image encoder; such a model rejects camera evidence. With
`model.vision=true` a batch may mix camera and camera-free episodes: a camera-free
episode pads to "no camera" and is represented exactly as it would be alone (tested).
`train.camera_dropout` removes a training sample's cameras with that probability, so one
model serves both inputs; `rch-pfn evaluate --without-cameras` scores the camera-free
path of such a model.

Targets mirror this split: core supervision (poses, relation changes, future response and
success) plus optional image-space label groups in `TrainingTargets.cameras`:
`segmentation` (`instance_masks`, `visibility`), `future` (next-frame image) and
`image_points`. Each group exists only where that label was actually produced; nothing
is written as a zero placeholder. Vision losses count only samples with camera-0 pixels
and segmentation labels; without masks, slot i is matched to object i.

## NPZ records

Each episode is an NPZ archive with fixed ZIP metadata, loaded with
`numpy.load(..., allow_pickle=False)`. Member names carry a namespace:

- `sensor__*` core evidence, `camera__*` camera evidence, `recorder__*` recorder channels;
- `target__*` core targets, `camera_target__*` image-space label groups;
- `archive__*` raw source bytes and provenance JSON (never model input);
- `meta__*` format version (4), system ID, episode ID, split and backend.

Arrays omit the batch axis. Images are uint8 `[T,C,3,H,W]` (or float in [0,1]); masks are
boolean; identifiers and categorical labels are integers. Times are seconds, poses are
meters and rotation vectors radians. `calibration[..., :9]` is row-major `K`, then the
row-major camera-to-base 4x4 transform. `metric_valid=False` marks a recording of unknown
scale. Records of earlier format versions are rejected: re-import or regenerate.

The manifest (`manifest.json`, schema 3) stores the backend, the serialized config, the
system-level splits and every episode path with its SHA-256. Splits are assigned per
system and may use any identifier; training reads `train` and `val`. A dataset only
serves configs that agree on the fields that define its content (`recorder_policy`, the
query cutoff and the success label). `EpisodeDataset` validates every hash, identity and
the full tensor contract before yielding a split.

## LabUtopia runs

A run directory holds `motion.json`, `outcome.json` and optionally an official calibrated
RGB HDF5. Each quantity enters the model once:

| Role | Source | Field |
|---|---|---|
| proprioception | joint positions (9) + velocities (9) | `robots` |
| commands | `applied_targets` (9) | `actions` |
| forward kinematics | `panda_link0` and `panda_hand` poses | `anchor_poses` |
| policy channels | contacts and phase; tube pose and 480 Hz trace | `recorder__*` |
| task | nominal hole mouth and station axes (what the controller aims at) | `task` |
| cameras | calibrated RGB HDF5 (third person + wrist) | `camera__*` |

Not inputs: `joint_targets` equals `applied_targets` (max difference 1.2e-7 on the v2.1
physics layer) and the remaining robot link poses are forward kinematics of the joints.
Targets (privileged; at the query time unless stated):

| Target | Content |
|---|---|
| entities | tube, hole and hand poses; the hole is the true perturbed mouth (offset 0-1.5 mm, tilt < 1 deg) that the controller does not know; its orientation is the tilt from nominal |
| `contact_states` | tube-hole: the tube presses the liner wall (side gap <= liner rest offset); tube-hand: both fingers grip |
| `change_times` | onset of wall pressing and of in-hand slip (> 1 mm in the hand frame) in the evidence window |
| future | joint positions and velocities 0.5 s after the query, given the planned command then; task success at the episode end (`recorded`: inserted, aligned, settled, held slip < 3 mm) |

`archive__diagnosis_reference_json` keeps the nominal hole, the station axes and the true
perturbation for evaluation. All poses are in the robot base frame at the first evidence frame. The importer needs
`action_dim=9`, `robot_dim=18`, `recorder_body_count=1` (the tube) and two contact pairs.

| Policy | Recorder channels | Use |
|---|---|---|
| `deployable` | none (no recorder group) | sensors a real robot has |
| `sim_force` | finger-tube contacts, controller phase | contact-sensing hypothesis; the tube pose stays hidden because the label derives from it |
| `recorder_oracle` | + tube pose, causal 480 Hz hand/tube trace | upper bound and ablations only |

Hidden channels are zeroed and masked; validation rejects any record or batch whose masks
expose a channel the policy hides. Every record archives the source JSON byte-for-byte,
each sidecar JSON with its hash, and a field manifest giving every JSON leaf's role.

Frame selection keeps the first and last frame and every phase boundary within
`model.max_frames`; with RGB only captured frames are candidates and evidence time is
the measured camera clock. `recorder_query_phase/fraction` stops evidence inside a phase
while the targets keep describing the episode end. Calibrated RGB import fails closed
when hashes, frame indices, timestamps, joint states, actions or calibration disagree with
the JSON source.

One run:

```bash
rch-pfn import-labutopia --motion run-001/episode/motion.json \
  --config configs/labutopia/sim_force.yaml --output data/one --system-id s --episode-id e
```

A frozen protocol-v2 system-group manifest (all runs at once):

```bash
rch-pfn import-system-groups \
  --groups data/system-groups-v2.1-20261108 \
  --runs <p-layer>/runs <resample>/runs \
  --config configs/labutopia/sim_force.yaml --output data/v2.1-p-sim_force
```

Each manifest episode `v2-fam-A-g01-e01` becomes system `v2-fam-A-g01`, episode `e01`, in
split `train`, `val`, `test_system` or `test_composition`. A later `--runs` directory's
`<case>-rs<N>` resample replaces the original. Runs failing the physics-sanity gate (slip
> 100 mm or penetration > 1 mm) are excluded; `import_report.json` lists imported,
excluded, missing and resampled runs. `--rgb` directories may supply
`<case>/episode_0000.h5` renders. Records are written first, the manifest once, and the
dataset is validated once.

## Synthetic generator

`generate_dataset(config, output)` derives seeds from the training seed, system ID and
episode ID, so the same config produces the same bytes and hashes. Each system shares
mechanism parameters across its episodes and is assigned wholly to train, val or test.
The full commanded trajectory is simulated before an observation cutoff; only frames that
have arrived by the query time are kept, with delayed arrivals. Future actions, responses,
images and success exist only as targets. Objects have persistent colour and shape;
instance masks describe visible pixels; hidden pairwise relation changes are labeled 0
(none in window), 1 (active before the window) or 2 + time bin. `image_points` are direct
projections of target pose origins, not mask centroids.

## Interchange NPZ

`export_recorder_npz(path, evidence, targets, config=..., system_id=..., episode_id=...,
split=...)` writes one batch-one episode in the `recorder_npz` contract;
`import_recorder_npz(path, root, config=...)` appends it to a dataset under the same
identity, rejecting duplicates and cross-split systems. Records without cameras store no
image arrays.
