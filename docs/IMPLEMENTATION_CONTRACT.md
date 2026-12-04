# Implementation contract v2

Root implements the model, probabilistic losses, runner and public packaging. Data and
controller contributors own only their assigned paths. No hidden target is accepted
by `model.forward`; it receives an explicit `EvidenceBatch`. All times are seconds,
positions meters and rotations radians. The package is `rch_pfn` under `src/`.

## EvidenceBatch (schema.py; every field declared once with its kind and time axis)

Core (always): frame_valid [B,T] bool; timestamps and arrival_times [B,T]; query_time
[B]; actions [B,T,A] commanded targets; robots [B,T,R] measured proprioception; task
[B,G]; observed_results [B,T,O]; result_valid [B,T,O] bool; segment_ids [B,T] long
nonnegative, chronological; anchor_poses [B,T,2,4,4] robot base and hand (forward
kinematics); metric_valid [B] bool; source_ids [B,T] unique long; reference_version [B].

`cameras: CameraEvidence | None` (all-or-none): images [B,T,C,3,H,W] float [0,1];
pixel_valid [B,T,C,H,W]; camera_valid [B,T,C]; calibration [B,T,C,25] (K row-major then
camera-to-base 4x4). Requires `model.vision=true`.

`recorder: RecorderEvidence | None`, present iff `model.recorder_policy` exposes recorder
channels: object body poses [B,T,Nb,3|4] + body_valid; finger contacts (force, normal
force, count, points, normals, separations, masks); phase_ids/phase_valid [B,T]; an
optional trace group on its own clock (trace_times [B,H], two bodies, trace_valid).
Proprioception never travels through the recorder.

Latest frame is the last valid one. No ground truth or candidate future action is in
this dataclass. `.to(device)`, `.select_time(index)`, `.validate(cfg)`.

## TrainingTargets

Core: poses [B,N,6] in a base-frame local chart (xyz + rotvec, not a global SE3 Haar
density), pose_valid [B,N,6], entity_valid [B,N], change_times [B,N,N] long
(0=no_event, 1=before_window, 2..bins+1=window bins), change_valid [B,N,N],
future_actions [B,A], future_response [B,R] + valid, future_success [B] + valid.
Optional groups: equivalent (poses [B,L,N,6], valid [B,L]; distinct symmetry
alternatives including the canonical one), relevance and contact ([B,N,N] + valid).
`cameras: CameraTargets | None` holds image-space label groups that exist only where
produced: segmentation (instance_masks [B,T,N,H,W], visibility [B,T,N]), future
(future_image [B,C,3,H,W] + valid) and image_points ([B,N,2] + valid).

## Data module public API

`generate_dataset(config, output)`, `import_labutopia_episode(motion, output, *,
config, system_id, episode_id, split, calibrated_rgb_path)` and
`import_system_group_runs(groups, runs_dirs, output, *, config, rgb_dirs)` write
schema-3 manifests ({backend, config, system_splits, episodes [{path, split,
system_id, episode_id, sha256}]}) and format-3 NPZ records (see DATASET.md).
`EpisodeDataset(root, split, config)` validates every hash, identity and the tensor
contract, then yields batch-one `(EvidenceBatch, TrainingTargets)`.
`collate_episodes(samples)` zero-pads every axis; padding is always masked invalid, and
camera-free samples pad to "no camera" over their own time length.

The LabUtopia policies (config.py, `RECORDER_POLICY_CHANNELS`):

| Policy | Recorder channels |
|---|---|
| `deployable` | none; datasets carry no recorder group |
| `sim_force` | finger-tube contacts and controller phase |
| `recorder_oracle` | + tube pose and causal 480 Hz hand/tube trace |

The policy is enforced by `EvidenceBatch.validate()`, so direct model calls, streaming
appends, the importers and the dataset loader all reject a mask that exposes a hidden
channel. `recorder_oracle` is a simulator-state oracle for research and ablation, not a
deployable sensor set. Raw source JSON is archived byte-for-byte; the 480 Hz tube-liner
contact and strict-geometry outputs are whole-episode summaries and stay archive-only.

## Controller module public API

Pure geometry helpers accept torch tensors (...,4,4): invert_transform,
relative_transform, compose_gripper_target(target_pose, desired_object_in_target,
object_in_gripper). SE3 functions rotvec_to_matrix / matrix_to_rotvec /
pose_to_matrix / matrix_to_pose. Test zero/small/near-pi and frame composition.

RepairSpec, PlanReply, gate and adapter use explicit IDs, units, time/frame versions,
identity confidence, calibrated flag, metric validity, tolerance and posterior
support. Never execute on one mixture mean. Finite deterministic injected IK/collision
protocol; no robot network connection. DryRunBackend is clearly marked; external
robot adapters use abstract backend contract. Strict proposed->accepted->executing
->completed/aborted/rejected/expired, revalidate before execution, one bounded step.
Unknown scale, uncalibrated posterior, unresolved target identity -> observe/hold.
Write tests and docs for control; no claim of actual hardware deployment.
