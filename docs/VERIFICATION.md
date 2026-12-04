# Verification record — 2026-12-04 (input contract v2: optional cameras)

Workstation CPU, project environment, refactor test tree; no GPU used.

| Check | Result |
|---|---|
| Pytest suite | 74 passed (including the official DINOv2 ViT-S/14 equivalence tests) |
| Ruff (`src`, `tests`) | Passed |
| Camera-free model | `model.vision=false` builds no image encoder, trains, and rejects camera evidence |
| Mixed batches | A camera-free sample gives the same belief and success logits alone and batched with a camera sample |
| Vision losses | Unchanged by adding a camera-free sample to a batch; slot i is matched to object i without masks |
| Camera dropout | Deterministic per (seed, step): continuous and resumed runs give identical parameters |
| Duplicate inputs removed | Recorder carries no joint stream and no robot link poses; `joint_targets` (= `applied_targets`, max diff 1.2e-7) is not an input |
| Frame selection | Vectorized greedy fill equals the original algorithm on 25 random cases |
| v2.1 physics-layer import | 360 of 360 runs with the 8 resamples, 0 excluded, in 2.7 min (4 processes); train 240 / val 60 / test_system 30 / test_composition 30; 1.5 GB at `data/v2.1-p-sim_force-insert50-20261204` |
| End-to-end smoke (CPU, not a result) | Both splits load and validate in 26 s; camera-free sim_force model 10.98 M parameters; one batch-2 step of 256 frames 27 s; evaluation runs |
| Protocol v2.2 manifest | The block generator reproduces the frozen v2.1 manifest byte for byte (both JSON files and 360 cases); the v2.2 manifest keeps those 360 cases and adds 1440 (`data/system-groups-v2.2-20261204`) |
| Resample rule as code | `p_layer.py resample` on the v2.1 layer writes the same 8 cases and seeds as the manual resample of 2026-12-04 |
| Success label | On the 360 imported v2.1 runs `task_outcome` has 4 failures, the outcome flag (protocol section 9, slip < 3 mm) 100; LabUtopia configs use the latter |
| GPU memory | 32 slots x 256 frames at batch 8 exceed 48 GB; camera-free configs use 4 slots, 1.2-1.4 s/step on one RTX 8000 |
| Pytest after these changes | 75 passed, 2 skipped (official DINOv2 tests; weights path not set in that run) |

Behavior changes relative to 2026-11 checkpoints and datasets (which no longer load;
re-import from the raw runs): `deployable` now receives the forward-kinematics base and
hand anchors; contact normal force and count are scaled; the presence loss no longer
trains on camera-free samples; rendered LabUtopia samples carry no placeholder
segmentation labels; evaluation quadrature is fixed per scene.

# Verification record — 2026-10-25 (initial implementation)

All execution was on the existing HP workstation, in the project's isolated environment,
using CPU. Neither workstation GPU workload was interrupted. No model training or test
was executed on the local RTX 5090.

| Check | Result |
|---|---|
| Pytest suite | 39 tests passed |
| Ruff correctness/import checks | Passed |
| Full default forward | 33,506,167 parameters; 8 joint modes × 32 visual nodes × 6 coordinates; 1122 directed edges; finite outputs |
| Gradient path | Nonzero finite final-state → first-state gradient; visual and history-conditioner gradients finite |
| Probability | Masked low-rank marginal matches dense MVN; scene mixture normalization; symmetry and missing-label cases |
| Causality | Reject unarrived exposures and duplicate sources; future actions cannot alter current state |
| Masks | Invalid pixels/labels cannot alter model evidence, assignment or loss; padded history excluded from streaming |
| Data | Deterministic bytes/hashes; system-disjoint splits; recorder round-trip; optional mixed-label batches |
| Resume | Two continuous steps and one step + restored step produce exactly identical parameters |
| Evaluation | Scores and total counts unchanged by configured batch grouping |
| Control | Bind prediction to exact command/start state/version; reject changes, expiry, missing identity/scale/calibration and blocked paths |
| Packaging | Python wheel and source distribution built |

The engineering pilot uses 30 independent synthetic systems × 3 episodes = 90 records:
63 train, 12 validation and 15 test records. It runs 100 optimizer steps on the
compact pilot configuration. This is a **procedural kinematic RGB fixture**, not a
physical contact dataset and not a trained robot recovery result. The authoritative
latest outputs are `runs/pilot-v2/` on the workstation; small reports are copied to
`reports/` in this project. Earlier smoke and pilot-v1 runs remain as development history.

Independent review found and prompted fixes to input/target dimension and dtype
integration, exact action binding, path checking, stream segment identity, crash-safe
locking, symmetry marginals, invalid-pixel matching, and batch-invariant evaluation.
Regression tests were added for those behaviors. A review is not proof that all future
configurations or physical integrations are error-free.

The independent final review closed every issue it had identified (no remaining
review P1/P2 in that scope). Root subsequently confirmed the final pilot completed.
The 15-record test diagnostic has translation-coordinate RMSE about **0.0370 m**;
this is not insertion-grade accuracy. A low Brier score on this small imbalanced
fixture is not a success-rate or calibration claim. Raw scores and fingerprints in
`reports/pilot-test.json` are retained so they can be interpreted without cherry-picking.

The final package does not claim calibrated uncertainty, learned causal discovery,
transparent-object perception, official TabPFN checkpoint reuse, or demonstrated
LabUtopia recovery gains. The current heads/priors and interfaces support subsequent
research, but actual scenario recordings, pretrained transfer, physical adapters,
strong baselines and multiple-seed experiments still require their own evidence.
