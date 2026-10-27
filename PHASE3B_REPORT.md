# Phase 3B implementation and evidence report

The modular VO geometry is now explicitly defined and independently tested.
Windows GTSAM works in a separate environment. Physical body-frame trajectory
accuracy is **not yet established**, because the local camera mounting remains
unverified. The canonical-camera dataset comparison must not be described as an
accuracy improvement merely because its coordinate representation changed.

Repository root for all source references below:
`C:\Users\ihita\Downloads\Moon-Rover-Visual-SLAM-fix-trajectory-frame-alignment\Moon-Rover-Visual-SLAM-fix-trajectory-frame-alignment`.

## Preservation and interrupted-work recovery

Original source checkpoint: `471ab5a`. Phase 3A checkpoint: `3037843`.
Work continues on `phase3b-geometry-validation`. The original monolith remains
distinct and unchanged. No dataset or historical-result files were modified.

Already completed before the resumed turn: historical inventory and hashes;
published/local calibration investigation; GT-only interval selection; frozen
Phase 3A checkout; noncanonical PnP, CAHV scale/skew/optical-frame fixes; explicit
triangulation selection; optional full mounting conjugation; and 59 passing
tests. The four baseline experiments had finished during the interruption:
all 68 attempted pairs completed. Their valid outputs were reused.

Completed after resumption: corrected runs on those same four intervals;
successful isolated Windows GTSAM installation and numerical tests; production
analysis streaming and compact retention; integrated-motion diagnostic-frame
correction; explicit pure-VO optimizer labels; additional regression tests;
input hashes, reproducibility records, quantitative comparison and plots.

The earlier Conda installation attempts had not succeeded. The first solver
failed on the Windows virtual package; a subsequent long-cache-path extraction
failed; a short-cache attempt failed on an unavailable SciPy version pin. None
of those attempts was counted as a working environment. Their logs remain.

## Actual code changes and justification

| File and location | Change and evidence |
|---|---|
| `visual_slam/data_structures.py:50` | CAHV decomposition derives optical axes from A/H/V, retains roll and skew, normalizes common scale, and rejects degenerate axes. GTSAM camera creation uses the same pose and intrinsics. |
| `visual_slam/geometry.py:5` | Validates proper finite SE(3); `convert_increment` at line 15 performs full conjugation, including lever arm. |
| `visual_slam/slam_core.py:25` | Default tracked frame is left optical camera with identity initial pose; explicit optional `T_body_left` enables body output. No guessed mount. |
| `visual_slam/slam_core.py:235` | PnP de-skews input pixels, restores skew in residuals, and converts inverse optical PnP into the same rig increment as inverse Kabsch. |
| `visual_slam/slam_core.py:522` | Preserves Kabsch inversion and right multiplication; uses declared full SE(3) conversion. At line 533 public motion diagnostics now describe the integrated increment, not raw Kabsch/PnP coordinates. |
| `visual_slam/slam_core.py:683` | Trajectory plot identifies the tracked frame and initial-segment reference rather than calling all output a rover path. |
| `visual_slam/slam_enhanced.py:22` | Forwards geometry/backend parameters; pure VO reports optimizer disabled. No backend enabled. |
| `visual_slam/triangulation.py:15` | Manual/GTSAM backend is explicit; no import-dependent switch or silent GTSAM failure fallback. CAHV depth validation is normalized by axis norm. |
| `visual_slam/evaluation.py:194` | Compact attempt retention; evaluation bundle records tracked frame, explicit backend, mounting and provenance. Physical accuracy remains unavailable without an explicit verified convention. |
| `analyse_moon1_full.py`, `analyse_moon1_full_hpc.py` | Lazy pair iteration replaces eager sequence loading in main; compact results replace retained images/histories. Backend is explicitly selectable with `VO_TRIANGULATION_BACKEND`, default manual. |
| `verify_slam_lusnar.py` | Same lazy loader/compact retention and explicit modular backend; failures and real image IDs remain preserved. |
| `tests/test_geometry_frames.py` | Independent CAHV, noncanonical stationary PnP, all-axis motion, Kabsch agreement, full mount, actual constructor/integration/reporting, and backend-isolation regressions. |
| `tests/test_gtsam_compatibility.py` | Known Rot3/Pose3 conversion, anchored graph recovery, wrapper recovery, and known-point triangulation in both backends. |
| `tests/test_streaming.py` | Confirms no images load until iteration and exactly the requested pairs load; compact attempts discard images/history. |
| Existing test files | `test_behavioural_contract.py` replaces two obsolete assumptions (zero skew and CAHV-centre world initialization) with correct projection/initial-frame checks. `test_vo_correctness.py` explicitly declares its synthetic mounting to retain the old composition test. `test_evaluation_correctness.py` mock loaders adopt the lazy interface. |
| `tools/run_vo_intervals.py` | Reproducible bounded image runner, fixed seeds, manual backend, no GT estimator input, no graph/loop closure, real IDs, source/runtime/configuration records. |
| `tools/compare_vo_intervals.py` | No-fit comparison in a common software optical basis; separately labelled GT body diagnostics, CSVs, plots, null unavailable accuracy metrics. |

See `PHASE3B_FRAME_CONTRACT.md` for exact equations and authoritative-source
links. The Phase 3A Kabsch RANSAC algorithm was not changed in this phase.

## Regression evidence

| Check | Before | After |
|---|---|---|
| Phase 3A checkpoint | 53/53 passed | Existing behavior retained except explicitly corrected obsolete frame assumptions |
| Initial geometry regressions | 6 tests: 3 failures, 3 errors (`geometry_before.log`) | All 6 passed; total 59/59 (`geometry_after.log`) |
| Lazy loading/compact retention | Both test methods errored on absent APIs (`streaming_before.log`) | Passed, including all 3 loaders |
| Actual core motion reporting | Saved pre-fix core reports [-0.060153,-0.071311,-0.084287] m for a known [0.1,0,0] m output increment (`integration_reproduction.log`) | Expected translation/rotation and composed pose recovered for noncanonical camera and nonzero mounting |
| Final original environment | GTSAM unavailable by design | 63 passed, 3 explicitly skipped (66 discovered) |
| Final GTSAM environment | Initially unavailable | 66/66 passed, including 3 independent GTSAM tests |

An initial integration-test fixture also failed because its real visualization
handler received mocked images; that fixture was corrected. The subsequent
saved-source reproduction above isolates the real reporting defect. Earlier
failed logs are preserved rather than represented as successful tests.

PnP known-transform tolerances are 1e-5 m / matrix elements; exact composition
tests use 1e-12; manual/GTSAM known-point triangulation uses 1e-5 mm. The direct
factor-graph test requires final graph error below 1e-12 and pose entries within
1e-6 of independently constructed truth. Synthetic correctness is not evidence
of real-dataset accuracy.

## Windows environment

The old Conda 24.5.0 Windows detector reports `__win=0`. GTSAM's dependency
chain through libboost 1.90 requires `__win>=10`; the actual OS is
10.0.26200.0. A separate micromamba 2.10.0 solver resolves the real platform.
Using a shorter cache also avoids the earlier deep-path extraction failures.

Installed environment: `C:\Users\ihita\anaconda3\envs\moon-slam-gtsam`.
Python 3.11.18, GTSAM 4.3.0 build `np2py311hb224945_1`, NumPy 2.4.6,
OpenCV 5.0.0, SciPy 1.17.1, scikit-learn 1.9.1, matplotlib 3.11.2,
libboost 1.90.0. Exact package URLs/hashes and an explicit win-64 package lock
are in `gtsam_environment.json` and `gtsam_explicit_win64.txt`.

The primary dataset comparisons both use the original Python 3.10.18,
NumPy 2.2.6, OpenCV 4.12.0, SciPy 1.15.3 environment and manual triangulation.
No comparison mixes OpenCV versions or triangulation backends. No GTSAM image
trajectory was run, and no backend optimization was enabled.

The existing GTSAM triangulation API, including Point2Vector, CameraSetCal3_S2
and `useLOST=True`, works with the installed 4.3.0 package. No API workaround
was needed. Graph-wrapper defects remain deferred: provided information
matrices are ignored, the noise comment reverses tangent ordering, optimized
poses do not update cached estimates, missing nodes are seeded at identity,
and exceptions return old poses. An exact two-pose graph test does not validate
the complete loop-closure/backend integration.

## Historical results and the distance/shape question

Historical `main_baseline` reports 253.0489 m; `dev_full_run` reports
261.3608 m. Local complete GT body path is 261.017643 m and endpoint
displacement is 255.814806 m. Thus the user's observation of approximately
matching travelled distance is supported by the historical records. It is
not contradicted by the earlier 20-frame startup experiment: that experiment
covered only about 0.01279 m of GT motion, with about 0.15289 m estimated.
These are different intervals, and tiny-motion relative errors can be enormous.

The historical results are not reproducible baselines: no matching source
revision, complete configuration/mount, or authoritative implementation
identity was recovered. Whether an old run used monolithic or modular source
cannot be established from its name or estimator label. Both full runs record
two loop events, so they are also not the pure-VO control used here.

Verified metric/evaluation problems:

- Historical reports call last-frame aligned ATE “Final displacement.” For
  main_baseline this is 24.0060 m, not start-to-end displacement.
- dev_full_run's CSV sums to 261.428793 m, including 0.067984 m of motion
  labelled `skipped_stationary` on 29 pairs. Subtracting those skipped raw
  estimates gives its reported 261.360809 m. Summing raw per-frame estimates
  and measuring integrated trajectory length are therefore different metrics.
- Its first reported translational RPE is 0.0010317675 m, matching GT step
  1-to-2 rather than step 0-to-1 (0.0012392297 m), consistent with the previously
  verified initial-pose association shift. Historical RPE is not trusted.
- Both inspected plots label XZ “top-down.” Local GT spans about 255.70 m in
  X, 18.65 m in Y, and only 0.139 m in Z. XZ suppresses most lateral variation:
  its projected path is 255.712 m versus 261.004 m in XY. These are coordinate
  projections, not a verified common physical ground plane. main_baseline's
  plot also puts estimated travel mainly along negative Z and GT along positive
  X, demonstrating incomparable displayed directions without proving the
  exact historical source defect.

For a correctly composed VO increment, world displacement is R_previous*t.
Its norm equals ||t||. Therefore accumulated path length can remain correct
while incorrect accumulated rotations direct those same lengths incorrectly.
A constant basis rotation preserves all distances but changes plotted axes;
time-varying rotation errors change path shape. Missing lever-arm compensation
also causes camera and body origins to follow different paths during turns.

The verified noncanonical PnP defect is a genuine mathematical bug, but these
controlled runs use canonical CAHV, so that correction is not expected to
change their estimates. Replacing the undocumented fixed output rotation with
declared optical coordinates changes representation, not physical accuracy.
Low residuals/high inlier counts do not eliminate noisy/bias-prone rotation
estimates. Correspondence error is a plausible contributor, not a proven
exclusive cause established by this phase.

## Controlled dataset results

All 68 selected pairs were accepted in both implementations; all selected PnP. Each interval forms one connected segment. Associations were checked against the preselected GT indices and actual integer image timestamps. No missing increments were filled.

| Interval (source index + pairs) | VO path A / B (m) | GT body path (m) | VO displacement (m) | GT body displacement (m) |
|---|---:|---:|---:|---:|
| startup (0 + 8) | 0.015839 / 0.015839 | 0.012179 | 0.004494 | 0.010008 |
| translation (709 + 10) | 1.707392 / 1.707392 | 1.709412 | 1.707355 | 1.709412 |
| turning (899 + 10) | 2.992985 / 2.992985 | 2.944706 | 2.978866 | 2.940522 |
| longer_motion (750 + 40) | 10.820880 / 10.820880 | 10.828103 | 10.738607 | 10.761421 |

These are **different physical origins**, not camera/body translation-accuracy metrics. No scale correction was fitted.

| Interval | VO sum of step rotation angles (deg) | GT sum (deg) | Step-angle difference RMSE (deg) | Mean PnP/Kabsch translation-vector disagreement (m) |
|---|---:|---:|---:|---:|
| startup | 0.353248 | 0.016394 | 0.065807 | 0.007232 |
| translation | 0.533334 | 0.013380 | 0.052392 | 0.007488 |
| turning | 9.955463 | 9.717382 | 0.052390 | 0.013399 |
| longer_motion | 22.140437 | 21.198012 | 0.052086 | 0.009239 |

Rotation-angle differences are invariant under a fixed camera/body mounting rotation. They establish a discrepancy that cannot be repaired by a fixed axis relabelling; they are not full SO(3) RPE. For straight travel, about 0.12% own-origin path difference coexists with roughly 40 times the GT accumulated rotation angle. At startup, endpoint VO displacement is only 4.49 mm despite 15.84 mm accumulated path, showing the distinction between path length and net motion. The 40-pair endpoint rotation angle is 20.801734 degrees estimated versus 21.144553 degrees GT; accumulated angle is not endpoint orientation change.

After the exact source-defined inverse basis conversion, maximum baseline/corrected position difference across all intervals is 1.83103e-15 m; maximum rotation difference is 9.87509e-15 degrees. Shapes, accepted frames and methods are unchanged to numerical precision. The measured effect is coordinate representation and corrected contracts, **not improved real-data odometry**.

Raw/aligned ATE, translational/full rotational RPE, heading error, and common physical ground-plane comparisons remain null. Unknown mounting is not supplied by aligning plots. Per-frame CSVs include both estimator inlier counts, residual units, translations, direction disagreement, rotation disagreement and accepted status. The tracking plot marks only recorded outcomes. The final 3D plots use equal metre scales: the earlier draft plots under `diagnostics/` exaggerated tiny GT height jitter through automatic axis scaling and are retained as drafts. Use `diagnostics_final/`.

| Interval | Baseline elapsed (s) | Corrected elapsed (s) |
|---|---:|---:|
| startup | 112.797 | 132.016 |
| translation | 140.718 | 168.063 |
| turning | 135.703 | 159.781 |
| longer_motion | 651.297 | 658.578 |

The corrected run was slower on the first three intervals. Environment installation and regression tests ran concurrently during the resumed experiment, so these wall times are recorded but do not isolate a code-performance regression. There is no measured accuracy gain or degradation on these intervals after expressing output in the common basis.

## Reproducibility and outputs

All new artifacts are under:

`C:\Users\ihita\.codex\visualizations\2026\10\26\01a17a40-6737-72e1-8280-1a7ebd0d08c1\phase3b_20261027`

- `phase3a_checkpoint/` and zip: immutable source used for baseline.
- `phase3a_runs/` and `phase3b_runs/`: per-interval evaluation JSON, pose CSV,
  and Kabsch/PnP estimator-comparison JSON. Adjacent `.log` files retain output.
- `interval_plan.json`: GT-only selection of startup 0+8, low-rotation travel
  709+10, strongest ten-pair turn 899+10, and turning section 750+40.
- `diagnostics_final/`: comparison JSON, four per-frame CSVs and labelled plots.
- `selected_dataset_manifest.json`: hashes for 144 selected images plus GT.
- `comparison_provenance.json`, `phase3b_run_source/`: estimator source snapshot
  and a precise record of edits made while the run was active. The late change
  to public diagnostics does not alter poses; it is independently regression
  tested. Per-interval source hashes describe disk contents at report-write
  time; use the frozen estimator snapshot for loaded-code identity. Future
  runner invocations also capture source hashes at launch.
- `historical_inventory.json`, `historical_manifest.json`,
  `historical_metric_forensics.json`: read-only historical investigation.
- `local_dataset_provenance.json`, `official_dataset_manifest.json`: local
  archive/GT evidence and download metadata; complete physical calibration
  remains absent.
- `gtsam_environment.json`, `gtsam_explicit_win64.txt`, installation/test logs.
- Regression before/after logs named above; final source logs are `final_source_manual.log` and `final_source_gtsam.log`. All failures/skips are retained.

Reproduce with the original environment's python executable:

```powershell
python tools/run_vo_intervals.py --source <phase3a_checkpoint> --checkpoint --dataset E:\LuSNAR\Moon_1 --plan <output-root>\interval_plan.json --output <new-baseline-directory>
python tools/run_vo_intervals.py --source <repo> --dataset E:\LuSNAR\Moon_1 --plan <output-root>\interval_plan.json --output <new-corrected-directory>
python tools/compare_vo_intervals.py --root <output-root> --gt E:\LuSNAR\Moon_1\gt.txt --output <new-diagnostics-directory>
python -m unittest discover -s tests -v
```

Every experiment output directory must be new. The comparison script expects
the two run folders named `phase3a_runs` and `phase3b_runs` beneath its root.
For GTSAM tests, activate `moon-slam-gtsam`, or prepend that environment's
`Library\bin` to the process PATH and invoke its python directly. Base Conda
and the original VO environment were not updated.

## Phase 3C recommendation and limits

First obtain and verify the exact simulator camera mount and GT export
conventions. Then enable same-origin camera or body ATE and translational/full
rotational RPE with raw and rigidly aligned results reported separately.
Next investigate rotation noise and correspondence geometry on the already
selected intervals: retained reprojections/inlier residuals, spatial coverage,
depth uncertainty, conditioning, and PnP-versus-Kabsch disagreement. Diagnose
systematic bias before changing thresholds or estimator selection. Do not add
stationary suppression merely to improve plots.

Specific frontend review targets remain `visual_slam/config.py:33` (its
rectification heuristic tests the baseline in the supplied reference axes,
not optical axes), permissive existing correspondence/reprojection gates,
and `visual_slam/temporal_matching.py:36` (weak fundamental support falls back
to descriptor filtering). These were not tuned or rewritten here. The
noncanonical mathematical tests validate projection/estimation/conversion;
they do not establish that the entire image frontend is invariant under an
arbitrary noncanonical calibration. The actual controlled dataset calibration
is canonical, so this heuristic does not differ between comparison runs.

The complete 1,093-pair sequence was not rerun in this batch; 68 preselected
pairs cover 6.22% of intervals. Whole-sequence drift and all tracking-loss
conditions remain unverified. Failure/disconnection behavior is tested with
controlled sequences, but a fully accepted real interval does not exercise
recovery. No relocalization or motion across gaps is invented. Long-term
mapping, keyframes, loop closure and bundle adjustment remain out of scope.
