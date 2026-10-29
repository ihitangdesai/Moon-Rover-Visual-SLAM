# Phase 4A: persistent stereo mapping and local bundle adjustment

Validated 29 October 2026. Baseline: `da6b14cc7fe84b5c35f8c66acd1396199200ea1c`.
Development branch: `phase4a-local-stereo-mapping`.
Repository root:
`C:\Users\ihita\Downloads\Moon-Rover-Visual-SLAM-fix-trajectory-frame-alignment\Moon-Rover-Visual-SLAM-fix-trajectory-frame-alignment`.

The minimal opt-in mapping subsystem is implemented and verified. It preserves
landmark identities, optimizes a bounded stereo window, and applies accepted
corrections to the mapped camera trajectory and subsequent map association.
**It has not demonstrated a general improvement in real trajectory accuracy.**
Both held-out intervals worsen on the available scalar rotation diagnostic.
This is a local stereo mapping foundation, not a complete SLAM system.

## Recovery and preservation

Before resumption, the adapter, map, BA backend, synthetic tests and all four
real-image experiments had completed. Completion summaries confirmed 50 pairs;
the longer and held-out jobs did not need new feature extraction. The saved
frozen-VO and two-pair integration results also existed. Process enumeration
through CIM was denied; completion was established from logs and artifacts,
not from an assumption that a launched command succeeded.

After resumption, three additional failing regression cases were reproduced and
fixed: invalid source observations could be revived as target seeds; a feature
ID could describe contradictory measurements; and a direct BA call could leave
the current tracking pose stale. All saved real correspondences were replayed
through the final implementation. Separate two-pair VO and mapping image runs
verified final integration and measured memory. Previous outputs were retained.
The original dataset and `E:\slam_analysis` were not changed.

## Architecture and mathematical contract

The pre-implementation design is in `PHASE4A_ARCHITECTURE.md`.
`^A T_B` maps coordinates from B into A. Each disconnected segment S starts at
its first left optical camera. Camera poses are `^S T_CL`; landmark positions
are metres in S. The calibrated right camera is `^CL T_CR`. CAHV reference-frame
millimetres are converted to left optical metres once by the export adapter.
The optical frame is not the rover body frame.

The explicit pipeline is images → unchanged VO → selected-estimator inlier
stereo tracks → persistent association → keyframe selection → local map → BA →
updated map poses/points. Pure VO remains the default. The wrapper never writes
BA poses into the independent VO estimator. Future mapping increments are
right-multiplied onto the corrected mapped pose; association uses corrected map
geometry. This is not yet map-based pose tracking or relocalization.

Keyframes own image ID, timestamp, segment ID, pose, quality and observations.
Landmarks own a monotonic ID, position, observation history, track count and
active/retired state. Observations bind a landmark/keyframe pair to original
left/right pixels. IDs are unique within their segment; global identity includes
the segment ID. Keyframe and landmark dictionaries share the same observation
objects. Non-keyframe poses retain a measured transform relative to their anchor
keyframe and reflect updates to that anchor.

Association uses accepted frontend geometry, unique previous stereo-pixel
support, positive depth and both-camera projection checks. Duplicate stereo
observations are suppressed deterministically in input order. Contradictory
feature identities are rejected as a group. Ambiguous or geometrically rejected
target identities cannot fall through to new seeding. Spatial suppression is a
local heuristic, not proof that a physical point can never be duplicated after
disappearance; lost-point reacquisition/merging is deliberately absent.

Keyframes are selected by measured image displacement, pose rotation, support
coverage or frame gap, without GT. Defaults are 20 px, 3 degrees, 60% coverage,
five-frame gap; the window is at most five keyframes and 200 active landmarks.
Every frame happened to become a keyframe in these runs. Historical records are
retained, so total archival memory is not bounded. Eviction retires landmarks
with no active observations; IDs are never recycled. Tracking rejection or an
identity gap starts a new map at the next measured pair and never bridges a gap.

## BA formulation and acceptance

For each stereo observation, two calibrated projection factors minimize robust
pixel residuals of the form
`z_left - project(K_left, inverse(^S T_CL) p_S)` and
`z_right - project(K_right, inverse(^S T_CL ^CL T_CR) p_S)`.
GTSAM `GenericProjectionFactorCal3_S2` uses full intrinsics including skew and
the right-camera sensor extrinsic. Synthetic tests include a rotated right
camera and nonzero three-axis translation; no rectification assumption is
silently substituted. Stable `x(keyframe_id)` and `l(landmark_id)` keys are used.

The oldest active pose is exactly anchored with `NonlinearEqualityPose3`; the
metric stereo baseline fixes scale. No GT, odometry or arbitrary landmark priors
are factors. Huber loss has parameter 1.345 with nominal one-pixel isotropic
measurement sigma. These are declared engineering noise assumptions, not
calibrated feature covariances. Each graph is rebuilt independently.

At least six shared landmarks with non-collinear support must connect variable
poses to the anchor. Initial invalid/cheiral or >20-sigma observations are
excluded. Post-fit >5-sigma observations trigger one removal/refit pass. Checks
reject exceptions, nonfinite/improper geometry, moved gauge, worsened objective,
unconfirmed convergence at the iteration limit, persistent outliers or loss of
support. Pose/point/mask changes are staged before commitment; rejected BA leaves
those estimates unchanged. The already accepted VO/keyframe insertion remains
available if BA fails. Direct BA calls also refresh the tracking pose.

This is conditional rolling-window BA, not marginalization. Frozen historical
observations outside the window are not guaranteed to remain jointly consistent
after later local updates. A low objective is not an accuracy certificate.

## Source changes and regression evidence

| File / main location | Change |
|---|---|
| `visual_slam/slam_core.py:28,608` | Optional observation export, default off; export failure cannot change VO acceptance. |
| `visual_slam/local_mapping.py:10` | StereoRig calibration/projection contract. |
| `visual_slam/local_mapping.py:38` | StereoTrack, Observation, Landmark, Keyframe and MapConfig representations. |
| `visual_slam/local_mapping.py:90` | Export selected inlier observations in optical metres. |
| `visual_slam/local_mapping.py:106` | LocalMap lifecycle, validation, duplicate rejection, association, keyframes and propagation. |
| `visual_slam/local_mapping.py:271` | Opt-in StereoMappingPipeline and disconnected-segment handling. |
| `visual_slam/local_ba.py:17` | Fresh stereo factor graph, validation, robust solve and transactional state commit. |
| `tests/test_local_mapping.py:15` | Independently generated geometry and 23 deterministic mapping/BA tests. |
| `tools/run_local_mapping.py` | Real-image VO/mapping runner, source/image hashes, observations, bounded cache and memory sampling. |
| `tools/replay_local_mapping.py` | Backend-only replay with no-BA control and source provenance. |
| `tools/report_local_mapping.py` | Camera trajectories, offline invariant diagnostics, association counts and plots. |
| `PHASE4A_ARCHITECTURE.md`, this report | Design, contracts, evidence and limitations. |

Baseline: 80 tests. Final GTSAM environment: **103 passed, zero skipped or failed**.
Environment: Python 3.11.18, GTSAM 4.3.0, NumPy 2.4.6, OpenCV 5.0.0,
SciPy 1.17.1; isolated at `C:\Users\ihita\anaconda3\envs\moon-slam-gtsam`.
Manual environment: **89 passed, 14 explicitly skipped for missing GTSAM**
(103 discovered). The final suite retains earlier Kabsch, PnP, CAHV, SE(3),
tracking identity, evaluation and rigid-scene-filter tests.

Coverage includes stationary/translation/rotation/combined motion, noncanonical
CAHV conversion, duplicate and ambiguous identity cases, invalid stereo depth,
failure segmentation, observation bookkeeping, window eviction, gauge anchoring,
nonrectified stereo factors, noisy truth recovery, gross/moderate outliers,
collinear/insufficient support, iteration-limit rejection and atomic failure.
The three resume regressions failed before their fixes and all pass afterward.

Earlier intermediate failures are retained in the logs: four compatibility
failures from optional-export attribute access in legacy test fixtures were
fixed using a default-off attribute lookup. An initially arbitrary 2 cm noisy
point-error test bound was replaced with a stereo noise-derived bound; independent
truth improvement and unused-camera checks remain required. No online estimator
threshold was tuned to make that test pass.

## Synthetic independent truth

Forty landmarks, three cameras, independently known poses, noncanonical stereo
extrinsics, noisy initial poses/points and 0.15 px measurement noise:

| Quantity | Before | After |
|---|---:|---:|
| Landmark RMSE | 0.045962 m | 0.024371 m |
| Non-anchor pose translation RMSE | 0.050454 m | 0.004374 m |
| Non-anchor pose rotation RMSE | 0.299601 degrees | 0.023297 degrees |
| Unused-camera stereo projection RMS | 4.816860 px | 0.197485 px |
| Training camera projection RMS | 5.430052 px | 0.175271 px |

The unused camera is not an optimization factor. The fixed first camera stays
unchanged. Three LM iterations accepted the noisy solve. These results validate
the formulation on this scene, not real rover accuracy or universal convergence.

## Real Moon_1 comparisons

The same manual triangulation, Phase 3D production detector, seed 42, single
OpenCV thread, calibration, image IDs and frontend settings are used for VO and
mapping. GT is read only by the offline reporting tool. Loop closure and global
optimization are off. The frozen Phase 3D snapshot was separately executed on
two image pairs in the same GTSAM/OpenCV environment. Final pure-VO and mapping
runs reproduce those VO pose matrices exactly (maximum element difference 0).
Across all 50 saved pairs, the no-BA shadow map reproduces VO poses within 1e-8.
The larger comparison uses identical captured frontend outputs, not a claim of
50 independently rerun frozen-source pairs.

| Interval (start + pairs) | Tracked / attempted | Keyframes | Landmarks created | Stereo observations | BA commits |
|---|---:|---:|---:|---:|---:|
| Translation 709 + 6 | 6 / 6 | 7 | 200 | 1080 | 6 / 6 |
| Held-out rotation 574 + 12 | 12 / 12 | 13 | 376 | 1349 | 12 / 12 |
| Held-out sustained 200 + 12 | 12 / 12 | 13 | 370 | 1395 | 12 / 12 |
| Longer motion 750 + 20 | 20 / 20 | 21 | 559 | 2068 | 20 / 20 |

These are four separate segments, 54 keyframes, 1505 landmarks and 5892 stereo
observations in total. Median landmark track lengths are 6, 3, 3, 3 frames;
maximum lengths are 7, 13, 13, 21. Respectively 180, 223, 230, 325 landmarks
are observed in at least three frames. Graph limits remain five keyframes and
200 landmarks. No actual tracking rejection occurred in these selected runs;
failure behavior is exercised synthetically, not established on these images.

| Interval | Camera path VO → BA (m) | Endpoint VO → BA (m) | Scalar step-angle RMSE VO → BA (degrees) |
|---|---|---|---|
| Translation | 1.082713 → 1.082439 | 1.082698 → 1.082383 | 0.052189 → 0.048711 |
| Held-out rotation | 3.370012 → 3.364468 | 3.358563 → 3.353386 | 0.045868 → 0.050233 |
| Held-out sustained | 3.268724 → 3.265763 | 3.268701 → 3.265682 | 0.036603 → 0.043539 |
| Longer motion | 5.173675 → 5.172342 | 5.140392 → 5.138711 | 0.052528 → 0.046310 |

Scalar angle RMSE compares `angle(R_est_relative)` with
`angle(R_GT_relative)`; it is invariant under a fixed mounting rotation but
**is not full rotational RPE**. Synchronization remains an assumption. GT body
path lengths at their own origin are 1.083974, 3.340692, 3.273806, 5.178395 m.
They are contextual measurements, not same-origin translation errors. No body
ATE, translational RPE, heading error or fitted mounting is reported.

Translation-interval accumulated rotation decreases 0.321871 → 0.296352 degrees,
but net rotation increases 0.017289 → 0.030804 degrees (GT 0.004002 degrees).
All five adjacent increment pairs still oppose one another. The oscillation is
not solved. In the held-out sustained interval, accumulated rotation increases
0.650964 → 0.712157 degrees; net rotation decreases 0.346326 → 0.325004 degrees
while GT is 0.503538 degrees. The held-out rotation interval also worsens on
scalar angle RMSE. Improvements on the two diagnostic intervals do not justify
a general accuracy claim.

Median per-camera training residuals decrease respectively 0.4650 → 0.4061,
0.5199 → 0.4332, 0.5508 → 0.4766, 0.5422 → 0.4594 px. These residuals are
computed on accepted factors and are not held-out real-world accuracy evidence.
Prospective map projection diagnostics are saved, but BA and no-BA association
populations differ; their medians are not a paired accuracy test.

Association diagnostics count rejection events, not unique physical features.
Across the four runs there are 1775 duplicate-source pixel events, 9332
duplicate-target pixel events and 9904 duplicate seed-pixel events.
The per-interval seed counts are 1879, 2009, 2441, 3575. Consult the JSON
for separate stages rather than adding overlapping events as unique features.
No invalid or contradictory-ID inputs occurred in these real captures; those
guards are regression-verified. Geometric rejections are 1, 13, 18, 24;
ambiguous multi-landmark candidates are zero in these runs. The ambiguity defect
is therefore a verified synthetic robustness defect, not an observed explanation
of these real trajectory changes. Capacity rejections are numerous because the
active map intentionally caps at 200 points.

## Runtime, memory and limitations

Original image-pipeline median time per pair was 9.32–9.94 seconds across these
runs (about 0.10 pairs/s); final association-plus-BA replay medians were
0.74–0.84 seconds. BA alone took median 0.089–0.151 seconds. Replay times are not
end-to-end throughput. A bounded four-image feature cache is common to both
current runner modes. The frozen diagnostic runner had different instrumentation
and cache behavior, so its wall time is not used to claim a speedup.

The final two-pair sequential checks measured pure VO at 13.43/8.48 seconds,
mapping at 16.57/9.47 seconds. Windows peak working set was 661,549,056 bytes
for VO and 677,761,024 bytes for mapping. Maximum sampled post-pair working set
was 280,977,408 / 304,877,568 bytes. These are short-run process measurements,
not long-sequence memory bounds; earlier long runs did not record RSS because
psutil was unavailable. No retrospective memory numbers were invented.

Remaining limitations: physical camera/body mounting and rendering/physics
timestamps are unresolved; feature covariance is not calibrated; local spatial
duplicate suppression does not solve global identity; capped seed selection is
input-order based; the keyframe policy promoted every frame here; historical
storage grows; old observations are not marginalized; no map-based recovery,
relocalization, global consistency or loop closure exists. No full Moon_1 or
cross-sequence mapping run was performed. The 20-pair sequence is the longest
mapping validation in this phase. Lower training error does not resolve these.

## Reproduction and artifact locations

All new outputs are under:
`C:\Users\ihita\.codex\visualizations\2026\10\26\01a17a40-6737-72e1-8280-1a7ebd0d08c1\phase4a_20261028`.

* `phase3d_source.zip`, `phase3d_source/`: frozen source.
* `smoke_mapping/`, `validation_mapping/`: original image captures, hashes,
  configurations, complete per-pair observations and source snapshots.
* `final_replay_v2/`: final map histories, associations, optimized poses, BA
  reports, source snapshot and provenance. Older `final_replay/` is retained.
* `report_v2/`: four trajectory/rotation/residual PNGs, four pose CSVs and
  `summary.json` with full metrics, association counts and track-length quantiles.
* `frozen_vo/`, `resume_image_vo/`, `resume_image_mapping/`: separate image-route
  checks. `final_vo_equivalence.json` records equality and memory measurements.
* `synthetic_truth_metrics.json`: independent pose/point errors.
* `resume_edge_cases_before.log`, `resume_mapping_tests.log`: failing and fixed
  regression evidence. `final_tests_gtsam_resume.log` and
  `final_tests_manual_resume.log`: final full-suite results.
  `final_atomic_state_test.log` additionally verifies unchanged tracking pose,
  landmark lifecycle, observation masks and pixels on optimizer failure.

Use PowerShell from the repository, with `$out` set to that output root and
`$py='C:\Users\ihita\anaconda3\envs\moon-slam-gtsam\python.exe'`.
Prepend the environment's `Library\bin` to PATH and set MPLCONFIGDIR to `$out\mpl`.
Always select a new output suffix; runners refuse to overwrite an output folder.

```powershell
& $py -m unittest discover -s tests -v
& $py tools/run_local_mapping.py --dataset E:\LuSNAR\Moon_1 --plan "$out\validation_plan.json" --mode mapping --output "$out\new_image_run"
& $py tools/run_local_mapping.py --dataset E:\LuSNAR\Moon_1 --plan "$out\vo_equivalence_plan.json" --mode vo --output "$out\new_vo_run"
& $py tools/replay_local_mapping.py --captures "$out\smoke_mapping" "$out\validation_mapping" --output "$out\new_replay"
& $py tools/report_local_mapping.py --captures "$out\new_replay" --dataset E:\LuSNAR\Moon_1 --output "$out\new_report"
```

## Recommended Phase 4B

Keep the opt-in backend experimental with pure VO as the control. Prioritize
spatially balanced, uncertainty-aware landmark selection and validated map-based
tracking, using prospective held-out observations and independent intervals as
acceptance criteria. Improve keyframe economy and explicitly manage historical
state before long-duration operation. Obtain the original camera mounting and
render/GT timestamp settings before claiming physical body accuracy. Do not add
loop closure to conceal the mixed local-estimation results. The next phase
should improve local map quality and demonstrate held-out benefit before global
SLAM development.
