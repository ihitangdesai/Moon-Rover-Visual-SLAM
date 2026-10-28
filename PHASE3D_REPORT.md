# Phase 3D — SIFT localization and angular oscillation

**Decision: retain the Phase 3C production frontend.** Precise SIFT upscaling corrects a reproducible synthetic localization bias, but the actual Moon_1 comparison does not demonstrate a general rotation-accuracy improvement. Bidirectional optical flow, duplicate removal, spatial balancing and depth subsets do not eliminate the straight-interval alternation. Further untargeted frontend tuning has diminishing returns. Resolve the image/physics timing and mounting evidence before claiming physical accuracy or expecting local bundle adjustment to solve this discrepancy.

## A. Recovery and preserved state

Baseline: `9d716d9515829ed911b51e73013ba65e6378d800`, branch `phase3c-rotation-diagnostics`. Work is on the separate branch `phase3d-localization-diagnostics`.

Repository root:
`C:\Users\ihita\Downloads\Moon-Rover-Visual-SLAM-fix-trajectory-frame-alignment\Moon-Rover-Visual-SLAM-fix-trajectory-frame-alignment`

All new outputs (**OUT** below):
`C:\Users\ihita\.codex\visualizations\2026\10\26\01a17a40-6737-72e1-8280-1a7ebd0d08c1\phase3d_20261028`

Previous outputs (**OLD**): the sibling `phase3c_20261027` directory. Source references below are repository-relative with exact line numbers. Original `E:\LuSNAR` and historical `E:\slam_analysis` remain unchanged.

At resumption, the uncommitted precise-upscaling candidate, six diagnostic tools/tests, frozen baseline archive, two preselected validation intervals, cached ablations, image tracking probes, descriptor probe, affine localization probe and IMU/timing results already existed. Crucially, the image run had completed **all 152 candidate pairs**, with a completion summary for each of seven intervals; it was not restarted. The two new baseline intervals had also completed all 24 pairs.

After resumption: checked actual image hashes/IDs and associations, generated paired reports, expanded scale/subpixel/boundary tests, ran both full suites, checked baseline reuse in the actual image pipeline, measured serial runtime, preserved the candidate snapshot, and returned the production detector to its unchanged Phase 3C implementation. No candidate results were discarded.

An initial report attempt failed because captured method labels use `PnP+RANSAC` whereas replay records use `pnp`. The reporting adapter was corrected, and `comparison_final` contains the completed results. The failed `comparison` directory/log is retained and excluded. This was a reporting issue, not an estimator failure.

## B. Exact localization experiment

The primary environment is Python 3.10.18, NumPy 2.2.6, OpenCV **4.12.0**, SciPy 1.15.3. The actual constructor documentation is saved in `sift_precision_sweep.json`. OpenCV exposes `enable_precise_upscale`; its [4.12 documentation](https://docs.opencv.org/4.12.0/d7/d60/classcv_1_1SIFT.html) explains that precise upscaling preserves the coordinate mapping during pyramid enlargement and avoids localization bias. The original frontend does not enable it (`visual_slam/feature_extraction.py:23`).

The independent test image is a 256x256 uint8 sum of isolated Gaussian blobs, amplitude 240, sigma 4 pixels, centered at the Cartesian product of {50,120,200}. Pixel values are analytically evaluated and rounded, so expected centers are independently known. SIFT parameters remain nfeatures=1200, contrastThreshold=.04, edgeThreshold=10, sigma=1.6.

| Setting | Detections | Median signed bias x/y | Maximum center error |
|---|---:|---:|---:|
| Original upscaling | 54 | approximately +0.23241/+0.23241 px | 0.328681 px |
| Precise upscaling | 72 | approximately 0/0 px | 0.0000153 px |

Repeated orientations at one location explain multiple detections per blob; they are not independent scene features. Tests explicitly confirm this distinction.

The original production detector fails the independent center-accuracy test (`localization_before.log`); the precise candidate passes (`localization_after.log`). This proves a localization bias on the test image, not its dominance in real VO.

Additional deterministic tests cover fractional centers (100.25,110.375), scales 0.5/1/2, an exact forward/inverse ASIFT affine mapping with tilt sqrt(2) and 37-degree rotation, a boundary-supported center, repeated extraction, and repeated-orientation detections. The affine inverse maps a known point correctly to tolerance 2e-5 pixels: no erroneous half-pixel adjustment was added to `warpAffine` coordinates.

The broader boundary sweep is intentionally reported even where performance is poor. At scale 1, center x=2.25 gives no detections with either setting. At x=8.25, original/precise maximum errors are 0.4942/0.1775 px, with 6/2 detections. At x=16.25 they are 0.3871/0.0307 px; the interior fractional center has similar 0.3871/0.0307 px errors. Precise upscaling does not eliminate truncation, quantization or boundary effects. Tests do not demand nonexistent boundary detections.

The configured 21 affine views were also probed. Median per-view localization error over views with measurable nearby detections was approximately 0.526 px original versus 0.0174 px precise. Six original views and three precise views produced no detections; these are different detected supports, not a paired all-view accuracy statistic. Full view counts and errors are retained in `affine_localization_probe.json`.

An image-coordinate bias b becomes approximately `A_inverse_linear * b` after mapping a view back into the original image. Consequently a constant pyramid bias can become view-dependent. This is a plausible mechanism for correlated feature errors. The real-data experiments below show that correcting this particular bias does not remove the observed oscillation.

## C. Bidirectional temporal tracking and descriptor matching

The optical-flow experiment uses the ten straight-travel pairs, identical Phase 3C source pixels/3D points, identical camera geometry and unchanged PnP. Pyramidal Lucas–Kanade uses 21x21 windows, maximum level 3, 30 iterations/.01 termination, and initial flow from the descriptor match. Reverse tracking returns to the original source image. The two diagnostic supports are valid forward/backward status only, and valid status with round-trip error below 1 pixel. Neither policy was installed in production.

Each LK estimate is compared with SIFT on exactly the same surviving support. No GT is used to choose points or fit motion.

| Common-support estimate | Accumulated rotation deg | Net angle deg | Opposing adjacent pairs |
|---|---:|---:|---:|
| SIFT, valid tracking status | 0.530501 | 0.024083 | 9/9 |
| LK, valid tracking status | 0.534332 | 0.030766 | 9/9 |
| SIFT, round-trip <1 px | 0.529903 | 0.023455 | 9/9 |
| LK, round-trip <1 px | 0.534788 | 0.030939 | 9/9 |

Median-of-pair median round-trip error is 0.0287 px. Median LK-versus-SIFT target displacement is 0.3625 px. Thus the image measurements change measurably, and tracking is highly repeatable by this criterion, yet the angular alternation remains. Round-trip consistency does not prove correct physical motion. LK is initialized by SIFT and shares images, source locations and stereo depth; it is not fully independent evidence.

Saved captures do not contain descriptors or affine-view identities. A targeted new extraction on images 709/710 measured descriptor reciprocity for both settings. Original/precise forward ratio-pass counts are 12,248/11,896; exact reciprocal index fractions are 74.29%/74.45%. Allowing a reciprocal source within 1 pixel raises them to 83.14%/83.20%, illustrating how nearby affine-view observations complicate index-level reciprocity. Median nearest/second descriptor ratios are 0.7869/0.7933, and high tails approach one. Repetitive or ambiguous observations exist, but these measurements do not identify the physical correctness of each match.

Original source features number 23,959 with 13,878 unique rounded locations; precise features number 23,488 with 13,163 unique locations. Large feature/inlier counts therefore overstate independent support. The precise setting does not solve that issue.

## D. Rotation sensitivity and correlated errors

Cached ablations use the exact Phase 3C accepted point/pixel arrays, deterministic seeds and unchanged PnP. They are experimental subset/perturbation comparisons, not online corrections. Straight-interval results:

| Measurement variant | Accumulated deg | Net deg | Opposing adjacent pairs |
|---|---:|---:|---:|
| Phase 3C baseline | 0.531526 | 0.025296 | 9/9 |
| One observation per rounded source/target pixel pair | 0.533847 | 0.025473 | 9/9 |
| At most 64 observations per occupied 4x4 cell | 0.521439 | 0.032849 | 9/9 |
| Near half by source depth | 0.527112 | 0.103744 | 9/9 |
| Far half by source depth | 0.532866 | 0.046787 | 9/9 |

Removing duplicates or changing depth/spatial support therefore does not remove the alternating component. These subset definitions were fixed diagnostic probes, not tuned production policies. Near-only estimates can be less stable, so removing far points indiscriminately is unsupported.

For target-coordinate perturbations of 0.1 px, median per-pair rotation change is 0.000586 degrees with independent Gaussian noise, versus 0.014466 degrees with noise shared by each image cell. A uniform horizontal/vertical shift produces about 0.007445/0.009037 degrees. PnP can absorb coherent image-coordinate errors into pose while leaving small residuals. These are controlled sensitivity results; they do not prove the actual image error has the injected distribution.

The baseline straight-interval rotation vectors, expressed in the initial optical basis, have a principal axis approximately (-0.0313,0.9374,0.3468), explaining 99.12% of demeaned variance. Signed projection onto that axis has lag-one correlation **-0.9930**. The precise candidate remains similarly concentrated (98.28%, lag correlation **-0.9957**). Axis sign is conventional; no unverified body-axis interpretation is applied.

Actual median reprojection residual decreases from **0.30776 to 0.29083 px** with precise upscaling, while the invariant rotation comparison slightly worsens. Residual means lie approximately in u=[-.0211,.0055], v=[-.0447,.0105] px originally and u=[-.0095,.0010], v=[-.0148,.0033] px for the candidate. Their correlations with the alternating y rotation are weak in this ten-pair sample (original -.086/-.231, candidate .172/-.089). Post-fit residuals can hide a coherent error absorbed by pose; this neither confirms nor rules out such bias. Regional residual plots explicitly show observed-minus-projected residuals after fitting, not GT optical flow.

## E. Robust estimation and depth uncertainty

The rigid prefilter remains unchanged at 1 m. For rectified stereo, `z=f*b/disparity`, giving axial sensitivity `|dz/dd|=z^2/(f*b)`. With f=610.17784 px and b=.31 m, a one-pixel disparity perturbation corresponds to about 0.085 m at 4 m depth and 13.2 m at 50 m depth. A fixed 1 m gate has radically different normalized meanings across depths. This is a verified weakness of the noise model, not evidence for a better arbitrary threshold.

`tools/diagnose_localization.py:33` propagates an explicitly assumed independent one-pixel u,v,disparity covariance through a simplified rectified stereo model and combines source/target uncertainty. Depth-stratified Euclidean and normalized residual distributions are saved per pair. Actual u/disparity correlation, affine-view correlation, nonlinear far-depth effects and pose uncertainty are not calibrated. Accordingly no chi-square cutoff, robust weighting policy or uncertainty gate was promoted into production.

Conditioning is measured from the projection Jacobian with translation columns scaled by median depth. Phase 3D comparisons use all retained rigid-filter points, not only PnP inliers; values are therefore not identical to earlier inlier-only reports. In straight travel median conditions are 7.9668/7.9671 original/candidate, and median PnP/Kabsch rotation disagreement is 0.02248/0.01627 degrees. Lower estimator disagreement does not establish physical correctness.

## F. Real-image baseline/candidate comparison

The candidate is the preserved source snapshot `OUT/candidate_source`, with only precise SIFT upscaling changed in production source. The final repository keeps the original detector. Baseline snapshot/archive: `OUT/phase3c_source` and `phase3c_source.zip`.

All candidate intervals were processed through real feature extraction, stereo/temporal matching, triangulation, filtering and pose estimation. The five older baseline intervals reuse Phase 3C's accepted estimates from frozen actual image captures. Their upstream feature extraction/matching was unchanged by Phase 3C. To verify reuse in the actual Phase 3C pipeline, pairs 709/710 and 100/101 were rerun: prefilter arrays, final correspondences and PnP rotations match exactly. The new validation intervals have fresh complete baseline image runs. This is not an attempt to validate changed SIFT using old correspondence arrays alone.

Every compared image hash and image ID matches; GT associations were checked against actual timestamp IDs. Nominal intrinsics, baseline, manual triangulation, deterministic seeds and estimation thresholds are fixed. Loop closure and graph optimization are disabled. All **152/152 pairs succeed in both versions**; no fabricated increments or disconnected bridges are present.

New validation intervals were declared before their VO results were inspected: 200+12 is the first all-steps-above-.15 m GT window in the designated 200:288 range; 574+12 is the maximum accumulated GT rotation window in the designated 300:639 range. They do not overlap the five diagnostic intervals or each other. Only Moon_1 is present locally, so cross-sequence validation was unavailable.

| Interval | Pairs | GT accumulated deg | Baseline accumulated | Candidate accumulated | Baseline net | Candidate net | GT net |
|---|---:|---:|---:|---:|---:|---:|---:|
| Startup 0 | 8 | .016394 | .306333 | .309924 | .268303 | .275478 | .006759 |
| Translation 709 | 10 | .013380 | .531526 | .542568 | .025296 | .039242 | .003748 |
| Turning 899 | 10 | 9.717382 | 9.924869 | 9.934027 | 9.719614 | 9.730652 | 9.717238 |
| Longer 750 | 40 | 21.198012 | 22.284563 | 22.286183 | 21.152993 | 21.163307 | 21.144553 |
| Earlier held-out 100 | 60 | 9.119854 | 5.103261 | 5.115739 | 1.282474 | 1.273831 | 1.438532 |
| New validation 200 | 12 | .579531 | .642596 | .646226 | .353049 | .365719 | .503538 |
| New validation 574 | 12 | 7.592199 | 7.787343 | 7.783836 | 7.582610 | 7.578991 | 7.586802 |

These are invariant angles, **not full SO(3) orientation errors or rotational RPE**. Accumulated rotation is not signed drift. Signed vectors and composed rotations are saved and plotted separately.

| Interval | Baseline angle-difference RMSE deg | Candidate | Baseline camera path m | Candidate camera path m |
|---|---:|---:|---:|---:|
| Startup | .062811 | .063323 | .014247 | .014303 |
| Translation | .051987 | .053055 | 1.706571 | 1.706733 |
| Turning | .051949 | .052457 | 2.990875 | 2.991595 |
| Longer | .052445 | .052787 | 10.813700 | 10.813725 |
| Earlier held-out | .105119 | .104802 | 16.679253 | 16.679578 |
| New validation 200 | .036559 | .036279 | 3.268631 | 3.269217 |
| New validation 574 | .046529 | .046972 | 3.370152 | 3.370653 |

The candidate slightly improves this scalar diagnostic on one new validation interval and worsens it on the other; neither changes the adjacent sign-opposition fraction. The four original diagnostic intervals worsen slightly. On the earlier held-out interval scalar RMSE improves slightly while net-angle agreement worsens. This does not support a generalized correction.

Camera-origin path/endpoint quantities are descriptive; they are not body-position errors. GT body origins and the camera lever arm remain unresolved. No body ATE, translational RPE, full rotational RPE, heading accuracy, aligned physical trajectory or scale fitting is reported.

## G. Timestamp and IMU evidence

There are 1094 left images, right images, depth records and GT rows, and 14,288 IMU rows. Left/right/depth timestamp lists match exactly, as do left filenames and timestamp records. Image-to-nearest-GT timestamp differences are within +/-128 ns, consistent with numeric export precision. Image intervals have median .108351 s and range .099755 to .372491 s. IMU median interval is .008329 s, with larger startup gaps. Nearest IMU records are approximately 2.26–5.58 microseconds later than image labels.

This verifies label association, not actual exposure/render/physics synchronization. The official [AirSim image documentation](https://microsoft.github.io/AirSim/image_apis/) recommends pausing simulation when querying physics state in sync with image APIs. The local exporter code proving the relevant capture procedure is unavailable. No timing offset was fitted or applied.

An additional independent sensor diagnostic integrates raw gyro readings in rad/s over the exact GT intervals, with integer timestamps, endpoint interpolation and trapezoidal rotation increments. It uses no fitted mount, time shift, GT bias subtraction or online fusion. Sensor noise/bias and calibration remain limitations. Accumulated gyro/GT rotation angles are:

| Interval | Raw gyro deg | GT deg |
|---|---:|---:|
| Translation | .022767 | .013380 |
| Turning | 9.625493 | 9.717382 |
| Longer | 21.231437 | 21.198012 |
| Earlier held-out | 9.118531 | 9.119854 |
| New validation 200 | .596785 | .579531 |
| New validation 574 | 7.613821 | 7.592199 |

Raw gyro broadly supports GT magnitudes, rather than VO's .54-degree straight oscillation or approximately 5.1-degree accumulated rotation on the earlier held-out interval. It does not prove GT is perfect or that rendering is faulty. A discrepancy between image-derived motion and the physical-state stream remains a plausible explanation requiring exporter/simulator evidence.

Exact information to request from the authors: the local export's simulator/AirSim version and settings; camera actor-parent transforms and physical GT pose origin; whether both stereo images and depth are requested in one call; pause/continue and physics-state query order; the meanings and sources of each saved timestamp; image response camera pose/time; render tick versus physics tick handling; anti-aliasing/temporal jitter, motion blur, exposure and resolution settings. Do not select a contradictory published mounting matrix or infer one by fitting VO.

## H. Tests, implementation decision, runtime and memory

No production estimator or detector correction is adopted. The temporary precise-upscaling edit is preserved in the hashed candidate snapshot and all its results; production `visual_slam` source matches Phase 3C. The verified Kabsch, PnP, CAHV, SE(3), strict rejection, rigid filtering, frame identity and triangulation contracts remain intact.

Six new tests live in `tests/test_feature_localization.py:19–77`. They explicitly construct the experimental precise detector, avoiding a misleading requirement to install it in production. Original failing evidence remains saved. Final suite:

- GTSAM environment: **80/80 pass**, 8.124 seconds, `final_tests_gtsam.log`.
- Original manual environment: **80 run, 77 pass, 3 GTSAM-only skips**, 5.255 seconds, `final_tests_manual.log`.

Existing 74 tests remain covered. GTSAM is only exercised in its isolated tests, not the VO experiments.

`tools/capture_frontend.py:26,44` adds an optional four-image extraction cache to the experimental runner, keyed by image shape, dtype and SHA-256 content. It never caches matches or poses. Actual cached/uncached two-pair runs produced identical saved arrays and poses (`cache_equivalence.json`). No production performance code changed.

Serial, identically cached two-pair timing on indices 200/201: baseline frontend 15.151/9.488 s; candidate 14.198/9.580 s. Feature extraction takes 10.246/5.242 s versus 10.053/5.250 s. First pair is cold; second reuses two images. These few measurements do not establish a reliable speed advantage. The earlier concurrently running experiments are not used for controlled runtime claims.

Four-image descriptor storage is about 48.5–48.7 MB baseline and 48.3–48.4 MB candidate, excluding keypoint objects, transient affine views, captured arrays and allocator overhead. The cache is bounded at four entries; process peak RSS was not measured. No claim of total-memory reduction is made.

## I. Files, provenance and reproducibility

Changed/new research files:

- `tools/capture_frontend.py:26`: optional bounded extraction cache.
- `tests/test_feature_localization.py:8`: independent analytic image and six localization/mapping tests.
- `tools/affine_localization_probe.py:12`, `tools/sift_precision_sweep.py:8`: original/precise image-coordinate probes.
- `tools/diagnose_localization.py:33,41,89`: depth covariance sensitivity, pixel/subset/PnP/reverse-PnP experiments.
- `tools/probe_image_localization.py:14,34`: timestamp inventory, LK round trips, descriptor reciprocity.
- `tools/audit_sensor_timing.py:16`: zero-offset raw gyro/GT comparison.
- `tools/report_phase3d.py:15,25`: actual-run comparison, image identity assertions, CSVs and plots.
- `tools/summarize_phase3d.py:13`: axis, signed residual, runtime and cache accounting.
- `PHASE3D_REPORT.md`: this report.

Primary output directories/files, relative to OUT:

| Artifact | Contents |
|---|---|
| `phase3c_source.zip`, `phase3c_source/`, `candidate_source/` | Preserved baseline and precise candidate source |
| `validation_plan.json`, `selection_provenance.json`, `candidate_plan.json` | Predeclared intervals and selection rules |
| `candidate_captures/` | All 152 real-image candidate pairs, hashes, point arrays, timing, poses and completion summaries |
| `validation_captures/` | Fresh 24-pair baseline image runs |
| `baseline_reuse_check/`, `baseline_reuse_equivalence.json` | Four actual-pipeline checks against reused Phase 3C results; exact matches |
| `cached_diagnostics/`, `validation_diagnostics/` | Pixel perturbations, subsets, reverse PnP, depth-normalized sensitivity |
| `image_probes/lk_pairs.json`, `lk_summary.json`, `descriptor_probe.json`, `timestamps.json` | Full image-tracking and synchronization evidence |
| `affine_localization_probe.json`, `sift_precision_sweep.json` | Synthetic localization data and constructor documentation |
| `imu_gt_comparison.json` | Per-pair gyro/GT angle diagnostics and assumptions |
| `comparison_final/summary.json`, `<interval>_pairs.json`, `<interval>.csv`, `<interval>.png` | Final seven-interval numerical and signed-rotation reports |
| `supplement_final/summary.json`, `regional_residuals.png` | Axis correlations, regional residual visualization with cell support counts, runtime and memory accounting |
| `timing_baseline/`, `timing_candidate/`, `cache_equivalence.json` | Controlled serial timing and cache verification |
| `localization_before.log`, `localization_extended.log`, `final_tests_*.log` | Before/after and complete regression evidence |

Each capture directory has launch-time source hashes, runner hash and settings. Completion manifest records final source commit, retained candidate decision and artifact hashes. Reproduction must use new output directories; tools refuse existing outputs. Use the original moon_slam Python for dataset comparisons; the GTSAM environment has a different OpenCV version and was not mixed into these runs.

Example commands from repository root, with `$out` set to the absolute OUT path and `$python` set to `C:\Users\ihita\anaconda3\envs\moon_slam\python.exe`:

```powershell
& $python tools/report_phase3d.py --root $out --previous "$out\..\phase3c_20261027" --dataset 'E:\LuSNAR\Moon_1' --output "$out\comparison_REPRO_NEW"
& $python tools/probe_image_localization.py --capture "$out\..\phase3c_20261027\captures" --paired "$out\..\phase3c_20261027\paired_final" --dataset 'E:\LuSNAR\Moon_1' --output "$out\image_probe_REPRO_NEW"
& $python tools/capture_frontend.py --source "$out\candidate_source" --dataset 'E:\LuSNAR\Moon_1' --plan "$out\candidate_plan.json" --output "$out\candidate_REPRO_NEW" --feature-cache
```

The last command repeats expensive image extraction and is unnecessary for reviewing completed results. The candidate snapshot is essential: the final production detector intentionally retains the Phase 3C setting.

## J. Evidence-ranked conclusion and next engineering step

**Confirmed:** original SIFT pyramid localization bias on analytic imagery; many correlated/repeated observations; much greater PnP sensitivity to correlated pixel perturbations; a strongly alternating image-derived rotation component; highly depth-dependent meaning of a fixed metric gate; matching image/GT timestamp labels; raw gyro broadly supporting GT rotation magnitudes.

**Not supported as the dominant explanation:** duplicate observations alone, descriptor matching alone, the particular SIFT pyramid bias, or simply retaining too many far points. Each tested alternative leaves the straight alternation. Earlier reference-depth substitution also did not remove it. These experiments weaken specific hypotheses; they do not rule out all combinations of image localization and stereo error.

**Unresolved:** render/physics synchronization, temporal rendering jitter, exact local camera mounting, and any shared image-coordinate bias not addressed by the candidate. The dominant remaining causal mechanism cannot be assigned conclusively from these artifacts. Do not declare a simulator defect from agreement between two image-based methods.

**Recommendation:** do not adopt precise SIFT or LK as an accuracy correction now; do not continue threshold/subset tuning on these intervals. Obtain the original exporter settings or a small independently controlled simulator capture with per-image camera poses and paused physics, then rerun the established diagnostics. This is likely more informative than further frontend-only changes.

Once physical frame/timing interpretation is resolved and a trustworthy camera-motion evaluation exists, a keyframe/local bundle-adjustment architecture is a justified next research stage for multi-frame consistency and uncertainty handling. It should be tested against this frozen VO baseline. It cannot be assumed to fix an image/GT synchronization discrepancy, and no mapping, BA, graph optimization or loop closure was implemented in this phase.
