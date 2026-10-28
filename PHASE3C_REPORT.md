# Phase 3C — rigid correspondence filtering and rotation diagnosis

Completed 28 October 2026 on `phase3c-rotation-diagnostics`, based on the preserved Phase 3B commit `360be4df3987adb1071ce457c903d06cba0eec6d`.

**A confirmed geometric filtering defect is corrected. Physical rover trajectory accuracy is still unverified.** The correction retains rigid-scene correspondences, improves measured PnP conditioning, and changes real estimates. It does not eliminate alternating rotation error. Results on the held-out interval are mixed, so this is a geometric correctness improvement, not a demonstrated general accuracy improvement.

## Evidence locations and recovery

Repository root: `C:\Users\ihita\Downloads\Moon-Rover-Visual-SLAM-fix-trajectory-frame-alignment\Moon-Rover-Visual-SLAM-fix-trajectory-frame-alignment`.

All Phase 3C experiment artifacts are under:

`C:\Users\ihita\.codex\visualizations\2026\10\26\01a17a40-6737-72e1-8280-1a7ebd0d08c1\phase3c_20261027`

Below, **OUT** means this exact directory. Source references are relative to the repository root; line numbers refer to the Phase 3C files. The authoritative implementation remains `visual_slam.slam_core.ImprovedVisualSLAM`. The monolithic implementation was not changed.

Before interruption: calibration evidence, angular-cancellation analysis, initial depth checks, synthetic filter counterexamples, and the four diagnostic captures had been produced. The original capture command was still processing the held-out interval when work resumed. It subsequently finished successfully. A redundant resume process was stopped after discovering the original was alive. Its partial `captures_resume` output is preserved but excluded from every final statistic; see `OUT/recovery_notes.json`.

After resumption: completed all 128 captured pairs, implemented and tested the rigid filter, completed paired replay and depth/quadrant sensitivity studies, ran a serial end-to-end timing/integration check, generated final plots/tables, and ran both complete test suites. Earlier `initial_diagnostics`, `prefilter_probe` and `rigid_probe` directories are preliminary evidence, not the final comparison. No original dataset or historical result was edited or deleted.

## A. Confirmed root cause and mathematical correction

For rigid-scene point coordinates in successive camera reference frames,

`Y_i = R X_i + t`, hence `d_i = Y_i - X_i = (R-I)X_i + t`.

The original stage-three gate assumed these raw displacement vectors had similar magnitudes and directions. Under rotation they depend on point location and need not be parallel. Filtering their angle against a mean vector can reject exact rigid correspondences. Its strict magnitude test also fails when MAD is zero: every equal-magnitude vector fails `magnitude < median + 2.5*MAD`. A fallback then retained an arbitrary middle subset rather than establishing geometric validity.

Frozen-source counterexamples (`OUT/original_filter_counterexamples.json`):

| Exact input geometry | Expected retained | Original | Corrected |
|---|---:|---:|---:|
| Stationary, 48 points | 48 | 32 | 48 |
| Pure translation, 48 points | 48 | 32 | 48 |
| Asymmetric roll, 100 points, deterministic seed 7 | 100 | 27 | 100 |

The corrected gate tests residuals `||R X_i + t - Y_i||` against one common rigid transform. It delegates to the existing validated Kabsch RANSAC implementation, including its degeneracy, support, nonfinite-input, consensus-refit and failure checks. A rejected consensus stays rejected; descriptor/relaxed fallbacks no longer revive it at the two affected call sites. Other spatial/descriptor gates remain.

The existing scene configuration supplies the RANSAC threshold: 1000 mm for these runs, 1000 hypotheses, at least four inliers and 50% support. No threshold was tuned against GT. This threshold is broad and is **not** a calibrated depth uncertainty model. Passing it does not prove a feature match is correct. Downstream PnP and Kabsch retain their own robust estimation. The new prefilter uses a separate deterministic NumPy generator (seed 42), leaving the downstream global random stream unchanged.

The frozen old implementation is retained under `OUT/phase3b_source`; its original function is `visual_slam/correspondence_validation.py:205`. Current correction: the same file, `_remove_statistical_outliers_by_indices`, line 198; stage-three rejection propagation at line 175 and full-finder propagation at line 82. Injection is `visual_slam/slam_core.py:41`; optional RNG handling is at lines 173 and 197. No CAHV, PnP conversion, mounting, inversion or right-multiplication convention changed.

## B. Controlled real-data design and provenance

All runs use Moon_1, nominal f=610.17784 px, principal point (512,512), canonical left optical CAHV, 310 mm stereo baseline, manual triangulation, one OpenCV thread, fixed seeds, and no graph optimization or loop closure. GT and supplied depth never enter online VO or the paired filter comparison.

Frozen captures use Phase 3B source, actual image identities, hashes and launch provenance (`OUT/captures/provenance.json`). The four diagnostic intervals were previously chosen from GT. The held-out interval is the first disjoint 60-pair sustained-motion window from index 100 satisfying the GT step-length selection rule, chosen before its VO results were inspected. It is one held-out interval, not broad validation across terrains or datasets.

| Interval | Start index | Pairs |
|---|---:|---:|
| Startup | 0 | 8 |
| Low-rotation translation | 709 | 10 |
| Strongest short turn | 899 | 10 |
| Longer turning section | 750 | 40 |
| Held-out sustained motion | 100 | 60 |

`tools/capture_frontend.py:23` records points before and after the original gate, stereo/temporal pixels, estimator outputs, inlier indices and timing. It does not repeat feature extraction for candidate replay. `tools/replay_prefilter.py:21` applies the actual corrected filter to the saved prefilter points, then calls the unchanged pose estimators with identical per-pair seeds. It compares original filtering, rigid consensus, and a no-motion-gate ablation. The last is a diagnostic control only; it is not the production correction.

All 128 baseline and corrected pairs succeeded, and all selected PnP. No disconnected segments occurred in this sample. The replayed baseline increment matrices match the original captured estimates exactly (maximum element difference 0). Captured poses match the previously saved Phase 3B poses exactly for all four existing diagnostic intervals; no earlier held-out pose file exists. Image timestamps were matched to the corresponding GT rows, and this association was asserted during reporting.

The full 128-pair corrected comparison is a captured-correspondence replay, not a second full image-extraction run. One additional held-out pair was processed end-to-end with both source versions, serially, to check actual integration and runtime. This distinction is intentional and saves expensive unchanged feature extraction.

## C. Correspondence and conditioning results

Values below are per-interval medians. The condition number is computed from the PnP projection Jacobian with translation columns scaled by median depth; it is a diagnostic, not a calibrated covariance or an accuracy guarantee.

| Interval | Original retained | Corrected retained | Original condition | Corrected condition | Fraction of old rejects within final rigid 1 m residual |
|---|---:|---:|---:|---:|---:|
| Startup | 2376.5 | 5544.5 | 11.415 | 7.990 | 90.6% |
| Translation | 3109 | 3770.5 | 9.706 | 7.968 | 82.8% |
| Turning | 2612.5 | 3034.5 | 11.351 | 9.005 | 71.3% |
| Longer motion | 2693.5 | 3198.5 | 11.443 | 9.130 | 80.6% |
| Held-out | 2749 | 3378.5 | 9.793 | 7.346 | 70.6% |

The last column measures model consistency, not GT-confirmed match correctness. It shows the old gate rejects many observations consistent with the estimated rigid scene, including useful image regions. The deterministic exact-data tests establish that this can be mathematically incorrect. The real-data comparison establishes changed support, conditioning and pose estimates; it cannot label every retained/rejected match as physically correct.

Per-pair CSV files contain retained counts, hull coverage, residual medians, conditioning, translation magnitudes, scalar rotation magnitudes, actual image IDs and success. JSON files additionally retain both PnP and Kabsch estimates and inliers. First-pair correspondence plots use the same sparse display sample for each method; titles count all points, not merely displayed points.

## D. Translation and rotation comparisons

**Camera and body origins differ.** These path lengths are each trajectory's own-origin values, not physical translation errors or scale accuracy. A camera lever arm changes travel during body rotation. No mount has been fitted to GT.

| Interval | GT body path m | Original camera path m | Corrected camera path m | Original endpoint m | Corrected endpoint m | GT body endpoint m |
|---|---:|---:|---:|---:|---:|---:|
| Startup | 0.012179 | 0.015839 | 0.014247 | 0.004494 | 0.004971 | 0.010008 |
| Translation | 1.709412 | 1.707392 | 1.706571 | 1.707355 | 1.706536 | 1.709412 |
| Turning | 2.944706 | 2.992985 | 2.990875 | 2.978866 | 2.976731 | 2.940522 |
| Longer motion | 10.828103 | 10.820880 | 10.813700 | 10.738607 | 10.729654 | 10.761421 |
| Held-out | 16.681373 | 16.685644 | 16.679253 | 16.684592 | 16.678418 | 16.680908 |

Rotation angle is invariant under a fixed mounting rotation. Both individual increment angles and the angle of their composed rotation can therefore be compared without choosing mounting axes. This does **not** supply full rotational RPE or heading error.

| Interval | GT accumulated degrees | Original accumulated | Corrected accumulated | GT net angle | Original net | Corrected net |
|---|---:|---:|---:|---:|---:|---:|
| Startup | 0.016394 | 0.353248 | 0.306333 | 0.006759 | 0.271901 | 0.268303 |
| Translation | 0.013380 | 0.533334 | 0.531526 | 0.003748 | 0.063351 | 0.025296 |
| Turning | 9.717382 | 9.955463 | 9.924869 | 9.717238 | 9.788112 | 9.719614 |
| Longer motion | 21.198012 | 22.140437 | 22.284563 | 21.144553 | 20.801734 | 21.152993 |
| Held-out | 9.119854 | 5.130306 | 5.103261 | 1.438532 | 0.977675 | 1.282474 |

The straight interval has 88.12% cancellation originally and 95.24% after correction, using `1 - net_angle/sum_increment_angles`. Consecutive rotation vectors, expressed in the initial camera reference, oppose one another in **all nine adjacent comparisons for both methods**. Its accumulated angle barely changes (-0.34%), despite a smaller net angle. The demeaned rotation-vector RMS stays about 0.053 degrees per pair. Thus the correction changes a net component but does not remove angular oscillation.

The longer turning interval's accumulated angle becomes worse relative to GT even though its net angle becomes closer. Held-out accumulated rotation is already too small; reducing it slightly is not an improvement. Per-pair angle-difference RMSE (not RPE) changes from 0.104289 to 0.105119 degrees on held-out data, and 0.052086 to 0.052445 on longer motion. It decreases slightly on startup, translation and the short turn. These mixed results preclude claiming generalized rotation accuracy improvement.

Correct-looking distance does not imply correct geometry: `sum ||t_i||` discards translation directions, whereas integrated positions depend on accumulated rotations. Alternating angular errors can largely cancel in endpoint orientation while still perturbing intermediate trajectory directions. A constant mounting change cannot explain an invariant excess or deficit of rotation angle. Remaining possible causes include correlated feature localization, repeated observations, projection/matching bias and image/GT timing or simulator synchronization. Their individual causal contributions have not been established.

## E. Depth, matching and PnP quality

Dataset-author evidence identifies DepthPlanar PFM depths in metres. AirSim's Python PFM reader/writer preserves row order; a generic PFM vertical flip is wrong for these files. Native-row comparisons agree strongly, while flipped comparisons do not. Diagnostic depth sampling uses the nearest pixel; boundary pixels and subpixel interpolation limit its precision.

Across intervals, median triangulated/reference depth ratios range from 1.00027 to 1.00183. Median implied baselines range from 0.30940 to 0.30987 m, supporting the nominal 0.310 m stereo baseline. These measurements constrain stereo geometry, **not** the camera/body mount.

Offline depth substitution retained identical pixels and common valid support, replacing source depth only with reference DepthPlanar values. It was an explicitly labelled oracle sensitivity test, never online odometry or the candidate trajectory. In straight travel, accumulated/net angles change only from 0.533387/0.063409 degrees to 0.526928/0.062443. Depth correction alone therefore does not remove the oscillation. This evidence argues against stereo depth error being its dominant cause on that interval; it does not establish perfect stereo depth.

Far points remain sensitive: `sigma_z = z^2/(f*b)` for an assumed one-pixel disparity perturbation. This is a sensitivity, not a measured noise variance. For pair 710, far-tail sensitivity reaches roughly 97 m at the 99th percentile. Unweighted Euclidean Kabsch residuals and a broad fixed threshold do not model that heteroscedasticity.

Median original PnP inlier reprojection residuals are about 0.196 px startup, 0.293 px translation, 0.474 px turning, 0.419 px longer motion and 0.433 px held-out. Such residuals do not establish accurate motion: tiny systematic image shifts can be explained by biased rotations. The original selection rule compares inlier counts from different residual models (metres for Kabsch, pixels for PnP), so it is not a likelihood-based quality comparison. It was retained to isolate the filter change. In straight travel the original Kabsch accumulated/net angles are 0.846980/0.490276 degrees, worse than PnP's scalar diagnostics; blindly switching to Kabsch is unsupported.

Feature support is broad but not independent. Original median PnP hull coverage ranges from 0.515 to 0.705 of the image. At startup pair 0, 3008 PnP inliers occupy only 2201 distinct rounded pixels, and one 4x4 cell contains 21.1% of them. ASIFT creates multiple nearby observations; a large raw inlier count overstates independent information. Rounded-pixel equality is only a proxy for duplication, not proof that descriptors are identical.

Leaving out each image quadrant changes straight-travel pair rotations by median 0.00315 degrees, maximum 0.01355; across the five intervals the largest such change is 0.03915 degrees. This demonstrates spatial sensitivity, not the identity of the erroneous region. Temporal descriptor fallback was called **zero times across all 128 pairs**, so that fallback did not cause these observed errors. Its permissive policy remains a separate weakness (`visual_slam/temporal_matching.py:18,76,126`), as does the descriptor-stage fallback in correspondence validation.

## F. Physical calibration: evidence and unresolved questions

The Phase 3B frame contract remains authoritative for implementation notation: `^A T_B` maps B coordinates into A. VO stores left optical camera poses in the initial segment camera frame. Kabsch fits next-frame point coordinates from previous ones and is inverted for integration; PnP returns the common integration convention after CAHV conversion. Right multiplication remains unchanged. Optional body conversion uses full SE(3) conjugation, including lever arm, but no unverified mounting is installed.

The [official paper](https://arxiv.org/html/2407.06512v3) and [author response](https://github.com/zqyu9/LuSNAR-dataset/issues/1) support body x-forward/y-right/z-down, optical x-right/y-down/z-forward, nominal -20 degree pitch, and left camera location (1,-0.155,-1.5) m. The owner identifies GT as Body2world. The local GT header declares w,x,y,z quaternion ordering and p_RS_R position; quaternion norms are within about 6e-7 of one. Prior Phase 3B checks found the local/archive GT identical. These support interpretation, but do not independently identify the exact local mounting origin.

The strongest paper-derived candidate is:

`^B R_CL = Ry(-20deg) * [[0,0,1],[1,0,0],[0,1,0]]`, `^B p_CL = [1,-0.155,-1.5] m`.

It remains a candidate. The collaborator's [ORB-SLAM settings in issue 6](https://github.com/zqyu9/LuSNAR-dataset/issues/6) contain the transpose rotation and translation [0.155,-0.251559075,-0.573337594]. Inverting that full transform gives translation approximately [0.452723,-0.155,0.432481], still inconsistent with the paper. Reversing matrix direction alone cannot resolve the discrepancy. The settings' bf/f implies 0.31 m, while their RIGHT.P projection term implies 1 m. Different body/IMU origins are a possible explanation, not established fact.

The official repository tree and local metadata search did not supply the original simulator mount/export configuration. A third-party implementation is not independent authority for local calibration. Saved evidence: `OUT/calibration_evidence.json`, `official_repository_tree.json`, `third_party_repository_tree.json`; implementation details remain in `PHASE3B_FRAME_CONTRACT.md`.

Depth evidence: [dataset issue 4](https://github.com/zqyu9/LuSNAR-dataset/issues/4), [AirSim image conventions](https://microsoft.github.io/AirSim/image_apis/), and [official PFM implementation](https://raw.githubusercontent.com/microsoft/AirSim/main/PythonClient/airsim/utils.py).

To resolve calibration, obtain the exact simulator camera settings/actor hierarchy for this export, the physical pose origin used by gt.txt, mounting translations and Euler order/signs, and the image/GT timestamp-generation/synchronization code. No VO-to-GT fitting can substitute for this evidence. Body ATE, translational RPE, full rotational RPE, heading errors and physical ground-plane overlays remain unavailable. No rigid or similarity alignment was used to manufacture them.

## G. Code changes and regression tests

| File and function/entry | Change |
|---|---|
| `visual_slam/correspondence_validation.py:14,82,175,198` | Inject rigid estimator, replace invalid raw-motion gate, propagate failed consensus |
| `visual_slam/slam_core.py:41,173,197` | Reuse validated Kabsch for filter; isolated optional RNG |
| `visual_slam/evaluation.py:223` | Record correspondence filter identity in evaluation report |
| `tests/test_frontend_geometry.py:9` | Eight deterministic geometric, outlier, failure-propagation and RNG tests |
| `tools/capture_frontend.py:23` | Frozen-source image/correspondence capture and provenance |
| `tools/analyze_frontend_capture.py:14,54,72,112` | PFM interpretation, SO(3), residual/depth/coverage/conditioning diagnostics |
| `tools/replay_prefilter.py:21` | Paired estimator replay with baseline, ablation and actual rigid filter |
| `tools/depth_sensitivity.py:20` | Offline reference-depth and leave-quadrant-out sensitivity |
| `tools/report_phase3c.py:16` | Timestamp checks, paired numerical tables and labelled plots |
| `PHASE3C_REPORT.md` | This report |

Initial new tests reproduced two failures against the original gate (stationary and pure translation). The asymmetric-roll counterexample independently reproduces the rotation failure. Eight new tests now pass: stationary, pure rotations about all axes, translation/combined motion, asymmetric roll, 12/48 gross outliers, failed consensus propagation, global RNG preservation and full-finder rejection without relaxed revival. The outlier test retains exactly the 36 valid points rather than accepting all matches.

Final commands: `python -m unittest discover -s tests -v` in each environment.

| Environment | Result | Saved log |
|---|---|---|
| moon_slam, Python 3.10.18, NumPy 2.2.6, OpenCV 4.12, SciPy 1.15.3 | 74 run, 71 passed, 3 GTSAM-only skipped; 4.754 s | `OUT/final_tests_manual.log` |
| moon-slam-gtsam, Python 3.11.18, GTSAM 4.3.0, NumPy 2.4.6, OpenCV 5, SciPy 1.17.1 | 74/74 passed; 8.300 s | `OUT/final_tests_gtsam.log` |

All 66 earlier tests remain covered. GTSAM API/optimizer tests are isolated; it is not used in primary trajectory comparisons. No environment installation or base-environment modification was needed in this resumed work. `git diff --check` passes. Synthetic success is not a claim of dataset accuracy.

## H. Runtime, reproducibility and artifact index

Serial single-pair timing on held-out pair 100: original frontend 13.8771 s, corrected 14.1831 s (about 2.2% slower; approximately 0.0721 versus 0.0705 pair/s). Feature extraction alone is about 9.95 s in each. Stage-three time rises from 0.0020 to 0.2113 s due to the extra RANSAC call. These are one-pair measurements, not a statistical throughput benchmark. Image loading is recorded separately and affected by caching. Nested timings must not be summed twice. Mixed concurrent capture timings were not treated as the controlled runtime comparison.

Final artifact paths below are relative to OUT, whose absolute path is given above:

- `phase3b_source.zip`, `phase3b_source/`: frozen baseline source.
- `interval_plan.json`: GT-preselected intervals; `captures/provenance.json`: source hashes/runtime/settings.
- `captures/<interval>/<index>.npz` and `.json`: original observations and estimates; `summary.json` verifies completion.
- `paired_final/<interval>_{baseline,rigid_consensus,without_motion_filter}.json`: paired estimates, masks, increments and poses; `summary.json`: final trajectories and SO(3) diagnostics.
- `geometry_final/<interval>_geometry.json`, `<interval>_summary.csv`, `rotation_analysis.json`: original frontend quality and PnP/Kabsch rotation diagnostics.
- `sensitivity_final/<interval>.json`, `summary.json`: labelled reference-depth oracle and image-region sensitivity.
- `report_final/report.json`, `<interval>_comparison.csv`, `<interval>_diagnostics.png`, `<interval>_correspondences.png`: final numerical report, per-pair tables and plots. Translation diagnostic and correspondence plots were visually checked.
- `timing_baseline/`, `timing_corrected/`, `timing_plan.json`: actual image-pipeline integration and serial timing evidence.
- `original_filter_counterexamples.json`, `prefilter_before.log`, `final_tests_manual.log`, `final_tests_gtsam.log`: regression evidence.

For reproducibility, use the original moon_slam environment for replay (not the OpenCV 5 GTSAM environment). From repository root, choose a **new** output directory for each command; scripts refuse to overwrite an existing directory:

```powershell
$out = 'C:\Users\ihita\.codex\visualizations\2026\10\26\01a17a40-6737-72e1-8280-1a7ebd0d08c1\phase3c_20261027'
$python = 'C:\Users\ihita\anaconda3\envs\moon_slam\python.exe'
& $python tools/replay_prefilter.py --capture "$out\captures" --output "$out\paired_reproduction_NEW"
& $python tools/analyze_frontend_capture.py --capture "$out\captures" --dataset 'E:\LuSNAR\Moon_1' --output "$out\geometry_reproduction_NEW"
& $python tools/depth_sensitivity.py --capture "$out\captures" --dataset 'E:\LuSNAR\Moon_1' --output "$out\sensitivity_reproduction_NEW"
& $python tools/report_phase3c.py --root $out --dataset 'E:\LuSNAR\Moon_1' --output "$out\report_reproduction_NEW"
```

The final report generator reads the authoritative `paired_final`, `geometry_final` and timing folders. New replay outputs should be compared before replacing any report inputs; preserve the originals. Feature extraction need not be repeated to reproduce the filtering comparison.

## I. Evidence-ranked next work

1. **Resolve physical calibration and timing metadata.** This blocks physical ATE/RPE and trustworthy direction/heading claims. Obtain original settings and GT export code, including image render and GT sampling timing; test synchronization without optimizing VO against GT.
2. **Investigate pixel localization and correlated observations.** Angular oscillation persists with the corrected filter and reference depth. Measure repeatability and forward/backward image-space consistency, ASIFT duplicate support and signed residual structure. Treat rendering/timestamp effects as hypotheses until measured.
3. **Test uncertainty-aware stereo geometry and estimator quality.** Far-depth sensitivity and unlike PnP/Kabsch residual criteria are verified weaknesses. Develop independently calibrated uncertainty/conditioning criteria and held-out comparisons before changing thresholds or estimator selection.
4. **Audit remaining fallback contracts separately.** Temporal/descriptor fallbacks are permissive but were not activated as the cause of this sample's temporal errors. Changes need failure-focused tests and additional sequences, not speculative attribution.
5. **Broaden validation before any mapping work.** Preserve this checkpoint; preselect additional terrain/motion intervals and quantify signed residuals, invariant rotation diagnostics, runtime and rejection coverage. Current 128-pair validation includes one 60-pair held-out window, not complete Moon_1 or other Moon datasets. No complete-sequence accuracy claim is justified.

Phase 3C ends with a corrected rigid-scene gate and reproducible mixed real-data evidence. The exact remaining angular-error mechanism and the physical mounting are unresolved; the next phase should continue frontend/calibration validation rather than introduce full SLAM capabilities.
