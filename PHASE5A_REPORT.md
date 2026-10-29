# Phase 5A — zero-motion discrepancy and LuSNAR rotation investigation

## Decision

The identical-image discrepancy is reproducible and its immediate mechanism is established. Manual midpoint stereo triangulation produces points that do not lie exactly on their measured left-image bearings. The frozen PnP estimator treats these noisy points as fixed and fits only target-left measurements. Even when target and source left pixels are identical, identity has a nonzero residual; a small nonidentity pose reduces that objective. This is an inconsistent observation model across triangulation and motion fitting, not evidence of an incorrect PnP inversion, pose composition or defective OpenCV solver.

The mechanism is **not a sufficient explanation of real Moon_1 angular oscillation**. A diagnostic left-bearing substitution removes the identical-image discrepancy, yet on the eight actual near-stationary pairs accumulated rotation changes from 0.056516° to 0.057592° and opposing adjacent vectors remain on five of seven transitions. No production correction is adopted.

All 27 preregistered image-pair calls completed and accepted motion. Both first-consecutive-pair checks exactly reproduce the earlier frozen captures. The final GTSAM suite passed **134/134 tests**, with no failures or skips. All 21 recorded production-module hashes match the frozen source. This phase changes only diagnostic tools, three diagnostic tests and documentation.

## Recovery, scope and provenance

Branch: `codex/phase5a-rotation-causality`; parent checkpoint `020cf59b71c0d49560dd3ae7b24d27b87582f197`. The commit containing this report is the Phase 5A source checkpoint; its exact hash is also written to the external `checkpoint.json` after commit, avoiding a self-referential commit hash in this document.

Repository root R:
`C:\Users\ihita\Downloads\Moon-Rover-Visual-SLAM-fix-trajectory-frame-alignment\Moon-Rover-Visual-SLAM-fix-trajectory-frame-alignment`

Artifact root O:
`C:\Users\ihita\.codex\visualizations\2026\10\26\01a17a40-6737-72e1-8280-1a7ebd0d08c1\phase5a_rotation_20261029`

Prior capture root P:
`C:\Users\ihita\.codex\visualizations\2026\10\26\01a17a40-6737-72e1-8280-1a7ebd0d08c1\lusnar_validation_20261029\fresh_captures`

Original data: `E:\LuSNAR\Moon_1`; historical `E:\slam_analysis` is untouched. Only LuSNAR was used. Saved consecutive measurements at P were reused. The preregistration is `R\PHASE5A_PLAN.md`, copied into O before execution. The initial work produced the plan, cached measurements and identical-image finding; the resumed investigation completed the bounded pair suite, stage trace, fixed-support/synthetic controls, offline sensor/image analysis and this report. Completion is established from result files and successful process exits, not from job launch.

Python 3.11.18, NumPy 2.4.6, OpenCV 5.0.0, SciPy 1.17.1, GTSAM 4.3.0 in `C:\Users\ihita\anaconda3\envs\moon-slam-gtsam`. Manual triangulation, original SIFT/ASIFT, seed 42 per call, one OpenCV thread, unchanged thresholds, no graph optimization or loop closure. GTSAM is used by the regression suite, not by these VO experiments. Source snapshot, hashes, calibration/configuration and actual image IDs are retained in O.

Intervals were frozen as image pairs 13–20 and 797–804 (images 13–21 and 797–805). Per interval: one consecutive replay, seven direct gap estimates (four gap-2, two gap-4, one gap-8), three reverse pairs and one identical stereo control. Three known pixel-warp calls complete the 27-call budget. Reverse/zero/warp processing uses artificial increasing API timestamps, explicitly separate from actual capture IDs. These are geometry probes, not forward-time trajectories or fabricated GT associations.

## Where identity is lost

Detailed evidence: `O\zero_trace\trace.json`, `static_trace.npz`, `moving_trace.npz`; fixed PnP controls: `O\pnp_control_results.json`.

| Stage | Image 13 control | Image 797 control | Interpretation |
|---|---:|---:|---|
| Left/right extracted features | 23,669 / 24,064 | 24,063 / 23,827 | Uncached repeats exactly match cached keypoints and descriptors |
| Source/target stereo matches | 10,057 / 10,138 | 9,996 / 9,949 | Sequential matching calls are not identical |
| Stereo pair-set symmetric difference | 1,359 | 1,379 | Stereo association variability exists despite repeatable extraction |
| Common triangulated left IDs | 9,451 | 9,328 | Same left feature can participate in different stereo measurements |
| Exactly equal common 3D points | 9,405 | 9,256 | 46 / 72 common IDs have changed 3D |
| Temporal matches, all same feature ID | 23,669 | 24,063 | No temporal identity mismatch is needed for this discrepancy |
| Rigid-filter input → output | 9,451 → 9,451 | 9,328 → 9,326 | Filter is not the origin of the left-bearing inconsistency |
| PnP input / accepted | 9,451 / 9,445 | 9,326 / 9,321 | Every input temporal left pixel is exactly unchanged |
| Unique rounded left pixel locations | 6,182 | 6,037 | Raw support overstates distinct image locations; rounding is a diagnostic proxy |
| Source/target 3D RMS difference | 5.003 mm | 10.275 mm | Target triangulation variability could affect Kabsch |
| Estimated angle / translation norm | 0.002523370° / 0.216202 mm | 0.002528755° / 0.061517 mm | Both selected PnP |

The stereo matcher uses approximate matching; sequential call results differ under the recorded RNG stream. We establish this variability, not that every differing match is incorrect. It is **not necessary** for the selected PnP bias: replaying fixed source 3D against identical left pixels reproduces the same nonidentity estimate without using target 3D at all.

CAHV and optical pinhole projection agree to 2.28e-13 pixels on the tested cloud. The stored relative transform exactly equals the converted PnP result; integrated first pose exactly equals that transform. Zero-trace replays exactly reproduce the original controls. This rules out a downstream conversion/integration origin for these particular discrepancies; it does not validate the unknown physical mounting.

Relevant unchanged source evidence:

- `R\visual_slam\triangulation.py:103–105`: closest points on the two rays are averaged. Inconsistent stereo observations need not yield a point on either measured bearing.
- `R\visual_slam\slam_core.py:239–285`: source 3D unit/frame conversion, left-only `solvePnPRansac` at line 259, and the inverse/frame conversion at line 285.
- `R\visual_slam\slam_core.py:515`: the existing PnP/Kabsch selection compares support counts. These counts do not measure the uncertainty of the stereo points.

## Objective and residual evidence

Let X be the source stereo point, u the source-left pixel, and v=u for an identical image. With T mapping source coordinates to target coordinates, PnP minimizes `sum ||pi_L(T X)-v||²` on accepted support. If `pi_L(X) != u`, identity is not a zero-cost solution. PnP may absorb coherent source reprojection errors into rotation/translation. The returned odometry increment is the correctly converted inverse of this fitting transform.

Mean squared **2D residual norm**, in px², on the same accepted support before/after fitting:

| Control | Left at identity | Left at fitted pose | Right at identity | Right at fitted pose |
|---|---:|---:|---:|---:|
| Image 13 | 0.08204136 | 0.07806400 | 0.08190091 | 0.09309615 |
| Image 797 | 0.08223389 | 0.08169776 | 0.08242043 | 0.08400676 |

Left-only cost decreases while right and total stereo costs increase. Right measurements here are the corresponding original source-stereo pixels; identical-image identity is known independently. These are diagnostic costs, not the objective the production PnP claims to optimize.

Source-left measured-minus-projected mean residuals on full inputs are [-0.01558, -0.04796] px and [-0.01129, -0.02287] px. Image-13 accepted quadrants have markedly different vertical projected-minus-measured means: upper quadrants approximately +0.0086/+0.0088 px versus lower +0.0688/+0.0720 px. Median depths are approximately 8.49/7.57 m above versus 2.24/2.06 m below. Spatial/depth association is measured; it does not identify which physical image-generation process produced the residuals.

Two counterfactuals isolate the inconsistency without GT:

1. Keep X; replace target pixels with exact `pi_L(X)`.
2. Keep measured pixels and each point's depth; put X exactly on the measured source-left ray.

Both reduce the zero-control estimate to numerical scale (angles below 2.6e-7° and translations below 3.1e-8 m). They change the observation model and are **experimental counterfactuals**, not validated replacement triangulators. Keeping a noisy depth while imposing a bearing can discard useful stereo information.

## Independent synthetic controls

`R\tests\test_phase5a_diagnostics.py` generates 100 independently known nondegenerate scene points at 3–7 m, f=610.17784 px, baseline 0.31 m. Left measurements are exact; fixed right vertical perturbations are identical across time. True motion is identity. Frozen production triangulation and PnP are exercised.

| Stereo observations | Estimated angle | Translation norm | Left identity → fit cost (px²) | Right identity → fit cost (px²) |
|---|---:|---:|---:|---:|
| Exact | 0.000000589° | 0.0000528 mm | approximately 0 → 3.8e-12 | numerical scale |
| Correlated right +0.4 px | 0.0189994° | 0.03984 mm | 0.0400163 → 0.00000462 | 0.0400213 → 0.1600743 |
| Independent right noise, sigma 0.2 px | 0.00691026° | 0.39799 mm | 0.00825643 → 0.00778760 | 0.00825704 → 0.00966653 |

Repeated fixed-seed fits are bit-identical. Kabsch on identical reconstructed clouds returns identity. Exact-projection and left-bearing counterfactuals restore identity within tolerance. Three tests pass and preserve these diagnostic witnesses; they do not change production behavior or assert a new estimator is accurate on real terrain.

The complete image frontend was also run with known target-stereo pixel shifts (+0.125,0), (-0.125,0), (0,+0.125) using linear interpolation and reflected borders. Median measured temporal displacements were approximately (+0.11865,+0.00183), (-0.11932,-0.00220), (+0.00162,+0.11855) px. Estimated angles were 0.007710°, 0.010335°, 0.008785°. These are known **pixel transformations**, not physically calibrated 3D motions, and cannot establish pose error in degrees.

## Does the mechanism explain real oscillation?

Original accepted consecutive estimates:

| Interval | GT accumulated angle | VO accumulated angle | Opposing adjacent VO vectors | Opposing feature-displacement chains |
|---|---:|---:|---:|---:|
| 13–20 | 0.003065996° | 0.056164923° | 6/7 | 68.78% of 29,402 chains |
| 797–804 | 7.305090852° | 7.429094182° | 2/7 | 0.962% of 8,526 chains |

Near-stationary net composed VO angle is 0.016973743°, substantially less than accumulated absolute angle. Chains require an identical shared-image feature ID and equal intermediate pixels; ASIFT duplicates/correlations mean these counts are not independent samples. Opposing local-camera vectors are descriptive, not full rotational error against body GT.

On the same saved near-stationary accepted input subset, newly seeded deterministic PnP refits give:

| Fixed-input experiment | Sum of angles | Net composed angle | Opposing transitions |
|---|---:|---:|---:|
| Original stereo points | 0.056515598° | 0.016979979° | 6/7 |
| Left-bearing diagnostic points | 0.057591625° | 0.008725665° | 5/7 |

This small difference from the original full-pipeline 0.056164923° is explicitly due to refitting the saved accepted subset with a fresh solver seed. The bearing experiment does not remove excess angular motion. A lower net angle alone is not improved physical orientation accuracy. The zero-control effect is real and relevant to small rotations, but assigning it a fraction of real error by subtracting scalar angles would be invalid.

## Temporal consistency

For D_ab = ^Ca T_Cb, direct/composed discrepancy is `inverse(product(D_i,i+1)) @ D_ab`; forward/reverse closure is `D_ab @ D_ba`. Translation closure is a compatible SE(3) discrepancy norm, not GT translational RPE. Full per-pair support and all 27 results are in `O\final\temporal_results.csv` and `O\temporal_analysis.json`.

| Interval and gap | Direct/composed rotation discrepancy | Translation discrepancy |
|---|---:|---:|
| Static gap 2, four starts | 0.002133–0.006552° | 0.213–0.516 mm |
| Static gap 4, two starts | 0.009562–0.010689° | 0.641–1.240 mm |
| Static gap 8 | 0.018041° | 1.794 mm |
| Moving gap 2, four starts | 0.013249–0.021644° | 0.455–1.225 mm |
| Moving gap 4, two starts | 0.039412–0.067525° | 1.741–4.046 mm |
| Moving gap 8 | 0.066779° | 5.855 mm |

| Forward/reverse endpoints | Rotation closure | Translation closure |
|---|---:|---:|
| 13 ↔ 14 | 0.005797° | 0.689 mm |
| 13 ↔ 15 | 0.004106° | 0.678 mm |
| 13 ↔ 21 | 0.001439° | 0.281 mm |
| 797 ↔ 798 | 0.010891° | 0.451 mm |
| 797 ↔ 799 | 0.032268° | 2.735 mm |
| 797 ↔ 805 | 0.055443° | 19.703 mm |

Direct, reverse and consecutive pipelines do not necessarily use the same correspondences. An additional fixed-input experiment uses exactly the same measured point pairs for both directions, swapping source/target clouds and pixels. Median rotation closure is 0.004228° static and 0.011329° moving. Imposing both measured left bearings reduces these medians to 0.000596° and 0.009896°. This supports a contribution of stereo/PnP inconsistency to inverse closure, stronger in the static sample.

Input support is controlled, but RANSAC acceptance is not forced: on static pairs 15 and 17 the common accepted set is one point smaller than input; on moving pair 802 it is two points smaller. All other pairs accept the entire shared input in both directions. Counts and matrices are saved in `fixed_support_results_v2.json`. Version 2 only adds support bookkeeping; its fitted transforms exactly equal version 1.

Gap tests demonstrate non-transitivity, not a simulator fault. All preregistered gap-2 starts are odd indices; both parities were not independently tested. Fewer steps also accumulate fewer measurement biases and use different support. This experiment cannot establish parity locking or a synchronization offset. Moving and static intervals both show inconsistency, with different magnitudes and correspondence regimes.

## Image, depth and sensor evidence

Fixed whole-image and 4×4 regional phase correlation uses Hanning windows, copies of images and both directions. All regions, texture scores and responses are retained in `O\image_sensor\checks.json`; annotated images are `static_regions.png` and `moving_regions.png`. Sky/weak-texture regions are not reliable displacement measurements. Phase correlation estimates a dominant translation, not a physical camera rotation or spatial flow field.

Static whole-image horizontal shifts include +0.0589, -0.0094, +0.0592, -0.1168, +0.0640, +0.0682, -0.0224, -0.0109 px with high whole-image responses. Actual images therefore contain coherent subpixel variations, independently of PnP fitting. This does not distinguish rendering, real camera motion, image sampling or GT timing. Feature-chain sign opposition reinforces the image-coordinate signature without providing independent physical truth.

Previous Phase 3D optical-flow and precise-upscaling studies are retained and not repeated: bidirectional LK and descriptor measurements differed, but alternation persisted under alternative tracking; removing duplicates, balancing regions and near/far subsets did not eliminate it. Correlated pixel perturbations affected PnP substantially more than independent perturbations. Improved synthetic SIFT localization did not establish a real VO correction. Those findings narrow hypotheses but do not identify a simulator defect.

Earlier LuSNAR-only depth comparisons found approximate agreement between stereo depth and supplied depth imagery (median relative discrepancies approximately 0.42% static and 0.45% moving; implied baselines approximately 0.30970 and 0.30964 m). These are reused prior diagnostics, not a new independent calibration measurement. This phase directly measures reconstructed-cloud repeatability and source reprojection consistency. A dedicated per-pixel time-series analysis of rendered depth was not run. Gross depth scale error is not supported; subpixel stereo uncertainty remains sufficient to affect small-angle fitting.

Original GT and IMU are read offline. Timestamp associations differ by at most 128 ns under the existing decimal-time parsing; this numerical agreement does not prove capture/render/physics synchronization. Raw gyro integration over matched intervals, without bias/offset fitting, yields accumulated angles 0.021394° static and 7.317885° moving. The static gyro total also exceeds GT; gyro noise and unknown export timing prevent treating it as an independent precise angular truth. No IMU was supplied to VO.

GT is documented body-to-world; camera output is left-optical. Scalar relative rotation angles are invariant to a fixed rigid mounting rotation, but full orientation/axis comparisons require that mounting and synchronized states. Camera/body translation origins differ under rotation. No body ATE, heading accuracy, full rotational RPE or same-origin translational RPE is claimed. Local files do not independently establish exact rendered camera pose at exposure or physics-state sampling time.

## Evidence-ranked hypotheses

| Hypothesis | Supporting evidence | Counterevidence / limitation | Discriminating experiment and status |
|---|---|---|---|
| Stereo-point/left-only PnP model inconsistency | Fixed inputs, source residuals, lower left/higher right objective, exact synthetic witnesses | Bearing substitution does not reduce real accumulated angular motion | Exact projection and bearing controls completed; confirms zero mechanism, not complete oscillation cause |
| Correlated image-coordinate errors | Regional residual structure, feature sign opposition, prior correlated perturbation sensitivity | Coherent image displacement can be real camera/render motion | Independent image phase/LK comparisons completed; exact rendered camera truth still missing |
| Temporal rendering/sampling variation | Coherent subpixel variations and temporal non-transitivity | Both also arise from ordinary noisy estimation; no renderer trace | Requires rendered poses/timestamps or independently controlled exporter reproduction; not completed |
| Gross stereo calibration/depth inconsistency | Nonzero stereo residuals and differing stereo matches | CAHV/pinhole agreement, approximate depth/baseline agreement, exact synthetic identity | Local projection and depth checks completed; exact physical calibration provenance remains incomplete |
| PnP bias under fixed uncertain scene geometry | Synthetic correlated noise creates 0.019° apparent motion; zero controls causal | Exact observations recover identity; PnP is optimizing its stated left objective | Fixed-support counterfactual completed; realistic full error attribution remains unproven |
| Image/GT state timing mismatch | Static GT, gyro and image evidence differ in magnitude | Labels match, no independently verified offset or exporter fault | Obtain original image render-state/physics timing evidence; not completed; no fitted offset |

Confirmed software behavior: repeatable features, variable sequential stereo matching, exact identical-image temporal matches, midpoint/left-only fitting inconsistency. No new incorrect matrix operation or unit conversion is demonstrated. The inconsistency is a model limitation with a deterministic regression witness, not a justification for silently replacing the frozen solver. Real image angular error remains only partially explained.

## Tests, runtime and files

Final full suite: `O\full_tests_final.log`, 134 tests in 15.504 s, OK; no failed/skipped tests. Three new diagnostic tests supplement the 131-test baseline. The 27 image-pair calls took 205.472 s in aggregate measured processing time; peak working set 674,828,288 bytes (approximately 644 MiB). Cached execution timing is not an uncached production throughput benchmark. The finalization and trace tools add offline overhead not included in that sum. No full-sequence processing was launched.

Added source files only:

- `PHASE5A_PLAN.md`, `PHASE5A_REPORT.md`.
- `tests/test_phase5a_diagnostics.py`: exact/same-noisy-stereo/counterfactual witnesses.
- `tools/run_phase5a_pairs.py`: bounded cached image experiments and provenance.
- `tools/analyze_phase5a_pairs.py`: temporal and inverse closure.
- `tools/phase5a_image_sensor_checks.py`: regional phase, feature chains, GT/gyro diagnostics.
- `tools/phase5a_pnp_controls.py`: fixed-cloud and real-subset counterfactuals.
- `tools/phase5a_zero_trace.py`: stage-by-stage identical-image audit.
- `tools/phase5a_fixed_support.py`: same-input forward/reverse and synthetic numerics.
- `tools/phase5a_finalize.py`: hash/coverage checks, numerical CSV and plots.

Key artifacts: `summary.json`, `provenance.json`, per-job `result.json`/`measurements.npz`, immutable cached `features/*.npz`, `temporal_analysis.json`, `pnp_control_results.json`, `fixed_support_results.json` and `_v2.json`, `zero_trace/`, `image_sensor/`, `final/verification.json`, `final/temporal_results.csv`, `final/rotation_diagnostics.png`. Original runner console log is alongside O as `phase5a_rotation_20261029.log`. Final source checkpoint and clean-tree result are in `O\checkpoint.json`.

## Reproduction

Run from R in PowerShell; choose a NEW output path for `$out` to preserve completed results. Existing captured measurements at `$captures` are read-only inputs. Regenerating the image runner is unnecessary for inspecting this report.

```powershell
$py = 'C:\Users\ihita\anaconda3\envs\moon-slam-gtsam\python.exe'
$env:PATH = 'C:\Users\ihita\anaconda3\envs\moon-slam-gtsam\Library\bin;' + $env:PATH
$data = 'E:\LuSNAR\Moon_1'
$artifacts = 'C:\Users\ihita\.codex\visualizations\2026\10\26\01a17a40-6737-72e1-8280-1a7ebd0d08c1'
$captures = "$artifacts\lusnar_validation_20261029\fresh_captures"
$out = "$artifacts\phase5a_rotation_reproduction_NEW"
& $py tools/run_phase5a_pairs.py --dataset $data --output $out
& $py tools/analyze_phase5a_pairs.py --experiments $out --captures $captures --dataset $data
& $py tools/phase5a_zero_trace.py --experiments $out --dataset $data
& $py tools/phase5a_pnp_controls.py --experiments $out --captures $captures
& $py tools/phase5a_fixed_support.py --experiments $out --captures $captures
& $py tools/phase5a_fixed_support.py --experiments $out --captures $captures --result-name fixed_support_results_v2.json
& $py tools/phase5a_image_sensor_checks.py --dataset $data --captures $captures --output "$out\image_sensor"
& $py tools/phase5a_finalize.py --experiments $out
& $py -m unittest discover -s tests -v
```

## One next action

Request the original exporter evidence for images 13–21 and 797–805: per-image rendered left/right camera poses, render/exposure timestamps, the associated physics-state sample times, and exact fixed camera/body transforms with units and quaternion conventions. This is a request for independent metadata, not an extrinsic or time-offset fit to VO. No message has been sent to the authors. This evidence would distinguish real rendered camera motion from sampling/localization artifacts and body-GT timing ambiguity. Until it is available, retain the frozen estimator and the measured uncertainty; do not install the bearing counterfactual or claim the real rotation discrepancy has been resolved.
