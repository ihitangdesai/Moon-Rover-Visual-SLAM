# LuSNAR-only frozen stereo VO/local-SLAM validation

## Outcome

The reconnected original Moon_1 GT reproduces the Phase 4C diagnostics **exactly**.
An additional 48 preregistered image pairs complete successfully, bringing the
four-control comparison to **122 pairs across nine disjoint intervals**. C and E
accept map tracking on all 122 pairs, yet E has worse paired prospective pixel
prediction than B on **all nine intervals**. The new almost-stationary case
shows substantial excess angular motion even in pure VO. Tracking coverage,
mathematical correctness and low training residuals therefore do not establish
real trajectory accuracy.

No production estimator, calibration, threshold, loss weight, lifecycle rule or
default was changed. No loop closure, trajectory fitting or GT-assisted online
estimate was introduced. Only LuSNAR was used; no external dataset was
investigated, downloaded or integrated. Keep the frozen baselines; the evidence
does not support promoting E or adding global loop closure.

## Paths, checkpoint and environment

Repository R:
`C:\Users\ihita\Downloads\Moon-Rover-Visual-SLAM-fix-trajectory-frame-alignment\Moon-Rover-Visual-SLAM-fix-trajectory-frame-alignment`

Artifact parent V:
`C:\Users\ihita\.codex\visualizations\2026\10\26\01a17a40-6737-72e1-8280-1a7ebd0d08c1`

This investigation's output O: `V\lusnar_validation_20261029`.
All relative artifact paths below are under O unless explicitly stated otherwise.
The prior outputs remain at `V\phase4c_20261029`, `V\phase4a_20261028` and
`V\phase4b_20261029`.

Started clean at `fc1252abbe60797074d00af2f2b17ac9c1d220c8`, created branch
`codex/lusnar-validation-frozen-controls`. The final investigation commit is recorded
in `O\checkpoint.json`; this report is committed with the analysis tools.
Every `visual_slam/*.py` hash is unchanged from `frozen_manifest.json` and the
frozen snapshots. No environment packages were changed.

Primary Python: `C:\Users\ihita\anaconda3\envs\moon-slam-gtsam\python.exe`;
Python 3.11.18, GTSAM 4.3.0, NumPy 2.4.6, OpenCV 5.0.0, SciPy 1.17.1.
The existing full suite passed **131/131**, zero failures/skips, 16.424s:
`frozen_tests.log`. No synthetic test is represented as real-image accuracy.

## 1. Filesystem and integrity

Verified actual paths: `E:\LuSNAR`, `E:\LuSNAR\Moon_1`, `E:\slam_analysis`.

| Moon_1 path | Count / format |
|---|---|
| `image0\color` | 1,094 PNG, 1024x1024, 8-bit RGBA |
| `image1\color` | 1,094 PNG, same names and format |
| `image0\depth` | 1,094 grayscale float PFM |
| `image0\label` | 1,094 indexed-color PNG, 1024x1024 |
| `LiDAR` | 1,094 text scans plus `timestamp.txt` |
| `gt.txt` | 1,094 data rows, comma-delimited, 201,441 bytes |
| `imu.txt` | 14,288 data rows, comma-delimited, 1,211,120 bytes |
| Image timestamp manifests | Four files, each 1,094 data rows plus header |

Image IDs span `1693274724086398208` to `1693274844150504704` ns. The left,
right, depth and label timestamp manifests agree exactly with image names;
every referenced file exists. GT timestamps are unique and ordered; all GT/IMU
numeric values are finite. Quaternion norms lie in
[0.9999994335, 1.0000005431], consistent with text rounding.

All PNG signatures/dimension headers were checked, and representative images
decoded. The executed new pairs all decoded successfully. The 102 distinct
new stereo image files were rehashed after the run and match capture provenance.
The GT SHA256 is
`023a9352b744e7739d465e720379b538bcdc10af6f7fd5e5424185cb0a470d6e`.
The local GT is byte-identical to GT in `E:\LuSNAR\Moon_1.zip`.
This is not a full payload/CRC audit of every image, depth file or archive.

Only Moon_1 is extracted, but **Moon_1.zip through Moon_9.zip are locally present**.
Their GT row counts are respectively 1094, 1597, 1234, 1320, 1599, 1102, 1626,
1351 and 2087. ZIP central directories and GT headers were read without image
extraction. The archives total about 52.30 GB; all inventoried files total
62,092,601,035 bytes. No complete camera-mount/calibration configuration was
found in the local metadata or searched archive configuration formats.
Identical GT column labels do not prove identical physical mounts or simulator
settings. Moon_2–Moon_9 were inventoried, **not benchmarked** or declared calibrated.

Historical `E:\slam_analysis` remains read-only. Its 12 directories include
`main_baseline`, `dev_run`, `dev_full_run`, `revert_test`, `fix1b_test`,
`fix2_test`, `lba_test`, `lba_test_new`, `lba_full_run`, `extrinsic_test`,
`calib_test`, `test_artifacts`. Exact file counts are in `inventory.json`.
They are not substituted for reproducible frozen controls.

## 2. Restored GT and coordinate conventions

`tools/report_local_stability.py` was rerun against the **original** reconnected
`E:\LuSNAR\Moon_1\gt.txt`, using completed Phase 4C trajectories/observations.
`restored_phase4c/summary.json` is numerically and structurally identical to
`V\phase4c_20261029\report_final_saved_metadata\summary.json`: six intervals,
30 policy/interval records including the old diagnostic ablations. No discrepancy
was found. `gt_restoration_check.json` and `final_verification.json` record this.
No old image extraction was repeated.

File header: position `p_RS_R` in metres; quaternion columns **w,x,y,z**;
velocity and gyro/accelerometer bias columns follow. The existing documented
LuSNAR author clarification says body-to-world, as recorded in
`R\PHASE3B_FRAME_CONTRACT.md`. This direction is the declared GT interpretation.
Headers and quaternion normalization verify serialization, not the exact local
physical body origin or camera mounting. Rotation-angle tests cannot by
themselves certify transformation direction.

For column coordinates, `^A T_B` maps B into A. Estimated poses are `^S T_CL`,
left optical camera to its connected initial reference; landmarks are metres
in S. Existing canonical CAHV centres/triangulation use millimetres internally,
converted to metres by the established frontend contract. Frozen intrinsics:
f=610.17784 px, principal point (512,512), zero skew/distortion; stereo baseline
0.310 m. Full right-camera projection and local stereo BA are unchanged.

GT is `^W T_B`. Proper camera GT would require
`^W T_CL = ^W T_B ^B T_CL`. The physical `^B T_CL`, including translation/lever
arm, is still unverified. Do not install one of the contradictory published
candidate matrices or estimate it by fitting VO. The earlier paper/configuration
discrepancy remains unresolved; no new local settings resolve it.

Each image is associated with a unique GT row by integer nanoseconds, maximum
offset **128 ns**. No index compression, lost-pair omission or interpolation is
used. This tiny file-label discrepancy is insufficient to explain the observed
angular error. It does **not** prove that rendered images and physical states
were sampled simultaneously inside the simulator.

### Metrics permitted and blocked

Direct: each camera trajectory's own path/endpoint, step translation magnitudes,
local and initial-optical-basis signed rotation vectors, composed rotation
magnitudes, tracking/segment counts, paired prospective pixel errors and map/BA
statistics. Relative rotation **angle** is invariant to fixed camera/body rotation
conjugation. Its magnitude-difference RMSE is not full rotational RPE or heading.
Composed angle magnitude also loses axis/direction information.

Blocked: physical body ATE, same-origin translational RPE, full rotational RPE,
physical heading/ground-plane accuracy. No raw/aligned camera/body overlay is
presented as accuracy. Body-origin GT path is retained separately for context;
comparing its length with camera-origin path is not a calibrated scale-error test.
No similarity fitting or online GT input.

## 3. Frozen controls and preselection

| Control | Exact execution |
|---|---|
| A | Original modular stereo VO, manual triangulation, left optical output |
| B | A plus Phase 4A persistent map and local BA; all experimental flags false |
| C | B plus map tracking only; original seed/keyframe policies |
| E | Phase 4C map tracking, balanced seeds, geometric keyframes, separate lifecycle and guarded BA |

All use the same raw image-derived VO increments, observations, calibration,
seed 42 and one OpenCV thread. Global graph optimization and loop closure are
disabled. A's raw poses are obtained from the unchanged VO inside the capture
runner; its independent no-BA shadow is checked by the existing runner. C/E are
replayed on these exact measurements. B replay reproduces actual-image B poses
exactly on all 48 new pairs. E/C do not modify the frontend, so this is a valid
controlled backend comparison without redundant feature extraction. Prior
actual-image E/replay and A equivalence evidence remains preserved.

Previously completed intervals reused: 709+6, 750+20, 574+12, 200+12, 350+12,
1000+12 (74 pairs). All prior plan intervals were excluded from new selection.

| New interval | Rule frozen before estimator errors | GT body path | GT accumulated angle |
|---|---|---:|---:|
| 13+8, `new_low_motion` | Minimum unused GT path + angle/100 | 0.00008513 m | 0.003066 deg |
| 797+8, `new_strong_turn` | Maximum unused eight-pair accumulated angle | 2.086369 m | 7.305091 deg |
| 167+32, `new_sustained` | Maximum unused 32-pair accumulated path | 9.170158 m | 9.002688 deg |

`plan.json` and `preselection.json` were saved before extraction. GT is only
used for interval selection and offline diagnostics. These are representative
low-parallax, turning and sustained-motion cases, not a claim to exhaust every
visual difficulty. Accepted correspondence coverage reaches at least 12/16 image
cells in the new moving cases and 15/16 in low motion; there is no demonstrated
sparse-feature failure in this sample. No full-sequence multi-policy run was
launched. Initial budget: 48 pairs, under 25 minutes, <0.5 GB working set and
about 300 MB artifacts. Actual bounded capture/replay stayed within these limits.

## 4. Extended trajectory and map findings

All **122/122 frontend pairs succeed**. C and E both accept **122/122 map poses**,
zero VO fallbacks. Nine independent interval starts are deliberate experiment
boundaries, not tracking failures. These images do not exercise real tracking
loss; synthetic disconnection/fallback tests remain the evidence for that path.

Across all intervals B/C have 124 keyframes and 115 accepted BA calls; E has
107 keyframes and 98 accepted BA calls. No real BA call in these A/B/C/E runs is
rejected. Synthetic rejection tests must not be confused with measured real-run
rejection. A does not invoke map tracking or BA.

New scalar rotation-angle RMSE, degrees (**not full RPE**):

| Interval | A | B | C | E |
|---|---:|---:|---:|---:|
| Low motion | .007815 | .008420 | .008419 | .016992 |
| Strong turn | .052071 | .056351 | .058587 | .055951 |
| Sustained | .074298 | .073853 | .073579 | .073637 |

The sustained differences are small; E is not consistently better. On the strong
turn, raw VO has the smallest scalar error. Low motion favors A; E is clearly
worse. Complete nine-interval values are in the appendix and `benchmark/motion.csv`.

New paired prospective stereo RMS (each row uses the **same observations for
both methods**, not different full-map populations):

| Interval | E/B common points | E px | B px | C/B common points | C px | B px |
|---|---:|---:|---:|---:|---:|---:|
| Low motion | 80 | .807606 | .580810 | 1163 | .491140 | .509185 |
| Strong turn | 82 | 1.228435 | .962385 | 528 | 1.011997 | 1.012937 |
| Sustained | 441 | 1.246304 | 1.130974 | 2143 | 1.028086 | 1.027514 |

No invalid projections in these paired sets. E/C prediction likewise favors C
on all three. Different rows have different common support; the E/B subset is
much smaller and must not be represented as all landmarks. Predictions use the
previous map and the same current VO increment, before current map updates.
Current target pixels were not factors in the preceding BA, but current VO and
frontend filtering use these images. This is conditional map prediction, not a
fully independent future-motion forecast.

B and C are very similar on the moving cases. C offers a small low-motion
prediction improvement on its B-matched support, yet does not generally improve
the scalar rotation diagnostic. E maintains more current tracks but stores many
short-lived landmarks. New interval B/C/E keyframes are 2/2/2, 9/9/6, 33/33/32;
E median useful support is 156.5, 200, 200 versus B 165.5, 94, 90. E creates
287/704/3097 IDs versus B 200/293/822. E median tracked-frame count is 3/2/1
versus B 9/2/3. Better coverage is not longer-lived or more predictive geometry.
Per-frame observations, BA residuals/corrections and lifecycle counts are retained
in summary JSONs and tracking CSVs; no negative case was removed.

### Online output versus revised map history

Final BA history may revise earlier keyframe poses. The current pose originally
returned for each image is separately reconstructed into a **causal** trajectory.
These differ on moving sequences. On new sustained motion:

| Policy | Causal angle RMSE | Final-map angle RMSE |
|---|---:|---:|
| B | .074238 | .073853 |
| C | .074512 | .073579 |
| E | .075731 | .073637 |

Raw A is .074298. E's apparently slightly better final statistic does not show
better online estimation. This is a reporting distinction, not a newly discovered
pose-propagation bug. Stored outputs and replay are consistent.

## 5. Focused root-cause evidence

### Angular oscillation and underlying images

New low-motion A accumulates **.056165 deg**, net **.016974 deg**, against GT
accumulated **.003066 deg**. B accumulates .063002, C .068494, E .129400 deg.
E net angle is .017165 deg: much of its added angular travel cancels. A has
opposing adjacent rotation vectors on 6/7 transitions; B/C/E on 5/7. A's signed
principal-component lag-one correlation is -.692; E's is -.668. These patterns
are computed in a consistent initial optical basis, without assigning a rover
yaw axis. A fixed mounting rotation cannot remove the angle-magnitude discrepancy.

In contrast, new sustained motion has positive principal-component lag correlation
around .48 and real turns. Oscillation is not the sole form of error in every
motion regime. Signed vectors, step translations and composed rotation vectors
for every policy/image ID are in `benchmark/signed_motion.csv`.

Direct image phase correlation on low-motion pairs measures horizontal shifts
from approximately -.1168 to +.0682 px, with responses .9929-.9981. Median
descriptor displacements include +.0707 then -.1100 px. This shows coherent
subpixel image variation through a measurement process independent of descriptor
selection, but phase correlation assumes a global translation and uses the same
images. It is not ground-truth optical flow and does not identify a simulator bug.

Prior reproducible Phase 3D evidence remains relevant: .1px spatially correlated
perturbations changed PnP rotations much more than independent perturbations
(.014466 versus .000586 deg median); precise SIFT improved synthetic localization
without generally improving real VO; duplicate, spatial and depth subsets did
not remove straight-interval alternation. These experiments were not repeated or
installed as new frontend policies. See `R\PHASE3D_REPORT.md` and its saved outputs.

### Stereo depth and calibration scale

Native PFM row order/optical-axis interpretation is supported by sampled data:
median absolute relative depth discrepancies are .352% in prior translation,
.410% in prior longer motion; radial-range alternatives give about 9.1-9.7%,
vertical flipping about 84.5-90.8%. Implied baseline medians are .310081 and
.309346 m. New low/turn/sustained medians are .309702/.309637/.309799 m, with
depth discrepancies .421%/.448%/.426%. This argues against a gross baseline,
millimetre/metre or depth-row-order mistake for the sampled correspondences.
It does not certify camera mounting or full distortion/extrinsic calibration.

New accepted points have median depths about 2.49/2.76/2.78 m. The two prior
diagnostic samples have per-pixel relative disparity sensitivity about 1.48% and
1.37% at median depth. Far-point sensitivity still grows quadratically in axial
depth. Depth files themselves are simulator products, not independent physical
metrology; associations are nearest-pixel samples. All comparisons are offline.

### Landmark age, depth and spatial error

The frozen B/E replay adds pre-update age diagnostics without altering updates;
all 26 replayed poses equal earlier results exactly. Paired prediction RMS:

| Interval / E prior tracked-frame age | Points | B px | E px |
|---|---:|---:|---:|
| Translation, 0-1 | 9 | .688363 | .876625 |
| Translation, >=2 | 42 | .735054 | .962139 |
| Longer, 0-1 | 34 | .862891 | 1.087459 |
| Longer, >=2 | 230 | .991469 | 1.128367 |

E is worse for both groups. New seeds may influence the joint map, but the
evidence does not isolate newborn observations as the sole cause. These are
matched observational strata, not a randomized age intervention.

Error-versus-depth Spearman correlations are negative in both samples: E about
-.201 and -.272; B -.135 and -.353. Thus these samples do not show monotonically
worse prospective errors for farther points. Spatial support is uneven: 47/51
and 218/264 paired points lie in lower image quadrants. Signed regional residuals
differ, but upper-region samples can be as small as one point. Repeated features
and frames are correlated; do not interpret these correlations as independent
statistical significance or tune regional weights from them.

New correspondence sets contain only about 70.5-74.6% unique rounded left pixel
locations relative to raw match count. This supports caution about independent
information, not proof that duplication causes the oscillation. Median stereo
vertical discrepancies are .181/.126/.135px; PnP/Kabsch rotation disagreement
medians are .00813/.02209/.03020deg. Neither agreement nor small residuals certifies
truth. No new outlier threshold was tried.

### Timing and IMU

IMU timestamps are strictly increasing, median step .0083291s, maximum .3357088s.
Raw-gyro trapezoidal SO(3) integration over labelled image intervals yields
angle-magnitude RMSE .022531deg against GT across 1093 increments, median absolute
difference .001636deg and maximum .115285deg. No gyro bias, camera/IMU rotation
or time shift was fitted or applied. Noise, sampling, startup gaps and unknown
export conventions limit this comparison. It neither proves synchronized image
rendering nor proves a simulator defect. Exact render/exposure/physics event
ordering is absent from the local files and archives inspected.

## 6. Why good path length and residuals do not prove shape accuracy

Path length sums norms of translations. Pose integration uses
`p_next = p + R * delta_t`; rotation errors change the direction of subsequent
increments without changing their norms. Alternating angular errors may largely
cancel in net orientation while still producing local path changes. Body/camera
origin differences additionally prevent treating apparent path agreement as
same-origin accuracy.

PnP and BA optimize image residuals under a model. Pose and landmark coordinates
can absorb coherent image-coordinate error and reduce training residual while
predicting subsequent observations less well. The observed prospective failures
and prior perturbation tests support this limitation. They do not identify one
unique latent error distribution. The nominal BA information model assumes
independent pixel noise and fixed-anchor conditioning; its covariance is not a
calibrated accuracy guarantee. No current state-management implementation defect
was conclusively reproduced in this frozen investigation.

## 7. Evidence ranking and next decision

| Class | Established result / unresolved part | Resolution route |
|---|---|---|
| A: confirmed current software defects | No new production mathematical defect established. Earlier RANSAC/frame/lifecycle defects remain corrected and tested. | Preserve frozen implementation; propose fixes only with reproductions. |
| B: evaluation/frame defects | Restored GT exactly agrees; unique timestamps verified. Camera/body accuracy without mounting remains invalid. Final versus causal statistics must be distinguished. | Available artifacts resolve association and causal reporting; mounting requires external evidence. |
| C: measurement/model limitations | Excess invariant angular motion, subpixel image variation, duplicate support, depth-dependent sensitivity and E's worse prospective prediction are measured. | Saved measurements permit further controlled residual/model diagnostics; low residual alone is insufficient. |
| D: plausible hypotheses | Correlated localization, render/sample timing, joint pose/point tradeoffs, selection bias and uncertainty-model mismatch. Newborn-only and far-depth-only explanations are not supported by the sampled strata. | Separate controlled tests; no omnibus policy changes or held-out tuning. |
| E: required external evidence | Exact local camera/body SE(3), GT origin/direction export implementation, distortion/rectification, per-image physics/render pose and time semantics. | Original LuSNAR exporter settings/code or calibration evidence, not trajectory fitting. |

**No-go for global loop closure; do not promote E.** The nine-interval predictive
result is consistently negative despite complete tracking. C remains a useful
separate control, not a demonstrated universal accuracy improvement over A/B.

Smallest next step: obtain the LuSNAR export's camera mounting and per-image
render/physics timestamp/pose contract. This enables the currently blocked
same-origin metrics and directly tests a major unresolved mechanism without
changing VO. If that evidence is unavailable, the next internal experiment should
isolate the effect of BA on matched observations with fixed support and measured
correlated pixel/depth uncertainty, rather than implementing another lifecycle
policy or tuning thresholds. The present age results do not justify an automatic
landmark-maturation fix. Another local LuSNAR sequence is possible only after
checking its calibration/export contract; archives alone are not that proof.
No new development phase, external-dataset benchmark or loop closure was started.

## 8. Performance, artifacts and reproducibility

New capture elapsed processing: 80.275s low motion, 77.848s turn, 329.435s sustained
(487.558s total, about .098 pairs/s). This is B's image pipeline plus its no-BA
shadow diagnostic, not pure frontend or independently timed A/C/E image runs.
Maximum sampled working sets: 324,296,704 / 341,950,464 / 348,512,256 bytes.
Three-policy replay process peaks: 277,172,224 bytes short, 284,778,496 bytes long.
These are whole-process totals, not policy-specific allocations.

Median mapping replay seconds/pair B/C/E: low .513/.783/.625; turn
.698/.743/2.032; sustained .845/.938/3.464. Some diagnostic jobs overlapped, so
these are measured elapsed costs, not isolated speedup claims. At verification
the new artifact tree occupied 182,433,465 bytes. Historical archive storage
still grows; no constant-memory full-Moon_1 claim is made.

Saved evidence under O:

* `inventory.json`, `timing_archives/inventory_timing.json`,
  `timing_archives/gyro_gt_angles.csv`: files, manifests, archives and IMU check.
* `frozen_manifest.json`, `frozen_source/`, `plan.json`, `preselection.json`:
  exact settings, hashes and preselection before estimator evaluation.
* `restored_phase4c/`, `gt_restoration_check.json`: direct original-GT restoration.
* `fresh_captures/`: all 48 image-derived observations, raw VO and B map outputs.
* `extended_short/`, `extended_long/`: complete B/C/E replay states/provenance.
* `extended_report/`: per-pair tracking CSVs, summary JSON, comparison CSV, plots.
* `benchmark/motion.csv`, `signed_motion.csv`, `paired_predictions.csv`,
  `metrics_contract.json`: all nine intervals and causal/final distinctions.
* `quality_replay/`, `quality_verification.json`: exact-pose age/depth replay.
* `new_measurements_v2/measurements.json`: final image/depth analysis. The first
  `new_measurements/` output is retained but its photometric RMS was windowed:
  OpenCV phase correlation modified input arrays in-place. The analysis tool now
  computes raw RMS before that call; an independent image reread verifies it.
  This diagnostic-only correction does not affect any pose, selection or other
  measurement. Do not use the first output's photometric RMS.
* `frozen_tests.log`, experiment logs, `final_verification.json`, `checkpoint.json`.

Source additions only, under R: `tools/inventory_lusnar_validation.py`,
`inspect_lusnar_timing.py`, `replay_lusnar_quality.py`,
`analyze_lusnar_captures.py`, `summarize_lusnar_benchmark.py`,
`summarize_lusnar_quality.py`, `verify_lusnar_benchmark.py`, and this report.
Existing production files and tests are unchanged. Final verification checks
frozen source hashes, exact B image/replay equality, shared raw VO increments,
GT restoration and 102 new stereo image hashes.

Run from R in PowerShell; always choose fresh output paths:

```powershell
$py='C:\Users\ihita\anaconda3\envs\moon-slam-gtsam\python.exe'
$env:PATH='C:\Users\ihita\anaconda3\envs\moon-slam-gtsam\Library\bin;'+$env:PATH
$v='C:\Users\ihita\.codex\visualizations\2026\10\26\01a17a40-6737-72e1-8280-1a7ebd0d08c1'
$o="$v\lusnar_validation_20261029"
$env:MPLCONFIGDIR="$o\mpl"
& $py -m unittest discover -s tests -v
& $py tools/report_local_stability.py --comparisons "$v\phase4c_20261029\diagnostic_comparison" "$v\phase4c_20261029\prior_validation" "$v\phase4c_20261029\new_validation" --dataset E:\LuSNAR\Moon_1 --output "$o\fresh_gt_restore"
& $py tools/run_local_mapping.py --dataset E:\LuSNAR\Moon_1 --plan "$o\plan.json" --mode mapping --output "$o\fresh_image_rerun"
& $py tools/compare_local_stability.py --captures "$o\fresh_captures" --policies phase4a tracking phase4c --output "$o\fresh_replay"
& $py tools/report_local_stability.py --comparisons "$o\extended_short" "$o\extended_long" --dataset E:\LuSNAR\Moon_1 --output "$o\fresh_extended_report"
& $py tools/replay_lusnar_quality.py --captures "$v\phase4a_20261028\smoke_mapping" "$v\phase4a_20261028\validation_mapping" --intervals translation_smoke longer_motion --dataset E:\LuSNAR\Moon_1 --output "$o\fresh_quality_replay"
```

No rerun is required to inspect the completed evidence. Tools refuse output
directory overwrite. Original data and historical results remain untouched.

## Appendix: complete frozen-control comparison

All paths/endpoints are camera-origin metres. Angle errors are scalar magnitude RMSE, not full RPE. All rows retain full interval coverage.

| Interval | Policy | Pairs | Path m | Endpoint m | Scalar angle RMSE deg | Causal RMSE deg | Sum rotation deg | Net rotation deg |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| longer_motion | A | 20 | 5.173675 | 5.140392 | 0.052528 | n/a | 14.261160 | 13.854254 |
| longer_motion | B | 20 | 5.172342 | 5.138711 | 0.046310 | 0.049704 | 14.237258 | 13.819910 |
| longer_motion | C | 20 | 5.173010 | 5.139403 | 0.045950 | 0.049099 | 14.252880 | 13.831041 |
| longer_motion | E | 20 | 5.166049 | 5.132989 | 0.052739 | 0.054819 | 14.362413 | 13.948070 |
| translation_smoke | A | 6 | 1.082713 | 1.082698 | 0.052189 | n/a | 0.321871 | 0.017289 |
| translation_smoke | B | 6 | 1.082439 | 1.082383 | 0.048711 | 0.047747 | 0.296352 | 0.030804 |
| translation_smoke | C | 6 | 1.082439 | 1.082383 | 0.048711 | 0.047750 | 0.296352 | 0.030805 |
| translation_smoke | E | 6 | 1.082593 | 1.082570 | 0.058170 | 0.059999 | 0.354121 | 0.022864 |
| heldout_rotation | A | 12 | 3.370012 | 3.358563 | 0.045868 | n/a | 7.776394 | 7.571467 |
| heldout_rotation | B | 12 | 3.364468 | 3.353386 | 0.050233 | 0.050121 | 7.792265 | 7.556760 |
| heldout_rotation | C | 12 | 3.365080 | 3.353943 | 0.049725 | 0.049520 | 7.785373 | 7.549927 |
| heldout_rotation | E | 12 | 3.367582 | 3.356219 | 0.049671 | 0.057758 | 7.835861 | 7.588451 |
| heldout_sustained | A | 12 | 3.268724 | 3.268701 | 0.036603 | n/a | 0.650964 | 0.346326 |
| heldout_sustained | B | 12 | 3.265763 | 3.265682 | 0.043539 | 0.045862 | 0.712157 | 0.325004 |
| heldout_sustained | C | 12 | 3.265303 | 3.265208 | 0.045921 | 0.047421 | 0.739338 | 0.327964 |
| heldout_sustained | E | 12 | 3.264067 | 3.264044 | 0.033421 | 0.034128 | 0.637140 | 0.326367 |
| new_heldout_late | A | 12 | 3.142239 | 3.138912 | 0.052485 | n/a | 3.244789 | 2.718682 |
| new_heldout_late | B | 12 | 3.139076 | 3.135714 | 0.053284 | 0.056364 | 3.249378 | 2.719109 |
| new_heldout_late | C | 12 | 3.138645 | 3.135281 | 0.053773 | 0.056258 | 3.254334 | 2.719492 |
| new_heldout_late | E | 12 | 3.137089 | 3.133567 | 0.054901 | 0.052992 | 3.283199 | 2.684475 |
| new_heldout_mid | A | 12 | 2.674171 | 2.669311 | 0.049431 | n/a | 2.820091 | 2.523506 |
| new_heldout_mid | B | 12 | 2.671614 | 2.666773 | 0.048875 | 0.049255 | 2.801709 | 2.494633 |
| new_heldout_mid | C | 12 | 2.671457 | 2.666617 | 0.048661 | 0.048405 | 2.799340 | 2.492484 |
| new_heldout_mid | E | 12 | 2.673857 | 2.668905 | 0.055526 | 0.061573 | 2.917129 | 2.513853 |
| new_low_motion | A | 8 | 0.004811 | 0.001782 | 0.007815 | n/a | 0.056165 | 0.016974 |
| new_low_motion | B | 8 | 0.005873 | 0.000696 | 0.008420 | 0.008420 | 0.063002 | 0.011411 |
| new_low_motion | C | 8 | 0.006282 | 0.000323 | 0.008419 | 0.008419 | 0.068494 | 0.008832 |
| new_low_motion | E | 8 | 0.007584 | 0.000767 | 0.016992 | 0.016992 | 0.129400 | 0.017165 |
| new_strong_turn | A | 8 | 2.080841 | 2.072929 | 0.052071 | n/a | 7.429094 | 7.316694 |
| new_strong_turn | B | 8 | 2.081064 | 2.073292 | 0.056351 | 0.053413 | 7.433051 | 7.314676 |
| new_strong_turn | C | 8 | 2.081803 | 2.073812 | 0.058587 | 0.058750 | 7.410969 | 7.289437 |
| new_strong_turn | E | 8 | 2.080933 | 2.073145 | 0.055951 | 0.054215 | 7.425180 | 7.328691 |
| new_sustained | A | 32 | 9.203782 | 9.177913 | 0.074298 | n/a | 8.220396 | 5.693709 |
| new_sustained | B | 32 | 9.204586 | 9.178443 | 0.073853 | 0.074238 | 8.320038 | 5.743416 |
| new_sustained | C | 32 | 9.204459 | 9.178215 | 0.073579 | 0.074512 | 8.330110 | 5.741361 |
| new_sustained | E | 32 | 9.196462 | 9.171047 | 0.073637 | 0.075731 | 8.235560 | 5.503881 |

Map support at interval end; eligible/dormant are not instrumented for legacy B/C. Historical retained/archived counts are distinct from current useful tracks. Median lifetime is the stored tracked-frame counter, not seconds.

| Interval | Policy | Eligible/dormant | Graph retained/archived | Useful tracks median | Lifetime median | KFs | Stereo obs | BA accept/reject | Max BA correction deg | Replay median s |
|---|---|---|---|---:|---:|---:|---:|---|---:|---:|
| longer_motion | B | n/a | 181/378 | 87.0 | 3.0 | 21 | 2068 | 20/0 | 0.057685 | 0.894 |
| longer_motion | C | n/a | 180/378 | 86.5 | 3.0 | 21 | 2064 | 20/0 | 0.064320 | 0.984 |
| longer_motion | E | 200/356 | 556/1330 | 200.0 | 1.0 | 19 | 3800 | 18/0 | 0.050711 | 4.110 |
| translation_smoke | B | n/a | 180/20 | 146.5 | 6.0 | 7 | 1080 | 6/0 | 0.037078 | 0.801 |
| translation_smoke | C | n/a | 180/20 | 146.5 | 6.0 | 7 | 1080 | 6/0 | 0.017530 | 0.929 |
| translation_smoke | E | 134/365 | 499/0 | 194.5 | 2.0 | 4 | 800 | 3/0 | 0.021765 | 1.772 |
| heldout_rotation | B | n/a | 178/198 | 90.5 | 3.0 | 13 | 1349 | 12/0 | 0.029132 | 0.936 |
| heldout_rotation | C | n/a | 178/198 | 90.5 | 3.0 | 13 | 1350 | 12/0 | 0.039126 | 1.091 |
| heldout_rotation | E | 200/361 | 561/604 | 200.0 | 1.0 | 11 | 2200 | 10/0 | 0.055864 | 4.373 |
| heldout_sustained | B | n/a | 180/190 | 91.5 | 3.0 | 13 | 1395 | 12/0 | 0.044594 | 1.014 |
| heldout_sustained | C | n/a | 180/190 | 92.0 | 3.0 | 13 | 1395 | 12/0 | 0.036470 | 1.094 |
| heldout_sustained | E | 200/357 | 557/716 | 200.0 | 1.0 | 12 | 2400 | 11/0 | 0.039651 | 5.079 |
| new_heldout_late | B | n/a | 179/182 | 96.5 | 3.0 | 13 | 1419 | 12/0 | 0.041829 | 1.108 |
| new_heldout_late | C | n/a | 181/180 | 96.5 | 3.0 | 13 | 1421 | 12/0 | 0.060242 | 1.226 |
| new_heldout_late | E | 200/393 | 593/558 | 200.0 | 1.0 | 11 | 2200 | 10/0 | 0.048000 | 4.475 |
| new_heldout_mid | B | n/a | 179/172 | 103.5 | 4.0 | 13 | 1556 | 12/0 | 0.040596 | 1.097 |
| new_heldout_mid | C | n/a | 179/172 | 104.0 | 4.0 | 13 | 1557 | 12/0 | 0.037303 | 1.293 |
| new_heldout_mid | E | 200/390 | 590/487 | 200.0 | 1.0 | 10 | 2000 | 9/0 | 0.052226 | 4.578 |
| new_low_motion | B | n/a | 200/0 | 165.5 | 9.0 | 2 | 363 | 1/0 | 0.008067 | 0.513 |
| new_low_motion | C | n/a | 200/0 | 165.5 | 9.0 | 2 | 363 | 1/0 | 0.008410 | 0.783 |
| new_low_motion | E | 152/135 | 287/0 | 156.5 | 3.0 | 2 | 400 | 1/0 | 0.013131 | 0.625 |
| new_strong_turn | B | n/a | 174/119 | 94.0 | 2.0 | 9 | 1014 | 8/0 | 0.065687 | 0.698 |
| new_strong_turn | C | n/a | 172/120 | 93.5 | 2.0 | 9 | 1014 | 8/0 | 0.078289 | 0.743 |
| new_strong_turn | E | 122/459 | 581/123 | 200.0 | 2.0 | 6 | 1200 | 5/0 | 0.048601 | 2.032 |
| new_sustained | B | n/a | 187/635 | 90.0 | 3.0 | 33 | 3151 | 32/0 | 0.048937 | 0.845 |
| new_sustained | C | n/a | 187/635 | 90.5 | 3.0 | 33 | 3151 | 32/0 | 0.079104 | 0.938 |
| new_sustained | E | 200/370 | 570/2527 | 200.0 | 1.0 | 32 | 6400 | 31/0 | 0.059256 | 3.464 |

E versus B prospective prediction on matched observations (zero invalid projections in all listed sets):

| Interval | Common points | E RMS px | B RMS px |
|---|---:|---:|---:|
| longer_motion | 264 | 1.123182 | 0.975860 |
| translation_smoke | 51 | 0.947610 | 0.727032 |
| heldout_rotation | 119 | 0.995117 | 0.817430 |
| heldout_sustained | 149 | 1.177402 | 1.059851 |
| new_heldout_late | 171 | 1.218703 | 1.092518 |
| new_heldout_mid | 170 | 0.913839 | 0.792609 |
| new_low_motion | 80 | 0.807606 | 0.580810 |
| new_strong_turn | 82 | 1.228435 | 0.962385 |
| new_sustained | 441 | 1.246304 | 1.130974 |
