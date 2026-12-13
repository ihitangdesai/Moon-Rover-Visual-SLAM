# Moon_1 Phase 4 | Temporal pixel measurements and frozen PnP

**Decision B.** Spatially coherent target displacements can produce the observed scale of angular oscillation. Independently computed image displacements show spatial structure and local reversals. They do not identify a specific erroneous temporal field, or separate physical motion, rendering and feature localization. Preserve the baseline and move to standard stereo trajectory evaluation.

## Scope and provenance

Branch codex/lusnar-temporal-pixels, base 9d11d64. See the [preregistered protocol](LUSNAR_TEMPORAL_PLAN.md). No new detection, matching, stereo depth substitution or estimator changes. Verified all 75 Phase 3 artifact digests, the original capture digests and all 24 frozen production module hashes. Recovered indices matched both feature arrays and ordered source XYZ and measured left pixels matched the 4.12 captures. [Phase 3](LUSNAR_PNP_REPORT.md) documents why historical duplicate keypoint IDs cannot be independently proved beyond the verified numerical rows. All 16 full production PnP replays reproduced archived matrices, translations and final indices exactly before any counterfactual.

Python 3.10.18, OpenCV 4.12.0, NumPy 2.2.6, SciPy 1.15.3, one OpenCV thread. The unchanged production PnP wrapper used 1000 iterations, 8 px, confidence 0.99 and seed 42 reset per call. Focal lengths 610.17784 px, principal point (512,512). Source XYZ in mm is divided by 1000 inside PnP. D maps next camera coordinates into current optical coordinates. Synthetic target y = π(D⁻¹X). Errors are angle of R_est R_trueᵀ and norm of t_est−t_true, in the current source frame. Body GT never enters these cases. Local adjacent opposition means negative dot product between successive local rotation vectors or between successive local error vectors, as labelled. Synthetic truth is conditional on the selected 3D clouds, not a declaration that their real depths are correct.

## Reproduction and visibility

|Population|Quiet 13–21|Moving 797–805|
|---|---:|---:|
|Full original rows|51,016|28,501|
|Common synthetic and matched real rows|47,049|28,498|
|Train / test / purged|38,430 / 8,512 / 107|22,501 / 5,951 / 46|
|Matched real RANSAC / final|47,029 / 47,029|28,477 / 28,480|
|Full / matched real angular sum °|0.053911 / 0.048826|7.439547 / 7.439963|
|Full / matched real opposition|6 / 6 of 7|2 / 2 of 7|
|Matched real measured train / test RMSE px|0.517 / 0.735|1.053 / 0.891|
|Conditional body sum ° / full scalar angle RMSE °|0.003066 / 0.007207|7.305091 / 0.051293|
|Archived Kabsch angular sum ° / median Kabsch–PnP orientation difference °|0.032095 / 0.008843|7.485007 / 0.024121|

A single geometric mask across every synthetic case excluded points outside the planned projections, including 3,967 quiet rows. This changed the real angular sum and is kept separate from the full baseline. Training excludes shared source or target feature IDs, rounded measured coordinates and rounded noiseless projected coordinates from any motion in held-out cells. Duplicates are retained within partitions for production comparability. A separate training-only refit evaluates all train/test rows including rejected ones. Test cells share the same images, frontend selection and perturbation process. They are not independent sequences.

## Controlled measurements

All 144 exact cases (9 motions × 16 pairs) passed before perturbation. Maximum rotation error 5.07×10⁻⁷° and translation error 6.80×10⁻⁸ m, including training-only fits. Largest exact withheld clean RMSE <0.000010 px. These include identity, +0.01° per axis and +1 mm per axis, combined low motion and a representative drive, defined independently of body GT. The exact identity projects the measured stereo XYZ, which can differ from the recorded source feature due to off-ray geometry. It is distinct from a real repeated-image control.

864 perturbed cases (3 motions × 6 fields × 3 amplitudes × 16 pairs). All full and training-only synthetic fits succeeded. Every perturbed input survived RANSAC and final checking in both fits. Thus at these amplitudes robust rejection did not protect against, or generate, the induced angular errors. First-order all-row predictions linearize π at the known target geometry using a left perturbation and transform the sign and basis back to D. Maximum discrepancy from the estimated rotation error vector was 0.00000813°. Instrumented synthetic solver calls took 9.75 s in aggregate excluding data preparation and evaluation.

B independent Gaussian, C alternating uniform, D alternating smooth sinusoidal, E alternating affine, F direction-preserving permutation of D vectors across rows, constant fixed-sign uniform. The RMS amplitude grid was informed by previous inter-image phase shifts, not independent uncertainty calibration. Only one deterministic draw per cloud. E and D are centered over features. Vectors are fixed across motion cases for each pair.

### Complete perturbation summary

Each triple in the rotation and translation columns follows **0.01 / 0.05 / 0.10 px** vector RMS. Entries are RMS over eight full fits. The last two columns use 0.05 px. Opposition counts use synthetic error vectors. Pixel errors are pooled by observation from the training-only refit. The final column gives measured training / measured held-out / clean held-out pixel RMSE. See conditions.csv for every amplitude, refit errors, support, sums and estimated-vector opposition.

|Source cloud / known motion|Field|Rotation RMS °|Translation RMS mm|Opp. /7|Pixel RMSE|
|---|---|---:|---:|---:|---:|
|static/zero|B|0.000043 / 0.000213 / 0.000426|0.0019 / 0.0097 / 0.0193|2|0.05001 / 0.04989 / 0.00129|
|static/zero|C|0.000803 / 0.004015 / 0.008030|0.0090 / 0.0449 / 0.0899|7|0.00685 / 0.00714 / 0.04958|
|static/zero|D|0.000871 / 0.004355 / 0.008710|0.0704 / 0.3521 / 0.7041|7|0.04118 / 0.04519 / 0.02964|
|static/zero|E|0.001685 / 0.008424 / 0.016848|0.1073 / 0.5365 / 1.0730|7|0.02525 / 0.02725 / 0.04238|
|static/zero|F|0.000041 / 0.000204 / 0.000408|0.0022 / 0.0109 / 0.0219|3|0.04997 / 0.05007 / 0.00118|
|static/zero|constant|0.000803 / 0.004015 / 0.008030|0.0090 / 0.0450 / 0.0900|0|0.00685 / 0.00714 / 0.04958|
|static/low|B|0.000043 / 0.000213 / 0.000426|0.0019 / 0.0097 / 0.0193|2|0.05001 / 0.04989 / 0.00129|
|static/low|C|0.000803 / 0.004016 / 0.008031|0.0090 / 0.0449 / 0.0898|7|0.00685 / 0.00714 / 0.04958|
|static/low|D|0.000871 / 0.004355 / 0.008710|0.0704 / 0.3518 / 0.7036|7|0.04118 / 0.04519 / 0.02964|
|static/low|E|0.001685 / 0.008424 / 0.016847|0.1072 / 0.5361 / 1.0722|7|0.02525 / 0.02725 / 0.04238|
|static/low|F|0.000041 / 0.000204 / 0.000407|0.0022 / 0.0109 / 0.0218|3|0.04997 / 0.05007 / 0.00118|
|static/low|constant|0.000803 / 0.004016 / 0.008032|0.0090 / 0.0449 / 0.0898|0|0.00685 / 0.00714 / 0.04958|
|static/drive|B|0.000041 / 0.000203 / 0.000405|0.0017 / 0.0083 / 0.0167|2|0.05001 / 0.04989 / 0.00129|
|static/drive|C|0.000795 / 0.003975 / 0.007951|0.0070 / 0.0348 / 0.0697|7|0.00845 / 0.00874 / 0.04930|
|static/drive|D|0.000837 / 0.004184 / 0.008368|0.0581 / 0.2904 / 0.5809|7|0.04134 / 0.04504 / 0.02917|
|static/drive|E|0.001592 / 0.007960 / 0.015920|0.0895 / 0.4474 / 0.8949|7|0.02623 / 0.02829 / 0.04169|
|static/drive|F|0.000039 / 0.000194 / 0.000388|0.0018 / 0.0092 / 0.0185|4|0.04997 / 0.05007 / 0.00117|
|static/drive|constant|0.000795 / 0.003976 / 0.007951|0.0070 / 0.0348 / 0.0697|0|0.00845 / 0.00874 / 0.04930|
|moving/zero|B|0.000066 / 0.000329 / 0.000658|0.0029 / 0.0147 / 0.0294|3|0.05014 / 0.04933 / 0.00205|
|moving/zero|C|0.000778 / 0.003889 / 0.007778|0.0098 / 0.0488 / 0.0975|7|0.00531 / 0.00539 / 0.04971|
|moving/zero|D|0.001947 / 0.009735 / 0.019471|0.1321 / 0.6605 / 1.3210|7|0.03226 / 0.03301 / 0.03783|
|moving/zero|E|0.002359 / 0.011796 / 0.023592|0.1472 / 0.7358 / 1.4716|7|0.02198 / 0.02281 / 0.04539|
|moving/zero|F|0.000044 / 0.000219 / 0.000438|0.0019 / 0.0096 / 0.0193|4|0.05004 / 0.04984 / 0.00113|
|moving/zero|constant|0.000778 / 0.003889 / 0.007778|0.0098 / 0.0488 / 0.0976|0|0.00531 / 0.00539 / 0.04971|
|moving/low|B|0.000066 / 0.000329 / 0.000658|0.0029 / 0.0147 / 0.0293|3|0.05014 / 0.04933 / 0.00205|
|moving/low|C|0.000778 / 0.003890 / 0.007779|0.0097 / 0.0487 / 0.0974|7|0.00531 / 0.00540 / 0.04971|
|moving/low|D|0.001947 / 0.009735 / 0.019469|0.1320 / 0.6601 / 1.3202|7|0.03226 / 0.03302 / 0.03783|
|moving/low|E|0.002359 / 0.011794 / 0.023588|0.1470 / 0.7352 / 1.4705|7|0.02199 / 0.02282 / 0.04539|
|moving/low|F|0.000044 / 0.000219 / 0.000438|0.0019 / 0.0096 / 0.0193|4|0.05004 / 0.04984 / 0.00113|
|moving/low|constant|0.000778 / 0.003890 / 0.007779|0.0097 / 0.0487 / 0.0975|0|0.00531 / 0.00540 / 0.04971|
|moving/drive|B|0.000061 / 0.000306 / 0.000612|0.0025 / 0.0126 / 0.0251|3|0.05014 / 0.04933 / 0.00205|
|moving/drive|C|0.000771 / 0.003857 / 0.007714|0.0077 / 0.0386 / 0.0772|7|0.00641 / 0.00648 / 0.04956|
|moving/drive|D|0.001839 / 0.009194 / 0.018389|0.1104 / 0.5520 / 1.1041|7|0.03308 / 0.03391 / 0.03704|
|moving/drive|E|0.002203 / 0.011013 / 0.022026|0.1227 / 0.6136 / 1.2272|7|0.02383 / 0.02480 / 0.04430|
|moving/drive|F|0.000042 / 0.000210 / 0.000419|0.0017 / 0.0085 / 0.0169|4|0.05004 / 0.04984 / 0.00114|
|moving/drive|constant|0.000771 / 0.003857 / 0.007714|0.0077 / 0.0386 / 0.0772|0|0.00641 / 0.00648 / 0.04956|

The main contrast is D vs F. On quiet clouds at identity and 0.05 px, the same displacement vectors produce 0.004355° vs 0.000204° RMS depending on where they land. On moving clouds at identity the corresponding errors are 0.009735° vs 0.000219°. Geometry and sampling matter. Changing the true motion from identity to drive on moving clouds changes D from 0.009735° to 0.009194°. The response is not specific to quiet scenes. The 0.05 px affine quiet identity sum is 0.067385°, comparable in scale to the actual 0.053911°; its alternating sign was deliberately injected. Fixed-sign uniform shifts give similar error magnitude to alternating uniform shifts with zero rather than seven oppositions. PnP did not independently generate a parity law.

The quiet uniform case predicts withheld perturbed pixels to 0.00714 px while missing their clean positions by 0.04958 px. Independent noise has 0.04989 px measured and 0.00129 px clean held-out RMSE. A shared systematic displacement can be absorbed into a plausible pose. Lower measured prediction error need not mean better truth recovery.

## Image evidence

All 18 left PNG hashes verified. Uninitialized pyramidal LK ran from original rows in both directions as specified. No flow-derived pose. Phase measurements came from the saved Phase 5A checks. The following are descriptive counts or medians of pair statistics. Feature and LK statistics below use their jointly accepted rows except duplicate, tiny and exact counts which use full data.

|Measurement|Quiet|Moving|
|---|---:|---:|
|LK accepted / original|50,953 / 51,016|12,282 / 28,501|
|Median round-trip px|0.00090|0.06865|
|Exact unchanged / displacement <0.01 px|0 / 685|0 / 1|
|Extra rows at identical source / target coordinates|4,782 / 6,780|2,211 / 4,731|
|Extra rows at rounded source / target coordinates|14,996 / 15,955|7,362 / 8,406|
|Fraction within 0.05 px of integer, source x/y %|10.12 / 10.55|9.98 / 10.31|
|Same, target x/y %|10.17 / 10.43|9.96 / 10.76|
|Median displacement feature / LK px|0.15694 / 0.09289|28.039 / 28.078|
|Median feature−LK vector norm px|0.11319|0.54527|
|Lower / upper texture half feature−LK norm px|0.11411 / 0.11279|0.58103 / 0.50767|
|Lower / upper texture half LK magnitude px|0.12329 / 0.07161|29.20 / 27.14|
|Feature / LK pair-median direction oppositions|3 / 3 of 7|0 / 0 of 7|
|Whole-image phase oppositions|5/7|2/7|
|Unique shared middle-frame feature chains|29,414|8,539|
|Chains with two accepted LK tracks|29,353|3,251|
|Opposing feature / LK chain counts on these|20,154 / 20,128|75 / 76|
|Feature−LK chain opposition count|20,314|1,149|

The marginal fractional distributions show no strong integer pile-up (10% expected under uniform fractions). Full histograms are saved. Coordinate multiplicity is not proof of independent support. A common intermediate image contributes with opposite signs in adjacent differences; even independent per-image localization errors can yield opposing consecutive displacement vectors. The ~69% quiet local reversals alone do not identify a cause. Componentwise median feature−LK disagreement vectors oppose on 6/7 quiet transitions, but these small differences have no known true direction. Whole-image phase responses are 0.993–0.998 quiet and only 0.069–0.109 moving. The latter is weak evidence for a global translation. LK retains only 43.1% moving, so its statistics are selected and vulnerable to large-motion failures.

### Spatial organization

Centered nearest-neighbour vector cosine after keeping one row per rounded source pixel. Entries give median score / permuted control. A descriptive spatial association is not necessarily error.

|Field|Quiet|Moving|
|---|---:|---:|
|Measured feature displacement|0.234 / −0.005|0.998 / 0.008|
|LK displacement|0.916 / −0.001|0.982 / 0.015|
|Feature minus LK|0.152 / −0.003|0.925 / 0.006|
|Post-fit measured minus predicted|0.145 / −0.004|0.092 / −0.008|

For 13→14, row-major cells 9 and 13 have mean horizontal feature motion +0.121 and −0.206 px. LK independently measured +0.140 and −0.221 px there (1,047 and 615 accepted). Fitted residuals were +0.149 and −0.090 px. This demonstrates spatially varying image displacement even on quiet frames. It does not identify the synthetic sinusoid or affine field as an actual bias. Optical flow and features use the same recorded imagery. Strong moving spatial association also includes perspective, parallax and potentially coherent tracking failures. Cell counts accompany signed means because low-support cells can dominate ranges. Post-fit residuals include source geometry and pose selection and cannot be treated as independent noise.

Across eight pairs per window, Pearson correlations between estimated translation norm and median feature–LK disagreement were +0.65 quiet and +0.84 moving. Correlations with median LK magnitude were +0.28 and +0.18. These small samples, covarying motion, shared measurements and varying LK support cannot establish translation causality. The true-motion intervention on fixed clouds is a stronger sensitivity control.

## Decision and boundary

B. The mechanism is plausible at realistic pixel scales and measured image variation is spatially coherent. No independent measurement identifies the true camera-induced field, a specific erroneous residual, or a frame-parity bias. The exact tests concern constructed motion only. Do not attribute a fraction of actual angular error to synthetic fields or infer a common SPICE cause. Physical camera/body mounting and render timing remain unresolved. Conditional scalar body angles do not supply camera heading, full RPE or ATE.

**End local perturbation work.** Retain frozen VO and proceed next to a separately approved KITTI odometry stereo benchmark with known left-camera pose convention and fixed calibration. No download or benchmark here.

## Reproduction

From the repo in the existing moon_slam environment use a new directory for each replay. Original output $v\lusnar_temporal_phase4.

```powershell
$v = 'C:\Users\ihita\.codex\visualizations\2026\10\26\01a17a40-6737-72e1-8280-1a7ebd0d08c1'
$o = "$v\lusnar_temporal_new"
python -m tools.lusnar_temporal_pixels $v $o
python -m tools.lusnar_temporal_images $v E:\LuSNAR\Moon_1 $o
python -m tools.plot_lusnar_temporal $o
python -m unittest discover -s tests -v
```

baseline.json stores full replay indices. exact.csv and perturbations.csv give per-pair matrices, rotation vectors, SO(3) and metric translation errors, original and training-only consensus counts, final target grids, all-row and withheld residuals and times. conditions.csv gives 126 summaries. observations/ contains per-row ID, pixel, vector, validity and texture arrays, measurements.csv, regions.csv, chains.csv and matched_real.csv. summary.png shows response and recorded horizontal motion. tests.log records 184 discovered, 164 passed and 20 GTSAM-dependent skipped in 12.252 s, including six new checks on motion direction, fields, split leakage, ID chains, spatial scoring and identity flow.
