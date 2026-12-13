# Moon_1 | Frozen VO and rendered depth validation

Base 7a60deb, branch codex/lusnar-depth-validation. [Protocol and follow-up](LUSNAR_DEPTH_PLAN.md). The measurements support metric scale and useful short-range stereo depth on observed features. Low-motion rotation noise is repeatable across environments. An offline matched experiment shows a substantial dependence of 3D–3D rotation on the depth source, but cannot assign production PnP error to depth alone.

## Contract and scope

* **Direct diagnostics** include coverage, optical pose increments, path and endpoint, temporal closure, reprojections and disparity. None requires a body transform. Depth accuracy here means agreement with the supplied rendered Z on the stated pixel population, conditional on image registration. It is not scene-wide accuracy.
* **Conditional** comparisons use the [author's body-to-world convention](https://github.com/zqyu9/LuSNAR-dataset/issues/1). The original gt.txt header declares w,x,y,z. Norm errors were below 1e-5. Nearest unique integer labels were consecutive with absolute offsets ≤108 ns near stationary and ≤124 ns moving. Same index and near-identical header times do not prove render/physics synchronization. Relative angle is invariant under rigid conjugation. The signed scalar diagnostic subtracts body rotation magnitude from VO magnitude. It does not test axes.
* **Blocked** are same-origin translation errors, full rotational RPE, physical ATE and heading. A lever arm affects translation during rotation. Published and configuration mounts disagree as recorded in [Phase 3C](PHASE3C_REPORT.md). No extrinsic, scale or time alignment was fitted.
* Capture calibration in [capture_frontend.py](tools/capture_frontend.py) has optical axes right/down/forward, 1024², f=610.17784 px, principal point (512,512), left centre zero and right centre (310,0,0) mm. The [official repository](https://github.com/zqyu9/LuSNAR-dataset) supports a 310 mm baseline. The [author's depth clarification](https://github.com/zqyu9/LuSNAR-dataset/issues/4) specifies AirSim DepthPlanar in metres and f≈610.2 px. Thus d=fB/Z, not fB/range. CAHV clouds are divided by 1000 once. VO uses ^CᵢT_Cᵢ₊₁ and right multiplication. Recomposition matched every archived pose within numerical tolerance.

## Frozen baseline and all attempts

Reuse cross_dataset_rotation_20261207/lusnar_controls_412/captures, Python 3.10.18, OpenCV 4.12.0, NumPy 2.2.6, SciPy 1.15.3, seed 42, one OpenCV thread, existing four-image feature cache, manual triangulation, no graph, BA, IMU or mapping. All recorded production source hashes, capture JSON/NPZ files and input stereo PNGs checked against saved provenance. GT angles and VO increments were independently recalculated and checked against the earlier scalar table. Original processing times include capture instrumentation and cache reuse. No extraction or estimator execution was repeated.

All 16 attempts succeeded with PnP+RANSAC. Zero rejections, one connected segment per window, no join between them. Sorted image indices refer to timestamp filenames. Z-fit denotes the offline PFM and temporal measurement diagnostic. Values are degrees, translation norms in metres, source triangulations and archived frontend seconds. CSV includes exact nanosecond labels, signed rotation vectors, translations and poses.

|Pair|VO °|Body °|Δ °|VO m|Z-fit °|Z-fit m|Tri|s|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|13→14|0.009495|0.000217|0.009278|0.000477|0.000806|0.000104|10030|14.67|
|14→15|0.014217|0.000667|0.013550|0.000859|0.002688|0.000061|10193|9.73|
|15→16|0.003561|0.000494|0.003067|0.000692|0.000532|0.000341|10144|9.74|
|16→17|0.005854|0.000253|0.005601|0.000837|0.001084|0.000542|10219|9.21|
|17→18|0.002957|0.000547|0.002411|0.000312|0.000130|0.000177|10270|9.19|
|18→19|0.005933|0.000000|0.005933|0.000791|0.000549|0.000372|10115|9.21|
|19→20|0.007718|0.000888|0.006829|0.000462|0.000112|0.000050|10185|9.20|
|20→21|0.004177|0.000000|0.004177|0.000401|0.000681|0.000197|10205|9.29|
|797→798|2.086999|2.148618|-0.061619|0.248640|2.090706|0.248044|9893|13.72|
|798→799|1.715312|1.672523|0.042789|0.278674|1.721419|0.278052|10199|9.39|
|799→800|0.038872|0.055641|-0.016769|0.280417|0.007885|0.281941|10473|9.34|
|800→801|0.048041|0.002075|0.045965|0.259516|0.051109|0.258689|10586|9.00|
|801→802|0.053062|0.002516|0.050546|0.230588|0.056659|0.230368|10541|8.80|
|802→803|0.135849|0.070907|0.064941|0.233177|0.128760|0.232633|10501|8.76|
|803→804|1.639730|1.691180|-0.051450|0.259144|1.636075|0.259919|10268|8.90|
|804→805|1.721682|1.661630|0.060053|0.290669|1.718078|0.290013|10636|9.01|

|Statistic|13–21|797–805|
|---|---:|---:|
|VO path / displacement m|0.004832 / 0.001668|2.080824 / 2.072879|
|Z-fit path / displacement m|0.001844 / 0.000184|2.079662 / 2.071919|
|VO angular sum / composed net °|0.053911 / 0.015521|7.439547 / 7.323239|
|Body sum / net °|0.003066 / 0.000819|7.305091 / 7.296321|
|Z-fit sum / net °|0.006582 / 0.003667|7.410692 / 7.297234|
|VO scalar MAE / RMSE °|0.006356 / 0.007207|0.049266 / 0.051293|
|Z-fit scalar MAE / RMSE °|0.000738 / 0.000913|0.053393 / 0.053539|
|Opposing adjacent VO / Z-fit vectors of 7|6 / 3|2 / 2|
|Frontend total s|80.233|76.912|

Opposition uses negative dot products of rotation vectors transported into each segment's initial basis. Saved control total elapsed 162.82 s, peak worker 580.4 MiB. The moving path lengths differ by 1.16 mm, a consistency check on related measurements. Z-fit actually worsens moving scalar RMSE despite close net angle. At 800→801 and 801→802 both methods exceed body angle by around 0.05°. A depth substitution alone does not remove this pattern.

## PFM and registration checks

The four local streams image0/color, image1/color, image0/depth and image0/label each have 1,094 entries. There is no right PFM. All 18 selected PFMs have matching labels and filenames, Pf, 1024×1024, scale −1, native row order, little-endian float32. Among 18,874,368 pixels, 4,292,848 were sky palette index 4 (RGB 34/201/248). The same set was ≥65504. No nonfinite or nonpositive pixels occurred. Retained 14,581,520. This empirically validates this mask on these images only. Nearest pixel sampling preserves edges without blending but is sensitive to localization and occlusions.

|Registration evidence|Near stationary|Moving|
|---|---:|---:|
|Common stereo observations|56,321|64,718|
|Median disparity residual px, native left / radial / flipped / right-indexed|0.280 / 2.723 / 51.224 / 0.297|0.31518 / 4.833 / 49.257 / 0.31428|
|Image-only left warp mean absolute grayscale discrepancy, axial / radial / no shift|6.06 / 32.45 / 47.71|5.47 / 28.68 / 44.19|
|Symmetric photometric side check, left / right|5.79 / 6.29|5.27 / 5.39|
|High horizontal gradient subset, left / right|5.02 / 5.67|5.27 / 5.39|

**Original gate passed near stationary and failed moving.** Right-indexed median was better by 0.00090 px moving. A subsequent exploratory check used common interior coordinates and compared L(x) with R(x−d) against R(x) with L(x+d), on a stride-4 grid independent of feature matching. Left is favoured but only narrowly moving. The location under image0, documentation, sky mask and direct warp support using left axial depth conditionally. They do not prove pixel-perfect registration, unique camera side on smooth terrain or identical render times. These results retain the failed check explicitly.

## Stereo support and errors

Source stereo observations counted once per attempted pair. Repeated ASIFT detections are observations, not independent landmarks. Failure fractions start at saved stereo matches, excluding earlier detection/matching failures. The PFM comparison includes finite positive reconstructions even if the fitted reprojection falls just outside frame.

|Population or metric|Near stationary|Moving|
|---|---:|---:|
|Stereo matched → triangulated|81,501 → 81,361|83,397 → 83,097|
|Not reconstructed|140 (0.172%)|300 (0.360%)|
|Positive depth and finite left/right projection|81,361|83,097|
|Both reprojections in image|81,359|83,091|
|PFM comparable / unavailable after triangulation|80,740 / 621|82,604 / 493|
|Left residual median / p95 px on comparable|0.0955 / 0.5092|0.0781 / 0.4148|
|Right residual median / p95 px|0.0956 / 0.5088|0.0782 / 0.4151|
|Absolute Z median / mean / p95 m|0.01164 / 1.693 / 3.298|0.01202 / 1.164 / 1.100|
|Signed Z median m (stereo minus PFM)|+0.00165|+0.00196|
|Absolute relative Z median / mean / p95 %|0.460 / 2.428 / 8.664|0.475 / 1.908 / 5.445|
|Median disparity px / nonpositive count|74.78 / 0|71.79 / 0|
|Median implied baseline Z·d/f m|0.309739|0.309710|

Relative error is |Zstereo−Zpfm|/Zpfm, dimensionless. The implied baseline is a check, never used to recalibrate. Large tails explain the gap between median and mean.

|PFM Z m|Window|N|Median abs m|p95 abs m|Median relative %|Median sensitivity m/px|
|---|---|---:|---:|---:|---:|---:|
|<5|Near|62479|0.00786|0.0623|0.357|0.026|
|<5|Moving|71558|0.00983|0.0655|0.414|0.031|
|5–10|Near|8596|0.0529|0.300|0.862|0.183|
|5–10|Moving|5882|0.0666|0.449|1.060|0.196|
|10–20|Near|1613|0.295|1.990|2.332|0.912|
|10–20|Moving|890|0.454|5.480|3.199|1.161|
|≥20|Near|8052|3.240|79.225|7.300|10.352|
|≥20|Moving|4274|9.104|91.402|11.431|51.815|

Sensitivity is the magnitude of the local derivative Z²/(fB), not a calibrated standard deviation. Upper third left/centre/right median relative errors were 7.24/7.67/6.38% near stationary and 10.48/12.08/10.24% moving. Middle row values were 0.74/0.56/0.58% and 0.76/0.57/0.49%. Lower row values were 0.34/0.31/0.27% and 0.41/0.34/0.33%. Region and distance are confounded. All nine cell counts, absolute and relative tails, disparity and reprojection statistics are in results.json. Low residuals constrain stereo ray consistency but do not protect distant depth from disparity error.

## Low-motion uncertainty and controlled comparisons

Backproject raw left temporal observations before the rigid filter using nearest PFM Z on continuous bearings. Keep one observation per rounded source and target pixel in capture order. The [protocol](LUSNAR_DEPTH_PLAN.md) specifies robust proper SVD, no scale. This depth-supported **visual diagnostic is not simulator GT**. It does not consume VO, stereo Z or GT in the PFM fit. Shared temporal matching and earlier stereo selection prevent full independence. Across both windows all fits and checkerboard splits succeeded.

|Diagnostic|Near stationary|Moving|
|---|---:|---:|
|One-to-one observations across pairs|34,810|19,074|
|Median pair fit residual m|0.000796|0.003720|
|Median checkerboard half-fit disagreement °|0.000764|0.006539|
|Median VO vs Z-fit relative rotation discrepancy °|0.005273|0.013328|
|Median translation-vector discrepancy m|0.000456|0.000851|

Exploratory matched-support ablation after the initial analysis, with exactly the same temporal pixels, proper rigid solver and robust rule. Weights are re-estimated in each fit. Summed angles in degrees:

|3D input|Near stationary|Moving|
|---|---:|---:|
|Archived stereo XYZ|0.118445|7.598468|
|Measured left bearings with stereo Z|0.128849|7.608997|
|Same bearings with PFM Z|0.006582|7.410692|

PFM reduced fitted angle on all eight quiet pairs relative to both stereo fits. Median pair residual decreased from 7.72 mm with stereo XYZ to 0.80 mm. Replacing bearings alone did not reproduce this. The diagnostic shows sensitivity to stereo depth and associated robust weights **in 3D–3D alignment**. It cannot tell how much of the production 3D–2D PnP noise would vanish.

The 4.12 baseline's near-stationary pair magnitude ranges 0.00296–0.01422°, median 0.00589°, RMS 0.00758°. Historical OpenCV 5 on the same images accumulated 0.056165°, net 0.016974°, also 6/7 opposing. Moving accumulated 7.429094°, net 7.316694°. This is repeatability across two implementations of the runtime on the same recordings, not independent sequence validation or an identified Gaussian noise floor.

[Phase 5A](PHASE5A_REPORT.md) separately measured identical-image responses 0.002523°/0.216 mm and 0.002529°/0.062 mm at 13 and 797. Exact temporal identities coexisted with left reprojection inconsistencies in midpoint stereo. The historical gap-8 direct vs composed differences were 0.018041°/1.794 mm and 0.066779°/5.855 mm. Endpoint forward/reverse closures were 0.001439°/0.281 mm and 0.055443°/19.703 mm. Different support can affect those comparisons. No direct-gap captures from 4.12 were substituted or generated. No fixed fraction of the measured noise is attributed to one mechanism. Timing, shared localization, depth discontinuities and motion-dependent sampling remain plausible. No inference from SPICE is needed.

## Independent benchmark feasibility

The [official KITTI odometry page](https://www.cvlibs.net/datasets/kitti/eval_odometry.php) lists 22 sequences, public poses on 00–10 and hidden reference on 11–21. It lists 22 GB grayscale stereo (whole archive, not an 00–10 size guarantee), 1 MB calibration, 4 MB poses and 1 MB devkit. Allow approximately 50–60 GB free as a planning estimate for archives, PNG extraction and logs. No download was performed. No colour or LiDAR archive is needed.

Per the [odometry devkit README mirror](https://github.com/yfcube/kitti-devkit-odom/blob/master/readme.txt), load indexed rectified image_0 and image_1 and times.txt, pairing exactly by sequence and index. Read each calib.txt P0/P1, recover K and centres −M⁻¹p4, verify rectification, sign and the projection of independent metric points, convert centres to mm once. Never reuse Moon_1 parameters. Pose rows are row-major 3×4 left-camera-to-initial-left matrices, directly compatible with the stored pose direction after validation. Verify row zero, counts, projection and timestamps against the downloaded devkit before execution.

After separate approval, preselect sequence 00 frames 0–20 for decoding and resource checks. Use 00–07 for diagnostics, freeze 08–10 as held-out, then report all 11 separately. Keep the exact frozen controls. Reproduce the devkit translation percent and rotation degrees/metre on 100 through 800 m segments at 100 m increments. Report attempted and complete segments, failures and gaps. No scale fitting or crossing breaks. Add first-frame referenced position RMSE, endpoint drift and fixed-lag RPE as supplementary metrics. Isolate any rigidly aligned ATE. KITTI cautions against short-segment reference accuracy. Road scenes can test trajectory conventions and estimator generality, not lunar realism.

## Reproduction

Use activated moon_slam in the repo. Use a fresh output name. Original results under $v\lusnar_depth_20261213. The main replay produced byte-identical pairs.csv, results.json, masks.csv and provenance.json. Tests ran in 11.330 s, 151 passed and 20 GTSAM-dependent skipped of 171, no failures. Seven new tests check masks, native indexing, projection, association, robust truth recovery, degeneracy and composition.

```powershell
$v = 'C:\Users\ihita\.codex\visualizations\2026\10\26\01a17a40-6737-72e1-8280-1a7ebd0d08c1'
$d = 'E:\LuSNAR\Moon_1'
$prior = "$v\cross_dataset_rotation_20261207"
$out = "$v\lusnar_depth_new"
python -m tools.lusnar_depth_validation --dataset $d --prior $prior --output $out
python -m tools.lusnar_depth_matched $d "$prior\lusnar_controls_412\captures" $out
python -m tools.plot_lusnar_depth $out
python -m unittest discover -s tests -v
```

Keep the archived OpenCV 4.12 pure VO as baseline. The most discriminating next LuSNAR experiment is an offline fixed-inlier PnP replay comparing stereo XYZ, measured rays with stereo Z and measured rays with PFM Z on the same pixels. Keep the production solver and held-out data untouched. This directly addresses transfer of the observed 3D–3D sensitivity to production pose estimation.
