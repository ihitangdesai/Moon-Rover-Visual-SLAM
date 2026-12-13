# KITTI Odometry | Sequence 00 execution and camera reference check

## Data and integrity

Frozen estimator ecdc6f3, adapter and runner 6d236c1a28b6113370466f00bf5ba6df55009e57 on codex/kitti-odometry-benchmark. No changes to visual_slam, earlier adapters or datasets. Four authenticated user-browser downloads from the [KITTI odometry page](https://www.cvlibs.net/datasets/kitti/eval_odometry.php), no credentials accessed and no new downloads. Source attribution follows the user's acquisition and matching devkit layout. Local SHA256 digests below establish file identity for replay. No independently supplied publisher checksum was available for comparison.

Root `E:\KITTI-Odometry`. ZIPs retained in archives. Free space before extraction 1,029,556,142,080 bytes. ZIPs total 23,168,451,157 bytes. Expanded payload 23,152,074,632 bytes, excluding filesystem overhead and manifests. All member paths were checked before extraction using archive-specific allowlists, no absolute or traversal paths, symlinks, duplicates or encrypted files. A fresh destination and exclusive writes protected prior results. ZIP reads checked CRCs and sizes. Member lists include individual SHA256 values. Grayscale PNG signatures, dimensions and bit depths checked throughout. Full pixel decoding and post-write hash checks were restricted to the 42 smoke inputs.

|ZIP|Bytes|Local SHA256|
|---|---:|---|
|data_odometry_gray.zip|23166524501|94963792b9c48e37191583ba44608304713ae018a38735133f1435665f3ada12|
|data_odometry_calib.zip|600238|fa45d2bbff828776e6df689b161415fb7cd719345454b6d3567c2ff81fa4d075|
|data_odometry_poses.zip|1309620|a969190799bb3fc4a15f5f0675b1ee6b7067292599b3269bdafc1e5ba883b9e1|
|devkit_odometry.zip|16798|c4703456de60cdeaaec672381fbe169155ba4c2fcded102335b42cb07ff76758|

Inside verified, each ZIP has its own extraction tree named after its stem. The gray and calibration archives both have dataset/sequences/NN/{calib,times}.txt. All times.txt files agree byte-for-byte, and P0–P3 rows match. The separate calib files include an additional Tr row, unnecessary here. Two image folders per gray sequence, image_0 and image_1. Reference files under data_odometry_poses/dataset/poses/NN.txt. See manifest.json, *.zip.csv and preflight.json for all original filenames, hashes, frame counts, dimensions, time spans and projection matrices.

All 22 sequences have complete zero-based six-digit left/right IDs matching strictly increasing times in seconds. 87,104 single-channel 8-bit PNGs, 43,552 stereo frames. All 23,201 public reference rows in 00–10 map one-to-one to frame IDs. No trajectory estimation was run on any sequence except 00 indices 0–20.

## Camera and evaluation contract

The extracted devkit_odometry/devkit/readme.txt specifies synchronized rectified left/right PNGs and cameras P0/P1 (lines 23–27 and 83–93). Pose row i is row-major 3×4, left camera i into initial left camera 0 (lines 95–105). Pixel axes increase right/down. Optical x right, y down, z forward. Camera translations in metres. The 00 reference begins at identity within rounding. Forward early motion has positive z. Decimal precision noise is checked before projecting reference rotations onto SO(3) via SVD. No transformation or scale is estimated from the VO trajectory.

Sequence 00 has 4,541 stereo frames and pose rows, 1241×376 px. P0 = K[I|0], P1 = K[I|−C1]. K rows are (718.856,0,607.1928), (0,718.856,185.2157), (0,0,1). P1 last column is (−386.1448,0,0)ᵀ. Compute C = −M⁻¹p4 for P=[M|p4]. The right centre is +0.537165718864 m along x. For CAHV, convert centres to mm once and use K rows 3,1,2 for A,H,V. Reject incompatible matrix pairs. No undistortion, rectification, resizing or GT is used by the streaming reader. Each frame is decoded once per pass and fed to the four-image interface in left/right temporal order.

Independent projection and manual triangulation of 50 known points per calibration on all 22 sequences gave worst differences 2.28×10⁻¹³ px and 5.26×10⁻¹³ m. These are numerical consistency checks. They do not measure actual outdoor depth accuracy. Focal lengths vary by sequence (718.856, 721.5377 or 707.0912 px). The existing adaptive configuration selects its 500–1000 mm branch for this rig. effective_parameters.json records that unmodified branch.

The solver uses manual stereo, original ASIFT and pose selection, seed 42, one OpenCV thread. No descriptor cache, GT, map, graph, BA or loop closure. Limits 600 s, 2 GiB combined working set and 1 GiB artifacts. The parent monitors the worker at roughly 250 ms intervals. The smoke runner stops on a rejected pair. Offline evaluation keys every attempted pair by both IDs and integer timestamps converted from decimal seconds. It checks right composition T[j]=T[i]D[i,j], requires valid rigid increments and resets evaluation only at an explicit segment start. Missing attempts are errors, rejected pairs receive no numeric increment or error and RPE never spans a break.

For each step the reference increment is G=inv(GT[i]) GT[j]. RPE is the translation norm and full rotation angle of inv(D) G as in the local devkit C++ relative error direction. Position RMSE is the 3D Euclidean camera-centre error after initial-pose anchoring only, including the initial frame. Endpoint orientation uses the relative rotation at the last frame. No fitted rigid transform or similarity alignment. The separate review computes RPE again using camera-coordinate differences and an atan2 rotation formula. The [official protocol](https://www.cvlibs.net/datasets/kitti/eval_odometry.php) evaluates 100–800 m subsequences and warns about short-reference errors. The short run below is an execution test with preliminary diagnostics.

## Observed results

One connected trajectory over 2.073666 s. All 20 attempted pairs succeeded with PnP+RANSAC. No tracking rejection, restart or missing timestamp. No benchmark beyond this scope.

|Measure|Result|
|---|---:|
|Path, VO / reference|16.095970 / 17.305396 m|
|Displacement, VO / reference|16.092789 / 17.305341 m|
|Position RMSE, 21 poses|1.020007 m|
|Endpoint position error|1.267044 m|
|Endpoint orientation error|1.458110°|
|One-step translation RPE RMSE|0.089072 m|
|One-step SO(3) RPE RMSE|0.149203°|

VO travelled 6.99% less than the reference. Every VO step was shorter. The first ten steps totalled 7.5000 versus 8.6004 m, the last ten 8.5960 versus 8.7050 m. The discrepancy is concentrated early. The short, nearly straight sample cannot establish a fixed scale error, a sensor timing cause or performance on turns. The reference step lengths and angles are especially uniform early on. Treat subsecond differences with caution. No correction applied. These numbers are neither a leaderboard result nor evidence of lunar accuracy.

Features per image ranged from 13,152 to 15,107. Stereo matches ranged from 3,846 to 4,820, temporal matches from 4,933 to 5,855. The table shows 3D correspondence support before final estimator inlier selection. Counts can include multiple observations of the same physical point. Across the 20 source images, all 86,095 retained triangulations had positive depth. Median of source-frame median depths 20.04 m. Median of per-frame median reprojection norms 0.1985 px left and 0.1985 px right. Corresponding median of 95th percentiles 1.351 px on both sides. Maximum residuals approached 20 px. Positive depths and small typical residuals alone do not guarantee accurate motion.

|Pair|Support|VO m|Ref m|VO °|Ref °|RPE m|RPE °|Wall s|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|0→1|803|0.6753|0.8604|0.2755|0.1390|0.1907|0.1932|6.6410|
|1→2|837|0.6954|0.8593|0.2715|0.1388|0.1679|0.1363|6.3969|
|2→3|924|0.7141|0.8604|0.2487|0.1389|0.1512|0.1160|6.7083|
|3→4|941|0.7296|0.8594|0.3028|0.1388|0.1347|0.1788|6.5675|
|4→5|871|0.7459|0.8604|0.2665|0.1389|0.1197|0.1705|6.7323|
|5→6|1033|0.7607|0.8594|0.3078|0.1387|0.1039|0.1778|6.9099|
|6→7|1020|0.7748|0.8605|0.3390|0.1389|0.0902|0.2215|6.6972|
|7→8|971|0.7870|0.8594|0.2690|0.1387|0.0784|0.2014|6.9789|
|8→9|1018|0.8005|0.8603|0.2975|0.1388|0.0676|0.2571|6.7066|
|9→10|1065|0.8167|0.8606|0.2593|0.1388|0.0514|0.2417|6.6964|
|10→11|1345|0.8259|0.8591|0.2021|0.1385|0.0409|0.0902|6.7509|
|11→12|1317|0.8331|0.8604|0.1512|0.1387|0.0386|0.0640|6.6060|
|12→13|1099|0.8425|0.8604|0.2136|0.1387|0.0381|0.1952|6.6387|
|13→14|1113|0.8454|0.8596|0.1327|0.1431|0.0259|0.1160|6.4433|
|14→15|1080|0.8541|0.8559|0.1191|0.1365|0.0190|0.0379|6.4421|
|15→16|1254|0.8620|0.8637|0.2249|0.2291|0.0138|0.0265|6.1747|
|16→17|1305|0.8687|0.8707|0.1725|0.1855|0.0126|0.0210|6.6814|
|17→18|1329|0.8758|0.8816|0.2797|0.2665|0.0145|0.0417|6.6277|
|18→19|1296|0.8912|0.8919|0.0868|0.1037|0.0094|0.0244|7.1579|
|19→20|1177|0.8972|0.9017|0.1233|0.1343|0.0142|0.0183|6.5507|

## Reproduction and scope

Python 3.10.18, OpenCV 4.12.0, NumPy 2.2.6 in moon_slam. 134.827 s supervised elapsed time, peak combined working set 571,092,992 bytes (544.64 MiB), 1,795,732 bytes of run artifacts at worker completion. Instrumented feature extraction 91.06 s, stereo matching 12.46 s, triangulation 16.34 s, temporal matching 6.14 s and finding 3D correspondences 3.44 s. These stage totals exclude other processing and startup. See tests_00_final.log at the dataset root. The suite ran 200 tests in 13.840 s, 180 passed including 16 KITTI tests, 20 skipped for unavailable GTSAM, zero failures or errors.

Files added in the source checkpoint are tools/kitti_extract.py (integrity and extraction), tools/kitti_dataset.py (stream and CAHV), tools/kitti_preflight.py (inventory and geometry), tools/run_kitti_smoke.py (bounded VO), tools/kitti_evaluate.py (offline reference), tools/kitti_review.py (independent check and plot), tests/test_kitti_odometry.py (regressions).

Results under `E:\KITTI-Odometry\experiments\seq00_000000_000020_v1`. See provenance.json for exact image and code hashes, effective_parameters.json, execution.log, resources.json, pair_NN.json and results.json for original diagnostics, pose_records.json for camera poses, accuracy.csv for timings and full vectors, accuracy.json for trajectory comparison, smoke.png for the plot and sequence04_plan.json for reference-only scope.

Run from the repository root in activated moon_slam. Use the first two commands only on a fresh copy of the archives without existing verified outputs. Use a new output path for any separately approved reproduction.

```powershell
python -m tools.kitti_extract E:\KITTI-Odometry
python -m tools.kitti_preflight E:\KITTI-Odometry\verified
python -m unittest discover -s tests -v
$root = 'E:\KITTI-Odometry\verified'
$out = 'E:\KITTI-Odometry\experiments\seq00_000000_000020_v1'
python -m tools.run_kitti_smoke $root $out
python -m tools.kitti_evaluate $root $out
python -m tools.kitti_review $root $out
```

## Proposed next run, separate approval required

Sequence 04 frames 0–270, 271 reference poses over 28.10894 s, 393.645 m, 1226×370 px. Only metadata and reference distances inspected. At this throughput 270 pairs would take about 30.3 min with roughly 25 MB of similar artifacts. Allow 60 min, 2 GiB combined memory and 1 GiB artifacts with monitoring and a streaming runner. Freeze configuration and interval first. Preserve all rejections, no bridging. Report initial-anchor errors by segment and coverage of devkit-style segments using every tenth start and the first endpoint strictly beyond each length. The reference admits 21, 15 and 7 overlapping windows at 100, 200 and 300 m, none at 400–800 m. Report eligible versus completed counts, translation error as a percentage and rotation in degrees per metre. These windows are correlated and cover only part of the official protocol. Reserve 10 as an untouched VO holdout. No sequence 04 or 10 VO was executed.
