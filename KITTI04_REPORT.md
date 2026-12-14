# KITTI Odometry 04 | Frozen stereo VO

**Decision C.** The front end lost 85 of 270 required increments, all before PnP. No reference window of at least 100 m survived. Investigate rigid-consensus rejection before comparing local mapping or BA.

## Run identity and recovery

Branch codex/kitti-phase2-seq04, base e8aff20. Research runner 46e7e33, continuation 119f912. No production, adapter, calibration or threshold changes. Only KITTI 04, IDs 0–270, grayscale stereo, configuration A, manual triangulation, one OpenCV thread, NumPy and OpenCV seed 42. Python 3.10.18, OpenCV 4.12.0, NumPy 2.2.6 in moon_slam. No reference input to the worker, scale correction, IMU, mapping, BA or loop closure. Sequence 10 remains held out.

Sequence-specific preflight checked 542 decoded image hashes, 271 timestamps and 271 row-major reference poses mapping camera i to camera 0. Times 0–28.10894 s, steps 101.08–106.52 ms. Rectified 1226×370, fx=fy=707.0912, cx=601.8873, cy=183.1104 px. P0=K[I|0], P1 has the same first three columns with fourth column (−379.8145,0,0). Right centre +0.537150653268 m along optical x, converted once to mm for CAHV. x right, y down, z forward. Independent synthetic projection and triangulation maxima 1.18e−13 px and 3.40e−13 m (upper bounds).

Original directory O = E:\KITTI-Odometry\experiments\seq04_full_vo_v1. Continuation R = O\resume_057. Original terminal process had ended after 57 atomic attempts 0→1 through 56→57, with no pending partial files or final supervisor summary. It had begun feature extraction on 57→58 without saving an estimate. Only this incomplete input was restarted. Recovery required a matching environment, settings, image identities, source hashes except the runner, and a matching reconstructed pose history. Checks confirmed all 57 original pair hashes unchanged at completion. The 39 accepted prefix edges ended at frame 55. Both following edges failed. The existing loss state was restored so later poses start in a separate gauge. The second process completed 213 attempts, 146 accepted. No completed failure was retried.

The runner advanced global NumPy sampling for each successful prefix Kabsch call (1,000 three-index draws with that call's original population). Rigid prefilter sampling uses its own fresh seed 42 per call. OpenCV native RNG state was unavailable and was reinitialized at 42. Exact equivalence to uninterrupted FLANN or other native random behavior is unverified. No attempt to force equality. Instrumentation in the continuation additionally retained the prefilter summary. No decisions use that log.

## Coverage and failure evidence

185/270 tracked (68.52%), all PnP+RANSAC. 85 rejections (31.48%) across 52 runs of consecutive failures. Run lengths 1/2/3/4 occurred 29/16/4/3 times. Three longest missing edge groups start at 127, 134 and 227. All source IDs of rejected edges (target = source + 1):

```
3,4,6,7,10,15,21,23,31,33,43,46,47,49,51,53,55,56,58,61,62,64,65,69,73,76,78,83,91,102,108,120,121,122,124,127,128,129,130,132,134,135,136,137,140,142,143,145,147,151,152,154,155,157,158,161,162,201,202,205,206,209,210,211,214,215,216,218,220,222,223,224,227,228,229,230,232,233,236,237,240,242,245,246,251
```

All 85 had 592–1,628 descriptor-valid 3D candidates and zero **returned** rigid matches. For 3→4, 5,060 temporal matches yielded 2,035 initial 3D pairs, 1,263 spatial passes and 1,262 descriptor passes. The rigid stage returned 0, then the caller reported insufficient 3D correspondences (0 < 3). PnP was never called. No observed failures from PnP or an invalid final pose.

The zero count is an all-or-nothing rejection signal. See visual_slam/correspondence_validation.py lines 173–218 and visual_slam/slam_core.py lines 160–230. The 3D rigid prefilter uses a 500 mm residual gate and requires at least max(4,ceil(0.5 n)) support. Failure returns an empty set even if some candidate inliers exist. For 3→4 the requirement was 631. Actual best support was not logged. Of 67 resumed rejections, 56 failed initial consensus and 11 lost consensus on refit. The other 18 prefix rejections cannot be subtyped. No demonstrated implementation bug or specific proof of degeneracy. A large descriptor population alone does not guarantee geometric consensus.

|Per-edge median|Accepted 185|Rejected 85|
|---|---:|---:|
|Source left features|13107|13363|
|Largest share in a 3×4 image grid|19.77%|19.72%|
|Stereo matches|4778|5005|
|Source triangulations|4752|4973|
|Median source depth, m|35.06|39.60|
|Median source left reprojection, px|0.181|0.181|
|Temporal matches|4380|4575|
|Descriptor-valid 3D|898|985|
|Rigid returned|515|0|
|PnP inliers|515|N/A|
|Left mean absolute pixel change|18.26|18.74|
|Reference step, m|1.426|1.418|
|Reference angle, degrees|0.100|0.111|

Accepted rigid support fractions ranged 50.57–79.04%, median 58.12%. 53 accepted edges were below 55%. PnP retained at least 98.93% of the surviving support. Descriptive Spearman correlations with translation/rotation RPE among successes were −0.07/+0.39 for rigid support, +0.14/−0.41 for depth, −0.23/+0.17 for image change and +0.03/0.00 for travelled distance. See accuracy.json for all fields. Neighboring images overlap, and rejection selects the sample. Greater scene depth on failures is compatible with sensitivity to disparity uncertainty. It does not demonstrate that depth error caused the failures.

## Local camera accuracy

For accepted steps D, reference G=inv(GT[i]) GT[i+1], E=inv(D) G. RPE uses the norm of E's translation and the SO(3) geodesic angle of E's rotation. Magnitude differences compare norms or angles separately. Missing values remain blank. The 185 accepted pairs give:

|Absolute diagnostic|Mean|Median|RMSE|90th percentile|
|---|---:|---:|---:|---:|
|Translation RPE m|0.03223|0.02864|0.03600|0.05506|
|Full rotation RPE °|0.05268|0.05051|0.05933|0.08498|
|Translation magnitude difference m|0.02560|0.02255|0.03085|0.04971|
|Angle magnitude difference °|0.02900|0.02414|0.03683|0.05488|

|Frame range|Accepted|VO m|Matched GT m|Translation RMSE m|Rotation RMSE °|
|---|---:|---:|---:|---:|---:|
|0–90|62/90|86.875|85.174|0.03653|0.05725|
|90–180|61/90|87.719|86.257|0.03289|0.05418|
|180–270|62/90|99.551|98.066|0.03830|0.06586|
|First ten|6/10|8.154|7.942|0.05315|0.08629|
|Last ten|10/10|16.363|16.175|0.02888|0.05998|

The last two rows overlap the thirds. First-ten surviving steps have larger local error, but overestimate travel by 2.67%, unlike sequence 00's 12.79% shortfall. Missing steps and different sequences prevent a universal scale conclusion.

Full GT path 393.645134 m and displacement 393.633973 m. Accepted GT edges span 269.497505 m (68.46% of distance), with 124.147629 m missing. The sum of VO increments over those edges is 274.144950 m (+1.7245%). This sum does not describe one connected path. Whole-sequence VO distance, displacement, ATE and endpoint errors are **unavailable**.

53 components with at least one edge, median GT length 2.773 m. Counts by edge length are 1×23, 2×14, 3×4, 4×3, 5×2, 7×2, 9×1, 10×1, 11×1, 18×1, 38×1. See components.csv for every range. Poses are accumulated by right multiplication from local identity. Each comparison uses reference poses relative to that component's first camera. No positions are joined across losses.

Longest component 163–201 (38 edges). VO 59.078924 m vs GT 57.984590 m. Displacement 59.075025 vs 57.983814 m. Initial-pose local position RMSE 0.626175 m over 39 poses, endpoint error 1.105064 m and 2.027866°. To separate propagation effects, sum Rgt(tvo−tgt) and (Rvo−Rgt)tvo using each pre-step component orientation. These terms add exactly to signed position error. Here they were (−0.019,0.591,1.101) and (−0.122,−0.713,−0.012) m. Translation contributed more to the forward discrepancy while angular accumulation partly cancelled the vertical discrepancy. This decomposition assigns the interaction to rotation. Whole-route drift dominance cannot be inferred.

## KITTI-style windows

Local devkit_odometry/devkit/cpp/evaluate_odometry.cpp, trajectoryDistances through calcSequenceErrors. Starts every 10 frames, first GT cumulative distance strictly beyond start plus nominal length. Independent float32 distance scan checked all endpoint IDs. A window requires every edge. Relative transform error as above, normalized by nominal metres (×100 for translation percent, degrees for rotation). No scale or extrinsic fit.

|Length|Available|Valid|Rejected for gaps|Coverage|Translation mean/median %|Rotation mean/median °/m|
|---|---:|---:|---:|---:|---:|---:|
|100 m|21|0|21|0%|N/A|N/A|
|200 m|15|0|15|0%|N/A|N/A|
|300 m|7|0|7|0%|N/A|N/A|
|400–800 m|0|0|0|N/A|N/A|N/A|

No segment error distributions or leaderboard score exist. windows.csv lists every missing edge within every window.

## Execution and reproduction

Summed processing time for the 270 saved attempts 1664.45 s. Feature extraction 1119.68 s, stereo matching 150.23 s, triangulation 239.07 s, temporal matching 75.47 s and correspondence finding 42.93 s. Initial log spans 367.16 s, including the interrupted start. No initial supervisor summary survived. Charged 420 s for that part, then measured 1313.37 s for continuation (1733.37 s charged total of 3600). Initial saved worker peak 417247232 bytes. Resume combined sampled peak 635031552 bytes (605.61 MiB) under 2 GiB. Exact original combined peak and total active wall time unavailable. Experiment artifacts approximately 12.3 MB under 1 GiB. Original and resumed effective_parameters.json and provenance.json retain exact settings, raw hashes and versions. See recovery.json, execution.log in both directories, resources.json in R, pair_NN.json, combined results.json, pose_records.json, accuracy.csv, accuracy.json, components.csv, windows.csv, coverage.png, components.png, tests.log and SHA256SUMS.txt. Paths in the hash list are relative to O.

Tests in moon_slam ran 208 in 12.324 s. 188 passed, 20 GTSAM skips, no failures or errors. Includes eight sequence 04 checks for exact paths, scale, noncommuting rotations, gauge, breaks, error decomposition, limits and independent window validation. Tests and offline reproduction from the repository root in moon_slam:

```powershell
python -m unittest discover -s tests -v
$root = 'E:\KITTI-Odometry\verified'
$o = 'E:\KITTI-Odometry\experiments\seq04_full_vo_v1'
$r = Join-Path $o resume_057
# Historical invocations only. Do not rerun completed pairs.
# python -m tools.run_kitti_smoke $root $o --seq04
# python -m tools.run_kitti_smoke $root $r --seq04 --resume
# For offline replay use a fresh copy of O with the saved inputs and logs,
# excluding generated accuracy, components, windows and plot outputs.
python -m tools.kitti04_metrics $root $r
python -m tools.kitti04_plot $root $r
```

**Next decision.** Measure initial and post-refit support and residual distributions with a separately authorized controlled replay of the failed rigid gate and adjacent successful controls. Preserve rejection semantics. No threshold changes, mapping comparison or held-out run yet.
