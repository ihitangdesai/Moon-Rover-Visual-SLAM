# Sequence 04 local BA smoke under WSL

**NO-GO for expansion under the frozen graph-support rule.** Five optimizations committed. At frame 11 only four old landmarks connected the newest keyframe to the previous graph. BA correctly returned insufficient_shared_support before LM. The graph has links but fails the six-landmark connectivity requirement. This is a map-support failure. No evidence here demonstrates faulty GTSAM arithmetic. On the 11-edge prefix the accuracy result is mixed.

## Qualification and changes

Linux checkout /home/ihita/projects/moon-rover-slam on codex/wsl-kitti-ba, base a9f721a. Ubuntu 26.04.1 WSL2, Python 3.11.18, NumPy 2.2.6, opencv-contrib-python-headless 4.12.0.88, SciPy 1.15.3, GTSAM 4.3.0, sklearn 1.7.2, Matplotlib 3.10.3. Unchanged virtual environment. See manifest.txt from importlib.metadata (pip absent). The WIP lazy place-recognition export and wrapper defer sklearn. A fresh interpreter verifies the local imports leave both unloaded. Visualization is still eagerly imported by the package, loop_closure and slam_core. The numerical local BA module has no plotting call. Matplotlib works here. No claim of Windows compatibility.

Baseline pytest 243 passed, 35 subtests passed. The probe needed a virtual environment check portable beyond its Windows name and an owned Cal3_S2 instead of the binding's borrowed camera calibration. Single process SIFT 493, BRIEF, stereo triangulation, SciPy, 80 PnP inliers, OpenCV measurements optimized with GTSAM to graph error 3.67e-26. Five standalone factor tests passed including finite differences (worst 5.81e-8), exact, noisy, cheirality and robust loss. All 20 previously GTSAM-dependent tests executed (3 compatibility, 11 local BA, 5 stability and 1 map tracking). Only the Windows working-set API test in test_spice_runner.py:37 skipped. Preflight after fix 248 passed. Final 251 passed, 35 subtests passed, 1 skipped, 14 deprecation warnings.

Integration 54d21f3. The negative control red2.log reproduced missing exports and empty keyframes. Recovery retains source XYZ and ordered PnP observations but lacks target XYZ in rigid output. Join only validated inlier IDs against this invocation's own two stereo tables. Require unique left and right identities, consistent source XYZ and both measured left pixels, convert each rig point from mm to the respective optical frame in metres, validate each stereo projection using the existing map gate. Native export uses its original array arguments. No new PnP input or changed default. Image IDs and times stay on the pair. LocalMap applies camera-to-map poses to seeds and suppresses empty anchors and empty promotions. The initial over-broad guard blocked replacement seeds in a lifecycle regression (check.log). Checking after seeding fixed it before qualification. Tests cover reversed target IDs, shifted stereo rows, invalid depth, stale and duplicate IDs, bad right pixels, native/recovery/native persistence, gauge and exact VO equivalence. No estimator thresholds changed.

## Execution and coverage

Protocol 2d3353a, runner f2621d1, offline scorer 773b6b8. Original left optical geometry and default Phase 4A settings recorded in run/config.json. All 82 image and four time/calibration hashes checked. Seed 42, one OpenCV thread, shared measurements, separate VO states. Every VO edge matched exactly in recovery metadata, increment and accumulated pose. 31 native and 9 recovered, no VO losses. Recovered source IDs 3,4,6,7,10,21,23,31,33. Only A has a complete 40-edge benchmark. After B's support stop its underlying VO ran without mapping solely for equality checks. No B map trajectory exists after frame 11. No GT in estimation. Prediction seal SHA256 d6f862e1e8c6819e9de50630b8f6de49cb6e8f6dfd68d8133dda596ce65b3eb3 preceded camera reference scoring.

B prefix 6 native and 5 recovered. Recovered edges exported 741,755,791,782,698 tracks respectively and transferred 37,28,13,9,4 landmark IDs. Seven keyframes including the initial anchor, five in the final window. Transferred IDs by target frame 1 through 11 were 194,109,62,37,28,15,13,9,7,6,4. The 200 active slots remained full through frame 8. Frame 9 rejected 663 seeds for capacity before eviction reduced active count to 109. Frame 11 added 91, reaching 95 tracked, 153 active and 291 lifetime IDs. The new seeds supplied no past observations. No target geometry rejections were counted on this last edge. This demonstrates a shortage of shared support despite ample exported tracks. The relative contributions of capacity, visibility, identity transfer and scene motion are unresolved.

| Target | Stereo observations | Factors including anchor | LM iterations | RMS px before / after |
|---|---:|---:|---:|---:|
|2|309|619|4|0.802 / 0.417|
|3|371|743|3|0.511 / 0.446|
|4|408|817|3|0.497 / 0.457|
|6|423|847|4|0.505 / 0.467|
|9|230|461|4|0.568 / 0.456|
|11|insufficient support|no graph solved|0|unavailable|

The last pose contains the propagated VO increment with no new BA correction. Each committed solve passed fixed-anchor, finite geometry, objective and iteration checks. No observation exclusions in these five solves.

## Offline left-camera results

Initial pose only, no scale or trajectory fit. RPE uses the inverse estimated increment times reference increment. Rotation is the full SO(3) angle. Position ATE includes the origin. Prefix GT path 14.58186 m. Online stores each pose immediately after processing that frame. Retrospective recomputes poses from updated anchors at frame 11.

| Frames and method | Path m | RPE mm RMS | RPE deg RMS | ATE m RMS | End m | End deg |
|---|---:|---:|---:|---:|---:|---:|
|0–11 A|14.84958|37.843|0.074825|0.21659|0.30380|0.73883|
|0–11 B online|14.95431|50.319|0.081694|0.26763|0.37372|0.32874|
|0–11 B retrospective|14.95431|49.601|0.078885|0.26454|0.37372|0.32874|
|0–40 A only|55.71704|30.902|0.069715|0.49525|0.86636|2.01097|

Full smoke GT path 54.89188 m. No 100 m window. Direct position differencing in each previous camera and trace angles independently corroborated translation RPE and endpoint orientation.

| Same 1,300 held observations | median px | P90 px | RMSE px |
|---|---:|---:|---:|
|A|0.4420|1.3497|5.4463|
|B online|0.4529|1.3860|5.4812|
|B retrospective|0.4560|1.3835|5.4568|

16,500 candidates, 1,300 passed fixed spatial and LK checks, all valid under all three projections. Ten errors exceeded 8 px in each, maximum 122.50 px. Retained throughout. These separate corner observations share the images, and nearby patches may overlap. Their measurement and depth errors limit interpretation. Training RMS improved but held prediction did not. Better endpoint orientation coexisted with worse local rotation, translation, ATE and endpoint position. The prefix ends on a support failure and cannot establish longer-distance benefit.

Combined wall to final edge 167.33 s, joint process peak 514.53 MiB. Shared frontend 142.32 s across 40 edges plus A 9.22 s. Matched prefix shared 41.79 s plus A 2.30 s or B 3.98 s, approximately 44.09 versus 45.77 s of timed work. Shared-process RSS cannot be attributed independently. No standalone full B runtime.

## Reproduction

Evidence in /home/ihita/projects/kit04_ba_wsl_v1. SHA256SUMS covers evidence, source.patch provides exact changes from base. run/edgeNN.npz contains JSON record bytes plus keypoint arrays. score/poses.json, edges.csv, held.npz, drift.png, support.png and summary.json retain the comparisons. Held columns are source XYZ, target uv, common visibility and errors A, online, retrospective. Empty packages.txt is from an unavailable pip invocation. Use manifest.txt. Original failed probe.log and test development logs retained.

From the Linux checkout with the existing .venv activated, verification commands follow. The online command documents the single run and requires a fresh destination and separate authorization to repeat.

```sh
python -m tools.kitti_ba_probe cv-first
python -m tools.kitti_ba_factor_checks
python -m pytest -q -rs
timeout 1200 python -u -m tools.kitti_wsl_ba "$D/run"
python -m tools.kitti_wsl_score "$D/run" "$D/score"
(cd "$D" && sha256sum -c SHA256SUMS)
```

Keep the frozen VO control. Before longer BA work, audit shared ID attrition and the timing of capacity release on this saved prefix. Keep the six-landmark check intact.
