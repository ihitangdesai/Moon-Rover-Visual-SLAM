# KITTI 04 local mapping and BA · BLOCKED

Base 4b7f011, branch codex/kitti-local-ba-feasibility. No KITTI VO or real-image BA ran. The two installed environments do not jointly provide working OpenCV and GTSAM. There is also an independent integration limitation. Recovered motions currently produce no map tracks. A reliable comparison of local BA over continuous VO requires closing both gaps first. There is no B trajectory, accuracy result or evidence of benefit or degradation from KITTI BA here.

## Read-only preflight

Windows reported the Samsung T7 Shield volume E: (exFAT) as Warning / Full Repair Needed on repeated queries, even though the requested files read successfully. Treat the OS warning separately from the file checks. No repairs or writes to E: or the previous C: evidence. No archive re-extraction, environment change or network access.

- E:\KITTI-Odometry\verified. All 544 sequence 04 grayscale entries (542 PNGs, times and calibration), two calibration archive entries and the pose file matched extraction SHA256 records. All 271 left/right IDs decoded as 1226×370 uint8. The two timing and calibration copies agreed. 271 camera poses, 28.10894 s, interval range 101.080–106.520 ms. Reference hash 4e1e0a630543706d76904b45f6ee2dbfa8b03b6e4319d6fc268ef302062806e1.
- Rectified left optical origin. P0/P1 share f=707.0912, cx=601.8873, cy=183.1104 px. P1 horizontal offset −379.8145, right centre +0.5371506532679237 m. Independent manual geometry check max projection error 1.18e−13 px and triangulation error 3.40e−13 m (rounded up). No Phase 7 bearing replacement.
- E:\KITTI-Odometry\experiments. Verified all 290 Phase 5 and 16 Phase 6 manifest entries plus their manifest hashes. Phase 5 config, source hashes, indexed observations, all 270 chained pairs and seal checked. The 10 Phase 7 core files matched the prior local mirror and both sealed predictions. All 15 mirror entries and its manifest matched. No missing, unreadable or mismatched requested files. This checks required data, not the entire filesystem. No sequence 10 image or pose access.

## Runtime decision

|Environment|Python|NumPy|OpenCV|GTSAM|
|---|---|---|---|---|
|moon_slam|3.10.18|2.2.6|4.12.0 imports, contrib package 4.12.0.88|ModuleNotFoundError|
|moon-slam-gtsam|3.11.18|2.4.6|5.0.0 installed, cv2 import blocked|conda-forge 4.3.0 np2py311hb224945_1 imports, Pose3 works|

Fresh activations with isolated process PATH. Smart App Control reported On. Code Integrity events 3077 and 3033 identified Library\bin\opencv_alphamat500.dll, Authenticode NotSigned, policy {0283ac0f-fff1-49ae-ada1-8a933130cad6}. This probe names alphamat, independent of the earlier xfeatures2d incident. No DLL changes or bypass. The project package initializer eagerly imports OpenCV-dependent modules, including place_recognition. Thus normal imports of the mapping test modules also need working cv2. Standalone factor checks do not exercise the application integration.

A third environment is plausible on paper. Installed GTSAM metadata requires CPython 3.11 ABI and NumPy ≥1.23,<3, plus the conda runtime stack. The working OpenCV contrib wheel has cp37-abi3-win_amd64 tag and requires NumPy ≥2,<2.3 for Python ≥3.9. NumPy 2.2.6 is in the intersection. NumPy 2.4.6 in the current GTSAM environment is outside that wheel's range. A separately approved clean Python 3.11 environment with the proven GTSAM conda build, NumPy 2.2.6 and vetted OpenCV contrib 4.12.0.88 is a candidate only. No package solving or installation was done. Verify trusted provenance and security acceptance, both import orders, actual package paths, all tests and a paired input replay before relying on it. Do not mix site-packages or copy binaries.

## Architecture audit

- visual_slam/local_mapping.py owns a segment-local map. StereoRig uses T_left_right mapping right into left. A pose maps the left optical camera into the segment in metres. World point initialization applies this pose to a verified camera point. Observations store both measured (u,v) rows with a stable landmark/keyframe ID pair. Keyframes retain image ID, timestamp, pose and quality. Multiple histories reference the same observation. An active graph landmark has a live observation in the bounded window.
- Phase 4A selection and association use valid positive finite stereo points, conflict rejection, duplicate suppression in both views within 2 px, unique previous stereo proximity, one use per landmark, and ≤3 px projection error in each target view. Ambiguous targets cannot immediately reseed. Source stereo measurements and coordinates must be available. Native PnP inliers are exported after VO selection.
- Default insertion triggers at five frames, ≥3° rotation, median shared left displacement ≥20 px or coverage <0.6. At most five active keyframes and 200 active landmarks. Default seeding follows input order. Active but unobserved landmarks can consume slots. The Phase 4B map tracker, geometric keyframes and balanced seeding and Phase 4C lifecycle and information guard remain off. The Phase 4C report recorded worse prospective prediction than Phase 4A on all six LuSNAR intervals. The comparison should isolate the simplest established map and BA, not combine new policies.
- visual_slam/local_ba.py rebuilds a graph each solve with x(keyframe) Pose3 and l(landmark) Point3. Each stereo observation supplies two GenericProjectionFactorCal3_S2 factors with sensor poses identity and T_left_right. Prediction is projection through inverse(T_segment_left times T_left_sensor). Fixed oldest pose via NonlinearEqualityPose3. Huber 1.345 on isotropic 1 px noise, LM maximum 30 iterations. Graph connectivity requires at least six shared noncollinear points per expansion. Invalid or >20 px observations are excluded before fitting. Errors above 5 px trigger one removal/refit with connectivity recheck. Invalid poses, cheirality, gauge motion, objective increase beyond tolerance, iteration limit or persistent outliers reject the solve. Optimized poses, points and exclusions are committed only after checks. Rejection preserves pre-solve estimates, not necessarily pre-insertion map membership.
- LocalMap.consume predicts current_pose @ increment and propagates accepted local revisions into the next map step. frame_poses() reconstructs retrospective poses using revised anchors and stored relative transforms. Record copies of online poses immediately. Neither representation feeds back into the VO instance in the chosen mode. A true failed VO edge ends connectivity and the next valid edge starts a separate map.

### Integration blocker

In correspondence_validation.py the rejected population retains source points and identity metadata for PnP. In slam_core.py the export condition explicitly requires recovery is None. StereoMappingPipeline therefore passes [] to consume on a successful recovery. The VO increment remains valid. The map has zero tracked coverage, promotes an empty keyframe, clears previous_tracks and lacks the six shared points required to connect that keyframe. An empty keyframe can prevent solves while it remains in the window. Do not fabricate observations or repopulate from a different set of target features.

The two new synthetic regression tests reproduced numerical native and recovery increment equality with export enabled versus disabled, native export of 60 tracks, absence of recovered tracks, and an empty keyframe despite exact pose propagation. They characterized the existing behavior without running the optimizer. The Phase 5 saved B records show recovered source IDs 3, 4, 6, 7, 10, 15, 21, 23, 31, 33 within 0–40. These 10 of 40 are historical exposure to the limitation, not new BA failures. No count of real optimization successes or rejections can be inferred.

## Synthetic verification

moon_slam application suite: 244 discovered, 224 passed, zero failed, 20 skipped (3 compatibility, 11 mapping, 5 stability, 1 tracking). Includes existing stereo, invalid triangulation, finite-difference map Jacobian and association checks. None of the skipped tests is counted as passing.

Five additional standalone GTSAM checks passed in moon-slam-gtsam using only NumPy, GTSAM and synthetic observations. No project import, image input or GT file. Stereo factors at both extrinsics had expected residual and maximum absolute finite-difference Jacobian differences 6.23e−8 and 8.35e−8 for pose and point blocks. Huber cost and behind-camera exception passed. A synthetic 3-pose, 36-point scene used 216 projection factors and a fixed first pose. The graph contains no reference pose factors beyond its gauge. The pose errors below are maximum tangent vector block norms relative to known synthetic truth. Point error is mean Euclidean distance.

|Scene|LM iterations|Objective before → after|Final rotation rad|Final translation m|Final landmark m|
|---|---:|---|---:|---:|---:|
|Exact|1|4.10e−25 → 3.78e−25|6.15e−17|7.94e−16|5.83e−15|
|Perturbed initialization|3|1732.54 → 4.09e−23|4.81e−16|3.42e−15|1.68e−14|
|Perturbed, 0.1 px noise|3|1734.31 → 1.4387|.00024734|.00069802|.01103045|

Perturbed starts had .0079106 rad, .06911361 m and .06113015 m errors. All gauge checks passed. These verify library mathematics. Production BA acceptance, rollback, active-window transitions and full recovery integration still require a compatible application environment.

## Frozen future smoke contract · not executed

1. Only sequence 04 IDs 0–40 inclusive. A uses ImprovedVisualSLAM, original stereo geometry, manual triangulation, pnp_recovery=True, no map. B uses the identical VO inside StereoMappingPipeline with MapConfig() and LocalBundleAdjuster() as detailed above. No BA feedback into matching or PnP. No map tracking, threshold changes or optional Phase 7 geometry. Keep default recovery disabled outside both experiment arms.
2. Use the Phase 5 indexed snapshots for the VO-to-map boundary if full measurement identity is established. Otherwise share only history-free original frontend computations on these 40 edges. Use independent states, identical ordered measurement hashes, NumPy/OpenCV seed 42 per edge and route, one OpenCV thread. Verify both increments, masks, routes and statuses before interpreting BA. Do not treat a custom injection of recovered tracks as an existing production result. A changed input population invalidates a matched comparison.
3. Before data execution require normal co-import, all integrated BA tests including no-motion truth and rollback, and explicit resolution of the empty-keyframe limitation. Run under supervision with proposed ceilings 15 minutes, 2 GiB combined working set, 1 GiB new artifacts. Log every attempt, loss, association rejection, shared support, active count, keyframe/window, anchor, optimizer status, iterations, exclusions, residuals, pre/post cost, wall times and peak memory. Save A, B immediate post-step and B final retrospective poses separately. Preserve failures and stop on invalid state. No identity substitution, GT restart or component bridging.
4. Fixed prediction diagnostic: for edge i→i+1 freeze both estimates at i before consuming any target observations. Use the same next frozen VO increment in both. For a common cohort of uniquely source-associated prior stereo tracks with known feature identity, compare B's prior map landmark projection with A's original source stereo point propagated by the same increment. Select by source identity before target residual gating. Save predictions before scoring target left/right pixels. Include visibility and failed projections in counts. This is prospective with respect to BA, conditional on the common VO increment which may have seen those target pixels. For strict pose-independent withheld pixels, require a separate auxiliary matched training-only split using the existing 6×4 holdout with 4 px cell and 2 px four-view identity buffers, excluding held measurements from both motion estimation and map updates. Report auxiliary recruitment and failures separately from full tracking. Never call training RMS held-out prediction.
5. Only after sealing outputs, use official left-camera-to-initial reference rows offline. Initial-pose-only position ATE and endpoint errors require continuous coverage. Score inv(D_est) D_ref by metric translation norm and full SO(3) angle on matched valid edges. Report all denominators and component metrics, plus median, p90 and RMS prediction residuals on common observations. No scale fit, extrinsic fit, loop closure or GT feedback. A credible gain requires actual committed updates, preserved tracking, measurable reference or prospective benefit without substantial opposite regressions and adequate paired support. A short smoke cannot validate long-distance drift.

**Decision: BLOCKED.** No real-data timing, memory, factor history, ATE, RPE, endpoint or held-out result exists. Do not start the 270-pair comparison. Qualify a separate compatible application runtime before resuming integrated verification.

## Reproduction and evidence

Local output directory `C:\Users\ihita\.codex\visualizations\2026\10\26\01a17a40-6737-72e1-8280-1a7ebd0d08c1\kit04_local_ba_feasibility`. The files integrity.json, metadata.log, events.log, moon_slam.log, moon-slam-gtsam.log, synthetic.log, suite.log, checkpoint.json and SHA256SUMS.txt preserve evidence. Run from the repository with fresh shell activation and a new local output filename for any integrity rerun. The failed co-import is recorded, and need not be repeated while the environment is unchanged.

```powershell
# moon_slam
python -B -m tools.kitti_ba_environment numpy cv2 gtsam
python -B -m tools.kitti_ba_integrity E:\KITTI-Odometry 'C:\Users\ihita\.codex\visualizations\2026\10\26\01a17a40-6737-72e1-8280-1a7ebd0d08c1\kit04_phase7_audit' $newAuditJson
python -B -m unittest discover -s tests -v
# moon-slam-gtsam, standalone synthetic checks only
python -B -m tools.kitti_ba_factor_checks
```

The original logged probe in moon-slam-gtsam used module arguments numpy gtsam cv2. Neither environment was modified.
