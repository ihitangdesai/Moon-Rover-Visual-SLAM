# KITTI 04 paired recovery benchmark

**B — conditional.** Recovery closed every gap without changing any native estimate. The resulting camera trajectory is continuous but drifts by 20.934 m and 10.001° over 393.645 m. Rotation drift failed the preregistered limit at every length. Keep recovery opt-in. This single, previously studied road sequence is neither an official KITTI score nor evidence of lunar performance.

## Locked comparison

Branch `codex/kitti-phase5-full-recovery`, frozen base e9d5146, protocol [63b62d6](KITTI_PHASE5_PLAN.md), execution 3343b66. The final reporting revision is recorded externally in checkpoint.json. Only the paired research scripts, protocol, tests and report changed. No edits to visual_slam. One supervised pass, no restart. All 270 predictions in each arm were sealed before offline scoring. A CSV export field collision was fixed in offline reporting and the sealed records were read again. No image processing or online estimates were repeated.

Sequence 04 had 271 synchronized indexed stereo inputs and time rows, 542 decoded image hashes, 271 left-camera reference poses. Preflight included independent projection and triangulation. Rectified focal lengths 707.0912 px, principal point (601.8873, 183.1104), P0 last column zero, P1 last column (−379.8145,0,0), right centre +0.537150653268 m. The supervisor checked reference identity. The estimator worker never opened reference poses.

Python 3.10.18, OpenCV 4.12.0, NumPy 2.2.6, one OpenCV thread. Manual stereo, original ASIFT and temporal matching. Unchanged rigid consensus 500 mm, 50%, 1,000 iterations. PnP RANSAC 8 px, 1,000 iterations, confidence .99, minimum four and 50% support. All parameters and source hashes in config.json and the base source. No mapping or sensor fusion.

A uses pnp_recovery=False (default), B uses True. Both run process_frame_pair with independent persistent histories. The shared frontend depends on images and calibration, without pose or loss feedback. Adjacent features are cached, descriptors read-only. Seed 42 reset for NumPy and OpenCV before extraction, matching and each branch. No B fallback can advance A's next random stream. Ordered hashes of pre-gate XYZ, four image coordinates, feature/match identities and descriptor distances matched on 270/270. Rigid decisions matched throughout. All 190 native PnP successes had identical local outputs, including estimator summaries, inlier indices, RANSAC counts and increments. Accumulated poses and component IDs were intentionally compared separately. Each pose was independently checked against its own chain.

## Coverage

|Measure|A mandatory gate|B recovery|
|---|---:|---:|
|Attempts|270|270|
|Native successes|190|190|
|Fallback attempts / successes / failures|0 / 0 / 0|80 / 80 / 0|
|Final accepts / rejects|190 / 80|270 / 0|
|Acceptance|70.37%|100%|
|Reference distance on accepted edges|277.340 m (70.45%)|393.645 m (100%)|
|Estimated distance on those edges|282.086 m|400.101 m|
|Components with motion|51|1|
|Longest, inclusive frames|167–197 (31 frames)|0–270 (271 frames)|
|Longest reference / estimated path|45.818 / 46.597 m|393.645 / 400.101 m|

The gate rejected 67 for insufficient consensus support and 13 for loss during refitting. All and only these edges triggered B recovery. A-only population zero. A component edge count × frequency was 1×18, 2×13, 3×5, 4×4, 5×2, 6×1, 7×3, 9×1, 10×1, 11×1, 18×1, 30×1. Isolated frames with no accepted edge do not generate trajectory scores. No poses were inserted across rejections.

Phase 2 had 185 native successes, 85 losses and a longest 38-edge run. Both baselines succeeded on 178 and failed on 73. Historical loss → new A success sources were 58, 69, 134, 143, 152, 214, 216, 218, 220, 229, 240, 245. Historical success → new A loss sources were 60, 123, 164, 166, 197, 208, 212. B therefore supplied fallback on 73 historical failures plus seven other edges. All four feature counts matched historically on every edge, but only 7 source stereo counts, 6 target stereo counts, 3 temporal counts and 11 pre-gate counts matched out of 270 each. Only two complete count tuples matched. Historical RNG continued between edges with one restart, unlike the paired seed resets. Counts do not establish array identity or prove a single cause. The relevant comparison is simultaneous A/B, not a replay of 85 identical historical losses.

## Camera accuracy

For reference G_i mapping camera i into camera 0, increments D map next to current left optical axes. Accumulate by right multiplication. Score inv(D) inv(G_i) G_j by translation norm in metres and SO(3) geodesic angle. No scale or pose fit. Each connected component starts at its own identity, with reference made relative to the same first frame offline. Reference rotations are projected to SO(3) for decimal rounding after validation. ATE includes the initial zero. The per-edge errors below are RMSE / median / p90 / worst.

|Population|n|Translation mm|Rotation degrees|
|---|---:|---|---|
|Shared native = all A|190|35.72 / 29.65 / 52.23 / 99.14|0.05957 / 0.04882 / 0.08723 / 0.17870|
|B recoveries|80|35.84 / 26.73 / 54.82 / 95.80|0.04732 / 0.04569 / 0.06520 / 0.08423|
|B total|270|35.76 / 28.55 / 53.72 / 99.14|0.05622 / 0.04700 / 0.07933 / 0.17870|
|A only|0|N/A|N/A|

The local 45 mm and 0.075° recovery thresholds passed. The subsets differ in difficulty and motion. There is no A pose on the recovery set and no evidence of improved shared-edge precision. This full run includes prior development examples.

All 80 recovery matrices and inlier sets passed independent reprojection, positive-depth, geometry and support checks. Of 81,812 input rows, 81,802 had positive transformed depth and 81,464 passed final validation. Per recovery, 654–1,784 input, 651–1,782 RANSAC support and 651–1,782 final inliers, at least 97.9% validated, occupying 12–23 of 24 target cells. Median across edges of all-row median / p90 residual was 0.400 / 1.411 px. Mean inlier residual ranged 0.478–0.863 px. There were gross individual outliers (1,708 px on 147→148, outside the mask). Good fitted residuals alone cannot establish accuracy.

Largest recovery translation RPE was 95.80 mm on 123→124 (732/746 validated), largest rotation 0.08423° on 6→7 (1,279/1,282). None exceeded 100 mm or 0.18° concern, 250 mm or 0.5° catastrophic, or failed physical validation. Across 160 offline shuffled-order checks with seeds 7 and 123, no failures or instability above 50 mm or 0.10°. Largest differences were 29.07 mm on 127→128 and 0.03253° on 49→50. No alternate result replaced a prediction. No demonstrated false recovery under these definitions.

## Trajectory drift

A full-sequence ATE and endpoint are unavailable. A's longest component alone had 0.5234 m ATE, 0.7798 m endpoint position error and 1.8361° endpoint orientation error. See components.csv for all 51 local alignments. B had **9.4776 m ATE RMSE**, +6.4560 m path excess (+1.6401%), 399.8706 m estimated vs 393.6340 m reference displacement. Endpoint position error was 5.318% of path, over the 5% study gate.

|Frame|Reference path m|B position error m|B orientation error °|
|---:|---:|---:|---:|
|90|123.642|3.040|3.105|
|180|250.744|9.541|6.365|
|270|393.645|20.934|10.001|

The endpoint error vector in initial camera axes was (+7.177, −18.919, +5.365) m. For local translations u (estimate) and g (reference) and preceding orientations V and G, sum G(u−g)+(V−G)u. The first term summed to (−0.915, +3.207, +6.501) m, norm 7.307 m. The orientation propagation term was (+8.092, −22.126, −1.137) m, norm 23.587 m. These partially cancel. The interaction is assigned to orientation by this exact convention. Thus the larger endpoint contribution is accumulated direction error, even with fairly close path length.

Additional descriptive check after scoring, outside the gate. Put Q_i=V_i G_iᵀ in the initial basis. Log vectors of Q_iᵀ Q_{i+1} have the measured one-step RPE magnitudes. Their projections onto the observed final error axis were positive on 181/190 native and 77/80 recovered steps, summed projections +7.216° and +2.789°. This axis uses the final outcome, and sums of projected logs are descriptive, not exact rotation composition. The measured 10.00064° net error shows persistent same-direction accumulation across both populations. The underlying source is unresolved. There is no continuous A counterfactual to attribute endpoint drift exclusively to B.

## Sequence-specific KITTI-style windows

Global start stride 10 frames. First reference distance strictly beyond nominal length, every edge required. Divide endpoint relative errors by nominal metres. An independent float32 reference scan and direct edge composition verified the windows. A lost all 21, 15 and 7 respectively to tracking gaps. A errors and paired drift differences are unavailable. B excluded zero. Values below are mean / median / p90 / worst, with full distributions in windows.csv. Overlapping windows are dependent.

|Length|A valid|B valid|B translation %|B rotation °/m|
|---|---:|---:|---|---|
|100 m|0/21|21/21|1.937 / 2.009 / 2.306 / 2.331|0.02533 / 0.02582 / 0.02918 / 0.03009|
|200 m|0/15|15/15|2.657 / 2.717 / 2.902 / 3.257|0.02497 / 0.02574 / 0.02617 / 0.02655|
|300 m|0/7|7/7|3.712 / 3.615 / 4.071 / 4.321|0.02435 / 0.02439 / 0.02509 / 0.02583|

No 400–800 m reference windows. All three mean translation gates passed (≤5%). All three mean rotation gates failed (≤0.02°/m). No C trigger. Recovery enables long-distance measurement, but directional drift limits accuracy. **Keep the flag off by default. Next investigate the signed rotation accumulation on these saved measurements before expanding validation.** Sequence 10 remains untouched.

## Reproducibility

Root `E:\KITTI-Odometry\experiments\seq04_paired_phase5_v1`. The supervisor measured 1,171.913 s (4.34 s/edge) and conservative combined peak 614,141,952 bytes (585.7 MiB), 25,081,987 bytes at worker completion, no budget stop. Feature extraction 557.70 s, stereo 149.24 s, triangulation 235.91 s, temporal 74.71 s shared. Route-only totals A 70.07 s and B 70.99 s exclude shared work and archival overhead. These are paired execution costs. Tests in moon_slam ran 232, passed 212, failed 0, skipped 20 for absent GTSAM. Tests cover chain/hash integrity, RNG isolation, component restore and noncommuting integration, later window eligibility, exact native equality and decision boundaries.

- audit.json, config.json, start_*.json, worker log, usage.json and seal.json record input provenance, environment, hashes, supervision and completion. Config SHA256 dfe8c71678d04487c7795540f0af3118f72b47ec3ad82babcf5e094462575c76. Final chain c984e9a337feb5f8292b92b5a88dc3a6a8d2fc6aa9942766eaf30f6e43fa7ffb.
- edge_000.npz through edge_269.npz each contain UTF-8 JSON in record bytes plus matched arrays. Atomic prefix recovery verifies input identity and restores independent states. The sealed directory rejects further execution.
- scores/pairs.csv contains both profiles including rejections, support, time, poses and signed magnitude discrepancies. scores/recovered.csv adds depth, pixel, stability and validity checks. scores/historical.csv compares count tuples (four feature counts, two stereo, temporal, pre-gate, post-gate) and timings. scores/trajectory.csv, components.csv, windows.csv, signed_drift.csv and summary.json hold complete results. Plots in scores/tracking.png, drift.png and windows.png. suite.log, checkpoint.json and SHA256SUMS.txt preserve verification.

Commands from the repository in activated moon_slam, documenting the one approved run. Use a fresh output path only for a separately authorized replication. The worker supports --resume only on an interrupted matching prefix. Offline scores and plots require fresh destination files.

```powershell
$root = 'E:\KITTI-Odometry\verified'
$out = 'E:\KITTI-Odometry\experiments\seq04_paired_phase5_v1'
$old = 'E:\KITTI-Odometry\experiments\seq04_full_vo_v1'
python -m unittest discover -s tests -v
python -m tools.kitti_paired $root $out
python -m tools.kitti_paired_score $root $out $old
python -m tools.kitti_paired_drift $out
python -m tools.kitti_paired_plot $out
```
