# KITTI 04 rotation audit · B — consistent sensitivity, unresolved cause

**The 10.000641° disagreement is real relative to the published camera poses.** Many small errors point in a consistent direction. A signed vertical stereo mismatch moves the reconstructed source away from the observed left bearing in a pattern to which PnP is sensitive. It gives a plausible component of the z-axis error. The evidence does not uniquely identify a calibration, localization or estimator defect. Independent spatial prediction was weak. No production change was made.

## Source and scope

Base 2b164d8 on codex/kitti-phase6-rotation-audit. [Protocol](KITTI_PHASE6_PLAN.md) committed b5c7ef2 before new fits. One offline analysis of all 270 B edges, no feature extraction, recovery setting change, new sequence or mapping. Python 3.10.18, OpenCV 4.12.0, NumPy 2.2.6, one OpenCV thread, seed 42. Checked all 290 Phase 5 artifact hashes against manifest SHA256 84f2dbcddc18b28cd61524b110b3965e3a1431e7c63386fefc4a8e73fa1b1820, including the sealed reference hash, camera contracts, estimator source and per-edge indexed population hashes. Sequence 10 remains held out.

The official local devkit readme defines pose row i as the left camera at i relative to frame 0. Rechecked both recorded calibration and time files, frame indices, file inventory, saved image hashes against the Phase 5 verified manifest and each original timestamp. No image decoding was repeated. Sequence 04 P0/P1 have f=707.0912 px, principal point (601.8873,183.1104), horizontal projection offsets 0 and −379.8145, right centre +0.5371506533 m. Left optical pose identity. Stored 3D millimetres converted to metres. Used ordered rigid indices for 190 native cases and all descriptor-valid observations for 80 recoveries. Independently reprojecting with inverse PnP camera motion reproduced every stored inlier index and mean residual on all 270. The solver's original RANSAC sample mask was not required or inferred.

## Independent frame audit

Let G_i and V_i rotate current left-camera coordinates into the initial camera. KITTI row-major pose rotations passed positive determinant and orthogonality checks (largest raw defect 1.50e−7), with two polar iterations for rounding independent of the earlier SVD. Right-compose V_next = V_i D_i. D_i maps next into current, opposite the source-to-target projection. Full homogeneous accumulation matched every saved pose. Independent quaternion composition and trace-angle checks agreed. End position discrepancy 20.933702 m, orientation 10.000641°, with no trajectory alignment beyond the initial frame.

For H_i = G_iᵀG_next, use local signed estimate-minus-reference vector log(H_iᵀ D_i) in next-camera axes. The inverse error convention used for scalar RPE has the same angle. Transport via w_i = G_next log(H_iᵀ D_i). Then exp(w_i) = Q_iᵀQ_next for Q_i = V_i G_iᵀ. The ordered product, checked at every step, yields Q_final. Values below are degrees. Rotation vectors use the right-handed initial optical basis x right, y down, z forward.

- Exact endpoint log vector (+6.10144,+2.07996,−7.64585). Sum of transported vectors (+6.14410,+2.07310,−7.61900). These differ because rotations do not commute.
- 258/270 positive projections along the observed endpoint axis. Projected sum 10.00471°, mean +0.03705° per step against 0.05622° step RMS. This axis is retrospective, not an independent hypothesis test.
- The directional tendency persists within both routes and all thirds. These groups overlap across grouping schemes. GT angular step rank splits the lower and higher 135 at 0.101284° rather than identifying literal road turns.

|Population|n|Positive|Mean x, y, z (°/edge)|Projected sum °|Step RMS °|
|---|---:|---:|---|---:|---:|
|Native|190|181|+.02400, +.00856, −.02820|7.216|.05957|
|Recovery|80|77|+.01980, +.00559, −.02827|2.789|.04732|
|0–89|90|85|+.02266, +.01015, −.02395|3.082|.05357|
|90–179|90|87|+.01919, +.00946, −.02963|3.269|.05314|
|180–269|90|86|+.02642, +.00342, −.03108|3.653|.06155|
|Lower GT rotation|135|130|+.02357, +.00433, −.02879|5.034|.05386|
|Higher GT rotation|135|128|+.02194, +.01103, −.02765|4.971|.05848|

Exact cumulative angles at 123.642, 250.744 and 393.645 m were 3.105°, 6.365° and 10.001°. The shared native route alone shows systematic signed error. There is no continuous mandatory-gate trajectory for a causal endpoint comparison.

## Geometry and signed image evidence

Residual = target left observation minus projection. Compared inverse stored motion and inverse official relative pose on identical validated pixels (187,325/187,831 inputs). Ten input points had nonpositive reference projection depth, all outside validated support. No accepted point was dropped. Across edges, median mean residual norm was 0.631 px fitted versus 0.818 px reference. Median edge-mean signed residuals (u,v) were (+.032,−.002) px fitted and (−.060,−.148) px reference. These mix source depth, bearing, target localization, association, scene motion and reference uncertainty. Inlier selection favors the fitted pose.

|Source Z m|Inliers|Mean GT residual u,v px|Mean fitted u,v px|Mean GT residual norm px|
|---|---:|---|---|---:|
|<10|7,149|+.479, −.528|−.087, −.117|1.544|
|10–20|30,157|+.091, −.200|−.003, +.045|1.178|
|20–40|81,210|−.236, −.158|+.002, +.004|.878|
|40+|68,809|+.016, −.022|+.091, −.018|.523|

Target cells (6×4, row major) show strong spatial variation. GT mean u on second-row left and right extremes is −1.091 and +1.116 px. Top-row GT mean v goes from −.661 to +.232 px, bottom row from +.202 to −.653 px. Extreme cells have unequal support. All cells, counts, frame and route breakdowns are saved. Median across edges of mean stereo residuals was .195 px in each source camera. The typical mean projected difference from the measured source ray at fixed Z was .208 px.

Spearman associations with angular magnitude across 270 edges were −.002 for reference step length, −.006 for estimated translation, +.049 for GT angular step, −.282 for median Z, −.330 for far fraction, +.176 for inlier count, +.171 for occupied cells, −.014 for peak cell share, +.182/−.280 for target centroid x/y, +.338 for source stereo residual and +.252 for fitted temporal residual. GT projection mean v and signed x rotation had ρ=+.616. These are descriptive, with correlated observations and different selection policies. Native/recovery median edge depth was 28.58/40.75 m, inliers 517.5/984.5, occupied cells 18/17. Full rotational Jacobian condition after projecting out translation had median 2.34 and maximum 4.08. Archived Kabsch on 190 native pairs had .28845° rotational RMS and .20329° median separation from PnP. Its signed projection sum was −.997° (90 positive). It uses different support and target depth, and is absent on the other 80.

## Sensitivity and disjoint spatial test

Used the LuSNAR projection derivative rescaled only for KITTI focal length. For target coordinates y, J = dπ/dy [I,−[y]×]. Project rotation columns off the translation column space, apply the negative rotational pseudoinverse to signed pixel residuals, convert radians to degrees and transport to initial axes. The minus sign accounts for inversion of the point transform. This is a derivative, not a new PnP solution or pose correction.

1. On the same validated data, full reference residual response had vector RMSE .00522° versus .05622° for predicting zero, component correlations .997/.981/.996. Its projected sum was +10.017°. The small discrepancy is expected from linearization and validated versus RANSAC support. This close match partly restates the fitting objective.
2. Replace only the source bearing algebraically with its observed left ray at unchanged Z. The difference in reference projections isolates the off-ray residual term. Its linear contribution summed to (+.953,+1.915,−5.084)°, +4.867° along the endpoint axis, positive on 248 steps. This is an additive sensitivity term, not degrees guaranteed removable. Remaining terms still carry substantial x error.
3. Project measured-ray residuals and J onto the normal to the GT epipolar line, eliminating flow along the line due to axial depth variation alone. Mean predicted vector (+.00154,+.00168,−.00240)° versus observed (+.02276,+.00768,−.02822)°. Projected sum only +.844°. Vector RMSE .04865°. This reduced system loses information, including translation scale. It does not identify depth as the cause.
4. **Disjoint transfer failed to predict individual errors reliably.** Before GT access, every input's four x coordinates had to be below 609 or at least 617 for the respective fits. Verified disjoint feature identities and margins. Original production PnP, unchanged settings and seed 42. All 540 research fits returned success. SHA256 of frozen halves.json cc80d1a4ba0ed306cd74ba50b1f495840ada13e02d3538d622b231bc9a8f7c45. Only 182,603/182,604 opposite-side observations had common positive projection (one excluded on source 242 fitting right). Median across fits of opposite-side median error was .841 px vs .572 px reference. Full linear response on one side vs opposite fit gave 74.63% positive dot products but .31478° vector RMSE, worse than zero (.27908°). Component correlations .214/−.149/.034. Normal-only RMSE .61882°. Left and right fit errors projected positively on 199/270 and 182/270 steps. They share reference, motion and upstream selection. Left fits had .06960° RMS vs .38849° right. The right fit on 269→270 had five inliers, condition 136.26, about 6.12° error and 56.01 px opposite median. This is an intentionally restricted fit, not a production loss. No outlier exclusion.
5. **Supplementary source-only check**, after the planned comparisons. Apply the same derivative at identity to observed source-left minus reprojected source stereo pixels, using all original solver inputs before PnP validation. No target pose, target residual or GT enters this calculation. The population itself depends on upstream temporal selection. Compare in local coordinates at zeroth-order axis alignment. Mean predicted (+.00387,+.00570,−.01941)° vs observed (+.02284,+.00772,−.02815)°. Vector RMSE .04689° vs .05622° zero, positive dot on 242/270, z correlation .370. Vertical pixels alone give −.02097° mean z response, horizontal +.00156°. Mean z sensitivity is −.01773° native and −.02342° recovery. Additive contributions from the four increasing depth bands were −.00044, −.00293, −.00957, −.00647° per edge. These depend on population size and leverage.

Across six source x columns, pooled mean left minus right vertical disparity was −.247, −.130, −.006, +.191, +.423, +.484 px. The outer columns had 32,368 vs only 2,848 rows. Among 115 edges with both extremes populated, 101 showed larger disparity on the right. This measured field is compatible with an apparent optical-axis rotation when stereo triangulation compromises between left and right measurements. It cannot establish whether rectification, matching, localization or another effect produced the field. It does not explain the whole x component. No equivalent inference about LuSNAR follows.

## Artifacts and reproduction

Path `E:\KITTI-Odometry\experiments\seq04_rotation_phase6_v1`. rotation.csv contains all signed local, transported and exact cumulative errors. measurements.csv adds geometry, fitted and reference residuals and sensitivities. regions.csv and field.csv contain per-edge and pooled cells/bands. halves.json, spatial.csv and response.csv preserve split predictions, accuracy and cross-tests. groups.csv, associations.csv, source_response.csv, source_summary_valid.csv and rotation.png provide summaries. The earlier source_summary.csv is superseded because empty bands have no direction. The final table keeps zero contributions in additive means while reporting valid direction counts separately. The first pre-export reference-depth check stopped on nonpositive rejected inputs. The final analysis explicitly counts them. No refit or online rerun.

In activated moon_slam use a fresh output directory. Run with normal Python assertions enabled. The details stage checks the frozen halves hash.

```powershell
$root = 'E:\KITTI-Odometry\verified'
$run = 'E:\KITTI-Odometry\experiments\seq04_paired_phase5_v1'
$out = 'E:\KITTI-Odometry\experiments\seq04_rotation_phase6_replica'
python -m tools.kitti_rotation $root $run $out fit
python -m tools.kitti_rotation $root $run $out angles
python -m tools.kitti_rotation $root $run $out details
python -m tools.kitti_rotation_summary $out
python -m tools.kitti_source_response $root $run $out
python -m tools.kitti_rotation_figures $out
python -m unittest discover -s tests -v
```

237 tests, 217 passed, 20 skipped for absent GTSAM, zero failures (tests_final.log). Five new tests cover noncommuting rotations, inverse projection and finite differences, epipolar null and sign, additive influence and spatial leakage. checkpoint.json and SHA256SUMS.txt record the final revision and file hashes.

**One engineering decision — B.** Test only a future opt-in, fixed-support left-bearing reconstruction at unchanged stereo Z against original XYZ. Keep the target pixels and solver unchanged. Require lower signed drift and held-out pixel error without lost tracking or worse translation RPE before considering adoption. No such pose correction was run here.
