# KITTI 04 | Rigid consensus and PnP recoverability

**A on the observed sample.** All 12 reproduced rigid rejections yielded credible camera increments using the frozen direct PnP solver. Seven missed initial support and five lost consensus on refit. A single strict 3D consistency requirement suppressed measurements useful for image-space pose fitting. This does not establish a safe deployment policy, exact historical rescue, or a continuous trajectory.

## Study integrity

Base 7d8c8c1, branch codex/kitti-rigid-causality. Selection, split, seeds and diagnostic screen frozen in KITTI_RIGID_PLAN.md at 5ced649. Source IDs below always mean i→i+1. Four unknown failures, five initial failures, five refit failures, four adjacent successes, three boundary successes, three strong successes. No GT scores used to select. Phase 2 had counts, poses and hashes but no pre-rigid arrays. The minimal union was 39 stereo frames (78 verified grayscale files), 24 pairs, 25,337 pre-gate observations. No other sequence, full trajectory, mapping or parameter change.

Python 3.10.18, moon_slam, OpenCV 4.12.0, one thread, seed 42 restarted at 57 to match the historical process boundary. Existing manual triangulation, KITTI 04 K = (707.0912,707.0912,601.8873,183.1104), right centre +0.537150653268 m. Reused ASIFT outputs for shared frames. All 24 four-image feature counts matched. Only 57–60 matched all recorded count fields. Native random state in omitted FLANN calls cannot be reconstructed from saved counters. Even those four matches cannot prove array equality. The original results remain separate. The same recaptured IDs and pixels were used across A and B up to the gate. A means rigid gate then PnP here, without re-running the downstream Kabsch selector or trajectory. Historical accepted controls used PnP.

All candidate matrices, masks and train/hold indices were sealed in fits/frozen.json before loading the published sequence 04 camera poses. No GT, fitted scale, timing or extrinsic entered selection or fitting. Proper SE(3) checks, independent projection, support masks, RPE and leakage checks passed. Full relative errors are the norm and SO(3) angle of inv(estimate) reference, reference = inv(G_i) G_j. Magnitude differences use VO minus reference.

## Frozen mechanism

* visual_slam/correspondence_validation.py lines 20–103 maps temporal left indices through valid stereo matches to paired 3D points. Lines 105–218 check Euclidean displacement below 2000 mm and descriptor distance below 300, then 3D rigid consensus. No descriptor fallback needed. Returning an empty population after rigid rejection prevents PnP execution.
* visual_slam/slam_core.py lines 42–45, 146–235 and 299–318 convert mm to metres. Each gate starts default_rng(42). It draws 1,000 triples without replacement within each triple. The second singular value must exceed 1e−8 times the first in both clouds. Proper Kabsch rotations fit target = R source + t. Maximize count with Euclidean residual strictly below 0.5 m, breaking ties by lower inlier MSE. Require max(4,ceil(N/2)), refit up to 20 iterations, recheck support and require unchanged mask. Equal counts can hide membership changes. Failed estimates return zero retained, not the best raw count.
* Lines 238–298 use the measured target left pixel and source stereo XYZ. OpenCV solvePnPRansac uses 1,000 iterations, 8 px and 0.99 confidence. Validate positive depth, geometry, proper pose and support again. Its returned camera increment already maps target camera to source. Raw Kabsch requires inversion to compare. The trace cross-checked native decisions, reasons, accepted masks and transforms. No evidence of a sign, unit or scoring bug.

## Individual measurements

N0 is the historical descriptor count. N is recaptured. Margin is best minus required. A negative margin stops before refit. The history lists every refit count. B errors are full KITTI RPE, H50 and H90 are held pixel residuals of the separate training-only B fit. Pass denotes the predeclared credibility screen.

|i|Original group|N0|N|Best|Margin|Refits|B validated|B mm|B °|H50|H90|Pass|
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
|2|adjacent|1160|1196|664|66|668,668,671,671,670,672,670,666,664,664,661,657,654,651,650,652,651,651|1189|51.1|0.0857|0.66|2.10|Y|
|3|unknown|1262|1249|566|-59|-|1242|34.4|0.0616|0.44|1.75|Y|
|4|unknown|1272|1307|648|-6|-|1301|34.4|0.0511|0.51|1.89|Y|
|5|adjacent|839|842|488|67|486,484,483,483|833|32.6|0.0829|0.81|2.39|Y|
|6|unknown|1329|1333|576|-91|-|1330|29.3|0.0852|0.49|1.82|Y|
|7|unknown|1277|1211|573|-33|-|1207|31.5|0.0822|0.57|1.54|Y|
|37|boundary|964|987|541|47|535,526,521,521,521|980|20.0|0.0569|0.64|1.59|Y|
|57|adjacent|881|881|452|11|451,451,451|878|30.1|0.0276|0.57|1.74|Y|
|58|initial|825|825|409|-4|-|822|58.9|0.0220|0.55|1.80|Y|
|59|adjacent|954|954|498|21|493,494,495,494,494,492,492|953|44.6|0.0278|0.46|1.78|Y|
|60|boundary|1058|1058|539|10|538,536,535,535|1056|25.1|0.0152|0.52|1.39|Y|
|69|refit|1134|1139|581|11|580,574,579,579,575,576,576|1129|53.4|0.0209|0.60|2.10|Y|
|124|initial|906|915|400|-58|-|906|67.4|0.0397|0.48|1.32|Y|
|134|refit|994|981|497|6|494,489|978|51.3|0.0391|0.57|1.68|Y|
|150|boundary|1267|1204|613|11|610,607,606,605,605|1201|33.6|0.0270|0.45|1.57|Y|
|152|initial|1184|1277|657|18|651,648,648,647,647,647|1274|20.0|0.0189|0.28|1.30|Y|
|182|strong|1295|1324|1044|382|1029,1021,1017,1017|1324|20.8|0.0475|0.62|1.86|Y|
|183|strong|1288|1269|1036|401|1019,1017,1017|1268|21.5|0.0913|0.67|1.40|Y|
|187|strong|732|720|559|199|549,548,548|720|30.3|0.1159|0.76|1.77|Y|
|211|initial|1098|1121|578|17|571,562,559|1121|5.8|0.0466|0.43|1.24|Y|
|216|refit|890|884|449|7|448,442,441|882|32.2|0.0462|0.55|1.40|Y|
|237|refit|1019|985|509|16|503,496,491|983|15.1|0.0507|0.56|1.41|Y|
|245|refit|785|850|443|18|432,426,422|841|22.0|0.0428|0.59|2.38|Y|
|251|initial|835|825|409|-4|-|812|16.7|0.0162|0.49|2.41|Y|

GT support is the count below 0.5 m under independent KITTI motion, evaluated offline. A retained counts precede PnP. B raw is the OpenCV RANSAC count before pixel and depth revalidation. The last two columns are A errors where available.

|i|Required|GT support|Best %|A retained|B raw|B m|B °|Δ m|Δ °|A mm|A °|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|2|598|649|55.52|651|1169|1.3615|0.1124|+0.0449|-0.0144|56.66|0.0905|
|3|625|552|45.32|0|1242|1.3483|0.0425|+0.0288|+0.0215|—|—|
|4|654|638|49.58|0|1300|1.3489|0.0246|+0.0281|-0.0261|—|—|
|5|421|423|57.96|483|834|1.3337|0.0910|+0.0065|-0.0180|42.44|0.0806|
|6|667|538|43.21|0|1322|1.3312|0.0719|+0.0010|+0.0169|—|—|
|7|606|547|47.32|0|1207|1.3287|0.1633|-0.0021|+0.0589|—|—|
|37|494|493|54.81|521|979|1.4457|0.0812|+0.0194|+0.0105|25.92|0.0672|
|57|441|437|51.31|451|874|1.4170|0.1121|+0.0264|+0.0256|51.59|0.0163|
|58|413|402|49.58|0|822|1.4412|0.0604|+0.0555|+0.0141|—|—|
|59|477|486|52.20|492|953|1.4283|0.0272|+0.0419|+0.0066|47.45|0.0294|
|60|529|514|50.95|535|1056|1.4073|0.0524|+0.0206|+0.0023|25.37|0.0376|
|69|570|555|51.01|576|1122|1.4038|0.0556|+0.0504|+0.0138|45.02|0.0324|
|124|458|378|43.72|0|894|1.4250|0.2962|+0.0651|+0.0344|—|—|
|134|491|491|50.66|0|977|1.4443|0.2183|+0.0499|-0.0280|—|—|
|150|602|607|50.91|605|1201|1.4776|0.1962|+0.0295|+0.0069|31.4|0.0251|
|152|639|636|51.45|647|1273|1.4745|0.0653|+0.0190|+0.0034|19.17|0.0192|
|182|662|1044|78.85|1017|1324|1.5500|0.0757|+0.0183|+0.0407|28.91|0.0602|
|183|635|1036|81.64|1017|1253|1.5503|0.0511|+0.0155|-0.0411|34.36|0.1367|
|187|360|555|77.64|548|712|1.5679|0.1147|+0.0298|+0.0063|46.14|0.1446|
|211|561|543|51.56|0|1116|1.5847|0.1542|-0.0022|+0.0225|—|—|
|216|442|429|50.79|0|879|1.6294|0.1498|+0.0260|+0.0028|—|—|
|237|493|465|51.68|0|982|1.6117|0.1806|-0.0061|-0.0267|—|—|
|245|425|426|52.12|0|843|1.6019|0.0437|+0.0099|+0.0136|—|—|
|251|413|349|49.58|0|812|1.5884|0.1188|-0.0098|+0.0035|—|—|

### Rejection attribution

* Below initial support on 3, 4, 6, 7, 58, 124, 251. Deficits 59, 6, 91, 33, 4, 58, 4. The early four are observed on recapture only. For example 3 originally had 1,262 matches and no recorded best count. Recapture had 1,249, best 566 of 625 required.
* Refit rejection on 134, 211, 216, 237, 245. Final deficits 2, 2, 1, 2, 3. Pair 211 originally missed initial support. The refit minimizes squared residual on a changing set, so it need not maximize a thresholded count. Keeping the original model is not automatically safe. No observed numerical failure. The best raw rigid motions on these 12 rejected edges collectively have 221.14 mm translation and 0.13885° rotation RMSE after inversion.
* Historical failures 69 and 152 passed on recapture. All ten original successes still passed. Across all 24, changing rigid sampling seeds to 7 and 123 changed counts but no pass/fail decisions. Primary degenerate draws ranged from 0 to 3 per 1,000. Population changes remain relevant near the boundary.

## Depth evidence

For the 12 recapture failures, even the reference transform failed the 50% support requirement on 10. It just met it at 134 and exceeded by one at 245. Of 12,486 paired observations, 6,728 were outside the 3D gate under reference motion. Of those, 6,681 (99.30%) still projected within 8 px with positive target depth. This cross-check uses reference motion, not a PnP estimate. It does not validate every individual match.

Pooled across all 24 pairs by source depth. Rows count observations, including correlated ASIFT duplicates. Percentages are point-weighted. Raw refers to the best seed-42 hypothesis. Along and transverse errors are median absolute components along the measured target ray and perpendicular to it under reference motion. Last two columns are median first-order 3D mismatch responses to 0.1 px disparity perturbations, each side perturbed separately.

|Z m|N|Disparity px|Raw %|GT %|GT 3D m|Along m|Transverse m|Source response m|Target response m|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|0–10|731|44.56|91.79|92.89|.064|.061|.010|.020|.014|
|10–20|3074|23.20|82.43|82.56|.193|.190|.017|.078|.067|
|20–40|10703|12.75|59.24|56.81|.419|.417|.023|.251|.238|
|40–60|6834|8.12|43.33|39.48|.663|.660|.025|.622|.610|
|60+|3995|4.70|30.61|29.99|1.095|1.094|.033|1.748|1.744|

At fixed left bearing the axial derivative is −Z²/(fb), about −4.21 m/px at 40 m. The example is a sensitivity calculation, not a measured disparity variance. Source-left median stereo reprojection norms were .124, .178, .147, .131 and .098 px respectively. Small stereo residuals coexist with large along-ray inconsistency. Target stereo depth is unnecessary for PnP itself, although the pre-gate population still depends on both stereo reconstructions. Depth-dependent inconsistency is strongly supported. Individual depth errors, time variation, mismatches and calibration contributions have not been separately identified.

## Independent prediction and regressions

* On reproduced failures, best raw support ranged 43.21–52.12%, median 49.58%. B translation/rotation RMSE 37.55 mm / 0.05243°, all 12 credible. All 14 historical failure IDs scored 37.95 mm / 0.04912° with B. Two are not rescues. All 24 B fits scored 35.78 mm / 0.05691°. This sample deliberately oversamples historical failures.
* Reproduced failures had 812–1,330 validated inliers across 13–22 grid cells. At least 98.42% validated. Across all pairs two observations had nonpositive predicted depth in full B and were not counted as valid inliers. No held B prediction was behind the camera. Fixed-order B matrices were identical at all three seeds. Changing input order gave up to 12.48 mm and 0.01579° variation on failed pairs, 15.55 mm and 0.01579° overall. These trials do not exhaust possible sampling instability.
* The split excludes regions before fitting both rigid and direct poses. No shared left/right feature ID in either frame or pixel proximity within 2 px. Minimum observed distance in any eye was 4.181 px. Held counts 120–383 per pair. Median across reproduced failures of B held medians 0.530 px and of p90s 1.716 px. The training-only B fits on these failures scored 39.43 mm and 0.05484° RMSE. A training-only fits were available for only 3/12. Across all 15 common training successes the medians of held medians were A 0.601 vs B 0.573 px, median p90 A 1.675 vs B 1.770 px. Shared preprocessing and repeated terrain limit independence.
* Original ten controls had historical RMSE 38.47 mm / 0.07354°. On matched recapture, A 40.46 mm / 0.08100° and B 32.49 mm / 0.06630°. B worsened translation on 150 and rotation on 5, 57, 150. Held p90 worsened on 8/10 controls, median 1.656 to 1.753 px. No catastrophic failure in the selected sample. A blanket replacement is unjustified.

## Tests, provenance and decision

The six new tests in tests/test_kitti_rigid.py exercise exact forward/inverse motion, mm conversion, 49/50/51% support under noise, line and near-line degeneracy, refit loss, unequal near/far disparity perturbations and split leakage. In the refit reproducer, 30 points shift +0.35 m, 8 shift −0.45 m, 12 remain fixed and 50 are gross outliers. An initially acceptable 50 loses support on least-squares refit. This is expected policy behavior. Suite 214 tests, 194 passed, 20 GTSAM skips, zero failures. The separate independent verifier checked every successful PnP matrix, RPE, validated inlier identity and held percentiles against saved data.

Root E:\KITTI-Odometry\experiments\seq04_rigid_phase3_v1. capture.json and indexed NPZs contain provenance, mm coordinates, both eyes and exact feature indices. fits holds raw transforms, masks, seeds, residuals and refits. scores contains pairs.csv, models.csv (including train variants, raw inverted Kabsch and historical success), bands.csv, regions.csv, scores.json and independent.json. suite.log records the regression results. For a separately authorized reproduction in a fresh destination only:

```powershell
$d = 'E:\KITTI-Odometry\verified'
$old = 'E:\KITTI-Odometry\experiments\seq04_full_vo_v1'
$out = 'E:\KITTI-Odometry\experiments\seq04_rigid_phase3_v1'
python -m tools.kitti_rigid_capture $d $old $out
python -m tools.kitti_rigid_fit $d $out
python -m tools.kitti_rigid_score $d $out
python -m tools.kitti_rigid_verify $d $out
python -m unittest discover -s tests -v
```

**Next single experiment.** Opt-in fallback only when the rigid prefilter rejects a descriptor-valid population. Keep every existing accepted edge untouched. Before considering adoption, evaluate disjoint sequence 04 failure IDs and controls with identity-verified paired captures. Require at least 80% of reproduced failures recovered, no changed accepted poses, each recovery meeting the preregistered geometric, order, held and KITTI checks, and recovered-set RMSE no greater than 45 mm and 0.075°. These are proposed offline research gates, not online GT rules. Keep sequence 10 sealed. No correction implemented.
