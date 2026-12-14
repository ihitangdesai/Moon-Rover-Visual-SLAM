# KITTI 04 Phase 7 · B — Mixed

**Keep left-bearing geometry out of production.** Preserving stereo Z and enforcing the measured source-left bearing reduced endpoint orientation error by 42.21%, from 10.000641° to 5.778998°. The improvement spans all distance lengths, motion routes and thirds. But when the original 3D representation was held fixed, the spatially withheld median pixel error rose 6.54%, beyond the locked 5% limit. Of 270 edges, 147 improved in camera rotation while worsening on that prediction measure.

## Scope and evidence

Branch `codex/kitti-phase7-left-bearing`, base d49258c, [protocol](KITTI_PHASE7_PLAN.md) committed at a111c1e before either variant. Final revision stored externally in checkpoint.json. Sequence 04 is a development sequence. These KITTI-style results cannot establish generalization, leaderboard standing or lunar accuracy. Sequence 10 was not accessed. No production source, default, environment or security change.

Here A and B both use the successful Phase 5 **recovery-enabled** stream. Phase 7 A is original XYZ. B replaces only source X,Y by (u−cx)Z/fx, (v−cy)Z/fy. Rectified left origin, identity optical basis, P0 last row [0,0,1,0], focal lengths 707.0912 px, principal point (601.8873,183.1104), baseline 0.5371506533 m. Thus Z is axial depth in mm before the production conversion to metres. All depths finite and positive, Z preserved exactly, B projects to the original source pixel within 1e−10 px. Original target pixels, right and temporal observations, order and identities unchanged. No alternative triangulation, gate recomputation or other estimator selection. Flags and production rigid decisions remain as archived.

The original execution verified Phase 5 archives, calibration and input hashes. The 190 native post-gate and 80 recovery pre-gate populations contain 187,831 rows. Production PnP used the original 1,000 iterations, 8 px, .99 confidence, minimum four and half support, seed 42 and one OpenCV 4.12 thread in moon_slam. Before B, A reproduced all 270 matrices, accumulated poses, RANSAC counts and validated indices exactly. Historical raw RANSAC identities were not independently verified against Phase 5. A and B store their own masks. No GT entered the fits. Both full and spatial predictions were sealed before scoring.

The resumed audit did not run either candidate, the original scoring command or feature extraction. It verified both seals, script and protocol hashes, indexed A/B populations, train/held separation, finite proper matrices, repeated-fit status, increments against stored poses, transported errors, common windows and summary arithmetic from saved files. Reference values here come from the original offline trajectory tables. All 270 A and B full fits and all 270 A and B spatial fits succeeded, with no repeat discrepancy or solver warning.

## Metric trajectory

|Quantity|A original|B left bearing|
|---|---:|---:|
|Connected edges|270/270|270/270|
|Estimated path, GT 393.645134 m|400.101132 m|400.303101 m|
|Path excess|1.6401%|1.6914%|
|Displacement, GT 393.633973 m|399.870558 m|400.144348 m|
|Translation RPE RMSE|35.7569 mm|35.6718 mm|
|Full rotation RPE RMSE|0.056219°|0.046247°|
|Initial-pose ATE RMSE|9.477610 m|7.567723 m|
|Endpoint position error|20.933702 m|16.415071 m|
|Endpoint orientation error|10.000641°|5.778998°|

D maps next camera into current. Right multiply from identity. Relative error uses inverse estimate times relative reference. No scale, extrinsic or trajectory fitting. The original matrix and quaternion integrations agreed. Endpoint position improved despite slightly increased path excess. Rotation RPE improved on 221/270 edges, translation RPE on only 112/270. The latter change in aggregate RMSE is small.

KITTI windows start every tenth frame, use the first GT distance strictly beyond the nominal length, require complete coverage and normalize by nominal metres. Each entry is **mean / median / worst**. The same 43 windows survived in both, zero lost. No 400–800 m reference windows exist.

|Length|A and B valid|A rotation °/m|B rotation °/m|A translation %|B translation %|
|---|---:|---|---|---|---|
|100 m|21/21|.025330 / .025817 / .030093|.014688 / .012732 / .020075|1.9367 / 2.0090 / 2.3307|1.9426 / 2.0380 / 2.3835|
|200 m|15/15|.024967 / .025744 / .026547|.013781 / .014370 / .016127|2.6568 / 2.7171 / 3.2569|2.3398 / 2.3428 / 2.7527|
|300 m|7/7|.024348 / .024391 / .025830|.013589 / .013340 / .014980|3.7115 / 3.6153 / 4.3210|2.9772 / 2.8614 / 3.4287|

The 0.020°/m gate applies to means. B windows 140–207, 160–225 and 170–234 slightly exceeded this value individually. Both mean and median 100 m translation worsened within tolerance.

## Signed accumulation

With initial-basis rotations V_i and G_i, Q_i = V_i G_iᵀ. The independent audit checked log(Q_iᵀ Q_next) against every transported signed step. Project both variants on A's original endpoint axis. These retrospective signed projections reveal directional bias. Exact endpoint angles use ordered composition rather than vector sums.

|Population|Positive A → B|Projected sum A → B (°)|Rotation RMS A → B (°)|Translation RMS A → B (mm)|
|---|---|---|---|---|
|All 270|258 → 215|10.0047 → 5.1036|.05622 → .04625|35.76 → 35.67|
|Native 190|181 → 153|7.2161 → 4.0322|.05957 → .04964|35.72 → 35.90|
|Recovery 80|77 → 62|2.7886 → 1.0714|.04732 → .03697|35.84 → 35.12|
|0–89|85 → 71|3.0822 → 1.5835|.05357 → .04533|35.07 → 35.63|
|90–179|87 → 70|3.2694 → 1.3414|.05314 → .04101|37.50 → 37.20|
|180–269|86 → 74|3.6531 → 2.1788|.06155 → .05177|34.63 → 34.11|

The transported sum norm fell from 10.00484° to 5.77903°. Exact cumulative angles at 123.642, 250.744 and 393.645 m were 3.1049 → 1.8670°, 6.3653 → 3.3775°, 10.0006 → 5.7790°. Endpoint log vectors changed from (+6.1014,+2.0800,−7.6458)° to (+5.2092,+0.1211,−2.4992)°. Much of the residual drift is around x.

Negative Phase 6 off-ray response predicted a summed transported change (−.953,−1.915,+5.084)° vs observed (−.926,−1.961,+5.138)°. Positive dot products 270/270, vector prediction RMSE .00508° vs .02524° RMS observed change. This supports sensitivity to the specified geometry intervention on shared data. It cannot establish the physical cause of vertical disparity or independent applicability. The poor Phase 6 cross-side prediction remains negative evidence.

## Support and outliers

Per-edge original mean bearing discrepancy had median .20153 px. Median A/B pose difference 3.79 mm and .02325°. RANSAC counts summed to 186,894 → 186,935, masks changed on 101 edges (167 lost, 208 added). Final counts 187,325 → 187,366, masks changed on 63 edges (22 lost, 63 added). Both had median 614 final inliers, median 18/24 occupied cells, minimum 10. Median edge mean inlier residual .63144 → .61111 px. Residuals on fitted support and the zero source-bearing error by construction are insufficient grounds for adoption.

No catastrophic pose, invalid SE(3) or missing increment. Worst full translation 207→208, 99.14 → 97.42 mm. Worst rotation 18→19, .17870 → .19328°. B exceeds the older .18° concern marker there, below the locked Phase 7 .5° catastrophe threshold. Both were native edges. No edge was substituted.

## Spatial prediction and decision

Held target cells satisfy (column + 2 row) mod 4 = 0 on a 6×4 grid. Excluded training rows in the 4 px margin, with shared identities or within 2 px in any view. Held rows did not enter the auxiliary PnP fits. Upstream selection was frozen, so this is conditional prediction. Both training fits had median 13 occupied inlier cells. Of 48,832 held observations, 48,830 were positive and common in all four comparisons. One row each at 223→224 and 242→243 was unavailable. No clipping.

First letter denotes fitted pose, second evaluation XYZ. Pooled pixel statistics follow.

|Pose and geometry|Median|P90|RMSE|Worst|
|---|---:|---:|---:|---:|
|AA|.563257|1.687994|5.554469|1009.41|
|BA|.600092|1.714656|5.576035|1012.22|
|AB|.519122|1.580955|5.499565|1004.43|
|BB|.506833|1.585006|5.516593|1007.28|

|Comparison|Median change|P90 change|RMSE change|Interpretation|
|---|---:|---:|---:|---|
|Own AA → BB|−10.02%|−6.10%|−0.68%|Joint effect of changing the fit and held geometry|
|Fixed original AA → BA|**+6.54%**|+1.58%|+0.39%|Pose transfer to original triangulated landmarks|
|Fixed bearing AB → BB|−2.37%|+0.26%|+0.31%|Pose transfer with both using left-bearing landmarks|

B improved own-geometry edge medians on 232/270. Fixed-original medians worsened on 184/270, including 127 native and 57 recovery edges. Of those 184, 147 had improved one-step rotation RPE. The original XYZ are themselves uncertain, so this transfer regression is evidence of representation dependence. The gate still binds. The worst held pixel on 201→202 accounts for roughly 67–68% of pooled squared error in each comparison. This extreme correspondence was retained. The failure is in the median and cannot be attributed solely to that outlier.

The resumed audit verified common counts, maxima and weighted pooled RMS from edge summaries. Pooled medians and p90 come from the original saved summary. They cannot be reconstructed from per-edge quantiles. No estimates or raw residuals were regenerated.

### Locked checks

- PASS original A exact, all B edges, repeatability, pose validity and no >250 mm or >0.5° catastrophe.
- PASS endpoint ≥20% reduction, lower means at all lengths and each ≤.020°/m.
- PASS transported sum norm and absolute signed projection reductions ≥20% and lower absolute mean projection for both routes and all thirds.
- PASS each of translation RPE, ATE, endpoint position, one-step rotation RMSE and six mean/median translation window checks within +5%.
- PASS all auxiliary fits retained, positive coverage unchanged (limit 0.1 percentage point loss).
- **FAIL prediction**. Eight of nine comparisons within +5%. Fixed-A median .600092 px exceeded the allowed .591420 px. No C trigger. The sealed classification remains **B — mixed**.

**Engineering decision:** retain production stereo geometry and disabled-by-default recovery. Recommend a separate local mapping/BA evaluation once the required environment is available. No new correction or sequence 10 experiment.

## Provenance and verification

Original directory `E:\KITTI-Odometry\experiments\seq04_bearing_phase7_v1`. During resumption Windows returned a device read error and reported E: (T7 Shield, exFAT) Warning / Full Repair Needed. No repair or further E: writes. The ten saved core files were copied to `C:\Users\ihita\.codex\visualizations\2026\10\26\01a17a40-6737-72e1-8280-1a7ebd0d08c1\kit04_phase7_audit`. A.json and B.json match both original SHA256 seals. The remaining saved tables were checked for internal consistency, not independently sealed at acquisition. Local checkpoint.json and SHA256SUMS.txt identify the final revision and files.

- A.json and B.json include full and spatial poses, indices, masks and metadata. Seals include script, protocol, config and prediction hashes.
- edges.csv includes both increments, errors, signed and cumulative vectors, mask changes and predictions. trajectories.csv holds both chains and references. windows.csv has all 86 rows. groups.csv, prediction.csv and summary.json preserve the full comparisons.
- audit.json, comparison.png and regression.log are from resumption. 242 tests run in 15.459 s, 222 passed, 20 GTSAM skips, zero failures. Five synthetic controls include axial scale, idempotence, noncommuting composition, invalid and degenerate geometry, gate input preservation and disjoint split. A synthetic vertical row gradient produced −.05502° apparent z rotation with original midpoint geometry and below .000001° with a consistent bearing. This is an idealized control.
- tools/kitti_bearing.py and tools/kitti_bearing_score.py preserve the original fitting and scoring implementation. They were not rerun. The saved-data audit and plot use exclusive output creation. For verification use a fresh directory containing copies of the ten original evidence files, in activated moon_slam from repository root, with Python assertions enabled.

```powershell
python -m tools.kitti_bearing_audit $freshCopy
python -m tools.kitti_bearing_plot $freshCopy
python -m unittest discover -s tests -v
```
