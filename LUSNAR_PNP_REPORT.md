# Moon_1 Phase 3 | Does rendered source Z reduce production PnP noise?

**Conclusion C for these windows.** At fixed measured left bearings, replacing stereo Z by rendered Z does not materially improve low-motion PnP. The quiet angular sum rises 0.000379°, the scalar RMSE rises 0.000006°, and opposing transitions increase from five to six. Net angle decreases by 0.000680°. Moving net angle and rendered-geometry prediction improve, but scalar RMSE worsens by 0.000377°. This is evidence of pose sensitivity without consistent accuracy improvement.

## Identity and scope

Base 81e426f, branch codex/lusnar-pnp-depth. The [plan](LUSNAR_PNP_PLAN.md) documents the missing original indices. The original [capture](tools/capture_frontend.py) saves the output of find_3d_correspondences before [production PnP](visual_slam/slam_core.py#L238). It retained ordered numeric observations but omitted left_idx_t, left_idx_t1 and match_idx. Repeated features prevent unique coordinate lookup. All 16 original pairs required bounded recapture in their original sequence to recover indices. No other image intervals were processed.

The [index check](tools/recover_pnp_ids.py) verified all 24 visual_slam module hashes, capture script, original files and input hashes. The call wrapper verified exact ordered source XYZ, both pixel arrays, recovered left indices into both feature lists, full selected PnP poses and final indices. Every array in the original NPZs was reproduced exactly. Solver inputs for the experiments came from the **archive**, keyed by pair and row. Replay indices are preserved separately. Identical historical numeric rows are established. The historical choice between indistinguishable duplicate feature IDs was never logged and cannot be proved retroactively. There is no index reassignment or deduplication across variants.

No production source or parameters changed. Python 3.10.18, OpenCV 4.12.0, NumPy 2.2.6, SciPy 1.15.3 in moon_slam. One OpenCV thread, original feature cache and seed 42. Offline fits reset OpenCV seed 42 per call. The **full** replay matched all 16 archived PnP rotations, translations and final inlier index lists exactly. This is separate from common-support A.

## Source geometry and masks

Use the [previous validation](LUSNAR_DEPTH_REPORT.md) for the same hashed original images and depth files. The PFMs encode left axial metres, native top-to-bottom, 1024². Native left disparity residuals were 0.280/0.315 px versus 51.224/49.257 flipped and 2.723/4.833 as radial range. The moving right-index median was narrowly lower by 0.00090 px. Direct image warps supported left registration, weakly moving. Perfect alignment and render synchronization are unproven. The replay rechecks PFM header and scale, timestamp filename, palette sky label 4, saturation ≥65504, invalid/nonpositive pixels, source hashes and optical basis. No right depth or target depth enters the experiment.

For every original row, let r=((u−512)/610.17784,(v−512)/610.17784,1). A retains XYZ in mm. B uses r times original axial Z in mm. C uses 1000 r times bilinear rendered depth in metres. Depth lookup uses the original subpixel source location only. Require a valid enclosing 2×2 footprint with span ≤5% of minimum depth as a conservative diagnostic edge mask. This is an operational exclusion, not a validated uncertainty model. The same row mask, original order, duplicate observations, target pixels, timestamps and float64 solver policy apply to A/B/C.

|Window|Original|Nearest invalid (subset)|Footprint invalid|Discontinuity|Common|Coverage|
|---|---:|---:|---:|---:|---:|---:|
|Quiet|51016|140|141|128|50747|99.47%|
|Moving|28501|5|5|22|28474|99.91%|

The original PnP wrapper divides mm by 1000, solves OpenCV object-to-target using 1000 iterations, 8 px, 0.99 confidence, default solver and zero distortion. It validates consensus, cheirality, reprojection and geometry. The raw projection is ^Cnext T_Cprev. Since ^F T_C=I here, the wrapper returns its inverse D=^Cprev T_Cnext. Store D and integrate T←TD. Reprojection applies D⁻¹. The [post-fit audit](tools/check_lusnar_pnp.py) independently checked every final main and holdout mask and reprojections via inverse matrices to within 5.1e−13 px. No GT is supplied to any pose call. Archived conditional GT angles are joined afterwards by both integer timestamps.

## All pairs

Each answer is angle ° / translation norm m. Exclusions give footprint + discontinuity. Held-out N applies only to separate refits. All listed fits succeeded. Full baseline per pair, signed vectors, transforms, runtime, RANSAC counts and final spatial distributions are in pairs.csv.

|Pair|Full N|Excluded|Common N|Held out|A|B|C|
|---|---:|---:|---:|---:|---:|---:|---:|
|13→14|6149|23+14|6112|1128|0.010427 / 0.000536|0.011216 / 0.000571|0.011150 / 0.000553|
|14→15|6347|16+17|6314|1165|0.014057 / 0.000846|0.011399 / 0.000402|0.011174 / 0.000402|
|15→16|6308|15+18|6275|1139|0.003565 / 0.000690|0.006167 / 0.000651|0.006337 / 0.000658|
|16→17|6401|15+14|6372|1135|0.005907 / 0.000842|0.006506 / 0.000815|0.006480 / 0.000813|
|17→18|6404|18+15|6371|1150|0.003410 / 0.000305|0.003743 / 0.000230|0.003465 / 0.000267|
|18→19|6406|21+11|6374|1215|0.005838 / 0.000786|0.003733 / 0.000790|0.004375 / 0.000828|
|19→20|6534|22+17|6495|1229|0.007032 / 0.000366|0.003324 / 0.000327|0.003406 / 0.000325|
|20→21|6467|11+22|6434|1200|0.004438 / 0.000410|0.008765 / 0.000628|0.008847 / 0.000622|
|797→798|3218|1+8|3209|681|2.087026 / 0.248641|2.087195 / 0.248611|2.088050 / 0.248015|
|798→799|3416|1+3|3412|783|1.715642 / 0.278602|1.716609 / 0.278495|1.716491 / 0.278268|
|799→800|3570|1+3|3566|676|0.038847 / 0.280395|0.036830 / 0.280703|0.037060 / 0.281950|
|800→801|3648|0+1|3647|784|0.047704 / 0.259548|0.047092 / 0.259635|0.044858 / 0.259028|
|801→802|3868|2+3|3863|764|0.053140 / 0.230592|0.053393 / 0.230742|0.053139 / 0.230553|
|802→803|3838|0+1|3837|819|0.136686 / 0.233163|0.136607 / 0.233121|0.135771 / 0.232850|
|803→804|3518|0+2|3516|811|1.639658 / 0.259134|1.637503 / 0.259425|1.628188 / 0.260039|
|804→805|3425|0+1|3424|629|1.721944 / 0.290658|1.721664 / 0.290697|1.718949 / 0.290318|

## Rotation and trajectory results

All 8/8 per row accepted. Opposing counts use consecutive rotation-vector dot products in the initial camera basis. Angles and errors are degrees. Path and endpoint displacement are metres. MAE and RMSE compare angle magnitudes against body GT under rigid attachment and synchronous sampling only.

|Window / fit|Sum|Net|Opposing /7|MAE|RMSE|Path|Displacement|RANSAC / final|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Quiet full|0.053911|0.015521|6|0.006356|0.007207|0.004832|0.001668|50994 / 50994|
|Quiet A|0.054675|0.016024|7|0.006451|0.007286|0.004781|0.001567|50717 / 50730|
|Quiet B|0.054854|0.009668|5|0.006474|0.007197|0.004414|0.000257|50697 / 50745|
|Quiet C|0.055233|0.008988|6|0.006521|0.007203|0.004468|0.000214|50745 / 50745|
|Moving full|7.439547|7.323239|2|0.049266|0.051293|2.080824|2.072879|28482 / 28483|
|Moving A|7.440648|7.324290|2|0.049422|0.051477|2.080733|2.072789|28446 / 28456|
|Moving B|7.436894|7.323899|2|0.049953|0.051825|2.081429|2.073524|28451 / 28459|
|Moving C|7.422506|7.305030|2|0.050212|0.052202|2.081022|2.073173|28466 / 28466|

Body sums/net were 0.003066/0.000819° quiet and 7.305091/7.296321° moving. No axis agreement follows from a close net magnitude. No physical heading, SO(3) RPE, ATE or same-origin translation error can be inferred. These are eight adjacent samples per window, without independent generalization or statistical significance claims.

Median between-estimate rotation changes (quiet / moving) were 0.000453/0.000484° full→A, 0.003032/0.002815° A→B and 0.000388/0.005174° B→C. In quiet motion the median mask-only change exceeds the Z-only change. Off-ray geometry affects the direction and cancellation pattern more than replacing Z. This is a sensitivity result, not proof of a fix. RANSAC is rerun on the same inputs except XYZ. B and C consensus sets differ on 2 quiet and 5 moving pairs (up to 37 and 7 rows), so robust selection is part of the measured response. Final masks use production rechecking and can grow relative to RANSAC. All 176 calls succeeded including 64 one-band and 48 withheld refits. No captured numerical warnings. Timed wrapper calls including instrumentation totalled 0.597 s quiet and 0.349 s moving, excluding I/O, capture and setup.

No matched direct multi-gap or reverse 4.12 PnP capture exists. [Phase 5A](PHASE5A_REPORT.md) OpenCV 5 endpoint reverse closures 0.001439° and 0.055443° are historical context only. Composed endpoints here are not loop closure errors. Computing the inverse of the same fit would be tautological.

## Reprojection across fixed observations

Each column uses the **same 3D model for every pose** and identical measured target pixels. Rows score all common observations including rejected ones or the separate withheld population. Values are pooled Euclidean pixel RMSE. Scores across columns change the measurement model.

|Window / geometry used for fitting|All under A|All under B|All under C|Held under A|Held under B|Held under C|
|---|---:|---:|---:|---:|---:|---:|
|Quiet A|0.542198|0.358348|0.358176|0.748719|0.314522|0.313318|
|Quiet B|0.547493|0.350028|0.349985|0.753675|0.304177|0.303706|
|Quiet C|0.547534|0.350040|0.349957|0.753761|0.304225|0.303714|
|Moving A|1.020992|0.983189|0.877766|0.890786|0.872590|0.782446|
|Moving B|1.022944|0.981605|0.872595|0.892930|0.870554|0.776822|
|Moving C|1.032771|0.988642|0.863380|0.904728|0.878954|0.766418|

Withhold 64-pixel cells per plan. Training/test/purged counts are 41293/9361/93 quiet and 22494/5947/33 moving. No source or target feature ID or rounded pixel leaked between fit and test. Test observations are still conditional on full frontend selection, not independent future images. C beat B under C on 2/8 quiet and 8/8 moving held-out pairs. Moving C regressed under both stereo geometries. No uniform predictive gain. Held-out refit scalar RMSE B→C was 0.007420→0.007403° quiet and 0.051675→0.051974° moving.

## Depth sensitivity and conditioning

Starting at B, substitute C for only one rendered-Z band and rerun production PnP. Each row reports total count, final A/B/C support, median across pairs of within-band median absolute Z difference, mean angular leverage share and median pose change relative to B. Responses need not add because fitting and consensus are nonlinear.

|Window / m|N|Final A/B/C|Z difference m|Leverage %|Δ rotation °|Δ translation mm|
|---|---:|---|---:|---:|---:|---:|
|Quiet <5|40277|40270/40276/40276|0.00723|48.32|0.0003281|0.01591|
|5–10|5780|5778/5780/5780|0.04933|17.36|0.0000316|0.00134|
|10–20|1132|1132/1132/1132|0.23785|7.42|0.0000054|0.00025|
|≥20|3558|3550/3557/3557|2.19333|26.89|0.0000517|0.00295|
|Moving <5|25981|25965/25968/25975|0.01097|70.80|0.0052445|0.58114|
|5–10|2069|2068/2068/2068|0.06126|19.71|0.0009833|0.04186|
|10–20|185|184/184/184|0.24163|3.61|0.0002325|0.01031|
|≥20|239|239/239/239|2.57697|5.88|0.0004558|0.01792|

For target point y use J=Dπ(y)[I,−[y]×] for a left perturbation. Eliminate translation by residualizing rotation columns against translation columns on all common rows at B. For thin SVD UΣVᵀ of this reduced Jacobian, each feature's angular leverage is the squared norm of its two rows of U divided by three. Largest/smallest singular ratios were 1.97–2.09 quiet and 1.76–1.91 moving. Central differences on every 50th real row differed by at most 1.80e−7 in Jacobian entries. A synthetic test compares against a full inverse normal matrix. This conditional, equal-weight fixed-point geometry ignores correlated observations, depth uncertainty and robust selection. It is not calibrated covariance.

Distant quiet points make up about 7% of rows but carry about 27% of angular leverage. The strongest median Z-substitution response came from the much larger near group in both windows. High rotation leverage is different from sensitivity to depth. For y=Z Rr+t the projection derivative with respect to Z is Dπ(y)Rr, which vanishes at t=0 by projective scale invariance. With very small translation, changes in Z alone have limited direct effect on reprojection. Changes of bearing still matter at zero translation. In contrast, 3D–3D fitting directly penalizes metric point discrepancies.

The [prior 3D–3D experiment](LUSNAR_DEPTH_REPORT.md) used pre-rigid-filter deduplicated temporal support, nearest depths in both views and robust SVD. Its quiet stereo XYZ→rendered result was 0.118445→0.006582°. It does not transfer to this single-source PnP objective. Rendered depth is an offline oracle unavailable on a rover. The next discriminating check is a fixed-ray temporal pixel sensitivity analysis on these exact rows, with synthetic known zero/low motion and spatially correlated vs independent perturbations. Do not install a range gate or tune VO on these windows.

## Reproduction and outputs

Activated moon_slam in repo. Original output is $v\lusnar_pnp_phase3. Reuse its verified ids for replay. Choose a new output parent each time. The optional recovery command is only needed to reconstruct IDs from scratch. It repeats the two bounded windows. Numeric comparisons rely on the frozen files, not newly estimated poses.

```powershell
$v = 'C:\Users\ihita\.codex\visualizations\2026\10\26\01a17a40-6737-72e1-8280-1a7ebd0d08c1'
$o = "$v\lusnar_pnp_new"
New-Item -ItemType Directory -Path $o
# Only if recovering indices from scratch
python -m tools.recover_pnp_ids "$v\cross_dataset_rotation_20261207" "$o\ids"
python -m tools.lusnar_pnp_depth $v "$o\ids" "$o\analysis"
python -m tools.check_lusnar_pnp $v $o
python -m unittest discover -s tests -v
```

For a replay without image processing use the original ids directory as argument two to lusnar_pnp_depth and a fresh analysis output. The independent checker expects ids beside analysis. Original ids/*.npy columns are source left, target left, temporal match indices. ids/check holds the verified recapture. analysis/NNNN.npz holds original rows, IDs, variants, masks, common-row angular leverage and score vectors ordered by common or test mask. fits.json contains archived-row index lists for raw and final consensus, 3×3 target spatial counts in row-major order, full transforms, scores, hybrid fits and timings. summary.json includes integrated trajectories starting with identity. pairs.csv covers full, main and withheld fits. audit.csv records numerical checks. comparison.png compares angular changes. tests.log records 178 tests, 158 passed, 20 GTSAM-dependent skips, no failures in 16.419 s including seven new tests.
