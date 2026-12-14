# KITTI 04 Phase 4 | Rejection-only PnP recovery

**GO for a separately approved paired full sequence 04 comparison.** Keep recovery disabled by default. This study measures isolated steps only.

## Implementation and preservation

Branch codex/kitti-pnp-recovery from 7d5d8c9. Implementation and preregistration d1950c8. Held-out runner 9c2cb6d. The only production files changed were visual_slam/correspondence_validation.py and visual_slam/slam_core.py. See production.diff in the artifact directory or run `git diff 7d5d8c9 d1950c8 -- visual_slam`.

* Construct ImprovedVisualSLAM with `pnp_recovery=True` to opt in. The finder clears state at every pair and retains the ordered descriptor-valid source XYZ and corresponding match metadata only on explicit rigid rejected_estimate. Invalid or degenerate inputs, earlier failures, empty candidates, exceptions and native estimator failures after a successful gate cannot trigger recovery.
* The unchanged PnP computation consumes XYZ in mm converted to m and target-left measured pixels. Optional audit records unique OpenCV RANSAC support and final recomputed support. Existing 1000 iterations, 8 px, 0.99 confidence, required support, positive depth, geometry and proper motion checks remain. Rigid filtering still uses 500 mm, 50% minimum support and 1,000 draws. Kabsch is not retried on rejected matches. Failed fallback preserves the original insufficient-correspondence result and segment handling. No recovery contributes mapping observations.
* Native successes use the original comparison and pose integration. Recovered success is explicitly labeled in chosen_method. The public increment maps the next output frame into the previous one and composes on the right. Results and frame_results carry additive recovery metadata including original gate reason, solver support, parameters and flag. Null support means the corresponding validation was not reached.
* A genuine checkout of the two original modules was read from the pinned Git blobs in memory. For each edge the original frontend produced a shared feature, stereo, triangulation and temporal population. The legacy, disabled and enabled routes independently ran the finder, estimation and integration on that population. Identical pre-gate 3D arrays and match metadata were asserted. We compared IDs, timestamps, decisions, selected estimator, rigid and pose comparison summaries, masks, increment and current pose exactly, excluding new metadata and nondeterministic timings. Original versus disabled agreed on 36/36. Enabled matched all 16 native successes exactly, including all 12 historical controls. All native real successes selected PnP. Native Kabsch selection was not exercised by these real pairs.

## Held-out design and outcomes

See KITTI_RECOVERY_PLAN.md. Excluding Phase 3 sources and neighboring edges prevented shared images with development. Evenly spaced chronological ranks yielded 24 of 63 eligible historical losses and 12 of 154 eligible historical successes. Two adjacent pairs within this sample share frames, so the 36 measurements are not independent statistical trials. 140 distinct image hashes verified. All four feature counts matched history on 36/36. Only source 0 reproduced all recorded counts. Historical pre-gate arrays and full FLANN state were unavailable. Paired numerical equality applies to the shared recapture, not to historical inputs.

20/24 historical losses reproduced, 17 insufficient initial consensus and three refit losses. 143, 214, 220 and 229 passed natively. Both historical refit examples passed on recapture. The three current refit rejections were 33, 47 and 162. All 20 attempts recovered, all credible, no failed, unstable or catastrophic recovery. Thus 83.33% of selected historical losses required and received recovery. The other 16 pairs were untouched. A accepted 16/36, B 36/36 in this deliberately failure-enriched set. No full sequence rate can be inferred.

|Subset|N|Translation RMSE mm|Full SO(3) RMSE °|
|---|---:|---:|---:|
|Recovered|20|32.274|0.04807|
|Historical success controls, either flag|12|38.245|0.06651|
|All native successes, either flag|16|37.138|0.06363|
|Training-only recovery refits|20|33.210|0.04660|

Recovered errors (mean / median / 90th percentile / maximum) were 28.26 / 26.60 / 54.82 / 58.88 mm and 0.04479 / 0.04167 / 0.06606 / 0.07926 degrees. Compared with a different population, these values cannot show that direct PnP improves successful estimates. Errors use inv(D) inv(G_i) G_j where D is the estimated increment. The translation norm and SO(3) angle were cross-checked by direct translation difference and atan2. No GT entered online estimation or prediction selection. Source identities, settings, all increments, repeat fits and split indices were saved before scoring. Frozen manifest SHA256 9da3ec61707bb190df5b900aaf7074ead0d6cac4582022072d4f6c3ded2e212f.

## All attempts

Source i means i→i+1. Old and N are descriptor counts in Phase 2 and the shared recapture. Kept is rigid support. Initial and refit identify the rejected stage triggering B. Raw and valid are fallback OpenCV and validated counts (the latter is recomputed on all inputs). Errors are for B, identical to A on native rows. H50 and H90 are held pixel residuals of the separate training-only PnP fit. Dashes mean no fallback.

|i|Historical|Old|N|Kept|Route|Raw|Valid|RPE mm|RPE °|H50|H90|
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
|0|control|1085|1085|665|native|-|-|74.44|0.10542|-|-|
|10|loss|1191|1204|0|initial|1181|1193|26.52|0.06003|0.66|1.487|
|23|loss|1214|1166|0|initial|1159|1161|9.38|0.04177|0.461|1.153|
|26|control|1172|1170|687|native|-|-|30.19|0.08979|-|-|
|33|loss|1099|1116|0|refit|1109|1109|14.90|0.04157|0.589|2.062|
|47|loss|764|766|0|refit|765|765|37.97|0.01831|0.529|1.685|
|48|control|367|411|256|native|-|-|34.82|0.06207|-|-|
|53|loss|750|838|0|initial|833|833|28.58|0.01818|0.429|2.162|
|62|loss|1164|1146|0|initial|1137|1137|46.63|0.02889|0.591|1.688|
|73|loss|985|973|0|initial|964|965|8.14|0.02733|0.481|2.191|
|81|control|840|844|445|native|-|-|24.74|0.02140|-|-|
|83|loss|865|883|0|initial|875|879|26.68|0.03871|0.619|2.69|
|97|control|914|981|624|native|-|-|21.04|0.06480|-|-|
|108|loss|1090|1078|0|initial|1076|1076|17.80|0.07926|0.516|1.74|
|113|control|1085|1087|638|native|-|-|31.14|0.04617|-|-|
|121|loss|837|860|0|initial|854|854|20.44|0.03054|0.353|1.599|
|128|loss|965|901|0|initial|895|899|54.43|0.06664|0.525|1.578|
|132|loss|1123|1068|0|initial|1046|1065|58.88|0.06600|0.536|1.496|
|137|loss|1192|1175|0|initial|1170|1170|58.33|0.03203|0.598|1.751|
|143|loss|963|983|503|native|-|-|43.22|0.09166|-|-|
|146|control|765|784|404|native|-|-|27.06|0.03090|-|-|
|154|loss|1181|1120|0|initial|1092|1117|14.18|0.03014|0.336|1.249|
|157|loss|1354|1375|0|initial|1366|1373|6.83|0.03093|0.344|1.738|
|162|loss|1628|1695|0|refit|1693|1693|21.30|0.04783|0.431|1.706|
|172|control|1713|1704|1157|native|-|-|40.42|0.06328|-|-|
|193|control|639|708|422|native|-|-|19.28|0.03340|-|-|
|205|loss|743|746|0|initial|743|743|22.33|0.06224|0.552|1.63|
|214|loss|834|846|425|native|-|-|18.75|0.03649|-|-|
|220|loss|1152|1152|576|native|-|-|43.51|0.03481|-|-|
|221|control|683|689|417|native|-|-|46.22|0.06096|-|-|
|224|loss|970|984|0|initial|976|980|27.37|0.05404|0.572|1.836|
|229|loss|592|670|343|native|-|-|20.05|0.02759|-|-|
|232|loss|833|817|0|initial|814|815|30.57|0.06554|1.019|2.03|
|242|loss|995|968|0|initial|963|962|34.03|0.05583|0.808|2.681|
|255|control|787|810|468|native|-|-|45.98|0.08609|-|-|
|269|control|789|780|422|native|-|-|29.59|0.07784|-|-|

## Independent gate

* Sample sufficiency 20 reproduced / 16 required and 12 controls / 8 required. Recovery 100% vs 80% minimum. All accepted included. RMSE limits 45 mm and 0.075° met. Every full recovery was below 100 mm and 0.18°. Zero catastrophic events (invalid transform, >250 mm or >0.5°).
* Recomputed validated support from projected pixels and positive depths agreed exactly with production. 743–1,693 validated observations, 99.09–99.88% of inputs per edge, across 14–21 of 24 cells, minimum six required. Three of 20,879 full input points lay behind the predicted camera (23, 224, 242), all excluded from validated support.
* The fixed 6×4 spatial holdout split before fitting excluded shared identities and <=2 px neighbors in all four eyes. Observed minimum train-to-held separation 4.052 px. 143–497 held observations per edge, 5,688 total. Median across held medians 0.532 px and across held p90s 1.722 px. Worst median 1.019 px and worst p90 2.690 px, inside 2 and 8 px limits. One held point at 242 had negative depth, residual 132.78 px. Treating it as infinite instead leaves the median and p90 unchanged (0.808 and 2.681 px). Shared feature and temporal preprocessing limits independence. Training-only here is a prediction check on direct PnP, not a second online recovery decision.
* All fixed-order seeds 42, 7, 123 gave identical matrices. The OpenCV backend may ignore external seed changes. Input permutations at 7 and 123 produced worst differences 18.68 mm and 0.01471° (limits 50 mm and 0.10°). All succeeded. No candidate was selected by reference error.

## Artifacts, tests and next decision

E:\KITTI-Odometry\experiments\seq04_pnp_recovery_v1 holds config.json, frozen.json, indexed JSON and NPZ records, scores/pairs.csv, scores/variants.csv, scores/summary.json, scores/pairs.json, production.diff, suite.log and SHA256SUMS.txt. The original directory seq04_full_vo_v1 is read-only. The pre-evaluation suite passed 201 tests with 20 GTSAM skips. Five additional decision-rule tests brought the final suite to 206 passes, 20 GTSAM skips, no failures or errors. See tests/test_kitti_recovery.py and tests/test_kitti_recovery_gate.py.

Reproduction in activated moon_slam, Python 3.10.18, OpenCV 4.12.0, one thread and seed 42 per route. Use a new destination for any separately authorized repeat. Scoring writes a new scores subdirectory exclusively.

```powershell
$d = 'E:\KITTI-Odometry\verified'
$old = 'E:\KITTI-Odometry\experiments\seq04_full_vo_v1'
$out = 'E:\KITTI-Odometry\experiments\seq04_pnp_recovery_v1'
python -m unittest discover -s tests -v
python -m tools.kitti_recovery_run $d $old $out
python -m tools.kitti_recovery_score $d $out
git diff 7d5d8c9 d1950c8 -- visual_slam
```

No trajectory is composed across isolated edges. For a future paired 04 run, share frontend measurements and isolate random streams to prevent extra fallback calls changing subsequent native inputs. Check native increments, coverage, every recovery and false positive, longest continuous run, relative drift and valid 100/200/300 m windows with exclusions. Report whole-route ATE and endpoint errors only on complete tracking. This is a proposal, not approval or execution. Keep 10 held out and the option off by default.
