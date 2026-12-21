# KITTI 04 landmark attrition, frames 0–11

**Classification B.** The original IDs steadily lost their uninterrupted observation chains. The map offered no replacements until frame 11. The frame 9 capacity check rejected useful candidates just before releasing slots. This ordering has a reproducible opportunity cost under the frozen observation history. No violation of the implemented capacity, identity, support, gauge or reference-count rules was demonstrated.

## Verification

Linux base 32ded08b68cb4f0ad937ffca27fe95eeab71f46a. The original sealed records lacked the links from features to landmarks, seed decisions and stereo populations. Protocol and taps committed at af94dce. One replay of edges 0 to 10 only, WSL .venv, seed 42, one OpenCV thread, original Phase 4A and original opt-in rejection-only recovery. Inputs and original production source hashes verified against the sealed run. All 44 keypoint arrays and all A and B record fields except runtime matched exactly, including VO increments, method, ordered tracked IDs, window, BA decisions, objective values, online and retrospective poses. Original 5 commits and final insufficient_shared_support reproduced. No reference poses, parameter changes or new trajectory scores.

The initial offline accounting script failed a consistency assertion because its previous snapshot did not advance. Updating that diagnostic cursor and correcting a missing explicit 3 px argument in the export audit allowed all checks to pass on the same sealed data. Neither required an additional replay.

## Where the observations went

Each row is the incoming edge to frame f. Stereo counts triangulated current-frame rows. Export is the actual mapping input. Prior counts identities available from the preceding frame. Dup is skipped for target pixel proximity before searching. Unlinked has no prior stereo neighbor. Try includes transfer, repeated use of the same landmark (reuse), and projection rejection (geom). There were no ambiguous rows. Inside counts active landmarks projecting within both images after update. Near additionally has a triangulated row within 3 px in each eye. These are potential visibility indicators only.

|f|Stereo|Export|Prior|Dup|Unlinked|Try|Reuse|Geom|Transfer|Inside|Near|
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|1|5735|683|200|183|297|203|3|6|194|200|196|
|2|5677|702|194|122|465|115|4|2|109|180|155|
|3|5438|639|109|97|479|63|1|0|62|159|129|
|4|5481|741|62|34|669|38|1|0|37|137|101|
|5|5573|755|37|32|692|31|3|0|28|124|96|
|6|5759|495|28|18|460|17|1|1|15|117|86|
|7|5474|791|15|25|752|14|1|0|13|108|64|
|8|5648|782|13|24|749|9|0|0|9|96|62|
|9|5548|689|9|16|664|9|2|0|7|49|32|
|10|5127|622|7|10|604|8|2|0|6|41|27|
|11|5249|698|6|5|688|5|1|0|4|114|104|

7,597 exports = 566 duplicate pixels + 6,519 unlinked + 512 attempts. Attempts = 484 transfers + 19 reuses + 9 geometry rejections. Of 484 successful transfers, 166 used a different source feature index than the preceding target. Matching uses both measured stereo pixels within strict 2 px, then target consistency within 3 px per eye. Exact feature ID equality alone would misdescribe these transfers. The independent transfer ledger reproduced every ID and pixel pair.

The five recovered edges had 6,407 validated PnP rows. Of these 3,767 exported, 837 had temporal identity conflicts, 1,031 source and 759 target stereo identity conflicts, and 13 failed stereo projection. These mutually exclusive first-failure categories refer to rows, not unique lost landmarks. At 3→4, 62 prior IDs became 37. Twelve lacked an initial temporal match, two failed temporal filtering, four lacked a right match, one failed the 2 m spatial test and six lost export on conflicting identities.

### Why 37 became four

Classify each prior ID by the furthest stage reached by any source stereo neighbor, including changed indices. All individual alternatives and association attempt indices are in audit/prior.csv.

|Edge|Losses|Attribution|
|---|---:|---|
|4→5|9|2 no initial temporal match, 1 no right match, 2 spatial, 4 export conflicts|
|5→6|13|6 no initial temporal match, 1 no right match, 2 spatial, 3 rigid, 1 map projection|
|6→7|2|1 no initial temporal match, 1 export conflict|
|7→8|4|1 no initial temporal match, 1 spatial, 2 export conflicts|
|8→9|2|2 rigid|
|9→10|1|1 no initial temporal match|
|10→11|2|1 no initial temporal match, 1 export conflict|

Of these 33, 27 still projected inside both images with some nearby stereo observation at loss. Six projected outside. Proximity cannot verify physical identity, occlusion or continued visibility. The 32 pre-map losses need no hypothesis of a broken map lookup. Production Phase 4A only transfers from the previous frame. An active graph ID cannot resume automatically after a missed edge.

At 10→11 landmark 166 had nine source-neighbor features and none passed initial temporal matching. Landmark 78 had three neighbors. One lacked an initial match, one lacked target stereo, and 9302→9530 reached validated PnP but failed temporal uniqueness. The survivors were 92, 115, 148 and 155. Across all edges, 196 original IDs stopped transferring. Their mutually exclusive losses were 68 missing initial temporal match, 10 temporal filter, 36 missing right match, one triangulation, one missing source stereo neighbor, 21 spatial, 36 rigid, 14 export conflicts, eight map geometry and one target duplicate. No final descriptor-distance or PnP-only loss of an entire prior identity was found. Raw nearest-neighbor distances before the initial ratio filter were not captured.

## Capacity, keyframes and constraint history

Seeds are requested after duplicate/identity suppression and before keyframe insertion. The initial source uses 683 exports, 183 source duplicates and 500 seed calls. Later target promotion details are below. Frames 1, 5, 7 and 10 were not promoted and admitted no seeds. Coverage trigger is below 60%, pixel trigger at least 20 px. Neither angle nor gap triggered.

|Frame / key|Trigger|Calls|Capacity rejects|Other rejects|Admit|Retire|Active before → after|Shared with each earlier window key|Window observations|
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
|0 / 0|Initial|500|300|0|200|0|0 → 200|—|200|
|2 / 1|Coverage, pixels|465|464|1|0|0|200 → 200|109|309|
|3 / 2|Coverage|479|477|2|0|0|200 → 200|62|371|
|4 / 3|Coverage|669|669|0|0|0|200 → 200|37|408|
|6 / 4|Coverage|460|460|0|0|0|200 → 200|15|423|
|9 / 5|Pixels|664|663|1|0|91|200 → 109|7|230|
|11 / 6|Pixels|607|514|2|91|47|109 → 153|4|216|

3,844 seed calls = 291 admitted + 3,547 capacity + four stereo projection + two duplicate-landmark rejects. The oldest key is fixed. The five committed solves had 109, 62, 37, 15 and seven shared IDs. Keys 0 and 1 expired at frames 9 and 11. Retirement affected only IDs with zero remaining active observations. All 138 retired IDs retain their historical references. No new seed displaced a live track. The last window [2,3,4,5,6] still had four graph links to the newest key, below the six required to extend the anchored supported set. The 91 new IDs had a single observing keyframe. The mapped status counts 95 tracked IDs and is insufficient to infer BA eligibility. The actual BA check correctly refused to run LM.

## One isolated capacity-order diagnostic

Use the original frame 9 post-eviction, pre-optimization active map. Reconsider only the 663 capacity rejects, in recorded order. Use original duplicate and stereo checks and the cap of 200. Of these, 91 fit, 139 then hit duplicate pixels, two hit duplicate landmarks and 431 still hit capacity. Keep the observed frame 9 anchor-relative coordinates through its recorded pose update. Use the original transferred IDs and all original exported rows in order on edges 9→10 and 10→11, with unchanged recorded camera poses. Simulated IDs 200–290 occupy a separate namespace from actual frame 11 births.

|Frame|Original transfers retained|Additional eligible|Total eligible|
|---|---:|---:|---:|
|10|6/6|49|55|
|11|4/4|28|32|

With the original schedule, key 5 still has seven older links. The newest key would have 32 shared candidates, passing the count and non-collinearity checks. No additional fit or optimization took place. Eligibility does not verify these tracks physically. 63 of 91 potential seeds did not transfer twice. A live test could change selection immediately. In particular 55/98 coverage at frame 10 is below 60%, unlike the original 6/7. Frozen-schedule results cannot forecast a live BA commit or trajectory accuracy.

## Tests and reproduction

Full pytest 254 passed, 35 subtests passed, one Windows working-set skip, 14 warnings. New tests verify seed-before-eviction under saturation, stable IDs across window changes, duplicate/stale IDs, active reference counts, insufficient support despite multiple seeds and suppressed empty updates. Existing recovery and real replay cover recovered transfers. Production diff empty.

In the Linux checkout activate .venv. D is /home/ihita/projects/kit04_ba_wsl_v1 and O is /home/ihita/projects/kit04_attrition_v1. The capture command below documents the one completed replay. Do not repeat it. For offline regeneration use new output directories.

```sh
python -m tools.kitti_attrition_capture "$D/run" "$O/replay"
python -m tools.kitti_attrition "$D/run" "$O/replay" "$O/audit"
python -m tools.kitti_attrition_order "$D/run" "$O/replay" "$O/audit" "$O/order"
python -m tools.kitti_attrition_checks "$D/run" "$O/replay" "$O/audit" "$O/checks"
python -m tools.kitti_attrition_plot "$O"
python -m pytest -q -rs
(cd "$O" && sha256sum -c SHA256SUMS)
```

replay/edgeNN.npz contains JSON record bytes, per-eye keypoints, triangulations, indices and stereo matches. audit/landmarks.csv gives births, observations, historical refs and final states. audit/lifecycle.csv gives post-update membership and pre-update projection checks. audit/association_rows.csv and prior.csv separate row and landmark losses. checks/observations.csv contains every observed stereo identity. checks/ledger.csv reconciles seed skips, retirements and post-update projections. order/recovery.csv and export_losses.csv detail all recovered inlier filters. order/simulated_seeds.csv and support.json contain the conditional accounting. The original config and protocol remain in D.

## One next action, subject to separate authorization

Test an opt-in seed budget that accounts for IDs losing their last window reference on an already decided promotion, protecting every transferred ID. Keep the same cap, duplicate rules, observation order, keyframe triggers and six-link safety checks. Use the existing 0–40 scope with live scheduling. Require 40 continuous edges with identical VO, no unsupported or rejected BA update, at least six shared non-collinear landmarks per solve, and no cap violation. Against frozen VO on identical frames require at least 5% lower retrospective ATE or withheld median, with no more than 5% regression in either online or retrospective ATE, endpoint errors, both RPEs or common held median and RMSE under the original WSL plan. No policy implemented or promoted.
