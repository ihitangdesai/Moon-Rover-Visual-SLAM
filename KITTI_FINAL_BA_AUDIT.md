# KITTI 04 final local BA audit

**B — Measured optimization trade-off. Keep opt-in local BA research-only and retain recovery-enabled pure VO as the accuracy baseline.** No implementation defect demonstrated. The data identify how the position error arises, without identifying a unique physical source of pixel or depth uncertainty.

## Evidence and boundaries

Frames 0–40, 54.89188 reference metres. Original checkpoint 789fc6e8db3efa58c92e9cfc4a313fc04725d91c. Audit plan and reconstruction committed at 29f891e. The 74 upstream checksums passed. Original seal 6a65bb157ecf86cb288b0e05ce6a8966c4410ca5be5aa6b44a93010b88f189cd. All poses and scores below use the original archived predictions. The 40 unchanged VO steps (31 native, nine recovered) integrate on the right. No new feature extraction, tracking, selection, reference-based fitting or other sequence.

One chronological numerical reconstruction supplied missing point coordinates and per-factor residuals. Initial keyframe from attrition edge 00 (hash checked, first associations, timestamps and transforms matched, initial XYZ exact), later births from original stereo pixels and original manual triangulation. Replay retained original IDs, associations, active windows and optimizer. All 31 decisions, graphs, iteration counts and nine non-updates matched. Only one complete optimizer summary was bit-identical excluding runtime. Remaining numerical fields passed 1e-8 absolute/relative checks, maximum online matrix element discrepancy 1.47e-11. Reconstructed landmarks are conditional on that replay, not direct historical XYZ dumps. State seal ae2d601677313bce0f71afc0d568f3555f977747c598cdb78e50e32169bb850e. Reference scoring ran separately after sealing.

## Independent trajectory check

Initial alignment only. The 41 archived references exactly match original rows after the established SVD removal of decimal rotation rounding and initial anchoring. Translation RPE uses the norm of relative translation differences in the source camera. Trace-based SO(3) checks agreed with matrix-log magnitudes. All trajectories connected.

| Estimate | Path m | Translation RPE mm | Rotation RPE deg | Position ATE m | End m | End deg |
|---|---:|---:|---:|---:|---:|---:|
| VO |55.71704|30.9018|0.069715|0.495249|0.866356|2.010974|
| BA online |55.98656|46.8418|0.071392|0.681696|1.112195|0.612458|
| BA retrospective |55.98527|39.1702|0.064116|0.691978|1.112195|0.612458|

For camera-to-initial pose T, local correction is inverse(pre) times post. poses.csv gives log rotation in degrees and translation of that right correction in the pre-update camera, plus direct initial-frame displacement. No Euler subtraction. Each new pose before BA equals the preceding online pose times the VO step. Every history entry matched its revised anchor times the original relative VO motion from that anchor. The fixed oldest key and earlier poses stayed fixed during each solve. Retrospective revision moved positions by 0.03507 m RMS versus online, with zero endpoint change. The regression already exists online.

### Ordered attribution

For paths X and Y, let R be each previous camera orientation and t its local next-camera translation. Sum (Ry−Rx) tx first, then Ry (ty−tx). Their sum exactly reconstructs Y minus X at each frame. Signed endpoint vectors in initial optical axes (right, down, forward), metres. RMS columns are trajectory RMS norms of the two contributions over 41 poses.

| X to Y | Orientation contribution | Translation contribution | Total | RMS R / T |
|---|---|---|---|---|
| GT to VO | +.34249 −.63128 −.01625 | −.30661 +.34129 +.83184 | +.03588 −.28999 +.81559 | .34047 / .56840 |
| GT to retrospective | −.07024 −.19979 −.00387 | −.15130 +.11919 +1.09079 | −.22154 −.08061 +1.08692 | .09616 / .69099 |
| VO to retrospective | −.42134 +.43445 +.00796 | +.16392 −.22507 +.26337 | −.25742 +.20938 +.27133 | .30427 / .30857 |
| VO to online | −.41673 +.43904 +.00807 | +.15931 −.22965 +.26326 | −.25742 +.20938 +.27133 | .30329 / .30000 |

Holding reference translations fixed, the orientation-induced endpoint norm falls from 0.71838 to 0.21181 m. Reversing decomposition order gives 0.72700 to 0.21461 m. Translation-induced endpoint norm increases from 0.94998 to 1.10766 m. Cancellation matters. In ATE squared, the mean twice-dot-product of orientation and translation terms changes from −0.19373 to −0.00788 m². Better orientation removes much of the lateral cancellation while translation adds forward error. Scalar norms cannot be added.

Independently telescope the online corrections. Each contributes its immediate world displacement plus (Rpost−Rpre) times the remaining original VO displacement expressed in the update camera. This sums to the observed difference at every subsequent frame. The future term is the orientation propagation already counted above. Of +271.33 mm extra forward endpoint error, +263.26 mm comes directly from shifts and +8.07 mm from propagation. No hidden reanchoring required.

### Update concentration and geometry

Immediate position error grew in 21/31 updates. The four successive ten-edge blocks added +26.28, +105.17, +88.23 and +43.59 mm of immediate Z. Retrospective position errors at frames 10/20/30/40 were .37954/.59911/.89477/1.11220 m versus .28619/.44844/.59981/.86636 m for VO. Drift is sustained with large individual jumps. The five largest instantaneous increases contributed +280.32 mm Z, partly offset elsewhere, including −75.96 mm at frame 10. These are descriptive rankings, not an alternative trajectory.

| Frame | Window frames | Error increase mm | Z shift mm | Shared | Median Z m | Training RMS px before → after | Incoming held P90 px before → after |
|---:|---|---:|---:|---:|---:|---|---|
|11|4 6 9 10 11|87.9|89.8|58|32.10|.513 → .411|.802 → .869|
|12|6 9 10 11 12|64.8|66.0|49|34.94|.520 → .437|.974 → .951|
|14|10 11 12 13 14|47.7|47.8|31|26.66|.487 → .432|1.271 → 2.169|
|6|0 2 3 4 6|39.9|39.0|15|37.52|.505 → .466|2.036 → 3.192|
|33|26 28 30 32 33|38.7|37.7|26|23.59|.459 → .406|1.686 → 1.920|

Newest shared observations, medians across these five versus other 26 updates. Median depth 32.10 vs 23.02 m, P90 depth 48.41 vs 42.46 m, age 4 vs 2 frames, support 31 vs 38.5, occupied 6×4 image cells 11 vs 12. Left reprojection median before/after .640/.387 vs .571/.327 px. Birth left-bearing discrepancy .095 vs .136 px and signed vertical stereo difference +.039 vs +.114 px. No distinctive excess initial bearing discrepancy. Some harmful updates had ample support. Depth and coverage are plausible sensitivities, confounded by time and overlapping windows. No physical calibration defect established.

All 31 graphs connected to the equality anchor, minimum newest shared support seven. Independent stereo projections used inverse left pose and right projection offset −379.8145 px·m, f=707.0912 px. Per-eye norm Huber 1.345 at sigma 1 reproduced both objectives and training RMS in every window. No exclusions. Across 22,052 eye factors (overlapping windows), median/P90/RMS fell from .29059/.77385/.50992 to .27587/.67162/.42149 px. Across 6,200 landmark updates to 1,122 IDs, median/P90 displacement .03861/.68758 m. Nine shifts exceeded 10 m. Maximum 260.40 m at frame 9, ID 161, one remaining stereo view at frame 2, disparity .78735 px, depth 224.02 → 481.93 m. This weak depth constraint did not link cameras. It cannot establish the cause of pose bias. All factor depths remained positive.

## Independent image prediction

All 3,756 archived tracks per route project with positive depth. Original fixed spatial exclusion and LK observations reused. Recomputed residuals agree with the archive. No threshold filtering. Above 8 px is a diagnostic count. These measurements share imagery and stereo assumptions.

| Route | Median px | P90 px | RMSE px | Above 8 | Above pooled VO P90 |
|---|---:|---:|---:|---:|---:|
| VO |.466901|1.552729|3.522858|24|376|
| Online |.515396|1.849726|3.581391|22|487|
| Retrospective |.462761|1.650819|3.542630|25|421|

Retrospective P90 worsened on 21 edges, improved on ten, tied on nine (1e-8 px). Biggest increases at targets 26, 6 and 17 (+1.6744, +.8799, +.7889 px). Targets 26, 14 and 17 explain 22 of the net 45 extra exceedances. Every leave-one-edge-out pooled P90 difference stayed positive (+.08530 to +.11546 px). The tail regression is distributed with concentrations. Lower training loss and the slight held median improvement coexist with worse physical position and a 6.32% worse held P90. The original gate remains failed.

## Reproduction

From Linux repository with .venv active. Use the existing sealed states for analysis. The one-time reconstruction command is recorded for provenance only. It refuses an existing destination.

```bash
P=$HOME/projects/kit04_eviction_v1
Q=$HOME/projects/kit04_final_audit_v1
(cd "$P" && sha256sum --quiet -c SHA256SUMS)
# Already completed once, do not repeat
# python -m tools.kitti_ba_reconstruct "$P/run" "$HOME/projects/kit04_attrition_v1/replay/edge00.npz" "$Q/states"
T=$(mktemp -d)
python -m tools.kitti_ba_attribution "$P" "$Q/states" "$T/results"
python -m tools.kitti_ba_summary "$T/results"
python -m tools.kitti_ba_crosscheck "$P" "$T"
python -m tools.kitti_ba_factor_checks
python -m pytest -q -rs
```

Results directory contains updates (31), poses (149 keyframe revisions), points, factors (signed predicted minus measured pixels), components (both orders), motion, held (120 edge rows), revisions (154 affected-window edge evaluations), metrics JSON. State files include full coordinates and pixel identities. Five standalone synthetic factor tests passed, maximum absolute Jacobian differences 5.81e-8 left and 3.23e-8 right. Exact solution position moved 1.16e-15 m. Full suite 266 passed, 35 subtests passed, one Windows working-set skip and 14 warnings. New tests cover noncommuting propagation, attribution order, rotated translation, Pose3 and stereo signs and negative depth. No production change or extended experiment.
