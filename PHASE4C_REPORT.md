# Phase 4C: local map stability and adoption decision

## Decision

The capacity defect and inadequate BA acceptance contract are reproduced and
corrected in an **opt-in** implementation. The full GTSAM suite passes 131/131.
Useful support improves substantially, but predictive quality does not justify
promoting the combined policy. Keep pure VO and Phase 4A unchanged, retain
tracking-only as a separate research control, and do not start global loop
closure yet. Local prediction quality remains an unmet adoption criterion.

Phase 4C is an evidence-complete bounded experiment, not a claim that local SLAM
accuracy or general stability has been solved. No camera/body extrinsic, timing
offset, heading correction, smoothing or GT factor was introduced.

## Checkpoint, scope and evidence locations

Started from verified clean `98348e1f72d46881489da161d1bb4566f9466229`,
branch `phase4b-map-tracking`; created `phase4c-local-stability`.
The final source commit is recorded in `checkpoint.json` alongside this report's
external copy after committing (avoids a self-referential commit hash).

Repository root R:
`C:\Users\ihita\Downloads\Moon-Rover-Visual-SLAM-fix-trajectory-frame-alignment\Moon-Rover-Visual-SLAM-fix-trajectory-frame-alignment`

Artifact parent V:
`C:\Users\ihita\.codex\visualizations\2026\10\26\01a17a40-6737-72e1-8280-1a7ebd0d08c1`

New output O: `V\phase4c_20261029` (V expanded above).
Old controls: `V\phase4a_20261028` and `V\phase4b_20261029`.
`E:\LuSNAR` and `E:\slam_analysis` were not modified.

All 74 input pairs were successfully processed by the original frontend; no
failed pairs were removed. Fifty pairs reused prior image/correspondence captures.
Twenty-four pairs were freshly extracted before testing the candidate. New
validation intervals were frozen in `O\heldout_plan.json` and `O\preselection.txt`
before candidate errors were inspected: 350+12 and 1000+12, nonoverlapping fixed
middle/late indices, not chosen by VO performance. No held-out threshold tuning.
Separate two-pair actual-image candidate and pure-VO checks also completed.

Manual triangulation, seed 42, one OpenCV thread, fixed calibration and original
Phase 3C frontend throughout; no graph/loop-closure frontend backend. Local BA
alone uses GTSAM. Per-run provenance includes source snapshots and hashes;
captures retain image hashes and exact timestamp/image identities.

## Confirmed causes and what is not established

1. **Graph retention consumed tracking capacity.** `_seed` used all active graph
   landmarks against a 200-point cap. Points still represented in older window
   observations occupied slots even after their tracks disappeared. Sparse
   keyframes slowed eviction, making this interaction worse. The deterministic
   200-retained/37-tracked case leaves 37 tracks under the legacy policy; the
   corrected policy admits 163 valid new points and maintains 200 tracks while
   preserving all old IDs/history. This does not prove those new tracks are as
   informative as mature landmarks.
2. **Six noncollinear shared points plus training residual reduction was an
   inadequate BA validation contract.** It allowed frame 207's 0.354747-degree
   correction despite map-PnP rejection. The old code did not assess joint pose/
   point information or reserve current measurements for validation. Rejection
   of this update is now explicit when fitting and validation cannot both be
   supported. Its true physical orientation error remains unknown.
3. **Frame 207 is not a moving-anchor bug.** Reproductions below keep the anchor
   exactly fixed. Retaining the older frame/anchor barely changes the correction.
   This rules out the tested boundary transition as its primary explanation,
   not every possible boundary effect in a longer run.
4. **More current support does not imply a more predictive map.** The corrected
   candidate creates many short tracks, consumes more resources, and remains
   worse than Phase 4A on paired prospective prediction. Independent pixel-noise
   assumptions, newborn-point influence and observation correlation remain
   plausible contributors; this phase does not causally isolate them.

## Lifecycle and frame contracts

All poses remain `^S T_CL`, mapping left optical camera coordinates into the
connected segment reference S. Landmarks are in S, metres. Right projection is
through the existing full `^CL T_CR`; stereo intrinsics/skew are unchanged.
Segments do not share pose constraints or landmarks across lost tracking.

Graph membership (`active`/`retired`) is distinct from tracking state:

| Tracking state | Meaning | Consumes 200 tracking/seeding slots? |
|---|---|---|
| eligible | Currently accepted observation or valid current seed | Yes |
| dormant | Retained graph point, no accepted current observation | No |
| archived | No active observation in the bounded window; retained provenance | No |

`last_seen_image_id`, `missed_frames` and visibility status record history.
Positive depth alone is labelled `positive_depth_unobserved`, not asserted to be
in the image or actually visible. Dormancy does not delete an ID or claim physical
disappearance. No descriptor-only reacquisition is added. Duplicate suppression
still checks dormant active graph points. Rejected observations do not gain
identities through seeding fallback. Archived historical points are not globally
matched; a later revisit can create a new ID, which remains a limitation.

Only selected keyframes seed points. Accepted mature tracks are retained before
new seeds. Each keyframe has at most 200 observations, so a five-keyframe graph
contains at most 1,000 distinct points. Measured maximum was 622; eligible count
never exceeded 200. Historical keyframes/landmarks remain archived and grow with
sequence length: this is bounded optimization, not constant total memory.

The geometric keyframe rule itself was not retuned. Lifecycle-only,
information-only and original-keyframe controls isolate its interactions.
With adequate replenishment the geometric rule inserts more keyframes than D,
but fewer than one per image. Fewer keyframes alone is not an objective.

## BA information and transactional acceptance

Analytic stereo projection Jacobians use right-local pose increments
`[rotation radians, translation metres]`, full camera extrinsics and original
pixel coordinates. Translation columns are scaled by median landmark range.
The oldest window pose is exactly fixed. With Huber-weighted normal equations:

`S = H_pose,pose - H_pose,landmark H_landmark,landmark^-1 H_landmark,pose`.

Each 3x3 landmark block is eliminated; inversion of the full reduced pose
matrix retains cross-pose correlations. It does not pretend that optimized
landmarks are fixed known points. Independent finite-difference Jacobian and
full jointly assembled covariance tests agree. Spectrum/rank, conditioning,
per-pose marginal blocks, nominal rotational/translational deviations and shared
support are saved in each guarded BA result.

Before examining frame-207 information, the acceptance budget was fixed at the
existing 3px projection gate: focal length times the largest nominal component
standard deviation (rotation or translation/range) must be <=3 for every variable
pose, with full-rank reduced information. It is a componentwise local adequacy
diagnostic, not a worst-case image displacement bound or calibrated posterior.
Assumptions: local linearization, independent nominal 1px noise, robust weights
held at the solution, and exact conditional anchor. Correlated feature errors,
past-anchor uncertainty and model error are not represented.

**This information gate alone does not reject frame 207**: its score is about
1.91px. The threshold was not tightened to force rejection.

The separate validation contract reserves every fifth newest-keyframe observation
of an older landmark before fitting. At least two are required, and remaining
fit observations must still meet the existing six-shared-point connectivity
condition. Reserved stereo prediction median must be <=3px and p90 <=6px, the
existing map-tracker gates. Information uses fit factors only. Six shared points
cannot support both fitting and validation. Reserved observations can be used in
a later window; this is withholding from this BA fit, not sensor independence.
The current pose initializer already uses frontend/current-image information.

All optimized poses, landmarks and observation masks remain staged until every
check passes. Rejection preserves pre-BA state atomically. It does not undo a
valid VO/map-tracking update or keyframe insertion preceding the BA call.
Accepted state propagates to current and anchored non-keyframe poses through
the existing tested contract. No correction-magnitude or GT-motion threshold.

## Frame-207 reproduction and boundary controls

The same saved pre-207 D state and current measurements were deep-copied:

| Control | Newest rotation correction (degrees) | Outcome |
|---|---:|---|
| Original rolling 5, anchor 1 | 0.354747020 | Accepted |
| Retain 6, anchor 0 | 0.355611669 | Accepted |
| Retain same 6, anchor 1 | 0.355757800 | Accepted |
| Original rolling 5 plus guarded BA | 0 | Rejected: insufficient_validation_support |

Anchor matrix change is zero in all controls. Evidence:
`O\boundary_before`, `O\boundary_after` and their logs.

Replaying E from the interval start is a different controlled comparison: at
207 it has 103 independent map candidates, 200 retained current tracks, 20
reserved observations, information score 0.457px and an accepted 0.022934-degree
BA correction. D has 6 candidates, map fallback and 0.354747 degrees. E's smaller
correction follows a changed support history; it is not evidence of a standalone
guard suppressing the same well-supported optimization.

Independent synthetic five-transition tests use known 0.15rad rotations per step,
window size 3, and recover proper poses with accepted BA as keys enter/leave.
Gauge/reference invariance and current-pose propagation tests pass. Long-term
boundary stability beyond these short windows is not established.

## Tests and synthetic truth

Baseline: **119/119 passing** before changes, `O\baseline_tests.log`.
Final GTSAM: **131/131 passing**, 0 failures, 0 skipped, 17.179s,
`O\full_tests_gtsam.log`.
No-GTSAM Python 3.10 environment: **111 passed, 20 skipped**, 0 failed,
131 discovered, 10.198s, `O\full_tests_manual.log`. GTSAM-dependent tests are
unavailable there; they ran in the primary environment.

Twelve added tests cover starvation, dormant duplicates, archive/window bounds,
stationary/translation sparse-keyframe support, analytic Jacobians, full joint
covariance equivalence, world-reference invariance, six-shared rejection,
synthetic noisy truth, corrupt withheld observations, large rotations/window
transitions and weak geometry with atomic rollback.

Before-fix evidence is retained in `before_fixes.log` (two failures). An initial
synthetic replacement fixture accidentally overlapped ten old features and was
corrected to disjoint points; `after_fixes.log` retains that fixture failure.
No online threshold was changed to fix the fixture. Later focused/full runs pass.

Guarded noisy synthetic scene, 40 points/3 keyframes:

| Metric | Initial | Accepted guarded BA |
|---|---:|---:|
| Landmark RMSE against independent truth, m | 0.045962 | 0.027753 |
| Pose translation RMSE against truth, m | 0.041195 | 0.003480 |
| Fit stereo reprojection RMS, px | 5.370749 | 0.170546 |

Eight reserved observations: median 0.226054px, p90 0.511996px. Prior Phase 4A
unused-camera truth tests also still pass. Synthetic accuracy does not establish
real rover accuracy. Full results: `O\completion_evidence.json`.

## Real comparison: coverage, keyframes and rotation

A=pure VO, B=Phase 4A, C=Phase 4B tracking-only, D=Phase 4B combined,
E=Phase 4C combined. Every configuration retains all attempted pose identities.
All 74 frontend pairs succeed; no disconnected segment arises in these runs.
Failure/segment semantics are tested synthetically, not exercised by these images.

| Interval (start+count) | D map accepted | E map accepted | B/C KFs | D KFs | E KFs | E BA commits |
|---|---:|---:|---:|---:|---:|---:|
| translation 709+6 | 6/6 | 6/6 | 7 | 3 | 4 | 3 |
| longer 750+20 | 12/20 | 20/20 | 21 | 14 | 19 | 18 |
| prior rotation 574+12 | 6/12 | 12/12 | 13 | 6 | 11 | 10 |
| prior sustained 200+12 | 6/12 | 12/12 | 13 | 9 | 12 | 11 |
| NEW middle 350+12 | 7/12 | 12/12 | 13 | 6 | 10 | 9 |
| NEW late 1000+12 | 8/12 | 12/12 | 13 | 8 | 11 | 10 |

C and E accept **74/74 map estimates, zero VO fallbacks**. D accepts **45/74**
with **29 explicit VO fallbacks** (30/50 +15/24). B/A do not request map tracking.
B/C commit 74 BAs; D commits 37/40 attempts, rejects three insufficient-support
updates; E commits 61/61 attempts, with 13 non-keyframes. E's BA rejection logic
is exercised by synthetic/counterfactual tests; no E real BA in this sample is
rejected. Do not describe skipped BA calls as failures or as stability gains.

RMSE of **per-step rotation-angle magnitude difference**, degrees. This is an
extrinsic-rotation-invariant scalar diagnostic, **not full rotational RPE**:

| Interval | A VO | B Phase4A | C tracking | D combined | E candidate |
|---|---:|---:|---:|---:|---:|
| translation | .052189 | .048711 | .048711 | .056071 | .058170 |
| longer | .052528 | .046310 | .045950 | .060158 | .052739 |
| prior rotation | .045868 | .050233 | .049725 | .063506 | .049671 |
| prior sustained | .036603 | .043539 | .045921 | .124368 | .033421 |
| NEW middle | .049431 | .048875 | .048661 | .071626 | .055526 |
| NEW late | .052485 | .053284 | .053773 | .063862 | .054901 |

E improves five of six intervals over D, worsens translation, and is worse than
B/C and VO on both new held-out intervals. The strong prior-sustained improvement
does not generalize into an overall accuracy claim. Plots show individual and
composed rotation magnitudes, support and BA corrections; no orientation-axis
alignment or trajectory fitting is applied.

Camera-origin accumulated path / endpoint displacement, metres:

| Interval | A | B | C | D | E |
|---|---|---|---|---|---|
| translation | 1.082713 / 1.082698 | 1.082439 / 1.082383 | 1.082439 / 1.082383 | 1.081436 / 1.081399 | 1.082593 / 1.082570 |
| longer | 5.173675 / 5.140392 | 5.172342 / 5.138711 | 5.173010 / 5.139403 | 5.169462 / 5.133165 | 5.166049 / 5.132989 |
| prior rotation | 3.370012 / 3.358563 | 3.364468 / 3.353386 | 3.365080 / 3.353943 | 3.354000 / 3.342946 | 3.367582 / 3.356219 |
| prior sustained | 3.268724 / 3.268701 | 3.265763 / 3.265682 | 3.265303 / 3.265208 | 3.256668 / 3.256165 | 3.264067 / 3.264044 |
| NEW middle | 2.674171 / 2.669311 | 2.671614 / 2.666773 | 2.671457 / 2.666617 | 2.664866 / 2.659694 | 2.673857 / 2.668905 |
| NEW late | 3.142239 / 3.138912 | 3.139076 / 3.135714 | 3.138645 / 3.135281 | 3.136975 / 3.133346 | 3.137089 / 3.133567 |

GT body-origin paths are retained separately in JSON, not interpreted as
same-origin camera translation accuracy. Mounting lever arm is unresolved.

## Prospective prediction and ablations

Pixels are predicted before current map updates using the previous map and the
same current VO increment. Associations use source observations; paired methods
are evaluated on their common eligible correspondences. Current pixels were not
in the preceding BA, but the VO increment and frontend filtering use current
images. This is a **conditional map prediction check**, not independent future
motion prediction or entirely unseen sensor data. No target residual is used to
select the paired subset. Different comparisons have different common support.

| Interval | E/B common points | E RMS px | B RMS px | E/D common points | E RMS px | D RMS px |
|---|---:|---:|---:|---:|---:|---:|
| translation | 51 | .947610 | .727032 | 294 | 1.033579 | 1.043934 |
| longer | 264 | 1.123182 | .975860 | 539 | 1.180105 | 1.169650 |
| prior rotation | 119 | .995117 | .817430 | 336 | 1.166763 | 1.166345 |
| prior sustained | 149 | 1.177402 | 1.059851 | 307 | 1.457433 | 1.403757 |
| NEW middle | 170 | .913839 | .792609 | 381 | 1.092556 | 1.078918 |
| NEW late | 171 | 1.218703 | 1.092518 | 378 | 1.158923 | 1.206527 |

Zero invalid projections in these paired sets. Coverage is reported rather than
silently expanding a claim to all image points. E is worse than B on all six and
worse than D on four; E/C also remains worse on both new intervals. Lower BA fit
residual does not imply predictive improvement.

Diagnostic ablations (all other inputs fixed), scalar angle RMSE:

| Policy | Translation / map accepted | Longer / map accepted |
|---|---|---|
| D unchanged | .056071 / 6 | .060158 / 12 |
| D + lifecycle only | .054710 / 6 | .053132 / 20 |
| D + guarded BA only | .060555 / 6 | .063290 / 11 |
| E both | .058170 / 6 | .052739 / 20 |
| E with original keyframes | .055198 / 6 | .056085 / 20 |

Lifecycle, rather than the information guard alone, restores support. The guard
does not independently improve these rotation diagnostics. Reverting the
keyframe policy changes the tradeoff, not a uniformly better result; no new
default is selected after observing these values.

## Lifetime, capacity and performance

E median current tracks: 194.5 in translation, 200 in every other interval.
D medians: 59, 38.5, 22.5, 35.5, 28, 37 respectively. E creates 499, 1886, 1165,
1273, 1077, 1151 IDs; B creates 200, 559, 376, 370, 351, 361. E median tracked-frame
count is 2 in translation and 1 elsewhere, versus B's 3-6. Newborns start with
zero tracked-frame increments. This is much greater turnover, not evidence of
longer-lived landmarks. Full distributions, observations and per-frame new-seed
counts are in JSON/CSV. E total stereo-observation counts are 800, 3800, 2200,
2400, 2000, 2200. Accepted BA fit RMS decreases in every interval; for NEW middle
the median is .533766→.456589px and NEW late .562575→.494251px, despite worse
prospective prediction.

Mapping replay median seconds/pair:

| Interval | B | C | D | E |
|---|---:|---:|---:|---:|
| translation | .801 | .929 | .560 | 1.772 |
| longer | .894 | .984 | .856 | 4.110 |
| prior rotation | .936 | 1.091 | .530 | 4.373 |
| prior sustained | 1.014 | 1.094 | .942 | 5.079 |
| NEW middle | 1.097 | 1.293 | .718 | 4.578 |
| NEW late | 1.108 | 1.226 | 1.008 | 4.475 |

Separate comparison processes overlapped, so these are measured elapsed costs,
not a controlled speedup benchmark. More graph points increase both projection
work and optimization/information cost. Whole multi-policy process peak working
sets: diagnostic 292,122,624 bytes, prior validation 278,212,608, new validation
281,247,744; these are not per-policy memory figures.

Sequential actual-image two-pair runs: E 14.794/10.488s versus VO 13.126/8.512s;
max sampled working sets 305,586,176 versus 283,594,752 bytes. These include
extraction/cache warmup and the mapping runner's no-BA shadow diagnostic, and
are too short to establish sustained throughput. No full Moon_1 run is claimed.

## Compatibility and exact changed sources

`O\completion_evidence.json` verifies snapshots, capacity bounds, exact finalized
B/D controls on all 50 prior pairs, C on the prior 26 diagnostic pairs, and B
against the fresh 24-pair capture. An initial comparison against capture-time
Phase 4A poses differed because those raw captures predate its final association
repair; comparing to `phase4a_20261028\final_replay_v2` resolves this exactly.
Raw observations remain valid inputs. The new verifier also needed the old
frozen-VO schema's `pose` field instead of `vo_pose`; neither issue changed an
estimator. Actual-image E equals E replay and raw VO equals frozen VO on two
pairs, with exact image/timestamp hashes. Original estimator files are unchanged.

Paths below are relative to the exact repository root R above:

| File/function | Change |
|---|---|
| `visual_slam/local_mapping.py:57` Landmark; `:82` MapConfig | Lifecycle metadata; two default-false feature flags |
| `visual_slam/local_mapping.py:162` `_seed`; `:178` `_refresh_tracking_eligibility` | Separate seed slots from graph retention; retain dormant identity |
| `visual_slam/local_mapping.py:194` `_add_keyframe`; `:215` `consume` | Archive transitions, refresh before seeding, post-BA rejected-observation handling and reporting |
| `visual_slam/ba_information.py:14` `projection_jacobians`; `:29` `reduced_pose_information` | Analytic stereo Jacobians and joint Schur information |
| `visual_slam/local_ba.py:17` `optimize` | Reserved observations, reduced-information and predictive gates, before atomic commit |
| `tools/run_local_mapping.py` | Explicit `--mapping-policy phase4c`; VO/default mapping unchanged |
| `tests/test_local_stability.py` | Twelve deterministic regressions |
| `tools/diagnose_ba_boundary.py` | Saved-state frame-207 counterfactuals |
| `tools/compare_local_stability.py` | Controlled policies, paired predictions, source provenance and memory |
| `tools/report_local_stability.py` | Offline A-E metrics, per-pair CSVs and labelled plots |
| `tools/verify_local_stability_results.py` | Finalized-control equality, source checks, image integration and synthetic truth artifact |
| `PHASE4C_ARCHITECTURE.md`, `PHASE4C_REPORT.md` | Frozen design and evidence/adoption record |

## Reproduction and artifact index

Primary environment: `C:\Users\ihita\anaconda3\envs\moon-slam-gtsam`,
Python 3.11.18, GTSAM 4.3.0, NumPy 2.4.6, OpenCV 5.0, SciPy 1.17.1.
Alternative no-GTSAM environment `moon_slam`: Python 3.10.18, NumPy 2.2.6,
OpenCV 4.12, SciPy 1.15.3. No environment installation/change in this phase.

From R in PowerShell (use NEW output names; tools refuse overwrite):

```powershell
$py='C:\Users\ihita\anaconda3\envs\moon-slam-gtsam\python.exe'
$env:PATH='C:\Users\ihita\anaconda3\envs\moon-slam-gtsam\Library\bin;'+$env:PATH
$v='C:\Users\ihita\.codex\visualizations\2026\10\26\01a17a40-6737-72e1-8280-1a7ebd0d08c1'
$o="$v\phase4c_20261029"
$env:MPLCONFIGDIR="$o\mpl"
& $py -m unittest discover -s tests -v
& $py tools/run_local_mapping.py --dataset E:\LuSNAR\Moon_1 --plan "$o\heldout_plan.json" --mode map_tracking --mapping-policy phase4c --output "$o\fresh_candidate_rerun"
& $py tools/compare_local_stability.py --captures "$o\heldout_captures" --output "$o\fresh_replay"
& $py tools/compare_local_stability.py --captures "$v\phase4a_20261028\smoke_mapping" "$v\phase4a_20261028\validation_mapping" --intervals translation_smoke longer_motion --policies phase4a tracking phase4b lifecycle information phase4c phase4c_original_keyframes --output "$o\fresh_ablation"
& $py tools/report_local_stability.py --comparisons "$o\diagnostic_comparison" "$o\prior_validation" "$o\new_validation" --dataset E:\LuSNAR\Moon_1 --output "$o\fresh_report"
```

Completed artifacts under O:

* `heldout_captures/`: fresh 24-pair measurements, full provenance and logs.
* `diagnostic_comparison/`: 26-pair seven-policy ablation, complete states.
* `prior_validation/`: 24 prior held-out pairs, B/C/D/E.
* `new_validation/`: 24 preregistered held-out pairs, B/C/D/E.
* `boundary_before/`, `boundary_after/`: identical-input frame-207 controls.
* `report/summary.json`, `report/comparison.csv`, `report/*_tracking.csv`:
  all metrics, complete associations, rejected/accepted statuses and timings.
* `report/*.png`: six reviewed-format diagnostic figures; no fabricated
  camera/body trajectory overlay.
* `image_integration/`, `pure_vo_check/`: completed actual-image checks.
* `completion_evidence.json`: control equality, bounded support, image hashes,
  runtime and guarded synthetic truth. Verification tool refuses to overwrite it.
* Test/experiment `*.log`, design/source snapshots and final `checkpoint.json`.

## Remaining limits and next engineering stage

Physical mounting/lever arm and rendering/physics/GT synchronization remain
external blockers. Body-frame ATE, translational RPE, full rotational RPE and
physical heading accuracy are unavailable; scalar rotation magnitudes alone
cannot determine signed orientation drift. No scale fit or GT-based calibration.

The candidate repairs a state-management problem, but its larger pool of young
landmarks has not passed predictive adoption criteria. Next work should be a
small, independently validated **landmark maturation and retention** experiment:
separate tentative seeds from mature multi-view support, retain informative old
tracks within a fixed compute budget, and assess their effect on subsequent
unfitted observations. First measure age-conditioned prediction error and
information contribution from these saved observations; do not assume age alone
is quality. Compare one lifecycle/quality change at a time against B/C and the
current E, with fresh held-out intervals. Investigate correlated observations
before interpreting nominal covariance as confidence. Retained-information or
marginalization changes need separate gauge/boundary truth tests.

Do not add global loop closure now. It cannot establish the missing local
measurement quality or physical calibration. Keep the stronger established
baseline while this opt-in implementation and its regressions remain available
for reproducible research. No additional speculative policies were implemented.

## Final checkpoint review and explicit go/no-go

The final resumption reviewed saved results rather than rerunning extraction.
The complete GTSAM suite was rerun; its result is in
`O\final_checkpoint_tests_gtsam.log`. A reporting correction marks eligible and
dormant counts **unavailable** for B/C/D, which do not implement these lifecycle
states. Their default metadata must not be interpreted as measured eligibility.
The updated, non-overwriting report is `O\report_final_saved_metadata`; the earlier report is
retained. Graph-retained/retired counts and actual track support remain measurable
for all map configurations. A has no map, keyframes or BA, so those fields are
not applicable, not tracking failures. Per-policy memory is unavailable for
the concurrent replay comparisons; measured process totals are labelled above.

Final E lifecycle counts (the graph-retained column is eligible + dormant):

| Interval | Eligible | Dormant | Graph-retained | Archived |
|---|---:|---:|---:|---:|
| translation | 134 | 365 | 499 | 0 |
| longer | 200 | 356 | 556 | 1330 |
| prior rotation | 200 | 361 | 561 | 604 |
| prior sustained | 200 | 357 | 557 | 716 |
| NEW middle | 200 | 390 | 590 | 487 |
| NEW late | 200 | 393 | 593 | 558 |

Per-frame counts are available in `report_final_saved_metadata/*_tracking.csv`. A lower final
eligible count than an interval median is expected when the last image is not a
keyframe and no replacement seeds are added. No observations are discarded from
the comparison population to improve reported errors.

**Adoption decision:** (1) lifecycle/state correctness improved; (2) map tracking
coverage improved over D, but not over C, which already accepted all 74 pairs;
(3) general pose/predictive accuracy improvement is **not established**. The
claim that E is simply "better than D" must be qualified: scalar rotation is
better on five of six intervals, while prospective RMS is worse on four of six.

Lifecycle-only was tested on 26 diagnostic pairs as D plus only the lifecycle
flag. It restores support and improves the two scalar diagnostics, but it was
not independently validated on the fresh held-outs, nor tested as B plus only
lifecycle. Therefore do not adopt it independently into B/C by extrapolation.
Both new flags remain false by default. A, B and C stay selectable.

**Global loop closure: NO-GO.** Local identity and rollback tests are strong,
but real predictive regressions and uncalibrated observation dependence remain.
Loop constraints built from such maps could propagate inconsistent local geometry
globally. More loop machinery would not resolve the missing physical mounting
or timing evidence.

**Highest-value next stage: an independent calibrated public-data benchmark,
before another round of Moon_1-specific tuning.** Freeze A/B/C/E and validate a
second stereo sequence with documented left/right and camera-to-GT transforms,
units and synchronization, ideally from an independently released lunar or
Martian rover dataset. Verify those prerequisites before choosing a dataset;
this report does not assert that any uninspected public export supplies them.
Use disjoint diagnostic/held-out sections and same-origin ATE/full RPE only when
the calibration permits them. This would distinguish Moon_1 export/measurement
issues from algorithmic generalization failures more effectively than tuning
again on these 74 pairs. If prediction regressions reproduce there, follow with
the narrowly scoped landmark-maturation investigation above. Neither benchmark
nor further implementation was started in this task.

Final rerun: **131/131 passing**, zero skipped/failed, 13.073s. During final metadata reporting, the external dataset GT file was unavailable. `report_final/` is an empty interrupted report attempt, retained without deletion. The completed `report_final_saved_metadata/` reuses the original associated GT diagnostics only after exact segment/image-ID verification. All numerical segments, predictions, coverage, BA statuses and timings match the original report exactly (`report_metadata_verification.json`). It adds `all_policy_statistics.csv` and `paired_prediction_statistics.csv` for every measured policy/interval, including ablations. No estimator or image rerun was needed. Reproduce this metadata report with `--reference-report "$o\report\summary.json"` instead of `--dataset`.
