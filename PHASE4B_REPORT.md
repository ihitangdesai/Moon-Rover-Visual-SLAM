# Phase 4B — persistent-map tracking and local map quality

29 October 2026. Branch `phase4b-map-tracking`, based on clean checkpoint
`9a50b14dfe4b15d75cd7583d905ba48cfabbaad3`. Repository:
`C:\Users\ihita\Downloads\Moon-Rover-Visual-SLAM-fix-trajectory-frame-alignment\Moon-Rover-Visual-SLAM-fix-trajectory-frame-alignment`.

**Outcome:** genuine persistent-landmark camera tracking is implemented and
synthetically verified, with explicit VO fallback. The combined experimental
quality/keyframe/tracking configuration performs worse than Phase 4A on the
available real-data diagnostics. It is not adopted as the default. Pure VO and
Phase 4A mapping remain selectable. This phase establishes a functional and
better-characterized experimental local pipeline, not a proven accuracy gain.

## Resumption verification and four-configuration decision

Resumption found all experimental runs, reports and the 119-test validation
complete; the Git commit and final report sign-off were outstanding. No Python
process was listed by the process inventory. Source hashes match the validated
candidate replay. No estimator or threshold changes were made during resumption.
Both full suites were run again: GTSAM **119 passed, zero skipped/failed**;
manual environment **104 passed, 15 dependency skips, zero failures**. Fresh logs
are in `resume_validation/gtsam_tests.log` and `manual_tests.log`.

Configuration notation throughout this report: **A** pure VO; **B** Phase 4A;
**C** map tracking alone with Phase 4A policies; **D** combined experimental
tracking, balanced seeds and geometric keyframes.

| Configuration | Translation scalar angle RMSE | Longer-motion scalar angle RMSE | Held-out sustained / rotation RMSE | Map tracking |
|---|---:|---:|---|---|
| A: pure VO | 0.052189° | 0.052528° | 0.036603° / 0.045868° | Not used |
| B: Phase 4A | 0.048711° | 0.046310° | 0.043539° / 0.050233° | Not used |
| C: tracking only | 0.048711° | 0.045950° | Not run; no held-out benefit claim | 26/26 accepted diagnostic pairs |
| D: combined | 0.056071° | 0.060158° | 0.124368° / 0.063506° | 30/50 accepted, 20 VO fallbacks |

These are scalar rotation-magnitude diagnostics, not full rotational RPE.
The tracking-only component is near-neutral on diagnostics; both quality
policies separately regress there, and their combination causes much larger
regressions. Held-out tracking-only runs were not performed; no untested
component is promoted based on this comparison.

The focused resumption check replays only the first eight stored pairs of the
held-out sustained interval; no feature extraction was repeated. At dataset
pair index 207 (target image/timestamp `1693274747577485568`), the newest
keyframe shares exactly six landmarks with earlier active keyframes. Window
`[1,2,3,4,5]` fixes keyframe 1 with **zero matrix change**. BA commits a
0.3547470197° newest-pose correction in four iterations, reducing objective
62.18167→33.88564 and camera residual RMS 0.63275→0.45455 px. The graph contains
88 landmarks overall, but that total overstates the support connecting the newest
pose. This confirms a weak-support acceptance limitation, not a moving gauge.
Boundary change and poor support coincide; their separate causal contributions
have not been isolated by a fixed-anchor counterfactual. See
`resume_validation/frame207.json` and its reproducible `recheck_frame207.py`.

## Preservation and experiment design

Checkpoint and clean working tree were verified before creating the branch.
All 103 Phase 4A tests passed before changes. Existing source snapshots, datasets
and historical outputs were preserved. No dataset or historical-result writes.

Design and selection criteria were recorded in `PHASE4B_ARCHITECTURE.md` before
candidate implementation. Diagnostic intervals remain translation 709+6 and
longer motion 750+20. Held-out intervals remain sustained 200+12 and rotation
574+12. No settings were tuned using their results. The combined candidate was
evaluated on all four. Diagnostic-only tracking/quality ablations were followed
by separate balanced-seeding/keyframe ablations to explain the regressions;
these did not trigger a tuned replacement candidate or new held-out claims.

The 50 saved Phase 4A real-image correspondence sets are reused with identical
image IDs, calibration, manual triangulation and frontend measurements. The
frontend is not changed. A separate two-pair actual-image run verifies the new
pipeline; a separate pure-VO run verifies compatibility. Both reproduce frozen
Phase 3D VO poses exactly, and image-based candidate poses reproduce capture
replay exactly. The replayed Phase 4A control reproduces all 50 prior Phase 4A
final poses exactly. These checks are recorded in `validated_evidence/evidence.json`.

## Investigation before new tracking

The new prospective test associates landmarks using only preceding-frame stereo
pixels. Before current-frame association, fitting or BA, each old map predicts
current pixels using the same measured VO increment. Errors are compared on
identical source-associated tracks shared by both maps, without selecting on
target reprojection residual. Thus these observations were not factors in the
preceding optimization. They are still conditioned on the existing frontend's
accepted VO correspondences; they are not independent sensor observations.

| Interval | Paired landmarks | Prior Phase 4A BA median error | No-BA map median error |
|---|---:|---:|---:|
| Translation | 675 | 0.5005 px | 0.7583 px |
| Held-out rotation | 723 | 0.5321 px | 0.9485 px |
| Held-out sustained | 778 | 0.5593 px | 1.0479 px |
| Longer motion | 1187 | 0.5504 px | 0.9593 px |

Phase 4A has measurable prospective predictive benefit on these matched points,
despite its worse held-out scalar rotation scores. Reduced pixel residuals are
not equivalent to more accurate rotation: pose and landmark errors can compensate,
noise can be correlated, and body/camera timing conventions remain unresolved.
This evidence argues against describing all Phase 4A benefit as training-only
overfitting, but does not identify a unique physical source of rotation error.

Every-frame keyframe insertion was explained by the 20-pixel trigger: initial
successive-frame median displacements were approximately 22–58 pixels across
these intervals. The old policy was firing as implemented, not due to an index
or transform bug. No new SE(3) inversion/composition defect was found.

## Architecture and frame contract

`^A T_B` maps B into A. Persistent points remain metres in segment S. The tracked
pose is `^S T_CL`, the left optical camera, never an assumed rover body pose.
The fixed right extrinsic and full calibrated intrinsics retain Phase 4A's
tested contract. Each new disconnected segment owns its own map and gauge.

Pipeline: images → unchanged stereo/temporal frontend and VO → existing
landmark/source-observation associations → robust map pose → keyframe policy →
stereo local BA → updated local map. VO remains an independent trace. The map
tracker reads previously stored world landmarks, not newly triangulated target
points. Synthetic tests recover the correct pose even when supplied VO motion
is deliberately wrong, proving that this is actual map localization rather than
renaming a VO increment.

The frontend still requires accepted pairwise VO and exports its accepted
correspondences. Map tracking therefore does not recover pairs that VO rejects.
On insufficient/unreliable map support, the map uses the measured VO increment
on its last corrected pose. On VO failure, the existing wrapper starts a new
segment at the next accepted pair. No unmeasured motion or relocalization.

### Tracking acceptance

* Unique previous stereo-pixel association and landmark ID, with target-pixel
  duplicate suppression. This bounds repeated support; it does not prove global
  physical identity for visually ambiguous terrain.
* At least 20 candidate landmarks. Sort spatially and reserve every fifth for
  validation, excluded from RANSAC and refinement.
* Deterministic 100-hypothesis six-point EPNP RANSAC; select by actual inlier
  count, refine with LM. Normalize pixels through the full inverse K, including
  skew. PnP's world-to-camera transform is inverted to `^S T_CL`.
* At least 12 fitting inliers and 60% fit support, 3-pixel left/right residual
  consistency, positive stereo depth and finite proper SE(3).
* Non-collinear map support, normalized-image span area at least 0.0025 and at
  least four occupied 0.2-unit angular cells.
* Withheld-observation median <=3 px and 90th percentile <=6 px. These are
  acceptance checks, not inputs to pose refinement or estimator ranking.
* Local left-camera projection Jacobian must be full rank and have singular-value
  condition <=1e4 after scaling translation by median depth. Conditional standard
  deviations must be <=1 degree and <=5% depth respectively.

These thresholds are explicit engineering acceptance assumptions, not tuned
against GT. The covariance uses fixed landmarks and independent one-pixel noise;
it omits map uncertainty and feature correlation. It is an optimistic conditional
diagnostic, not a calibrated full posterior. Accepted map poses are not selected
because their training residual beats VO. A private NumPy RNG avoids modifying
the frontend's OpenCV random state.

### Independent quality policies

Three switches default to false: `map_tracking`, `balanced_seeding`,
`geometric_keyframes`. Each can be ablated independently.

Balanced seeding round-robins 0.2-unit normalized angular cells and prefers larger
stereo ray intersection angle inside each cell. This improves spatial spread but
does not guarantee better depth/temporal stability. Existing mature tracks are
retained. The original 200-active-landmark cap and lifecycle are unchanged.

Geometric keyframes use >=10% translation/range with rotation-compensated
bearing change above three pixel-equivalent noise units, >=3-degree rotation,
or <60% retained support relative to the last keyframe. Stationary frames are
not inserted merely for age. The policy reduces insertions, but sparse insertion
interacts poorly with the inherited window-based retirement/cap policy.

## Synthetic and regression verification

Final GTSAM suite: **119 passed, zero failures/skips** (16 new tests).
Manual environment: **104 passed, 15 skipped because GTSAM is absent**.
No final tests failed or remained running. Earlier mathematical and BA rollback
tests remain intact. GTSAM environment: Python 3.11.18, GTSAM 4.3.0, OpenCV 5.0.0,
NumPy 2.4.6, SciPy 1.17.1, at
`C:\Users\ihita\anaconda3\envs\moon-slam-gtsam`.

New tests cover absolute map-pose recovery independent of VO, stationary/
translation/rotation/combined motions, noisy pixels, fit outliers, reserved
observation rejection, duplicated and insufficient support, poor spatial coverage,
collinear geometry, unchanged map on tracker failure, measured-VO fallback,
stationary/turn keyframe policy, deterministic spatial selection, stable IDs
through window changes, and tracking after actual BA corrections.

Final review reproduced and fixed an uncertainty defect in the new tracker:
its first version counted both cameras in the information matrix although PnP
fits only left pixels. An independent analytic projection Jacobian exposed
roughly 29.5% underestimated standard deviations in the synthetic fixture. The
final calculation uses left pixels only; right measurements remain validation
constraints. `uncertainty_before.log` preserves the failing regression. A fresh
candidate/control replay and actual-image check validate the correction; earlier
outputs are retained for comparison. All 50 combined-candidate and 26
tracking-only replay poses and accept/reject decisions are unchanged, as recorded
in `uncertainty_correction_comparison.json`.

Known-map synthetic results (40 landmarks; noncanonical stereo rotation/skew):

| Measurements | Translation error | Rotation error | Withheld median residual |
|---|---:|---:|---:|
| Exact | 6.8e-16 m | 7.8e-15 degrees | 5.7e-14 px |
| Independent 0.15 px noise | 0.002665 m | 0.029554 degrees | 0.194569 px |
| Common +0.25 horizontal pixel bias | 0.000089 m | 0.023577 degrees | 0.007464 px |

The biased case shows that withholding points cannot reliably expose a common
measurement bias shared across an image. This is a controlled mechanism
demonstration, not proof that this exact bias causes LuSNAR errors. Numeric
results are in `synthetic_tracking_metrics_validated.json`; truth is generated independently
of the estimator.

## Three-way real-data comparison

A = frozen pure VO measurements; B = unchanged Phase 4A local BA; D = all three
new switches. All 50 VO pairs were accepted in each route; D localized 30 from
the map and explicitly used VO fallback on 20 due to insufficient support.

| Interval | Pairs | B → D keyframes | D map accepted | D landmarks created | D stereo observations | D BA accepted/attempted |
|---|---:|---:|---:|---:|---:|---:|
| Translation 709+6 | 6 | 7 → 3 | 6 | 200 | 349 | 2/2 |
| Held-out rotation 574+12 | 12 | 13 → 6 | 6 | 200 | 388 | 5/5 |
| Held-out sustained 200+12 | 12 | 13 → 9 | 6 | 381 | 634 | 5/8 |
| Longer motion 750+20 | 20 | 21 → 14 | 12 | 523 | 897 | 13/13 |

D totals: 32 keyframes, 1304 landmarks, 2268 stereo observations; 25 accepted BA
updates and three rejected for insufficient shared support. B had 54 keyframes,
1505 landmarks, 5892 observations and 50 accepted BA updates. D's median track
length is two frames in every interval, versus B's six in translation and three
elsewhere. Fewer stored observations is not automatically a quality gain.

| Interval | Camera path A / B / D (m) | Scalar step-angle RMSE A / B / D (degrees) |
|---|---|---|
| Translation | 1.082713 / 1.082439 / 1.081436 | 0.052189 / 0.048711 / 0.056071 |
| Held-out rotation | 3.370012 / 3.364468 / 3.354000 | 0.045868 / 0.050233 / 0.063506 |
| Held-out sustained | 3.268724 / 3.265763 / 3.256668 | 0.036603 / 0.043539 / 0.124368 |
| Longer motion | 5.173675 / 5.172342 / 5.169462 | 0.052528 / 0.046310 / 0.060158 |

D endpoint displacements are 1.081399, 3.342946, 3.256165 and 5.133165 m in table
order. Full A/B/D displacement, composed rotation, increments and cancellation
statistics are saved in the numerical summaries. Scalar angle difference is
invariant to a fixed mounting rotation but **is not full rotational RPE**.
No physical body-origin position errors, heading error or body ATE are claimed.

Prospective comparisons below are computed **before current map tracking and BA**
using the same VO increment for each method. They assess prior map prediction,
not the current tracker training residual. Each row uses the same triple-map
intersection; sparse intersections are explicitly reported.

| Interval | Paired points | D / B / no-BA prospective median (px) |
|---|---:|---|
| Translation | 27 | 0.6908 / 0.4497 / 0.8024 |
| Held-out rotation | 57 | 0.6651 / 0.5011 / 0.8719 |
| Held-out sustained | 60 | 0.5610 / 0.5528 / 0.9349 |
| Longer motion | 98 | 0.6586 / 0.5023 / 1.2116 |

No cheirality-invalid predictions occurred on these intersections. D is worse
than B on all four. These smaller populations cannot be compared directly with
the larger Phase 4A/no-BA table as if they were identical data. Support collapse
is itself a negative result, not a reason to report only the remaining points.

## What the ablations establish

Diagnostic-only scalar angle RMSE (degrees):

| Configuration | Translation | Longer motion | Keyframes translation / longer |
|---|---:|---:|---:|
| Phase 4A | 0.048711 | 0.046310 | 7 / 21 |
| Tracking only | 0.048711 | 0.045950 | 7 / 21 |
| Balanced seeds only | 0.053958 | 0.054871 | 5 / 21 |
| Geometric keyframes only | 0.049249 | 0.051526 | 3 / 12 |
| Both quality policies, no tracker | 0.054007 | 0.060872 | 3 / 14 |
| Full candidate | 0.056071 | 0.060158 | 3 / 14 |

Tracking alone accepts all 26 diagnostic pairs. Its prospective error is nearly
unchanged from B (translation 0.500531 vs 0.500545 px; longer 0.549799 vs
0.549102 px on the same paired subsets). It has no demonstrated held-out benefit;
tracking-only was deliberately not reselected and promoted using held-out scores.
Both quality policies separately regress. Their combination accounts for much
of the combined candidate's degradation. This isolates policy weaknesses rather
than establishing a universal defect in map-based PnP.

Spatial balance improves the measured spread: initial occupied cells rise from
33→45, 33→46, 34→43, 32→44; maximum cell fractions fall from 8.5–13% to 3.5–4%.
But forcing coverage into sparse image regions increases the far-depth tail:
initial source depth p90 rises from 7.11→10.30, 4.74→12.35, 5.82→15.56 and
5.06→14.83 m. Stereo depth uncertainty grows approximately with squared range.
Larger ray angle within a cell does not solve the between-cell tradeoff.

Median tracked/active fractions fall to 0.295, 0.113, 0.178, 0.194. Translation
ends with 37 tracked of 200 active landmarks. Old but untracked landmarks retain
capacity until their observing keyframes leave the window; reducing keyframe
frequency slows that retirement. The current seed policy cannot replace them.
This is a verified lifecycle interaction and a plausible contributor to the
loss of support; spatial balance alone is also insufficient, as its ablation
shows. It is not justified to claim one cause explains every rotation error.

The largest held-out sustained-motion event is particularly informative. At
index 207 the tracker rejects six candidate landmarks as insufficient. BA still
accepts a graph at its inherited six-shared-landmark minimum as the anchor moves
to keyframe 1, and applies a **0.354747-degree** current-pose correction. Phase 4A
at that index tracks 123 landmarks and applies **0.031099 degrees**. Earlier,
index 205 accepts a 0.113157-degree BA correction with only nine tracked points.
Three later BA attempts reject insufficient shared support. The numerical
transaction works as designed; its support/non-collinearity checks do not ensure
enough information for accurate pose correction. Tracker confidence checks do
not constrain a subsequent BA update. This needs a joint BA observability/
uncertainty acceptance policy, not an arbitrary cap on measured rotations.

No state-application/inversion error was found: frozen-control reproduction,
image/replay equality and propagation tests pass. Association correctness is
tested, but real physical identity cannot be certified without independent
labels. Measurement correlation and incorrect noise covariance remain plausible;
the synthetic shared-bias experiment demonstrates the limitation of residual
validation. Window boundaries can amplify weak support, but are not established
as the sole cause of the older Phase 4A regressions.

## Runtime, memory and scope limits

D mapping-only replay median seconds/pair: translation 0.586, held-out rotation
0.505, held-out sustained 1.064, longer 0.821. BA median time is roughly
0.058–0.089 seconds; the graph remains bounded to five keyframes/200 landmarks.
These runs included concurrent independent analysis jobs, so they are recorded
wall times, not controlled speedup claims. No whole-Moon_1 throughput claim.

The final two-pair actual-image D run took 22.70/14.25 seconds; separate VO took
13.83/9.50 seconds. Load was not identical, so their difference is not a measured
tracker overhead. D peak process working set was 666,357,760 bytes and post-pair
sampled maximum 306,053,120 bytes; VO was 660,086,784 / 284,065,792 bytes.
Historical map storage still grows. Long replay memory was not sampled; no
constant-total-memory claim. Inputs use a bounded four-image feature cache.

Physical camera-to-rover mounting and render/physics/GT timestamp relationships
remain externally unresolved. No new speculative calibration search or fitted
extrinsic was used. Raw/rigid-aligned body ATE, full body rotational RPE,
same-origin translational RPE and heading error remain unavailable. This phase
does not establish that timing or calibration caused or cured the errors.

## Files, outputs and reproduction

Source additions/modifications:

* `visual_slam/map_tracking.py:8,26,40,60`: source association, balanced seeding,
  geometric keyframe policy and robust persistent-map absolute pose estimation.
* `visual_slam/local_mapping.py:78,195`: optional policy switches and map tracking
  before target association/keyframe selection. Original defaults preserved.
* `tests/test_map_tracking.py:12`: 16 deterministic new tests.
* `tools/run_local_mapping.py`: distinct VO, Phase 4A and experimental mapping
  routes, selectable policy and recorded configuration.
* `tools/replay_local_mapping.py`: independent Phase 4A/no-BA controls, prospective
  shared measurements and diagnostic-only policy ablations.
* `tools/diagnose_mapping_predictions.py`: pre-implementation paired prospective
  investigation using saved real observations.
* `tools/report_local_mapping.py`: A/B/D metrics, per-frame tracking CSVs,
  prospective counts/errors, support/conditioning and labelled comparison plots.
* `tools/summarize_map_tracking.py`: exact frozen-control/image checks, seed
  distribution, active support and BA-correction evidence.
* `PHASE4B_ARCHITECTURE.md`, this report: design and results.

`slam_core.py`, the frontend, camera geometry and `local_ba.py` are unchanged
from Phase 4A. In particular, this phase does not silently strengthen or weaken
the original BA acceptance rules to hide observed regressions.

Output root:
`C:\Users\ihita\.codex\visualizations\2026\10\26\01a17a40-6737-72e1-8280-1a7ebd0d08c1\phase4b_20261029`.
Earlier captures remain in sibling `phase4a_20261028`.

* `prior_prediction_diagnosis/`: BA/no-BA matched predictions before implementation.
* `candidate_replay_validated/`: final 50-pair replay, complete state, measurements,
  control poses and source hashes/snapshot.
* `candidate_report_validated/`: all four PNG plots, pose CSVs, tracking CSVs and
  numerical `summary.json`.
* `tracking_ablation_validated/`, `tracking_report_validated/`, and
  `{quality,balanced,keyframes}_ablation/` with corresponding `*_report_final/`:
  diagnostic-only controlled ablations. Quality-only variants do not invoke the
  tracker and are unaffected by the uncertainty correction.
* `image_integration_validated/`, `pure_vo_check/`: separate actual-image executions.
* `validated_evidence/evidence.json`: exact pose equality, seed geometry, support,
  BA corrections, memory and timing.
* `synthetic_tracking_metrics_validated.json`; `baseline_tests.log`;
  `validated_tests_gtsam.log`; `validated_tests_manual.log`.

From the repository in PowerShell, let `$out` and `$old` be the output roots
above, and `$py='C:\Users\ihita\anaconda3\envs\moon-slam-gtsam\python.exe'`.
Prepend that environment's `Library\bin` to PATH; set MPLCONFIGDIR to `$out\mpl`.
Choose unused output directories; existing results are never overwritten.

```powershell
& $py -m unittest discover -s tests -v
& $py tools/run_local_mapping.py --dataset E:\LuSNAR\Moon_1 --plan "$old\vo_equivalence_plan.json" --mode vo --output "$out\new_vo"
& $py tools/run_local_mapping.py --dataset E:\LuSNAR\Moon_1 --plan "$old\vo_equivalence_plan.json" --mode mapping --output "$out\new_phase4a"
& $py tools/run_local_mapping.py --dataset E:\LuSNAR\Moon_1 --plan "$old\vo_equivalence_plan.json" --mode map_tracking --mapping-policy tracking --output "$out\new_tracking_only"
& $py tools/replay_local_mapping.py --captures "$old\smoke_mapping" "$old\validation_mapping" --policy phase4b --output "$out\new_candidate"
& $py tools/report_local_mapping.py --captures "$out\new_candidate" --dataset E:\LuSNAR\Moon_1 --output "$out\new_report"
```

## Engineering decision

Keep pure VO as default and Phase 4A as the established local-map control.
Retain the new tracker and policy switches explicitly as experimental. Do not
adopt the combined candidate: it loses support, shortens tracks and worsens both
held-out diagnostics. Map tracking alone is functional and near-neutral on the
diagnostic intervals, but needs independent validation before adoption.

The next local-mapping phase should first separate active graph membership from
eligible tracking/seeding capacity, with tested retirement/replacement rules for
untracked points. Then add joint pose/landmark uncertainty or information checks
to BA acceptance, especially at changing window boundaries. Rank seeds using
temporal survival, stereo uncertainty and spatial coverage together rather than
equal cell quotas. Preselect fresh held-out intervals before evaluating these
changes. Resolve external mounting/timing evidence in parallel. No loop closure
or global optimization is justified as a remedy for these local weaknesses.

### Next corrective stage: acceptance gates before implementation

1. **Separate graph retention from tracking capacity.** Introduce distinct
   eligibility states for tracked, temporarily unobserved, retired and archived
   landmarks. A point retained by historical graph observations need not occupy
   a scarce new-seed slot. First reproduce the 200-active/37-tracked case in a
   deterministic test. Require stable IDs, no revived rejected associations,
   bounded eligible capacity and unchanged archived observation provenance.
   Use visibility/observation history for retirement; do not guess that every
   unobserved point is physically gone. No descriptor-only reacquisition.
2. **Test keyframes and lifetime together.** Freeze seeding and tracking while
   varying only keyframe policy and the corrected lifecycle. Test stationary,
   straight and turning scenes with controlled disappearance. Require useful
   support to remain adequate when insertion frequency falls, and record age,
   track survival, replacement and memory separately. A smaller keyframe count
   alone is not acceptance evidence.
3. **Make BA acceptance sensitive to information at each new pose.** Evaluate
   shared support, spatial/depth geometry and pose information after accounting
   for free landmarks, rather than total graph size or six-point non-collinearity
   alone. Keep graph anchoring separate from information thresholds. Build
   independently known weak/strong scenes and corrupted-observation cases;
   require rejection to preserve the pre-BA map atomically. Tracker rejection
   must remain an explicit VO fallback, and any subsequent BA acceptance must
   satisfy its own validated information and prediction contract. Do not suppress
   rotations merely because they are large or disagree with GT.
4. **Validate window-boundary stability and generalization.** Reproduce index
   207 with fixed inputs, then test anchor/window transitions on independent
   synthetic trajectories and fresh GT-preselected real intervals. Compare
   conditional window BA against an appropriate retained-information control;
   evaluate changes in a common reference frame. Require unchanged gauge,
   consistent propagation to non-keyframes/future tracking, no invented gap
   motion, and prospective prediction checks not used as fit factors. Freeze
   settings before examining new held-out errors. Adopt changes only if support,
   prediction and motion diagnostics improve without concealing coverage loss.

This is a plan for the next phase, not work claimed complete here. Tracking-only
held-out validation, full-sequence mapping, calibrated joint uncertainty and
physical body-frame accuracy remain unverified.
