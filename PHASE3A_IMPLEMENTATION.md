# Phase 3A: controlled VO correctness batch

## Authority and preservation

The supplied folder was an extracted snapshot, not a Git checkout. It was saved
as baseline commit `471ab5a` before implementation, then branch
`phase3a-verified-vo-fixes` was created. No original uncommitted Git changes
existed. `monolithic_code.py` and the original verification result files remain
unchanged. Implementation changes are left in the working tree for review.

The authoritative estimator is
`visual_slam.slam_core.ImprovedVisualSLAM`. Its actual robust estimator method is
`estimate_pose_change_robust` (the audit called this Kabsch RANSAC).
`analyse_moon1_full.py` is the authoritative Moon_1 entry point. The HPC entry
point uses the same package and evaluator. Both now explicitly disable loop
closure/graph optimization and initialize VO independently of GT.

## Changes and reasons

1. `visual_slam/slam_core.py`: RANSAC ranks hypotheses by actual support count,
   then inlier squared residual for ties. It refits accepted support until stable,
   recomputes final residuals/counts, and rejects unsupported or nonconvergent fits.
   Nonfinite/mismatched inputs, collinear/coincident geometry, invalid rotations,
   and numerical failure cannot return successful identity motion. Planar but
   noncollinear geometry remains valid. The underlying SVD/reflection correction
   is preserved.
2. `visual_slam/config.py`: explicit acceptance policy of at least four inliers
   and at least 50% support. Four exceeds the three-point Kabsch hypothesis size;
   the fraction is a conservative declared policy, not a mathematical guarantee
   or a dataset-tuned optimum. Existing metric/pixel residual thresholds were not
   tuned. PnP also requires support, finite rigid output, and positive-depth
   reprojection support. Its error statistic now describes accepted inliers.
3. `slam_core.py`: callers accept only successful, finite SE(3) estimates. A valid
   PnP estimate can be selected when Kabsch fails. If both fail, no pose is
   integrated. Failure returns NaN motion arrays with a non-success status,
   preventing accidental interpretation as a stationary pose. Accepted numerical
   identity is labelled `motion_state=stationary`; this is not a statistical
   detector of physical stationarity. Statuses distinguish insufficient
   correspondences, degenerate geometry, invalid input, numerical failure, and
   rejected consensus. Sub-estimator failure details remain in `pose_comparison`.
4. `slam_core.py`, `slam_enhanced.py`: every attempted pair records source and
   destination identity, timestamps, status, and segment. The enhanced wrapper
   exposes `current_image_id` separately from its legacy graph attempt counter.
   After rejection or a reference-frame discontinuity, the next successful pair
   starts a new local segment with an identity anchor at its source image.
   No cross-gap transform is invented. Legacy `trajectory` is explicitly only
   the connected initial prefix. `pose_records` is the authoritative collection
   of all segments. Graph processing cannot join disconnected segments.
5. `visual_slam/evaluation.py`: shared integer-nanosecond, unique nearest-GT
   association; rejects ambiguous/duplicate associations. Initial poses retain
   their own IDs. GT orientation defaults to unknown rather than identity or an
   assumed quaternion direction. Comparisons require explicitly documented
   common physical frames. Per-segment rigid ATE and translation/rotation RPE
   never cross a segment boundary; relative intervals include their actual IDs
   and GT sample span. No scale fit exists. Raw ATE additionally requires a common
   world frame. Rigid alignment parameters and positional rank are exposed.
6. The three analysis/verification scripts use that evaluator instead of shifted
   slices, equal-length truncation, zero-valued unavailable metrics, or forced
   tracking success. The old automatic accuracy plots/report path is replaced
   by `evaluation.json` and `pose_records.csv`. Existing plotting helper functions
   remain, but are not invoked for unverified physical-frame comparisons. Legacy
   direct ATE/RPE helpers reject unconfirmed frames and unequal input lengths.
   The verifier preserves the monolith as a distinct legacy implementation; its
   internal validity and pose associations are not asserted as ground truth.

## Tracking and evaluation contracts

- A pose maps the legacy assumed tracked frame into its own segment reference.
- `frame_id` is the image's actual identifier, not a compressed pose index.
- LuSNAR loaders explicitly supply integer `timestamp_ns` from image filenames.
  Other callers without timestamps cannot obtain timestamp-based GT metrics.
  Calls without IDs are labelled `inferred_call_index`, not actual image IDs.
- `success` means the pair yielded an accepted estimate, not that it reconnects
  to the first frame. Inspect `connected_to_initial` and `segment_id` separately.
- Segment anchors are reference choices, not measured recovery transforms.
- The sum of observed segment lengths is reported separately. Whole-run path
  and displacement are null after a failure/disconnection.
- `convention=None` is the production default: GT accuracy metrics are null.
  An explicit convention requires a tracked-frame name, quaternion direction,
  and evidence. Inputs must already be converted to the same physical origin
  and axes; setting a flag does not perform or validate that conversion.
- GT positions are available in their own exported origin/frame; their distance
  statistics are labelled accordingly. Unknown GT rotations are NaN internally
  and never emitted as fictitious valid orientation. JSON uses null for
  unavailable metrics and rejects nonfinite output.
- Heading error remains unavailable without a ground plane/heading convention.

## Verification evidence

The original suite passed: **24/24** tests. New tests were run before their fixes:

| Regression | Before | After |
|---|---|---|
| Bad first Kabsch hypothesis followed by better support | Wrong transform retained | 60/100 correct inliers; known transform recovered |
| 35% outliers plus 1 mm noise | Failed accuracy assertion | 65 inliers, translation error below 3 mm |
| Coincident/collinear/nonfinite points | Accepted as success | Rejected |
| Injected SVD failure | Successful fallback identity | `numerical_failure` |
| Only three correspondences | Accepted as consensus | `insufficient_correspondences` |
| PnP reports success without inliers | Accepted | Rejected |
| Both estimators rejected / nonfinite result labelled success | Integrated | No integration |
| Success-failure-success | Missing interval silently bridged | Two explicit local segments |
| Verifier receives failed result | Counted as success | Counted as failure |
| Unequal-length, unconfirmed-frame RPE | Truncated and calculated | Refused |
| Known translations, rotations, combined motion and noncommuting composition | Correct | Preserved |

Final suite: **53/53 tests passed**, including all original tests. Tests use
NumPy/OpenCV and the actual imported modular package, not a mocked GTSAM package.
The frontend is controlled only in explicitly labelled tracking/entry-point
integration fixtures. Evaluation checks include exact initial association,
integer timestamp precision, missing/duplicate association, separate path and
displacement, independently known translation/rotation RPE, no similarity fit,
and null metrics for unverified frames.

A bounded real-image run processed the first three Moon_1 pairs with manual
triangulation, no GT initialization, and no graph optimization. It accepted 3/3
pairs, produced four correctly timestamp-associated poses, and marked GT
accuracy unavailable. This demonstrates execution only: it is not a full-sequence
accuracy result or a before/after real-trajectory comparison.

The full Linux/GTSAM path was not run. Tests do not validate the GTSAM triangulator
or graph optimizer. No claim of real-dataset trajectory improvement is made.

## Reproduce

Tested existing environment: Python 3.10.18, NumPy 2.2.6, cv2 4.12.0,
SciPy 1.15.3, scikit-learn 1.7.2, matplotlib 3.10.3, no GTSAM.
`requirements-vo-test.txt` is a recreation recipe; a fresh environment has not
been built. The installed OpenCV wheel build metadata is unavailable, so its
recipe constrains API version 4.12.0 rather than claiming an exact wheel build.

```sh
python -B -m unittest discover -s tests -v
```

Linux bounded run (paths are examples to replace with actual mount/output):

```sh
LUSNAR_DATASET_PATH=/data/LuSNAR/Moon_1 VO_OUTPUT_DIR=/tmp/phase3a \
VO_MAX_PAIRS=3 python -B analyse_moon1_full.py
```

PowerShell bounded run:

```powershell
$env:LUSNAR_DATASET_PATH='E:\LuSNAR\Moon_1'
$env:VO_OUTPUT_DIR="$env:TEMP\phase3a"
$env:VO_MAX_PAIRS='3'
$env:PYTHONIOENCODING='utf-8'
python -B analyse_moon1_full.py
```

Omit `VO_MAX_PAIRS` for the whole available sequence. The same overrides work
with `analyse_moon1_full_hpc.py`. The existing loader preloads consecutive image
pairs; full-sequence memory requirements are unchanged in this batch.

Reports include source hashes, runtime versions, seeds, calibration values,
estimator parameters, actual identities, tracking statuses, and segment IDs.

## Remaining uncertainties / next stage

The camera-to-body matrix, its missing lever arm, CAHV/PnP general-frame
conversion, GT tracked origin, and GT quaternion direction remain unresolved.
The legacy rotation, Kabsch inversion, inverse-PnP convention, and right
multiplication were deliberately preserved. Existing loose correspondence and
residual thresholds and heuristic Kabsch/PnP selection are not calibrated
uncertainty models; acceptance is not proof of real-world accuracy.

Next, obtain authoritative simulator/export extrinsics and GT semantics. Then
introduce one explicit camera/rig/body frame contract, validate full SE(3)
extrinsic conjugation and general-CAHV PnP using controlled tests, and only then
enable physical-frame GT metrics. Run matched baseline/corrected Linux datasets
with identical configurations, including startup, translation and turns. Do not
add mapping, keyframes, loop closure or bundle adjustment before this baseline
is trustworthy.
