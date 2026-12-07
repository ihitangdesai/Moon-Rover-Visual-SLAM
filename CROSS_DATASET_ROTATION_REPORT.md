# Conditional SPICE-HL3 rotation diagnostics and matched LuSNAR controls

2026-12-07. Branch `codex/spice-adapter-smoke`; parent checkpoint `bc8e27ff9391398b7c2873d7b65ea899e627f712`. The exact final commit is recorded in the external `checkpoint.json` after committing this report.

## Decision

The unchanged pure-VO frontend executes on both datasets in the same OpenCV 4.12 runtime. The matched LuSNAR experiment preserves the almost-stationary angular oscillation previously seen under 5.0. The SPICE marker comparison, although mathematically permitted without a known fixed mounting rotation, exposes a **large conditional disagreement**, not validated accuracy: nominal accumulated marker rotation is 23.023467° versus VO 0.522410° over the same 20 image-header intervals.

Do not advance to a 200-pair **accuracy benchmark** yet. First resolve whether the published marker orientation belongs to the same rigid camera assembly and whether its physical sampling time corresponds to the image exposure times. A constant unknown mounting rotation cannot repair relative-angle magnitudes. This task fits no offset or extrinsic, modifies no estimator, and does not prove either dataset or simulator faulty.

## Recovery and preservation

HEAD was the requested checkpoint. The working tree was **not initially clean**: it contained `CROSS_DATASET_ROTATION_PLAN.md`, `tools/conditional_rotation.py`, and `tests/test_conditional_rotation.py`. A saved recovery report recorded a previously unavailable E: drive and zero new dataset executions. Those drafts and their original external copies were preserved. E: is now readable. No existing Python experiment process was running when checked.

The recovered plan (dated December 4) already fixed interpolation, ±20/±10/0 ms timing sensitivity, optical-flow settings and the two LuSNAR intervals. We retained it before examining new GT results. The old recovery status remains historical evidence; it was not overwritten to suggest the earlier work succeeded.

All existing SPICE smoke results were reused. No SPICE VO or SIFT/ASIFT extraction was repeated. The approved new online work was exactly 16 LuSNAR pairs. Original E:\SPICE-HL3, E:\LuSNAR and E:\slam_analysis data/results were read only in this stage; all new output is under the separate C: research root below. Production `visual_slam` and the established capture runner remain unchanged.

## Mathematical and timestamp contract

Marker pose is the audited ^G T_M. The verified raw export explicitly names qx,qy,qz,qw; all 7,200 quaternions are finite/nonzero and normalized. Maximum input norm deviation is 1.540e-7. Rotation interpolation uses the shortest SO(3) geodesic (quaternion SLERP), with integer-nanosecond bracketing before forming a dimensionless fraction. No epoch timestamps are converted to floats for subtraction.

For fixed ^M R_C=X, camera orientation is R_C(t)=R_M(t)X and its increment is X^T[R_M(t_i)^T R_M(t_j)]X. Conjugacy preserves the angle in [0,180°]. Thus scalar angle difference is available **conditional on rigid attachment and matching physical times**; it is not full rotational RPE. Net endpoint angle has the same invariance. Translation origins and full rotation axes remain unavailable without the physical frame chain.

Nominal queries use each image's original integer camera header, not a processed filename timestamp. GT headers are independently exported integers, not the malformed decimal CSV. Every nominal lower/upper raw record and bracket width was checked against the canonical association manifest. Interpolation is permitted only inside brackets <=100,000,000 ns; no extrapolation. The stored image pixel hashes and canonical audit-file hashes were verified. Camera-header identity does not establish exposure-time synchronization.

All **20/20 nominal pairs** are evaluable. Selected endpoint bracket widths range from 20.006544 to 69.968089 ms. Camera frame gaps range from 33.380 to 200.040 ms; long camera gaps are distinct from GT interpolation gaps. Every pair's source/target image IDs, original/query timestamps, lower/upper marker raw IDs, fractions, bracket widths, validity and scalar results appear in `spice_offline/rotation_pairs_nominal.csv`; all five timing cases appear in `rotation_pairs_all_shifts.csv`.

An independent explicit quaternion-SLERP implementation checked all 100 evaluable shifted pairs. Its angle differed from the Lie-geodesic calculation by at most 4.996e-11 degrees; the quaternion-dot and independent matrix-trace angles differed by at most 2.478e-11 degrees. An initial verification script used normalized-linear interpolation for nearby quaternions and failed its strict comparison; replacing that approximation with exact spherical interpolation resolved the verifier discrepancy. The original marker results were unchanged.

## SPICE scalar rotation results

| Query-time shift | Coverage | Marker accumulated ° | Marker net ° | Scalar MAE ° | Scalar RMSE ° |
|---:|---:|---:|---:|---:|---:|
| -20 ms | 20/20 | 21.399031 | 2.853039 | 1.043831 | 1.303991 |
| -10 ms | 20/20 | 19.946297 | 3.252747 | 0.971194 | 1.344201 |
| **0 ms** | **20/20** | **23.023467** | **3.666558** | **1.125053** | **1.568532** |
| +10 ms | 20/20 | 25.227954 | 3.895197 | 1.235277 | 1.637162 |
| +20 ms | 20/20 | 21.603840 | 3.547955 | 1.054072 | 1.433017 |

VO accumulated angle is 0.522410° and net angle 0.193007° in every row. All shifts have the same 20-pair population, so intersection comparisons are identical. Nominal signed mean difference (VO minus marker) is -1.125053°. Every nominal marker increment exceeds its VO counterpart. These shifts were fixed in advance, are not measured synchronization bounds, and no preferred shift is adopted. They do not test larger offsets or prove synchronization correct.

| Pair | VO angle ° | Nominal marker angle ° |
|---|---:|---:|
| 0→1 | .018496 | 1.367109 |
| 1→2 | .017528 | .973306 |
| 2→3 | .022210 | .230661 |
| 3→4 | .019932 | 2.898129 |
| 4→5 | .018532 | 3.428219 |
| 5→6 | .017877 | .478154 |
| 6→7 | .019217 | .086675 |
| 7→8 | .016263 | .227354 |
| 8→9 | .019011 | .413190 |
| 9→10 | .011377 | .874730 |
| 10→11 | .014127 | .966972 |
| 11→12 | .020106 | .080224 |
| 12→13 | .020585 | .348179 |
| 13→14 | .012868 | .688156 |
| 14→15 | .079937 | 3.498165 |
| 15→16 | .042555 | .437383 |
| 16→17 | .053022 | 2.591614 |
| 17→18 | .042212 | 2.258649 |
| 18→19 | .029945 | .761891 |
| 19→20 | .026611 | .414708 |

The 57 raw marker samples bracketing this interval (raw IDs 29–85) have median adjacent rotation 0.830955° and maximum 4.917110°. The large signal therefore exists in the original orientation samples; it is not solely an interpolation artifact. This does **not** establish whether it is correct camera motion, a different marker's motion, marker-estimation instability, or a physical timing mismatch.

## What changes at pair 14→15?

All twenty existing pairs were inspected using raw pixel differences, fixed whole-image/2×2 Hanning phase correlation, and bidirectional LK seeded from unique saved source stereo pixels. LK uses the preregistered 21×21 window, three pyramid levels, 30/.01 termination, <=1 px forward/backward error and image bounds. It is an alternative diagnostic measurement, not the original descriptor-match population and not independent of the underlying images. No new VO estimates were generated.

| Pair | Gap ms | Mean absolute image difference | Median accepted LK displacement px | Rigid support | PnP ° | Kabsch ° | Marker ° |
|---|---:|---:|---:|---:|---:|---:|---:|
| 12→13 | 66.568 | 2.270 | .00410 | 1677 | .02059 | .01195 | .34818 |
| 13→14 | 199.954 | 7.967 | .14164 | 1320 | .01287 | .04254 | .68816 |
| 14→15 | 200.040 | 38.811 | 1.01678 | 847 | .07994 | .28087 | 3.49816 |
| 15→16 | 33.555 | 15.999 | .25625 | 1111 | .04255 | .02211 | .43738 |
| 16→17 | 99.825 | 35.374 | .78437 | 884 | .05302 | .08379 | 2.59161 |

At 14→15, 2,153 LK seeds pass and three fail; PnP/Kabsch orientation disagreement in their common camera-increment convention is 0.227897°. The actual image panel shows a broad changed-pixel region and coherent measured displacement; brightness changes also contribute to absolute difference. Both 13→14 and 14→15 span approximately 200 ms, so the latter increase is not explained merely by a longer gap relative to its immediate predecessor.

The increase is qualitatively consistent with the marker angle increasing, but **not quantitatively consistent** with its 3.498° magnitude. Low stereo residuals and large inlier populations do not resolve this gap. No estimator failure, marker failure or timing fault is asserted as its cause. Whole/regional phase estimates and signed residuals are retained for inspection rather than treated as ground truth.

## Matched LuSNAR controls and environment comparison

Executed only Moon_1 sequence indices 13–21 and 797–805. Actual filename identities are integer timestamps and are recorded separately from indices. Input file hashes match the historical controls. Original CAHV focal length 610.17784 px, centre 512 px and 310 mm stereo baseline were used; SPICE calibration was not substituted. Manual triangulation, seed 42 per interval, one OpenCV thread and the historical bounded extraction cache were retained.

All 16 new estimates succeeded, remained connected within their own intervals, and selected PnP. Both estimators reported success. Historical comparisons use only saved `vo_increment`/raw VO fields, not mapping or BA poses. All 21 production-module hashes present in the historical manifest match the new manifest. Feature/support counts come from the corresponding console logs; new accepted points/pixel correspondences are stored in per-pair NPZ files. Old exported mapping tracks provide a **subset** for coordinate-intersection analysis, not the whole original raw correspondence population.

| Interval / environment | Coverage | Accumulated rotation ° | Net rotation ° | Opposing adjacent | Scalar MAE ° | Scalar RMSE ° | Estimated path m |
|---|---:|---:|---:|---:|---:|---:|---:|
| Near-stationary / 5.0 | 8/8 | .056165 | .016974 | 6/7 | .006637 | .007815 | .004811 |
| Near-stationary / 4.12 | 8/8 | .053911 | .015521 | 6/7 | .006356 | .007207 | .004832 |
| Near-stationary / body GT | 8/8 | .003066 | .000819 | 3/7 | — | — | origin differs |
| Moving / 5.0 | 8/8 | 7.429094 | 7.316694 | 2/7 | .050538 | .052071 | 2.080841 |
| Moving / 4.12 | 8/8 | 7.439547 | 7.323239 | 2/7 | .049266 | .051293 | 2.080824 |
| Moving / body GT | 8/8 | 7.305091 | 7.296321 | 2/7 | — | — | origin differs |

Original GT wxyz storage/body-to-world convention is retained. Maximum image-to-GT header differences are 108 ns and 124 ns using the established unique association rule. These small labeling differences do not prove simulation render/physics synchronization. No body/camera translation error is claimed. CSV/JSON outputs preserve per-pair scalar differences and both estimated translation vectors/magnitudes.

| Interval | Source-left features 5.0 → 4.12 | Source stereo matches 5.0 → 4.12 | Final rigid support 5.0 → 4.12 |
|---|---|---|---|
| Near-stationary | 23669–24176 → 23685–24102 | 10057–10343 → 10053–10285 | 6217–6543 → 6149–6534 |
| Moving | 23288–24422 → 23271–24461 | 9996–10641 → 9926–10677 | 3269–3928 → 3218–3868 |

Maximum same-pair orientation difference across environments is .002831° near-stationary and .007091° moving. Maximum translation-vector difference is .08563 mm and .33228 mm, respectively. Exact six-decimal pixel-pair intersections are 1347–1397 and 607–729; this is a coordinate equality statistic, not a measured fraction of identical physical landmarks. Feature locations/populations can change with the environment.

The historical runtime was Python 3.11.18 / NumPy 2.4.6 / SciPy 1.17.1 / OpenCV 5.0.0; the new runtime is Python 3.10.18 / NumPy 2.2.6 / SciPy 1.15.3 / OpenCV 4.12.0. Changes cannot be uniquely assigned to OpenCV. The preserved oscillation rules out OpenCV 5.0 as a necessary cause; this small control does not establish universal version equivalence.

## Cross-dataset interpretation and limitations

1. **Execution compatibility:** demonstrated on 20 saved SPICE pairs and 16 newly executed LuSNAR pairs, all in 4.12, with independent calibrations and input identities.
2. **Reconstruction/support:** accepted LuSNAR reconstructions are positive depth; mean stereo residuals are .1876 px near-stationary and .1593 px moving, compared with SPICE .3059 px. These differently distributed scenes/resolutions/populations cannot be ranked for accuracy by residual alone. Repeated interior-frame reconstructions are counted separately.
3. **Temporal behavior:** LuSNAR near-stationary alternation survives the environment change. SPICE has only one of nineteen opposing local rotvec transitions in its saved smoke, with a distinct motion/change event. No new multi-gap closure experiment was authorized or performed, so general temporal consistency remains unproven.
4. **Conditional scalar agreement:** LuSNAR near-stationary VO exceeds its reference; SPICE VO is far below the nominal marker angles. These are different signatures, not evidence of a shared universal rotational bias. The moving LuSNAR control has substantially closer accumulated-angle agreement but nonzero per-pair differences.
5. **Full physical accuracy:** unavailable. Unknown fixed mounting rotations do not invalidate angle invariance, but rigid linkage, reference applicability and physical time alignment must hold. Full RPE, camera/body ATE, heading and same-origin translation errors stay disabled.

Verified facts are timestamp/pixel identity, numerical rotation calculations, observed image changes, accepted support and the environment comparison. Unresolved hypotheses include inaccurate VO under these image conditions, marker orientation quality or applicability, and exposure/state timing mismatch. No new confirmed production implementation defect was established. Neither a LuSNAR simulator defect nor SPICE accuracy follows from this experiment.

## Runtime, tests and artifacts

LuSNAR supervision: 162.817 s for 16 pairs; peak worker 608,567,296 bytes, conservative combined peak 767,209,472 bytes; exit 0 and no budget stop. Limits were 600 s, 2 GiB combined working set, 1 GiB artifacts. New output is approximately 40 MB before final snapshots; exact final size is in checkpoint metadata. No package installation, environment update, security change or GTSAM execution occurred.

Full suite: **158 discovered, 138 passed, 20 GTSAM-dependent skipped, zero failures/errors**, 11.948 s. Eight conditional-rotation tests cover fixed-mount invariance, large integer epochs, antipodal/nonunit quaternions, coverage, independent SLERP, known-axis storage convention, noncommuting composition, scalar-versus-full error, invalid input and paired-population validation. The 11 SPICE adapter tests still pass. The standalone exact quaternion verifier also passed all 100 shifted comparisons.

New/updated diagnostic files: `CROSS_DATASET_ROTATION_PLAN.md`, `tools/conditional_rotation.py`, `tests/test_conditional_rotation.py`, `tools/run_matched_lusnar_controls.py`, `tools/analyze_spice_marker_rotation.py`, `tools/compare_lusnar_environments.py`, `tools/verify_spice_scalar_results.py`, `tools/render_cross_dataset_evidence.py`, and this report. Production estimator and existing capture script remain byte-identical.

Research root Q:
`C:\Users\ihita\.codex\visualizations\2026\10\26\01a17a40-6737-72e1-8280-1a7ebd0d08c1\cross_dataset_rotation_20261207`

- `spice_offline/`: nominal/all-shift per-pair CSV, summary, image diagnostics, selected flow captures and marker/image-motion plot.
- `spice_independent_verification.json`: independent real-data quaternion/matrix checks.
- `supporting_evidence/`: actual frame/difference/flow montage and LuSNAR stereo residual/depth summaries.
- `lusnar_controls_412/`: exact plan, image hashes, runtime/provenance, console log, 16 JSON/NPZ captures and interval summaries.
- `lusnar_comparison/`: per-pair comparison JSON/CSV, aggregate metrics and angle plot.
- `final_tests.log`, final source snapshot, report, artifact manifest and `checkpoint.json`.

## Reproduction and next action

Use the same fresh CMD activation documented in `SPICE_SECONDARY_ENV_REPORT.md`; no package changes. Run from the repository. Substitute full paths for Q and the preserved historical capture root H (`...\lusnar_validation_20261029\fresh_captures`); choose NEW output directories to preserve results.

```text
python -m unittest discover -s tests -v
python tools/analyze_spice_marker_rotation.py --dataset E:\SPICE-HL3 --run E:\SPICE-HL3\experiments\pure_vo_smoke\20261204_moon_slam_opencv412 --output NEW_SPICE_OFFLINE
python tools/verify_spice_scalar_results.py --dataset E:\SPICE-HL3 --analysis NEW_SPICE_OFFLINE --output NEW_VERIFICATION_JSON
python tools/run_matched_lusnar_controls.py --dataset E:\LuSNAR\Moon_1 --historical H --output NEW_CONTROLS
python tools/compare_lusnar_environments.py --dataset E:\LuSNAR\Moon_1 --old H --new NEW_CONTROLS\captures --output NEW_COMPARISON
python tools/render_cross_dataset_evidence.py --dataset E:\SPICE-HL3 --research Q
```

The renderer expects the documented research layout and refuses an existing supporting-evidence directory. No rerun is necessary to inspect current evidence.

**Recommended smallest next step:** an offline SPICE reference-applicability/timing audit centered on these exact raw camera/marker record identities, requesting independent exporter confirmation of marker rigid-body identity, pose frame, attachment and exposure/pose clock relationship. No trajectory fitting. Defer the 200-pair quantitative accuracy benchmark until that conditional interpretation is resolved. A separately approved longer execution-only diagnostic would test coverage, not cure this evaluation blocker, and would need a runtime budget above the prior 600 seconds. It was not run here.
