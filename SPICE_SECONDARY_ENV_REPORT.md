# SPICE-HL3 Phase 1: secondary-environment smoke completed

2026-12-04 — branch `codex/spice-adapter-smoke`, frozen production base `d817094f74467da13b9235732eb089d5863687be`.
The commit containing this report is the adapter checkpoint; its exact hash is recorded separately in the experiment's `checkpoint.json` after commit.

## Decision

The pre-existing `moon_slam` environment can execute the frozen pure stereo VO on the audited SPICE-HL3 rectified stream. Exactly 20 consecutive pairs, published IDs 0–20, completed successfully. This is an **OpenCV 4.12 secondary-environment experiment**, not a numerical reproduction of OpenCV 5.0 and not verified physical trajectory accuracy.

No production `visual_slam` file, LuSNAR loader, estimator threshold, mapping/BA default, Windows security setting, installed package or DLL was changed. No GTSAM, map tracking, BA, loop closure, IMU fusion, GT pose input or trajectory alignment was used. The earlier blocked attempt/report remains preserved.

## Environment and security

- Existing interpreter: `C:\Users\ihita\anaconda3\envs\moon_slam\python.exe`.
- Python 3.10.18; OpenCV 4.12.0 (`opencv_contrib_python-4.12.0.88.dist-info`); NumPy 2.2.6; SciPy 1.15.3. GTSAM absent.
- Fresh child CMD process activated through the existing Conda `Scripts\activate.bat`, after clearing PYTHONPATH/PYTHONHOME and restricting inherited PATH to Windows utilities and Git. Recorded CONDA_PREFIX matches the interpreter. The resulting PATH has no `moon-slam-gtsam` entry.
- The PowerShell Conda hook initially failed; it was not treated as successful activation. An absolute-interpreter probe imported successfully, then proper CMD activation independently succeeded before tests or VO.
- OpenCV imports and required callable APIs passed: SIFT, affine warping/KeyPoint reconstruction, FLANN/BF matching, fundamental-matrix RANSAC, PnP RANSAC, Rodrigues, projection and triangulation. Precise-upscaling constructor works in this environment but is **not enabled in production**. Synthetic SIFT/FLANN operations succeeded; production and geometry regressions provide numerical checks beyond API availability.
- Read-only Code Integrity queries after import/testing and after the smoke found no recent 3077/3033 event naming `moon_slam`. This establishes no observed rejection during these operations, not universal signing certification or permanent policy acceptance. Smart App Control was not modified. The OpenCV 5.0 environment remains blocked.

## Adapter and geometry

`tools/spice_dataset.py` reads the canonical audited association manifest and camera contract. Stable published image IDs, relative manifest paths and integer original camera header nanoseconds are retained. It streams source/target stereo images as unchanged 640×360 uint8 grayscale, validates decoded pixel SHA256, rejects path escape, invalid dimensions, duplicate IDs and invalid timestamp order, and performs no rectification or distortion correction. GT fields do not enter its frame objects.

Calibration is explicitly passed to the original four-image VO interface:

- fx=fy=263.92413330078125 px; cx=327.28759765625 px; cy=177.83309936523438 px.
- Recorded P_left=[K|0], P_right x-translation=-31.625268936157227 px·m.
- b=-P_right[0,3]/fx=0.11982712054647718 m. Right camera centre is +b on left-optical x, not -b.
- CAHV centres are [0,0,0] and [119.82712054647718,0,0] mm; A=[0,0,1], H=K row 0, V=K row 1.
- x right, y down, z forward; manual triangulation uses millimetres, existing motion estimates/integrated poses use metres.
- Relative motion is ^C_source T_C_target; poses map the left camera into its own connected segment's initial-camera reference frame. Integration remains right multiplication.

All 42 selected PNGs decoded in OpenCV and matched their saved raw-MCAP pixel hashes. File-byte hashes and canonical audit-file hashes are also saved. The raw camera interval spans 1.800218 seconds; no decimal CSV timestamp parsing or filename/raw-ID equivalence was assumed.

## Regression evidence

Initial secondary-environment suite: 146 discovered, **126 passed, 20 skipped**, no failures/errors.

Final suite after runner review: 150 discovered, **130 passed, 20 skipped**, no failures/errors; 11.426 seconds. This comprises:

- Existing suite: 134 discovered, 114 passed, 20 GTSAM-dependent skips.
- All **11 adapter tests passed**: projection equivalence against independently specified P matrices, positive disparity/baseline sign, manual metric triangulation, exact-consistent identity PnP, wrong calibration rejection, timestamp precision, IDs, hashes, duplicate/missing identities, path escape and resolution.
- One dependency-free PNG test passed, internally covering all five filter predictors and CRC corruption rejection.
- Four runner tests passed: known reprojection geometry with reordered match indices, no-support handling, each budget boundary, and actual Windows process-memory querying.

Skipped: 3 GTSAM compatibility tests, 11 local-BA tests, 5 information/guarded-BA tests and 1 optimized-map propagation test. Skips are not passes. Full test names and output are in `final_suite.log`. Existing mathematical tests pass under 4.12; this does not establish pixel-for-pixel/pose-for-pose equivalence with 5.0. No real LuSNAR 4.12 control was run in this task.

## Actual 20-pair result

| Quantity | Measured result |
|---|---:|
| Attempted / accepted / rejected | 20 / 20 / 0 |
| Connected segments | 1, image IDs 0–20 |
| Selected estimator | PnP+RANSAC, all 20 |
| PnP and Kabsch reported status | Both success, all 20 |
| Estimated accumulated camera path | 0.019390968 m |
| Estimated start-to-end displacement | 0.018504423 m |
| Final camera position in initial-camera frame | [-0.002686860, -0.011242793, 0.014449708] m |
| Accumulated increment rotation magnitudes | 0.522410143° |
| Composed endpoint orientation magnitude | 0.193006540° |
| Opposing adjacent local rotation vectors | 1 of 19 transitions |
| PnP inlier support | 846–1,713 |
| Final rigid-filter correspondence support | 847–1,715 |

The offline analysis independently checks every stored pose equals the previous pose right-multiplied by its recorded increment (1e-10 tolerance). No rejection increments or segment bridges were fabricated.

The rotation-vector statistic uses adjacent local camera bases and is descriptive; it is neither full SO(3) RPE nor an accuracy comparison with LuSNAR. The early small increments and later larger increments cannot be labelled real motion or error without independently valid reference evaluation. Both estimators passing or PnP winning the existing count rule does not establish estimator optimality.

Per-pair translations, signed rotations, timestamps/dt, support, methods/status, feature counts, geometry and memory are preserved in `pair_00_01.json` through `pair_19_20.json`; a combined table is `analysis\per_pair.csv`. `pose_records.json` contains every accumulated optical-camera pose including the initial identity. `geometry_00.npz` through `geometry_19.npz` retain accepted stereo points, measured pixels and signed residuals.

## Image support and reprojection

- Source-left features: 10,787–11,045; source stereo matches: 2,368–2,491.
- Valid triangulation support: source 2,357–2,482, target 2,349–2,484. Per-pair positive-depth counts are recorded.
- Raw temporal matches: 4,146–9,332; filtered temporal matches: 4,095–9,322.
- Rigid-validator input: 847–1,716; output: 847–1,715.
- Accepted stereo reconstruction residuals: left mean 0.305852 px, median 0.150685 px, p95 0.749730 px; right mean 0.305692 px, median 0.150958 px, p95 0.748754 px.

Residual statistics cover 96,835 reconstructed observations per camera, including repeated reconstruction of interior frames. They are not independent-landmark counts and low residuals do not prove accurate motion. No experimental Phase 5A triangulation change was adopted.

## Resource evidence

- Worker execution 74.855 s; supervised process duration 76.222 s; about 0.262 attempted pairs/s including process overhead.
- Peak worker working set 271,536,128 bytes (258.96 MiB); conservative combined parent/worker peak 417,144,832 bytes (397.82 MiB).
- Initial results plus analysis: 8,587,675 bytes before test/source/report copies; final artifact size is recorded in `checkpoint.json`.
- Dominant stage: feature extraction 42.24 s; stereo matching 8.95 s; triangulation 8.84 s; temporal matching 4.70 s; correspondence finding 3.31 s. Nested stage timings are inclusive and must not be summed twice.
- Parent checked budgets at 250 ms intervals, with successful exit code 0 and no stop reason. Sampling has finite detection latency; no hard OS memory reservation is claimed.

The run used no feature cache or changed frontend thresholds. Diagnostic visualization writes were disabled in the wrapper; offline plots were generated afterward. The two-frame image reader remains bounded.

## Source additions and artifacts

New tools: `spice_dataset.py`, `run_spice_smoke.py`, `spice_preflight.py`, `check_spice_environment.py`, `summarize_spice_smoke.py` under `tools`.
New tests: `test_spice_adapter.py`, `test_spice_preflight.py`, `test_spice_runner.py` under `tests`.
Reports: historical `SPICE_PHASE1_REPORT.md` (blocked attempt) and this report. No production module changes.

Run root:
`E:\SPICE-HL3\experiments\pure_vo_smoke\20261204_moon_slam_opencv412`

Test/preflight root:
`C:\Users\ihita\.codex\visualizations\2026\10\26\01a17a40-6737-72e1-8280-1a7ebd0d08c1\spice_secondary_20261204`

The run includes environment and source hashes, seed 42, one OpenCV thread, calibration, image IDs/hash identities, execution log, resource monitor, result JSON/CSV and estimated-only plot. Test logs, source snapshots, report and final checkpoint are copied alongside results. Prior blocked artifacts are preserved separately. No repeated image extraction was performed to claim repeatability: reproduction is specified, but repeat-run numerical equality is not claimed.

## Reproduction and next step (not executed)

From the repository in a fresh CMD session with no inherited Python paths:

```bat
set "PATH=C:\Windows\System32;C:\Windows;C:\Windows\System32\Wbem;C:\Program Files\Git\cmd"
set "PYTHONPATH="
set "PYTHONHOME="
call C:\Users\ihita\anaconda3\Scripts\activate.bat C:\Users\ihita\anaconda3\envs\moon_slam
python -m unittest discover -s tests -v
python tools/check_spice_environment.py E:\SPICE-HL3 NEW_PREFLIGHT_JSON
python tools/run_spice_smoke.py --dataset E:\SPICE-HL3 --output E:\SPICE-HL3\experiments\pure_vo_smoke\NEW_UNIQUE_RUN
python tools/summarize_spice_smoke.py --run E:\SPICE-HL3\experiments\pure_vo_smoke\NEW_UNIQUE_RUN
```

Do not rerun or extend automatically. Before cross-dataset conclusions, propose two bounded LuSNAR controls in this **same activated environment**: existing near-stationary pairs 13–20 and moving pairs 797–804, fixed calibration/seeds/manual backend. Compare 4.12 versus archived 5.0 feature/support populations, tracking coverage, pose increments and invariant diagnostics, explicitly allowing version-dependent differences. No thresholds should be tuned.

A 200-pair SPICE run would extrapolate to roughly 12.7 minutes at this smoke throughput, exceeding the present 600-second authorization; scene-dependent time and memory remain uncertain. It needs separate approval and a revised budget, not an automatic extension.

Full physical camera-frame ATE/RPE, heading accuracy and same-origin translation errors remain disabled: the marker-to-camera transform and exact timing chain are unresolved. No extrinsics or offsets were fitted. The evidence supports **bounded VO execution readiness**, not validated physical accuracy or generalization beyond LuSNAR.
