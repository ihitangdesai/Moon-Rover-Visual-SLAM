# SPICE-HL3 Phase 1 — implementation draft, execution blocked

Date: 2026-12-04. Branch: `codex/spice-adapter-smoke`.
Base/HEAD: `d817094f74467da13b9235732eb089d5863687be`.

**Phase 1 is incomplete. No VO pair has been processed.** The checkout was clean at the frozen checkpoint before creating the separate branch. All existing tracked source files, LuSNAR loaders, estimators and controls remain unchanged. No new validated checkpoint is claimed; the additions remain uncommitted pending execution tests.

## Implemented, pending executable validation

- `tools/spice_dataset.py`: separate reader using canonical association paths, published IDs and integer raw camera header times. It retains metadata only, streams two stereo frames, requires unchanged 640×360 mono8 pixels, checks decoded pixel SHA256, and performs no rectification/resizing. GT fields are excluded from the frame objects.
- `tools/run_spice_smoke.py`: fixed IDs 0–20, seed 42, one OpenCV thread, explicit manual triangulation, existing four-image pure-VO interface, no mapping/BA/loop closure/GT. Diagnostic wrappers record feature/match counts, triangulated geometry, positive depths, both-camera signed reprojection residuals, temporal/rigid support, estimator summaries, motions, segmented poses and timings. A parent supervises the worker at 250 ms intervals with 600-second, 2-GiB worker working-set and 1-GiB artifact limits. These supervision/integration paths have not executed and are not yet validated. Like any sampled monitor, enforcement can overshoot a threshold between samples.
- `tests/test_spice_adapter.py`: 11 deterministic tests for recorded projection equivalence, baseline sign/scale, production manual triangulation, exact-consistent identity PnP, rejection of LuSNAR calibration, integer timestamps, stable IDs, hash mismatches, duplicate/missing IDs, path escapes and wrong resolution. Their OpenCV import is currently blocked, so none is reported passing.
- `tools/spice_preflight.py`: dependency-free offline PNG CRC/pixel verification and saved audit hash verification; it does not replace the production image decoder.
- `tests/test_spice_preflight.py`: independent known-pixel checks covering all five PNG filter types and CRC corruption rejection.

## Verified inputs and geometry interpretation

Canonical sources are `E:\SPICE-HL3\manifests\final_audit_20261030\camera_contract.json` and `verified_stereo_gt_associations.csv`, with the existing final audit and benchmark plan retained. Saved final-manifest file hashes were rechecked successfully by the preflight.

All 21 selected stereo frames (42 PNG files) independently decoded as noninterlaced mono8, 640×360. Their decoded byte hashes match the saved raw-MCAP association hashes. PNG chunk CRCs passed. New file-byte hashes were also recorded. No raw-ID/filename-index assumption was made.

The selected camera timestamps are strictly increasing integer nanoseconds; IDs 0–20 span 1.800218 seconds. The original published filenames and timestamps remain untouched.

Recorded K: fx=fy=263.92413330078125 px, cx=327.28759765625 px, cy=177.83309936523438 px. P_left=[K|0]; P_right[0,3]=-31.625268936157227 px·m, other translation entries zero. Thus b=-P_right[0,3]/fx=0.11982712054647718 m. With x right, y down, z forward, the right camera centre is +b along left x; right-camera coordinates subtract this centre. CAHV receives centres [0,0,0] and [119.82712054647718,0,0] mm, A=[0,0,1], H=K row 0, V=K row 1. Existing triangulation returns millimetres; existing pose estimation performs its established metre conversion. No estimator mathematics was changed.

This is the audited rectified stream with zero distortion and identity rectification. No earlier conflicting intrinsic JSON is used. The executable production triangulation/PnP equivalence tests still require a functioning OpenCV environment.

## Exact execution blocker and test status

Both sandboxed and unsandboxed execution in `C:\Users\ihita\anaconda3\envs\moon-slam-gtsam` fail when importing cv2:

> ImportError: DLL load failed while importing cv2: An Application Control policy has blocked this file.

Windows Code Integrity events 3077/3033 independently identify:

`C:\Users\ihita\anaconda3\envs\moon-slam-gtsam\Library\bin\opencv_xfeatures2d500.dll`

Policy ID `{0283ac0f-fff1-49ae-ada1-8a933130cad6}` reports unmet Enterprise signing requirements. This is an OS policy rejection, not an automatic tool-approval rejection or a geometric regression. No security setting, DLL, package or environment was changed to bypass it.

- Existing suite attempt: unittest reported 36 loader/test entries, 35 import errors. This is **not** a 134-test completed run and does not verify the previous passing suite.
- New adapter module: one unittest loader error before its 11 tests could run.
- Dependency-free PNG regression: **1/1 passed**, internally covering five filter types and corruption rejection.
- Python syntax compilation passed for the adapter, smoke runner, preflight and adapter tests.
- Actual OpenCV image decoding, adapter integration, resource monitor, production geometry tests and smoke execution: **unrun**.
- Existing LuSNAR loader compatibility: source unchanged; executable regression validation blocked with the rest of the suite.

## Smoke results and resources

Attempted VO pairs: **0**. No trajectory, per-frame motion, estimator support, tracking success/failure, runtime throughput or peak smoke memory is available. No fabricated identity increments or disconnected-frame bridges were produced. The 20-pair authorization remains unused. No longer benchmark was launched.

Preflight evidence is saved under:

`E:\SPICE-HL3\experiments\pure_vo_smoke\20261204_phase1_preflight_blocked`

Files include `input_verification.json`, baseline and adapter test logs, `spice_preflight_tests.log`, `windows_code_integrity.json`, this report and a draft source snapshot/manifest. This is a blocked preflight directory, not a completed smoke experiment. Dataset images, archives, historical results, `E:\LuSNAR` and `E:\slam_analysis` were not modified.

## Reproduction after environment restoration

Run from the repository in PowerShell, using the same approved environment; do not change estimator parameters:

```powershell
$env:PATH='C:\Users\ihita\anaconda3\envs\moon-slam-gtsam\Library\bin;'+$env:PATH
& C:\Users\ihita\anaconda3\envs\moon-slam-gtsam\python.exe -m unittest discover -s tests -v
# Only after passing geometry/integration checks; choose a NEW output directory.
& C:\Users\ihita\anaconda3\envs\moon-slam-gtsam\python.exe tools/run_spice_smoke.py --dataset E:\SPICE-HL3 --output E:\SPICE-HL3\experiments\pure_vo_smoke\NEW_UNIQUE_RUN
```

The runner refuses an existing output directory. Before execution, finish reviewing/testing its monitoring and instrumentation. The preflight is independently reproducible with `python tools/spice_preflight.py --dataset E:\SPICE-HL3 --output NEW_JSON_PATH`; it refuses an existing output file.

## Decision and next action

Input pairing/provenance is verified. The adapter is drafted but **not yet validated or committed**. Restore the approved OpenCV environment through the system administrator/software-signing policy owner, then run the full tests and only the authorized 20 pairs. Do not bypass Application Control. No 200-pair recommendation can be supported by an unexecuted smoke test.

The marker-to-optical-camera physical transformation remains unresolved independently of this software blocker. Full physical camera ATE, SO(3) RPE, heading error and same-origin translational RPE remain disabled. No calibration fitting, timing fitting or GT-based initialization occurred.
