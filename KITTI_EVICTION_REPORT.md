# KITTI 04 eviction-aware seeding — B, mixed

**Do not advance to the 270-edge benchmark.** B1 preserved continuous local mapping and lowered endpoint orientation error, but missed both the improvement and preservation gates. The 54.89188 m smoke is development evidence only. No 100 m scores or sequence 10 evaluation.

## Implementation and controls

Linux base b7916372776c70f19fdf48d38bbd4a944cce4366. Implementation a2c7bec, committed plan a45c788, online runner 2de62c6. The sole production file changed is visual_slam/local_mapping.py. MapConfig.eviction_aware_seeding defaults to False. Given an already selected promotion and full window, _expiring computes outgoing IDs without surviving active observations, excluding current transfers. _seed discounts these IDs only for capacity. Duplicate checks still include outgoing landmarks. Existing insertion retires them and retains history. Private staging via deepcopy allows atomic publication, so transient candidate storage can exceed the active budget before retirement. Only committed active slots count and their maximum was 200. Exceptions leave live state untouched. An ordinary BA rejection preserves the unoptimized update and is a stop in the runner. Staging copies historical state and replaces object references on publication. Consumers should use stable IDs. Long-run memory and copying cost are untested. The opt-in flag cannot be combined with Phase 4C dormant capacity accounting.

A runs pure recovery-enabled VO. B0 adds Phase 4A. B1 also enables the new flag. Three independent VO objects, two maps and two optimizers, shared original measurements, adjacent feature cache, manual triangulation, one OpenCV thread, seed 42 per route. Original five keys, 200 landmarks, six shared minimum, Huber 1.345, sigma 1 px, 30 LM iterations. PnP recovery remains disabled by default. No GT, map tracking, loop closure, Phase 7 reconstruction, fitted scale or tuning in the estimator.

One live run. Sealed config and 40 atomic records, SHA256 of seal.json 6a65bb157ecf86cb288b0e05ce6a8966c4410ca5be5aa6b44a93010b88f189cd. All 82 image files, four calibration/time files and previous seal verified. A and B0 reproduced every historical field excluding durations and all archived keypoint arrays matched. Every raw VO pose and increment agreed exactly across all three. Each tracked 40/40 with 31 native successes and nine recoveries (sources 3,4,6,7,10,21,23,31,33). B0 stopped mapping at 10→11 after insufficient shared support. Only raw B0 VO continued after that attempt. The emitted failed map update is in run/edge10.npz. No later B0 map pose is inferred.

## Graph and capacity

Keyframe schedules below use target frame(shared IDs) plus initial frame 0.

- B0 0, 2(109), 3(62), 4(37), 6(15), 9(7), 11(4 rejected).
- B1 0, 2(109), 3(62), 4(37), 6(15), 9(7), 10(54), 11(58), 12(49), 13(50), 14(31), 15(53), 17(46), 18(59), 19(51), 20(56), 21(37), 22(38), 23(31), 24(24), 26(27), 28(33), 30(38), 32(31), 33(26), 34(22), 35(25), 36(36), 37(39), 38(40), 39(44), 40(42).

|Frame / route|Export|Transferred|Seeded|Capacity rejected|Retired|Active|BA|
|---|---:|---:|---:|---:|---:|---:|---|
|9 B0|689|7|0|663|91|109|commit|
|9 B1|689|7|91|431|91|200|commit|
|10 B0|622|6|0|0|0|109|no promotion|
|10 B1|622|54|47|389|47|200|commit|
|11 B0|698|4|91|514|47|153|reject|
|11 B1|698|58|25|522|25|200|commit|

At frame 10 B1 transferred 54/98 (55.1%), below the unchanged 60% trigger. The additional keyframe changed later history. Of 91 new frame-9 IDs, 48 transferred at 10, 29 at 11 and seven at 15. The 58 frame-11 links therefore include other cohorts. The prior fixed-schedule estimate of 32 was not a live prediction. Across 889 B1 post-initial seeds born before the final edge, 421 became shared on a later keyframe. This verifies repeated geometric associations under the existing checks. There are no independent physical feature identity labels.

B0 inserted seven keyframes including the failed update, 291 total IDs, 138 retired, 3,547 capacity rejects. B1 inserted 32, 1,122 total IDs, 922 retired, 13,911 capacity rejects over a much longer period. Every B1 reserved set equalled actual retirements, none overlapped transferred IDs, active sets agreed with window references, and no new single-view seed counted as shared. B1 had 31/31 connected commits, minimum seven shared, 3–5 iterations, zero measured anchor motion. B0 committed 5/6 with 3–4 iterations. Pooled training RMS weighted by final stereo observation counts, including repeated windows, fell from 0.5763 to 0.4501 px for B0 and 0.5099 to 0.4215 px for B1. The B1 pool contains 11,026 stereo observation pairs.

## Sealed offline left-camera evaluation

Initial pose anchoring only. Position RMSE includes the origin. One-step relative error uses inverse estimated increment times reference, translation norm and full SO(3) angle. Online poses are the current outputs at capture. Retrospective poses use anchor history saved at each comparison end, excluding future frames. The original smoke included the failed edge's propagated pose. This protocol excludes it, so the common end is 10.

|Frames / route|Path m|RPE mm RMS|RPE deg RMS|ATE m RMS|End m|End deg|Held median / P90 / RMS px|
|---|---:|---:|---:|---:|---:|---:|---|
|0–10 A|13.4964|38.834|0.07504|0.20685|0.28618|0.67043|0.4447 / 1.3836 / 5.6824|
|0–10 B0 online|13.6012|52.134|0.08254|0.25582|0.35710|0.28065|0.4587 / 1.4505 / 5.7188|
|0–10 B0 retro|13.6012|51.371|0.07948|0.25228|0.35710|0.28065|0.4623 / 1.4040 / 5.6934|
|0–10 B1 online|13.5260|57.993|0.08513|0.24687|0.27939|0.17937|0.4879 / 1.6594 / 5.7341|
|0–10 B1 retro|13.5252|47.283|0.07519|0.21544|0.27939|0.17937|0.4384 / 1.4556 / 5.6805|
|0–40 A|55.7170|30.902|0.06972|0.49525|0.86636|2.01097|0.4669 / 1.5527 / 3.5229|
|0–40 B1 online|55.9866|46.842|0.07139|0.68170|1.11220|0.61246|0.5154 / 1.8497 / 3.5814|
|0–40 B1 retro|55.9853|39.170|0.06412|0.69198|1.11220|0.61246|0.4628 / 1.6508 / 3.5426|

Reference paths 13.24332 and 54.89188 m. Same held observations per interval, 1,193/15,000 and 3,756/59,818 recruited respectively, all retained under common projection checks. The original independent corner/LK criterion excludes detections within 4 px of ASIFT. It shares the imagery, has its own disparity and tracking uncertainty, and retains outliers. No residual trimming. Independent relative displacement and trace-angle checks corroborated the full interval results.

### Gate versus matched 0–40 VO

- Exact inputs and increments, original B0 replay, connectivity, gauge and capacity passed.
- Required >=5% retrospective improvement failed. ATE increased 39.72% and median prediction error fell only 0.89%.
- Preservation failed. Online and retrospective translation RPE increased 51.58% and 26.76%, ATE increased 37.65% and 39.72%, endpoint position increased 28.38% in both. Held P90 increased 19.13% and 6.32%. Online median also increased 10.39%.
- Within the 5% limit were both rotation RPEs (+2.41%, -8.03%), endpoint orientation (-69.54%), both held RMS values (+1.66%, +0.56%) and retrospective median.

The comparison isolates the scheduling effect relative to B0 only over ten connected edges. Full B1 versus A measures the combined mapping and optimization effect. It cannot isolate the long-horizon contribution of the seeding change. No 270-pair or sequence 10 run.

## Resources, tests and reproduction

Joint wall to last edge 195.46 s. Peak process RSS 458.64 MiB. All routes share the process, so individual peaks cannot be isolated. Matched 10-edge frontend plus route compute A 41.88 s, B0 43.25 s, B1 44.14 s. Full shared frontend 148.49 s, A incremental 9.73 s, B1 incremental 20.24 s. Totals A 158.22 s and B1 168.73 s, about 6.6% additional work. Times exclude joint serialization and offline scoring. Preflight 261 passed. Final pytest 263 passed, 35 subtests passed, 14 warnings, one Windows working-set skip. All GTSAM tests ran.

The first score writer could not serialize a NumPy boolean. Conversion to a Python bool left gate arithmetic untouched. Offline scoring alone repeated into verified. All previously written tables, pose and residual files in score matched verified byte for byte. No second VO or mapping run.

WSL evidence /home/ihita/projects/kit04_eviction_v1. Use the same .venv. D=/home/ihita/projects/kit04_ba_wsl_v1. P denotes a fresh evidence directory. Online command documents the one completed run and requires separate authorization to repeat. Scoring and review can read the sealed records into fresh output directories.

```sh
python -m pytest -q -rs
timeout 1200 python -u -m tools.kitti_eviction_run "$D/run" "$P/run"
python -m tools.kitti_eviction_score "$P/run" "$P/verified"
python -m tools.kitti_eviction_review "$P/run" "$P/verified" "$P/review"
(cd "$P" && sha256sum -c SHA256SUMS)
```

run/edgeNN.npz holds JSON record bytes and keypoints. SHA256 increment hashes use row-major little-endian float64. verified/inventory.csv lists all 120 route attempts. verified/common and available files contain per-step metrics, poses and held samples (XYZ, target left pixels, common validity, residuals in summary route order). review/cohorts.csv tracks repeat observations. The initial seeds are recorded on the first call. Keep both defaults off and the pure VO baseline for accuracy comparisons.
