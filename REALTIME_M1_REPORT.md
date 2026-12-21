# M1: causal streaming stereo VO. Results and roadmap

**The pipeline is not real time.** Streaming runs at 1.57 stereo pairs/s on a desktop-class laptop CPU,
against 10/s for KITTI. It missed all 120 of 120 100 ms deadlines. M1 made the estimator 8.8x faster at P95,
gave it a causal interface, and left its estimates unchanged apart from matcher seed order. Accuracy did not improve.

[Protocol](REALTIME_M1_PLAN.md) committed at a5f2265 before the candidate, candidate at 430e24b.
KITTI 04 frames 0-40 only. Sequence 10 untouched. Evidence: `/home/ihita/projects/kit04_stream_m1_v1`.

## Gates
| Gate | Result |
|---|---|
| 1 Baseline transforms equal archive, bit exact, edges 0-9 | PASS |
| 2a-c Replay keypoints, decisions, inliers | PASS (inlier counts checkable on edges 0-9 and all recoveries) |
| 2d Replay transforms within 1e-9 | **FAIL**, max 1.91e-9 |
| 3 Streaming accuracy within seed ensemble | PASS |
| 4 P95 at least 5x lower | PASS, 6515 to 744 ms |
| 5 Bounded retained state, no files written | PASS |
| 6 Ordering, loss without pose, new segment | PASS (tests/test_stream_vo.py) |
| 7 Three repeats identical, full suite passes | PASS |

2d: 38/40 edges are bit exact. On sources 20 and 21, restoring scalar triangulation gives exactly zero
difference, so the cause is rounding in vectorized triangulation. The threshold was not changed.

## Latency (decoded images in memory to pose, ms)
| | Baseline (n=10) | Streaming (n=120, 3 runs) |
|---|---:|---:|
| P50 / P90 / P95 / max | 6135 / 6266 / 6515 / 6763 | 624 / 714 / 744 / 798 |
| Standard deviation | 220 | 50 |
| Pairs per second | 0.162 | 1.57 |
| Features | 4507 | 433 |
| Stereo, triangulation, temporal | 434 + 723 + 217 | 117 together |
| Gate, consensus, PnP | about 138 | 70 |

Stage values are medians. Baseline tails come from ten samples. Excluded: read 11 ms, PNG decode 4 ms, and
in the baseline 77 ms of debug images. The baseline uses one OpenCV thread, streaming eight workers, so
part of the gain is more cores, not less work. Resident memory levelled near 1.6 GiB (peak 1.83) against
about 0.26 GiB (peak 0.42), a real cost for rover hardware.

Simulated arrivals at KITTI timestamps: FIFO ends 21.7 s behind after 4 s of driving, 33 frames waiting.
Taking only the newest frame processes 8 of 40. Accuracy with those skips was not tested.

## Accuracy, and how much is matcher randomness
| | ATE m | End m | End deg | RPE mm | RPE deg |
|---|---:|---:|---:|---:|---:|
| Archived VO (seed 42) | .495 | .866 | 2.011 | 30.90 | .0697 |
| Same estimator, seeds 1, 7, 42, 123, 2024 | .495-.570 | .866-.972 | 1.902-2.012 | 30.90-34.99 | .0697-.0706 |
| Streaming | .518 | .904 | 1.966 | 31.81 | .0693 |

Changing only the FLANN seed moves ATE by up to 15%. The archived seed was the best of five on ATE,
endpoint and translation RPE. A single-seed difference of a few percent that involves rematching is not
evidence on this interval. The BA position regression (ATE .692 m, RPE 39.17 mm) lies outside this whole
range, so that negative result stands, although BA itself was not repeated across seeds.

## Exploratory: the vertical stereo offset is not a SIFT artefact
Not preregistered. Phase 6 found a left-minus-right row offset that varies across the image and biases
rotation, source unresolved. Median offset by image column, left to right, 11 frames:

| Method | px |
|---|---|
| Phase 6, 21-view ASIFT, 270 edges | -.247 -.130 -.006 +.191 +.423 +.484 |
| LK optical flow, no descriptors | -.281 -.289 +.005 +.293 +.423 +.666 |
| SIFT, one view | -.139 -.129 +.005 +.215 +.366 +.458 |

Three measurements agree in sign and gradient, so matching and affine views are not the source. It is in
the images relative to the published rectification. Residual calibration is the leading hypothesis, not
proven. Outer columns are noisy.

## Architecture assessment
**Works:** consecutive stereo VO with recovery, frame conventions, evidence chain, explicit loss, and now
causal single-frame streaming.

**Fails:** 20.9 m and 10.0 deg drift over 393.6 m. BA worsens position. Nothing meets 10 Hz.

**Prototype only:** local map, BA, loop closure, place recognition. Loop closure uses thresholds labelled
"LOWERED for debugging", re-extracts features, and has no accuracy validation.

**Not streaming:** `process_image_sequence` loads every image first and ends in an interactive plot that
waits for Enter. `StreamingStereoVO.push` is the only online path. Mapping is not connected to it.

**Demonstrated error sources:** same-direction rotation error dominates endpoint drift (Phases 5-6).
Position loss in BA comes from its translation corrections. Matcher randomness as above.
**Hypotheses:** residual stereo calibration as the origin of that rotation bias. Distant low-disparity
points with uniform weights as the BA translation problem.

**Loose settings worth testing:** rectified stereo accepts 50 px row difference and 20 px triangulation
error, and PnP weights every point equally regardless of depth uncertainty.

**Can Python reach 10 Hz here?** Orchestration probably can: heavy work already runs in native code. The
21-view ASIFT cannot. It is 433 of 624 ms with eight workers. One SIFT view takes 41-84 ms per image, so
the frontend must change, which changes estimates and needs its own accuracy test.

## Roadmap
Each milestone is preregistered. Accuracy comparisons use at least five seeds and report the spread.
Numeric targets are proposals, to be confirmed when each protocol is frozen.

| | Goal | Accept when |
|---|---|---|
| **M2** Stereo geometry | Estimate a smooth row-offset correction from images alone, on data separate from the test interval. Tighten the row gate separately | Offset below .1 px in all columns on unseen frames. Rotation RPE and endpoint orientation at least 20% better than the seed mean, ATE no worse, withheld P90 no worse |
| **M3** 10 Hz frontend | One-view detection or tracked corners, against ASIFT | P95 at most 100 ms, no backlog on 04, 270/270 edges, accuracy within the M2 seed spread, peak below 1 GiB |
| **M4** Uncertainty-weighted motion | Weight by stereo depth covariance, report pose covariance | Under 1.5% translation and .010 deg/m at 100-300 m on 04 and one more development sequence. Errors inside stated 95% bounds 90-98% of the time |
| **M5** Failure detection | OK / DEGRADED / LOST from calibrated evidence, with injected blur, darkness, blank frames, drops | Every injected edge over 0.5 m or 1 deg flagged, false alarms under 1% |
| **M6** Local optimization, reopened | Only with M4 covariances, asynchronous | ATE and translation RPE both better than VO beyond the seed spread, withheld P90 no worse, added pose latency under 10 ms |
| **M7** Relocalization, loops | On a development sequence with revisits | No false loop accepted, ATE at least 30% better after closure |
| **M8** Holdout, then lunar data | One frozen run on sequence 10, then LuSNAR | Holdout within 25% of development error. LuSNAR camera scoring only once its extrinsic is verified |
| **M9** Rover hardware | Port hot paths, soak test | Agreed rate at P99 on the real computer, 8 h without memory growth or missed fault |

M2-M3 are near term. M4-M6 depend on their results. M7-M9 are long term. Stereo odometry always drifts
without an outside reference. Bounding drift needs revisits, an orbital map or absolute heading.

**Needed for a real rover:** compute board and power budget, camera model, baseline, shutter, sync and frame
rate, calibration data including thermal change, camera-to-body extrinsics, IMU, wheel or sun-sensor
availability, speed and turn rate, required position accuracy, and what the rover should do when LOST.

## Reproduce
Run timed arms alone, each into a new directory.
```bash
python -m tools.stream_replay baseline OUT/baseline
python -m tools.stream_replay stream OUT/stream1      # also stream2, stream3
python -m tools.stream_replay replay OUT/replay42 42  # also seeds 1, 7, 123, 2024
python -m tools.stream_score OUT
python -m tools.stereo_row_field
```
Suite: 272 passed, 1 skipped, 35 subtests, run in four parallel groups. GTSAM factor checks passed.
