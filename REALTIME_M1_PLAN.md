# M1: causal streaming stereo VO. Protocol, frozen before the candidate exists

## Question
How far is the preferred pure VO estimator (manual triangulation, `pnp_recovery=True`, no map, no BA)
from real time on this machine, and how much of the gap closes **without changing its estimates**?
M1 is a runtime and interface milestone. It cannot improve accuracy and will not be reported as doing so.

## Data and environment
KITTI 04 frames 0-40 only (previously used development interval, 54.892 m). Sequence 10 stays untouched.
WSL 2, Ryzen 9 7945HX (16C/32T), 15 GiB, `.venv` Python 3.11, OpenCV 4.12. No other load during timed runs.
References are the sealed VO records (route A) in `kit04_eviction_v1/run`. Reference poses are read only by
the offline scorer, after predictions are written.

## Arms
- **Baseline**: unmodified `ImprovedVisualSLAM.process_frame_pair`, RNGs reset to 42 before each edge, one
  OpenCV thread, edges 0-9 (about 6 s each, so 10 edges keep the run near a minute).
- **Replay**: accelerated components, archived RNG order (each stereo pair matched twice from different
  RNG states, as the archive did). Edges 0-39. Tests numerical equivalence only.
- **Streaming**: single-frame `push`, each frame extracted, stereo matched and triangulated once, then
  reused. Fixed seed per matching task. Edges 0-39, three timed repeats.
- **Seed ensemble**: Replay with seeds 1, 7, 42, 123, 2024. Measures how far results move from matcher
  randomness alone. This is the justified tolerance for Streaming.

## Timing definitions
Latency runs from decoded stereo pair in memory to returned pose. File read and PNG decode are reported
separately. Debug PNG writing in the baseline is reported separately and excluded from its latency.
Queue behaviour is computed from measured service times and real KITTI timestamps for one worker:
FIFO (backlog, final lag) and latest-frame-only (skipped frames). It is a simulation of arrivals.
It does not test accuracy with skipped frames.

## Gates
1. Baseline transforms equal the archive bit for bit on edges 0-9 (else the baseline is not the estimator).
2. Replay: keypoints equal the archive exactly, same method and recovery decision and inlier count on
   40/40 edges, max transform element difference <= 1e-9.
3. Streaming: 40/40 edges. ATE RMSE, endpoint position, endpoint orientation, translation RPE and rotation
   RPE each no worse than max(ensemble maximum, 1.05 x archived value).
4. Streaming P95 latency at least 5x below baseline P95. The 100 ms deadline (10 Hz) is reported
   pass/fail, but is not an M1 gate: profiling already indicates it is out of reach with 21-view ASIFT.
5. Retained estimator state does not grow with frame count. Nothing written to disk by the estimator.
6. `push` rejects non-increasing timestamps. A failed edge returns LOST with no pose. No extrapolation.
7. Streaming repeats give identical poses. Existing default behaviour unchanged, full test suite passes.

Failures are reported, not tuned away.
