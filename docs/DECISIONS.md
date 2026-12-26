# Decisions

Newest first. A changed decision gets a new entry, and the old one stays.

| Date | Decision | Why |
|---|---|---|
| 2026-12-26 | Global bundle adjustment stays off by default until step 4d is done | It passed its final test, but one wrong step can still go unnoticed (plan: GLOBAL_BA_PLAN.md) |
| 2026-12-23 | Global bundle adjustment becomes step 4c, after the drift work and before relocalization | Approved by Hitang. It needs good measurements and the missed loops first |
| 2026-12-23 | The stereo camera is the only sensor. No IMU or any other sensor, not even as an option | Decided by Hitang |
| 2026-12-22 | Finished work reaches `dev` through pull requests, no longer by a direct push | Requested by Hitang. Tests and review happen before the merge, and each step gets one page that explains it |
| 2026-12-22 | Use the refined window of five keyframes, off by default. Replaces the 2026-12-21 rule on bundle adjustment for the lunar pipeline | Average error down 32% on Moon_1 to 3 and 27% on unseen Moon_4 (report) |
| 2026-12-22 | Never accept a revisit because many points agree | The simulated ground repeats every 4.12 m, with up to 1,954 agreeing points on a wrong tile |
| 2026-12-21 | Do not tune to Moon_1 frames 117-130 | The reference disagrees with the photos there: 1.71 px against .27 for VO (study) |
| 2026-12-21 | Judge tilt fixes with direct long-gap photo matches as well as the reference | Comparing two chained paths pointed at the wrong culprit (same study) |
| 2026-12-21 | Every pipeline run shows in a private live view, except speed tests | Requested by Hitang. Tested not to change results |
| 2026-12-21 | Complete, accurate SLAM on Moon images first, real time last | Requested by Hitang |
| 2026-12-21 | No GPU for the Moon rover. GPU only for research and an Earth rover | Energy budget |
| 2026-12-21 | Compare methods over at least five random seeds | The seed alone moves KITTI 04 error between .495 and .570 m (M1) |
| 2026-12-21 | Keep bundle adjustment off by default | On KITTI 04 frames 0-40 it raised average position error from .50 to .69 m (audit) |
| 2026-12-14 | Do not force 3D points onto the left viewing ray | It cut rotation error 42% but had mixed effects overall (Phase 7) |
| 2026-12-14 | Add PnP recovery, off by default in the original estimator. Streaming turns it on | It closed all 80 gaps in the paired KITTI 04 run without changing any other step (Phase 5) |
| Before 2026-12 | Keep ASIFT | Faster matchers gave Hitang wrong stereo and temporal matches on Moon images. No recorded benchmark in this repository |
| Standing | KITTI 10 stays unseen until final validation | An honest test needs data that never influenced a choice |
| Standing | The estimator never reads a true path, and scale is never fitted | Otherwise the accuracy claim is meaningless |
