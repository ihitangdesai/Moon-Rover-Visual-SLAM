# Changelog

Newest first. Git history has the detail.

## 2026-12-26
- **Step 4c done, global bundle adjustment in the pipeline,** off by default: `live_run ... all`, or `KeyframeStereoVO(window=5, relief=True, every=1, choose=True, whole=...)`. At the end of a drive the whole path, all patches of ground, the loops and the camera's calibration are solved together, then all photos are looked at again. It equals the tested offline path, resumes, and works with the live page.
- **Final test passed, 6 of 6 marks,** on two drives never used before. Average error after the best fit: KITTI 07 from 1.60 to .69 m, a Moon laboratory from 9.1 to 4.6 cm. All 61 loops on the road were right.
- **Known weakness:** a single wrong step can go unnoticed. On KITTI 07 a truck crosses in front of the car, and the path is 2.3 m off within one second. In the laboratory two of five runs take a wrong step of 6 to 7 cm on gravel that looks alike everywhere. Published results on KITTI 07 are better than ours. Next step.
- **Sixth code review:** 6 findings, all in tools and in the live page, all fixed with a test. No result changed. The live page now also shows photos that are only followed, and a photo that cannot be read for a moment no longer costs a whole drive.
- **Found while building it in:** on KITTI 06 the finished program first ended .49 mm away from the tested tools. The points behind every loop had been rounded in another order, which changed the loops' weights in the 8th digit, and every further look at the photos enlarges such a difference. A second, smaller rounding turned up on the way. Both fixed, each with a test.
- **A fault in the test tools, found the same way:** on the Moon they looked for loops with 3D points from older files, computed with the middle of the photo half a pixel off. The program itself never did. On Moon 5 the two were .80 mm apart. With right points they agree there as well (2,231,306 views, 1,599 photos). Repaired, with a test. No number in the README depends on it.
- **Progress page** for long runs, on the own computer only: `python -m tools.progress PLAN.json`.

## 2026-12-25
- **One rule for the key photos** instead of every fifth photo: a new one when less than 35% of the last one's ground is found again. All 10 marks passed on the used drives, average error after the best fit 32% lower than before.
- **Found:** the true path of KITTI looks about a quarter of a degree away from where the camera looked. Measured on one road and taken out on another of the same day, it lowers KITTI's own measure of our error there by over 40%.

## 2026-12-24
- **The program checks its own camera:** a lens or a camera that differs from its file is noticed and corrected from the photos of the drive. First attempt failed (13 of 17 marks), passed after the patches were measured again with straightened photos.
- **The whole drive in one calculation:** first attempt failed (30 of 34 marks), the second passed.
- **One rule for loops** on the Moon and on roads: first attempt failed (12 of 15 marks), the second passed.
- **False steps** are noticed by a second look, and mended. KITTI 05 had up to three per run, now none.

## 2026-12-23
- **Fifth code review:** 5 findings in the new drift method. Four were gaps in its test tool and are fixed. One is a known limit: a very dark photo pauses the shared refinement for up to four key photos. The method and its results are unchanged.
- **New method in the pipeline,** off by default: `KeyframeStereoVO(window=5, relief=True)`, or `live_run ... relief`. It equals the tested offline path over a whole drive of 1,599 photos, resumes, and works with the live page. With too few patches, for example in deep shadow, ASIFT's motion is kept.
- **As fast as before on the Moon:** the new method takes 1.5 s per photo on a laptop, like the old one, and 1.6 instead of 1.2 s on the road. Its work runs in one thread now, because several threads had slowed it down.
- **Known weakness:** with loop closure on top, the end of the Moon_5 drive fits better (1.2 instead of 9.8 cm off), but the average error from the start grows from 4.8 to 15.8 cm. The correction still assumes the older, larger drift. Global bundle adjustment is the next step.
- **Final drift test passed:** on two Moon drives never used before, the average error falls from 16.5 to 2.2 cm without loop closure. 50% lower was needed, 87% was reached.
- **Cause of the drift found:** small rocks and bumps were treated as flat ground. A new method that uses their real shape and holds on to far landmarks lowers the average error on Moon_2 to 5 from 43.9 to 5.1 cm without loops. Not proven yet, not in the pipeline.
- **Three fixes for the Moon drift failed their mark:** the best lowers the average error by 3.9%, 20% was needed. Nothing adopted.
- **Less drift started:** a study found the image centre half a pixel off and a steady distance-dependent error in the stereo matches. Three fixes are being tested, stereo camera only.
- **Fourth code review:** 6 findings in loop closure, all fixed. No result changed.
- **Step 4 done, loop closure in the pipeline,** off by default: `KeyframeStereoVO(window=5, loops=...)`, or `live_run ... loops`. It equals the offline result, resumes, and leaves the original path unchanged. The live page shows the loops.
- **Moon_5, second attempt passed** with a new distance limit: average error .48 to .08 m, no false loop. Not an unseen test, because the limit was changed after the first attempt.
- **Final Moon test of loop closure failed:** on Moon_5 no loop was accepted, because the estimated drift was just above the safety limit. The path itself is good, .48 m average error over 415 m.
- **Final road test of loop closure passed:** average error on KITTI 00 falls from 51.5 to 8.9 m, with no false loop among 2,531.

## 2026-12-22
- **Guided matching** looks only near the predicted position. It recognises opposite views in 36% of the test pairs instead of 23%, and further away. Being tested next.
- **Loop closure on real roads:** average error 83% lower on KITTI 05 and 60% on KITTI 06, no false loop. The first try accepted 10 false loops on 06, so now every loop needs two others that agree.
- **Loop closure on Moon out-and-back drives:** the rover recognises the place in every run and ends .4 cm off instead of 14 cm. No false loop up to 2 m of added drift. One mark failed: average error 1 cm worse on Moon_2.
- **Fixed:** the path correction ignored right loops when the correction was large.
- **Step 4 started, loop closure:** the matcher recognises ground seen from the opposite side, but only from about 2 to 6 m. Further away it picks a wrong ground tile.
- **Step 3 done:** the full pipeline with the local map ran four Moon routes without losing a photo and equals the scored result. New README results and chart.
- **Third code review:** 6 findings fixed, all in checking and display tools. No result changed.
- **Local map in the pipeline,** off by default: `KeyframeStereoVO(window=5)`, or `live_run ... map`. `tools/window_run.py` runs it resumably.
- **Step 3 confirmed offline:** refining five keyframes together cuts average error 32% on Moon_1 to 3 and 27% on unseen Moon_4.
- **Found:** the simulated ground repeats every 4.12 m, so many agreeing points can still be a wrong match. Matters for loop closure.
- **Full pipeline run** with corrected SIFT on Moon_1, Moon_2 and Moon_3, one seed: no lost photo, same motion as the recordings.
- **Second code review:** 9 findings fixed. Tools now refuse mixed or mislabelled recordings, and the README states its measurement conditions.
- **Step 2c done:** corrected SIFT positions in the keyframe pipeline, confirmed on Moon_3. Average error .63 to .35 m on Moon_1.
- **Corrected:** the README chart showed height upside down. The first version climbed and the current one sinks. Error sizes are unchanged.
- **Code review:** 12 findings fixed, among them safer resuming, a memory guard that cannot hang, and one bad point no longer switching
  off refinement. `live_run` uses the baseline for KITTI until the keyframe method suits its speed.
- **Automatic tests:** GitHub runs every test on each upload to `dev` or `main`. `pytest` added to the requirements.
- **Keyframe pipeline:** `visual_slam/keyframe_vo.py` brings the confirmed motion method into streaming, with the same accuracy. Now the default for `live_run`.
- **Step 2b confirmed:** strict rows, four-photo refinement and 5-frame steps cut position error on Moon_1 and Moon_2. Offline so far.

## 2026-12-21
- **GitHub:** experiment plans and reports are kept local only.
- **README:** rewritten for visitors, with the baseline path drawn by `tools/readme_figure.py`.
- **Memory guard:** parallel runs start only if they fit in memory, after an overloaded run was lost when Linux restarted.
- **Docs:** architecture, decisions, roadmap, experiment index, data guide, and a test that keeps them linked.
- **Step 2a:** traced the Moon_1 rotation error to two causes. Added a four-source comparison tool.
- **Engineering:** corrected README, contribution guide, one-command tests, verified local backup. Commits now carry Hitang Desai's name.
- **Live view:** private page that shows each run as it happens.
- **Site:** plain-language story, 3D map and full replay of the Moon_1 run.
- **Lunar baseline:** full Moon_1 run recorded and scored.
- **Streaming:** frame-by-frame interface, 8.8 times faster than the original on KITTI 04.

## Before 2026-12-21
- Estimator corrections, optional mapping and bundle adjustment, and the KITTI, LuSNAR and SPICE studies.
  See the [experiment index](docs/EXPERIMENTS.md).
