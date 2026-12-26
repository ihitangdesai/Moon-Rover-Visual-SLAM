# Architecture

## From photos to a path
Entry point: `KeyframeStereoVO.push()` in `visual_slam/keyframe_vo.py`. It measures each frame against a keyframe, renewed every 5 frames,
leaves out stereo pairs more than 1.5 px off the common row, and refines PnP on all four images (`stereo_motion.py`). If the keyframe
fails, the previous frame is tried once. With `window=5` (off by default) each keyframe is also matched to the two before the last one, and
the last five keyframes and their points are refined together (`window.py`). With `loops=...` (off by default, needs the window) old places are recognised
and the path is corrected, see below. With `relief=True` (off by default, needs the window) `relief.py` does the refining instead, see below. The table describes the shared steps and the earlier baseline.

Baseline: `StreamingStereoVO.push()` in `visual_slam/streaming.py`. It takes one stereo pair and returns one pose or an
explicit loss. It runs the reference estimator in `visual_slam/slam_core.py` with parallel versions of the slow parts.

| Step | What happens | Code | Settings that matter |
|---|---|---|---|
| 1. Features | ASIFT: SIFT on 21 simulated views of each photo | `streaming.py`, `feature_extraction.py` | 6 tilts, 4 rotations |
| 2. Stereo matches | Left to right descriptor search and ratio test | `slam_core.py` | ratio .8, rows within 100 px for our .31 m baseline |
| 3. 3D points | Midpoint of the two viewing rays | `triangulation.py` | 1 mm to 500 m, reprojection up to 30 px |
| 4. Temporal matches | Previous left photo to current left photo, then an epipolar check | `temporal_matching.py` | ratio .8, 5 px |
| 5. 3D check | Distance, descriptor, then one rigid motion must explain at least half the points | `correspondence_validation.py` | 1000 trials, 1 m |
| 6. Motion | PnP with RANSAC: previous 3D points to current left pixels | `slam_core.py` | 8 px, 1000 trials, at least half must agree |
| 7. Path | Each motion multiplies the last pose | `slam_core.py` | none |

- **Baseline only:** PnP is used unless its inlier count is at most 80% of the direct 3D alignment (Kabsch). All 1093 baseline steps used PnP.
- **Recovery** (`pnp_recovery`, on in streaming): if step 5 rejects everything, PnP tries the points from before that check.
- **After a loss** the pose is `None`, and a new segment starts with no claimed relation to the old one.
- **Repeatable:** the random seed is fixed per step, so an edge depends only on its two frames.

## Patches of ground with their real shape
`relief.py`, tested in the drift report. ASIFT still gives the first motion. Then:
1. Dense stereo of the keyframe's own photo pair gives the shape of the ground inside patches of 11 x 11 pixels, in true light (brightness to the power 2.2).
2. Each patch is moved with that shape and found again in the right photo and in the next three keyframes. Patches beyond about 16 m are looked for again after 6, 10, 15, 22 and 30 keyframes.
3. The newest five keyframes are solved together. Older poses are held.
4. A pose with fewer than 100 patches, for example in deep shadow, keeps ASIFT's motion. While it is among the poses that may move, up to four key photos, the shared refinement pauses for its neighbours too.

It needs the image centre right to a small fraction of a pixel: 511.5 on LuSNAR, which the tools set (`CENTRED`), not the 512 of the older methods.

## Loop closure
`loop_closer.py` stores each keyframe in a folder. `drift.py` estimates how far off the path may be (D). `loop_layer.py` picks old keyframes in reach, matches them, and accepts a match only if it lies close to its predicted
position (at most D, 1.5 m, and 4.12 m minus D on the Moon) and two other matches agree. A GTSAM pose graph then corrects the keyframes. `pose` stays the uncorrected path, `corrected` is the pose after loop closure.
After a loss no more loops are searched. The 4.12 m is the repeat of LuSNAR's simulated ground, which the real Moon does not have.

## The whole drive at once
Global bundle adjustment, off by default: `KeyframeStereoVO(window=5, relief=True, whole=...)`, or `live_run ... whole`. With `choose=True` and `finish(photos)`, or `live_run ... all`, the keyframes come where the ground asks for one, and all photos count at the end. That is the version that passed its final test: on two unseen drives the error after the best fit is 57% lower on a road, and 50% in a Moon laboratory.
1. `drive_record.py` keeps what the ground patches saw. It looks twice at every step where few patches were found again or the motion jumped, and mends a false one.
2. `loop_rule.py` finds loops with one rule for every place. The rover tests its own matcher against photos a few metres back, and so learns whether the ground repeats and how often. A loop between photos far apart is inexact, so it counts only where no much nearer pair is known. How much it counts, its own matched points decide, and the same tests tell how exact such a point is.
3. `whole_drive.py` solves all poses and all patches together at the end, `finish()`. At first every loop counts only a little, so that one to a wrong place stands out and is dropped. Then each gets its full say, and dropped ones that fit this path come back. It can also correct the camera's calibration, if the photos ask for it. `drive_closer.py` ties this to the pipeline.
   With a wrong calibration the patches were looked for in slightly wrong places. So `second_look.py` then straightens the photos, measures every patch again and solves again, until the path stays.
   With the keyframes of `key_photos.py` all photos take part in this, each with its own patches and its own pose, also when the camera is right. Of a slow rover or a fast camera only 8 per keyframe, evenly spread, because the others show the same. Three things are then different. A patch counts as much as it shows: one seen often says more, and many patches are not surer than their photos. The errors of the camera file get finer shapes, 56 numbers instead of 34, because what the coarse ones cannot describe of a real lens passes for a longer or shorter way. And the loops decide the scale of all angles: a focal length that is slightly wrong in the camera file makes every turn a little too large or too small, which the patches cannot tell. So the drive is solved without loops, each loop votes for the scale at which it would close, and the middle vote counts. A wrong loop closes at none and votes for no change.
   `finish(photos)` does all this, if it can have the photos once more. It starts helper processes, so a script of your own needs the usual `if __name__ == '__main__':`. `tools/look_again.py` does the same with recorded drives, and can be interrupted.
4. `key_photos.py`, with `choose=True`: a photo becomes a keyframe when less than 35% of the last keyframe's patches are found in it. The photos between are followed with the patches alone, without ASIFT. If ASIFT finds no motion to a new keyframe, but the patches were followed all the way, their motion counts.

The lengths in the settings fit a car and a rover. For a small robot that sees the ground nearer than 1.5 m they shrink in proportion.

## Optional parts
| Part | Code | State |
|---|---|---|
| Local map and map tracking | `local_mapping.py`, `map_tracking.py` | Works, off by default |
| Bundle adjustment | `local_ba.py`, GTSAM | Works, off by default: position got worse |
| Patches of ground, far landmarks | `relief.py` | Works, off by default. The most accurate version |
| Loop closure | `loop_closer.py`, `loop_layer.py`, `drift.py` | Works, off by default |
| The whole drive at once | `drive_closer.py`, `drive_record.py`, `loop_rule.py`, `whole_drive.py`, `second_look.py`, `key_photos.py` | Works, off by default |
| Older loop closure, place recognition | `loop_closure.py`, `place_recognition.py`, `slam_enhanced.py` | **Not functional:** a loop never becomes a constraint, so the path never changes |

## Known limits
- Errors add up. Only a recognised old place corrects the path over long distances, and only with `loops` on.
- The keyframe version has a small steady tilt. Correcting SIFT's position error (`enable_precise_upscale`) removed part of it, `relief=True` removes most of the rest. The baseline keeps the default.
- `relief=True` is tested on rendered Moon photos with perfect calibration and no sensor noise, and on two real road drives. On the road the gain is smaller.
- `relief=True` with `loops`: the end of a drive and the shape of the path get better, but the path is turned by about .1 degrees on the way (Moon_5). The pose graph still assumes the larger drift of the older path. `whole` replaces it and does not have this problem.
- One wrong step can go unnoticed, also with `whole`: when something large moves through the photo (a truck on KITTI 07), or where the ground looks alike everywhere. Only a loop behind it corrects the path, and never the step itself. This is step 4d of the roadmap.
- On KITTI every photo has to be a keyframe (`every=1`), because the 2 m limit of the 3D check would reject matches across several frames.
- Inlier count and pixel error are not a calibrated confidence.
- About 1.5 to 2 s per frame on Moon images on the development laptop.

## Who may see the true path
```
images + calibration --> estimator --> recorded poses --> scoring, diagnosis, live viewer <-- true path
```
The estimator never opens a reference file. Rendered depth and IMU are used for offline diagnosis only.

## Site and live view
- `tools/live_view.py`: the pipeline writes each frame's result to `E:\LuSNAR_results\live`. The local server adds the true path and errors.
  A display fault is reported once and cannot stop a run. `LIVE=0` turns it off for `lunar_run`, as speed tests need.
- `tools/serve_site.py` listens on this computer only. `web/` is public material. `live/` is private and kept outside it.
- `tools/progress.py` shows how far a long run is, also on this computer only. It looks at which result files exist and never opens one, so a run that is to be judged stays unseen. Below the run it shows the whole roadmap from `live/roadmap.json`, which a test compares with ROADMAP.md.
- `web/world.js` (3D map), `run.js` (frames and photo overlays) and `timeline.js` are shared by all pages. No build step.
- `tools/export_web.py` turns a recorded run into the site's data.

## Older code
`monolithic_code.py`, `verify_slam_lusnar.py`, `analyse_moon1_full*.py` and `run_slam_hpc.sh` predate the package. They are kept
as history and are not part of the current pipeline. Many files in `tools/` belong to one finished study, named in its report.
