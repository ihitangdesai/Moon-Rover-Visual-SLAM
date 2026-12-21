# Step 2a: where does the Moon_1 rotation error come from? Protocol, frozen before the run

**Questions**
1. Frames 117-130: is the visual odometry (VO) wrong, or does `gt.txt` disagree with the images?
2. The per-edge rotation error alternates in sign (lag-1 correlation -.92). Which side alternates?
3. The path slowly tilts, giving most of the 3.93 m final error. Which side tilts?

**Already known, so not a test:** the baseline scores, and that the reference pitches up to .43 deg per frame in the
rough stretch while VO reports less.

**Four sources of motion for each of the 1093 edges**

| Source | Uses | Independent of |
|---|---|---|
| VO | ASIFT, stereo triangulation (stored baseline, unchanged) | reference, gyro, rendered depth |
| Reference | `gt.txt` with the published mount | images, as far as we know |
| Check | Shi-Tomasi corners, optical flow (LK), rendered depth, PnP | our features, matches and stereo |
| Gyro | `imu.txt` rates integrated between image times, mean of the stationary start removed as bias | images |

The gyro may share an origin with the reference. If they agree, that alone does not prove the reference right.
Rendered depth, IMU and reference are for offline diagnosis only and never enter the estimator.

**Primary measure:** predict where each LK track should land, using rendered depth and one source's motion. Report the
median pixel error per edge. The images decide, and VO never saw these tracks. The check's own fit is
shown only as a floor, because it was fitted to them.

**Decision, question 1,** over edges 116-129 (source frame numbers):
- *Reference disagrees with the images:* median VO error below .5 px and reference error at least 3 times larger.
- *VO is wrong:* the same with the roles swapped.
- *Otherwise:* mixed, and no fix is chosen from it.

**Question 2:** lag-1 correlation of the left-right (camera y) rotation difference for every pair of sources.
The source present in every strongly alternating pair (below -.5) is the one that alternates.

**Question 3:** chain each source's rotations and report tilt (camera x) and position differences at the end. If the
check follows VO, the images themselves disagree with the reference. If it follows the reference, VO has a bias.
In between, report the split. Also score final position with VO translations and each source's rotations.

**Timing check:** repeat the reference comparison with `gt.txt` interpolated at offsets from -100 to +100 ms.

**Validity:** at least 100 LK tracks on an edge, else it is dropped and listed. Rendered depth must agree with the stereo
scale: median ratio within 1% on 20 spread frames.

**What this decides:** if VO is at fault, a VO fix is tested next over five seeds. If the reference is at fault, those
frames are marked in scoring, baseline numbers stay as published, and no estimator is tuned to match them.
