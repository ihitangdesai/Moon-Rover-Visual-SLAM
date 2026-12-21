# Step 2a: where the Moon_1 rotation error comes from

[Protocol](ROTATION_DRIFT_PLAN.md) committed at e12f4ac before the run. Tool: `tools/rotation_sources.py` (b156eef).
Data: `E:\LuSNAR_results\moon1_rotation_sources_v1`. All validity checks passed: no edge dropped, at least 494 tracks
per edge, stereo to rendered depth ratio .9993 to 1.0057. One sequence, one VO seed.

**Two different causes.** In frames 117-130 the reference disagrees with the images and VO is right. The slow tilt that
gives most of the final error is, on follow-up evidence, a small real bias in our frame-to-frame motion.

## 1. Frames 117-130: the reference disagrees with the images
| Median pixel error on independent tracks | VO | Reference | Floor (check's own fit) |
|---|---:|---:|---:|
| Edges 116-129 | **.269** | **1.709** | .258 |
| All other edges | .262 | .790 | .252 |

Both frozen conditions hold: VO is below .5 px and the reference is 6.4 times larger. The worst single edge is 5.16 px against .24.
Rotation RMSE in the stretch: VO to check .011 deg, reference to gyro .011 deg, between the two groups .22 deg.
So images form one consistent group, and gyro with reference another. The camera did not turn as the reference body did.
Why is unknown. The gyro may share its origin with the reference, so their agreement is not independent proof.

## 2. Alternating left-right error: not VO alone, exact source not identified
Lag-1 correlation: VO-reference -.92, check-reference -.93, VO-gyro -.80, check-gyro -.80, against VO-check -.14 and
reference-gyro -.24. The frozen rule asked for one source common to every alternating pair, and there is none. The split is
again images against gyro and reference. It mostly cancels, so it is not a drift source to tune against.

## 3. Slow tilt
| Against the reference at the end | Tilt (camera x) | Position |
|---|---:|---:|
| VO | 2.21 deg | 3.93 m |
| Check (optical flow, rendered depth) | 1.90 deg | 4.56 m |
| Gyro rotation with VO steps | .46 deg | 1.02 m |
| Reference rotation with VO steps | 0 | .40 m |

By the frozen rule the check follows VO, which would blame the reference. **The follow-up below contradicts that reading**, because
both chains add up 1093 small steps and can share a bias. VO step lengths are good: with reference rotations the end error is .40 m.

Timing: rotation error is smallest at zero offset, so image and reference times agree to within the 20 ms step.

## Follow-up, exploratory (`tools/rotation_followup.py`), designed after seeing the above
- **Rough stretch, no chaining:** matching frame 112 directly to 134 differs from VO by .085 deg and from the reference by
  1.361 deg (35 matches). This supports finding 1.
- **Calibration:** changing focal length by 5 px or the image centre by 2 px moves the mean rotation difference by at most
  .24 deg per 1000 edges. A shared calibration error of that size does not explain the tilt.
- **Slow tilt, no chaining:** rotation measured directly between frames 20 or 40 apart, from ground 15 to 600 m away.

| Tilt error against direct long-gap rotation | Pairs | VO | Check | Reference |
|---|---:|---:|---:|---:|
| 20 frames apart | 39 | +.036 +/- .010 deg | +.014 +/- .008 | -.030 +/- .052 |
| 40 frames apart | 17 | +.090 +/- .031 deg | +.046 +/- .014 | +.083 +/- .088 |

VO's bias extrapolates to about 2.0 to 2.5 deg over the run, the size of the observed 2.21 deg. The reference shows no
significant bias, but its uncertainty is wide. No usable pairs 80 frames apart. The long-gap pairs are few, are unevenly spread, and share
images with VO, so this is evidence, not proof. An earlier version of this script sampled every 6th edge, which
hit only one sign of the alternating error. It now uses every 7th.

## What changes
- The baseline stays as published: 3.93 m, 1.50%. Its reference is unreliable in frames 117-130.
- No estimator is tuned to frames 117-130.
- Finding 5 of the baseline report ("low residuals did not flag the bad frames") is withdrawn for this stretch: VO was not wrong there.
- **Step 2b target:** the steady tilt bias of about .002 deg per frame. The plan must be frozen first and use the image-only
  long-gap tilt as a second measure beside the reference. Candidates: weighting near points by depth accuracy, then
  measuring motion against an older keyframe instead of only the previous frame.
