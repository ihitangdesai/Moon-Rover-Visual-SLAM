# Phase 5A preregistration

Frozen source 020cf59. Only Moon_1. No estimator changes or threshold tuning.
Near stationary: images 13 through 21 (pairs 13..20). Moving control: images
797 through 805 (pairs 797..804), fixed from the prior GT-selected strong turn.
Reuse all 16 saved consecutive increments from lusnar_validation_20261029.

Per interval: rerun the first consecutive pair to verify instrumentation/cache;
direct pairs at gaps 2 (start offsets 0,2,4,6), 4 (0,4), 8 (0);
reverse start+1->start, start+2->start, start+8->start;
exact identical stereo pair at the first image. Total 24 real/zero pair calls.
Three additional target-only stereo image warps at image 13:
(dx,dy)=(+.125,0),(-.125,0),(0,+.125) pixels, cv2 INTER_LINEAR and
BORDER_REFLECT_101, applied equally to left/right. These are known pixel
transformations, not asserted physical 3D camera motions. Total 27 calls.
No further image runs without a concrete question from these outcomes.

Fresh core, NumPy/OpenCV seed42 per call, one OpenCV thread, manual triangulation,
original SIFT/ASIFT and all frozen settings. Deterministic image-feature cache
on disk, bounded RAM cache. First consecutive pair must reproduce the original
capture. Production hashes, actual image IDs and processing order retained.
Reverse/zero tests use synthetic increasing processing timestamps to exercise
the geometry API; actual capture IDs/times are stored separately. They are not
integrated as forward-time benchmark trajectories or associated to synthetic GT.

Compare D_ab = ^Ca T_Cb. Composition D_ab D_bc versus D_ac; closure D_ab D_ba.
Report rotation and translation disagreement, support and rejection separately.
No alignment, scale, bias, mount or timestamp-offset fitting.

Image diagnostics: 1024-square whole image and fixed 4x4 nonoverlapping
256-square regions, phase correlation with Hanning windows, both directions.
Report response, shift, reversal error and raw image differences. Use copies
because OpenCV's window operation can mutate inputs. No low-response exclusion
hidden from coverage. Feature displacement chains require matching within-image
feature IDs and equal pixel coordinates; duplicates are not independent evidence.

Identical-image controls inspect left self-reprojection residuals of stereo 3D
points and PnP versus Kabsch. If warranted, isolate PnP using recorded 3D/pixels:
projected self observations have exact identity expectation, unlike inconsistent
noisy stereo/left observations. This is a diagnostic, not an online correction.

Read original GT/IMU/depth only offline. Preserve body/camera uncertainty.
Compare saved Phase 3D results, no repeat optical-flow or precise-SIFT sweep.
Budget: 27 bounded calls with reusable features, anticipated <20min, <1GB RAM;
no full-sequence or multi-policy run. All previous outputs are read-only.
