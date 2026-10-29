# Phase 4A minimal architecture (design recorded before implementation)

Baseline da6b14c; pure VO remains the default. No experimental SIFT, optical
flow, guessed body mount, GT factors, loop closure or global optimizer.

## Frames and ownership

`^A T_B` maps B into A. Each disconnected segment owns a local reference S,
initially its first left optical camera. Keyframe poses are `^S T_CL`; landmark
coordinates are metres in S; pixel measurements are original camera pixels.
CAHV input points/centres are millimetres and are converted once at the adapter.
`^CL T_CR = inverse(^F T_CL) ^F T_CR` is fixed stereo calibration.

Map IDs are monotonic within a segment; the globally unique identity is
`(segment_id, keyframe_id)` or `(segment_id, landmark_id)`. Separate segment
graphs are never combined.

The VO core optionally exports transient inlier stereo tracks (source/target
feature IDs, four measured pixels, triangulated optical points). The mapper
owns persistent keyframe, landmark and observation IDs. Temporary triangulated
points are seeds, never themselves persistent landmark identities.

A wrapper consumes accepted VO increments and observations without changing VO
state. It maintains a separate mapped camera trajectory. Failure or an identity
gap starts a separate local map only after a measured next pair; no bridge or
relocalization is invented. Non-keyframe poses retain a measured transform to
their preceding keyframe; updates to that anchor are reflected in their saved
poses. Such non-keyframe poses are propagated estimates, not BA variables.

## Association and lifecycle

Temporal associations must first pass the existing rigid-scene validation and
selected pose estimator's inlier mask. Repeated-frame feature IDs additionally
require matching pixel coordinates. A persistent landmark must project within
the declared pixel gate in both cameras at the proposed pose. Cheirality and
stereo seed reprojection are checked. Nearby duplicate stereo observations are
suppressed rather than counted as independent constraints; ambiguous competing
IDs are rejected, not merged. No descriptor-only global association.

Landmarks persist across accepted adjacent frames. New seeds are added only at
keyframes, with a bounded active population. Lost tracks are not relocalized.
Observations store keyframe/landmark IDs, left/right camera IDs and image pixels;
keyframes retain exact image ID, timestamp, segment and tracking quality.
Evicted keyframes are inactive. Landmarks with no active-window observations
retire; their IDs are never recycled. Historical state is retained for audit,
not reoptimized globally. Historical observations outside the window do not
claim continued global consistency after a local update.

## Keyframes and bounded optimization

Initial keyframe plus promotion by image displacement (including rotation,
not a claim of translation-only triangulation parallax), relative camera rotation,
loss of tracked landmark coverage, or a declared maximum frame spacing. No GT.
Initial defaults: five keyframes, 200 active landmarks, 20 px median displacement,
3 degree rotation, 60% retained coverage, five-frame maximum spacing. These are
explicit engineering policy settings, not fitted against trajectory scores.

Each fresh BA graph contains active poses and landmarks only. Two
GenericProjectionFactorCal3_S2 factors per stereo observation use the measured
left/right pixels and each camera's full calibrated intrinsics (including skew).
The right factor has body_P_sensor=`^CL T_CR`; its 'body' is the left camera,
never the rover. Metric baseline fixes scale. Exact equality fixes the oldest
active pose, removing SE(3) gauge freedom. No artificial landmark or odometry
priors. Shared landmark support is required to connect variable poses.

One-pixel nominal measurement sigma and Huber 1.345 robust loss are declared
assumptions, not a learned covariance. Gross invalid/deeply inconsistent input
observations are excluded before graph construction; post-solve residual and
cheirality checks determine whether to accept the transaction. Optimizer
exception, nonfinite output, worsened objective or invalid geometry commits no
pose/landmark changes. State is staged and committed together after validation.

The moving window fixes its current oldest pose; this is conditional local BA,
not marginalization or a global consistency guarantee. No reuse of the old
pose-graph caches, indices or information matrices.

## Validation boundary

First verify persistent IDs, duplicate handling, failure segmentation and state
transactions without images. GTSAM tests use independently generated stereo
scenes, camera motions, noisy initial estimates, held-out observations and truth
pose/point errors; optimizer invocation or lower training error is insufficient.
Then compare VO and mapping from identical real-image frontend measurements in
the same GTSAM/OpenCV environment. Both pure VO and mapping routes remain
selectable. Physical body ATE/RPE stays unavailable while mounting/timing is
unverified. All output and configuration/provenance go to new directories.
