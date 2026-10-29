# Phase 4C frozen design

Baseline 98348e1; old routes stay opt-in/selectable and unchanged by default.
New held-out intervals fixed before candidate errors: 350+12, 1000+12 Moon_1.
Diagnostics: previous four Phase 4A captures. No matching/calibration changes.

Lifecycle separates graph state (active/retired archive) from current tracking
eligibility. Observed landmarks retain stable IDs; unobserved but graph-retained
landmarks become dormant and stop consuming tracking/seeding capacity. They are
not deleted or silently reacquired. Geometry still suppresses new seeds that
duplicate dormant active graph points. Retirement follows the bounded graph
window, not a guessed physical disappearance. Seed only on selected keyframes;
historical storage is retained for provenance. Graph storage can contain up to
window_size * tracking_capacity distinct points, rather than tracking_capacity.

Before new target seeding, mark eligibility from current geometrically accepted
associations. Seed into available tracking capacity without evicting mature
accepted tracks. This isolates the capacity repair from spatial seed ranking and
keyframe policy. Candidate E initially preserves D's seed/keyframe policy, with
separate lifecycle-only and information-only diagnostic controls.

BA information uses analytic left/right pixel Jacobians, block Huber weights,
fixed anchor and exact Schur elimination of 3D landmark variables. Pose
translation columns are scaled by median observed range for dimensionless
conditioning. Full reduced pose covariance retains cross-pose coupling; use
marginal pose blocks, not fixed-point information. Report spectrum and nominal
standard deviations. Fixed-map and reduced information are separately tested.

Acceptance budget, frozen before frame-207 information inspection: nominal
pixel-equivalent standard deviation no greater than existing 3px projection gate
for every variable pose, and full-rank reduced information. Convert rotation
sigma and translation/range sigma by focal length. This is a declared local
linearization/noise adequacy rule, not a calibrated probability or a bound on
actual motion. No threshold on rotation correction magnitude; legitimate large
rotations are allowed with adequate information. Gate staged final geometry,
before any state commit. Original backend decisions remain available.

Boundary inspection showed the nominal information budget alone does NOT reject
frame 207 (pixel-equivalent sigma about 1.91 < 3). Keep the frozen budget.
Add an independent observation check: reserve every fifth newest-keyframe
observation of an old landmark before fitting (at least two), and require the
remaining graph to meet the existing six-shared-point connection rule. Validate
reserved stereo predictions using the existing tracker median 3px/p90 6px gates.
Six shared points cannot support both fitting and validation; this rejects the
unverifiable update without a rotation-size limit. Schur information uses only
fit factors, not withheld observations. These measurements may enter a later
window's fit after serving as current validation; no claim of sensor independence.

Boundary diagnosis deep-copies the same pre-207 state: rolling five-keyframe
window/anchor 1 versus retained six-keyframe window/anchor 0, plus same six-frame
factor set anchored at 1. Extra constraints and gauge-choice effects must not be
conflated. All poses remain expressed in the original S frame. These controls are
diagnostics, not changes to online window size.
