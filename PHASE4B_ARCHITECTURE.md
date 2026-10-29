# Phase 4B design and preregistered comparison

Baseline 9a50b14. Pure VO and Phase 4A remain selectable and unchanged by default.
All camera/map frames and stereo units retain the Phase 4A contract. No GT enters
tracking, selection or optimization. No relocalization or gap bridging.

Before implementation, source-only shared associations showed lower prospective
pixel residuals with BA than without BA on translation and both held-out runs.
This does not contradict worse scalar rotation errors: map and pose errors can
compensate in projection, measurements are correlated, and timing remains unknown.
The 20-pixel keyframe trigger fires on the measured 22–58 pixel motions; this is
not evidence of an implementation bug.

Three independent opt-in switches: map tracking, balanced seeding, geometric
keyframes. Preserve original defaults for controlled ablations. Diagnostic data:
709+6 and 750+20 pairs. Held-out data, fixed before candidate implementation:
200+12 and 574+12 pairs. Reuse exact Phase 4A image correspondences, seeds and
manual triangulation; also perform an actual image-pipeline integration check.

Tracking associates existing landmarks using previous-frame stereo pixels,
independent of current target projection residual. No new target seeds enter
the tracker. Suppress repeated pixel/landmark support. Deterministic RANSAC PnP
estimates world-to-camera and inverts it to camera-to-world. Normalize through
the full K inverse, including skew. Reserve every fifth spatially ordered match
for validation, never pose fitting. Acceptance requires independent support,
coverage, positive stereo depth, robust fit, unused-observation consistency and
an adequately conditioned left-camera projection Jacobian. Conditional covariance
assumes fixed map points and one-pixel independent noise; it is an optimistic
diagnostic, not calibrated posterior uncertainty. Do not select by training
residual. Failure uses measured pairwise VO on the last corrected map pose.

Keyframes use translation relative to visible depth (10%), rotation (3 degrees)
or depleted support relative to the last keyframe (60%). Translation promotion
also requires rotation-compensated bearing change above three pixel-equivalent
noise units. A stationary frame is not promoted solely for elapsed frame count.
These declared engineering criteria are not fitted to trajectory/GT scores.

Seeding round-robins normalized angular image cells (0.2 units), preferring
larger stereo ray angle within each cell. Stereo ray angle measures depth
conditioning, not a known covariance. Existing mature tracks are retained; the
200-active-landmark limit and observation lifecycle remain unchanged. No global
landmark merging is introduced.

Evaluate A pure VO, B Phase 4A, C all three switches; include quality-only and
tracking-only ablations on the diagnostic data. Prospective measurements must
be computed before consuming the current frame and paired by source observations,
not each method's post-fit accepted set. Record missing predictions and support
so lower errors on a smaller subset cannot masquerade as overall improvement.
