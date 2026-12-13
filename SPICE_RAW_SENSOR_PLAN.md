# SPICE Phase 2 preregistration — 2026-12-07

Base 0ea3a0c. Offline only; use existing camera IDs 0–20 and raw MCAP.
Read both /imu/data_raw (primary unfiltered-orientation topic) and /imu/data
(cross-check, not an independent sensor). Do not infer that data_raw is factory-uncalibrated.
Use native integer header times, angular_velocity in rad/s per recorded ROS schema.
Do not estimate/subtract bias or fit offsets. No frame transform is required for
scalar integrated rotation under the conditional rigid-body/synchronized-time model.

Before observing gyro values, maximum acceptable gyro interpolation/interior gap
is fixed at 50 ms (three nominal 60-Hz periods). No extrapolation. Preserve raw
order, repeated stamps, validity/covariance fields and classifications separately.
Exact duplicate times with identical gyro may be collapsed only for integration;
conflicting duplicates invalidate affected intervals. Use piecewise-linear gyro,
endpoint trapezoidal body-rate increments, right-multiplied SO(3) exponentials.
Check numerical integration sensitivity with four subdivisions per measured interval,
not fitted parameters. Marker uses the established <=100-ms bracket policy.

Audit raw marker relative angles/rates, translation steps/speeds and adjacent
world-basis angular-vector reversals. Descriptive large-step flag >1 degree and
rapid-reversal flag negative adjacent world-vector dot product are fixed before
new extraction; neither is an invalidation rule. Never remove/smooth marker samples.
Inspect raw samples spanning the camera interval including boundary brackets;
focus pairs 0,3,4,14,16,17. Reuse all saved visual diagnostics and VO.
Report all 20 attempts and common valid populations. No new VO, 200-pair run,
calibration/clock fitting, environment changes, or production source edits.
