# L1: full Moon_1 baseline, unchanged ASIFT VO

**1093/1093 edges tracked over 261 m, one connected trajectory, no recovery fallback used.** Final position error
3.93 m (1.50% of distance), ATE 1.63 m, final orientation error 3.23 deg, using the published camera mount.
Single seed, single simulated sequence. [Protocol](LUNAR_BASELINE_PLAN.md) committed at 93aeb1f before the run.
Data: `E:\LuSNAR_results\moon1_baseline_v1`. All shard overlaps were identical.

| Mount-free | Mean | RMSE | P90 | Max |
|---|---:|---:|---:|---:|
| Rotation angle error per edge, deg | .0497 | .0557 | .0621 | .397 |
| Over 10 m, deg/m | .0093 | .0178 | .0228 | .127 |
| Over 50 m, deg/m | .0022 | .0026 | .0041 | .0079 |
| Over 100 m, deg/m | .0026 | .0032 | .0064 | .0088 |

Path length on 819 nearly straight edges: 0.99974 of reference. Metric scale is correct.

| Conditional on published mount | RMSE | Max |
|---|---:|---:|
| Translation per edge | 1.90 mm | 12.75 mm |
| Rotation per edge | .0630 deg | .419 deg |

| Distance m | 33 | 73 | 109 | 144 | 182 | 224 | 261 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Position error m | .07 | .25 | .51 | .94 | 1.55 | 2.81 | 3.93 |
| Rotation error deg | .78 | .74 | 1.09 | 1.39 | 1.74 | 2.23 | 3.23 |

**Update:** the [rotation study](ROTATION_DRIFT_REPORT.md) found the reference, not VO, at fault in frames 117-130. Findings 3 and 5
below are superseded for that stretch. The numbers above are unchanged.

## Findings
1. **Drift is rotational.** Scale is right to 0.03% and position error grows faster than distance. 3.42 m of the final
   3.93 m is along the starting camera's y axis, its down axis: the path slowly tilts.
2. **Matching is not the weak point here.** Median 10,132 stereo matches, 3,558 inliers, minimum 1,517.
3. **A rough stretch at frames 117-130 is the worst.** The reference pitches up to .43 deg per frame while VO often reports
   far less, with normal inliers and residuals. Rotation error is already .78 deg by frame 156. Cause unknown: VO error or
   disagreement between rendered images and the ground-truth file are both possible.
4. **Left-right rotation error alternates in sign every frame** (lag-1 correlation -.92, sd .047 deg). It mostly
   cancels. Cause unknown.
5. **Low residuals did not flag the bad frames**, so inlier count and residual cannot serve as confidence.

## Camera mount
The published mount fits this data: travel direction on straight edges agrees to .08 deg yaw and .003 deg pitch, and the
published lever arm gives 2.95 mm on turning edges against 25.12 mm with none. The vertical lever component is not
testable here (2.95 against 3.02 mm). The preregistered axis fit found the 20 deg pitch (20.04) but differed 6.7 deg
overall, almost all in yaw. Its held-out error equals the published mount's (.0673 against .0670 deg), so it does not
constrain yaw. The direction check was added after seeing that. This is consistency evidence from one sequence, not a calibration.

## Next
Step 2 targets rotation drift. First settle finding 3 using images alone, since it decides whether to fix the estimator
or the reference. Then depth-weighted motion, compared over five seeds.
