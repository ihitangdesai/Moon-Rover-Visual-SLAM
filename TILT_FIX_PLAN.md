# Step 2b: reduce the tilt bias. Protocol, frozen before any arm is scored

**Question:** can one change to motion estimation remove most of the steady tilt found in [step 2a](ROTATION_DRIFT_REPORT.md)?

**Data:** Moon_1 to choose. Moon_2 (1597 frames, 342 m) to confirm, scored once with the chosen arm and the baseline only. Its frame count and path
length have been read, nothing else. KITTI 10 stays unseen.

**Seeds:** 42, 7, 123, 2024, 31337. All arms of a seed share the same images, features and matches. Seed 42 must
reproduce the published baseline exactly, else the recording is invalid.

| Arm | Change, one at a time |
|---|---|
| A | None: current estimator |
| B | Before PnP, drop points whose left and right rows differ by more than 1.5 px in either frame |
| C | After PnP, refine the motion on its inliers using all four photos. Each 3D point may move, so uncertain far depth counts less |
| BC | B, then C |
| D | Measure motion between every 5th frame directly, with A's estimator. Scored at those frames |

If D passes and one of B, C or BC passes, their combination is also scored, labelled as a combination. No other arm or setting is added to this comparison.

**C in detail:** minimise the pixel error in left and right photos of both frames over the motion and every point, equal
weight per pixel, Cauchy loss with scale 1 px on each point's combined error, at most 20 Gauss-Newton steps from the PnP
result. If it does not converge, or gives an invalid motion, the PnP result is kept and counted.

**Scores,** mean and standard deviation over seeds:
1. *Tilt bias, primary:* mean camera-x rotation difference from direct long-gap photo matches 20 frames apart, the step 2a
   measure without its reference. Pairs are fixed before scoring: every start frame divisible by 5, usable by the step 2a rule.
2. *Position:* average error (ATE) against the reference from frame 140 to the end, so the unreliable stretch is left out.
3. Also reported: final position error, final rotation error, full-sequence ATE, lost steps, time.

**Pass mark on Moon_1, all required:** absolute tilt bias at most half of A's; ATE from frame 140 at least 15% lower
than A's and by more than twice the larger seed standard deviation; no lost step.
**Choice:** the passing arm with the lowest ATE from frame 140. If none passes, none is adopted.

**Confirmation on Moon_2:** full-sequence ATE lower than A's by more than twice the larger seed standard deviation, and no
additional lost steps. If this fails, the change is not adopted, whatever Moon_1 showed.

**Known limits:** the long-gap pairs share photos with VO, two simulated sequences are not the real Moon, and the
reference may be wrong elsewhere. An adopted change stays off by default in the original estimator.
