# Roadmap

Accuracy first, real time last. Each step gets a plan with a pass mark before it runs.

| Step | State | Done when |
|---|---|---|
| 1. Lunar baseline | **Done** | Moon_1 scored: 3.93 m off after 261 m, one seed |
| 2a. Find the rotation error | **Done** | Two causes separated ([report](../ROTATION_DRIFT_REPORT.md)) |
| 2b. Fix the tilt bias | **Next** | Better than the baseline by more than the seed spread, on Moon_1 and one more Moon sequence |
| 3. Local map and refinement | To do | Position improves, not only pixel error |
| 4. Loop closure | To do | A real revisit is recognised and the path corrected, with no false loop accepted |
| 5. Relocalization | To do | Finds itself again after a forced loss |
| 6. Integration | To do | One command runs the complete system |
| 7. Final validation | To do | More Moon sequences, then KITTI 10 once |
| 8. Real time | Later | Target set for the chosen rover computer, CPU only for the Moon |
| 9. Real rover | Later | Drives on Earth |

**Step 2b candidates:** check stereo rows strictly, weight points by depth accuracy, measure motion against an older frame.

**Main risks**
- Loop closure: of the LuSNAR sequences only Moon_5 returns near its start, facing another way. Develop on KITTI 00, 05 and 06.
- Refinement: the earlier version made position worse, so it needs a new design.
- Reference quality: Moon_1's true path is wrong in one stretch, so others may be too.

The milestone list in [REALTIME_M1_REPORT.md](../REALTIME_M1_REPORT.md) is older. This page replaces its order.
