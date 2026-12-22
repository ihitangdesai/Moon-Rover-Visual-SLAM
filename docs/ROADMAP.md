# Roadmap

Accuracy first, real time last. Each step gets a plan with a pass mark before it runs.

| Step | State | Done when |
|---|---|---|
| 1. Lunar baseline | **Done** | Moon_1 scored: 3.93 m off after 261 m, one seed |
| 2a. Find the rotation error | **Done** | Two causes separated (report) |
| 2b. Better motion estimation | **Done** (accuracy, pipeline) | Confirmed on Moon_1 and Moon_2, and the pipeline gives the same result |
| 2c. Leftover tilt | **Done** (report) | One cause fixed and confirmed on Moon_3. A small remainder is open |
| 3. Local map and refinement | **Confirmed on Moon_4** (report), being built into the pipeline | Position improves, not only pixel error |
| 4. Loop closure | To do | A real revisit is recognised and the path corrected, with no false loop accepted |
| 5. Relocalization | To do | Finds itself again after a forced loss |
| 6. Integration | To do | One command runs the complete system |
| 7. Final validation | To do | More Moon sequences, then KITTI 10 once |
| 8. Real time | Later | Target set for the chosen rover computer, CPU only for the Moon |
| 9. Real rover | Later | Drives on Earth |

**Before step 3:** all three Moon paths still end .8 to 1.3 m too low. Moon_4 and later are unused, for confirming.

**Main risks**
- Loop closure: of the LuSNAR sequences only Moon_5 returns near its start, facing another way. Develop on KITTI 00, 05 and 06.
- Refinement: the earlier version made position worse, so it needs a new design.
- Reference quality: Moon_1's true path is wrong in one stretch, so others may be too.
