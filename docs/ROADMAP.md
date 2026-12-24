# Roadmap

Accuracy first, real time last. Each step gets a plan with a pass mark before it runs.

| Step | State | Done when |
|---|---|---|
| 1. Lunar baseline | **Done** | Moon_1 scored: 3.93 m off after 261 m, one seed |
| 2a. Find the rotation error | **Done** | Two causes separated (report) |
| 2b. Better motion estimation | **Done** (accuracy, pipeline) | Confirmed on Moon_1 and Moon_2, and the pipeline gives the same result |
| 2c. Leftover tilt | **Done** (report) | One cause fixed and confirmed on Moon_3. A small remainder is open |
| 3. Local map and refinement | **Done** (report) | Position improves, not only pixel error |
| 4. Loop closure | **Done,** off by default. Moon_5 passed only on a second attempt (report) | A real revisit is recognised and the path corrected, with no false loop accepted |
| 4b. Less drift | **Final test passed:** average error on unseen Moon_6 and Moon_7 87% lower, .165 to .022 m. Built in, off by default (report). Open, moved to step 4c: the missed loop on KITTI 00, and loop closure turns the new, better path slightly | Average error on the Moon at least 20% lower, confirmed on unseen routes, and the missed loop on KITTI 00 found |
| 4c. Global bundle adjustment | In progress since 2026-12-24, in stages with fixed marks | The whole path and all 3D points are refined together after a loop. Kept only if the error drops, by marks set in its own plan |
| 4d. Reliable on real photos | To do, after 4c. Needs its own plan (why and how) | Missing, black or blurred photos cause no false step that goes unnoticed, shown with real photos of a rover and a drone |
| 5. Relocalization | To do | Finds itself again after a forced loss |
| 6. Integration | To do | One command runs the complete system |
| 7. Final validation | To do | More Moon sequences, then KITTI 10 once |
| 8. Real time | Later | Target set for the chosen rover computer, CPU only for the Moon |
| 9. Real rover | Later | Drives on Earth |

**After step 4b:** without loop closure Moon_2 to 4 end .08 to .19 m off, before .6 to 1.1 m. Moon_1 to 7 and KITTI 00 are used. Moon_8, Moon_9 and KITTI 10 are unopened.

**Main risks**
- One missing key photo can cause a false step of 4 m that goes unnoticed. A first repair bridges one bad photo without a false step, but still gets lost at longer gaps. It goes on in step 4d.
- Loop closure: of the LuSNAR sequences only Moon_5 returns near its start, facing another way. Develop on out-and-back drives and KITTI 05 and 06.
- Loop closure: the simulated ground repeats every 4.12 m, so a wrong place can match perfectly.
- Loop closure: the keyframe pipeline does not suit KITTI's speed yet (its 3D check drops points that move over 2 m).
- Reference quality: Moon_1's true path is wrong in one stretch, so others may be too.
