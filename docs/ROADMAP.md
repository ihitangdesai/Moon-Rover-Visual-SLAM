# Roadmap

Accuracy first, real time last. Each step gets a plan with a pass mark before it runs.
The Moon rover comes first. The same system, with one set of settings and nothing but a stereo camera, should also work for rovers, drones and cars on Earth.

| Step | State | Done when |
|---|---|---|
| 1. Lunar baseline | **Done** | Moon_1 scored: 3.93 m off after 261 m, one seed |
| 2a. Find the rotation error | **Done** | Two causes separated (report) |
| 2b. Better motion estimation | **Done** (accuracy, pipeline) | Confirmed on Moon_1 and Moon_2, and the pipeline gives the same result |
| 2c. Leftover tilt | **Done** (report) | One cause fixed and confirmed on Moon_3. A small remainder is open |
| 3. Local map and refinement | **Done** (report) | Position improves, not only pixel error |
| 4. Loop closure | **Done,** off by default. Moon_5 passed only on a second attempt (report) | A real revisit is recognised and the path corrected, with no false loop accepted |
| 4b. Less drift | **Final test passed:** average error on unseen Moon_6 and Moon_7 87% lower, .165 to .022 m. Built in, off by default (report). Open, moved to step 4c: the missed loop on KITTI 00, and loop closure turns the new, better path slightly | Average error on the Moon at least 20% lower, confirmed on unseen routes, and the missed loop on KITTI 00 found |
| 4c. Global bundle adjustment | **Final test passed:** on two unseen drives the error after the best fit is 57% lower on a road, 1.60 to .69 m, and 50% lower in a Moon laboratory, 9.1 to 4.6 cm. Six stages, three of them on the second attempt. Built in, off by default. Open, moved to step 4d: single wrong steps that go unnoticed | The whole path and all 3D points are refined together after a loop. Kept only if the error drops, by marks set in its own plan |
| 4d. Reliable on real photos | To do, after 4c. Plan approved on 2026-12-25 (plan, reasons) | Missing, black or blurred photos cause no false step that goes unnoticed: a gap is bridged correctly or reported as lost. Shown with real photos of a rover and a drone. Drives with good photos do not get worse |
| 5. Relocalization | To do | After a forced loss the drive goes on as a new piece, and the pieces are joined when a known place is seen again. A full turn on the spot is closed too |
| 6. Integration | To do | One command runs the complete system. It gives the corrected path while driving, not only at the end, and a 3D map of the ground |
| 7. Final validation | To do | Moon_8 and Moon_9, closed drives of a rover, a drone and a car, then KITTI 10 once. ORB-SLAM3 and BASALT are run by us on the same drives |
| 8. Real time | Later | Target set for the chosen rover computer, CPU only for the Moon |
| 9. Real rover | Later | Drives on Earth |

**After step 4b:** without loop closure Moon_2 to 4 end .08 to .19 m off, before .6 to 1.1 m. Moon_1 to 7, KITTI 00 and 04 to 07, and drives 01 and 02 of the Moon laboratory are used. Moon_8, Moon_9 and KITTI 10 are unopened.

## What the next steps contain
**Why step 4d comes before relocalization:** on simulated Moon drives the path is 1 to 2 cm off after the best fit. More accuracy there is not what is missing. Missing are reliability, and proof on
real photos. The judge built in step 4d, which checks every connection, is also what relocalization needs.

**Before step 4d, faster code:** the two slowest parts, the search of ground patches and the big calculation of the whole drive, are written in C++. The Python version stays as the reference. The C++
version is used only if the path stays the same within .1 mm on all drives used so far.

**Step 4d, reliable on real photos**
1. **Look first.** Today's program, unchanged, on a drive in a Moon laboratory, three drone flights and one drive on Mount Etna or Devon Island. This can change the points below.
2. **Measure every step in two ways, with a judge.** Matched features suggest a motion, and so does following points from photo to photo. Landmarks further away decide.
3. **A bad photo is never used as a key photo.** If one is black, blurred or missing, the camera's next photo is tried first.
4. **Every position says how sure it is.** A rover has to stop when it is unsure.
5. **Limits come from the photo and the camera** instead of fixed numbers: darkness, photo size, a right camera that sits a little lower.
6. **Tests with planted damage:** 1 to 4 missing or black photos, 5 to 13 px of blur, dark photos, and steps of 2, 4, 7 and 10 m between photos. China's Yutu rover took photos only at stops,
   [up to 10 m apart](https://isprs-archives.copernicus.org/articles/XL-4/279/2014/isprsarchives-XL-4-279-2014.pdf).
7. **Exam on closed drives.** Which drives are for practice and which stay closed is fixed before the first look.

**Steps 5 to 8**
- **5. Relocalization:** a loss ends a piece of the path, not the drive. When unsure, pieces stay apart. The map is used again sooner than today, for turns on the spot and for drones.
- **6. Integration:** the 3D map helps to avoid rocks, and people can see what the rover has seen.
- **7. Final validation:** "better than" is only a fair claim if both systems saw the same photos. KITTI's hidden roads are tried once.
- **8. Real time:** first idea: matching features only where following the patches is not enough. Today it takes about 2 s per photo.

**Two safeguards for the order**
- Stage 5 of step 4c ends with a practice drive in the Moon laboratory. If the program gets lost there, step 4d comes before stage 6, because that final test counts only once.
- The repairs of step 4d must leave drives with good photos unchanged. A drive that does change is repeated.

## What to beat, with stereo photos only
| Platform | Test | Best published | Aim |
|---|---|---|---|
| Rover, Moon-like | S3LI, 7 real drives on Mount Etna | BASALT finishes all 7, average error 1.05% of the way. ORB-SLAM3 finishes 2 ([table III](https://arxiv.org/pdf/2207.06815)). The authors average over the three axes, so these numbers are 1.73 times smaller than the usual error | Finish all 7 with a lower error. The best chance of the four |
| Drone | EuRoC, 11 flights | Without GPU ORB-SLAM3 [.084 m](https://arxiv.org/pdf/2007.11898), with GPU DROID-SLAM [.024 m](https://arxiv.org/pdf/2108.10869) | Better than ORB-SLAM3 without a GPU |
| Car | KITTI, hidden roads | SOFT2 [.53%](https://www.cvlibs.net/datasets/kitti/eval_odometry.php) | A good place without a GPU. First place is unlikely |
| Moon, simulated | LuSNAR | ORB-SLAM3 .044 to .146% of the length on Moon_2 to 5 ([table IX](https://arxiv.org/pdf/2407.06512)) | Lower on the unopened Moon_8 and Moon_9 |

## Photos to test on
| Data | What | Access |
|---|---|---|
| LunaPolaris 01 | Moon laboratory, about 30 m. In one comparison every classical feature method [stopped within 38% of the path](https://arxiv.org/pdf/2610.30774) | Here, for practice |
| LunaPolaris 09 | Moon laboratory with large rocks and one very low lamp. 07 and 10 have the same ground as 01 | Closed until the exam of step 4d. Open licence, CC BY 4.0 |
| S3LI | Mount Etna, 7 drives of 242 to 1,338 m | Form filled in on 2026-12-25, not for commercial use |
| EuRoC | Drone, 11 flights | Open, not for commercial use |
| Devon Island | 10 km through land like the Moon and Mars | Open, licence not stated |
| Rosario v2, BotanicGarden | Robots on Earth | Rosario v2 open, CC BY 4.0. BotanicGarden 7 of 33 drives open, licence not found |
| Yutu, panorama camera | [289 real stereo pairs from the Moon](https://planetary.s3.amazonaws.com/data/change3/pcam.html), without a true path | Open |
| Pragyan, navigation camera | Real Moon photos of the Indian rover. Number of pairs not found | Registration at ISRO's data centre |

## Not now
- More tuning on the simulated Moon drives. The program could learn these drives instead of the task.
- Depth for the left edge of the photo, and a second depth for every patch. Both were tried on 2026-12-24 and missed their mark.
- Direction from the sun or shadows, and maps from orbit. No measured gain found for a stereo camera alone, or only useful once the drift is above half a metre.
- Learned features as the core. The best ones need a GPU. As a helper only after a test.
- A GPU to make our tests faster. Only the big calculation of the whole drive would give the same result there, and it matters only on long drives. The code for the processor gets faster instead, which helps the rover too.

## Main risks
- Nearly all results so far come from simulated Moon photos and from KITTI. Real Moon-like ground may behave differently.
- After the first loss the final path ends today, and the rest of the drive is dropped. Steps 4d and 5 change that.
- One missing key photo can cause a false step of 4 m that goes unnoticed. A first repair bridges one bad photo without a false step, but still gets lost at longer gaps. It goes on in step 4d.
- Loop closure: of the LuSNAR sequences only Moon_5 returns near its start, facing another way. Develop on out-and-back drives and KITTI 05 and 06.
- Loop closure: the simulated ground repeats every 4.12 m, so a wrong place can match perfectly.
- Loop closure: the keyframe pipeline does not suit KITTI's speed yet (its 3D check drops points that move over 2 m).
- Reference quality: Moon_1's true path is wrong in one stretch, so others may be too.
