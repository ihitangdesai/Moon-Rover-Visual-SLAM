# Experiments

Newest first within each group. Short outcomes. The full reports are not in this repository.

The numbers of all steps side by side, in plain words: ALL_NUMBERS.md, kept locally like the reports.

## Lunar, current pipeline
| Study | Outcome |
|---|---|
| Global bundle adjustment, final test | **Passed, 6 of 6 marks, built in, off by default.** Five seeds on two unseen drives. After the best fit: KITTI 07 1.60 to .69 m, Moon laboratory 9.1 to 4.6 cm. No false loop on the road. One wrong step at a crossing truck makes most of the error left. ORB-SLAM2's paper has .5 m on KITTI 07 |
| Global bundle adjustment, stages 1 to 5 | Mending false steps passed. The loop rule (12 of 15 marks), the whole solve (30 of 34) and the camera check (13 of 17) failed first and passed on the second attempt. The rule for key photos passed (10 of 10). KITTI 00, 05 and 06 after the best fit: 1.05 to .43 m on average |
| Less drift, stage 1b | **Passed, built in, off by default.** Patches with the shape of the ground, true light, far landmarks held for 30 keyframes. Five seeds. Unseen Moon_6 and Moon_7: ATE .165 to .022 m, 50% lower was needed. Moon_2 to 5 74 to 90% lower, KITTI 05 63%, KITTI 06 35% |
| Less drift, stage 1 | **Failed.** Size check, patch matching and expected errors, with the image centre corrected to 511.5. Best: size check, 3.9% lower mean error against 20% needed. It beats random dropping by 19%. More precise matching made the paths worse, cause open |
| Less drift, search for the cause | **Found:** rocks and bumps inside patches treated as flat. Patches with the relief from our own stereo, in true light, plus far landmarks held for 30 key photos: Moon_2 to 5 .439 to .051 m. One seed, unseen test open. Failed ideas: perspective in the patch, right-photo offset, hidden strips, matched sharpness |
| Loop closure | **Adopted, off by default.** Stage 0 passed narrowly: ground seen from the opposite side is recognised from 2 to 6 m, 23% against 20% needed. Further away the wrong tile wins. Stage 1, Moon out-and-back: a true loop in every run, end error 91% lower or better with .5 to 1 m of added drift, no false loop up to 2 m. Average error 1 cm worse on Moon_2, which fails that mark. Guided matching dropped. Stage 2, real roads: error 82% lower on KITTI 05 without a false loop, but KITTI 06 failed with 10 false loops of 1,367. When every loop needs two others that agree: 83% and 60% lower, no false loop. Stage 3: unseen KITTI 00 passed, 83% lower, no false loop. Unseen Moon_5 failed: no loop tried, because the drift estimate (2.6 to 2.8 m) was above the 2.5 m limit, though true drift was .3 m. With a limit taken from the ground repeat, longer Moon drives passed, and a second, no longer unseen attempt on Moon_5 passed: ATE .475 to .076 m, no false loop. In the pipeline it equals the offline result exactly |
| Local map | **W adopted**, -27% on Moon_4. Linked motions failed: the simulated ground repeats every 4.12 m |
| Leftover tilt | SIFT placed features up to .5 px off. Fixed, confirmed on Moon_3: ATE .87 to .58 m. A small tilt remains |
| Pipeline integration | Same accuracy as offline on all 2689 steps, about 10% faster |
| Better motion | Confirmed. End error 3.90 to 1.37 m on Moon_1, 2.90 to 1.19 m on Moon_2. Tilt not fully solved |
| Rotation error | Reference wrong in frames 117-130. A small tilt bias in VO is likely |
| Moon_1 baseline | 1093 of 1093 steps, 3.93 m off after 261 m |

## Speed
| Study | Outcome |
|---|---|
| Streaming M1 | 8.8 times faster, not real time. One tolerance failed (1.91e-9 against 1e-9) |

## KITTI 04
| Study | Outcome |
|---|---|
| Final BA audit | BA trades position for orientation. Stays off |
| Map eviction order | Mapping became continuous, but accuracy gates failed |
| Landmark loss | The map rejected useful points just before freeing space |
| Local BA under WSL | Stopped at frame 11, too few shared landmarks |
| BA import, BA environment, BA feasibility | Blocked by the Windows environment, which led to the move to WSL |
| Left-ray points, Phase 7 | Mixed. Not adopted |
| Rotation audit, Phase 6 | Steady rotation error linked to a vertical stereo offset, cause unresolved |
| Paired recovery, Phase 5 | All gaps closed, 20.9 m and 10.0 degrees drift over 394 m |
| Recovery, Phase 4 | Passed on single steps |
| Rigid check, Phase 3 | It discarded steps that PnP could solve |
| Full sequence, Phase 2 | 85 of 270 steps lost |
| Sequence 00 smoke test | Data and frame conventions checked |

## Lunar and other data, earlier work
| Study | Outcome |
|---|---|
| Temporal pixels | Small coherent pixel shifts can cause the alternating rotation, source not identified |
| Rendered depth in PnP | Better depth alone did not help at low motion |
| Rendered depth check | Scale and short-range stereo depth are sound |
| Frozen validation | Map tracking accepted 122 of 122 pairs, with worse paired pixel prediction for one arm |
| Two datasets, rotation | Same alternating rotation in both OpenCV versions. Not ready for a long SPICE benchmark |
| SPICE raw sensors | The gyro does not support the marker's large rotations |
| SPICE second environment, SPICE Phase 1 | First blocked, then 20 pairs ran |

## Building the estimator
| Study | Outcome |
|---|---|
| Phase 5A, zero motion | Found why identical photos give a tiny motion. Not the cause of the real error |
| Phase 4C, map stability (design) | More map support, no better prediction. Opt-in |
| Phase 4B, map tracking (design) | Works with a VO fallback. Opt-in |
| Phase 4A, local mapping and BA (design) | Works. Opt-in |
| Phase 3D, feature position | No general gain. Frontend kept |
| Phase 3C, rigid filtering | Fixed a real filtering defect |
| Phase 3B, geometry (frame contract) | Frames and units defined and tested |
| Phase 3A, corrections | First batch of verified fixes |
| Refactoring | One 4,007-line file split into a package |
