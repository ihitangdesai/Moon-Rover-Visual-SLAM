# Experiments

Newest first within each group. Outcomes are short. The report holds the conditions and limits.

## Lunar, current pipeline
| Study | Outcome |
|---|---|
| [Rotation error](../ROTATION_DRIFT_REPORT.md) | Reference wrong in frames 117-130. A small tilt bias in VO is likely |
| [Moon_1 baseline](../LUNAR_BASELINE_REPORT.md) | 1093 of 1093 steps, 3.93 m off after 261 m |

## Speed
| Study | Outcome |
|---|---|
| [Streaming M1](../REALTIME_M1_REPORT.md) | 8.8 times faster, not real time. One tolerance failed (1.91e-9 against 1e-9) |

## KITTI 04
| Study | Outcome |
|---|---|
| [Final BA audit](../KITTI_FINAL_BA_AUDIT.md) | BA trades position for orientation. Stays off |
| [Map eviction order](../KITTI_EVICTION_REPORT.md) | Mapping became continuous, but accuracy gates failed |
| [Landmark loss](../KITTI_ATTRITION_REPORT.md) | The map rejected useful points just before freeing space |
| [Local BA under WSL](../KITTI_WSL_BA_REPORT.md) | Stopped at frame 11, too few shared landmarks |
| [BA import](../KITTI_LOCAL_BA_IMPORT_STOP.md), [BA environment](../KITTI_BA_ENVIRONMENT_BLOCK.md), [BA feasibility](../KITTI_LOCAL_BA_FEASIBILITY.md) | Blocked by the Windows environment, which led to the move to WSL |
| [Left-ray points, Phase 7](../KITTI_PHASE7_REPORT.md) | Mixed. Not adopted |
| [Rotation audit, Phase 6](../KITTI_PHASE6_REPORT.md) | Steady rotation error linked to a vertical stereo offset, cause unresolved |
| [Paired recovery, Phase 5](../KITTI_PHASE5_REPORT.md) | All gaps closed, 20.9 m and 10.0 degrees drift over 394 m |
| [Recovery, Phase 4](../KITTI_RECOVERY_REPORT.md) | Passed on single steps |
| [Rigid check, Phase 3](../KITTI_RIGID_REPORT.md) | It discarded steps that PnP could solve |
| [Full sequence, Phase 2](../KITTI04_REPORT.md) | 85 of 270 steps lost |
| [Sequence 00 smoke test](../KITTI_SMOKE_REPORT.md) | Data and frame conventions checked |

## Lunar and other data, earlier work
| Study | Outcome |
|---|---|
| [Temporal pixels](../LUSNAR_TEMPORAL_REPORT.md) | Small coherent pixel shifts can cause the alternating rotation, source not identified |
| [Rendered depth in PnP](../LUSNAR_PNP_REPORT.md) | Better depth alone did not help at low motion |
| [Rendered depth check](../LUSNAR_DEPTH_REPORT.md) | Scale and short-range stereo depth are sound |
| [Frozen validation](../LUSNAR_VALIDATION_REPORT.md) | Map tracking accepted 122 of 122 pairs, with worse paired pixel prediction for one arm |
| [Two datasets, rotation](../CROSS_DATASET_ROTATION_REPORT.md) | Same alternating rotation in both OpenCV versions. Not ready for a long SPICE benchmark |
| [SPICE raw sensors](../SPICE_RAW_SENSOR_REPORT.md) | The gyro does not support the marker's large rotations |
| [SPICE second environment](../SPICE_SECONDARY_ENV_REPORT.md), [SPICE Phase 1](../SPICE_PHASE1_REPORT.md) | First blocked, then 20 pairs ran |

## Building the estimator
| Study | Outcome |
|---|---|
| [Phase 5A, zero motion](../PHASE5A_REPORT.md) | Found why identical photos give a tiny motion. Not the cause of the real error |
| [Phase 4C, map stability](../PHASE4C_REPORT.md) ([design](../PHASE4C_ARCHITECTURE.md)) | More map support, no better prediction. Opt-in |
| [Phase 4B, map tracking](../PHASE4B_REPORT.md) ([design](../PHASE4B_ARCHITECTURE.md)) | Works with a VO fallback. Opt-in |
| [Phase 4A, local mapping and BA](../PHASE4A_REPORT.md) ([design](../PHASE4A_ARCHITECTURE.md)) | Works. Opt-in |
| [Phase 3D, feature position](../PHASE3D_REPORT.md) | No general gain. Frontend kept |
| [Phase 3C, rigid filtering](../PHASE3C_REPORT.md) | Fixed a real filtering defect |
| [Phase 3B, geometry](../PHASE3B_REPORT.md) ([frame contract](../PHASE3B_FRAME_CONTRACT.md)) | Frames and units defined and tested |
| [Phase 3A, corrections](../PHASE3A_IMPLEMENTATION.md) | First batch of verified fixes |
| [Refactoring](../REFACTORING_LOG.md) | One 4,007-line file split into a package |
