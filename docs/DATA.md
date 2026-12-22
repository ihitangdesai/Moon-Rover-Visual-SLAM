# Data

Nothing here is stored in git.

## Datasets
| Dataset | Place | Use |
|---|---|---|
| LuSNAR Moon_1 to Moon_9 (simulated, MIT licence) | `/mnt/e/LuSNAR`, only Moon_1 unpacked | Main development and validation |
| KITTI Odometry (real roads) | `/mnt/e/KITTI-Odometry/verified` | 04 for development. 00, 05 and 06 for loops. **10 held out** |

KITTI is published under a non-commercial licence, so check its terms before showing its images publicly.

## Calibration and frames
- **LuSNAR:** 1024 x 1024, focal length 610.17784 px, centre (512, 512), baseline .31 m, no distortion.
- **Camera axes:** x right, y down, z forward. **LuSNAR body axes:** x forward, y right, z down. Quaternions are w, x, y, z.
- **Published camera mount:** (1, -.155, -1.5) m on the body, pitched 20 degrees down. Consistent with Moon_1, though its height is untested.
- **Increments** map the current camera into the previous one and multiply on the right. Details: frame contract.
- Inside the estimator, 3D points are in millimetres and poses in metres.

## Known problems
- Moon_1 `gt.txt` disagrees with the photos in frames 117-130 (report).
- The E: drive has had one recorded read error and a recovered-files folder. Keep a second copy of anything important.

## Stored results
| Folder | Contents |
|---|---|
| `E:\LuSNAR_results\moon1_baseline_v1` | Baseline run, 810 MB, checksums |
| `E:\LuSNAR_results\moon1_rotation_sources_v1` | Step 2a evidence, checksums |
| `E:\LuSNAR_results\moon1_web_v1` | Site data, can be rebuilt with `tools.export_web` |
| `E:\LuSNAR_results\loop_closure_v1` | Step 4 evidence: features, pairs, results, checksums |
| `E:\LuSNAR_results\live` | Live recordings, about .5 MB per frame. Safe to delete when not needed |
| `E:\moon-rover-slam-backups` | Copies of the git history. `git clone FILE.bundle` restores one |
| `/home/ihita/projects/kit04_stream_m1_v1` | M1 speed evidence, checksums |
