# Visual SLAM for moon rovers

Stereo visual navigation for a lunar rover: estimate where the rover is, and map the ground, from two cameras alone.
Accuracy on lunar images comes first. Real time comes last.

## Status

| Part | State |
|---|---|
| Frame-to-frame motion (stereo visual odometry, 21-view ASIFT) | Working |
| 3D map for display | Working |
| Bundle adjustment | Implemented, off by default: it made position worse in our tests ([audit](KITTI_FINAL_BA_AUDIT.md)) |
| Loop closure | **Not working.** Candidates are found, but the path is never corrected |
| Relocalization, real time | Not started |

**Lunar baseline:** 261 m of simulated Moon (LuSNAR Moon_1), 1093 of 1093 steps tracked, 3.93 m final position error
(1.50%), one seed. See the [report](LUNAR_BASELINE_REPORT.md) for conditions and limits.

## Use

Python 3.11 on Linux. `requirements-vo-test.txt` lists the tested versions. GTSAM is optional.

```bash
.venv/bin/python -m tools.live_run Moon_1 0 200    # run the pipeline and watch it live
.venv/bin/python -m tools.serve_site               # site: localhost:8420, live view: localhost:8420/live.html
tools/check.sh                                     # all tests, in parallel
```

Datasets are read from `/mnt/e/LuSNAR` and `/mnt/e/KITTI-Odometry/verified`, and are not in this repository.

## Layout

| Path | Contents |
|---|---|
| `visual_slam/` | The estimator. `streaming.py` is the current entry point, `slam_core.py` the reference implementation |
| `tools/` | Runners, scoring and diagnosis. Only scoring, diagnosis and the live viewer may open true paths |
| `tests/` | Automated tests |
| `web/`, `live/` | Public site, and the private live view |
| `*_PLAN.md`, `*_REPORT.md` | Each experiment's protocol, committed before its run, and its result |

All documentation starts at [docs/README.md](docs/README.md).
