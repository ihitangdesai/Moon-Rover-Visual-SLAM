# Visual SLAM for moon rovers

**There is no GPS on the Moon. This project works out where a rover is, and maps the ground around it, using only two cameras.**

SLAM means *simultaneous localization and mapping*: building a map while finding your own place in it. I started this
project as a research intern at ISRO, India's space agency, and am developing it into a complete system.

![Estimated and true path on simulated lunar terrain, from above and from the side](docs/images/moon1_path.svg)

## Result so far

On 261 m of simulated Moon (LuSNAR, sequence Moon_1):

| Measure | Value |
|---|---|
| Steps tracked | **1093 of 1093** |
| Position error at the end | **3.93 m** (1.50% of the distance) |
| Average position error (RMS) | 1.63 m |
| Direction error at the end | 3.23° |

This is one sequence and one random seed. The true path is used only for scoring, never by the estimator, and the
estimate is not stretched or fitted to it. Most of the remaining error is in height, which is what the current step
targets. [Conditions and limits](LUNAR_BASELINE_REPORT.md)

## How it works

```mermaid
flowchart LR
    A[Left and right photo] --> B[Find the same points<br/>in both photos]
    B --> C[Work out how far<br/>away they are]
    C --> D[Find them again<br/>in the next photo]
    D --> E[Work out how<br/>the rover moved]
    E --> F[Path and 3D map]
```

Lunar ground is hard for cameras: grey, repetitive, and lit by harsh low sun. Each photo is therefore searched from 21
simulated viewpoints (ASIFT), which finds more reliable points than a single view but costs time. Accuracy comes first,
speed last. [Full architecture](docs/ARCHITECTURE.md)

## Status

| Part | State |
|---|---|
| Motion from two cameras (stereo visual odometry) | ✅ Working |
| 3D map for display | ✅ Working |
| Reducing a small, steady tilt error | 🔬 In progress |
| Refinement of path and map (bundle adjustment) | ⚠️ Built, but off: it [made position worse](KITTI_FINAL_BA_AUDIT.md) |
| Loop closure: recognising a place and correcting the path | ⬜ Not working yet |
| Finding itself again after getting lost | ⬜ Planned |
| Real time | ⬜ Planned last. Now about 1.5 to 2 s per frame on a laptop |

Until loop closure works, this is visual odometry with a map, not complete SLAM. [Roadmap](docs/ROADMAP.md)

## How the work is done

- **The pass mark comes first.** Recent experiments have a plan committed before they run.
- **Failures stay in.** The [experiment list](docs/EXPERIMENTS.md) includes what did not work, and why.
- **One dataset is locked away.** KITTI sequence 10 is untouched until the final test.
- **The answer key is checked too.** In one stretch of Moon_1 the supplied true path
  [disagrees with the photos](ROTATION_DRIFT_REPORT.md).

## Run it

Python 3.11 on Linux. GTSAM is optional.

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements-vo-test.txt

tools/check.sh                                     # all tests, in parallel
.venv/bin/python -m tools.live_run Moon_1 0 200    # run the pipeline and watch it live
.venv/bin/python -m tools.serve_site               # project site at localhost:8420
```

The datasets are not included. [Which ones, and where they go](docs/DATA.md)

## Find your way around

| Path | Contents |
|---|---|
| `visual_slam/` | The estimator. Start at `streaming.py` |
| `tools/` | Runners, scoring and diagnosis |
| `tests/` | Automated tests |
| `web/`, `live/` | Project site, and the live view of a running pipeline |
| `docs/` | [Architecture, decisions, roadmap, experiments and data](docs/README.md) |
| `*_PLAN.md`, `*_REPORT.md` | Each experiment's plan and result |

## Contact

**Hitang Desai** · [LinkedIn](https://www.linkedin.com/in/hitang-ketankumar-desai-a85915144) · [GitHub](https://github.com/ihitangdesai)
