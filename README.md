# Visual SLAM for moon rovers

[![Tests](https://github.com/ihitangdesai/Moon-Rover-Visual-SLAM/actions/workflows/tests.yml/badge.svg?branch=dev)](https://github.com/ihitangdesai/Moon-Rover-Visual-SLAM/actions/workflows/tests.yml)

**There is no GPS on the Moon. This project works out where a rover is, and maps the ground around it, using only two cameras.**

SLAM means *simultaneous localization and mapping*: building a map while finding your own place in it. I started this
project as a research intern at ISRO, India's space agency, and am developing it into a complete system.

![Estimated and true path on simulated lunar terrain, from above and from the side](docs/images/moon1_path.svg)

## Result so far

On three routes of simulated Moon (LuSNAR), with every step tracked:

| Measure | Moon_1, 261 m | Moon_2, 342 m | Moon_3, 256 m |
|---|---|---|---|
| **Position error at the end** | **0.82 m** (0.31% of the distance) | **1.34 m** (0.39%) | **1.48 m** (0.58%) |
| Average position error (RMS) | 0.35 m | 0.70 m | 0.58 m |
| Direction error at the end | 0.47° | 1.00° | 0.95° |

All numbers are averages over five random seeds. The table is measured at every fifth photo. The first version, measured from photo to
photo, ended 3.90 m off on Moon_1 and 2.90 m off on Moon_2.

The method was developed on Moon_1 and Moon_2, and its last change was confirmed on Moon_3, which had not been scored before. That change
lowered the average error on all three routes, but made the end position on Moon_2 slightly worse, from 1.19 to 1.34 m. The table
comes from recorded matches. The full pipeline was then run on all three routes with one seed. It tracked every photo and gave the same
motion as the recordings.

The true path is used only for scoring, never by the estimator, and the estimate is not stretched or fitted to it.
The chart shows one run.

## How it works

```mermaid
flowchart LR
    A[Left and right photo] --> B[Find the same points<br/>in both photos]
    B --> C[Work out how far<br/>away they are]
    C --> D[Match them to<br/>a recent key photo]
    D --> E[Work out the motion<br/>from all four photos]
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
| Removing a small leftover tilt error | 🔬 In progress |
| Refinement of path and map (bundle adjustment) | ⚠️ Built, but off: it made position worse |
| Loop closure: recognising a place and correcting the path | ⬜ Not working yet |
| Finding itself again after getting lost | ⬜ Planned |
| Real time | ⬜ Planned last. Now about 1.5 to 2 s per frame on a laptop |

Until loop closure works, this is visual odometry with a map, not complete SLAM. [Roadmap](docs/ROADMAP.md)

## How the work is done

- **The pass mark comes first.** Recent experiments have a plan committed before they run.
- **Failures stay in.** The [experiment list](docs/EXPERIMENTS.md) includes what did not work, and why.
- **One dataset is locked away.** KITTI sequence 10 is untouched until the final test.
- **The answer key is checked too.** In one stretch of Moon_1 the supplied true path
  disagrees with the photos.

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
| `visual_slam/` | The estimator. Start at `keyframe_vo.py` |
| `tools/` | Runners, scoring and diagnosis |
| `tests/` | Automated tests |
| `web/`, `live/` | Project site, and the live view of a running pipeline |
| `docs/` | [Architecture, decisions, roadmap, experiments and data](docs/README.md) |

## Contact

**Hitang Desai** · [LinkedIn](https://www.linkedin.com/in/hitang-ketankumar-desai-a85915144) · [GitHub](https://github.com/ihitangdesai)
