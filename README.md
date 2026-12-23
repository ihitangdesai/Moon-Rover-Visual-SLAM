# Visual SLAM for moon rovers

[![Tests](https://github.com/ihitangdesai/Moon-Rover-Visual-SLAM/actions/workflows/tests.yml/badge.svg?branch=dev)](https://github.com/ihitangdesai/Moon-Rover-Visual-SLAM/actions/workflows/tests.yml)

**There is no GPS on the Moon. This project works out where a rover is, and maps the ground around it, using only two cameras.**

SLAM means *simultaneous localization and mapping*: building a map while finding your own place in it. I started this
project as a research intern at ISRO, India's space agency, and am developing it into a complete system.

![Estimated and true path on simulated lunar terrain, from above and from the side](docs/images/moon1_path.svg)

## Result so far

On four routes of simulated Moon (LuSNAR), with every photo tracked:

| Measure | Moon_1, 261 m | Moon_2, 343 m | Moon_3, 256 m | **Moon_4, 291 m, final test** |
|---|---|---|---|---|
| **Position error at the end** | **0.48 m** (0.18% of the distance) | **0.81 m** (0.24%) | **1.14 m** (0.45%) | **0.61 m** (0.21%) |
| Average position error (RMS) | 0.23 m | 0.43 m | 0.45 m | 0.40 m |
| Direction error at the end | 0.22° | 0.60° | 0.73° | 0.48° |

The first version, measured from photo to photo, ended 3.90 m off on Moon_1 and 2.90 m off on Moon_2.

- **Conditions:** averages over five random seeds, at every fifth photo, with the local map on (`map` below, off by default).
- **A fair test:** Moon_1 to 3 were used to choose the method. Moon_4 was opened only afterwards and scored once. There the local map cut the
  average error from 0.54 to 0.40 m.
- **From recorded matches:** the table is computed offline. The full pipeline then ran all four routes with one seed and gave the same motion.
- **Still weak:** every path ends too low, and the reason is not fully known. All images are simulated.

The true path is used only for scoring, never by the estimator, and the estimate is not stretched or fitted to it.
The chart shows one run.

## How it works

```mermaid
flowchart LR
    A[Left and right photo] --> B[Find the same points<br/>in both photos]
    B --> C[Work out how far<br/>away they are]
    C --> D[Match them to<br/>a recent key photo]
    D --> E[Work out the motion<br/>from all four photos]
    E --> G[Fine-tune the last five<br/>key photos together]
    G --> F[Path and 3D map]
```

Lunar ground is hard for cameras: grey, repetitive, and lit by harsh low sun. Each photo is therefore searched from 21
simulated viewpoints (ASIFT), which finds more reliable points than a single view but costs time. Accuracy comes first,
speed last. [Full architecture](docs/ARCHITECTURE.md)

## Status

| Part | State |
|---|---|
| Motion from two cameras (stereo visual odometry) | ✅ Working |
| 3D map for display | ✅ Working |
| Local map: refining five key photos together | ✅ Working, optional |
| Height: paths end too low | 🔬 Open |
| Loop closure: recognising a place and correcting the path | ✅ Working, optional |
| Finding itself again after getting lost | ⬜ Planned |
| Real time | ⬜ Planned last. Now about 1.5 s per photo on a laptop |

Loop closure works in the pipeline, off by default. Finding itself again after a loss is still missing, so this is not complete SLAM yet. [Roadmap](docs/ROADMAP.md)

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
.venv/bin/python -m tools.live_run Moon_1 0 200 map    # the same with the local map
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
