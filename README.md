# Visual SLAM for moon rovers

[![Tests](https://github.com/ihitangdesai/Moon-Rover-Visual-SLAM/actions/workflows/tests.yml/badge.svg?branch=dev)](https://github.com/ihitangdesai/Moon-Rover-Visual-SLAM/actions/workflows/tests.yml)

**There is no GPS on the Moon. This project works out where a rover is, and maps the ground around it, using only two cameras.**

SLAM means *simultaneous localization and mapping*: building a map while finding your own place in it. I started this
project as a research intern at ISRO, India's space agency, and am developing it into a complete system.

![Moon_7, 290 m of simulated Moon: the estimated path lies on the true path, and the error at the end falls from 43 to 4 cm](docs/images/moon7_path.svg)

## Result so far

Two routes of simulated Moon (LuSNAR) were kept closed until the new method was finished, then scored once:

| Average position error (RMS) | Before | **Now** |
|---|---|---|
| **Moon_6, final test** | 17.6 cm | **2.7 cm** |
| **Moon_7, final test** | 15.5 cm | **1.7 cm** |
| Moon_2, 343 m | 43.5 cm | 4.6 cm |
| Moon_3, 256 m | 44.9 cm | 6.9 cm |
| Moon_4, 291 m | 39.6 cm | 10.2 cm |
| Moon_5, 415 m | 47.5 cm | 4.7 cm |
| Moon_1, 261 m | 23.1 cm | 23.5 cm, see below |

**What changed:** small rocks and bumps used to be treated as flat ground, which tilted the path a little with every photo. The
new method uses their real shape and holds on to landmarks far away.

- **Conditions:** averages over five random seeds, at every fifth photo, without loop closure. No photo was lost. The new method is
  `relief` below, off by default.
- **Moon_1 did not improve:** in one stretch the supplied true path disagrees with the photos, so it cannot show the gain.
- **On real roads (KITTI),** where these methods are much less accurate: 21.1 to 7.7 m on sequence 05, 7.6 to 5.0 m on 06.
- **From recorded matches:** the table is computed offline. The full pipeline then drove all of Moon_5 with one seed and gave the same path.
- **Still weak:** loop closure and the new method do not work well together yet. On Moon_5 the average error grows from 4.8 to
  15.8 cm with both on (one seed). All Moon images are simulated.

The true path is used only for scoring, never by the estimator, and the estimate is not stretched or fitted to it.
The chart shows Moon_7: one run from above, and the error of all five runs.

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
| Less drift: real shape of the ground, far landmarks | ✅ Working, optional |
| Refining the whole path at once (global bundle adjustment) | ⬜ Next |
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
.venv/bin/python -m tools.live_run Moon_1 0 200 relief # the new method, most accurate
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
