# Visual SLAM for moon rovers

[![Tests](https://github.com/ihitangdesai/Moon-Rover-Visual-SLAM/actions/workflows/tests.yml/badge.svg?branch=dev)](https://github.com/ihitangdesai/Moon-Rover-Visual-SLAM/actions/workflows/tests.yml)

**There is no GPS on the Moon. This project works out where a rover is, and maps the ground around it, using only two cameras.**

SLAM means *simultaneous localization and mapping*: building a map while finding your own place in it. I started this
project as a research intern at ISRO, India's space agency, and am developing it into a complete system.

![Moon_7, 290 m of simulated Moon: the estimated path lies on the true path, and the error at the end falls from 43 to 4 cm](docs/images/moon7_path.svg)

## Result so far

Two real drives were kept closed until the newest part was finished, then scored once. That part, *global bundle adjustment*,
refines the whole path, all landmarks and the camera's own calibration together at the end of a drive:

| Average position error (RMS), from the start | Without it | **With it** |
|---|---|---|
| **KITTI 07, final test:** a car on a real road, 694 m | 2.41 m | **0.81 m** |
| **LunaPolaris 02, final test:** a small rover in a Moon laboratory, 28 m | 11.5 cm | **5.6 cm** |

On simulated Moon (LuSNAR), without recognising known places:

| Drive | Local map only | + real shape of the ground | **+ global bundle adjustment** |
|---|---|---|---|
| Moon_2, 343 m | 43.5 cm | 4.6 cm | **3.7 cm** |
| Moon_3, 256 m | 44.9 cm | 6.9 cm | **3.5 cm** |
| Moon_4, 291 m | 39.6 cm | 10.2 cm | **4.9 cm** |
| Moon_5, 415 m | 47.5 cm | 4.7 cm | **2.7 cm** |
| Moon_6, 234 m, final test of the second version | 17.6 cm | **2.7 cm** | not run |
| Moon_7, 290 m, final test of the second version | 15.5 cm | **1.7 cm** | not run |
| Moon_1, 261 m | 23.1 cm | 23.5 cm | 20.7 cm, see below |

- **Conditions:** averages over five random seeds, on the Moon at every fifth photo. No photo was lost. Everything here is off by default, `all` below turns it on.
  "Without it" already includes loop closure on KITTI 07. In the laboratory the paths are laid on each other over the first 5 m,
  because its true directions are only known to about a degree.
- **As most papers measure,** after the best fit: KITTI 07 1.60 to 0.69 m, the laboratory 9.1 to 4.6 cm. On the KITTI roads used
  for development it is now 0.84 m (sequence 00, 3.7 km), 0.28 m (05, 2.2 km) and 0.17 m (06, 1.2 km).
- **Not the best on KITTI 07:** the ORB-SLAM2 paper reports 0.5 m there. Most of our error comes from one second, in which a truck
  crosses in front of the car and the program takes part of its motion for its own.
- **Still weak:** such single wrong steps go unnoticed. In the laboratory two of five runs took one on gravel that looks alike
  everywhere. Noticing them is the next step.
- **Moon_1 cannot show the gain:** in one stretch the supplied true path disagrees with the photos.

The true path is used only for scoring, never by the estimator, and the estimate is not stretched or fitted to it.
The chart shows Moon_7 without global bundle adjustment: one run from above, and the error of all five runs.

## How it works

```mermaid
flowchart LR
    A[Left and right photo] --> B[Find the same points<br/>in both photos]
    B --> C[Work out how far<br/>away they are]
    C --> D[Match them to<br/>a recent key photo]
    D --> E[Work out the motion<br/>from all four photos]
    E --> G[Fine-tune the last five<br/>key photos together]
    G --> H[At the end: refine the whole<br/>path, landmarks and camera]
    H --> F[Path and 3D map]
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
| Refining the whole path at once (global bundle adjustment) | ✅ Working, optional |
| Noticing wrong steps, and getting past bad photos | ⬜ Next |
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
.venv/bin/python -m tools.live_run Moon_1 0 200 relief # with the real shape of the ground
.venv/bin/python -m tools.live_run Moon_1 0 200 all    # with global bundle adjustment at the end, most accurate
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
