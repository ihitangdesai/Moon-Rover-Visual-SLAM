# Documentation

| Read this | To find out |
|---|---|
| [Project README](../README.md) | What works today and how to run it |
| [Architecture](ARCHITECTURE.md) | How the pipeline turns photos into a path, with its real settings and known limits |
| [Roadmap](ROADMAP.md) | What is done, what is next, and what counts as done |
| [Decisions](DECISIONS.md) | Why things are the way they are, with the evidence |
| [Experiments](EXPERIMENTS.md) | Every study, its outcome and its report |
| [Data](DATA.md) | Datasets, calibration, coordinate frames, stored results |
| [Contributing](../CONTRIBUTING.md) | How we use git, tests and experiments |
| [Changelog](../CHANGELOG.md) | What changed, newest first |

**New here?** Read the README, then Architecture. **Words:** *VO* (visual odometry) adds up small camera motions.
*SLAM* also builds a map and corrects the path when it returns somewhere. *BA* (bundle adjustment) refines poses and map
points together. *Reference* is the dataset's recorded path. *ATE* is average position error along the path.

Update the matching document in the same commit as the change. `tests/test_docs.py` fails on broken links and on
reports missing from the experiment index.
