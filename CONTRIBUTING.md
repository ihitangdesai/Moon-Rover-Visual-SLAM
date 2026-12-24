# How we work

## Version control
- One branch per piece of work. One purpose per commit, with a message that says what changed.
- Never rewrite or delete recorded research history. Failed experiments stay in it.
- No datasets, results, credentials or generated files in git. Results go to `E:\LuSNAR_results` with checksums.
- `tools/check.sh` passes before work is merged or handed over.
- `tools/backup.sh` writes a verified copy of every branch to the E: drive. It is not a substitute for a remote.

## Code
- Change the matching page in `docs/` in the same commit, and add a line to `CHANGELOG.md` for anything a user would notice.
- Reuse before adding. Default behaviour does not change silently: new estimator features start switched off.
- A bug fix comes with a test that fails without it.
- A speed or structure change must reproduce the earlier poses exactly, or state the measured difference.

## Publishing
- Finished work reaches `dev` through a pull request from a branch named after the work, such as `loop-closure`. It explains the change and shows the results.
  It is merged after all tests pass and it has been reviewed.
- `main` is updated only when the roadmap is complete.
- Local working branches are not uploaded.
- Experiment plans and reports stay in local git. `tools/public_copy.py` removes them from the upload checkout.

## Long or parallel runs
- Measure one part's peak memory first, then start all parts through `tools/run_parts.py`. It keeps 3 GB free.
- Long jobs must resume after an interruption without changing their result.
- No trials beside a run that will be judged.

## Experiments
1. Write the question, method, data, metrics and pass mark in a `*_PLAN.md`. Commit it before running.
2. The estimator never reads a true path. Scoring and diagnosis are separate programs.
3. No scale fitting. Compare methods over at least five seeds, because one seed can mislead.
4. Report every result, including failures. Pass marks do not move afterwards. Label anything added later as such.
5. KITTI 10 is held out until the final validation. It is used once.
6. To save time, one seed may run first on all drives. It can end a test early by a rule written in the plan, but never pass it.
