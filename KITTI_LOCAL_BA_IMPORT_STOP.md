# KITTI local BA import qualification — BLOCKED

Research branch codex/kitti-local-ba-smoke, base cc0dd0a. Draft only.

The modular package previously re-exported DescriptorBasedPlaceRecognition
eagerly and slam_enhanced imported it unconditionally. Its only construction
in the package is under enable_loop_closure. DBSCAN, cosine_similarity and
NearestNeighbors serve place recognition. The separate main CLI checks sklearn
and the legacy monolith imports it independently. Local VO, local mapping,
association and BA have no direct sklearn calls. The draft defers that export,
the wrapper import and the three dependencies until requested. Missing packages
raise a contextual ModuleNotFoundError. Native loader errors propagate.
Loop closure and the integration tests have not been exercised.

The single qualification attempt in moon-kitti-ba used
`python -B -m tools.kitti_ba_probe cv-first`. It reached visual_slam/__init__.py
→ loop_closure → visualisation → matplotlib.pyplot → matplotlib.transforms
→ matplotlib._path. The package also imports visualisation directly. This
demonstrates an initialization dependency. It does not establish that the
factor graph needs plotting. The probe stopped before numerical assertions.

Windows Code Integrity on 14 December 2026 at 22:31:36 recorded 3077
(136434) and 3033 (136432), policy {0283ac0f-fff1-49ae-ada1-8a933130cad6}.
The unsigned file
`C:\Users\ihita\anaconda3\envs\moon-kitti-ba\Lib\site-packages\matplotlib\_path.cp311-win_amd64.pyd`
is 306688 bytes. SHA256 4e7c6ee12ce9eff4f12a09d48088670c83d868912e22c75ccfd43dae12c35db9
matches conda-forge matplotlib-base 3.11.2 py311h37e69b4_2 metadata.
No security settings, packages, VO algorithms or map interfaces were changed.
No additional execution after the block. No regression or BA tests ran.
Zero of 40 KITTI edges attempted. No trajectory or BA performance claims.

Evidence root
`C:\Users\ihita\.codex\visualizations\2026\10\26\01a17a40-6737-72e1-8280-1a7ebd0d08c1`.
The original kit04_ba_integration_v1/installed.json has SHA256
45C093CCC25A38A650613971B19530347AAE453DCF1CB3BE14C9501124263C79.
kit04_ba_integration_v2 contains probe.txt, binary.txt, events.txt and
SHA256SUMS.txt (manifest SHA256 B8224F451B0F7041C9A988103BFCF322392C5E92B12EA6F327F688932610B2B5).
Review the exact draft with `git diff cc0dd0a HEAD -- visual_slam tools/kitti_ba_probe.py`.
Requalification requires a separately authorized resolution of the plotting
dependency. Keep the recovery observation change and experiment on hold.
