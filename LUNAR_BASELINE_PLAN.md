# L1: full Moon_1 lunar baseline. Protocol, frozen before the run

**Question:** how far does the unchanged ASIFT VO drift over all 1,094 Moon_1 frames (261 m), and where?

**Estimator:** `StreamingStereoVO` at 430e24b, seed 42, manual triangulation, PnP recovery, no map, BA, IMU
or loop closure. f=610.17784 px, centre (512,512), baseline 0.31 m, no distortion. No parameter changes.
It never reads `gt.txt`, depth or labels.

**Execution:** with fixed per-frame seeds an edge does not depend on earlier edges, so the run is split into
four parallel shards that overlap by one edge. Overlapping edges must be identical, else the run is invalid.
Parallel load makes timing meaningless, so none is reported.

**Scores**
1. *Mount-free, primary:* edges tracked, per-edge rotation angle error, rotation angle error over 10, 25, 50
   and 100 m windows, path length ratio on edges turning less than 0.05 deg. Rotation angle does not depend
   on how the camera is mounted.
2. *Conditional:* ATE, endpoint and RPE using the published mount: camera at (1, -0.155, -1.5) m, x forward,
   y right, z down, pitched 20 deg down. This mount is not verified for this export, so these numbers are not
   physical accuracy claims.
3. *Mount check:* fit only the camera-to-body rotation from matched rotation axes on edges 0-545, test on
   546-1092, and compare with the published 20 deg pitch. Ground truth is used offline for this diagnosis.

**No pass/fail gate.** This is a baseline. Lost edges are reported and never bridged.
Failure list: the 20 worst edges with their match and inlier counts.

**Outputs:** `E:\LuSNAR_results\moon1_baseline_v1`: per-frame visual records for later replay, poses,
scores, hashes. Key result files are also copied to Linux.
