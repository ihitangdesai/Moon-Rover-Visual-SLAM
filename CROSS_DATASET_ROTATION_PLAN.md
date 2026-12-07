# Preregistered conditional rotation diagnostics — 2026-12-04

Base bc8e27f; production VO unchanged. Existing SPICE smoke is reused, never re-extracted.

SPICE: marker poses are ^G T_M, quaternions explicitly qx,qy,qz,qw from verified raw MCAP export. Normalize finite nonzero quaternions; report input norm deviations. Use shortest-arc SLERP at integer original camera headers, within bracketing GT gaps <=100,000,000 ns only, no extrapolation. Verify nominal brackets against canonical associations. Relative angle is magnitude(Log(R_i^T R_j)), degrees in [0,180]. Compare scalar magnitudes, not full SO(3) RPE. Fixed marker-camera rotation conjugates increments and leaves scalar angles invariant, conditional on a rigid mount and matching physical times.

Before viewing new GT results, fix timing sensitivity shifts to {-20,-10,0,+10,+20} ms, applied uniformly to camera query times; these are illustrative perturbations, not a measured uncertainty bound or fitted clock correction. Keep the same <=100 ms bracket policy; report all coverage and each shift, never select an optimum. Report intersection coverage if direct populations differ.

SPICE image diagnostics: all existing 20 pairs; no new SIFT/ASIFT or VO extraction. Raw grayscale absolute differences, whole-frame and fixed 2x2 regional Hanning-window phase correlation, plus diagnostic bidirectional pyramidal LK (21x21, maxLevel=3, COUNT|EPS 30/.01), seeded from saved source stereo pixels. Fixed FB<=1px and image bounds; report rejected counts. This is a diagnostic measurement, not the original descriptor match population or a production change. Compare saved stereo geometry, support and PnP/Kabsch increments around 14->15.

LuSNAR: only existing indices 13..21 and 797..805, eight pairs each; published LuSNAR filenames are integer timestamps, so retain both sequence index and actual filename/header identity. Use original optical CAHV K (f610.17784,c512), 310mm baseline, manual triangulation, seed42 per interval, one OpenCV thread, bounded feature cache matching prior capture methodology. Use unchanged capture_frontend.py. No GT online. Preserve source hashes and compare only pure-VO fields from historical mapping-run captures, never BA-corrected poses. Both historical and new images must match hashes.

Controls supervised at 600s, 2GiB combined working set, 1GiB output. Output is a new research directory; no existing result overwritten. GT is offline only. Existing LuSNAR exact timestamp association/quaternion wxyz convention is retained; no unverified mount used. Environment changes include Python/NumPy/SciPy as well as OpenCV, so measured changes cannot uniquely be attributed to OpenCV.

No 200-pair SPICE run, parameter fitting, clock fitting, mounting fitting, global trajectory metrics, mapping or BA. Completion includes regression tests, bounded-run evidence and an explicit conditional-accuracy limitation.
