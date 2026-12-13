# Moon_1 Phase 4 | Frozen temporal measurement protocol

Base 9d11d64. No new features or stereo processing. Require verified Phase 3
digests, exact 16 original full PnP poses and final indices before simulation.
Use full original source XYZ (mm), feature IDs, order and intrinsics. One
OpenCV thread, seed 42 for every frozen solver call. No body GT at fitting.

D maps next camera into current. Generate next pixels from D inverse, retaining
original 3D. Identity, single +0.01° rotations about x,y,z and +1 mm translations
along x,y,z, combined rotvec (0.01,-0.006,0.004)° and (1,-0.5,1) mm, moving
rotvec (0.2,1.5,-0.1)° and (0.02,-0.04,0.24) m. Exact checks on every motion
and pair before adding any perturbations. Require <0.0001° and <0.00001 m.
Use one shared synthetic population per pair visible in every projection
with Z positive and pixels in [2,1022) on both axes. Preserve the full real
baseline separately. Same split for real and synthetic comparisons on this
subset. Hold out 64-pixel source cells with (col+2*row)%5==0. Purge train
rows sharing rounded measured source or target coordinates, feature IDs,
or rounded exact projected coordinates in any motion with holdout.

Perturb only identity, combined and moving cases on both windows. Vector
RMS amplitudes 0.01, 0.05, 0.10 px bracket Phase 5A quiet whole-image
horizontal shift magnitudes (~0.009–0.117 px). These are scenarios, not
calibrated noise. PCG64 seed 41000+source index, same fields across motions.
Use normalized source x,y=(uv-512)/512. B independent normal rows, C uniform
(1,0.5), D smooth (sin(pi*x),cos(pi*y)), E affine (x+0.5*y,0.5*x-y),
F shuffled D vectors. D/E remove empirical vector mean before RMS scaling.
B has zero population expectation, no sample recentering. C/D/E/F and B
receive alternating sign by within-window pair parity. Also test constant
sign C control. This imposes alternation, does not discover it. Same seed
for permutation after Gaussian draw. Report angular error vectors in each
source basis, local adjacent negative dots and true relative angle errors.
Refit on train and score against perturbed and exact clean target pixels
on fixed train and held-out rows, including rejected rows. Report support
and linearized all-row response vs robust fits. No adaptive changes.

Recorded images: reuse saved phase correlation. At the original left source
locations compute grayscale pyramidal LK uninitialized, both directions,
21x21, max level 3, 30 steps/0.01 epsilon, require both statuses, in bounds,
round-trip <=0.5 px. No pose from flow. Compare signed LK vs feature motion,
phase shifts, exact and <0.01 px repeats, fractional parts, nearest-neighbour
centered vector correlations after rounded source deduplication (seed
51000+index permutation control), signed 4x4 cell means and 9x9 local
intensity standard deviation halves. Evaluate adjacent directions of
unique shared middle-frame ID chains at exactly equal keypoint positions.
Report raw flow, cross-method differences and post-fit residuals separately.
Neither shared images nor post-fit residuals establish independent noise.
Classify only after these tests. No extra variants or interval expansion.
