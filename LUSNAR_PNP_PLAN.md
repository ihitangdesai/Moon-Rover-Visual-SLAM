# Moon_1 PnP substitution protocol

At 81e426f the 4.12 capture saves corr_xyz0_mm and corr_uv0/1 but omits
left_idx_t and left_idx_t1. Duplicate coordinate keys make index lookup
ambiguous on every pair (2264 source rows at 13). The descriptor arrays
and original match indices are absent. Reproduce only the original two
ordered 8-pair windows with capture_frontend's cache, seed and settings.
Record IDs at the production call. Require exact equality to the original
ordered numeric inputs, features, final pose and inlier indices. Historical
index identity inside indistinguishable duplicates cannot be proven.

Use the archive for all fits. Use the existing native left DepthPlanar metres
and sky/saturation masks. Bilinear at measured subpixel source coordinates.
Conservatively require the whole enclosing 2x2 footprint in bounds and valid,
excluding footprints spanning >5% of minimum Z as ambiguous. Report centre
invalid separately. No additional pixel, match, outlier or depth exclusions.
Keep all original rows in order, no deduplication. Full archive replay first,
then matched A stereo XYZ, B same Z on measured ray, C rendered Z on same ray.
Float64 inputs, seed 42 reset per fit, one OpenCV thread, unchanged production
PnP solver. No GT until evaluation. Score all common rows per pose under
each of the three observation geometries. Separate refits withhold source
64-pixel cells (column + 2*row) mod 5 == 0. Purge train rows sharing a
rounded source or target pixel with holdout. Holdout is within-pair and
conditional on previous frontend selection. No use of fitted inliers to
choose these observations.

Use rendered Z bins [0,5), [5,10), [10,20), [20,infinity). Replace B with C
in one bin at a time. Report changes vs B and support. Compute ideal pinhole
unit-weight information at B on all common rows with translation eliminated
by projection, inspect angular singular values and contribution by bin.
Check Jacobian with central differences. This is a conditioning measure,
not a calibrated covariance. No production modifications or parameter search.
