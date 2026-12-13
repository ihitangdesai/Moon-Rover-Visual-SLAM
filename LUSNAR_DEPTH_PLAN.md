# Moon_1 depth validation protocol

Freeze 7a60deb and the archived OpenCV 4.12 controls. No new detection or VO.
Only sorted image indices 13–21 and 797–805. Use each source stereo reconstruction
once per pair, no repeated target clouds. Preserve all 16 temporal attempts.
Check hashes, integer filenames, closest unique GT labels and published sky RGB
(34,201,248), local palette index 4. Mask sky, nonfinite, nonpositive and
65504 or greater (half-float saturation convention, an operational exclusion).
Sample nearest pixel, no extrapolation, image origin top left. Do not silently
discard discontinuities, distant points or large errors. Depth bins in metres
[0,5), [5,10), [10,20), [20,infinity), image thirds in each axis.

Before interpreting depth, compare native left axial metres against range,
vertical flip and right-indexed alternatives via stereo disparity and a direct
left-to-right image warp on common valid pixels at stride 4. Include zero shift.
Require native axial model to beat alternatives in pooled median absolute
disparity residual in both intervals and improve mean absolute photometric
error vs zero and range. This establishes practical consistency, not render time.

Use saved stage-2 left temporal matches before rigid filtering, collapse repeated
rounded pixel associations one-to-one in original order. Backproject PFM depths
on subpixel bearings. Fit next-to-current rigid motion with 10 Cauchy IRLS
reweights of proper weighted SVD, scale median residual norm (floor 1e-9 m).
Require six points and noncollinear support. Repeat on separate checkerboard
halves of 64 px source cells for sensitivity. Compare on common successful
pairs. This shares image measurements and frontend selection with VO. No GT
pose, depth estimates from stereo or VO transforms enter the rigid fit.
Use historical OpenCV 5 closure only as separate evidence.

## Follow-up after the first gate

The moving median right-index result 0.314280 px narrowly beat left 0.315178 px.
Retain this failed gate. Test side separately without matching, comparing
absolute photometric warp errors on the same valid PFM grid at stride 4.
The left hypothesis compares L(x) to R(x-d). The right hypothesis compares
R(x) to L(x+d). Require lower left error in both intervals on identical
interior coordinates. Also report the highest quartile of absolute horizontal
PFM disparity gradients, where side is more identifiable. This follow-up
is exploratory. Treat derived results as conditional on left registration.
