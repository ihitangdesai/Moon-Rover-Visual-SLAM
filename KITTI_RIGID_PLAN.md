# KITTI 04 rigid gate study | frozen before recapture and GT scoring

Pair IDs are source indices. Only the next frame is the target. From Phase 2 attempt stages, not GT scores:

* First four unknown failures 3,4,6,7.
* Five chronological positions (rounded equally spaced ranks including endpoints) per reason. Initial 58,124,152,211,251. Refit 69,134,216,237,245.
* Adjacent accepted 2,5,57,59 around first early and initial failures. Remaining three smallest accepted rigid fractions 60,150,37 and three largest 182,187,183.

No stored pre-gate arrays. Chronological recapture, seed 42 once, one OpenCV thread, restart seed 42 at 57 as in Phase 2. Reuse features on shared images. Compare hashes, four feature counts, stereo, temporal, descriptor and post-consensus populations. FLANN state after omitted frames is unknown. Even identical counts do not prove identical arrays. Never relabel a historical failure as a rescue unless the same recaptured population fails the frozen gate. Report both populations.

Use manual stereo. Keep production XYZ in mm and recorded target left pixels. Save indices and both eyes. Run the frozen prefilter and instrumented Kabsch replay. Primary 42 and robustness seeds 7 and 123, 1000 draws, 500 mm, 50%, no outcome selection. Compare full frozen gate then production PnP (A) with production PnP on the pre-gate population (B). All candidates in source camera from target camera convention. Report full and separate split fits. Same B population for each seed. Add fixed random input permutations for B at 7 and 123 because OpenCV native solver sampling may ignore external seed. No ensemble or model selection.

Withhold target-left cells (column + 2 row) mod 4 = 0 in a 6 by 4 equal image grid. Exclude a 4 px boundary margin around withheld cells from training and exclude shared feature IDs or coordinates within 2 px of held observations in any corresponding eye. Split before rigid and PnP fits. Evaluate both training-only fits against identical withheld points. This tests conditional prediction after shared stereo and temporal preprocessing, not independent image acquisition.

Report depth bands [0,10), [10,20), [20,40), [40,60), [60,inf) m by source Z. Compare axial and transverse components under KITTI motion offline. Sensitivity from 0.1 px differential disparity per eye pair, not a measured noise model. Fixed 6 by 4 grid. Never fit on GT.

Conservative diagnostic credibility screen, fixed before candidate errors. Full B must pass production checks with proper motion, positive validated inliers in at least 6 grid cells, both order perturbations successful and within 0.05 m and 0.10 degrees of B. Separate B train fit must pass, at least 30 held points, median held error <=2 px and p90 <=8 px (production RANSAC scale). Full B KITTI error <=0.10 m and <=0.18 degrees (rounded Phase 2 successful-edge maxima). Report continuous metrics and failures irrespective of this descriptive screen. No deployment claim. Freeze all fits on disk before scoring.
