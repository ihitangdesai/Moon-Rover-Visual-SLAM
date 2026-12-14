# KITTI 04 opt-in PnP recovery | independent decision protocol

Frozen before recapture and reference scoring. Base 7d5d8c9. Sequence 04 only, source i means i to i+1. Exclude every Phase 3 source and its two immediate neighbors to avoid shared frames. From the remaining chronological Phase 2 rejected (63) and successful (154) sources, take ranks rint(linspace(0,n-1,k)), separately k=24 and k=12. No replacement or error-based exclusion.

* Historical losses (17 insufficient, two refit, five unknown): 10 23 33 47 53 62 73 83 108 121 128 132 137 143 154 157 162 205 214 220 224 229 232 242
* Historical successes: 0 26 48 81 97 113 146 172 193 221 255 269

Paired observational units are isolated edges, with fresh identity initial state and no concatenation. Shared frozen frontend outputs per edge, seed 42 per edge, NumPy and OpenCV reset for each solver route, one thread, manual triangulation. Match raw hashes and record all count differences. Archived Phase 2 arrays and FLANN state are unavailable, so no claims of identical historical input. Compare both A (off) and B (on) to the original 7d5d8c9 implementation on identical measurements and RNG. Require exact numeric equality of native accepted transforms, selected estimator and native estimator summaries, A must reproduce all original decisions. An originally successful ID that now rejects is reported separately and cannot serve as a preserved native success. No recovery on earlier losses. Freeze all outputs before GT scoring.

Use Phase 3 target 6×4 spatial split (column + 2 row) mod 4 = 0 held out, 4 px border exclusion and no shared identity or <=2 px coordinates in any corresponding eye. Refit direct PnP on training data only. Fixed-order seeds 42,7,123 and two permutations with seeds 7,123. No outcome selection. Evaluate KITTI increment inv(G_i) G_j only offline. Thresholds below are research checks only.

GO requires all of the following:

1. At least 16 of 24 historical losses reproduce as rigid losses, at least 8 of 12 historical successes reproduce as native successes. Otherwise insufficient evidence. At least 80% of reproduced historical failures recovered. Report unconditionally across 24 as well. Also report all nonreproductions and any incident recovery on controls.
2. Exact baseline and native preservation as above. Every accepted recovery passes the production positive-depth, finite proper SE(3), spatial geometry and support checks. No invalid accepted transform.
3. On all accepted recoveries among reproduced historical losses, translation RMSE <=45 mm and SO(3) RMSE <=0.075°. Do not filter the RMSE population by credibility.
4. Every accepted fallback (including on controls) meets the Phase 3 screen: validated support in >=6 cells, all seed and order repeats succeed and differ by <=50 mm and <=0.10°, >=30 held observations, separate training fit succeeds with held median <=2 px and p90 <=8 px. Full translation error <=100 mm and full SO(3) error <=0.18°. Any breach counts as a noncredible recovery. Catastrophic means invalid accepted transform, translation error >0.25 m or rotation error >0.5°. Require zero. No gate relaxation. Report inconclusive for inadequate populations and no-go for failed gates.

No GT, scale fit, retraining, alternate model selection, mapping or trajectory aggregation. This screen permits proposing a separately approved paired sequence comparison only.
