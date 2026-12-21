# Sequence 04 landmark audit

Base 32ded08, frozen WSL inputs, seed, map and solver. Historical records include keypoint coordinates, ordered tracked landmark IDs, keyframe schedules and counts. They omit stereo rows, temporal identities, seed order, per-landmark history and decision paths. One replay of edges 0 through 10 captures these. Require all A/B fields except timings, including all poses, tracked IDs and BA outcomes, plus every archived keypoint array to match before attribution.

Account separately for attempts and unique previous landmarks. Use the production strict two-eye proximity to include changed feature IDs. For projected visibility report positive-depth two-camera image bounds only. Occlusion and physical identity cannot be certified. Follow last observed IDs, keyframe edges and retirements. No reference poses.

One conditional diagnostic if needed for capacity attribution. Only at frame 9, assess slots released by original eviction against original rejected seed rows in order, applying unchanged duplicate and stereo rules. Hold recorded poses and existing map history fixed. Test those extra candidates through frames 10 and 11 on recorded export rows, including conflicts and two-eye projection gates. Report eligibility only, without reoptimization, fabricated observations or accepting any graph. Do not change a production policy.
