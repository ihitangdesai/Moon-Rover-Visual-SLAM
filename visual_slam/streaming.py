"""Causal stereo VO: push one stereo frame, get one pose estimate or an explicit loss.

FastStereoVO runs the ImprovedVisualSLAM estimator with parallel or batched
versions of its slow steps. Thresholds, selection rules and gates are inherited.
StreamingStereoVO adds the frame-by-frame interface and bounded state.

Call cv2.setNumThreads(1) in the host process: parallelism lives in the pool here.
See REALTIME_M1_PLAN.md for the equivalence protocol.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import time
from typing import Optional

import cv2 as cv
import numpy as np

from visual_slam.slam_core import ImprovedVisualSLAM
from visual_slam.temporal_matching import SmartTemporalMatcher


def ratio_matches(query, train, ratio, pool, workers, seed=None):
    """FLANN 2-NN ratio test. One index, query rows searched in parallel.

    Index construction draws from OpenCV's thread-local RNG. With seed=None the
    caller's RNG state continues, as in the original sequential code.
    """
    if query.size == 0 or train.size == 0:
        return []
    if seed is not None:
        cv.setRNGSeed(seed)
    matcher = cv.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=50))
    matcher.add([train.astype(np.float32)])
    matcher.train()
    query = query.astype(np.float32)
    step = -(-len(query)//workers)
    starts = range(0, len(query), step)
    chunks = pool.map(lambda a: matcher.knnMatch(query[a:a+step], k=2), starts)
    good = []
    for start, chunk in zip(starts, chunks):
        for pair in chunk:
            if len(pair) == 2 and pair[0].distance < ratio*pair[1].distance:
                m = pair[0]
                good.append(cv.DMatch(m.queryIdx+start, m.trainIdx, m.distance))
    return good


class _ParallelTemporalMatcher(SmartTemporalMatcher):
    """Same matching and epipolar validation, with the parallel search."""

    def __init__(self, params, search):
        super().__init__(params)
        self.search = search
        self.seed = None

    def _initial_temporal_matching(self, left_desc_t, left_desc_t1):
        return self.search(left_desc_t, left_desc_t1, self.seed)


class FastStereoVO(ImprovedVisualSLAM):
    def __init__(self, left, right, workers=8, seed=42, **kwargs):
        super().__init__(left, right, **kwargs)
        self.workers, self.seed = workers, seed
        # Outer tasks wait on inner ones, so they need separate pools.
        self.pool = ThreadPoolExecutor(workers, 'vo-work')
        self.tasks = ThreadPoolExecutor(2, 'vo-task')
        self.temporal_matcher = _ParallelTemporalMatcher(self.adaptive_params, self._search)
        self.asift.match_features = self._search

    def close(self):
        self.tasks.shutdown()
        self.pool.shutdown()

    def _search(self, a, b, seed=None):
        ratio = self.adaptive_params.get_param('asift_ratio_threshold')
        return ratio_matches(a, b, ratio, self.pool, self.workers, seed)

    def _view(self, job):
        image, tilt, phi = job
        if tilt is None:
            view, mask, back = image, np.ones(image.shape[:2], np.uint8), np.eye(2, 3)
        else:
            view, mask, back = self.asift._affine_skew(tilt, phi, image)
        keys, desc = self.asift.detector.detectAndCompute(view, mask)
        if desc is None:
            return [], None
        pts = cv.KeyPoint_convert(keys).astype(float) @ back[:, :2].T + back[:, 2]
        return [cv.KeyPoint(x, y, k.size, k.angle, k.response, k.octave, k.class_id)
                for (x, y), k in zip(pts.tolist(), keys)], desc

    def extract_pair(self, images):
        """ASIFT for several images at once. Same views, same order per image."""
        grays = [cv.cvtColor(im, cv.COLOR_BGR2GRAY) if im.ndim == 3 else im for im in images]
        tilts = self.adaptive_params.get_param('asift_max_tilts')
        turns = max(self.adaptive_params.get_param('asift_rotations_per_tilt'), 1)
        views = [(None, None)]+[(t, p) for t in np.sqrt(2)**np.arange(1, tilts)
                                for p in np.arange(0, 180, 180./turns)]
        done = list(self.pool.map(self._view, [(g, *v) for g in grays for v in views]))
        result = []
        for i in range(len(grays)):
            part = [r for r in done[i*len(views):(i+1)*len(views)] if r[1] is not None]
            result.append(([k for keys, _ in part for k in keys],
                           np.vstack([d for _, d in part]) if part else np.array([])))
        return result

    def extract_features(self, image):
        return self.extract_pair([image])[0]

    def triangulate_stereo_points(self, left_kp, right_kp, matches):
        """Vectorized ray midpoint with the original validity checks."""
        if not matches or self.triangulator.backend != 'manual':
            return super().triangulate_stereo_points(left_kp, right_kp, matches)
        pixels = [np.array([kp[m[i]].pt for m in matches], float)
                  for i, kp in enumerate((left_kp, right_kp))]
        points, valid = self._triangulate(*pixels)
        keep = np.flatnonzero(valid)
        return list(points[keep]), [matches[i] for i in keep]

    def _triangulate(self, left, right):
        p = self.adaptive_params.get_param
        cams = [(np.asarray(c.C, float), np.asarray(c.A, float), np.asarray(c.H, float),
                 np.asarray(c.V, float)) for c in (self.left_camera, self.right_camera)]
        rays = []
        for (C, A, H, V), uv in zip(cams, (left, right)):
            r = np.cross(H-uv[:, :1]*A, V-uv[:, 1:]*A)
            n = np.linalg.norm(r, axis=1, keepdims=True)
            r = np.where(n < 1e-10, A/np.linalg.norm(A), r/np.maximum(n, 1e-10))
            rays.append(np.where((r @ A)[:, None] < 0, -r, r))
        with np.errstate(all='ignore'):
            w = cams[0][0]-cams[1][0]
            a, b, c = ((x*y).sum(1) for x, y in ((rays[0], rays[0]), (rays[0], rays[1]), (rays[1], rays[1])))
            d, e = rays[0] @ w, rays[1] @ w
            denom = a*c-b*b
            t1, t2 = (b*e-c*d)/denom, (a*e-b*d)/denom
            X = (cams[0][0]+t1[:, None]*rays[0]+cams[1][0]+t2[:, None]*rays[1])/2
            valid = (np.abs(denom) >= 1e-10) & (t1 >= 0) & (t2 >= 0) & (np.abs(X) <= 1e6).all(1)
            unit = []
            for (C, A, H, V), uv in zip(cams, (left, right)):
                q = X-C
                scale = q @ A
                depth = scale/np.linalg.norm(A)
                error = np.hypot(uv[:, 0]-q @ H/scale, uv[:, 1]-q @ V/scale)
                valid &= ((depth >= p('triangulation_min_depth_mm'))
                          & (depth <= p('triangulation_max_depth_mm')) & (scale > 1e-6)
                          & (error <= p('triangulation_max_reprojection_error')))
                unit.append(q/np.linalg.norm(q, axis=1, keepdims=True))
            angle = np.degrees(np.arccos(np.clip((unit[0]*unit[1]).sum(1), -1, 1)))
            valid &= angle >= p('triangulation_min_parallax_deg')
        return X, valid

    def estimate_pose_change_robust(self, points_3d_t, points_3d_t1, rng=None):
        # Same stream as the seeded global generator, without touching global state.
        return super().estimate_pose_change_robust(
            points_3d_t, points_3d_t1, np.random.RandomState(self.seed) if rng is None else rng)

    def _search_consensus(self, src, dst, threshold, iterations, rng):
        """All minimal samples in one batch. Same draws, same ranking, first best wins."""
        ids = np.array([rng.choice(len(src), 3, replace=False) for _ in range(iterations)])
        a, b = src[ids], dst[ids]
        ca, cb = a.mean(1, keepdims=True), b.mean(1, keepdims=True)
        usable = np.ones(len(ids), bool)
        for q in (a-ca, b-cb):
            s = np.linalg.svd(q, compute_uv=False)
            usable &= (s[:, 0] > 0) & (s[:, 1] > s[:, 0]*1e-8)
        a, b, ca, cb = a[usable], b[usable], ca[usable], cb[usable]
        if not len(a):
            return None, 0
        U, _, Vt = np.linalg.svd((a-ca).transpose(0, 2, 1) @ (b-cb))
        flip = np.linalg.det(Vt.transpose(0, 2, 1) @ U.transpose(0, 2, 1)) < 0
        Vt[flip, 2] *= -1
        Rt = U @ Vt
        t = cb-ca @ Rt
        square = ((src @ Rt+t-dst)**2).sum(2)
        masks = np.sqrt(square) < threshold
        counts = masks.sum(1)
        if not counts.max():
            return None, 0
        means = np.where(masks, square, 0).sum(1)/np.maximum(counts, 1)
        top = np.flatnonzero(counts == counts.max())
        best = top[np.argmin(means[top])]
        return masks[best], int(counts[best])

    def stereo(self, features, seed=None):
        """Stereo matches and metric points (mm, rig frame) for one frame."""
        if seed is not None:
            cv.setRNGSeed(seed)
        (lk, ld), (rk, rd) = features
        points, matches = self.triangulate_stereo_points(
            lk, rk, self.match_stereo_features(lk, ld, rk, rd))
        # The estimator only uses matches that triangulated.
        return matches, (points, matches)

    def temporal(self, source, target, seed=None):
        self.temporal_matcher.seed = seed
        return self.temporal_matcher.match_temporal_features_smart(*source, *target)


@dataclass
class PoseEstimate:
    """state: INITIAL (reference frame), TRACKING, or LOST (pose is None).

    pose maps the current camera into the first camera of its segment, in metres.
    After LOST, tracking restarts in a NEW segment whose relation to earlier
    segments is unknown. The support fields are raw diagnostics. They are not
    calibrated confidence, and small residuals do not imply small drift.
    """
    frame_id: int
    timestamp_ns: int
    state: str
    pose: Optional[np.ndarray] = None
    increment: Optional[np.ndarray] = None
    segment_id: Optional[int] = None
    method: Optional[str] = None
    recovered: bool = False
    inliers: int = 0
    inlier_ratio: float = 0.
    residual_px: Optional[float] = None
    reason: Optional[str] = None
    latency_s: float = 0.
    stages: dict = field(default_factory=dict)
    source_id: Optional[int] = None  # frame the motion was measured from, when it is a keyframe
    corrected: Optional[np.ndarray] = None  # camera pose after loop closure, in the world of the given start pose


class StreamingStereoVO:
    def __init__(self, left, right, workers=8, seed=42, pnp_recovery=True, **kwargs):
        self.core = FastStereoVO(left, right, workers=workers, seed=seed,
                                 pnp_recovery=pnp_recovery, **kwargs)
        self.seed = seed
        self.previous = None

    def close(self):
        self.core.close()

    def push(self, frame_id, timestamp_ns, left, right):
        """Process the newest frame. Work and retained state are independent of history."""
        if self.previous is not None and (timestamp_ns <= self.previous['time']
                                          or frame_id <= self.previous['id']):
            raise ValueError('Frames must arrive in increasing id and timestamp order')
        if left.dtype != np.uint8 or left.shape != right.shape or (
                self.previous is not None and left.shape != self.previous['images'][0].shape):
            raise ValueError('Expected equally sized 8-bit rectified images')
        start = time.perf_counter()
        core, last = self.core, self.previous
        stages = {}
        features = core.extract_pair([left, right])
        stages['features'] = time.perf_counter()-start
        mark = time.perf_counter()
        temporal = core.tasks.submit(core.temporal, last['features'][0], features[0], self.seed) if last else None
        matches, points = core.tasks.submit(core.stereo, features, self.seed).result()
        now = dict(id=frame_id, time=timestamp_ns, images=(left, right), features=features,
                   matches=matches, points=points)
        if last is None:
            self.previous = now
            return PoseEstimate(frame_id, timestamp_ns, 'INITIAL', np.eye(4), segment_id=0,
                                latency_s=time.perf_counter()-start, stages=stages)
        temporal = temporal.result()
        stages['matching'] = time.perf_counter()-mark
        mark = time.perf_counter()
        r = core.process_frame_pair(
            *last['images'], left, right,
            frame_info=dict(frame_t_number=last['id'], frame_t1_number=frame_id,
                            frame_t_timestamp_ns=last['time'], frame_t1_timestamp_ns=timestamp_ns),
            measurements=(last['features']+features, (last['matches'], matches),
                          (last['points'], points), temporal))
        # Keep only what the next edge needs. Callers own any longer history.
        del core.trajectory[:-1], core.pose_records[:-1]
        core.frame_results.clear()
        self.previous = now
        stages['motion'] = time.perf_counter()-mark
        common = dict(stages=stages, recovered=bool(r['recovery']['accepted']))
        if not r['success']:
            return PoseEstimate(frame_id, timestamp_ns, 'LOST', reason=r.get('error') or r['status'],
                                latency_s=time.perf_counter()-start, **common)
        s = r['pose_estimation_summary']
        return PoseEstimate(
            frame_id, timestamp_ns, 'TRACKING', r['current_pose'].copy(), r['transformation_matrix'].copy(),
            r['segment_id'], r['chosen_method'], inliers=s['num_inliers'], inlier_ratio=s['inlier_ratio'],
            residual_px=s.get('reprojection_error'), latency_s=time.perf_counter()-start, **common)
