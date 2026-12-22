"""Streaming stereo VO that measures each frame against a keyframe. See KEYFRAME_VO_PLAN.md.

Differences from StreamingStereoVO: the motion source is the last keyframe instead of the previous frame, stereo pairs
off the common image row are left out, PnP is refined on all four images, and SIFT positions are corrected.
"""
import time

import cv2 as cv
import numpy as np

from visual_slam.geometry import convert_increment
from visual_slam.stereo_motion import refine
from visual_slam.streaming import FastStereoVO, PoseEstimate


class PreciseStereoVO(FastStereoVO):
    """FastStereoVO with a row check before PnP and four-image refinement after it."""

    def __init__(self, left, right, row_limit=1.5, precise_sift=True, **kwargs):
        super().__init__(left, right, **kwargs)
        K, C = self.camera_matrix, np.asarray(self.right_camera.C, float)/1000
        same = all(np.allclose(getattr(self.left_camera, k), getattr(self.right_camera, k)) for k in 'AHV')
        if (not same or not np.allclose(self.left_camera.optical_pose(), np.eye(4)) or abs(K[0, 1]) > 1e-9
                or not np.isclose(K[0, 0], K[1, 1]) or C[0] <= 0 or np.abs(C[1:]).max() > 1e-9):
            raise ValueError('Refinement needs a rectified pair, square pixels and the left camera at the origin')
        self.camera = float(K[0, 0]), (float(K[0, 2]), float(K[1, 2])), float(C[0])
        self.row_limit = row_limit
        self.right_pixels = None
        if precise_sift:
            # OpenCV's default places features .25 px off, and up to .5 px off in the tilted views. This removes it.
            old = self.asift.detector
            self.asift.detector = cv.SIFT_create(
                nfeatures=old.getNFeatures(), nOctaveLayers=old.getNOctaveLayers(), contrastThreshold=old.getContrastThreshold(),
                edgeThreshold=old.getEdgeThreshold(), sigma=old.getSigma(), enable_precise_upscale=True)

    def process_frame_pair(self, *images, measurements=None, **kwargs):
        if measurements is None:
            raise ValueError('Precomputed measurements are required')
        (_, (rt, _), _, (rn, _)), _, (a, b), _ = measurements
        # One right pixel per left keypoint, the last one, as in the 3D lookup of the estimator.
        self.right_pixels = [{i: keys[j].pt for i, j in pairs} for keys, (_, pairs) in ((rt, a), (rn, b))]
        return super().process_frame_pair(*images, measurements=measurements, **kwargs)

    def estimate_pose_change_pnp(self, points, info, left_kp_t1, *, audit=None):
        source, target = self.right_pixels
        obs = np.array([(*q['kp_t_pt'], *source[q['left_idx_t']], *q['kp_t1_pt'], *target[q['left_idx_t1']])
                        for q in info], float).reshape(-1, 8)
        good = np.flatnonzero((np.abs(obs[:, 1]-obs[:, 3]) <= self.row_limit)
                              & (np.abs(obs[:, 5]-obs[:, 7]) <= self.row_limit))
        t, R, summary = super().estimate_pose_change_pnp(
            [points[i] for i in good], [info[i] for i in good], left_kp_t1, audit=audit)
        if summary['status'] != 'success':
            return t, R, summary
        kept = good[summary['inlier_indices']]
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, t
        T, converged = refine(obs[kept, :4], obs[kept, 4:], T, *self.camera)
        if converged and self._valid_motion(T[:3, 3], T[:3, :3]):
            t, R = T[:3, 3], T[:3, :3]
        else:
            converged = False
        return t, R, dict(summary, inlier_indices=kept.tolist(), refined=converged)


class KeyframeStereoVO:
    """push() one frame, get one final pose or an explicit loss. Same contract as StreamingStereoVO."""

    def __init__(self, left, right, workers=8, seed=42, every=5, pnp_recovery=True, **kwargs):
        self.core = PreciseStereoVO(left, right, workers=workers, seed=seed, pnp_recovery=pnp_recovery, **kwargs)
        self.seed, self.every = seed, every
        self.key = self.previous = None
        self.segment, self.broken, self.count = 0, False, -1

    def close(self):
        self.core.close()

    def _motion(self, source, now, temporal):
        """Motion from source to now, or None with a reason. Always the refined PnP result."""
        core = self.core
        r = core.process_frame_pair(
            *source['images'], *now['images'],
            frame_info=dict(frame_t_number=source['id'], frame_t1_number=now['id'],
                            frame_t_timestamp_ns=source['time'], frame_t1_timestamp_ns=now['time']),
            measurements=(source['features']+now['features'], (source['matches'], now['matches']),
                          (source['points'], now['points']), temporal))
        del core.trajectory[:-1], core.pose_records[:-1]
        core.frame_results.clear()
        if not r['success']:
            return None, None, r.get('error') or r['status']
        pnp = r['pose_comparison']['pnp']
        if pnp['summary'].get('status') != 'success':
            return None, None, 'No valid PnP motion'
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = pnp['rotation'], pnp['translation']
        return convert_increment(T, core.T_output_F), dict(pnp['summary'], recovered=bool(r['recovery']['accepted'])), None

    def push(self, frame_id, timestamp_ns, left, right):
        last, key, core = self.previous, self.key, self.core
        if last is not None and (timestamp_ns <= last['time'] or frame_id <= last['id']):
            raise ValueError('Frames must arrive in increasing id and timestamp order')
        if left.dtype != np.uint8 or left.shape != right.shape or (
                last is not None and left.shape != last['images'][0].shape):
            raise ValueError('Expected equally sized 8-bit rectified images')
        start = time.perf_counter()
        stages = {}
        features = core.extract_pair([left, right])
        stages['features'] = time.perf_counter()-start
        mark = time.perf_counter()
        temporal = core.tasks.submit(core.temporal, key['features'][0], features[0], self.seed) if key else None
        matches, points = core.tasks.submit(core.stereo, features, self.seed).result()
        now = dict(id=frame_id, time=timestamp_ns, images=(left, right), features=features,
                   matches=matches, points=points, pose=np.eye(4))
        self.count += 1
        if key is None:
            self.key = self.previous = now
            return PoseEstimate(frame_id, timestamp_ns, 'INITIAL', np.eye(4), segment_id=self.segment,
                                latency_s=time.perf_counter()-start, stages=stages)
        temporal = temporal.result()
        stages['matching'] = time.perf_counter()-mark
        mark = time.perf_counter()
        T, support, reason = self._motion(key, now, temporal)
        if T is None and last is not key:
            key = last
            T, support, reason = self._motion(key, now, core.temporal(key['features'][0], features[0], self.seed))
        stages['motion'] = time.perf_counter()-mark
        self.previous = now
        if T is None:
            # The new frame starts a segment with no claimed relation to the old one.
            self.key = now
            self.broken = True
            return PoseEstimate(frame_id, timestamp_ns, 'LOST', reason=reason,
                                latency_s=time.perf_counter()-start, stages=stages)
        if self.broken:
            self.segment, self.broken = self.segment+1, False
        now['pose'] = key['pose'] @ T
        source = key['id']
        # A fixed schedule: parts that start on it, or resume on it, equal one continuous run even after a failure.
        self.key = now if self.count % self.every == 0 else key
        return PoseEstimate(
            frame_id, timestamp_ns, 'TRACKING', now['pose'].copy(), np.linalg.inv(last['pose']) @ now['pose'], self.segment,
            'PnP+RANSAC, refined' if support['refined'] else 'PnP+RANSAC', support['recovered'],
            support['num_inliers'], support['inlier_ratio'], support['reprojection_error'],
            latency_s=time.perf_counter()-start, stages=stages, source_id=source)
