"""Streaming stereo VO that measures each frame against a keyframe. See KEYFRAME_VO_PLAN.md.

Differences from StreamingStereoVO: the motion source is the last keyframe instead of the previous frame, stereo pairs
off the common image row are left out, PnP is refined on all four images, and SIFT positions are corrected.
With window=5, each keyframe is also matched to the two before the last one, and the last five keyframes and all their
points are refined together (LOCAL_MAP_PLAN.md, method W). With relief as well, the window is refined with patches of
ground and far landmarks instead (relief.py, DRIFT_PLAN.md), and ASIFT only gives the first motion. With loops, old
places are recognised and the path is corrected (LOOP_CLOSURE_PLAN.md). The corrected poses are given besides the
plain ones, never instead of them.
"""
from contextlib import contextmanager
import time

import cv2 as cv
import numpy as np

from visual_slam.drive_closer import DriveCloser
from visual_slam.geometry import convert_increment
from visual_slam.key_photos import ENOUGH, SURE, Follower
from visual_slam.loop_closer import FURTHEST, LoopCloser
from visual_slam.relief import ReliefWindow, prepare
from visual_slam.stereo_motion import refine
from visual_slam.streaming import FastStereoVO, PoseEstimate
from visual_slam.window import join_tracks, link_information, solve_window

LIMIT = 'correspondence_spatial_threshold_mm'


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
        self.right_pixels = self.used = None
        self.side_match = False  # True during extra matches, which a viewer should not show as the frame's own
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
        self.used = None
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
        self.used = obs[kept]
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

    def __init__(self, left, right, workers=8, seed=42, every=5, pnp_recovery=True, window=0, reach=3, relief=False, loops=None, whole=None,
                 choose=False, **kwargs):
        """relief: refine the window with patches of ground. The image centre must then be right to a small fraction of a pixel.
        choose: the rule of key_photos.py picks the keyframes. The photos between are followed with patches, without ASIFT.
        loops: arguments of LoopCloser (drift, start, folder), or None for no loop closure.
        whole: arguments of DriveCloser (start, folder), or None. The whole drive is then weighed at once by finish(), with its own loops.
        """
        self.core = PreciseStereoVO(left, right, workers=workers, seed=seed, pnp_recovery=pnp_recovery, **kwargs)
        if window and (window < 2 or not 1 <= reach < window):
            raise ValueError('window must hold at least two keyframes, and reach must be shorter')
        if loops and not window:
            raise ValueError('Loop closure needs the local map, so a window')
        if relief and not window:
            raise ValueError('Relief patches need the local map, so a window')
        if whole and (loops or not relief):
            raise ValueError('The whole drive needs relief patches, and finds its loops itself')
        if choose and (every != 1 or not relief):
            raise ValueError('The rule for keyframes needs relief patches, and every=1')
        self.seed, self.every, self.window, self.reach = seed, every, window, reach
        self.relief = ReliefWindow(self.core.camera, seed, window) if relief else None
        self.frames, self.matches = [], []  # the window: keyframes, and (older id, newer id, pixels) between them
        self.window_kept = 0  # windows that did not converge and kept the plain motion
        self.key = self.previous = None
        self.segment, self.broken, self.count = 0, False, -1
        self.loops = LoopCloser(self, **loops) if loops else None
        self.whole = DriveCloser(self, **whole) if whole else None
        self.choose, self.follower, self.step = choose, None, np.eye(4)  # the follower of the last keyframe, and the last motion between two photos
        self.known = None  # what it says about a photo that becomes the next keyframe, if ASIFT finds no motion there
        if choose:  # keyframes may then lie further apart than usual. A car's points were limited to 2 m, which leaves almost none
            self.core.adaptive_params.params[LIMIT] = FURTHEST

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
        return T, dict(pnp['summary'], recovered=bool(r['recovery']['accepted'])), None

    @contextmanager
    def side_matches(self, limit):
        """For matches besides the frame's own: another limit on movement (mm), and a viewer does not show them."""
        params, old = self.core.adaptive_params.params, self.core.adaptive_params.params[LIMIT]
        params[LIMIT], self.core.side_match = limit, True
        try:
            yield
        finally:
            params[LIMIT], self.core.side_match = old, False

    def _refine_window(self, key, now, T, pixels):
        """Add keyframe now, measured from key by T, and refine the window. Only now's new pose is reported."""
        core = self.core
        if not self.frames or self.frames[-1] is not key:  # first keyframe, or a fallback broke the schedule
            self.frames, self.matches = [key], []
        now['camera'] = key['camera'] @ T
        self.matches.append((key['id'], now['id'], pixels))
        limit = core.adaptive_params.params[LIMIT]
        for back in range(2, min(self.reach, len(self.frames))+1):
            source = self.frames[-back]
            with self.side_matches(limit*back):  # the rover itself moves further over a longer gap
                M, support, _ = self._motion(source, now, core.temporal(source['features'][0], now['features'][0], self.seed))
                used = core.used
                if (M is not None and support['refined'] and len(used) >= 30
                        and link_information(used, M, *core.camera) is not None):
                    self.matches.append((source['id'], now['id'], used))
        self.frames = (self.frames+[now])[-self.window:]
        at = {f['id']: k for k, f in enumerate(self.frames)}
        self.matches = [m for m in self.matches if m[0] in at]
        ordered = sorted(((at[i], at[j], o) for i, j, o in self.matches), key=lambda m: (m[1], m[0]))
        cameras, _, ok = solve_window([f['camera'] for f in self.frames], *join_tracks(ordered), *core.camera)
        if ok:
            for f, C in zip(self.frames, cameras):
                f['camera'] = C
                f['pose'] = convert_increment(C, core.T_output_F)
        self.window_kept += not ok
        return ok

    def _start_relief(self, now, view):
        """now is the first keyframe of a segment."""
        self.relief = ReliefWindow(self.core.camera, self.seed, self.window)
        self.relief.add(view)
        self.frames = [now]

    def _refine_relief(self, key, now, T, pixels, view):
        """As _refine_window, with patches of ground and far landmarks."""
        last = self.frames[-1]
        if key is not last:  # a fallback: the motion and its pixels belong to an ordinary frame after the last keyframe
            T, pixels = np.linalg.inv(last['camera']) @ key['camera'] @ T, pixels[:0]
        self.relief.add(view, T, pixels)
        self.frames = (self.frames+[now])[-self.window:]
        for f, C in zip(self.frames, self.relief.poses[-len(self.frames):]):
            f['camera'] = C.copy()
            f['pose'] = convert_increment(C, self.core.T_output_F)
        self.window_kept += not self.relief.notes[-1][1]

    def state(self):
        """What a later run needs to continue exactly from the newest keyframe, besides that window's photos."""
        if not self.window or self.broken or not self.frames or self.frames[-1] is not self.previous:
            raise ValueError('Only a keyframe can be continued from')
        return dict(ids=[f['id'] for f in self.frames], cameras=np.array([f['camera'] for f in self.frames]),
                    segment=self.segment, kept=self.window_kept, matches=list(self.matches),
                    loops=self.loops.state() if self.loops else None, relief=self.relief.state() if self.relief else None,
                    whole=self.whole.state() if self.whole else None, step=self.step)

    def restore(self, state, photos):
        """photos: (id, timestamp, left, right) of every keyframe in state, in order."""
        if self.count != -1 or [p[0] for p in photos] != list(state['ids']):
            raise ValueError('Restore needs a new instance and the same keyframes')
        if bool(self.loops) != bool(state.get('loops')):
            raise ValueError('Loop closure must be on in both runs, or in neither')
        if bool(self.relief) != bool(state.get('relief')):
            raise ValueError('Relief patches must be on in both runs, or in neither')
        if bool(self.whole) != bool(state.get('whole')):
            raise ValueError('The whole drive must be kept in both runs, or in neither')
        self.frames = []
        for (i, stamp, left, right), camera in zip(photos, state['cameras']):
            f = self._measure(i, stamp, left, right, self.core.extract_pair([left, right]))
            f.update(camera=np.array(camera), pose=convert_increment(camera, self.core.T_output_F))
            self.frames.append(f)
        self.matches, self.segment, self.window_kept = list(state['matches']), int(state['segment']), int(state['kept'])
        self.key = self.previous = self.frames[-1]
        self.count = 0
        if self.loops:
            self.loops.restore(state['loops'])
        if self.relief:
            self.relief.restore(state['relief'], prepare(*photos[-1][2:]))
        if self.whole:
            self.whole.restore(state['whole'])
        self.step = np.array(state.get('step', np.eye(4)))

    def _measure(self, frame_id, timestamp_ns, left, right, features):
        matches, points = self.core.tasks.submit(self.core.stereo, features, self.seed).result()
        return dict(id=frame_id, time=timestamp_ns, images=(left, right), features=features, matches=matches,
                    points=points, pose=np.eye(4), camera=np.eye(4))

    def _corrected(self, now):
        closer = self.loops or self.whole
        return closer.corrected(now['camera']) if closer else None

    def finish(self, photos=None, say=None):
        """With whole: the drive has ended. Returns the best path of all frames, {frame id: camera pose in the world of whole's start}. More accurate, but
        slower, if it can have the photos again. photos: function that gives the pair of a frame id. See DriveCloser."""
        return self.whole.finish(photos, say)

    def _follow(self, frame_id, timestamp_ns, left, right, start):
        """The estimate for a photo that still shows enough ground of the last keyframe, or None if it must become the next one."""
        key = self.key
        self.follower = self.follower or Follower(self.core.camera, self.relief.view, key['images'][0], self.step)
        T, share = self.follower.look(left, right)
        self.step = self.follower.step
        if share < ENOUGH:
            self.known = (T, share, round(share*self.follower.good.sum())) if share >= SURE else None
            return None
        now = dict(id=frame_id, time=timestamp_ns, images=(left, right), features=None, matches=None, points=None,
                   pose=key['pose'] @ convert_increment(T, self.core.T_output_F), camera=key['camera'] @ T)
        self.previous, reported = now, self.previous['pose']
        if self.broken:
            self.segment, self.broken = self.segment+1, False
        if self.whole:
            self.whole.frame(frame_id, T)
        return PoseEstimate(
            frame_id, timestamp_ns, 'TRACKING', now['pose'].copy(), np.linalg.inv(reported) @ now['pose'], self.segment, 'Ground patches',
            inliers=round(share*self.follower.good.sum()), inlier_ratio=share, latency_s=time.perf_counter()-start,
            stages=dict(patches=time.perf_counter()-start), source_id=key['id'], corrected=self._corrected(now))

    def push(self, frame_id, timestamp_ns, left, right):
        last, key, core = self.previous, self.key, self.core
        if last is not None and (timestamp_ns <= last['time'] or frame_id <= last['id']):
            raise ValueError('Frames must arrive in increasing id and timestamp order')
        if left.dtype != np.uint8 or left.shape != right.shape or (
                last is not None and left.shape != last['images'][0].shape):
            raise ValueError('Expected equally sized 8-bit rectified images')
        start, self.known = time.perf_counter(), None
        if self.choose and key is not None:
            followed = self._follow(frame_id, timestamp_ns, left, right, start)
            if followed:
                return followed
            self.follower = None
        stages = {}
        due = (self.count+1) % self.every == 0
        view = core.tasks.submit(prepare, left, right) if self.relief and due else None  # while ASIFT works
        features = core.extract_pair([left, right])
        stages['features'] = time.perf_counter()-start
        mark = time.perf_counter()
        temporal = core.tasks.submit(core.temporal, key['features'][0], features[0], self.seed) if key else None
        now = self._measure(frame_id, timestamp_ns, left, right, features)
        self.count += 1
        if key is None:
            self.key = self.previous = now
            if self.relief:
                self._start_relief(now, view.result())
            if self.loops:
                self.loops.add([], now)
            if self.whole:
                self.whole.add(now)
            return PoseEstimate(frame_id, timestamp_ns, 'INITIAL', np.eye(4), segment_id=self.segment,
                                latency_s=time.perf_counter()-start, stages=stages, corrected=self._corrected(now))
        temporal = temporal.result()
        stages['matching'] = time.perf_counter()-mark
        mark = time.perf_counter()
        T, support, reason = self._motion(key, now, temporal)
        used, method = core.used, 'PnP+RANSAC'
        if T is None and self.known is not None:  # the patches of the last keyframe were followed all the way
            (T, share, count), used, method = self.known, np.zeros((0, 8)), 'Ground patches at a keyframe'
            support = dict(refined=True, recovered=False, num_inliers=count, inlier_ratio=share, reprojection_error=None)
        elif T is None and last is not key:
            if last['features'] is None:  # only followed so far
                known = last['pose'], last['camera']
                last.update(self._measure(last['id'], last['time'], *last['images'], core.extract_pair(list(last['images']))))
                last['pose'], last['camera'] = known
            key = last
            T, support, reason = self._motion(key, now, core.temporal(key['features'][0], features[0], self.seed))
            used = core.used
        stages['motion'] = time.perf_counter()-mark
        self.previous, reported = now, last['pose']
        if T is None:
            # The new frame starts a segment with no claimed relation to the old one.
            self.key = now
            self.broken = True
            self.frames, self.matches = [], []
            if self.whole:
                self.whole.close()
            if self.relief:
                self._start_relief(now, view.result() if view else prepare(left, right))
            if self.loops:
                self.loops.active = False
            return PoseEstimate(frame_id, timestamp_ns, 'LOST', reason=reason,
                                latency_s=time.perf_counter()-start, stages=stages)
        if self.broken:
            self.segment, self.broken = self.segment+1, False
        now['pose'] = key['pose'] @ convert_increment(T, core.T_output_F)
        now['camera'] = key['camera'] @ T
        source = key['id']
        if self.window and self.count % self.every == 0:
            mark = time.perf_counter()
            if self.relief:
                self._refine_relief(key, now, T, used, view.result())
            else:
                self._refine_window(key, now, T, used)
                reported = last['pose']  # may have moved just now if every photo is a keyframe
            stages['window'] = time.perf_counter()-mark
            if self.loops:
                mark = time.perf_counter()
                self.loops.add(self.frames, now)
                stages['loops'] = time.perf_counter()-mark
            if self.whole:
                mark = time.perf_counter()
                self.whole.add(now, used if len(self.frames) > 1 and self.frames[-2] is key else used[:0])
                stages['loops'] = time.perf_counter()-mark
        elif self.whole:
            self.whole.frame(frame_id, T if key is self.key else np.linalg.inv(self.key['camera']) @ now['camera'])
        # A fixed schedule: parts that start on it, or resume on it, equal one continuous run even after a failure.
        self.key = now if self.count % self.every == 0 else key
        return PoseEstimate(
            frame_id, timestamp_ns, 'TRACKING', now['pose'].copy(), np.linalg.inv(reported) @ now['pose'], self.segment,
            f'{method}, refined' if support['refined'] else method, support['recovered'],
            support['num_inliers'], support['inlier_ratio'], support['reprojection_error'],
            latency_s=time.perf_counter()-start, stages=stages, source_id=source, corrected=self._corrected(now))
