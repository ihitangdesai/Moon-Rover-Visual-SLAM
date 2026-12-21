"""
MAIN SLAM SYSTEM WITH PNP POSE ESTIMATION - ImprovedVisualSLAM class.
"""

import numpy as np
import cv2 as cv
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import time
from typing import Tuple, List, Dict, Optional

from visual_slam.data_structures import CAHVCamera
from visual_slam.geometry import rigid_transform, convert_increment
from visual_slam.config import DatasetAdaptiveParameters
from visual_slam.triangulation import RobustTriangulator
from visual_slam.correspondence_validation import Enhanced3DCorrespondenceFinder
from visual_slam.temporal_matching import SmartTemporalMatcher
from visual_slam.feature_extraction import OptimizedASIFTMatcher
from visual_slam.visualisation import SLAMVisualizationSystem


class ImprovedVisualSLAM:
    """Improved Visual SLAM System with working parameters and PnP comparison"""

    def __init__(self, left_cahv: Dict, right_cahv: Dict, show_lines: bool = False,
                 output_dir=None, initial_pose: np.ndarray = None,
                 triangulation_backend="manual", T_body_left=None, extrinsic_provenance=None,
                 export_mapping_data=False, pnp_recovery=False):
        """Initialize improved Visual SLAM system."""

        self.left_camera = CAHVCamera(
            C=left_cahv['C'], A=left_cahv['A'],
            H=left_cahv['H'], V=left_cahv['V']
        )
        self.right_camera = CAHVCamera(
            C=right_cahv['C'], A=right_cahv['A'],
            H=right_cahv['H'], V=right_cahv['V']
        )

        self.adaptive_params = DatasetAdaptiveParameters(left_cahv, right_cahv)

        self.triangulator = RobustTriangulator(self.left_camera, self.right_camera, self.adaptive_params, backend=triangulation_backend)
        self.pnp_recovery = pnp_recovery
        self.correspondence_finder = Enhanced3DCorrespondenceFinder(self.adaptive_params,
            retain_rejected=pnp_recovery,
            rigid_estimator=lambda a, b: self.estimate_pose_change_robust(
                a, b, rng=np.random.default_rng(42)))
        self.temporal_matcher = SmartTemporalMatcher(self.adaptive_params)
        self.asift = OptimizedASIFTMatcher(self.adaptive_params)

        # Custom visualization system
        self.visualization_system = SLAMVisualizationSystem(show_lines, output_dir=output_dir)

        self.show_lines = show_lines

        # F is the CAHV rig reference. Default output tracks the left optical
        # centre in its initial optical frame. No guessed body axes or lever arm.
        self.T_F_left = self.left_camera.optical_pose()
        self.T_body_left = None if T_body_left is None else rigid_transform(T_body_left)
        self.T_output_F = (np.eye(4) if T_body_left is None else self.T_body_left) @ np.linalg.inv(self.T_F_left)
        self.pose_frame = 'left_optical_camera' if T_body_left is None else 'body'
        self.extrinsic_provenance = extrinsic_provenance
        self.export_mapping_data = export_mapping_data
        self.current_pose = np.eye(4) if initial_pose is None else rigid_transform(initial_pose)
        self.trajectory = [self.current_pose.copy()]
        self.frame_results = []

        # Camera intrinsics for PnP
        self.camera_matrix = self.left_camera.intrinsics_from_cahv()
        self.dist_coeffs = np.zeros((4, 1))  # Assuming no distortion

        print("Working Visual SLAM Initialized")
        print(f"   Working parameters: Ready")
        print(f"   Enhanced 3D correspondence: Ready")
        print(f"   Smart temporal matching: Ready")
        print(f"   Robust triangulation: Ready")
        print(f"   Custom visualization: Ready")
        print(f"   PnP pose estimation: Ready")
        print(f"   Show connection lines: {show_lines}")
        print(f"   Initial pose (meters): [{self.current_pose[0,3]:.3f}, {self.current_pose[1,3]:.3f}, {self.current_pose[2,3]:.3f}]")

    def extract_features(self, image: np.ndarray) -> Tuple[List, np.ndarray]:
        """Extract optimized ASIFT features."""
        if len(image.shape) == 3:
            gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        else:
            gray = image

        keypoints, descriptors = self.asift.affine_detect(gray)
        return keypoints, descriptors

    def match_stereo_features(self, left_kp: List, left_desc: np.ndarray,
                             right_kp: List, right_desc: np.ndarray) -> List[Tuple[int, int]]:
        """Match stereo features with proper epipolar constraint."""
        matches = self.asift.match_features(left_desc, right_desc)

        print(f"     Raw stereo matches: {len(matches)}")

        epipolar_threshold = self.adaptive_params.get_param('stereo_epipolar_threshold')
        good_matches = []
        epipolar_violations = 0

        for match in matches:
            left_pt = left_kp[match.queryIdx].pt
            right_pt = right_kp[match.trainIdx].pt

            y_diff = abs(left_pt[1] - right_pt[1])
            x_diff = left_pt[0] - right_pt[0]  # Should be positive for proper stereo

            if y_diff < epipolar_threshold and x_diff > 0:
                good_matches.append((match.queryIdx, match.trainIdx))
            else:
                epipolar_violations += 1

        print(f"     Epipolar violations: {epipolar_violations}")
        print(f"     Good stereo matches: {len(good_matches)}")

        return good_matches

    def triangulate_stereo_points(self, left_kp: List, right_kp: List,
                                 matches: List[Tuple[int, int]]) -> Tuple[List[np.ndarray], List[Tuple[int, int]]]:
        """Triangulate 3D points using robust triangulation."""
        if not matches:
            return [], []

        left_points = np.array([left_kp[left_idx].pt for left_idx, right_idx in matches])
        right_points = np.array([right_kp[right_idx].pt for left_idx, right_idx in matches])

        points_3d, valid_indices, errors = self.triangulator.triangulate_multiple_points(
            left_points, right_points
        )

        valid_matches = [matches[i] for i in valid_indices]

        print(f"     Robust triangulation: {len(valid_indices)}/{len(matches)} successful")
        if len(errors) > 0:
            print(f"     Average reprojection error: {np.mean(errors):.2f} pixels")

        return points_3d, valid_matches

    @staticmethod
    def _pose_failure(status, method, reason=""):
        # NaNs are deliberately not an identity-motion fallback.
        return np.full(3, np.nan), np.full((3, 3), np.nan), {
            'status': status, 'method': method, 'reason': reason,
            'num_inliers': 0, 'inlier_ratio': 0., 'mean_error': None,
            'motion_state': 'unavailable'}

    @staticmethod
    def _valid_geometry(points):
        # Planar, non-collinear points are valid for rigid 3D registration.
        singular = np.linalg.svd(points - points.mean(axis=0), compute_uv=False)
        return len(singular) >= 2 and singular[0] > 0 and singular[1] > singular[0] * 1e-8

    @staticmethod
    def _valid_motion(t, R):
        return (np.shape(t) == (3,) and np.shape(R) == (3, 3)
                and np.isfinite(t).all() and np.isfinite(R).all()
                and np.allclose(R.T @ R, np.eye(3), atol=1e-7, rtol=0)
                and abs(np.linalg.det(R) - 1.) < 1e-7)

    def _required_support(self, n):
        minimum = self.adaptive_params.get_param('pose_min_inliers')
        ratio = self.adaptive_params.get_param('pose_min_inlier_ratio')
        minimum = 4 if minimum is None else int(minimum)
        ratio = .5 if ratio is None else float(ratio)
        if minimum < 4 or not 0 < ratio <= 1:
            raise ValueError('Invalid pose consensus policy')
        return max(minimum, int(np.ceil(ratio * n)))

    @staticmethod
    def _motion_state(t, R):
        # Numerical identity only, NOT a statistically verified stationarity detector.
        return 'stationary' if (np.linalg.norm(t) <= 1e-6 and
            np.linalg.norm(R - np.eye(3)) <= 1e-6) else 'moving'

    def estimate_pose_change_robust(self, points_3d_t, points_3d_t1, rng=None):
        """Return F_(t+1) <- F_t, in metres; caller retains its inversion."""
        method = 'kabsch_ransac'
        fail = lambda status, reason='': self._pose_failure(status, method, reason)
        try:
            src = np.asarray(points_3d_t, dtype=float) / 1000.
            dst = np.asarray(points_3d_t1, dtype=float) / 1000.
            if src.size == 0 or dst.size == 0:
                return fail('insufficient_correspondences')
            if src.ndim != 2 or src.shape[1] != 3 or dst.shape != src.shape:
                return fail('invalid_input', 'Expected equally sized Nx3 point arrays')
            if not np.isfinite(src).all() or not np.isfinite(dst).all():
                return fail('invalid_input', 'Nonfinite points')
            required = self._required_support(len(src))
            if len(src) < required:
                return fail('insufficient_correspondences')
            if not self._valid_geometry(src) or not self._valid_geometry(dst):
                return fail('degenerate_geometry')
            threshold = float(self.adaptive_params.get_param('ransac_threshold_mm')) / 1000.
            iterations = int(self.adaptive_params.get_param('ransac_iterations'))
            if not np.isfinite(threshold) or threshold <= 0 or iterations <= 0:
                return fail('invalid_input', 'Invalid RANSAC configuration')
            best_mask, best_count = self._search_consensus(
                src, dst, threshold, iterations, np.random if rng is None else rng)
            if best_mask is None or best_count < required:
                return fail('rejected_estimate', 'Insufficient consensus support')
            # Refit until the accepted support is stable. Never report stale counts.
            for _ in range(20):
                if not self._valid_geometry(src[best_mask]) or not self._valid_geometry(dst[best_mask]):
                    return fail('degenerate_geometry', 'Consensus geometry is unobservable')
                T = self._estimate_transformation_kabsch(src[best_mask], dst[best_mask])
                errors = np.linalg.norm(src @ T[:3, :3].T + T[:3, 3] - dst, axis=1)
                mask = errors < threshold
                if int(mask.sum()) < required:
                    return fail('rejected_estimate', 'Refit lost consensus')
                if np.array_equal(mask, best_mask):
                    break
                best_mask = mask
            else:
                return fail('rejected_estimate', 'Consensus refit did not stabilize')
            t, R = T[:3, 3], T[:3, :3]
            if not self._valid_motion(t, R):
                return fail('numerical_failure', 'Invalid rigid transform')
            return t, R, {'status': 'success', 'method': method,
                'motion_state': self._motion_state(t, R),
                'num_inliers': int(mask.sum()), 'inlier_ratio': float(mask.mean()),
                'mean_error': float(errors[mask].mean()),
                'rmse': float(np.sqrt(np.mean(errors[mask]**2))),
                'residual_units': 'metres', 'inlier_indices': np.flatnonzero(mask).tolist()}
        except np.linalg.LinAlgError as exc:
            return fail('numerical_failure', str(exc))
        except (ValueError, TypeError, OverflowError) as exc:
            return fail('invalid_input', str(exc))

    def _search_consensus(self, src, dst, threshold, iterations, rng):
        """Best minimal-sample support: most inliers, then lowest mean squared error."""
        best_mask, best_count, best_error = None, 0, np.inf
        for _ in range(iterations):
            idx = rng.choice(len(src), 3, replace=False)
            if not self._valid_geometry(src[idx]) or not self._valid_geometry(dst[idx]):
                continue
            T = self._estimate_transformation_kabsch(src[idx], dst[idx])
            errors = np.linalg.norm(src @ T[:3, :3].T + T[:3, 3] - dst, axis=1)
            mask = errors < threshold
            count = int(mask.sum())
            error = float(np.mean(errors[mask]**2)) if count else np.inf
            if count > best_count or (count == best_count and error < best_error):
                best_mask, best_count, best_error = mask, count, error
        return best_mask, best_count

    def estimate_pose_change_pnp(self, points_3d_t, correspondence_info, left_kp_t1, *, audit=None):
        """Return ^F_previous T_F_next in metres, inverse of raw Kabsch."""
        method = 'pnp_ransac'
        fail = lambda status, reason='': self._pose_failure(status, method, reason)
        try:
            obj = np.asarray(points_3d_t, dtype=float) / 1000.
            image = np.asarray([x['kp_t1_pt'] for x in correspondence_info], dtype=float)
            if obj.size == 0 or len(obj) < 4:
                return fail('insufficient_correspondences')
            if obj.shape != (len(image), 3) or image.shape != (len(obj), 2):
                return fail('invalid_input', 'Unpaired 3D/pixel coordinates')
            if not np.isfinite(obj).all() or not np.isfinite(image).all():
                return fail('invalid_input', 'Nonfinite correspondences')
            if not self._valid_geometry(obj):
                return fail('degenerate_geometry')
            required = self._required_support(len(obj))
            K = self.camera_matrix.copy()
            image_solver = image.copy()
            image_solver[:,0] -= K[0,1]/K[1,1]*(image[:,1]-K[1,2])
            K[0,1] = 0.
            ok, rv, tv, inliers = cv.solvePnPRansac(obj.reshape(-1, 1, 3),
                image_solver.reshape(-1, 1, 2), K, self.dist_coeffs,
                iterationsCount=1000, reprojectionError=8., confidence=.99)
            if audit is not None:
                audit['ransac_support'] = 0 if inliers is None else len(np.unique(inliers))
            if not ok or inliers is None or len(np.unique(inliers)) < required:
                return fail('rejected_estimate', 'PnP has insufficient consensus')
            if rv is None or tv is None or not np.isfinite(rv).all() or not np.isfinite(tv).all():
                return fail('numerical_failure')
            R, _ = cv.Rodrigues(rv)
            t = np.asarray(tv).reshape(3)
            if not self._valid_motion(t, R):
                return fail('numerical_failure')
            projected, _ = cv.projectPoints(obj, rv, tv, K, self.dist_coeffs)
            projected = projected.reshape(-1,2)
            projected[:,0] += self.camera_matrix[0,1]/K[1,1]*(projected[:,1]-K[1,2])
            errors = np.linalg.norm(image - projected, axis=1)
            depth = (obj @ R.T + t)[:, 2]
            mask = np.isfinite(errors) & (errors < 8.) & (depth > 0)
            if audit is not None:
                audit['validated_support'] = int(mask.sum())
            if int(mask.sum()) < required:
                return fail('rejected_estimate', 'Reprojection/cheirality support insufficient')
            if not self._valid_geometry(obj[mask]):
                return fail('degenerate_geometry')
            # P = ^Cnext T_Fprev. P^-1 alone includes the camera extrinsic.
            # Delta_F = P^-1 (^F T_C)^-1; this matches inverse raw Kabsch.
            inverse = np.eye(4)
            inverse[:3,:3], inverse[:3,3] = R.T, -R.T @ t
            E = self.left_camera.optical_pose()
            delta = inverse @ np.linalg.inv(E)
            rel_R, rel_t = delta[:3,:3], delta[:3,3]
            mean = float(errors[mask].mean())
            return rel_t, rel_R, {'status': 'success', 'method': method,
                'motion_state': self._motion_state(rel_t, rel_R),
                'num_inliers': int(mask.sum()), 'inlier_ratio': float(mask.mean()),
                'mean_error': mean, 'reprojection_error': mean,
                'residual_units': 'pixels', 'inlier_indices': np.flatnonzero(mask).tolist()}
        except np.linalg.LinAlgError as exc:
            return fail('numerical_failure', str(exc))
        except cv.error as exc:
            return fail('numerical_failure', str(exc))
        except (ValueError, TypeError, KeyError) as exc:
            return fail('invalid_input', str(exc))

    def _estimate_transformation_kabsch(self, points_src, points_tgt):
        """Fit dst = R src + t. Invalid input raises; never return fallback identity."""
        src, dst = np.asarray(points_src, dtype=float), np.asarray(points_tgt, dtype=float)
        if (src.ndim != 2 or src.shape[1] != 3 or dst.shape != src.shape
                or len(src) < 3 or not np.isfinite(src).all() or not np.isfinite(dst).all()):
            raise ValueError('Invalid Kabsch points')
        if not self._valid_geometry(src) or not self._valid_geometry(dst):
            raise ValueError('Degenerate Kabsch geometry')
        cs, ct = src.mean(axis=0), dst.mean(axis=0)
        U, _, Vt = np.linalg.svd((src-cs).T @ (dst-ct))
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0:
            Vt[-1] *= -1
            R = Vt.T @ U.T
        t = ct - R @ cs
        if not self._valid_motion(t, R):
            raise np.linalg.LinAlgError('Invalid Kabsch output')
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, t
        return T

    def _rotation_matrix_to_euler_angles(self, R: np.ndarray) -> np.ndarray:
        """Convert rotation matrix to Euler angles."""
        try:
            sy = np.sqrt(R[0,0] * R[0,0] + R[1,0] * R[1,0])

            singular = sy < 1e-6

            if not singular:
                x = np.arctan2(R[2,1], R[2,2])
                y = np.arctan2(-R[2,0], sy)
                z = np.arctan2(R[1,0], R[0,0])
            else:
                x = np.arctan2(-R[1,2], R[1,1])
                y = np.arctan2(-R[2,0], sy)
                z = 0

            return np.array([x, y, z])
        except Exception as e:
            return np.zeros(3)

    def process_frame_pair(self, left_t, right_t, left_t1, right_t1, frame_info=None,
                           measurements=None):
        """Record every attempt. After loss, start an independent local segment.

        trajectory remains the connected initial prefix for legacy consumers.
        pose_records is authoritative for ALL segments; each pose maps the
        declared pose_frame into that segment's own reference frame.
        No transform between disconnected segments is estimated or implied.

        measurements optionally supplies (features, stereo, points, temporal)
        already computed for these images, so a stream can reuse the previous
        frame. Match images are then not written.
        """
        info = dict(frame_info or {})
        finder = self.correspondence_finder
        if isinstance(finder, Enhanced3DCorrespondenceFinder):
            finder.reset_gate()
        self._recovery = dict(enabled=getattr(self, 'pnp_recovery', False), attempted=False,
                              accepted=False, ransac_support=None, validated_support=None,
                              rejection=None)
        attempt = len(getattr(self, 'frame_results', []))
        source = info.get('frame_t_number', attempt)
        target = info.get('frame_t1_number', attempt+1)
        ts0, ts1 = info.get('frame_t_timestamp_ns'), info.get('frame_t1_timestamp_ns')
        identity_source = 'image_id' if 'frame_t_number' in info else 'inferred_call_index'
        if not hasattr(self, 'pose_records'):
            self.segment_id = 0
            self._last_accepted_frame = source
            self._tracking_lost = False
            self.pose_records = [{'frame_id': source, 'timestamp_ns': ts0,
                'segment_id': 0, 'pose': self.current_pose.copy(), 'status': 'initial',
                'identity_source': identity_source}]
        old_pose, old_length = self.current_pose.copy(), len(self.trajectory)
        disconnected = self._tracking_lost or source != self._last_accepted_frame
        if disconnected:
            self.current_pose = np.eye(4)
        try:
            result = self._process_frame_pair_impl(
                left_t, right_t, left_t1, right_t1, info, measurements)
        except Exception as exc:
            result = {'success': False, 'status': 'numerical_failure', 'error': str(exc)}
        if result.get('success', False):
            if disconnected:
                self.segment_id += 1
                self.pose_records.append({'frame_id': source, 'timestamp_ns': ts0,
                    'segment_id': self.segment_id, 'pose': np.eye(4),
                    'status': 'segment_anchor', 'identity_source': identity_source})
            self.pose_records.append({'frame_id': target, 'timestamp_ns': ts1,
                'segment_id': self.segment_id, 'pose': self.current_pose.copy(),
                'status': 'estimated', 'identity_source': identity_source})
            self._last_accepted_frame = target
            self._tracking_lost = False
            if self.segment_id > 0:
                del self.trajectory[old_length:]
            result.update(status='success', current_pose=self.current_pose.copy(),
                segment_id=self.segment_id, connected_to_initial=self.segment_id == 0,
                current_pose_id=target, trajectory=self.trajectory.copy(),
                all_poses={r['frame_id']: r['pose'].copy() for r in self.pose_records
                           if r['segment_id'] == self.segment_id})
        else:
            self.current_pose = old_pose
            del self.trajectory[old_length:]
            self._tracking_lost = True
            result.update(success=False, connected_to_initial=False,
                          segment_id=None, current_pose=None)
        result['frame_info'] = info
        result['source_frame_id'], result['target_frame_id'] = source, target
        result['source_timestamp_ns'], result['target_timestamp_ns'] = ts0, ts1
        rigid = getattr(finder, 'last_rigid_summary', None) or {}
        self._recovery.update(rigid_status=rigid.get('status', 'not_run'),
            rigid_reason=rigid.get('reason'), pre_gate_count=getattr(finder, 'pre_gate_count', 0),
            accepted=self._recovery['attempted'] and result['success'],
            parameters=dict(getattr(self.adaptive_params, 'params', {})),
            direction='T_output_prev_output_next', pose_frame=self.pose_frame)
        if self._recovery['attempted'] and not result['success'] and not self._recovery['rejection']:
            self._recovery['rejection'] = result.get('error', result['status'])
        result['recovery'] = self._recovery
        # Avoid retaining full images in the persistent attempt log.
        self.frame_results.append({k: result.get(k) for k in (
            'success', 'status', 'source_frame_id', 'target_frame_id',
            'source_timestamp_ns', 'target_timestamp_ns', 'segment_id', 'connected_to_initial',
            'recovery', 'chosen_method', 'transformation_matrix')})
        return result

    def _process_frame_pair_impl(self, left_t: np.ndarray, right_t: np.ndarray,
                          left_t1: np.ndarray, right_t1: np.ndarray,
                          frame_info: Dict = None, measurements=None) -> Dict:
        """Process frame pair with working parameters and PnP comparison."""
        frame_desc = f"frames {frame_info.get('frame_t_number', '?')} -> {frame_info.get('frame_t1_number', '?')}" if frame_info else "frame pair"
        print(f"Processing {frame_desc} with Working Visual SLAM...")
        start_time = time.time()

        try:
            if measurements is not None:
                features, stereo, points, temporal_matches = measurements
                (left_kp_t, left_desc_t), (right_kp_t, right_desc_t) = features[:2]
                (left_kp_t1, left_desc_t1), (right_kp_t1, right_desc_t1) = features[2:]
                stereo_matches_t, stereo_matches_t1 = stereo
                (points_3d_t, valid_matches_t), (points_3d_t1, valid_matches_t1) = points
            else:
                print("1. Extracting ASIFT features...")
                left_kp_t, left_desc_t = self.extract_features(left_t)
                right_kp_t, right_desc_t = self.extract_features(right_t)
                left_kp_t1, left_desc_t1 = self.extract_features(left_t1)
                right_kp_t1, right_desc_t1 = self.extract_features(right_t1)

                print(f"   Features: L_t={len(left_kp_t)}, R_t={len(right_kp_t)}, L_t1={len(left_kp_t1)}, R_t1={len(right_kp_t1)}")

                print("2. Matching stereo features...")
                stereo_matches_t = self.match_stereo_features(left_kp_t, left_desc_t, right_kp_t, right_desc_t)
                stereo_matches_t1 = self.match_stereo_features(left_kp_t1, left_desc_t1, right_kp_t1, right_desc_t1)

                # Save stereo matches visualization
                if frame_info:
                    self.visualization_system.save_stereo_matches(
                        left_t, right_t, left_kp_t, right_kp_t, stereo_matches_t,
                        frame_info.get('frame_t_number', 0)
                    )
                    self.visualization_system.save_stereo_matches(
                        left_t1, right_t1, left_kp_t1, right_kp_t1, stereo_matches_t1,
                        frame_info.get('frame_t1_number', 1)
                    )

                print("3. Robust triangulation...")
                points_3d_t, valid_matches_t = self.triangulate_stereo_points(left_kp_t, right_kp_t, stereo_matches_t)
                points_3d_t1, valid_matches_t1 = self.triangulate_stereo_points(left_kp_t1, right_kp_t1, stereo_matches_t1)

                print("4. Smart temporal matching...")
                temporal_matches = self.temporal_matcher.match_temporal_features_smart(
                    left_kp_t, left_desc_t, left_kp_t1, left_desc_t1
                )

                # Save temporal matches visualization
                if frame_info:
                    self.visualization_system.save_temporal_matches(
                        left_t, left_t1, left_kp_t, left_kp_t1, temporal_matches,
                        frame_info.get('frame_t_number', 0),
                        frame_info.get('frame_t1_number', 1)
                    )

            print("5. 3D correspondence finding...")
            recovery = None
            try:
                correspondence_result = self.correspondence_finder.find_3d_correspondences(
                    temporal_matches, left_kp_t, left_desc_t, left_kp_t1, left_desc_t1,
                    points_3d_t, valid_matches_t, points_3d_t1, valid_matches_t1
                )

                if correspondence_result is None or len(correspondence_result) != 3:
                    corresponding_3d_t, corresponding_3d_t1, correspondence_info = [], [], []
                else:
                    corresponding_3d_t, corresponding_3d_t1, correspondence_info = correspondence_result
                    if self._recovery['enabled'] and not len(corresponding_3d_t):
                        recovery = self.correspondence_finder.rejected_population

            except Exception as e:
                corresponding_3d_t, corresponding_3d_t1, correspondence_info = [], [], []

            if recovery is not None:
                self._recovery['attempted'] = True
                corresponding_3d_t, correspondence_info = recovery

            if len(corresponding_3d_t) >= 3:
                print("6. Pose estimation comparison...")

                # Method 1: Kabsch + RANSAC
                try:
                    if recovery is None:
                        translation_kabsch, rotation_kabsch, pose_summary_kabsch = self.estimate_pose_change_robust(
                            corresponding_3d_t, corresponding_3d_t1
                        )
                    else:
                        translation_kabsch, rotation_kabsch, pose_summary_kabsch = self._pose_failure(
                            'not_run', 'kabsch_ransac', 'Rigid gate rejected')
                except Exception as e:
                    translation_kabsch, rotation_kabsch = np.zeros(3), np.eye(3)
                    pose_summary_kabsch = {'status': f'kabsch_error: {str(e)}'}

                # Method 2: PnP
                try:
                    translation_pnp, rotation_pnp, pose_summary_pnp = self.estimate_pose_change_pnp(
                        corresponding_3d_t, correspondence_info, left_kp_t1,
                        **({'audit': self._recovery} if recovery is not None else {})
                    )
                except Exception as e:
                    translation_pnp, rotation_pnp = np.zeros(3), np.eye(3)
                    pose_summary_pnp = {'status': f'pnp_error: {str(e)}'}

                # Print comparison
                print("   POSE ESTIMATION COMPARISON:")
                print(f"   Kabsch+RANSAC:")
                print(f"      Translation: [{translation_kabsch[0]:.4f}, {translation_kabsch[1]:.4f}, {translation_kabsch[2]:.4f}] m")
                print(f"      Translation magnitude: {np.linalg.norm(translation_kabsch):.4f} m")
                print(f"      Rotation angle: {np.arccos(np.clip((np.trace(rotation_kabsch) - 1) / 2, -1, 1)) * 180 / np.pi:.2f} ")
                print(f"      Status: {pose_summary_kabsch.get('status', 'unknown')}")
                print(f"      Inliers: {pose_summary_kabsch.get('num_inliers', 0)}")

                print(f"   PnP+RANSAC:")
                print(f"      Translation: [{translation_pnp[0]:.4f}, {translation_pnp[1]:.4f}, {translation_pnp[2]:.4f}] m")
                print(f"      Translation magnitude: {np.linalg.norm(translation_pnp):.4f} m")
                print(f"      Rotation angle: {np.arccos(np.clip((np.trace(rotation_pnp) - 1) / 2, -1, 1)) * 180 / np.pi:.2f} ")
                print(f"      Status: {pose_summary_pnp.get('status', 'unknown')}")
                print(f"      Inliers: {pose_summary_pnp.get('num_inliers', 0)}")

                valid_kabsch = (pose_summary_kabsch.get('status') == 'success' and
                    self._valid_motion(translation_kabsch, rotation_kabsch))
                valid_pnp = (pose_summary_pnp.get('status') == 'success' and
                    self._valid_motion(translation_pnp, rotation_pnp))
                if not (valid_kabsch or valid_pnp):
                    if recovery is not None:
                        self._recovery['rejection'] = (pose_summary_pnp.get('reason') or
                            ('invalid transform' if pose_summary_pnp.get('status')=='success'
                             else pose_summary_pnp.get('status')))
                        return dict(success=False, frame_info=frame_info, status='insufficient_correspondences',
                                    error='Insufficient 3D correspondences: 0 < 3', num_3d_correspondences=0)
                    return {'success': False, 'frame_info': frame_info,
                        'status': 'rejected_estimate', 'error': 'No valid pose estimate',
                        'pose_comparison': {'kabsch': {'summary': pose_summary_kabsch},
                                            'pnp': {'summary': pose_summary_pnp}}}
                use_pnp = valid_pnp and (not valid_kabsch or
                    pose_summary_pnp.get('num_inliers', 0) >
                    pose_summary_kabsch.get('num_inliers', 0) * 0.8)

                if use_pnp:
                    print("   ? Using PnP result (better inlier count)")
                    translation, rotation, pose_summary = translation_pnp, rotation_pnp, pose_summary_pnp
                    chosen_method = "PnP+RANSAC" if recovery is None else "PnP+RANSAC (rigid rejection recovery)"
                else:
                    print("   ? Using Kabsch result (more reliable)")
                    translation, rotation, pose_summary = translation_kabsch, rotation_kabsch, pose_summary_kabsch
                    chosen_method = "Kabsch+RANSAC"

                delta_rig = np.eye(4)
                delta_rig[:3,:3], delta_rig[:3,3] = rotation, translation
                if chosen_method == "Kabsch+RANSAC":
                    delta_rig = np.linalg.inv(delta_rig)
                transform = convert_increment(delta_rig,self.T_output_F)

                self.current_pose = self.current_pose @ transform
                self.trajectory.append(self.current_pose.copy())

                # Public motion diagnostics describe the increment actually
                # integrated. Raw estimator transforms remain in pose_comparison.
                translation, rotation = transform[:3,3], transform[:3,:3]
                translation_norm = float(np.linalg.norm(translation))
                rotation_angle = float(np.arccos(np.clip((np.trace(rotation) - 1) / 2, -1, 1)) * 180 / np.pi)

                try:
                    rotation_vector, _ = cv.Rodrigues(rotation.astype(np.float64))
                    rotation_vector = rotation_vector.flatten()
                    euler_angles = self._rotation_matrix_to_euler_angles(rotation)
                except:
                    rotation_vector = np.zeros(3)
                    euler_angles = np.zeros(3)

                processing_time = time.time() - start_time

                results = {
                    'success': True,
                    'frame_info': frame_info,
                    'chosen_method': chosen_method,
                    'pose_comparison': {
                        'kabsch': {
                            'translation': translation_kabsch,
                            'rotation': rotation_kabsch,
                            'summary': pose_summary_kabsch
                        },
                        'pnp': {
                            'translation': translation_pnp,
                            'rotation': rotation_pnp,
                            'summary': pose_summary_pnp
                        }
                    },
                    'translation': translation,
                    'translation_components_m': {
                        'x': float(translation[0]),
                        'y': float(translation[1]),
                        'z': float(translation[2])
                    },
                    'rotation': rotation,
                    'rotation_vector': rotation_vector,
                    'rotation_vector_deg': rotation_vector * 180 / np.pi,
                    'euler_angles_deg': {
                        'roll': float(euler_angles[0] * 180 / np.pi),
                        'pitch': float(euler_angles[1] * 180 / np.pi),
                        'yaw': float(euler_angles[2] * 180 / np.pi)
                    },
                    'transformation_matrix': transform,
                    'pose_frame': self.pose_frame,
                    'motion_convention': 'T_output_prev_output_next',
                    'current_pose': self.current_pose,
                    'translation_magnitude_m': translation_norm,
                    'rotation_angle_deg': rotation_angle,
                    'num_3d_correspondences': len(corresponding_3d_t),
                    'pose_estimation_summary': pose_summary,
                    'processing_time': processing_time,
                    'num_features': len(left_kp_t1),
                    'points_3d': points_3d_t1,
                    'left_keypoints': left_kp_t1,
                    'right_keypoints': right_kp_t1,
                    'left_image': left_t1,
                    'right_image': right_t1,
                    'trajectory': self.trajectory.copy(),
                    'all_poses': {i: pose for i, pose in enumerate(self.trajectory)},
                    'current_pose_id': len(self.trajectory) - 1,
                    'edges': [],
                    'statistics': {
                        'num_features': len(left_kp_t1),
                        'num_3d_correspondences': len(corresponding_3d_t),
                        'translation_magnitude_m': translation_norm,
                        'rotation_angle_deg': rotation_angle
                    }
                }

                if getattr(self, 'export_mapping_data', False):
                    try:
                        from visual_slam.local_mapping import export_stereo_tracks, recovered_tracks
                        stereo = (valid_matches_t, valid_matches_t1, left_kp_t, right_kp_t,
                                  left_kp_t1, right_kp_t1)
                        inliers = pose_summary.get('inlier_indices', [])
                        if recovery is None:
                            results['mapping_tracks'] = export_stereo_tracks(
                                self, corresponding_3d_t, corresponding_3d_t1,
                                correspondence_info, inliers, *stereo)
                        else:
                            results['mapping_tracks'] = recovered_tracks(
                                self, corresponding_3d_t, correspondence_info, inliers,
                                points_3d_t, points_3d_t1, *stereo)
                            if not results['mapping_tracks']:
                                results['mapping_error'] = 'No validated recovery stereo tracks'
                    except Exception as exc:
                        # Optional observation transport cannot turn a valid VO
                        # estimate into a tracking failure. Mapping sees no data.
                        results['mapping_tracks'] = []
                        results['mapping_error'] = f'{type(exc).__name__}: {exc}'

                print(f"Pose estimation successful using {chosen_method}!")
                print(f"   Translation magnitude: {translation_norm:.3f} m")
                print(f"   Rotation angle: {rotation_angle:.2f} degrees")
                print(f"   3D correspondences: {len(corresponding_3d_t)}")
                print(f"   Current position (m): [{self.current_pose[0,3]:.3f}, {self.current_pose[1,3]:.3f}, {self.current_pose[2,3]:.3f}]")
                print(f"   Processing time: {processing_time:.2f} seconds")

            else:
                results = {
                    'success': False,
                    'frame_info': frame_info,
                    'status': 'insufficient_correspondences',
                    'error': f'Insufficient 3D correspondences: {len(corresponding_3d_t)} < 3',
                    'num_3d_correspondences': len(corresponding_3d_t)
                }
                print(f"Pose estimation failed: {results['error']}")

            return results

        except Exception as e:
            print(f"   Unexpected error: {e}")
            return {
                'success': False,
                'frame_info': frame_info,
                'status': 'numerical_failure',
                'error': f'Unexpected error: {str(e)}'
            }

    def get_trajectory_summary(self) -> Dict:
        """Get comprehensive trajectory summary."""
        try:
            if len(self.trajectory) < 1:
                return {
                    'error': 'No trajectory data available',
                    'num_poses': 0,
                    'total_distance_m': 0.0
                }

            trajectory = np.array([pose[:3, 3] for pose in self.trajectory])

            if len(trajectory) < 2:
                return {
                    'num_poses': len(self.trajectory),
                    'total_distance_m': 0.0,
                    'start_position': trajectory[0] if len(trajectory) > 0 else np.zeros(3),
                    'end_position': trajectory[-1] if len(trajectory) > 0 else np.zeros(3),
                    'trajectory_points': trajectory
                }

            try:
                distances = np.linalg.norm(np.diff(trajectory, axis=0), axis=1)
                total_distance = float(np.sum(distances))
            except Exception as e:
                total_distance = 0.0

            displacement = trajectory[-1] - trajectory[0]
            displacement_magnitude = float(np.linalg.norm(displacement))

            summary = {
                'num_poses': len(self.trajectory),
                'distance_scope': 'connected_initial_prefix',
                'whole_run_complete': not any(not r['success'] for r in self.frame_results),
                'total_distance_m': total_distance,
                'start_position': trajectory[0],
                'end_position': trajectory[-1],
                'displacement': displacement,
                'displacement_magnitude_m': displacement_magnitude,
                'trajectory_points': trajectory
            }

            return summary

        except Exception as e:
            return {
                'error': f'Trajectory summary failed: {str(e)}',
                'num_poses': len(self.trajectory) if hasattr(self, 'trajectory') else 0,
                'total_distance_m': 0.0
            }

    def create_interactive_3d_trajectory_plot(self, show_plot: bool = True, figsize: Tuple[int, int] = (12, 9)) -> Optional[plt.Figure]:
        """Create interactive 3D trajectory plot using matplotlib."""
        print("Creating interactive 3D trajectory plot...")

        if len(self.trajectory) == 0:
            print("No trajectory data available for 3D visualization")
            return None

        if len(self.trajectory) < 2:
            print(f"Insufficient trajectory data: {len(self.trajectory)} poses (need at least 2)")
            return None

        # Positions are already in meters
        positions = np.array([pose[:3, 3] for pose in self.trajectory])

        print(f"Position range:")
        print(f"   X: [{positions[:, 0].min():.3f}, {positions[:, 0].max():.3f}] meters")
        print(f"   Y: [{positions[:, 1].min():.3f}, {positions[:, 1].max():.3f}] meters")
        print(f"   Z: [{positions[:, 2].min():.3f}, {positions[:, 2].max():.3f}] meters")

        # Create figure with interactive 3D subplot
        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111, projection='3d')

        # Plot trajectory line
        ax.plot(positions[:, 0], positions[:, 1], positions[:, 2],
               'b-', linewidth=2, alpha=0.8, label=f'{self.pose_frame} path')

        # Plot poses as points with different colors for start/end
        colors = ['green'] + ['blue'] * (len(positions) - 2) + ['red'] if len(positions) > 1 else ['green']
        sizes = [100] + [30] * (len(positions) - 2) + [100] if len(positions) > 1 else [100]

        for i, (pos, color, size) in enumerate(zip(positions, colors, sizes)):
            if i == 0:
                ax.scatter(pos[0], pos[1], pos[2], c=color, s=size, marker='^',
                          label='Start', edgecolors='black', linewidth=1, alpha=0.9)
            elif i == len(positions) - 1:
                ax.scatter(pos[0], pos[1], pos[2], c=color, s=size, marker='v',
                          label='End', edgecolors='black', linewidth=1, alpha=0.9)
            else:
                ax.scatter(pos[0], pos[1], pos[2], c=color, s=size, alpha=0.6)

        # Add loop closure points if any
        if hasattr(self.visualization_system, 'loop_closure_points') and self.visualization_system.loop_closure_points:
            lc_positions = np.array([lc['position'] for lc in self.visualization_system.loop_closure_points])
            ax.scatter(lc_positions[:, 0], lc_positions[:, 1], lc_positions[:, 2],
                      c='orange', s=150, marker='*', label='Loop Closures',
                      edgecolors='black', linewidth=1, alpha=0.9)

        # Calculate trajectory statistics
        if len(positions) > 1:
            distances = np.linalg.norm(np.diff(positions, axis=0), axis=1)
            total_distance = np.sum(distances)
            max_distance_step = np.max(distances)
            avg_distance_step = np.mean(distances)
        else:
            total_distance = 0
            max_distance_step = 0
            avg_distance_step = 0

        # Set labels and title
        ax.set_xlabel('X Position (m)')
        ax.set_ylabel('Y Position (m)')
        ax.set_zlabel('Z Position (m)')
        ax.set_title(f'VO: {self.pose_frame}, initial segment reference axes\n'
                    f'Connected initial segment distance: {total_distance:.2f}m | '
                    f'Poses: {len(positions)} | '
                    f'Max Step: {max_distance_step:.3f}m')

        # Add legend and grid
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)

        # Set equal aspect ratio if possible
        try:
            max_range = np.array([positions[:, 0].max()-positions[:, 0].min(),
                                positions[:, 1].max()-positions[:, 1].min(),
                                positions[:, 2].max()-positions[:, 2].min()]).max() / 2.0
            mid_x = (positions[:, 0].max()+positions[:, 0].min()) * 0.5
            mid_y = (positions[:, 1].max()+positions[:, 1].min()) * 0.5
            mid_z = (positions[:, 2].max()+positions[:, 2].min()) * 0.5
            ax.set_xlim(mid_x - max_range, mid_x + max_range)
            ax.set_ylim(mid_y - max_range, mid_y + max_range)
            ax.set_zlim(mid_z - max_range, mid_z + max_range)
        except:
            pass

        # Add instructions for interaction
        fig.text(0.02, 0.02, "Interactive controls available - move the plot!\n"
                            "Mouse: Left=Rotate, Right=Zoom, Middle=Pan",
                fontsize=9, alpha=0.7)

        # Show plot with interactive controls
        if show_plot:
            print("Attempting to display interactive 3D plot...")
            print("   Mouse controls:")
            print("   Left click + drag: Rotate view")
            print("   Right click + drag: Zoom in/out")
            print("   Middle click + drag: Pan view")

            try:
                plt.ion()  # Turn on interactive mode
                plt.show()
                print("Interactive plot displayed - check for new window!")

                # Keep the plot alive
                input("Press Enter after viewing the 3D plot to continue...")

            except Exception as e:
                print(f"Failed to display interactive plot: {e}")

        return fig
