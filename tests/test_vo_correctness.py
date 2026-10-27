"""Geometry regression tests: known transforms, no images or GTSAM required."""
import contextlib
import io
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
import cv2 as cv
from scipy.spatial.transform import Rotation
from visual_slam.slam_core import ImprovedVisualSLAM
from visual_slam.data_structures import CAHVCamera


def estimator():
    slam = ImprovedVisualSLAM.__new__(ImprovedVisualSLAM)
    params = dict(ransac_threshold_mm=10., ransac_iterations=200,
                  pose_min_inliers=4, pose_min_inlier_ratio=.5)
    slam.adaptive_params = SimpleNamespace(get_param=params.get)
    slam.camera_matrix = np.array([[610., 0, 512.], [0, 610., 512.], [0, 0, 1.]])
    slam.dist_coeffs = np.zeros(4)
    slam.left_camera = CAHVCamera(np.zeros(3),np.array([0.,0.,1.]),
                                 np.array([610.,0.,512.]),np.array([0.,610.,512.]))
    return slam


class PoseRegression(unittest.TestCase):
    def setUp(self):
        self.slam = estimator()
        self.src = np.random.default_rng(51).normal(size=(100, 3))
        self.src[:, 2] += 8
        np.random.seed(42)
        cv.setRNGSeed(42)

    def test_known_motions(self):
        motions = [(np.eye(3), np.zeros(3))]
        for axis in np.eye(3):
            motions.extend([(np.eye(3), axis * .2),
                            (Rotation.from_rotvec(axis * .2).as_matrix(), np.zeros(3))])
        motions.append((Rotation.from_rotvec([.1, -.2, .3]).as_matrix(), np.array([.3, -.1, .2])))
        for R, t in motions:
            with self.subTest(t=t, R=R):
                target = self.src @ R.T + t
                te, re, summary = self.slam.estimate_pose_change_robust(self.src*1000, target*1000)
                self.assertEqual(summary['status'], 'success')
                np.testing.assert_allclose(te, t, atol=1e-10)
                np.testing.assert_allclose(re, R, atol=1e-10)
                image = (target @ self.slam.camera_matrix.T)
                image = image[:, :2] / image[:, 2:]
                tp, rp, ps = self.slam.estimate_pose_change_pnp(
                    self.src*1000, [{'kp_t1_pt': p} for p in image], [])
                self.assertEqual(ps['status'], 'success')
                np.testing.assert_allclose(rp, R.T, atol=1e-5)
                np.testing.assert_allclose(tp, -R.T @ t, atol=1e-5)

    def test_bad_first_hypothesis_cannot_lock_ransac(self):
        target = self.src + [.2, -.1, .3]
        target[:40] += [10., 0, 0]
        self.slam.adaptive_params.get_param = dict(ransac_threshold_mm=10., ransac_iterations=2,
            pose_min_inliers=4, pose_min_inlier_ratio=.5).get
        with patch('numpy.random.choice', side_effect=[np.arange(3), np.arange(40, 43)]):
            t, R, s = self.slam.estimate_pose_change_robust(self.src*1000, target*1000)
        self.assertEqual(s['status'], 'success')
        np.testing.assert_allclose(t, [.2, -.1, .3], atol=1e-10)
        self.assertEqual(s['num_inliers'], 60)
        self.assertLess(s['mean_error'], 1e-10)

    def test_noise_and_outliers(self):
        rng = np.random.default_rng(4)
        target = self.src + [.2, -.1, .3] + rng.normal(0, .001, self.src.shape)
        target[:35] += rng.normal(0, 5, (35, 3))
        t, R, s = self.slam.estimate_pose_change_robust(self.src*1000, target*1000)
        self.assertEqual(s['status'], 'success')
        self.assertEqual(s['num_inliers'], 65)
        self.assertLess(np.linalg.norm(t-[.2, -.1, .3]), .003)
        residual = np.linalg.norm(self.src @ R.T + t - target, axis=1)
        self.assertAlmostEqual(s['mean_error'], residual[residual < .01].mean())

    def test_degenerate_and_nonfinite_rejected(self):
        for points in (np.zeros((10, 3)), np.arange(10)[:, None]*np.ones((1,3)),
                       np.full((10,3), np.nan), np.full((10,3), np.inf)):
            with self.subTest(points=points):
                _, _, s = self.slam.estimate_pose_change_robust(points, points)
                self.assertNotEqual(s['status'], 'success')

    def test_minimal_sample_is_not_consensus(self):
        _, _, s = self.slam.estimate_pose_change_robust(self.src[:3]*1000, self.src[:3]*1000)
        self.assertNotEqual(s['status'], 'success')

    def test_numerical_failure_not_identity(self):
        with patch('numpy.linalg.svd', side_effect=np.linalg.LinAlgError('injected')):
            _, _, s = self.slam.estimate_pose_change_robust(self.src*1000, self.src*1000)
        self.assertEqual(s['status'], 'numerical_failure')

    def test_pnp_success_without_support_rejected(self):
        with patch('cv2.solvePnPRansac', return_value=(True, np.zeros(3), np.zeros(3), None)):
            _, _, s = self.slam.estimate_pose_change_pnp(self.src*1000,
                        [{'kp_t1_pt': [512., 512.]}]*100, [])
        self.assertNotEqual(s['status'], 'success')

    def test_stationary_is_valid_and_labelled(self):
        t, R, s = self.slam.estimate_pose_change_robust(self.src*1000,self.src*1000)
        self.assertEqual(s['status'],'success')
        self.assertEqual(s['motion_state'],'stationary')
        np.testing.assert_allclose(t,0,atol=1e-12)

    def test_planar_noncollinear_is_valid(self):
        points = self.src.copy()
        points[:,2] = 1.
        t, R, s = self.slam.estimate_pose_change_robust(points*1000,(points+[.1,.2,.3])*1000)
        self.assertEqual(s['status'],'success')
        np.testing.assert_allclose(t,[.1,.2,.3],atol=1e-12)

    def test_invalid_input_and_insufficient_statuses(self):
        for a,b,status in [(self.src[:2],self.src[:2],'insufficient_correspondences'),
                           (self.src,self.src[:5],'invalid_input')]:
            t,R,s = self.slam.estimate_pose_change_robust(a,b)
            self.assertEqual(s['status'],status)
            self.assertTrue(np.isnan(t).all())
        _,_,s = self.slam.estimate_pose_change_pnp(self.src*1000,[{}]*100,[])
        self.assertEqual(s['status'],'invalid_input')

    def test_pnp_nonfinite_output_rejected(self):
        with patch('cv2.solvePnPRansac',return_value=(True,np.full(3,np.nan),np.zeros(3),np.arange(100))):
            _,_,s = self.slam.estimate_pose_change_pnp(self.src*1000,[{'kp_t1_pt':[512.,512.]}]*100,[])
        self.assertEqual(s['status'],'numerical_failure')


def frontend():
    slam = estimator()
    slam.current_pose = np.eye(4)
    slam.trajectory = [np.eye(4)]
    slam.frame_results = []
    # Explicit test-only mounting preserves the Phase 3A composition regression.
    # Production no longer guesses this rotation.
    slam.T_output_F = np.eye(4)
    slam.T_output_F[:3,:3] = [[0,0,1],[0,1,0],[-1,0,0]]
    slam.pose_frame = 'synthetic_test_mount'
    slam.visualization_system = SimpleNamespace(save_stereo_matches=lambda *a: None,
                                               save_temporal_matches=lambda *a: None)
    slam.extract_features = lambda im: ([], np.empty((0,128)))
    slam.match_stereo_features = lambda *a: []
    slam.triangulate_stereo_points = lambda *a: ([], [])
    slam.temporal_matcher = SimpleNamespace(match_temporal_features_smart=lambda *a: [])
    pts = np.random.default_rng(2).normal(size=(12,3))*1000
    slam.correspondence_finder = SimpleNamespace(find_3d_correspondences=lambda *a: (pts, pts, []))
    slam.estimate_pose_change_pnp = lambda *a: (np.zeros(3), np.eye(3), {'status':'rejected_estimate'})
    return slam


def process(slam, i):
    with contextlib.redirect_stdout(io.StringIO()):
        return slam.process_frame_pair(None, None, None, None, {
            'frame_t_number': 100+i, 'frame_t1_number': 101+i,
            'frame_t_timestamp_ns': 1000+i, 'frame_t1_timestamp_ns': 1001+i})


class TrackingRegression(unittest.TestCase):
    def test_both_rejected_not_integrated(self):
        slam = frontend()
        slam.estimate_pose_change_robust = lambda *a: (np.zeros(3), np.eye(3), {'status':'rejected_estimate'})
        result = process(slam, 0)
        self.assertFalse(result['success'])
        self.assertEqual(len(slam.trajectory), 1)

    def test_nonfinite_success_not_integrated(self):
        slam = frontend()
        slam.estimate_pose_change_robust = lambda *a: (np.full(3, np.nan), np.eye(3), {'status':'success'})
        self.assertFalse(process(slam, 0)['success'])
        np.testing.assert_array_equal(slam.current_pose, np.eye(4))

    def test_success_failure_success_is_disconnected(self):
        slam = frontend()
        good = (np.array([0.,0.,-.1]), np.eye(3), {'status':'success', 'num_inliers':12})
        bad = (np.zeros(3), np.eye(3), {'status':'rejected_estimate'})
        with patch.object(slam, 'estimate_pose_change_robust', side_effect=[good,bad,good]):
            a,b,c = [process(slam,i) for i in range(3)]
        self.assertEqual([a['success'],b['success'],c['success']], [True,False,True])
        self.assertFalse(c['connected_to_initial'])
        self.assertEqual(c['segment_id'], 1)
        self.assertAlmostEqual(c['current_pose'][0,3], .1)
        self.assertEqual([r['frame_id'] for r in slam.pose_records], [100,101,102,103])
        self.assertEqual([r['timestamp_ns'] for r in slam.pose_records], [1000,1001,1002,1003])
        self.assertEqual(len(slam.frame_results), 3)
        self.assertEqual(len(slam.trajectory), 2)  # connected prefix only

    def test_noncommuting_composition_preserved(self):
        slam = frontend()
        Q = np.array([[0,0,1],[0,1,0],[-1,0,0]])
        expected = np.eye(4)
        for i, axis in enumerate(np.eye(3)):
            R = Rotation.from_rotvec(axis*.3).as_matrix()
            t = np.array([.1,.2,-.1])
            slam.estimate_pose_change_robust = lambda *a: (t,R,{'status':'success','num_inliers':12})
            inc = np.eye(4)
            inc[:3,:3] = Q @ R.T @ Q.T
            inc[:3,3] = -Q @ R.T @ t
            expected = expected @ inc
            result = process(slam,i)
            self.assertTrue(result['success'])
            np.testing.assert_allclose(result['current_pose'], expected, atol=1e-12)

    def test_pnp_valid_fallback_when_kabsch_rejected(self):
        slam = frontend()
        slam.estimate_pose_change_robust = lambda *a: (np.full(3,np.nan),np.full((3,3),np.nan),{'status':'rejected_estimate'})
        slam.estimate_pose_change_pnp = lambda *a: (np.array([0.,0.,.1]),np.eye(3),{'status':'success','num_inliers':10})
        r = process(slam,0)
        self.assertTrue(r['success'])
        self.assertEqual(r['chosen_method'],'PnP+RANSAC')
        np.testing.assert_allclose(r['current_pose'][:3,3],[.1,0,0],atol=1e-12)

    def test_enhanced_wrapper_preserves_actual_image_identity_on_failure(self):
        from visual_slam.slam_enhanced import EnhancedVisualSLAMWithLoopClosure
        wrapper = EnhancedVisualSLAMWithLoopClosure.__new__(EnhancedVisualSLAMWithLoopClosure)
        wrapper.original_slam = frontend()
        wrapper.original_slam.estimate_pose_change_robust = lambda *a: (
            np.zeros(3),np.eye(3),{'status':'rejected_estimate'})
        wrapper.current_frame_id = 0
        wrapper.use_gtsam = wrapper.enable_loop_closure = False
        with contextlib.redirect_stdout(io.StringIO()):
            r = wrapper.process_frame_pair_with_loop_closure(None,None,None,None,
                dict(frame_t_number=987,frame_t1_number=999,frame_t_timestamp_ns=123,frame_t1_timestamp_ns=456))
        self.assertFalse(r['success'])
        self.assertEqual(wrapper.current_image_id,999)
        self.assertEqual(r['target_frame_id'],999)
        self.assertEqual(r['target_timestamp_ns'],456)


if __name__ == '__main__':
    unittest.main()
