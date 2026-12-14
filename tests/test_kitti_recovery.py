import contextlib
import io
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np
from scipy.spatial.transform import Rotation
from visual_slam.slam_core import ImprovedVisualSLAM


class Recovery(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        self.K = np.array([[707.,0,600],[0,707.,180],[0,0,1]])
        rng = np.random.default_rng(22)
        self.x = rng.uniform([-2,-1,8],[2,1,15],(60,3))
        self.T = np.eye(4)
        self.T[:3,:3] = Rotation.from_rotvec([.015,.03,-.02]).as_matrix()
        self.T[:3,3] = [.04,-.02,.22]
        self.y = self.x@self.T[:3,:3].T+self.T[:3,3]
        self.noisy = self.y + rng.uniform(-.96,.96,self.y.shape)
        self.points = self.noisy

    def make(self,**kw):
        def cam(b):
            return dict(A=self.K[2],H=self.K[0],V=self.K[1],C=np.array([b,0,0]))
        vo = ImprovedVisualSLAM(cam(0),cam(537),output_dir=self.tmp.name,triangulation_backend='manual',**kw)
        vo.visualization_system.save_stereo_matches = lambda *a:None
        vo.visualization_system.save_temporal_matches = lambda *a:None
        vo.extract_features = lambda pts: ([SimpleNamespace(pt=tuple(q[:2]/q[2])) for q in pts@self.K.T],None)
        vo.match_stereo_features = lambda *a: []
        vo.temporal_matcher.match_temporal_features_smart = lambda *a:[
            SimpleNamespace(queryIdx=i,trainIdx=i,distance=1.) for i in range(60)]
        return vo

    def step(self,vo,i=0):
        np.random.seed(42)
        cv.setRNGSeed(42)
        vo.triangulate_stereo_points = Mock(side_effect=[
            (p*1000,[(j,j) for j in range(60)]) for p in (self.x,self.points)])
        with patch('builtins.open',side_effect=AssertionError('online file read')):
            return vo.process_frame_pair(self.x,self.x,self.y,self.y,
                dict(frame_t_number=i,frame_t1_number=i+1,frame_t_timestamp_ns=i*100,
                     frame_t1_timestamp_ns=(i+1)*100))

    def test_default_off(self):
        vo = self.make()
        vo.estimate_pose_change_pnp = Mock()
        r = self.step(vo)
        self.assertEqual(r['status'],'insufficient_correspondences')
        self.assertFalse(r['recovery']['enabled'])
        self.assertEqual(r['recovery']['rigid_status'],'rejected_estimate')
        vo.estimate_pose_change_pnp.assert_not_called()
        self.assertEqual(len(vo.trajectory),1)

    def test_native_equivalence(self):
        self.points = self.y
        a,b = (self.step(self.make(pnp_recovery=flag)) for flag in (False,True))
        self.assertTrue(a['success'] and b['success'])
        self.assertFalse(b['recovery']['attempted'])
        self.assertEqual(a['chosen_method'],b['chosen_method'])
        for key in ('transformation_matrix','current_pose','translation','rotation'):
            np.testing.assert_array_equal(a[key],b[key])
        for key in ('pnp','kabsch'):
            self.assertEqual(a['pose_comparison'][key]['summary'],b['pose_comparison'][key]['summary'])

    def test_recovery_identity_and_composition(self):
        vo = self.make(pnp_recovery=True)
        vo.current_pose[:3,:3] = Rotation.from_euler('x',.4).as_matrix()
        initial = vo.current_pose.copy()
        with patch.object(vo,'estimate_pose_change_pnp',wraps=vo.estimate_pose_change_pnp) as fn:
            r = self.step(vo)
            a,info,_ = fn.call_args.args
            np.testing.assert_array_equal(a,self.x*1000)
            self.assertEqual([z['left_idx_t1'] for z in info],list(range(60)))
            q = self.y@self.K.T
            np.testing.assert_array_equal([z['kp_t1_pt'] for z in info],q[:,:2]/q[:,2,None])
        self.assertTrue(r['recovery']['accepted'])
        self.assertIn('recovery',r['chosen_method'])
        self.assertEqual(r['pose_comparison']['kabsch']['summary']['status'],'not_run')
        for k in ('pre_gate_count','ransac_support','validated_support'):
            self.assertEqual(r['recovery'][k],60)
        np.testing.assert_allclose(r['transformation_matrix'],np.linalg.inv(self.T),atol=1e-5)
        np.testing.assert_allclose(vo.current_pose,initial@np.linalg.inv(self.T),atol=1e-5)

    def test_early_loss_no_stale_population(self):
        vo = self.make(pnp_recovery=True)
        self.assertTrue(self.step(vo)['success'])
        old = vo.current_pose.copy()
        self.points = self.x+10
        with patch.object(vo,'estimate_pose_change_pnp') as fn:
            lost = self.step(vo,1)
            fn.assert_not_called()
        self.assertFalse(lost['success'] or lost['recovery']['attempted'])
        self.assertEqual(lost['recovery']['rigid_status'],'not_run')
        self.assertIsNone(lost['current_pose'])
        np.testing.assert_array_equal(vo.current_pose,old)
        self.assertEqual(len(vo.pose_records),2)
        self.points = self.noisy
        r = self.step(vo,2)
        self.assertEqual(r['segment_id'],1)
        self.assertFalse(r['connected_to_initial'])
        np.testing.assert_allclose(r['current_pose'],np.linalg.inv(self.T),atol=1e-5)

    def test_invalid_gate_input_never_recovers(self):
        vo = self.make(pnp_recovery=True)
        vo.correspondence_finder.rigid_estimator = lambda *args: vo._pose_failure('degenerate_geometry','rigid')
        r = self.step(vo)
        self.assertFalse(r['success'] or r['recovery']['attempted'])

    def test_insufficient_support_and_cheirality(self):
        for n,z in [(3,0),(60,-100)]:
            vo = self.make(pnp_recovery=True)
            with patch.object(cv,'solvePnPRansac',return_value=(True,np.zeros(3),
                    np.array([0.,0.,z]),np.arange(n)[:,None])):
                r = self.step(vo)
            self.assertEqual(r['status'],'insufficient_correspondences')
            self.assertEqual(r['recovery']['ransac_support'],n)
            self.assertTrue(r['recovery']['rejection'])
            self.assertFalse(r['success'])
            self.assertEqual(len(vo.pose_records),1)
            if n==60:
                self.assertEqual(r['recovery']['validated_support'],0)

    def test_invalid_transform_never_integrated(self):
        for R in (np.diag([1,1,-1]),np.full((3,3),np.nan)):
            vo = self.make(pnp_recovery=True)
            vo.estimate_pose_change_pnp = Mock(return_value=(np.zeros(3),R,dict(status='success')))
            r = self.step(vo)
            self.assertEqual(r['recovery']['rejection'],'invalid transform')
            self.assertIsNone(r['current_pose'])
            self.assertEqual(len(vo.trajectory),1)
