import unittest
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from visual_slam.slam_core import ImprovedVisualSLAM
from visual_slam.data_structures import CAHVCamera
from tools.kitti_rigid_fit import trace,fit,split
from tools.kitti_rigid_score import geometry


class RigidStudy(unittest.TestCase):
    def setUp(self):
        vo = ImprovedVisualSLAM.__new__(ImprovedVisualSLAM)
        params = dict(pose_min_inliers=4,pose_min_inlier_ratio=.5,
                      ransac_iterations=1000,ransac_threshold_mm=500.)
        vo.adaptive_params = SimpleNamespace(get_param=params.get)
        vo.camera_matrix = K = np.array([[707.0912,0.,601.8873],[0.,707.0912,183.1104],[0.,0.,1.]])
        vo.dist_coeffs = np.zeros(4)
        vo.left_camera = CAHVCamera(np.zeros(3),K[2],K[0],K[1])
        self.P = np.array([np.c_[K,[0,0,0]],np.c_[K,[-379.8145,0,0]]])
        self.vo = vo
        self.rng = np.random.default_rng(17)
        self.x = self.rng.uniform([-3,-1,8],[3,1,25],(100,3))

    def run_gate(self,y):
        return trace(self.vo,np.stack((self.x,y),axis=1)*1000,42)

    def test_exact_units_inverse_and_support(self):
        R = Rotation.from_rotvec([.03,.01,-.02]).as_matrix()
        t = np.array([.1,-.03,-1.5])
        y = self.x@R.T+t
        out = self.run_gate(y)
        self.assertEqual(out['history'],[100])
        np.testing.assert_allclose(out['best'][:3],np.c_[R,t],atol=1e-10)
        uv = np.zeros((100,4,2))
        xy = y@self.vo.camera_matrix.T
        uv[:,2] = xy[:,:2]/xy[:,2,None]
        fit_b = fit(self.vo,np.stack([self.x,y],1)*1000,uv,np.arange(100),42)
        np.testing.assert_allclose(out['best']@fit_b['T'],np.eye(4),atol=1e-5)
        self.assertGreater(np.linalg.norm(out['best']-fit_b['T']),2)

    def test_noisy_consensus_cutoff(self):
        for n in (49,50,51):
            y = self.x+self.rng.normal(0,.005,self.x.shape)
            y[n:] += self.rng.uniform(20,200,(100-n,3))
            out = self.run_gate(y)
            self.assertEqual(out['count'],n)
            self.assertEqual(out['status']=='success',n>=50)

    def test_degenerate_and_near_line(self):
        self.x[:,:2] = self.rng.normal(size=(100,2))*1e-11
        self.assertEqual(self.run_gate(self.x)['status'],'degenerate_geometry')
        self.x[:,:2] = 0.
        self.assertEqual(self.run_gate(self.x)['status'],'degenerate_geometry')

    def test_refit_loses_consensus(self):
        # The zero motion model supports all first 50 within 0.5 m.
        # Least squares moves toward the +0.35 cluster, losing -0.45.
        y = self.x.copy()
        y[:30,2] += .35
        y[30:38,2] -= .45
        y[50:] += self.rng.uniform(50,200,(50,3))
        out = self.run_gate(y)
        self.assertEqual(out['count'],50)
        self.assertLess(out['history'][-1],50)
        self.assertEqual(out['reason'],'Refit lost consensus')
        self.assertFalse(out['accepted'])

    def test_disparity_noise(self):
        x = self.x
        x[:70,2] = 10.
        x[70:,2] = 60.
        y = x/(1+.1*x[:,2,None]/379.8145)
        self.assertTrue(np.all(np.linalg.norm(x[:70]-y[:70],axis=1)<.5))
        self.assertTrue(np.all(np.linalg.norm(x[70:]-y[70:],axis=1)>.5))
        uv = []
        for pts in (x,y):
            for P in self.P:
                h = np.c_[pts,np.ones(len(pts))]@P.T
                uv.append(h[:,:2]/h[:,2,None])
        g = geometry(dict(xyz=np.stack([x,y],1)*1000,uv=np.stack(uv,1)),
                     dict(best=np.eye(4),count=70),np.eye(4),self.P)
        self.assertLess(g['target_pixel_error'].max(),1e-10)
        self.assertEqual(g['gt_inlier'].sum(),70)
        np.testing.assert_allclose(g['src_response_m'],np.linalg.norm(x-y,axis=1),rtol=.017)

    def test_no_train_hold_leakage(self):
        uv = np.repeat(np.array([[5.,20],[300,10],[400,100],[500,30],[600,30]])[:,None,:],4,axis=1)
        ids = np.arange(10).reshape(5,2)
        right = ids.copy()
        right[1,1] = right[0,1]
        uv[2,0] = uv[0,0]+1
        train,held = split(uv,ids,right)
        self.assertIn(0,held)
        self.assertIn(3,train)
        self.assertFalse(set(train)&{0,1,2})
