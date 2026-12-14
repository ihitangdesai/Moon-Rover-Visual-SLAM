import unittest
import tempfile
import numpy as np
from scipy.spatial.transform import Rotation

from tools.kitti_bearing import bearing, points, replay, separation, ImprovedVisualSLAM
from tools.kitti_paired import digest
from tools.kitti_rotation import project, target, logrot, audit


class Bearing(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.K = np.array([[700.,0,600.],[0,700.,180.],[0,0,1.]])
        def camera(x):
            return dict(C=np.array([x,0.,0.]),A=self.K[2],H=self.K[0],V=self.K[1])
        self.vo = ImprovedVisualSLAM(camera(0.),camera(540.),output_dir=tmp.name,
                                     triangulation_backend='manual')
        self.x = np.random.default_rng(45).uniform([-5,-1,10],[5,1,30],(500,3))
        self.T = np.eye(4)
        self.T[:3,:3] = Rotation.from_rotvec([.02,-.03,.01]).as_matrix()
        self.T[:3,3] = [.15,.03,1.2]

    def test_depth_projection_and_idempotence(self):
        x = np.array([[1000.,500.,5000.]])
        y = bearing(x,np.array([[670.,215.]]),self.K)
        np.testing.assert_array_equal(y,[[500.,250.,5000.]])
        np.testing.assert_array_equal(bearing(y,project(y,self.K),self.K),y)
        np.testing.assert_array_equal(y[:,2],x[:,2])

    def solve(self,x,t):
        uv = np.zeros((len(x),4,2))
        uv[:,2] = project(target(t,self.x),self.K)
        xyz = np.stack([x,x],axis=1)*1000
        return replay(self.vo,xyz,uv,np.arange(len(x)))

    def test_known_motion_and_composition(self):
        other = np.eye(4)
        other[:3,:3] = Rotation.from_rotvec([-.05,.01,.02]).as_matrix()
        a,b = [self.solve(self.x,t)['T'] for t in (self.T,other)]
        np.testing.assert_allclose(a,self.T,atol=1e-6)
        np.testing.assert_allclose(a@b,self.T@other,atol=1e-6)
        self.assertGreater(np.linalg.norm(a@b-b@a),.01)
        g = np.array([np.eye(4),self.T,self.T@other])
        self.assertLess(np.linalg.norm(audit(g[:,:3,:3],np.array([a,b])[:,:3,:3])[2]),1e-4)

    def test_invalid_and_degenerate(self):
        for z in [0.,-2.,np.inf,np.nan]:
            with self.assertRaises(ValueError):
                bearing(np.array([[1.,2.,z]]),np.zeros((1,2)),self.K)
        self.assertEqual(self.solve(np.ones_like(self.x),self.T)['status'],'degenerate_geometry')

    def test_vertical_disparity(self):
        # Synthetic triangulator compromises midway between two measured rows.
        uv = project(self.x,self.K)
        err = .002*(uv[:,0]-600.)
        mid = uv.copy()
        mid[:,1] -= err/2
        a = bearing(self.x,mid,self.K)
        b = bearing(a,uv,self.K)
        A,B = [self.solve(x,np.eye(4)) for x in (a,b)]
        wa,wb = [logrot(f['T'][:3,:3]) for f in (A,B)]
        print('Synthetic vertical row gradient, A and B degrees',wa,wb)
        self.assertLess(wa[2],-.03)
        self.assertLess(np.linalg.norm(wb),1e-5)

    def test_frozen_gate_arrays_and_holdout(self):
        uv = np.repeat(project(self.x,self.K)[:,None],4,axis=1)
        ids = np.arange(1000).reshape(500,2)
        a = dict(xyz=np.repeat(self.x[:,None],2,axis=1)*1000,uv=uv,ids=ids,right=ids.copy())
        a['uv'][0]=a['uv'][1]
        original = digest(a)
        train,held = separation(a)
        for name in ['A','B']:
            points(a,self.K,name)
            self.assertEqual(original,digest(a))
            tt,hh = separation(a)
            np.testing.assert_array_equal(tt,train)
            np.testing.assert_array_equal(hh,held)
