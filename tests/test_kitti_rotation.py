import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from tools.kitti_rotation import (audit, derivatives, halves, logrot, normal_response,
                                  project, response, target)
from tools.kitti_source_response import contributions


class RotationAudit(unittest.TestCase):
    def setUp(self):
        self.K = np.array([[707.0912,0,601.8873],[0,707.0912,183.1104],[0,0,1]])
        self.X = np.random.default_rng(42).uniform([-4,-2,7],[4,2,35],(120,3))

    def test_noncommuting_transport(self):
        d = Rotation.from_euler('xyz',[[70,0,0],[0,50,0],[0,0,-43]],degrees=True).as_matrix()
        g = [np.eye(3)]
        for D in d:
            g.append(g[-1]@D)
        g = np.array(g)
        errors = np.array([[1,0,0],[0,2,0],[0,0,-3]])
        v = d@Rotation.from_rotvec(np.radians(errors)).as_matrix()
        loc,w,cum = audit(g,v)
        np.testing.assert_allclose(loc,errors,atol=1e-10)
        np.testing.assert_allclose(w[1],g[2]@errors[1],atol=1e-10)
        final = v[0]@v[1]@v[2]@g[-1].T
        np.testing.assert_allclose(cum[-1],logrot(final),atol=1e-10)
        self.assertGreater(np.linalg.norm(cum[-1]-loc.sum(0)),1.)
        self.assertGreater(np.linalg.norm(cum[-1]-w.sum(0)),.001)
        np.testing.assert_allclose(audit(g,d)[2],0,atol=1e-10)

    def test_inverse_and_jacobian(self):
        X,K = self.X,self.K
        T = np.eye(4)
        T[:3,:3] = Rotation.from_rotvec([.03,.05,-.04]).as_matrix()
        T[:3,3] = [.1,0,1.4]
        y = target(T,X)
        np.testing.assert_allclose(y@T[:3,:3].T+T[:3,3],X)
        def pixels(dx):
            return project(Rotation.from_rotvec(dx[3:]).apply(y)+dx[:3],K)
        J = derivatives(y,K)
        for j,h in enumerate(np.eye(6)*1e-6):
            np.testing.assert_allclose((pixels(h)-pixels(-h))/2e-6,J[:,:,j],atol=2e-7)
        dx = np.array([1,2,3,-2,1,3])*1e-6
        w,_ = response(J,pixels(dx)-pixels(np.zeros(6)))
        np.testing.assert_allclose(w,-np.degrees(dx[3:]),atol=1e-8)

    def test_epipolar_null_and_sign(self):
        X,K = self.X,self.K
        t = np.array([.05,.03,-1.3])
        y = X+t
        v = X*np.linspace(.8,1.1,len(X))[:,None]+t
        w,_ = normal_response(y,t,K,project(v,K)-project(y,K))
        np.testing.assert_allclose(w,0,atol=1e-10)
        dx = np.array([1,-2,3])*1e-6
        w,_ = normal_response(y,t,K,project(Rotation.from_rotvec(dx).apply(y),K)-project(y,K))
        np.testing.assert_allclose(w,-np.degrees(dx),atol=1e-8)

    def test_additive_influence(self):
        X,K = self.X,self.K
        e = np.random.default_rng(12).normal(size=(len(X),2))
        parts = contributions(X,project(X,K)+e,K)
        np.testing.assert_allclose(parts.sum(axis=(1,2)),response(derivatives(X,K),e)[0],atol=1e-11)

    def test_spatial_disjointness(self):
        a = dict(ids=np.arange(8).reshape(4,2),right=np.arange(8).reshape(4,2),
                 uv=np.zeros((4,4,2)))
        a['uv'][:,:,0] = np.array([608,609,617,620])[:,None]
        a['uv'][3,3,0] = 600
        masks = halves(a)
        np.testing.assert_array_equal(masks['left'],[0])
        np.testing.assert_array_equal(masks['right'],[2])
        a['ids'][2,0] = a['ids'][0,0]
        with self.assertRaises(AssertionError):
            halves(a)
