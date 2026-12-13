import inspect
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation as R

from tools.lusnar_pnp_depth import (core, jacobian, leverage, project, rendered, residual,
                                     solve, split, variants)


class TestPnPDepth(unittest.TestCase):
    def test_metric_and_same_rows(self):
        x = np.array([[1.,2,3000],[4,5,2000]])
        a = np.array([[512.,512],[512+610.17784/2,512]])
        v = variants(x,a,np.array([1.,4.]))
        np.testing.assert_array_equal(x,v['A'])
        np.testing.assert_allclose(v['B'],[[0,0,3000],[1000,0,2000]])
        np.testing.assert_allclose(v['C'],[[0,0,1000],[2000,0,4000]])
        for k in 'BC':
            np.testing.assert_allclose(project(v[k]),a)

    def test_invalid_sky_and_boundary(self):
        uv = np.array([[.2,.3],[2,2],[-.1,0]])
        for z in [np.nan,0,-1,65504,np.inf]:
            data = np.ones((3,3))
            data[1,1] = z
            self.assertFalse(rendered(data,uv)[1].any())

    def test_subpixel_and_discontinuity(self):
        d = np.array([[1.,1.02,2.],[1.02,1.04,2.]])
        z,g,e = rendered(d,np.array([[.5,.25],[1.2,.3]]))
        self.assertAlmostEqual(z[0],1.015)
        self.assertTrue(g.all())
        np.testing.assert_array_equal(e,[False,True])

    def test_split_prevents_target_leakage(self):
        a = np.array([[10,2],[70,2],[130,3],[10,4]])
        train,test = split(a,np.array([[1,1],[1,1],[3,3],[4,4]]),np.array([1,1,1,0],bool))
        np.testing.assert_array_equal(train,[False,False,True,False])
        np.testing.assert_array_equal(test,[True,False,False,False])

    def test_production_direction_and_settings(self):
        x = np.random.default_rng(8).uniform([-1,-1,2],[1,1,7],(100,3))
        r = R.from_euler('xyz',[.08,-.04,.015]).as_matrix()
        t = np.array([.1,-.1,.02])
        pixels = project(x@r.T+t)
        ids = np.arange(99,-1,-1)
        with tempfile.TemporaryDirectory() as path:
            D,rec = solve(core(Path(path)),x*1000,pixels,ids)
        np.testing.assert_allclose(D[:3,:3],r.T,atol=1e-6)
        np.testing.assert_allclose(D[:3,3],-r.T@t,atol=1e-6)
        np.testing.assert_array_equal(rec['final'],ids)
        self.assertEqual(rec['settings'],dict(iterationsCount=1000,reprojectionError=8.,confidence=.99))
        self.assertEqual(list(inspect.signature(solve).parameters),['solver','points_mm','pixels','index'])

    def test_residual_includes_rejected_points(self):
        xyz = np.array([[0,0,1],[0,0,2],[1,1,5.]])
        uv = project(xyz)
        uv[1,0] += 50
        np.testing.assert_allclose(residual(xyz*1000,np.eye(4),uv,[1,0]),[50,0])

    def test_jacobian_and_reduced_information(self):
        y = np.random.default_rng(1).uniform([-1,-1,2],[1,1,9],(30,3))
        j = jacobian(y)
        def p(delta):
            return project(R.from_rotvec(delta[3:]).apply(y)+delta[:3])
        for k,d in enumerate(np.eye(6)*1e-6):
            np.testing.assert_allclose(j[:,:,k],(p(d)-p(-d))/2e-6,atol=1e-6)
        a = j.reshape(-1,6)
        cov = np.linalg.inv(a.T@a)[3:,3:]
        h,s = leverage(y)
        self.assertAlmostEqual(sum(h),1.)
        np.testing.assert_allclose(np.linalg.eigvalsh(cov),1/s**2,rtol=1e-9)
