import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from tools.lusnar_depth_validation import (fit, geometry, lift, mask_depth, motion,
                                            sample, support_indices)


class DepthValidation(unittest.TestCase):
    def test_sky_saturation_invalid(self):
        z = mask_depth(np.array([0., -1., np.nan, np.inf, 65504., 5., 40.]),
                       np.array([False]*5+[True,False]))
        self.assertTrue(np.isnan(z[:6]).all())
        self.assertEqual(z[6],40)

    def test_native_origin_and_no_wrap(self):
        z = np.array([[1,2],[3,4]])
        np.testing.assert_allclose(sample(z,np.array([[0,0],[1,1],[-1,0],[0,2]])),
                                   [1,4,np.nan,np.nan])

    def test_optical_depth_and_metric_baseline(self):
        xyz = np.array([[1.,0.,5.],[0.,1.,2.]])
        a = np.array([[634.035568,512.],[512.,817.08892]])
        b = a.copy()
        b[:,0] -= [37.83102608,94.5775652]
        np.testing.assert_allclose(lift(a,xyz[:,2]),xyz)
        data = dict(stereo_0_uv_left=a,tri_0_xyz_mm=1000*xyz,tri_0_uv_left=a,tri_0_uv_right=b)
        g,_ = geometry(data,np.ones((1024,1024)))
        self.assertLess(g['right_med_px'],1e-10)
        self.assertEqual(g['positive'],2)

    def test_duplicate_suppression(self):
        a = np.array([[0,0],[0,0],[1,1],[2,2]])
        b = np.array([[1,1],[2,2],[1,1],[3,3]])
        self.assertEqual(support_indices(a,b,np.ones(4),np.ones(4)),[0,3])

    def test_outlier_and_inverse_direction(self):
        x = np.random.default_rng(42).normal(size=(300,3))
        r = Rotation.from_euler('xyz',[.1,-.2,.3])
        y = r.apply(x)+[1.,2.,3.]
        y[:25] += 10.
        est,t,_ = fit(x,y)
        np.testing.assert_allclose(est.as_matrix(),r.as_matrix(),atol=1e-8)
        np.testing.assert_allclose(t,[1,2,3],atol=1e-8)

    def test_degenerate_refusal(self):
        for x in [np.zeros((6,3)),np.arange(30.).reshape(10,3),np.eye(3)]:
            with self.assertRaises(ValueError):
                fit(x,x)

    def test_alternation_and_composition(self):
        r = Rotation.from_euler("z",90,degrees=True)
        m = motion([r,r.inv()],[[1.,0,0],[1.,0,0]],np.array([90,90]))
        self.assertEqual(m['opposing'],1)
        self.assertAlmostEqual(m['net_deg'],0)
        self.assertAlmostEqual(m['sum_deg'],180)
        self.assertAlmostEqual(m['displacement_m'],np.sqrt(2))
