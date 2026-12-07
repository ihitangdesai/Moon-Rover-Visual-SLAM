import unittest
import numpy as np
from scipy.spatial.transform import Rotation as R
from tools.conditional_rotation import normalized_xyzw,interpolate,angle,metrics


class ConditionalRotation(unittest.TestCase):
    def test_fixed_mount_conjugacy_and_net_angle(self):
        mount=R.from_euler('xyz',[31,-17,83],degrees=True)
        a=R.from_euler('xyz',[20,10,30],degrees=True);b=R.from_euler('xyz',[-40,15,50],degrees=True)
        self.assertAlmostEqual(angle(a,b),angle(a*mount,b*mount),places=12)
        self.assertGreater(np.linalg.norm((a.inv()*b).as_rotvec()-(mount.inv()*a.inv()*b*mount).as_rotvec()),.1)

    def test_large_epoch_integer_fraction_and_antipodal(self):
        t=1726153517776277590;q=np.array([R.identity().as_quat(),-R.from_euler('z',90,degrees=True).as_quat()])*1.001
        r,m=interpolate([t,t+100_000_000],q,t+25_000_000)
        self.assertEqual(m['fraction'],.25);self.assertAlmostEqual(angle(R.identity(),r),22.5)

    def test_no_extrapolation_or_wide_bracket(self):
        q=np.tile([0,0,0,1.],(2,1))
        self.assertIsNone(interpolate([1,100_000_002],q,10)[0])
        self.assertIsNone(interpolate([1,2],q,0)[0])
        self.assertIsNotNone(interpolate([1,100_000_002],q,1)[0])

    def test_known_axes_quaternion_order_and_scalar_not_rpe(self):
        x=R.from_quat([np.sqrt(.5),0,0,np.sqrt(.5)])
        y=R.from_euler('y',90,degrees=True)
        np.testing.assert_allclose(x.apply([0,1,0]),[0,0,1],atol=1e-15)
        self.assertAlmostEqual(metrics([90],[90])['rmse_deg'],0)
        self.assertAlmostEqual(angle(x,y),120)

    def test_invalid_quaternions(self):
        for q in ([0,0,0,0],[0,0,np.nan,1]):
            with self.assertRaises(ValueError):normalized_xyzw(q)

    def test_no_broadcasting_or_silent_nonfinite_metric(self):
        for a,b in [([1,2],[1]),([np.nan],[1]),([[1]],[[1]])]:
            with self.assertRaises(ValueError):metrics(a,b)

    def test_noncommuting_net_rotation_and_independent_trace(self):
        rx=np.array([[1,0,0],[0,0,-1],[0,1,0.]])
        ry=np.array([[0,0,1],[0,1,0],[-1,0,0.]])
        net=rx@ry
        self.assertAlmostEqual(np.degrees(np.arccos((np.trace(net)-1)/2)),120)
        self.assertAlmostEqual(angle(R.identity(),R.from_matrix(net)),120)
        self.assertAlmostEqual(angle(R.identity(),R.from_matrix(rx))+angle(R.identity(),R.from_matrix(ry)),180)

    def test_independent_scipy_slerp_noncanonical_quaternion(self):
        from scipy.spatial.transform import Slerp
        base=1726153517776277590
        q=R.from_euler('xyz',[[20,13,-50],[-40,27,30]],degrees=True).as_quat()
        expected=Slerp([0,1],R.from_quat(q))([.37])[0]
        actual,_=interpolate([base,base+100000000],q,base+37000000)
        self.assertLess(angle(actual,expected),1e-12)


if __name__=='__main__':unittest.main()
