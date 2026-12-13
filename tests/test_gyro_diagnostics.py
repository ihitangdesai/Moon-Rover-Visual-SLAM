import struct,unittest
import numpy as np
from scipy.spatial.transform import Rotation as R
from tools.gyro_diagnostics import integrate
from tools.extract_spice_raw_sensors import imu_message


class GyroIntegration(unittest.TestCase):
    def test_identity_and_each_known_axis(self):
        times=[1726153517776277590+i*10000000 for i in range(101)]
        for axis in range(3):
            w=np.zeros((101,3));w[:,axis]=np.pi/2
            r,m=integrate(times,w,times[0],times[-1]);expected=np.zeros(3);expected[axis]=np.pi/2
            np.testing.assert_allclose(r.as_matrix(),R.from_rotvec(expected).as_matrix(),atol=1e-12)
        r,_=integrate(times,np.zeros((101,3)),times[0],times[-1]);np.testing.assert_allclose(r.as_matrix(),np.eye(3))

    def test_linear_rate_and_fractional_boundaries(self):
        t=1726153517776277590;times=[t+i*10000000 for i in range(101)]
        w=np.zeros((101,3));w[:,2]=np.arange(101)/100
        r,_=integrate(times,w,t+25000000,t+975000000)
        self.assertAlmostEqual(r.magnitude(),(.975**2-.025**2)/2,places=12)

    def test_body_rate_right_multiplication_independent_noncommuting(self):
        times=[0,10000000,20000000];w=np.array([[1.,0,0],[1,1,0],[0,1,0]])
        r,_=integrate(times,w,0,20000000)
        expected=R.from_rotvec([.01,.005,0]).as_matrix()@R.from_rotvec([.005,.01,0]).as_matrix()
        np.testing.assert_allclose(r.as_matrix(),expected,atol=1e-14)
        self.assertGreater(np.linalg.norm(expected-expected.T),.01)

    def test_rigid_basis_conjugacy(self):
        t=list(range(0,100000001,10000000));w=np.random.default_rng(1).normal(0,.1,(11,3));mount=R.from_euler('xyz',[12,32,-55],degrees=True)
        a,_=integrate(t,w,0,100000000);b,_=integrate(t,mount.apply(w),0,100000000)
        self.assertAlmostEqual(a.magnitude(),b.magnitude(),places=14)
        np.testing.assert_allclose(b.as_matrix(),(mount*a*mount.inv()).as_matrix(),atol=1e-14)

    def test_gaps_missing_and_duplicate_do_not_create_identity(self):
        w=np.zeros((2,3))
        self.assertIsNone(integrate([0,60000000],w,1,50000000)[0])
        self.assertIsNone(integrate([0,10000000],w,-1,10000000)[0])
        with self.assertRaises(ValueError):integrate([0,0],w,0,10)
        with self.assertRaises(ValueError):integrate([0,1],[[0,0,0],[np.nan,0,0]],0,1)

    def test_cdr_known_imu_fields_and_alignment(self):
        b=bytearray(b'\x00\x01\x00\x00')
        def put(fmt,*values):
            size=struct.calcsize(fmt);b.extend(b'\0'*((-(len(b)-4))%size));b.extend(struct.pack('<'+fmt*len(values),*values))
        put('i',1726153517);put('I',776277590);name=b'imu_frame\0';put('I',len(name));b.extend(name)
        values=[[0,0,0,1],list(range(9)),[.1,-.2,.3],list(range(10,19)),[1,2,9.81],list(range(20,29))]
        for v in values:put('d',*v)
        r=imu_message(bytes(b));self.assertEqual(r['header_ns'],1726153517776277590)
        self.assertEqual(r['frame_id'],'imu_frame');np.testing.assert_allclose(r['angular_velocity_rad_s'],[.1,-.2,.3])
        self.assertEqual(r['linear_acceleration_covariance'],list(range(20,29)))


if __name__=='__main__':unittest.main()
