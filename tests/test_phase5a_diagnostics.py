"""Witnesses of stereo/PnP observation inconsistency, not production corrections.

Known physical motion is identity. Noisy right observations are unchanged across
time. Midpoint 3D is not exactly on the measured left bearing, so the frozen
left-only PnP objective can prefer nonidentity even with perfect temporal IDs.
"""
import unittest
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from visual_slam.data_structures import CAHVCamera
from visual_slam.config import DatasetAdaptiveParameters
from visual_slam.triangulation import RobustTriangulator
from visual_slam.slam_core import ImprovedVisualSLAM


def fixture(right_noise=0.):
    k=dict(C=np.zeros(3),A=np.array([0.,0.,1.]),H=np.array([610.17784,0,512.]),V=np.array([0,610.17784,512.]))
    r=dict(k,C=np.array([310.,0,0]));s=ImprovedVisualSLAM.__new__(ImprovedVisualSLAM)
    s.left_camera=CAHVCamera(**k);s.right_camera=CAHVCamera(**r);s.camera_matrix=s.left_camera.intrinsics_from_cahv();s.dist_coeffs=np.zeros(4);s.adaptive_params=DatasetAdaptiveParameters(k,r)
    tri=RobustTriangulator(s.left_camera,s.right_camera,s.adaptive_params,'manual')
    truth=np.random.default_rng(52).uniform([-1,-.8,3],[1,.8,7],(100,3))
    left=np.array([s.left_camera.project_point(p*1000) for p in truth]);right=np.array([s.right_camera.project_point(p*1000) for p in truth]);right[:,1]+=right_noise
    points=np.array([tri.triangulate_point_robust(a,b) for a,b in zip(left,right)])/1000
    return s,points,left,right


def fit(s,points,uv,return_support=False):
    np.random.seed(42);cv2.setRNGSeed(42);t,R,status=s.estimate_pose_change_pnp(points*1000,[dict(kp_t1_pt=p) for p in uv],[])
    if status['status']!='success':raise AssertionError(status)
    D=np.eye(4);D[:3,:3]=R;D[:3,3]=t
    return (D,status) if return_support else D


def costs(s,points,left,right,D):
    target=(points-D[:3,3])@D[:3,:3]
    L=np.array([s.left_camera.project_point(p*1000) for p in target]);R=np.array([s.right_camera.project_point(p*1000) for p in target])
    return np.mean(np.sum((L-left)**2,axis=1)),np.mean(np.sum((R-right)**2,axis=1))


class StereoPnPDiagnosticWitness(unittest.TestCase):
    def test_exact_observations_identity(self):
        s,p,l,r=fixture();D=fit(s,p,l);np.testing.assert_allclose(D,np.eye(4),atol=1e-6)

    def test_same_noisy_stereo_has_biased_left_only_optimum(self):
        s,p,l,r=fixture(.4);D=fit(s,p,l);identity=costs(s,p,l,r,np.eye(4));fitted=costs(s,p,l,r,D)
        self.assertGreater(np.degrees(Rotation.from_matrix(D[:3,:3]).magnitude()),.001)
        self.assertLess(fitted[0],identity[0]);self.assertGreater(fitted[1],identity[1]);self.assertGreater(sum(fitted),sum(identity))
        np.testing.assert_array_equal(D,fit(s,p,l))
        t,R,status=s.estimate_pose_change_robust(p*1000,p*1000,rng=np.random.default_rng(42));self.assertEqual(status['status'],'success');np.testing.assert_allclose(t,0,atol=1e-9);np.testing.assert_allclose(R,np.eye(3),atol=1e-9)

    def test_consistent_measurement_counterfactual_restores_identity(self):
        s,p,l,r=fixture(.4);projection=np.array([s.left_camera.project_point(x*1000) for x in p]);anchored=np.c_[(l-512)/610.17784*p[:,2,None],p[:,2]]
        np.testing.assert_allclose(fit(s,p,projection),np.eye(4),atol=1e-6)
        np.testing.assert_allclose(fit(s,anchored,l),np.eye(4),atol=1e-6)


if __name__=='__main__':unittest.main()
