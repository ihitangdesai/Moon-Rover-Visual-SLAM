"""Independent CAHV/frame-contract regression tests for Phase 3B."""
import unittest
import tempfile
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
from visual_slam.data_structures import CAHVCamera
from visual_slam.slam_core import ImprovedVisualSLAM
from tests.test_vo_correctness import estimator, frontend, process


def transform(rv=(0,0,0), t=(0,0,0)):
    T=np.eye(4);T[:3,:3]=Rotation.from_rotvec(rv).as_matrix();T[:3,3]=t
    return T


def camera(E, scale=1., skew=0.):
    x,y,z=E[:3,:3].T
    return CAHVCamera(E[:3,3]*1000,z*scale,(610*x+skew*y+512*z)*scale,(620*y+510*z)*scale)


class FrameGeometry(unittest.TestCase):
    def test_cahv_common_scale_invariance(self):
        E=transform((.15,-.25,.35),(.4,-.2,.3))
        a,b=camera(E),camera(E,scale=2.)
        np.testing.assert_allclose(a.intrinsics_from_cahv(),b.intrinsics_from_cahv(),atol=1e-10)

    def test_cahv_intrinsics_optical_pose_projection(self):
        E=transform((.15,-.25,.35),(.4,-.2,.3))
        c=camera(E,scale=2.3,skew=17.)
        np.testing.assert_allclose(c.optical_pose(),E,atol=1e-12)
        K=c.intrinsics_from_cahv()
        np.testing.assert_allclose(K,[[610,17,512],[0,620,510],[0,0,1]],atol=1e-10)
        optical=np.array([.3,-.2,5.]);rig=E[:3,:3]@optical+E[:3,3]
        image=K@optical
        np.testing.assert_allclose(c.project_point(rig*1000),image[:2]/image[2],atol=1e-10)

    def test_stationary_noncanonical_pnp(self):
        self.check_pnp(transform(), transform((.15,-.25,.35),(.4,-.2,.3)))

    def check_pnp(self,motion,E,skew=0.):
        s=estimator();s.left_camera=camera(E,skew=skew)
        s.camera_matrix=s.left_camera.intrinsics_from_cahv()
        rng=np.random.default_rng(10)
        points=rng.uniform([-1,-1,4],[1,1,8],(100,3))@E[:3,:3].T+E[:3,3]
        inverse=np.linalg.inv(motion)
        target=points@inverse[:3,:3].T+inverse[:3,3]
        pixels=[dict(kp_t1_pt=s.left_camera.project_point(p*1000)) for p in target]
        t,R,status=s.estimate_pose_change_pnp(points*1000,pixels,[])
        self.assertEqual(status['status'],'success')
        np.testing.assert_allclose(t,motion[:3,3],atol=1e-5)
        np.testing.assert_allclose(R,motion[:3,:3],atol=1e-5)
        kt,kR,ks=s.estimate_pose_change_robust(points*1000,target*1000)
        self.assertEqual(ks['status'],'success')
        np.testing.assert_allclose(-kR.T@kt,t,atol=1e-5)
        np.testing.assert_allclose(kR.T,R,atol=1e-5)

    def test_all_axis_motions_pnp_kabsch_common_rig_contract(self):
        E=transform((.15,-.25,.35),(.4,-.2,.3))
        for axis in np.eye(3):
            self.check_pnp(transform(t=axis*.2),E)
            self.check_pnp(transform(rv=axis*.2),E)
        self.check_pnp(transform((.1,-.15,.2),(.2,-.1,.3)),E,skew=17.)

    def test_full_mount_conjugation_body_motions(self):
        from visual_slam.geometry import convert_increment
        G=transform((.1,-.35,.3),(1.,-.155,-1.5))
        motions=[transform()]
        for axis in np.eye(3):
            motions.extend([transform(t=axis*.2),transform(rv=axis*.3)])
        motions.append(transform((.1,.2,-.1),(.1,.2,.3)))
        expected=actual=np.eye(4)
        for delta_body in motions:
            delta_rig=np.linalg.inv(G)@delta_body@G
            converted=convert_increment(delta_rig,G)
            np.testing.assert_allclose(converted,delta_body,atol=1e-12)
            expected=expected@delta_body;actual=actual@converted
        np.testing.assert_allclose(actual,expected,atol=1e-12)

    def test_manual_backend_does_not_auto_switch(self):
        from visual_slam.triangulation import RobustTriangulator
        c=camera(transform());r=camera(transform(t=(.31,0,0)))
        with patch('visual_slam.GTSAM_AVAILABLE',True):
            tri=RobustTriangulator(c,r,estimator().adaptive_params,backend='manual')
        self.assertEqual(tri.backend,'manual')
        self.assertFalse(hasattr(tri,'left_camera'))

    def test_core_constructor_and_reported_increment_use_same_frame(self):
        E=transform((.15,-.25,.35),(.4,-.2,.3))
        mount=transform((.1,-.35,.3),(1.,-.155,-1.5))
        for G in (None,mount):
            with tempfile.TemporaryDirectory() as d:
                core=ImprovedVisualSLAM(vars(camera(E)),vars(camera(E@transform(t=(.31,0,0)))),
                    output_dir=d,T_body_left=G,extrinsic_provenance='synthetic known mount')
            self.assertEqual(core.pose_frame,'left_optical_camera' if G is None else 'body')
            np.testing.assert_allclose(core.current_pose,np.eye(4))
            expected=np.eye(4)
            for i,axis in enumerate(np.eye(3)):
                delta=transform(rv=axis*.2,t=axis*.1)
                # Construct point-coordinate motion independently from two known
                # absolute poses of F in output reference coordinates.
                previous=expected.copy();expected=expected@delta
                output_F=(np.eye(4) if G is None else G)@np.linalg.inv(E)
                absolute_F0=previous@output_F
                absolute_F1=expected@output_F
                point_motion=np.linalg.inv(absolute_F1)@absolute_F0
                mocked=frontend()
                for name in ('extract_features','match_stereo_features','triangulate_stereo_points',
                             'temporal_matcher','correspondence_finder','estimate_pose_change_pnp',
                             'visualization_system'):
                    setattr(core,name,getattr(mocked,name))
                core.estimate_pose_change_robust=lambda *a:(point_motion[:3,3],point_motion[:3,:3],
                    {'status':'success','num_inliers':12})
                result=process(core,i)
                self.assertTrue(result['success'],result.get('error'))
                np.testing.assert_allclose(result['current_pose'],expected,atol=1e-12)
                np.testing.assert_allclose(result['translation'],delta[:3,3],atol=1e-12)
                np.testing.assert_allclose(result['rotation'],delta[:3,:3],atol=1e-12)
                self.assertEqual(result['pose_frame'],core.pose_frame)

    def test_explicit_backend_failure_never_falls_back(self):
        from visual_slam.triangulation import RobustTriangulator
        tri=RobustTriangulator.__new__(RobustTriangulator)
        tri.backend='gtsam'
        with patch.object(tri,'_triangulate_gtsam',return_value=None), \
             patch.object(tri,'_triangulate_manual',side_effect=AssertionError('Silent fallback')):
            self.assertIsNone(tri.triangulate_point_robust([1,2],[0,2]))


if __name__=='__main__':unittest.main()
