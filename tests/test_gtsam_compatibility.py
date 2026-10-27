"""Isolated numerical API checks; never enable the VO backend implicitly."""
import unittest
import numpy as np
from tests.test_geometry_frames import camera, transform
from visual_slam import GTSAM_AVAILABLE


@unittest.skipUnless(GTSAM_AVAILABLE, 'GTSAM not installed in this runtime')
class GTSAMCompatibility(unittest.TestCase):
    def test_pose_rotation_conversion_and_factor_optimization(self):
        import gtsam
        truth = transform((.1,-.2,.3),(1.,2.,3.))
        p = gtsam.Pose3(gtsam.Rot3(truth[:3,:3]),truth[:3,3])
        np.testing.assert_allclose(p.matrix(),truth,atol=1e-12)
        np.testing.assert_allclose(p.inverse().matrix(),np.linalg.inv(truth),atol=1e-12)
        graph = gtsam.NonlinearFactorGraph()
        noise = gtsam.noiseModel.Isotropic.Sigma(6,.1)
        graph.add(gtsam.PriorFactorPose3(0,gtsam.Pose3(),noise))
        graph.add(gtsam.BetweenFactorPose3(0,1,p,noise))
        initial = gtsam.Values()
        initial.insert(0,gtsam.Pose3())
        initial.insert(1,gtsam.Pose3(transform((.12,-.18,.32),(1.2,1.8,3.1))))
        result = gtsam.LevenbergMarquardtOptimizer(graph,initial).optimize()
        self.assertLess(graph.error(result),1e-12)
        np.testing.assert_allclose(result.atPose3(1).matrix(),truth,atol=1e-6)

    def test_project_wrapper_graph_recovers_known_transform(self):
        from visual_slam.pose_graph.gtsam_optimizer import GTSAMPoseGraphOptimizer
        graph = GTSAMPoseGraphOptimizer()
        truth = transform((.1,-.2,.3),(1.,2.,3.))
        graph.add_pose(0,np.eye(4))
        graph.add_pose(1,transform((.12,-.18,.32),(1.2,1.8,3.1)))
        graph.add_odometry_edge(0,1,truth,np.eye(6)*100)
        result = graph.optimize()
        np.testing.assert_allclose(result[1],truth,atol=1e-6)

    def test_manual_and_gtsam_triangulation_known_points(self):
        from visual_slam.config import DatasetAdaptiveParameters
        from visual_slam.triangulation import RobustTriangulator
        for E in (np.eye(4),transform((.15,-.25,.35),(.4,-.2,.3))):
            right = E@transform(t=(.31,0,0))
            left_cam,right_cam = camera(E,scale=2.,skew=17.),camera(right,scale=2.,skew=17.)
            params = DatasetAdaptiveParameters(vars(left_cam),vars(right_cam))
            point = E[:3,:3]@np.array([.3,-.2,5.])+E[:3,3]
            pixels = [c.project_point(point*1000) for c in (left_cam,right_cam)]
            np.testing.assert_allclose(left_cam.to_gtsam_camera().project(point),pixels[0],atol=1e-10)
            for backend in ('manual','gtsam'):
                with self.subTest(backend=backend,E=E):
                    tri = RobustTriangulator(left_cam,right_cam,params,backend=backend)
                    recovered = tri.triangulate_point_robust(*pixels)
                    self.assertIsNotNone(recovered,tri.last_error)
                    np.testing.assert_allclose(recovered,point*1000,atol=1e-5)
