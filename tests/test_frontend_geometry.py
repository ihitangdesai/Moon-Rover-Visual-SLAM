"""Independent rigid-scene counterexamples to displacement-vector filtering."""
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from visual_slam.correspondence_validation import Enhanced3DCorrespondenceFinder
from tests.test_vo_correctness import estimator


class RigidScenePrefilterTests(unittest.TestCase):
    def setUp(self):
        self.solver=estimator()
        self.finder=Enhanced3DCorrespondenceFinder(None,rigid_estimator=lambda a,b:
            self.solver.estimate_pose_change_robust(a,b,rng=np.random.default_rng(42)))
        self.points=np.array([[x,y,z] for z in (4.,6.,9.) for x in (-2.,-1.,1.,2.) for y in (-2.,-1.,1.,2.)])*1000

    def check_clean_motion(self,R,t):
        target=self.points@R.T+t
        correspondences=list(zip(self.points,target))
        indices=list(range(len(self.points)))
        accepted=self.finder._remove_statistical_outliers_by_indices(correspondences,indices)
        self.assertEqual(accepted,indices,'Exact rigid correspondences must not be rejected because raw motion directions differ')

    def test_stationary_clean_points_all_retained(self):
        self.check_clean_motion(np.eye(3),np.zeros(3))

    def test_clean_rotation_about_each_axis(self):
        for axis in np.eye(3):
            with self.subTest(axis=axis):
                self.check_clean_motion(Rotation.from_rotvec(axis*.15).as_matrix(),np.zeros(3))

    def test_clean_translation_and_combined_motion(self):
        self.check_clean_motion(np.eye(3),np.array([100.,0,0]))
        self.check_clean_motion(Rotation.from_rotvec([.1,-.05,.08]).as_matrix(),np.array([100.,20.,-30.]))

    def test_asymmetric_clean_roll_scene(self):
        self.points=np.random.default_rng(7).uniform([-2000,-2000,4000],[2000,2000,9000],(100,3))
        self.check_clean_motion(Rotation.from_rotvec([0,0,.15]).as_matrix(),np.zeros(3))

    def test_rigid_outliers_are_not_blindly_accepted(self):
        target=self.points+[100.,0,0]
        target[:12]+=[0,10000.,0]
        ids=self.finder._remove_statistical_outliers_by_indices(list(zip(self.points,target)),list(range(len(target))))
        self.assertEqual(ids,list(range(12,len(target))))

    def test_invalid_consensus_does_not_revive_descriptor_matches(self):
        from types import SimpleNamespace
        self.finder.params=SimpleNamespace(get_param=lambda name:100000.)
        self.finder.rigid_estimator=lambda *a:(None,None,{'status':'rejected_estimate'})
        pairs=list(zip(self.points,self.points))
        info=[{'descriptor_distance':0.} for _ in pairs]
        result=self.finder._validate_correspondences_complete_3stage(pairs,info,None,None)
        self.assertEqual(result,([],[]))

    def test_local_rng_preserves_global_random_stream(self):
        np.random.seed(123);expected=np.random.random(5)
        np.random.seed(123)
        self.check_clean_motion(np.eye(3),np.zeros(3))
        np.testing.assert_array_equal(np.random.random(5),expected)

    def test_full_finder_does_not_relax_failed_rigid_consensus(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        self.finder.params=SimpleNamespace(get_param=lambda name:100000.)
        self.finder.rigid_estimator=lambda *a:(None,None,{'status':'rejected_estimate'})
        pts=self.points[:8];kp=[SimpleNamespace(pt=(float(i),float(i))) for i in range(8)]
        matches=[SimpleNamespace(queryIdx=i,trainIdx=i,distance=0.) for i in range(8)]
        with patch.object(self.finder,'_relaxed_correspondence_finding',side_effect=AssertionError('Rejected geometry revived')):
            result=self.finder.find_3d_correspondences(matches,kp,None,kp,None,pts,[(i,i) for i in range(8)],pts,[(i,i) for i in range(8)])
        self.assertEqual(result,([],[],[]))
