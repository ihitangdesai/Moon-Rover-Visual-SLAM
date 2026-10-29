"""Lifecycle starvation, reduced BA information and atomic acceptance tests."""
import copy,unittest
import numpy as np
from scipy.spatial.transform import Rotation
from tests.test_local_mapping import scene,tracks,map_scene
from visual_slam.local_mapping import LocalMap,MapConfig
from visual_slam.local_ba import LocalBundleAdjuster
from visual_slam.ba_information import projection_jacobians,reduced_pose_information
try:import gtsam
except ImportError:gtsam=None


class LifecycleTests(unittest.TestCase):
    def test_200_graph_landmarks_37_tracked_do_not_block_replacement(self):
        rig,_,_=scene();p=np.array([[x,y,6.] for x in np.linspace(-2,2,20) for y in np.linspace(-1,1,10)])
        config=MapConfig(max_frame_gap=1,max_landmarks=200);config.stable_lifecycle=True
        m=LocalMap(rig,0,config);I=np.eye(4);m.consume(0,1,0,1,I,tracks(rig,p,I,I))
        old=tracks(rig,p,I,I,1)[:37];new=tracks(rig,p[:163]+[5,0,0],I,I,1)
        for i,t in enumerate(new):t.source_feature=10000+i;t.target_feature=20000+i
        legacy=copy.deepcopy(m);legacy.config.stable_lifecycle=False
        self.assertEqual(legacy.consume(1,2,1,2,I,old+new)['tracked_landmarks'],37)
        result=m.consume(1,2,1,2,I,old+new)
        self.assertEqual(result['tracked_landmarks'],200)
        self.assertEqual(len(m.landmarks),363)
        self.assertEqual(sum(l.tracking_state=='dormant' for l in m.landmarks.values()),163)
        for i in range(200):self.assertIn(0,m.landmarks[i].observations)
        self.assertEqual(set(lm for lm,uv in m.previous_tracks.values())&set(range(200)),set(range(37)))

    def test_dormant_identity_is_not_reseeded_or_deleted(self):
        rig,p,_=scene();cfg=MapConfig(max_frame_gap=1,max_landmarks=40,stable_lifecycle=True)
        m=LocalMap(rig,0,cfg);I=np.eye(4);m.consume(0,1,0,1,I,tracks(rig,p,I,I))
        m.consume(1,2,1,2,I,tracks(rig,p,I,I,1)[:20])
        self.assertEqual(m.landmarks[30].tracking_state,'dormant')
        self.assertIsNone(m._seed(p[30],rig.project(I,p[30]),I))
        self.assertEqual(len(m.landmarks),40)

    def test_graph_window_bound_and_archival_identity(self):
        rig,p,_=scene();m=LocalMap(rig,0,MapConfig(max_frame_gap=1,max_landmarks=40,window_size=3,stable_lifecycle=True))
        I=np.eye(4)
        for i in range(7):
            obs=tracks(rig,p+[5*i,0,0],I,I,i)
            for j,t in enumerate(obs):t.source_feature=10000*i+j;t.target_feature=10000*(i+1)+j
            m.consume(i,i+1,i,i+1,I,obs)
            self.assertLessEqual(sum(l.state=='active' for l in m.landmarks.values()),120)
            self.assertLessEqual(sum(l.tracking_state=='eligible' for l in m.landmarks.values()),40)
        self.assertEqual(m.landmarks[0].tracking_state,'archived');self.assertIn(0,m.landmarks)

    def test_stationary_and_translation_preserve_support_with_sparse_keyframes(self):
        rig,p,_=scene()
        for step in (0.,.05):
            m=LocalMap(rig,0,MapConfig(max_landmarks=80,stable_lifecycle=True,geometric_keyframes=True));A=np.eye(4)
            for i in range(8):
                B=np.eye(4);B[0,3]=step*(i+1)
                r=m.consume(i,i+1,i,i+1,np.linalg.inv(A)@B,tracks(rig,p,A,B,i));A=B
                self.assertEqual(r['tracked_landmarks'],40);self.assertEqual(r['lifecycle_counts']['eligible'],40)
            self.assertLess(len(m.keyframes),9);np.testing.assert_allclose(m.current_pose,A,atol=1e-12)


class InformationTests(unittest.TestCase):
    def test_projection_jacobians_match_independent_finite_difference(self):
        rig,p,T=scene();eps=1e-7
        for c in (0,1):
            pixel,A,B=projection_jacobians(rig,T[1],p[0],c)
            for j in range(6):
                D=np.eye(4)
                if j<3:
                    v=np.zeros(3);v[j]=eps;D[:3,:3]=Rotation.from_rotvec(v).as_matrix()
                else:D[j-3,3]=eps
                numerical=(rig.project(T[1]@D,p[0])[c]-pixel)/eps
                np.testing.assert_allclose(A[:,j],numerical,rtol=1e-5,atol=1e-4)
            for j in range(3):
                d=np.zeros(3);d[j]=eps
                np.testing.assert_allclose(B[:,j],(rig.project(T[1],p[0]+d)[c]-pixel)/eps,rtol=1e-5,atol=1e-4)

    def test_schur_matches_full_joint_covariance(self):
        m,_,_=map_scene();poses={k:v.pose for k,v in m.keyframes.items()};points={i:l.position for i,l in m.landmarks.items()}
        obs=[o for k in m.keyframes.values() for o in k.observations.values()]
        info=reduced_pose_information(m.rig,poses,points,obs,0);self.assertTrue(info['observable'])
        scale=info['scale_m'];D=np.diag([1,1,1,scale,scale,scale]);rows=[]
        for o in obs:
            for c in (0,1):
                _,A,B=projection_jacobians(m.rig,poses[o.keyframe_id],points[o.landmark_id],c)
                J=np.zeros((2,12+3*len(points)))
                if o.keyframe_id:J[:,6*(o.keyframe_id-1):6*o.keyframe_id]=A@D
                J[:,12+3*o.landmark_id:15+3*o.landmark_id]=B;rows.append(J)
        J=np.concatenate(rows);cov=np.linalg.inv(J.T@J)
        for k in (1,2):np.testing.assert_allclose(info['poses'][k]['covariance_scaled'],cov[(k-1)*6:k*6,(k-1)*6:k*6],rtol=1e-6,atol=1e-10)
        fixed=np.linalg.inv((J[:,:12].T@J[:,:12]));self.assertGreater(np.trace(cov[:12,:12]),np.trace(fixed))

    def test_information_is_invariant_to_world_reference(self):
        m,_,_=map_scene();poses={k:v.pose for k,v in m.keyframes.items()};points={i:l.position for i,l in m.landmarks.items()};obs=[o for k in m.keyframes.values() for o in k.observations.values()]
        A=np.eye(4);A[:3,:3]=Rotation.from_rotvec([.3,-.2,.4]).as_matrix();A[:3,3]=[2,-3,5]
        before=reduced_pose_information(m.rig,poses,points,obs,0)
        after=reduced_pose_information(m.rig,{k:A@T for k,T in poses.items()},{i:(A@np.r_[p,1])[:3] for i,p in points.items()},obs,0)
        np.testing.assert_allclose(before['eigenvalues'],after['eigenvalues'],rtol=1e-6)

    @unittest.skipIf(gtsam is None,'GTSAM unavailable')
    def test_six_shared_cannot_validate_fit_and_rollback_is_atomic(self):
        m,_,_=map_scene();m.config.information_guard=True
        for o in list(m.keyframes[2].observations.values())[6:]:o.active=False
        before=copy.deepcopy(m);legacy=copy.deepcopy(m);legacy.config.information_guard=False
        self.assertTrue(LocalBundleAdjuster().optimize(legacy)['committed'])
        result=LocalBundleAdjuster().optimize(m)
        self.assertEqual(result['status'],'insufficient_validation_support');self.assertFalse(result['committed'])
        for k in m.keyframes:np.testing.assert_array_equal(m.keyframes[k].pose,before.keyframes[k].pose)
        for i,l in m.landmarks.items():
            np.testing.assert_array_equal(l.position,before.landmarks[i].position)
            for k,o in l.observations.items():self.assertEqual(o.active,before.landmarks[i].observations[k].active)

    @unittest.skipIf(gtsam is None,'GTSAM unavailable')
    def test_strong_noisy_scene_approaches_truth(self):
        m,p,T=map_scene(True);m.config.information_guard=True
        error=lambda:np.sqrt(np.mean([np.sum((l.position-p[i])**2) for i,l in m.landmarks.items()]))
        before=error();result=LocalBundleAdjuster().optimize(m)
        self.assertTrue(result['committed'],result);self.assertLess(error(),before);self.assertGreaterEqual(result['withheld_observations'],2)
        np.testing.assert_allclose(m.current_pose,m.frame_poses()[-1]['pose'],atol=1e-12)

    @unittest.skipIf(gtsam is None,'GTSAM unavailable')
    def test_withheld_bad_observations_reject_without_being_fit(self):
        m,_,_=map_scene();m.config.information_guard=True
        for i in sorted(m.keyframes[2].observations)[::5]:m.keyframes[2].observations[i].pixels[1]+=[8.,0]
        before=copy.deepcopy(m);r=LocalBundleAdjuster().optimize(m)
        self.assertEqual(r['status'],'validation_rejected',r);self.assertFalse(r['committed'])
        for k in m.keyframes:np.testing.assert_array_equal(m.keyframes[k].pose,before.keyframes[k].pose)
        for i,l in m.landmarks.items():
            np.testing.assert_array_equal(l.position,before.landmarks[i].position)
            for k,o in l.observations.items():self.assertEqual(o.active,before.landmarks[i].observations[k].active)

    @unittest.skipIf(gtsam is None,'GTSAM unavailable')
    def test_guard_allows_large_known_rotation_and_window_transitions(self):
        rig,p,_=scene();m=LocalMap(rig,0,MapConfig(max_frame_gap=1,max_landmarks=80,window_size=3,information_guard=True,stable_lifecycle=True));A=np.eye(4)
        for i in range(5):
            B=np.eye(4);B[:3,:3]=Rotation.from_rotvec([0,.15*(i+1),0]).as_matrix()
            result=m.consume(i,i+1,i,i+1,np.linalg.inv(A)@B,tracks(rig,p,A,B,i),LocalBundleAdjuster())
            self.assertTrue(result['ba']['committed'],result);np.testing.assert_allclose(m.current_pose,B,atol=1e-6);A=B
        self.assertEqual(list(m.window),[3,4,5])

    @unittest.skipIf(gtsam is None,'GTSAM unavailable')
    def test_weak_ba_information_rejected_without_mutation(self):
        rig,_,_=scene();rng=np.random.default_rng(2);p=rng.uniform([-.02,-.02,5.9],[.02,.02,6.1],(20,3))
        cfg=MapConfig(max_frame_gap=1,max_landmarks=40,duplicate_pixels=.001);cfg.information_guard=True
        m=LocalMap(rig,0,cfg);I=np.eye(4);m.consume(0,1,0,1,I,tracks(rig,p,I,I));before=copy.deepcopy(m)
        result=LocalBundleAdjuster().optimize(m)
        self.assertFalse(result['committed'],result)
        for k in m.keyframes:np.testing.assert_array_equal(m.keyframes[k].pose,before.keyframes[k].pose)
        for i,l in m.landmarks.items():np.testing.assert_array_equal(l.position,before.landmarks[i].position)
        np.testing.assert_array_equal(m.current_pose,before.current_pose)


if __name__=='__main__':unittest.main()
