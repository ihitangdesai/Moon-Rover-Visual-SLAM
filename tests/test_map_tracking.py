"""Known-map tracking truth, held-out checks and independent selection policies."""
import copy
import unittest
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
from tests.test_local_mapping import scene,tracks,map_scene
from visual_slam.local_mapping import LocalMap,MapConfig
from visual_slam.map_tracking import estimate_map_pose,balanced_tracks,keyframe_decision


class MapTrackingTests(unittest.TestCase):
    def prepared(self):
        rig,p,T=scene();m=LocalMap(rig,0,MapConfig(max_landmarks=80))
        m.consume(0,1,0,1,np.linalg.inv(T[0])@T[1],tracks(rig,p,T[0],T[1],0))
        return m,p,T

    def test_absolute_pose_recovery_independent_of_vo_prediction(self):
        m,p,T=self.prepared();obs=tracks(m.rig,p,T[1],T[2],1)
        r=estimate_map_pose(m,obs);self.assertTrue(r['accepted'],r)
        np.testing.assert_allclose(r['pose'],T[2],atol=1e-6)
        m.config.map_tracking=True
        result=m.consume(1,2,1,2,np.eye(4),obs)
        self.assertTrue(result['map_tracking']['accepted'])
        np.testing.assert_allclose(m.current_pose,T[2],atol=1e-6)

    def test_noisy_observations_approach_independent_truth(self):
        m,p,T=self.prepared();obs=tracks(m.rig,p,T[1],T[2],1);rng=np.random.default_rng(7)
        for t in obs:t.target_pixels+=rng.normal(0,.15,(2,2))
        r=estimate_map_pose(m,obs);self.assertTrue(r['accepted'],r)
        self.assertLess(np.linalg.norm(r['pose'][:3,3]-T[2][:3,3]),.02)
        self.assertLess(Rotation.from_matrix(T[2][:3,:3].T@r['pose'][:3,:3]).magnitude(),.005)

    def test_uncertainty_uses_only_pixels_fitted_by_pnp(self):
        m,p,T=self.prepared();r=estimate_map_pose(m,tracks(m.rig,p,T[1],T[2],1));self.assertTrue(r['accepted'])
        C=np.linalg.inv(r['pose']);q=np.array([(C@np.r_[m.landmarks[i].position,1])[:3] for i in r['landmark_ids']])
        depth=np.median(q[:,2]);K=m.rig.left_K;J=[]
        for x,y,z in q:
            projection=np.array([[K[0,0]/z,K[0,1]/z,-(K[0,0]*x+K[0,1]*y)/z**2],[0,K[1,1]/z,-K[1,1]*y/z**2]])
            cross=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
            J.append(projection@np.c_[cross,-depth*np.eye(3)])
        J=np.concatenate(J);std=np.sqrt(np.diag(np.linalg.inv(J.T@J)))
        np.testing.assert_allclose(r['conditional_rotation_std_deg'],np.degrees(std[:3]),rtol=1e-5)
        np.testing.assert_allclose(r['conditional_translation_std_m'],std[3:]*depth,rtol=1e-5)

    def test_stationary_translation_rotation_and_combined(self):
        m,p,T=self.prepared()
        for v,t in [([0,0,0],[0,0,0]),([0,0,0],[.1,.05,.1]),([.03,-.04,.02],[0,0,0]),([.02,.03,0],[.2,.1,0])]:
            D=np.eye(4);D[:3,:3]=Rotation.from_rotvec(v).as_matrix();D[:3,3]=t;B=T[1]@D
            r=estimate_map_pose(m,tracks(m.rig,p,T[1],B,1));self.assertTrue(r['accepted'],r)
            np.testing.assert_allclose(r['pose'],B,atol=1e-6)

    def test_duplicates_do_not_inflate_support(self):
        m,p,T=self.prepared();obs=tracks(m.rig,p,T[1],T[2],1)[:10]
        r=estimate_map_pose(m,obs*10);self.assertFalse(r['accepted']);self.assertEqual(r['independent_candidates'],10)

    def test_withheld_observations_are_not_fit(self):
        m,p,T=self.prepared();obs=tracks(m.rig,p,T[1],T[2],1)
        order=sorted(range(len(obs)),key=lambda i:(obs[i].target_pixels[0,0],obs[i].target_pixels[0,1],i))
        # Right pixels do not change sorting or PnP, but must reject validation.
        for i in order[::5]:obs[i].target_pixels[1]+=[20,0]
        r=estimate_map_pose(m,obs);self.assertFalse(r['accepted']);self.assertEqual(r['reason'],'withheld_observations_rejected')

    def test_outliers_in_fit_rejected_by_robust_estimation(self):
        m,p,T=self.prepared();obs=tracks(m.rig,p,T[1],T[2],1)
        # Corrupt two fit points' vertical coordinates without changing x sort.
        order=sorted(range(len(obs)),key=lambda i:obs[i].target_pixels[0,0])
        for i in (order[1],order[6]):obs[i].target_pixels[:,1]+=40
        r=estimate_map_pose(m,obs);self.assertTrue(r['accepted'],r)
        np.testing.assert_allclose(r['pose'],T[2],atol=1e-6)

    def test_rejection_falls_back_to_measured_vo(self):
        m,p,T=self.prepared();m.config.map_tracking=True;D=np.linalg.inv(T[1])@T[2]
        r=m.consume(1,2,1,2,D,tracks(m.rig,p,T[1],T[2],1)[:5])
        self.assertFalse(r['map_tracking']['accepted']);np.testing.assert_allclose(m.current_pose,T[2],atol=1e-12)

    def test_geometric_keyframes_do_not_promote_stationary_age(self):
        rig,p,T=scene();m=LocalMap(rig,0,MapConfig(geometric_keyframes=True,max_landmarks=80))
        for i in range(12):m.consume(i,i+1,i,i+1,np.eye(4),tracks(rig,p,np.eye(4),np.eye(4),i))
        self.assertEqual(len(m.keyframes),1)

    def test_geometric_keyframes_promote_turn_and_depleted_support(self):
        m,p,T=self.prepared();m.current_pose[:3,:3]=Rotation.from_rotvec([0,.1,0]).as_matrix()
        yes,why=keyframe_decision(m,m.previous_tracks);self.assertTrue(yes);self.assertIn('rotation',why['reasons'])
        yes,why=keyframe_decision(m,{});self.assertTrue(yes);self.assertIn('coverage',why['reasons'])

    def test_balanced_seeding_order_is_deterministic_and_spread(self):
        rig,p,T=scene();obs=tracks(rig,p,T[0],T[1]);a=balanced_tracks(rig,obs,True);b=balanced_tracks(rig,list(reversed(obs)),True)
        self.assertEqual([x.source_feature for x in a],[x.source_feature for x in b])
        uv=np.array([x.source_pixels[0] for x in a[:8]])
        self.assertGreater(np.ptp(uv[:,0]),100);self.assertGreater(np.ptp(uv[:,1]),50)

    def test_tracking_has_no_map_mutation_on_failure(self):
        m,p,T=self.prepared();before=copy.deepcopy(m)
        with patch('visual_slam.map_tracking.cv2.solvePnP',side_effect=ValueError('failure')):
            r=estimate_map_pose(m,tracks(m.rig,p,T[1],T[2],1))
        self.assertFalse(r['accepted']);np.testing.assert_array_equal(m.current_pose,before.current_pose)
        for i in m.landmarks:np.testing.assert_array_equal(m.landmarks[i].position,before.landmarks[i].position)

    def test_degenerate_landmarks_reject(self):
        m,p,T=self.prepared()
        for i,lm in m.landmarks.items():lm.position=np.array([i*.1,0,6.])
        r=estimate_map_pose(m,tracks(m.rig,p,T[1],T[2],1))
        self.assertFalse(r['accepted']);self.assertEqual(r['reason'],'degenerate_map_geometry')

    def test_clustered_image_support_rejects(self):
        rig,_,T=scene();rng=np.random.default_rng(19)
        p=rng.uniform([.01,.01,5.9],[.12,.12,6.1],(40,3))
        m=LocalMap(rig,0,MapConfig(max_landmarks=80,duplicate_pixels=.01))
        m.consume(0,1,0,1,np.eye(4),tracks(rig,p,np.eye(4),np.eye(4)))
        r=estimate_map_pose(m,tracks(rig,p,np.eye(4),np.eye(4),1))
        self.assertFalse(r['accepted']);self.assertEqual(r['reason'],'poor_spatial_coverage')

    def test_balanced_creation_and_window_changes_preserve_identities(self):
        rig,p,T=scene();m=LocalMap(rig,0,MapConfig(window_size=3,max_landmarks=80,map_tracking=True,balanced_seeding=True,geometric_keyframes=True))
        A=np.eye(4)
        for i in range(8):
            B=np.eye(4);B[:3,:3]=Rotation.from_rotvec([0,.06*(i+1),0]).as_matrix()
            r=m.consume(i,i+1,i,i+1,np.linalg.inv(A)@B,tracks(rig,p,A,B,i))
            self.assertTrue(r['map_tracking']['accepted'],r['map_tracking']);A=B
        self.assertEqual(len(m.landmarks),len(p));self.assertEqual(len(m.window),3)
        for lm in m.landmarks.values():self.assertEqual(lm.tracked_frames,9)
        np.testing.assert_allclose(m.current_pose,A,atol=1e-6)

    def test_optimized_map_is_used_by_subsequent_tracking(self):
        try:import gtsam
        except ImportError:self.skipTest('GTSAM unavailable')
        from visual_slam.local_ba import LocalBundleAdjuster
        m,p,T=map_scene(True);r=LocalBundleAdjuster().optimize(m);self.assertTrue(r['committed'])
        D=np.eye(4);D[:3,3]=[.1,0,0];B=T[2]@D
        obs=tracks(m.rig,p,T[2],B,2);r=estimate_map_pose(m,obs)
        self.assertTrue(r['accepted'],r);self.assertLess(np.linalg.norm(r['pose'][:3,3]-B[:3,3]),.02)


if __name__=='__main__':unittest.main()
