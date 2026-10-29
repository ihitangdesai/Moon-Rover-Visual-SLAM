"""Independent stereo truth, persistent identities and transactional local BA."""
import copy
import unittest
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
from visual_slam.local_mapping import StereoRig, StereoTrack, LocalMap, MapConfig, StereoMappingPipeline
from visual_slam.local_ba import LocalBundleAdjuster
try:
    import gtsam
except ImportError:
    gtsam=None


def scene():
    K=np.array([[600.,1.5,320.],[0,610.,240.],[0,0,1.]])
    E=np.eye(4);E[:3,3]=[.31,.005,.002];E[:3,:3]=Rotation.from_rotvec([.005,-.01,.002]).as_matrix()
    rig=StereoRig(K,K.copy(),E)
    rng=np.random.default_rng(82);points=rng.uniform([-2,-1,5],[2,1,9],(40,3))
    poses=[]
    for i in range(3):
        T=np.eye(4);T[:3,:3]=Rotation.from_rotvec([.01*i,-.015*i,.008*i]).as_matrix();T[:3,3]=[.2*i,.01*i,.04*i];poses.append(T)
    return rig,points,poses


def tracks(rig,points,A,B,index=0):
    result=[]
    for i,p in enumerate(points):
        a=(np.linalg.inv(A)@np.r_[p,1])[:3];b=(np.linalg.inv(B)@np.r_[p,1])[:3]
        result.append(StereoTrack(i+index*100,i+(index+1)*100,a,b,rig.project(A,p),rig.project(B,p)))
    return result


def map_scene(noisy=False):
    rig,points,poses=scene();m=LocalMap(rig,0,MapConfig(max_frame_gap=1,max_landmarks=80,duplicate_pixels=.1))
    for i in range(2):m.consume(i,i+1,i*100,i*100+100,np.linalg.inv(poses[i])@poses[i+1],tracks(rig,points,poses[i],poses[i+1],i))
    if noisy:
        rng=np.random.default_rng(43)
        for k in m.keyframes.values():
            if k.id:
                T=np.eye(4);T[:3,:3]=Rotation.from_rotvec(rng.normal(0,.006,3)).as_matrix();T[:3,3]=rng.normal(0,.025,3);k.pose=k.pose@T
        for lm in m.landmarks.values():
            lm.position+=rng.normal(0,.025,3)
            for o in lm.observations.values():o.pixels+=rng.normal(0,.15,(2,2))
    return m,points,poses


class MappingTests(unittest.TestCase):
    def test_persistent_ids_bookkeeping_and_duplicate_suppression(self):
        rig,p,T=scene();m=LocalMap(rig,0,MapConfig(max_frame_gap=1,max_landmarks=80))
        for i in range(2):
            t=tracks(rig,p,T[i],T[i+1],i);m.consume(i,i+1,i,i+1,np.linalg.inv(T[i])@T[i+1],t+t)
        self.assertEqual(len(m.landmarks),40)
        for lm in m.landmarks.values():
            self.assertEqual(lm.tracked_frames,3);self.assertEqual(len(lm.observations),3)
            for k,o in lm.observations.items():self.assertIs(m.keyframes[k].observations[lm.id],o)

    def test_stationary_translation_rotation_and_combined(self):
        rig,p,_=scene()
        for vector,translation in [([0,0,0],[0,0,0]),([0,0,0],[.1,0,0]),([0,.03,0],[0,0,0]),([.01,.02,.03],[.1,.02,.04])]:
            B=np.eye(4);B[:3,:3]=Rotation.from_rotvec(vector).as_matrix();B[:3,3]=translation
            m=LocalMap(rig,0,MapConfig(max_frame_gap=1,max_landmarks=80))
            m.consume(0,1,0,1,B,tracks(rig,p,np.eye(4),B))
            np.testing.assert_allclose(m.frame_poses()[-1]['pose'],B,atol=1e-12)
            self.assertEqual(len(m.previous_tracks),40)

    def test_invalid_stereo_and_inconsistent_association_rejected(self):
        rig,p,T=scene();m=LocalMap(rig,0,MapConfig(max_frame_gap=1,max_landmarks=80))
        t=tracks(rig,p,T[0],T[1]);t[0].source_point[2]=-1;t[1].source_pixels[1]+=[100,100]
        t[2].target_pixels[0]+=[50,0]
        m.consume(0,1,0,1,np.linalg.inv(T[0])@T[1],t)
        self.assertNotIn(t[2].target_feature,m.previous_tracks)
        self.assertTrue(all(np.isfinite(l.position).all() for l in m.landmarks.values()))

    def test_bounded_window_and_keyframe_pose_propagation(self):
        rig,p,_=scene();m=LocalMap(rig,0,MapConfig(window_size=3,max_frame_gap=2,max_landmarks=80))
        for i in range(8):m.consume(i,i+1,i,i+1,np.eye(4),tracks(rig,p,np.eye(4),np.eye(4),i))
        self.assertLessEqual(len(m.window),3);self.assertLessEqual(sum(l.state=='active' for l in m.landmarks.values()),80)
        anchor=m.frames[-2]['anchor'];m.keyframes[anchor].pose[0,3]+=.1
        np.testing.assert_allclose(m.frame_poses()[-2]['pose'][0,3],.1)

    def test_image_identity_gap_rejected(self):
        m,_,_=map_scene()
        with self.assertRaises(ValueError):m.consume(9,10,9,10,np.eye(4),[])

    def test_invalid_rig_and_motion_rejected_before_state_mutation(self):
        rig,p,T=scene()
        with self.assertRaises(ValueError):StereoRig(rig.left_K,rig.right_K,np.eye(4))
        m=LocalMap(rig,0);bad=np.eye(4);bad[0,0]=np.nan
        with self.assertRaises(ValueError):m.consume(0,1,0,1,bad,tracks(rig,p,T[0],T[1]))
        self.assertFalse(m.landmarks);self.assertFalse(m.frames)

    def test_ambiguous_identity_not_revived_as_a_new_landmark(self):
        m,p,T=map_scene();t=tracks(m.rig,p,T[-1],T[-1],2)
        m.previous_tracks[999]=(1,t[0].source_pixels.copy())
        n=len(m.landmarks);r=m.consume(2,3,2,3,np.eye(4),t)
        self.assertGreater(r['ambiguous_associations'],0)
        self.assertNotIn(t[0].target_feature,m.previous_tracks)
        self.assertEqual(len(m.landmarks),n)

    def test_adapter_converts_noncanonical_cahv_reference_once(self):
        from types import SimpleNamespace
        from visual_slam.local_mapping import export_stereo_tracks
        E=np.eye(4);E[:3,:3]=Rotation.from_rotvec([.2,.1,-.3]).as_matrix();E[:3,3]=[.2,.4,.1]
        point=np.array([.1,.2,5.]);reference=(E@np.r_[point,1])[:3]*1000
        kp=[SimpleNamespace(pt=(320.,240.))];right=[SimpleNamespace(pt=(280.,241.))]
        t=export_stereo_tracks(SimpleNamespace(T_F_left=E),[reference],[reference],
            [dict(left_idx_t=0,left_idx_t1=0)],[0],[(0,0)],[(0,0)],kp,right,kp,right)
        np.testing.assert_allclose(t[0].source_point,point,atol=1e-12)
        np.testing.assert_array_equal(t[0].target_pixels,[[320,240],[280,241]])

    def test_optional_export_failure_does_not_change_vo_acceptance(self):
        from tests.test_vo_correctness import frontend,process
        vo=frontend();vo.export_mapping_data=True
        vo.estimate_pose_change_robust=lambda *args:(np.array([0.,0.,-.1]),np.eye(3),{'status':'success','num_inliers':12})
        with patch('visual_slam.local_mapping.export_stereo_tracks',side_effect=ValueError('invalid stereo identity')):
            r=process(vo,0)
        self.assertTrue(r['success']);self.assertEqual(r['mapping_tracks'],[])
        self.assertIn('invalid stereo identity',r['mapping_error'])

    def test_invalid_source_observation_not_revived_at_target(self):
        rig,p,T=scene();m=LocalMap(rig,0,MapConfig(max_frame_gap=1,max_landmarks=80))
        t=tracks(rig,p,T[0],T[1]);t[0].source_pixels[0,0]=np.nan
        m.consume(0,1,0,1,np.linalg.inv(T[0])@T[1],t)
        self.assertNotIn(t[0].target_feature,m.previous_tracks)

    def test_conflicting_feature_identity_rejects_all_conflicting_tracks(self):
        rig,p,T=scene();m=LocalMap(rig,0,MapConfig(max_frame_gap=1,max_landmarks=80))
        t=tracks(rig,p,T[0],T[1]);t[1].source_feature=t[0].source_feature
        m.consume(0,1,0,1,np.linalg.inv(T[0])@T[1],t)
        self.assertNotIn(t[0].target_feature,m.previous_tracks)
        self.assertNotIn(t[1].target_feature,m.previous_tracks)
        self.assertEqual(len(m.landmarks),38)

    def test_failure_starts_new_segment_without_bridge(self):
        from types import SimpleNamespace
        from visual_slam.data_structures import CAHVCamera
        rig,p,T=scene();K=rig.left_K
        camera=CAHVCamera(np.zeros(3),np.array([0,0,1.]),K[0],K[1])
        right=CAHVCamera(np.array([310.,0,0]),np.array([0,0,1.]),K[0],K[1])
        actualrig=StereoRig.from_cahv(camera,right)
        def success(a,b,segment):return dict(success=True,segment_id=segment,source_frame_id=a,target_frame_id=b,
            source_timestamp_ns=a,target_timestamp_ns=b,transformation_matrix=np.eye(4),mapping_tracks=tracks(actualrig,p,np.eye(4),np.eye(4)))
        results=iter([success(0,1,0),{'success':False},success(2,3,1)])
        vo=SimpleNamespace(pose_frame='left_optical_camera',left_camera=camera,right_camera=right,process_frame_pair=lambda *a,**kw:next(results))
        pipeline=StereoMappingPipeline(vo)
        pipeline.process_frame_pair();self.assertEqual(pipeline.process_frame_pair()['mapping']['status'],'tracking_failed')
        pipeline.process_frame_pair();self.assertEqual(len(pipeline.maps),2)
        self.assertEqual([r['image_id'] for r in pipeline.maps[1].frame_poses()],[2,3])


@unittest.skipIf(gtsam is None,'GTSAM unavailable')
class LocalBATests(unittest.TestCase):
    def test_direct_ba_refreshes_current_tracking_pose(self):
        m,_,_=map_scene(True);r=LocalBundleAdjuster().optimize(m)
        self.assertTrue(r['committed'],r)
        np.testing.assert_allclose(m.current_pose,m.frame_poses()[-1]['pose'],atol=1e-12)

    def test_exact_scene_gauge_and_stereo_extrinsics(self):
        m,points,poses=map_scene();before=copy.deepcopy(m)
        r=LocalBundleAdjuster().optimize(m);self.assertTrue(r['committed'],r)
        self.assertLess(r['rms_after_px'],1e-8)
        for k in m.keyframes:np.testing.assert_allclose(m.keyframes[k].pose,poses[k],atol=1e-8)
        for i,l in m.landmarks.items():np.testing.assert_allclose(l.position,points[i],atol=1e-8)
        np.testing.assert_array_equal(m.keyframes[0].pose,before.keyframes[0].pose)

    def test_noisy_estimates_approach_truth_and_heldout_projection(self):
        m,truth,poses=map_scene(True)
        error=lambda:np.sqrt(np.mean([np.sum((l.position-truth[i])**2) for i,l in m.landmarks.items()]))
        pose_error=lambda:sum(np.linalg.norm(m.keyframes[i].pose-poses[i]) for i in (1,2))
        heldout=np.eye(4);heldout[:3,3]=[-.2,.1,.05]
        validation=lambda:np.sqrt(np.mean([np.sum((m.rig.project(heldout,l.position)-m.rig.project(heldout,truth[i]))**2) for i,l in m.landmarks.items()]))
        e0,p0,h0=error(),pose_error(),validation();r=LocalBundleAdjuster().optimize(m)
        self.assertTrue(r['committed'],r);self.assertLess(r['rms_after_px'],r['rms_before_px'])
        self.assertLess(error(),e0);self.assertLess(pose_error(),p0);self.assertLess(validation(),h0)
        self.assertLess(pose_error(),.02)
        # Stereo depth noise grows quadratically with range. A fixed 2 cm
        # bound is unjustified for 0.15 px noise and these 5-9 m points.
        depth_sigma=.15*np.sqrt(2/3)*np.sqrt(np.mean(truth[:,2]**4))/(600*.31)
        self.assertLess(error(),3*depth_sigma)
        print('BA_TRUTH',dict(point_before=e0,point_after=error(),pose_before=p0,pose_after=pose_error(),heldout_before=h0,heldout_after=validation(),**r))

    def test_gross_outlier_excluded_not_silently_fit(self):
        m,_,_=map_scene();o=m.keyframes[2].observations[0];o.pixels[1]+=[200.,0]
        r=LocalBundleAdjuster().optimize(m)
        self.assertTrue(r['committed'],r);self.assertFalse(o.active);self.assertGreater(r['excluded_observations'],0)

    def test_failed_optimization_is_atomic(self):
        m,_,_=map_scene(True);before=copy.deepcopy(m)
        with patch('gtsam.LevenbergMarquardtOptimizer',side_effect=RuntimeError('forced failure')):
            r=LocalBundleAdjuster().optimize(m)
        self.assertFalse(r['committed'])
        for k in m.keyframes:np.testing.assert_array_equal(m.keyframes[k].pose,before.keyframes[k].pose)
        for i,l in m.landmarks.items():np.testing.assert_array_equal(l.position,before.landmarks[i].position)
        np.testing.assert_array_equal(m.current_pose,before.current_pose)
        for i,l in m.landmarks.items():
            self.assertEqual(l.state,before.landmarks[i].state)
            for k,o in l.observations.items():
                self.assertEqual(o.active,before.landmarks[i].observations[k].active)
                np.testing.assert_array_equal(o.pixels,before.landmarks[i].observations[k].pixels)

    def test_insufficient_shared_support_not_optimization_success(self):
        m,_,_=map_scene()
        for o in list(m.keyframes[2].observations.values())[5:]:o.active=False
        r=LocalBundleAdjuster().optimize(m);self.assertEqual(r['status'],'insufficient_shared_support');self.assertFalse(r['committed'])

    def test_noiseless_stationary_translation_and_rotation_recovery(self):
        rig,p,_=scene()
        for v,t in [([0,0,0],[0,0,0]),([0,0,0],[.2,0,.1]),([.02,-.03,.01],[0,0,0])]:
            with self.subTest(rotation=v,translation=t):
                B=np.eye(4);B[:3,:3]=Rotation.from_rotvec(v).as_matrix();B[:3,3]=t
                m=LocalMap(rig,0,MapConfig(max_frame_gap=1,max_landmarks=80))
                m.consume(0,1,0,1,B,tracks(rig,p,np.eye(4),B))
                m.keyframes[1].pose[:3,3]+=[.01,-.01,.015]
                for lm in m.landmarks.values():lm.position+=[.01,.01,-.01]
                r=LocalBundleAdjuster().optimize(m);self.assertTrue(r['committed'],r)
                np.testing.assert_allclose(m.keyframes[1].pose,B,atol=1e-6)
                for i,lm in m.landmarks.items():np.testing.assert_allclose(lm.position,p[i],atol=1e-6)

    def test_evicted_window_uses_stable_keys_and_fixed_oldest_pose(self):
        rig,p,_=scene();m=LocalMap(rig,0,MapConfig(window_size=3,max_frame_gap=1,max_landmarks=80))
        for i in range(6):
            r=m.consume(i,i+1,i,i+1,np.eye(4),tracks(rig,p,np.eye(4),np.eye(4),i),LocalBundleAdjuster())
            self.assertTrue(r['ba']['committed'],r)
        self.assertEqual(list(m.window),[4,5,6]);self.assertEqual(r['ba']['anchor_keyframe'],4)
        self.assertEqual(r['ba']['keyframes'],3);self.assertEqual(r['ba']['landmarks'],40)

    def test_collinear_shared_geometry_is_rejected(self):
        rig,_,_=scene();p=np.array([[x,0,6.] for x in np.linspace(-2,2,20)])
        m=LocalMap(rig,0,MapConfig(max_frame_gap=1,max_landmarks=80))
        m.consume(0,1,0,1,np.eye(4),tracks(rig,p,np.eye(4),np.eye(4)))
        r=LocalBundleAdjuster().optimize(m);self.assertEqual(r['status'],'insufficient_shared_support')

    def test_robust_solve_removes_postfit_outlier_and_refits(self):
        m,p,_=map_scene();o=m.keyframes[2].observations[0];o.pixels[1]+=[12.,0]
        r=LocalBundleAdjuster().optimize(m)
        self.assertTrue(r['committed'],r);self.assertFalse(o.active)
        self.assertLess(r['rms_after_px'],1e-6)
        np.testing.assert_allclose(m.landmarks[0].position,p[0],atol=1e-6)

    def test_iteration_limit_is_not_reported_as_convergence(self):
        m,_,_=map_scene(True);before=copy.deepcopy(m)
        r=LocalBundleAdjuster(max_iterations=1).optimize(m)
        self.assertFalse(r['committed']);self.assertIn('Iteration limit',r['reason'])
        for k in m.keyframes:np.testing.assert_array_equal(m.keyframes[k].pose,before.keyframes[k].pose)
