"""Deterministic controls for the diagnostic. No dataset access."""
import unittest
from importlib.util import find_spec
import numpy as np
from tools.kitti_attrition import associate, connectivity
from tools.kitti_attrition_capture import snapshot
from tests.test_local_mapping import scene, tracks
from visual_slam.local_mapping import LocalMap, MapConfig
from visual_slam.local_ba import LocalBundleAdjuster
from dataclasses import asdict


class Attrition(unittest.TestCase):
    @unittest.skipUnless(find_spec('gtsam'), 'GTSAM unavailable')
    def test_capacity_release_is_after_seed_attempt(self):
        # Six stable points, two departing points, two genuine new observations.
        rig,p,_=scene()
        I=np.eye(4)
        m=LocalMap(rig,0,MapConfig(max_landmarks=8,window_size=2,max_frame_gap=1))
        ba=LocalBundleAdjuster()
        t=tracks(rig,p[:8],I,I)
        first=m.consume(0,1,0,1,I,t[:6]+t[6:],ba)
        self.assertTrue(first['ba']['committed'])
        # Two losses at frame 2, then oldest remaining observations age out at 3.
        for j in (2,3):
            fresh=tracks(rig,np.vstack([p[:6],p[8:10]]),I,I,j)
            r=m.consume(j-1,j,j-1,j,I,fresh,ba)
            self.assertEqual(r['association_counts']['seed_rejections']['capacity'],2)
            self.assertTrue(r['ba']['committed'])
        self.assertEqual(m.landmarks[6].state,'retired')
        self.assertEqual(m.landmarks[7].state,'retired')
        self.assertEqual(r['active_landmarks'],6)
        self.assertEqual(m.landmarks[0].state,'active')
        self.assertEqual(set(m.landmarks[0].observations),{0,1,2,3})
        self.assertEqual(connectivity(snapshot(m)),({2:6},6,12))
        self.assertTrue(all(m.keyframes[k].observations[0] is o
                            for k,o in m.landmarks[0].observations.items()))
        # Original policy can admit those points at a later promotion.
        r=m.consume(3,4,3,4,I,tracks(rig,np.vstack([p[:6],p[8:10]]),I,I,4),ba)
        self.assertEqual(r['association_counts']['new_landmarks'],2)
        self.assertEqual(connectivity(snapshot(m)),({3:6},6,14))

    def test_fresh_ids_and_stale_ids(self):
        rig,p,T=scene()
        row=asdict(tracks(rig,p[:1],T[0],T[1],3)[0])
        prior={17:row['source_pixels']}
        stale=dict(row,source_feature=17,source_pixels=row['source_pixels']+5)
        live,events=associate(rig,T[1],{17:p[0]},prior,[stale,row,row])
        self.assertEqual(set(live),{17})
        self.assertEqual([e['status'] for e in events],
                         ['no_prior','transfer','duplicate_target_pixels'])
        live,events=associate(rig,T[1],{},dict(prior,**{'other':row['source_pixels']}),[row])
        self.assertFalse(live)
        self.assertEqual(events[0]['status'],'ambiguous')

    @unittest.skipUnless(find_spec('gtsam'), 'GTSAM unavailable')
    def test_shared_not_total_and_empty_no_promotion(self):
        rig,p,T=scene()
        m=LocalMap(rig,0,MapConfig(max_frame_gap=1))
        ba=LocalBundleAdjuster()
        m.consume(0,1,0,1,T[1],tracks(rig,p[:8],T[0],T[1]),ba)
        r=m.consume(1,2,1,2,np.linalg.solve(T[1],T[2]),
                    tracks(rig,np.vstack([p[:4],p[8:20]]),T[1],T[2],1),ba)
        self.assertEqual(connectivity(snapshot(m))[1],4)
        self.assertEqual(r['ba']['status'],'insufficient_shared_support')
        self.assertFalse(r['ba']['committed'])
        previous=list(m.window)
        m.consume(2,3,2,3,np.eye(4),[],ba)
        self.assertEqual(previous,list(m.window))
