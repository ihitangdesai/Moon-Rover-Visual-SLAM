"""Opt-in window accounting, live optimization and transaction controls."""
import unittest
from unittest.mock import patch
import numpy as np
from tests.test_local_mapping import scene, tracks, gtsam
from tests import test_recovered_map
from visual_slam.local_mapping import LocalMap, MapConfig
from visual_slam.local_ba import LocalBundleAdjuster
from tools.kitti_attrition import connectivity
from tools.kitti_attrition_capture import snapshot

I = np.eye(4)


class Eviction(unittest.TestCase):
    def make(self, enabled=True):
        self.rig, self.p, _ = scene()
        cfg = MapConfig(window_size=2, max_landmarks=8, max_frame_gap=1,
                        eviction_aware_seeding=enabled)
        m = LocalMap(self.rig, 0, cfg)
        self.advance(m, 1, range(8))
        self.advance(m, 2, range(6))
        return m

    def advance(self, m, j, ids, backend=None):
        observations = tracks(m.rig,self.p[list(ids)],I,I,j)
        return m.consume(j-1,j,j-1,j,I,observations,backend)

    def test_saturation_and_order(self):
        self.assertFalse(MapConfig().eviction_aware_seeding)
        for enabled in [False,True]:
            m=self.make(enabled)
            self.assertEqual(len(m.landmarks),8)
            # 6 and 7 are leaving. A duplicate of 6 cannot reclaim a new ID.
            r=self.advance(m,3,[*range(6),6,8,9,10])
            self.assertEqual(r['active_landmarks'],8 if enabled else 6)
            self.assertEqual(r['association_counts']['new_landmarks'],2 if enabled else 0)
            if enabled:
                self.assertEqual(r['association_counts']['expiring_ids'],[6,7])
                self.assertEqual(r['association_counts']['seed_rejections'],
                                 dict(duplicate_landmark=1,capacity=1))
            for j in (6,7):
                self.assertEqual(m.landmarks[j].state,'retired')
                self.assertEqual(set(m.landmarks[j].observations),{0,1})
                self.assertIs(m.keyframes[1].observations[j],m.landmarks[j].observations[1])
            self.assertEqual(connectivity(snapshot(m))[1],6)
            self.assertFalse(m._expiring(set(range(6))))

    def test_transfer_and_surviving_reference_protection(self):
        m=self.make()
        self.assertEqual(m._expiring({6}),{7})
        self.assertEqual(m._expiring(set()),{6,7})
        self.assertEqual(m._expiring({6,7}),set())
        self.assertEqual(m.landmarks[6].state,'active')
        self.assertEqual(self.advance(m,3,[])['keyframe_id'],None)
        self.assertEqual(list(m.window),[1,2])

    def test_no_double_capacity_with_dormant_policy(self):
        rig,_,_=scene()
        with self.assertRaises(ValueError):
            LocalMap(rig,0,MapConfig(eviction_aware_seeding=True,stable_lifecycle=True))

    def test_exceptions_leave_live_objects_untouched(self):
        for where in ['insert','backend']:
            m=self.make()
            old=m.keyframes[1]
            original=LocalMap._add_keyframe
            def insert(*args):
                k=original(*args)
                if where=='insert':
                    raise RuntimeError('insert')
                return k
            class Broken:
                def optimize(self,local):
                    local.landmarks[0].position[:]=0
                    raise RuntimeError('backend')
            with patch.object(LocalMap,'_add_keyframe',insert),self.assertRaisesRegex(RuntimeError,where):
                self.advance(m,3,[*range(6),8,9],Broken())
            self.assertIs(m.keyframes[1],old)
            self.assertEqual(m.last_image_id,2)
            self.assertEqual(m._next_landmark,8)
            self.assertEqual(m.landmarks[7].state,'active')
            np.testing.assert_array_equal(m.landmarks[0].position,self.p[0])

    def test_real_cap_200(self):
        m=self.make()
        self.p=np.array([[x,y,10.] for x in np.linspace(-3,3,25) for y in np.linspace(-2,2,12)])
        m=LocalMap(self.rig,0,MapConfig(eviction_aware_seeding=True,max_frame_gap=1))
        for j in range(1,9):
            ids=range(200) if j==1 else [*range(100),*range(200,300)]
            r=self.advance(m,j,ids)
            self.assertEqual(r['active_landmarks'],200)
        self.assertEqual(len(m.landmarks),300)
        self.assertEqual(m._next_landmark,300)

    @unittest.skipIf(gtsam is None,'GTSAM unavailable')
    def test_graph_and_gauge(self):
        for n in (4,6):
            m=self.make()
            r=self.advance(m,3,[*range(n),8,9],LocalBundleAdjuster())
            self.assertEqual(connectivity(snapshot(m))[1],n)
            self.assertEqual(r['ba']['committed'],n==6)
            if n==4:
                self.assertEqual(r['ba']['status'],'insufficient_shared_support')
            np.testing.assert_allclose(m.keyframes[2].pose,I,atol=1e-10)
            self.assertEqual(m.last_image_id,3)
            self.assertEqual(r['active_landmarks'],8)

    @unittest.skipIf(gtsam is None,'GTSAM unavailable')
    def test_native_recovery_and_duplicates(self):
        case=test_recovered_map.Integration()
        case.setUp()
        self.addCleanup(case.doCleanups)
        case.pipe.config.eviction_aware_seeding=True
        case.test_native_recovery_native()
        case.test_ambiguous_stale_and_malformed_rows()
