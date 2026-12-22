"""Exercise real PnP, observation transfer and BA with synthetic stereo."""
import unittest
from importlib.util import find_spec
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
import cv2
from tests import test_kitti_recovery as fixtures
from visual_slam.local_mapping import StereoMappingPipeline, MapConfig
from visual_slam.local_ba import LocalBundleAdjuster


class Integration(unittest.TestCase):
    def setUp(self):
        c = self.c = fixtures.Recovery()
        c.setUp()
        self.addCleanup(c.doCleanups)
        self.vo = c.make(pnp_recovery=True)
        self.pipe = StereoMappingPipeline(self.vo, MapConfig(max_frame_gap=1), LocalBundleAdjuster())

    def edge(self, i, recover, mapped=True, invalid=False):
        c, vo = self.c, self.vo
        x = c.x + [0, 0, -i*.25]
        y = x - [0, 0, .25]
        n = len(x)
        # Target left IDs reversed, stereo match order shifted independently.
        ids = np.roll(np.arange(n), 4)
        tri = [(x*1000, [(j,j) for j in range(n)]),
               (y[ids]*1000, [(n-1-j,j) for j in ids])]
        vo.temporal_matcher.match_temporal_features_smart = lambda *a: [
            SimpleNamespace(queryIdx=j,trainIdx=n-1-j,distance=1.) for j in range(n)]
        f = vo.correspondence_finder
        gate = f._remove_statistical_outliers_by_indices
        def reject(*args):
            f.last_rigid_summary = dict(status='rejected_estimate')
            return []
        np.random.seed(42)
        cv2.setRNGSeed(42)
        with patch.object(vo,'triangulate_stereo_points',side_effect=tri), \
             patch.object(f,'_remove_statistical_outliers_by_indices',
                          side_effect=reject if recover else gate), \
             patch('builtins.open',side_effect=AssertionError('file read')):
            return (self.pipe if mapped else vo).process_frame_pair(
                x,x-[.537,0,0],y[::-1],y-[5 if invalid else .537,0,0],
                frame_info=dict(frame_t_number=i,frame_t1_number=i+1,
                                frame_t_timestamp_ns=i*100,frame_t1_timestamp_ns=(i+1)*100))

    @unittest.skipUnless(find_spec('gtsam'), 'GTSAM unavailable')
    def test_native_recovery_native(self):
        for i in range(3):
            row = self.edge(i,i==1)
            v, m = row['vo'], row['mapping']
            self.assertEqual(v['recovery']['accepted'],i==1)
            self.assertTrue(v['success'])
            self.assertEqual(len(v.get('mapping_tracks',[])),60)
            for t in v['mapping_tracks']:
                self.assertEqual(t.target_feature,59-t.source_feature)
                np.testing.assert_allclose(t.target_point,self.c.x[t.source_feature]-[0,0,(i+1)*.25])
            self.assertTrue(m['ba']['committed'],m)
            self.assertGreater(m['ba']['stereo_observations'],60)
            np.testing.assert_allclose(m['pose'][:3,3],[0,0,(i+1)*.25],atol=1e-6)
        local = self.pipe.current
        np.testing.assert_allclose(local.keyframes[0].pose,np.eye(4),atol=1e-10)
        self.assertEqual(local.keyframes[2].timestamp_ns,200)
        self.assertGreater(sum(len(p.observations)==4 for p in local.landmarks.values()),40)

    def test_bad_right_pixels_do_not_reuse_previous_observations(self):
        self.edge(0,False)
        r = self.edge(1,True,invalid=True)
        self.assertTrue(r['vo']['recovery']['accepted'])
        self.assertEqual(r['vo']['mapping_tracks'],[])
        self.assertIsNone(r['mapping']['keyframe_id'])
        self.assertFalse(self.pipe.current.previous_tracks)

    def test_no_initial_empty_anchor(self):
        r=self.edge(0,True,invalid=True)
        self.assertTrue(r['vo']['success'])
        self.assertFalse(self.pipe.current.window)

    def test_pure_recovery_equivalence(self):
        self.vo.export_mapping_data=False
        pure=self.edge(0,True,False)
        self.assertNotIn('mapping_tracks',pure)
        self.vo.export_mapping_data=True
        self.vo=self.c.make(pnp_recovery=True,export_mapping_data=True)
        mapped=self.edge(0,True,False)
        np.testing.assert_array_equal(pure["transformation_matrix"],mapped["transformation_matrix"])
        self.assertTrue(mapped['mapping_tracks'])

    def test_ambiguous_stale_and_malformed_rows(self):
        from visual_slam.local_mapping import recovered_tracks
        x=self.c.x[:1]
        left=[SimpleNamespace(pt=(x@self.c.K.T)[0,:2]/x[0,2])]
        right=[SimpleNamespace(pt=((x-[.537,0,0])@self.c.K.T)[0,:2]/x[0,2])]
        item=dict(left_idx_t=0,left_idx_t1=0,kp_t_pt=left[0].pt,kp_t1_pt=left[0].pt)
        def export(info,source=x,target=x):
            return recovered_tracks(self.vo,source*1000,info,range(len(info)),x*1000,
                target*1000,[(0,0)],[(0,0)],left,right,left,right)
        self.assertEqual(len(export([item])),1)
        self.assertFalse(export([item,item]))
        self.assertFalse(export([dict(item,left_idx_t1=-1)]))
        self.assertFalse(export([dict(item,kp_t1_pt=(1,2))]))
        self.assertFalse(export([item],source=x+1))
        self.assertFalse(export([item],target=-x))
        self.assertFalse(export([item],target=x*np.nan))
