"""Characterize the existing recovery-to-map boundary without a dataset or optimizer."""
import unittest
import numpy as np
from tests import test_kitti_recovery as recovery
from tests.test_local_mapping import scene, tracks
from visual_slam.local_mapping import LocalMap, StereoMappingPipeline


class RecoveryBoundary(unittest.TestCase):
    def test_export_preserves_vo_but_recovery_has_no_stereo_tracks(self):
        case = recovery.Recovery()
        case.setUp()
        self.addCleanup(case.doCleanups)
        for recovered in (False, True):
            case.points = case.noisy if recovered else case.y
            reference = case.step(case.make(pnp_recovery=True))
            vo = case.make(pnp_recovery=True)
            StereoMappingPipeline(vo)
            result = case.step(vo)
            self.assertTrue(result['success'])
            self.assertEqual(result['recovery']['accepted'],recovered)
            np.testing.assert_array_equal(reference['transformation_matrix'],result['transformation_matrix'])
            self.assertNotIn('mapping_error',result)
            if recovered:
                self.assertNotIn('mapping_tracks',result)
            else:
                self.assertEqual(len(result['mapping_tracks']),60)

    def test_missing_tracks_break_the_graph_without_breaking_vo(self):
        rig,points,T = scene()
        m = LocalMap(rig,0)
        first = m.consume(0,1,0,1,T[1],tracks(rig,points,T[0],T[1]))
        self.assertGreaterEqual(first['tracked_landmarks'],6)
        step = np.linalg.solve(T[1],T[2])
        second = m.consume(1,2,1,2,step,[])
        np.testing.assert_allclose(second['pose'],T[2],atol=1e-12)
        self.assertEqual(second['status'],'insufficient_map_support')
        self.assertEqual(m.previous_tracks,{})
        self.assertEqual(m.keyframes[second['keyframe_id']].observations,{})
        self.assertIn(second['keyframe_id'],m.window)
        self.assertEqual(len(m.frames),3)
