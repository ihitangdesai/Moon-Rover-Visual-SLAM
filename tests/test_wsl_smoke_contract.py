"""Synthetic checks for the frozen smoke report."""
import unittest
import subprocess
import sys
import numpy as np
from scipy.spatial.transform import Rotation
from tools.kitti_wsl_score import score
from tests.test_local_mapping import scene, tracks, gtsam
from visual_slam.local_mapping import LocalMap, MapConfig
from visual_slam.local_ba import LocalBundleAdjuster


class SmokeContract(unittest.TestCase):
    def test_no_implicit_place_recognition(self):
        subprocess.run([sys.executable,'-c',
            'import sys,visual_slam.local_mapping,visual_slam.local_ba; '
            'assert "sklearn" not in sys.modules and "visual_slam.place_recognition" not in sys.modules'],
            check=True)

    def test_prefix_and_rotation_units(self):
        gt=np.repeat(np.eye(4)[None],3,axis=0)
        gt[1:,2,3]=[1,2]
        estimate=gt[:2].copy()
        estimate[1,2,3]+=.01
        estimate[1,:3,:3]=Rotation.from_euler("x",1,degrees=True).as_matrix()
        metrics,*_=score(estimate,gt)
        self.assertEqual(metrics["edges"],1)
        self.assertAlmostEqual(metrics["rpe_mm"],10)
        self.assertAlmostEqual(metrics["rpe_deg"],1)
        self.assertAlmostEqual(metrics["ate_m"],.01/np.sqrt(2))

    @unittest.skipIf(gtsam is None,'GTSAM unavailable')
    def test_new_seeds_cannot_replace_cross_frame_support(self):
        rig,p,T=scene()
        m=LocalMap(rig,0,MapConfig(max_frame_gap=1))
        backend=LocalBundleAdjuster()
        r=m.consume(0,1,0,1,T[1],tracks(rig,p,T[0],T[1]),backend)
        self.assertTrue(r['ba']['committed'])
        # Four shared points plus a new cloud. New points have only one observer.
        q=np.vstack([p[:4],p[4:]+[5,0,0]])
        before=m.current_pose.copy()
        step=np.linalg.solve(T[1],T[2])
        r=m.consume(1,2,1,2,step,tracks(rig,q,T[1],T[2],1),backend)
        self.assertGreater(r['tracked_landmarks'],6)
        self.assertEqual(r['ba']['status'],'insufficient_shared_support')
        self.assertFalse(r['ba']['committed'])
        np.testing.assert_allclose(m.current_pose,before@step,atol=1e-10)
