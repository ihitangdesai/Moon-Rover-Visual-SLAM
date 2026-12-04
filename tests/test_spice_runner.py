"""Smoke diagnostics must preserve support, scale and resource boundaries."""
import os
import unittest
import cv2
import numpy as np
from tools.run_spice_smoke import stereo_diagnostics,budget_reason,process_memory


class SmokeInstrumentation(unittest.TestCase):
    def test_projection_residuals_use_matched_indices_and_metres(self):
        k=np.array([[200.,0,320],[0,200,180],[0,0,1]])
        c=dict(P_left=np.c_[k,np.zeros(3)],P_right=np.c_[k,[-24.,0,0]])
        p=np.array([[.2,.1,3.],[-.3,-.2,4.]])
        keypoints=[]
        for P in c.values():
            h=np.c_[p,np.ones(2)]@P.T;uv=h[:,:2]/h[:,2,None]
            keypoints.append([cv2.KeyPoint(float(u),float(v),1) for u,v in uv[::-1]])
        original=p*1000;before=original.copy()
        stats,arrays=stereo_diagnostics(c,keypoints,(original,[(1,1),(0,0)]))
        np.testing.assert_array_equal(original,before)
        np.testing.assert_allclose(arrays['points_m'],p)
        self.assertEqual(stats['positive_depth'],2)
        self.assertLess(stats['P_left_residual_px']['maximum'],2e-5)
        self.assertLess(stats['P_right_residual_px']['maximum'],2e-5)

    def test_empty_support_is_not_fabricated(self):
        stats,arrays=stereo_diagnostics(dict(P_left=np.eye(3,4),P_right=np.eye(3,4)),([],[]),([],[]))
        self.assertEqual(stats['valid_points'],0)
        self.assertEqual(arrays['points_m'].shape,(0,3))

    def test_each_resource_limit_rejects(self):
        self.assertIsNone(budget_reason(599,2*1024**3-1,1024**3-1))
        self.assertIn('600',budget_reason(601,0,0))
        self.assertIn('2-GiB',budget_reason(0,2*1024**3+1,0))
        self.assertIn('1-GiB',budget_reason(0,0,1024**3+1))

    @unittest.skipUnless(os.name=='nt','Windows working-set API')
    def test_windows_memory_query_actual_process(self):
        working,peak=process_memory(os.getpid())
        self.assertGreater(working,0);self.assertGreaterEqual(peak,working)


if __name__=='__main__':unittest.main()
