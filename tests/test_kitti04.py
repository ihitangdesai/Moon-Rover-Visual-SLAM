import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from tools.kitti04_metrics import windows, summarize, decompose, evaluate, verify_windows
from tools.run_kitti_smoke import budget_reason


def path(n=42, step=10.):
    t = np.repeat(np.eye(4)[None],n,axis=0)
    t[:,2,3] = np.arange(n)*step
    return t


def segment(t, start=0):
    return dict(start=start,end=start+len(t)-1,poses=t.tolist(),segment=start)


class Sequence04(unittest.TestCase):
    def test_strict_end_stride_and_exact(self):
        gt = path()
        w = windows(gt,[segment(gt)])
        self.assertEqual([(r['start'],r['end']) for r in w if r['length']==100],
                         [(0,11),(10,21),(20,31),(30,41)])
        self.assertEqual(sum(r['translation_pct']+r['rotation_deg_m'] for r in w),0.)
        self.assertEqual(summarize(w)[400]['valid'],1)
        self.assertIsNone(summarize(w)[500]['translation_pct'])

    def test_scale_error_uses_nominal_length(self):
        row = windows(path(),[segment(path(step=9))])[0]
        self.assertEqual(row['actual_m'],110)
        self.assertAlmostEqual(row['translation_pct'],11)

    def test_noncommuting_rotations(self):
        gt,vo = path(),path()
        gt[11,:3,:3] = Rotation.from_euler('x',90,degrees=True).as_matrix()
        vo[11,:3,:3] = Rotation.from_euler('y',90,degrees=True).as_matrix()
        row = windows(gt,[segment(vo)])[0]
        self.assertAlmostEqual(row['rotation_deg_m'],1.2)
        self.assertAlmostEqual(row['translation_pct'],0)

    def test_distinct_world_origins(self):
        gt = path()
        change = np.eye(4)
        change[:3,:3] = Rotation.from_euler('y',90,degrees=True).as_matrix()
        change[:3,3] = [1,2,3]
        w = windows(gt,[segment(change@gt)])
        self.assertLess(max(r['translation_pct'] for r in w),1e-10)

    def test_rejection_no_bridging(self):
        gt = path()
        records = []
        for i in range(41):
            good = i!=13
            records.append(dict(source_id=i,target_id=i+1,source_timestamp_ns=i,target_timestamp_ns=i+1,
                segment_id=(int(i>13) if good else None),status='success' if good else 'lost',success=good,
                transformation_matrix=gt[1] if good else None,current_pose=gt[i+1 if i<13 else i-13] if good else None))
        rows,report = evaluate(records,range(42),gt)
        self.assertNotIn('rpe_m',rows[13])
        w = windows(gt,report['segments'])
        self.assertEqual([r['valid'] for r in w if r['length']==100],[True,False,True,True])
        self.assertEqual(summarize(w)[200]['valid'],1)
        self.assertEqual(report['accepted'],40)

    def test_turn_changes_position_without_local_translation_error(self):
        gt = path(3,1)
        est = path(3,1)
        est[1:,:3,:3] = Rotation.from_euler('y',90,degrees=True).as_matrix()
        est[2,:3,3] = [1,0,1]
        s = segment(est)
        decompose(gt,s,[{},{}])
        np.testing.assert_allclose(s['translation_term'],0,atol=1e-12)
        np.testing.assert_allclose(s['rotation_term'],[1,0,-1],atol=1e-12)

    def test_limits(self):
        self.assertIsNone(budget_reason(3599,12345,99,True))
        self.assertTrue(budget_reason(600,1,1,False))
        for args in ((3600,1,1),(0,2**31,1),(0,1,2**30)):
            self.assertTrue(budget_reason(*args,True))

    def test_rebuild_window_from_increments(self):
        gt = path(32)
        est = path(32,9)
        est[11,:3,:3] = Rotation.from_euler('z',25,degrees=True).as_matrix()
        records = [dict(success=True, transformation_matrix=np.linalg.inv(a)@b)
                   for a,b in zip(est,est[1:])]
        w = windows(gt,[segment(est)])
        verify_windows(gt,records,w)
        self.assertAlmostEqual(w[0]['rotation_deg_m'],.25)
        records[10]['success'] = False
        with self.assertRaises(ValueError):
            verify_windows(gt,records,w)
        w = windows(gt,[segment(est[:11]),segment(est[11:],11)])
        verify_windows(gt,records,w)
        self.assertEqual(w[0]['missing_edge_sources'],[10])
        self.assertTrue(next(r for r in w if r['start']==20)['valid'])
