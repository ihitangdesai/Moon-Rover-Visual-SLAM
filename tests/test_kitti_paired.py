import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import cv2 as cv
from tools.kitti_paired import atomic, read_edge, digest, restore, compare, seed
from tools.kitti04_metrics import windows, verify_windows
from tools.kitti_paired_score import decision


class Paired(unittest.TestCase):
    def test_preregistered_decisions(self):
        windows_b = {k:dict(valid=1, translation_pct=dict(mean=5.),
                            rotation_deg_m=dict(mean=.02)) for k in (100,200,300)}
        recovery = dict(n=10,rpe_m=dict(rmse=.045),rpe_deg=dict(rmse=.075))
        b = dict(accepted=270,windows=windows_b,connected=True,segments=[dict(endpoint_error_m=19)])
        s = dict(A=dict(accepted=260,windows={100:dict(valid=0)}),B=b,
                 groups=dict(recovered=recovery),distance_m=390,losses=10,
                 catastrophic=[],concern=[],unstable=[],regressions=[])
        self.assertEqual(decision(s),'A')
        for field in ('concern','unstable'):
            self.assertEqual(decision(dict(s,**{field:[0]})),'B')
        for field in ('regressions','catastrophic'):
            self.assertEqual(decision(dict(s,**{field:[0]})),'C')
        b['connected'] = False
        self.assertEqual(decision(s),'B')
        windows_b[100]['valid'] = 0
        self.assertEqual(decision(s),'C')

    def test_atomic_identity(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)/'p.npz'
            a = dict(ids=np.arange(10))
            record = dict(hash_a=digest(a),hash_b=digest(a))
            atomic(p,record,a)
            with self.assertRaises(FileExistsError):
                atomic(p,record,a)
            self.assertEqual(read_edge(p)[0],record)
            bad = Path(folder)/'bad.npz'
            atomic(bad,record,dict(ids=np.arange(10)[::-1]))
            with self.assertRaises(ValueError):
                read_edge(bad)

    def test_rng_replay(self):
        def sample():
            seed()
            return np.random.rand(10),cv.randu(np.zeros((4,4)),0,1)
        a,b = sample()
        np.random.rand(100)
        cv.randu(np.zeros((8,4)),0,1)
        c,d = sample()
        np.testing.assert_array_equal(a,c)
        np.testing.assert_array_equal(b,d)

    def test_state_reconstruction_and_gap(self):
        R = np.eye(4)
        R[:2,:2] = [[0,-1],[1,0]]
        D = np.eye(4)
        D[0,3] = 10
        def row(i,s,t,p):
            return dict(source_id=i,target_id=i+1,source_timestamp_ns=i,target_timestamp_ns=i+1,
                        success=s is not None,segment_id=s,transformation_matrix=t,current_pose=p)
        a,b = SimpleNamespace(),SimpleNamespace()
        first = row(0,0,R,R)
        restore(a,[first,row(1,None,None,None),row(2,1,D,D)])
        restore(b,[first,row(1,0,D,R@D),row(2,0,D,R@D@D)])
        np.testing.assert_array_equal(a.current_pose,D)
        np.testing.assert_array_equal(b.current_pose[:3,3],[0,20,0])
        self.assertFalse(np.shares_memory(a.current_pose,b.current_pose))
        self.assertEqual((a.segment_id,b.segment_id),(1,0))
        self.assertEqual(len(a.trajectory),2)
        restore(a,[first,row(1,None,None,None)])
        self.assertTrue(a._tracking_lost)
        with self.assertRaises(ValueError):
            restore(a,[first,row(1,0,D,D@R)])

    def test_later_window(self):
        gt = np.repeat(np.eye(4)[None],32,axis=0)
        gt[:,0,3] = 10*np.arange(32)
        steps = [dict(success=i!=9,transformation_matrix=gt[1]) for i in range(31)]
        w = windows(gt,[dict(segment=0,start=0,end=9,poses=gt[:10]),
                        dict(segment=1,start=10,end=31,poses=gt[:22])])
        verify_windows(gt,steps,w)
        self.assertFalse(w[0]['valid'])
        self.assertTrue(any(r['start']==10 and r['length']==200 and r['valid'] for r in w))

    def test_only_local_estimates_must_match(self):
        a = dict(recovery=dict(attempted=False,enabled=False),success=True,rigid={},current_pose=np.eye(4),
                 segment_id=1,transformation_matrix=np.eye(4))
        b = dict(a,recovery=dict(attempted=False,enabled=True),segment_id=0,current_pose=None)
        self.assertTrue(compare(a,b))
        b['transformation_matrix'] = np.zeros((4,4))
        self.assertFalse(compare(a,b))
        b['recovery']['attempted'] = True
        with self.assertRaises(ValueError):
            compare(a,b)
