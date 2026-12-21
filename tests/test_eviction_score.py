"""Prefix selection and strict numerical gates on synthetic records only."""
import unittest
import numpy as np
from tools.kitti_eviction_score import gate, prefix, trajectory


class PrefixTests(unittest.TestCase):
    def test_rejected_edge_excluded_no_lookahead(self):
        rows=[]
        for i in range(1,5):
            pose=np.eye(4)
            pose[0,3]=i
            history=[dict(image_id=j,pose=pose.copy() if j else np.eye(4)) for j in range(i+1)]
            r=dict(A=dict(current_pose=pose),B0=dict(audit={},history=history,mapping=dict(pose=pose)),
                   B1=dict(audit={},history=history,mapping=dict(pose=pose)))
            rows.append(r)
        rows[2]['B0']['stop']='insufficient_shared_support'
        n=prefix(rows,'B0')
        self.assertEqual(n,2)
        self.assertEqual(prefix(rows,'B1'),4)
        X=trajectory(rows,n,['B0','B1'])
        self.assertEqual(X['B1_retro'][1,0,3],2)
        self.assertEqual(X['B1_online'][1,0,3],1)
        self.assertEqual(len(X['A']),3)

    def test_two_sided_gate(self):
        m={k:dict.fromkeys(('rpe_mm','rpe_deg','ate_m','end_m','end_deg','median','p90','rms'),1.)
           for k in ('A','B1_online','B1_retro')}
        self.assertFalse(gate(m)['benefit'])
        m['B1_retro']['median']=.95
        m['B1_online']['p90']=1.05
        self.assertTrue(gate(m)['benefit'] and gate(m)['preservation'])
        import json
        self.assertTrue(json.loads(json.dumps(gate(m)))["benefit"])
        m['B1_online']['p90']=1.05001
        self.assertFalse(gate(m)['preservation'])
