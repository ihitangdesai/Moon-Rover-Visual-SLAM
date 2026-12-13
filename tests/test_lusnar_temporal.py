import unittest
import numpy as np
from tools.lusnar_temporal_pixels import camera,fields,motions,support
from tools.lusnar_temporal_images import chains,corr,lk


class Temporal(unittest.TestCase):
    def test_motion_sign_and_units(self):
        points = np.array([[1.,2.,4.]])
        np.testing.assert_allclose(camera(points,motions()['tx']),[[.999,2,4]])
        theta = np.deg2rad(.01)
        np.testing.assert_allclose(camera(points,motions()['rz']),
            [[np.cos(theta)+2*np.sin(theta),2*np.cos(theta)-np.sin(theta),4]])

    def test_equal_rms_permutation_parity(self):
        uv = np.random.default_rng(13).uniform(10,900,(500,2))
        f = fields(uv,13,0)
        g = fields(uv,13,1)
        for k,x in f.items():
            self.assertAlmostEqual(np.mean((x*x).sum(axis=1)),1.)
            np.testing.assert_array_equal(g[k],x if k=='constant' else -x)
        np.testing.assert_allclose(f['D'].mean(axis=0),0,atol=1e-14)
        np.testing.assert_allclose(f['E'].mean(axis=0),0,atol=1e-14)
        np.testing.assert_allclose(np.sort(f['D'],axis=0),np.sort(f['F'],axis=0))
        self.assertFalse(np.array_equal(f['D'],f['F']))

    def test_support_prevents_shared_measurements(self):
        a = np.array([[10.,10],[100,10],[200,10],[300,10],[600,10]])
        b = a.copy()
        b[1] = b[0]
        ids = np.arange(15).reshape(5,3)
        ids[2,0] = ids[0,0]
        x = np.array([[0,0,5],[1,0,5],[0,1,5],[0,0,5],[1,1,5]],float)
        all_ids,train,test = support(a,b,ids,x)
        np.testing.assert_array_equal(all_ids,np.arange(5))
        np.testing.assert_array_equal(train,[4])
        np.testing.assert_array_equal(test,[0])

    def test_shared_id_chains_require_matching_positions(self):
        v = np.array([[1.,0],[2.,0],[3.,0]])
        w = v.copy()
        w[2,0] += 1
        ids = np.array([[i,i] for i in range(3)])
        a = dict(ids=ids,b=v,valid=np.ones(3,bool),feature=v,flow=v,difference=v)
        b = dict(ids=ids,a=w,valid=np.array([True,False,True]),feature=-v,flow=v,difference=-v)
        self.assertEqual(chains(a,b),dict(n=2,both=1,feature=1,flow=0,difference=1,all_feature=2))

    def test_spatial_score_and_duplicate_handling(self):
        x = np.arange(400.)
        a = np.column_stack([x,x])
        score,control = corr(np.repeat(a,2,axis=0),np.repeat(a,2,axis=0),77)
        self.assertGreater(score,.99)
        self.assertLess(abs(control),.2)

    def test_flow_identity(self):
        img = np.random.default_rng(1).integers(0,256,(1024,1024),dtype=np.uint8)
        flow,ok,closure = lk(img,img,np.array([[256.,120.],[600.,400.]]))
        self.assertTrue(ok.all())
        np.testing.assert_allclose(flow,0,atol=1e-4)
        np.testing.assert_allclose(closure,0,atol=1e-4)
