import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from tools.kitti_dataset import KittiDataset,cameras
from tools.kitti_extract import names
from tools.kitti_preflight import geometry
from tools.kitti_evaluate import evaluate,poses,error
from tools.kitti_review import lengths,angle


def pose(deg=0,t=(0,0,0)):
    p = np.eye(4)
    p[:3,:3] = Rotation.from_euler('z',deg,degrees=True).as_matrix()
    p[:3,3] = t
    return p


def attempt(i,D,T,seg=0):
    return dict(source_id=i,target_id=i+1,source_timestamp_ns=i*100,target_timestamp_ns=(i+1)*100,
                success=D is not None,status='success' if D is not None else 'failed',
                segment_id=seg,transformation_matrix=D,current_pose=T)


class Adapter(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        for k in ('calib','gray'):
            self.seq = self.root/f'data_odometry_{k}/dataset/sequences/00'
            self.seq.mkdir(parents=True)
            (self.seq/'times.txt').write_text('0.000000e+00\n1.037359e-01\n2.073381e-01\n')
            (self.seq/'calib.txt').write_text(
                'P0: 718.856 0 607.1928 0 0 718.856 185.2157 0 0 0 1 0\n'
                'P1: 718.856 0 607.1928 -386.1448 0 718.856 185.2157 0 0 0 1 0\n')
        for k in range(2):
            folder = self.seq/f'image_{k}'
            folder.mkdir()
            for i in range(3):
                cv2.imwrite(str(folder/f'{i:06d}.png'),np.full((10,30),10*i+k,np.uint8))

    def test_projection_and_triangulation(self):
        data = KittiDataset(self.root)
        self.assertAlmostEqual(data.right_camera['C'][0],1000*386.1448/718.856)
        self.assertLess(geometry(data)['max_triangulation_m'],1e-8)

    def test_four_image_order_and_timestamps(self):
        d = KittiDataset(self.root)
        self.assertEqual(d.times,[0,103735900,207338100])
        it = d.pairs(range(3))
        _,b,images = next(it)
        self.assertEqual(b.image_id,1)
        self.assertEqual([im[0,0] for im in images],[0,1,10,11])
        self.assertIs(next(it)[2][0],images[2])

    def test_missing_right(self):
        (self.seq/'image_1/000001.png').rename(self.seq/'image_1/000005.png')
        with self.assertRaises(ValueError):
            KittiDataset(self.root)

    def test_skip_rejected(self):
        with self.assertRaises(ValueError):
            list(KittiDataset(self.root).pairs([0,2]))

    def test_wrong_sign_or_noncentral(self):
        l,r = KittiDataset(self.root).P
        r[0,3] *= -1
        with self.assertRaises(ValueError):
            cameras(l,r)
        r[0,3] *= -1
        l[0,3] = 1
        with self.assertRaises(ValueError):
            cameras(l,r)

    def test_inconsistent_timestamps(self):
        (self.seq/'times.txt').write_text('0\n.2\n.1')
        with self.assertRaises(ValueError):
            KittiDataset(self.root)

    def test_traversal_denied(self):
        archive = self.root/'devkit_odometry.zip'
        with ZipFile(archive,'w') as z:
            z.writestr('devkit/../readme.txt','bad')
        with ZipFile(archive) as z,self.assertRaises(ValueError):
            list(names(z,archive.name))


class Evaluation(unittest.TestCase):
    def test_independent_angle_and_distance(self):
        x = np.array([pose(),pose(180,[3,4,0]),pose(-90,[3,4,12])])
        np.testing.assert_allclose(lengths(x),[0,5,17])
        self.assertAlmostEqual(angle(x[1,:3,:3]),180)
        self.assertAlmostEqual(angle(x[2,:3,:3]),90)

    def test_reflection_rejected(self):
        d = pose()
        d[0,0] = -1
        with self.assertRaises(ValueError):
            evaluate([attempt(0,d,d)],[0,100],[pose(),pose()])

    def test_reference_row_order_and_direction(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d)/'00.txt'
            f.write_text('1 0 0 0 0 1 0 0 0 0 1 0\n0 -1 0 3 1 0 0 0 0 0 1 2')
            G = poses(f,2)
            np.testing.assert_allclose(G[1]@[1,0,0,1],[3,1,2,1])
            with self.assertRaises(ValueError):
                poses(f,3)

    def test_right_composition(self):
        a,b = pose(90),pose(t=[1,0,0])
        gt = [pose(),a,pose(90,[0,1,0])]
        rows,result = evaluate([attempt(0,a,a),attempt(1,b,a@b)],[0,100,200],gt)
        self.assertLess(result['segments'][0]['ate_rmse_m'],1e-12)
        self.assertAlmostEqual(rows[1]['vo_m'],1.)
        with self.assertRaises(AssertionError):
            evaluate([attempt(0,a,a),attempt(1,b,b@a)],[0,100,200],gt)

    def test_no_scale_fit(self):
        a = pose(t=[0,0,2])
        _,s = evaluate([attempt(0,a,a)],[0,100],[pose(),pose(t=[0,0,1])])
        self.assertAlmostEqual(s['rpe_m_rmse'],1.)
        self.assertAlmostEqual(s['segments'][0]['ate_rmse_m'],np.sqrt(.5))

    def test_full_rotation_and_translation(self):
        m,r = error(pose(90,[1,0,0]),pose(-30,[1,0,3]))
        self.assertAlmostEqual(m,3)
        self.assertAlmostEqual(r,120)

    def test_missing_id(self):
        with self.assertRaises(ValueError):
            evaluate([attempt(1,pose(),pose())],[0,100,200],[pose()]*3)

    def test_gap_is_not_bridged(self):
        d = pose(t=[1,0,0])
        gt = [pose(),d,pose(t=[100,0,0]),pose(t=[101,0,0])]
        rows,s = evaluate([attempt(0,d,d),attempt(1,None,None,None),attempt(2,d,d,1)],
                          [0,100,200,300],gt)
        self.assertFalse(s['connected'])
        self.assertEqual(len(s['segments']),2)
        self.assertNotIn('rpe_m',rows[1])
        self.assertEqual(s['segments'][1]['gt_path_m'],1.)

    def test_all_rejected(self):
        _,s = evaluate([attempt(0,None,None,None)],[0,100],[pose(),pose()])
        self.assertIsNone(s['rpe_m_rmse'])
        self.assertFalse(s['connected'])
