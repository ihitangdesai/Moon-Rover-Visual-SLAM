"""Independent recorded-P witnesses; no real dataset or GT required."""
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import cv2
import numpy as np
from tools.spice_dataset import SpiceDataset, camera_parameters
from visual_slam.data_structures import CAHVCamera
from visual_slam.config import DatasetAdaptiveParameters
from visual_slam.triangulation import RobustTriangulator
from visual_slam.slam_core import ImprovedVisualSLAM


K=np.array([[263.92413330078125,0,327.28759765625],
            [0,263.92413330078125,177.83309936523438],[0,0,1.]])
PL=np.c_[K,np.zeros(3)]
PR=np.c_[K,[-31.625268936157227,0,0]]
CONTRACT=dict(K=K.tolist(),P_left=PL.tolist(),P_right=PR.tolist(),resolution=[640,360])


class Geometry(unittest.TestCase):
    def test_recorded_projection_and_metric_triangulation(self):
        l,r=camera_parameters(CONTRACT);lc,rc=CAHVCamera(**l),CAHVCamera(**r)
        tri=RobustTriangulator(lc,rc,DatasetAdaptiveParameters(l,r),'manual')
        points=np.random.default_rng(17).uniform([-.5,-.4,2],[.5,.4,5],(40,3))
        for point in points:
            h=np.r_[point,1.];a,b=PL@h,PR@h;u,v=a[:2]/a[2],b[:2]/b[2]
            np.testing.assert_allclose(lc.project_point(point*1000),u,atol=1e-10)
            np.testing.assert_allclose(rc.project_point(point*1000),v,atol=1e-10)
            self.assertGreater(u[0]-v[0],0)
            np.testing.assert_allclose(tri.triangulate_point_robust(u,v)/1000,point,atol=1e-8)
        self.assertAlmostEqual(r['C'][0],119.82712054647718)

    def test_exact_identity_pnp_optical_contract(self):
        l,r=camera_parameters(CONTRACT);s=ImprovedVisualSLAM.__new__(ImprovedVisualSLAM)
        s.left_camera=CAHVCamera(**l);s.right_camera=CAHVCamera(**r)
        s.camera_matrix=K;s.dist_coeffs=np.zeros(4);s.adaptive_params=DatasetAdaptiveParameters(l,r)
        points=np.random.default_rng(9).uniform([-1,-.7,2],[1,.7,5],(80,3))
        h=np.c_[points,np.ones(80)]@PL.T;uv=h[:,:2]/h[:,2,None]
        cv2.setRNGSeed(42)
        t,R,status=s.estimate_pose_change_pnp(points*1000,[dict(kp_t1_pt=x) for x in uv],[])
        self.assertEqual(status['status'],'success')
        np.testing.assert_allclose(t,0,atol=1e-6);np.testing.assert_allclose(R,np.eye(3),atol=1e-6)

    def test_wrong_baseline_sign_rejected(self):
        c=json.loads(json.dumps(CONTRACT));c['P_right'][0][3]*=-1
        with self.assertRaises(ValueError):camera_parameters(c)

    def test_lusnar_calibration_rejected(self):
        c=json.loads(json.dumps(CONTRACT));c['K'][0][0]=610.17784
        with self.assertRaises(ValueError):camera_parameters(c)


class Reader(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        audit=self.root/'manifests/final_audit_20261030';audit.mkdir(parents=True)
        (audit/'camera_contract.json').write_text(json.dumps(CONTRACT))
        self.csv=audit/'verified_stereo_gt_associations.csv';self.rows=[]
        for i in range(3):
            image=np.full((360,640),i,dtype=np.uint8)
            # Published identity deliberately differs from filenames.
            left=f'left_{50+i}.png';right=f'right_{80+i}.png'
            cv2.imwrite(str(self.root/left),image);cv2.imwrite(str(self.root/right),image)
            sha=hashlib.sha256(image.tobytes()).hexdigest()
            self.rows.append(dict(frame_id=i,left=left,right=right,raw_camera_header_ns=1726153517776277590+i*90000001,
                left_pixel_sha256=sha,right_pixel_sha256=sha,gt_pose='must never enter frame'))
        self.write()

    def tearDown(self):self.temp.cleanup()
    def write(self):
        with self.csv.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=self.rows[0]);w.writeheader();w.writerows(self.rows)

    def test_stream_identity_time_and_geometry(self):
        d=SpiceDataset(self.root);pairs=list(d.pairs(range(3)))
        self.assertEqual(len(pairs),2)
        self.assertEqual(pairs[0][0].timestamp_ns,1726153517776277590)
        self.assertEqual(pairs[0][1].timestamp_ns-pairs[0][0].timestamp_ns,90000001)
        self.assertEqual(pairs[1][1].image_id,2)
        self.assertFalse(hasattr(pairs[0][0],'gt_pose'))
        for image in pairs[0][2]:self.assertEqual(image.shape,(360,640));self.assertEqual(image.dtype,np.uint8)

    def test_hash_mismatch_rejected(self):
        self.rows[1]['left_pixel_sha256']='0'*64;self.write()
        with self.assertRaisesRegex(ValueError,'provenance'):list(SpiceDataset(self.root).pairs(range(3)))

    def test_duplicate_id_rejected(self):
        self.rows[1]['frame_id']=0;self.write()
        with self.assertRaisesRegex(ValueError,'Duplicate'):SpiceDataset(self.root)

    def test_nonincreasing_time_rejected(self):
        self.rows[1]['raw_camera_header_ns']=self.rows[0]['raw_camera_header_ns'];self.write()
        with self.assertRaisesRegex(ValueError,'timestamps'):list(SpiceDataset(self.root).pairs(range(3)))

    def test_missing_id_rejected(self):
        with self.assertRaises(KeyError):list(SpiceDataset(self.root).pairs([0,4]))

    def test_path_escape_rejected(self):
        self.rows[0]['left']='../outside.png';self.write()
        with self.assertRaisesRegex(ValueError,'escapes'):SpiceDataset(self.root)

    def test_no_implicit_resize(self):
        cv2.imwrite(str(self.root/self.rows[0]['left']),np.zeros((20,20),np.uint8))
        with self.assertRaisesRegex(ValueError,'mono8'):list(SpiceDataset(self.root).pairs(range(3)))


if __name__=='__main__':unittest.main()
