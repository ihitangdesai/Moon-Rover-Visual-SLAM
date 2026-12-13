"""Audit metadata for all sequences, test projections and decode only 00:0–20."""
import csv
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from tools.kitti_dataset import KittiDataset,sha
from tools.kitti_evaluate import poses
from visual_slam.config import DatasetAdaptiveParameters
from visual_slam.data_structures import CAHVCamera
from visual_slam.triangulation import RobustTriangulator


def geometry(data):
    l,r = data.left_camera,data.right_camera
    lc,rc = CAHVCamera(**l),CAHVCamera(**r)
    tri = RobustTriangulator(lc,rc,DatasetAdaptiveParameters(l,r),'manual')
    points = np.random.default_rng(42).uniform([-1,-.5,3],[1,.5,8],(50,3))
    reproj,metric = [],[]
    for x in points:
        uv = []
        for P,cam in zip(data.P,(lc,rc)):
            h = P@np.r_[x,1.]
            uv.append(h[:2]/h[2])
            reproj.append(np.linalg.norm(cam.project_point(x*1000)-uv[-1]))
        if uv[0][0]<=uv[1][0]:
            raise ValueError('Invalid disparity sign')
        p = tri.triangulate_point_robust(*uv)
        if p is None:
            raise ValueError('Known positive-depth point rejected')
        metric.append(np.linalg.norm(p/1000-x))
    if max(metric)>1e-7 or max(reproj)>1e-8:
        raise ValueError('CAHV geometry check failed')
    return dict(max_reproj_px=max(reproj),max_triangulation_m=max(metric))


def main(root):
    manifest = json.loads((root/'manifest.json').read_text())
    sizes,hashes = {},{}
    with (root/'data_odometry_gray.zip.csv').open(newline='') as f:
        for row in csv.DictReader(f):
            if not row['width']:
                continue
            _,_,seq,eye,name = row['name'].split('/')
            sizes.setdefault(seq,set()).add((int(row['width']),int(row['height'])))
            if seq=='00' and int(name[:-4])<=20:
                hashes[(eye,name)] = row['sha256']
    summary = {}
    for n in range(22):
        seq = f'{n:02d}'
        data = KittiDataset(root,seq)
        if len(sizes[seq])!=1:
            raise ValueError('Resolution varies inside sequence')
        t = np.array(data.times)
        item = dict(count=len(t),resolution=list(next(iter(sizes[seq]))),
                    duration_s=t[-1]/1e9,min_dt_s=np.diff(t).min()/1e9,
                    max_dt_s=np.diff(t).max()/1e9,**data.contract,**geometry(data))
        if n<=10:
            gtfile = root/f'data_odometry_poses/dataset/poses/{seq}.txt'
            G = poses(gtfile,len(t))
            item['gt_rows'] = len(G)
            item['gt_sha256'] = sha(gtfile)
        if n==0:
            item['images'] = []
            for i in range(21):
                frame = data.frame(i)
                for f in (frame.left,frame.right):
                    hash_value = sha(f)
                    if hash_value!=hashes[(f.parent.name,f.name)]:
                        raise ValueError('Image hash mismatch')
                    im = cv2.imread(str(f),cv2.IMREAD_UNCHANGED)
                    if im is None or list(im.shape[::-1])!=item['resolution'] or im.dtype!=np.uint8:
                        raise ValueError('Smoke frame decoding failed')
                    item['images'].append(dict(id=i,path=str(f),timestamp_ns=frame.timestamp_ns,sha256=hash_value))
        summary[seq] = item
    if sum(r['count'] for r in summary.values())*2 != manifest['archives']['data_odometry_gray.zip']['files']-44:
        raise ValueError('Unexpected KITTI image total')
    with (root/'preflight.json').open('x') as f:
        json.dump(summary,f,indent=2)
    print('Verified',len(summary),'sequences. Smoke geometry:',summary['00']['max_triangulation_m'])


if __name__=='__main__':
    main(Path(sys.argv[1]))
