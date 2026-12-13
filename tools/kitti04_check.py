"""Separate 04 input audit. No reference poses are passed to the VO process."""
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from tools.kitti_dataset import KittiDataset, sha
from tools.kitti_preflight import geometry, poses


def verify(root):
    data = KittiDataset(root, '04')
    prior = json.loads((root/'preflight.json').read_text())['04']
    if len(data.times) != 271 or any(prior[k] != v for k,v in data.contract.items()):
        raise ValueError('Sequence identity changed')
    gt = root/'data_odometry_poses/dataset/poses/04.txt'
    poses(gt, 271)
    if sha(gt) != prior['gt_sha256']:
        raise ValueError('Reference changed')
    with (root/'data_odometry_gray.zip.csv').open(newline='') as f:
        hashes = {r['name']:r['sha256'] for r in csv.DictReader(f)
                  if r['name'].startswith('dataset/sequences/04/')}
    for file in data.folder.rglob('*'):
        if file.is_file() and sha(file) != hashes[file.relative_to(root/'data_odometry_gray').as_posix()]:
            raise ValueError(file)
    for i in range(271):
        frame = data.frame(i)
        for path in (frame.left,frame.right):
            im = cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
            if im is None or im.shape != (370,1226) or im.dtype != np.uint8:
                raise ValueError(path)
    dt = np.diff(data.times)
    return dict(**data.contract, **geometry(data), decoded=542, gt_rows=271, gt_sha256=sha(gt),
                times_sha256=sha(data.folder/'times.txt'), calib_sha256=sha(data.folder/'calib.txt'),
                dt_ns=[int(dt.min()),int(dt.max())], duration_ns=data.times[-1])


if __name__ == '__main__':
    print(json.dumps(verify(Path(sys.argv[1]))))
