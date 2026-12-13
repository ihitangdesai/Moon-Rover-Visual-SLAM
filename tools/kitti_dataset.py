"""Streaming grayscale KITTI Odometry pairs. No pose file access."""
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
import hashlib

import cv2
import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def projection_pair(file):
    rows = {}
    for line in file.read_text().splitlines():
        k, _, v = line.partition(':')
        if k in ('P0','P1'):
            if k in rows:
                raise ValueError('Duplicate projection matrix')
            rows[k] = np.array(v.split(),float).reshape(3,4)
    return rows['P0'],rows['P1']


def cameras(left,right):
    """Only rectified, left-origin, horizontal KITTI projection pairs are supported."""
    K = left[:,:3]
    if (not np.isfinite([left,right]).all() or min(K[0,0],K[1,1])<=0
            or not np.allclose(K, right[:,:3],atol=1e-10,rtol=0)
            or not np.allclose(K[2],[0,0,1]) or K[0,1]!=0 or K[1,0]!=0):
        raise ValueError('Invalid rectified intrinsics')
    centers = [-np.linalg.solve(K,p[:,3]) for p in (left,right)]
    if not np.allclose(centers[0],0) or not np.allclose(centers[1][1:],0) or centers[1][0]<=0:
        raise ValueError('Expected origin at left and positive horizontal baseline')
    return tuple(dict(C=c*1000,A=K[2].copy(),H=K[0].copy(),V=K[1].copy()) for c in centers)


@dataclass(frozen=True)
class Frame:
    image_id: int
    timestamp_ns: int
    left: Path
    right: Path


class KittiDataset:
    def __init__(self,root,sequence='00'):
        if len(sequence)!=2 or not sequence.isdecimal():
            raise ValueError('Invalid sequence')
        root = Path(root)
        seq = Path('dataset/sequences')/sequence
        self.folder = root/'data_odometry_gray'/seq
        calib = root/'data_odometry_calib'/seq
        self.P = projection_pair(calib/'calib.txt')
        if not np.array_equal(self.P,projection_pair(self.folder/'calib.txt')):
            raise ValueError('Camera files disagree')
        self.left_camera,self.right_camera = cameras(*self.P)
        raw = (calib/'times.txt').read_bytes()
        if raw!=(self.folder/'times.txt').read_bytes():
            raise ValueError('Timing files disagree')
        values = [Decimal(x)*10**9 for x in raw.decode('ascii').splitlines()]
        if not values or any(not t.is_finite() or t!=int(t) for t in values):
            raise ValueError('Invalid timestamp precision')
        self.times = list(map(int,values))
        if self.times[0]!=0 or any(a>=b for a,b in zip(self.times,self.times[1:])):
            raise ValueError('Nonmonotonic or non-zero initial time')
        expected = {f'{i:06d}.png' for i in range(len(self.times))}
        for k in ('image_0','image_1'):
            if {p.name for p in (self.folder/k).glob('*.png')}!=expected:
                raise ValueError('Missing or extra frame in '+k)
        self.contract = dict(P_left=self.P[0].tolist(),P_right=self.P[1].tolist(),
                             baseline_m=self.right_camera['C'][0]/1000,
                             sequence=sequence,rectified=True)

    def frame(self,i):
        if i<0 or i>=len(self.times):
            raise IndexError(i)
        return Frame(i,self.times[i],*(self.folder/k/f'{i:06d}.png' for k in ['image_0','image_1']))

    def pairs(self,indices):
        prev = None
        for i in indices:
            f = self.frame(i)
            imgs = tuple(cv2.imread(str(p),cv2.IMREAD_UNCHANGED) for p in (f.left,f.right))
            if any(im is None or im.dtype!=np.uint8 or im.ndim!=2 for im in imgs):
                raise ValueError('Unreadable grayscale frame')
            if imgs[0].shape!=imgs[1].shape:
                raise ValueError('Stereo shape mismatch')
            if prev is not None:
                if last.image_id+1!=i or prev[0].shape!=imgs[0].shape:
                    raise ValueError('Discontinuous input')
                yield last,f,prev+imgs
            prev,last = imgs,f
