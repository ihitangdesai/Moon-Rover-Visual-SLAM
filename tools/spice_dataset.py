"""Read-only, bounded SPICE-HL3 rectified stereo input. No GT poses are loaded."""
import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np


def camera_parameters(contract):
    """P uses metres; the existing CAHV triangulator uses millimetres."""
    k = np.asarray(contract['K'], dtype=float)
    pl, pr = (np.asarray(contract[x], dtype=float) for x in ('P_left', 'P_right'))
    if contract['resolution'] != [640, 360]:
        raise ValueError('Unexpected image resolution')
    expected = np.array([[263.92413330078125,0,327.28759765625],
                         [0,263.92413330078125,177.83309936523438],[0,0,1.]])
    if not np.allclose(k, expected, rtol=0, atol=1e-12):
        raise ValueError('Not the audited trajectory-F rectified calibration')
    b = -pr[0,3]/k[0,0]
    right = np.c_[k, [-k[0,0]*b,0,0]]
    if not (np.allclose(pl,np.c_[k,np.zeros(3)],rtol=0,atol=1e-12)
            and np.allclose(pr,right,rtol=0,atol=1e-12)
            and abs(b-.11982712054647718)<1e-12):
        raise ValueError('Invalid rectified stereo projection matrices')
    common = dict(A=np.array([0.,0.,1.]), H=k[0].copy(), V=k[1].copy())
    return dict(common,C=np.zeros(3)), dict(common,C=np.array([b*1000,0,0]))


@dataclass(frozen=True)
class StereoFrame:
    image_id: int
    timestamp_ns: int
    left: Path
    right: Path
    left_hash: str
    right_hash: str

    def load(self):
        images=[]
        for path, expected in ((self.left,self.left_hash),(self.right,self.right_hash)):
            image=cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
            if image is None or image.shape != (360,640) or image.dtype != np.uint8:
                raise ValueError(f'Invalid mono8 image: {path}')
            if hashlib.sha256(image.tobytes()).hexdigest()!=expected:
                raise ValueError(f'Pixel provenance mismatch: {path}')
            images.append(image)
        return tuple(images)


class SpiceDataset:
    def __init__(self, root):
        self.root=Path(root).resolve()
        audit=self.root/'manifests'/'final_audit_20261030'
        self.contract=json.loads((audit/'camera_contract.json').read_text())
        self.left_camera,self.right_camera=camera_parameters(self.contract)
        self.frames={}
        with (audit/'verified_stereo_gt_associations.csv').open(newline='') as f:
            for row in csv.DictReader(f):
                # Whitelist camera fields: no GT pose or marker transform enters VO.
                paths=[(self.root/row[x]).resolve() for x in ('left','right')]
                if any(not p.is_relative_to(self.root) for p in paths):
                    raise ValueError('Image path escapes dataset')
                frame=StereoFrame(int(row['frame_id']),int(row['raw_camera_header_ns']),
                    *paths,row['left_pixel_sha256'],row['right_pixel_sha256'])
                if frame.image_id in self.frames:
                    raise ValueError('Duplicate published image ID')
                self.frames[frame.image_id]=frame

    def pairs(self, ids):
        selected=[self.frames[i] for i in ids]
        if len({f.image_id for f in selected})!=len(selected):
            raise ValueError('Repeated image ID')
        if any(b.timestamp_ns<=a.timestamp_ns for a,b in zip(selected,selected[1:])):
            raise ValueError('Non-increasing raw camera timestamps')
        if not selected:
            return
        previous=selected[0].load()
        for a,b in zip(selected,selected[1:]):
            current=b.load()
            yield a,b,(*previous,*current)
            previous=current
