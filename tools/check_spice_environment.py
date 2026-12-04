"""Read-only preflight for the authorized secondary-environment smoke."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import sys
import cv2
import numpy as np
import scipy
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.spice_dataset import SpiceDataset


def main():
    if len(sys.argv)!=3:raise SystemExit('Usage: check_spice_environment.py DATASET NEW_REPORT')
    out=Path(sys.argv[2])
    if out.exists():raise FileExistsError(out)
    cv2.setNumThreads(1);cv2.setRNGSeed(42)
    api_names=['SIFT_create','FlannBasedMatcher','BFMatcher','findFundamentalMat',
        'solvePnPRansac','Rodrigues','projectPoints','triangulatePoints','warpAffine','KeyPoint']
    assert all(callable(getattr(cv2,n,None)) for n in api_names)
    cv2.SIFT_create(enable_precise_upscale=True)
    image=np.random.default_rng(42).integers(0,256,(360,640),dtype=np.uint8)
    kp,des=cv2.SIFT_create().detectAndCompute(image,None)
    matches=cv2.FlannBasedMatcher(dict(algorithm=1,trees=5),dict(checks=50)).knnMatch(des,des,k=2)
    assert len(kp)>0 and len(matches)==len(kp)
    data=SpiceDataset(sys.argv[1]);frames=[]
    for i in range(21):
        f=data.frames[i];images=f.load()
        frames.append(dict(image_id=i,timestamp_ns=f.timestamp_ns,
            pixel_sha256=[hashlib.sha256(im.tobytes()).hexdigest() for im in images],
            file_sha256=[hashlib.sha256(p.read_bytes()).hexdigest() for p in (f.left,f.right)]))
    manifest_path=Path(sys.argv[1])/'manifests/final_manifest.json'
    manifest=json.loads(manifest_path.read_text());checked=[]
    for item in manifest['files']:
        actual=hashlib.sha256(Path(item['path']).read_bytes()).hexdigest()
        assert actual==item['sha256'],item['path']
        checked.append(dict(path=item['path'],sha256=actual))
    report=dict(python=platform.python_version(),executable=sys.executable,
        conda_prefix=os.environ.get('CONDA_PREFIX'),path=os.environ.get('PATH'),
        opencv=cv2.__version__,opencv_module=cv2.__file__,numpy=np.__version__,scipy=scipy.__version__,
        gtsam_installed=importlib.util.find_spec('gtsam') is not None,
        required_apis=api_names,precise_upscale_constructor=True,sift_features=len(kp),
        self_matches=len(matches),frames=frames,audit_files=checked,
        camera=data.contract,physical_gt_metrics=False)
    assert 'moon-slam-gtsam' not in report['path'].lower()
    assert report['conda_prefix'] and Path(report['conda_prefix']).resolve()==Path(sys.prefix).resolve()
    out.write_text(json.dumps(report,indent=2))


if __name__=='__main__':main()
