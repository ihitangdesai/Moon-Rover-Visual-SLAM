"""Known Gaussian image coordinates through every configured affine view."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import cv2
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tests.test_feature_localization import gaussian_grid
from tools.diagnose_localization import diagnostic_core
from tools.analyze_frontend_capture import quantiles


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);args=p.parse_args()
    core=diagnostic_core();cv2.setNumThreads(1);image,centers=gaussian_grid();results={}
    for precise in (False,True):
        core.asift.detector=cv2.SIFT_create(nfeatures=1200,contrastThreshold=.04,edgeThreshold=10,sigma=1.6,enable_precise_upscale=precise)
        rows=[]
        for view in core.asift._generate_working_views(image):
            kp,_=core.asift._detect_features_in_view(view);uv=np.array([k.pt for k in kp]).reshape(-1,2)
            delta=uv[:,None]-centers;ids=np.linalg.norm(delta,axis=2).argmin(axis=1);errors=delta[np.arange(len(uv)),ids]
            valid=np.linalg.norm(errors,axis=1)<3
            rows.append(dict(tilt=float(view[0]),phi=float(view[1]),detections=len(uv),within3px=int(valid.sum()),
                error_px=quantiles(np.linalg.norm(errors[valid],axis=1)),
                mean_vector_px=errors[valid].mean(axis=0).tolist() if valid.any() else None,
                transformed_identity_bias=(view[4][:,:2]@np.array([.23241,.23241])).tolist()))
        results[str(precise)]=rows
    with Path(args.output).open('x') as f:json.dump(results,f,indent=2,allow_nan=False)


if __name__=='__main__':main()
