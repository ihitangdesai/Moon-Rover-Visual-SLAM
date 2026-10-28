"""Analytic fractional/boundary Gaussian centers and scale-dependent detection."""
import argparse,json,time
from pathlib import Path
import numpy as np
import cv2


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);args=p.parse_args()
    cv2.setNumThreads(1);rows=[]
    for scale in (.5,1.,2.):
        for cx in (2.25,8.25,16.25,64.25):
            center=np.array([cx,64.375])*scale;y,x=np.mgrid[:int(128*scale),:int(128*scale)]
            im=np.uint8(np.rint(240*np.exp(-((x-center[0])**2+(y-center[1])**2)/(2*(4*scale)**2))))
            for precise in (False,True):
                detector=cv2.SIFT_create(nfeatures=1200,contrastThreshold=.04,edgeThreshold=10,sigma=1.6,enable_precise_upscale=precise)
                t=time.perf_counter();kp,d=detector.detectAndCompute(im,None);elapsed=time.perf_counter()-t
                k2,d2=detector.detectAndCompute(im,None);uv=np.array([k.pt for k in kp]).reshape(-1,2)
                row=dict(scale=scale,base_center_x=cx,precise=precise,count=len(kp),seconds=elapsed,
                    repeat_identical=np.array_equal(uv,np.array([k.pt for k in k2]).reshape(-1,2)) and np.array_equal(d,d2),
                    mean_signed_error_base_px=((uv-center)/scale).mean(axis=0).tolist() if len(uv) else None,
                    max_error_base_px=float(np.max(np.linalg.norm(uv-center,axis=1))/scale) if len(uv) else None)
                rows.append(row)
    with Path(args.output).open('x') as f:json.dump(dict(opencv=cv2.__version__,constructor_documentation=cv2.SIFT_create.__doc__,results=rows),f,indent=2,allow_nan=False)


if __name__=='__main__':main()
