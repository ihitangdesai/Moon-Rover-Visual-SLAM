"""Offline image/depth checks on completed captures; no estimator modification."""
import argparse,json,sys
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.analyze_frontend_capture import coverage,depth_at,quantiles,read_airsim_pfm,transform


def main():
    p=argparse.ArgumentParser();p.add_argument('--captures',required=True);p.add_argument('--dataset',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();out=Path(a.output);out.mkdir(exist_ok=False);dataset=Path(a.dataset);report={};cv2.setNumThreads(1)
    for folder in Path(a.captures).iterdir():
        if not (folder/'summary.json').exists():continue
        rows=[]
        for f in sorted(folder.glob('[0-9]*.json')):
            r=json.loads(f.read_text());t=r['mapping_tracks'];uv=np.array([x['source_pixels'][0] for x in t]);uv1=np.array([x['target_pixels'][0] for x in t]);z=np.array([x['source_point'][2] for x in t]);right=np.array([x['source_pixels'][1] for x in t]);info=r['frame_info']
            src=info['frame_t_number'];dst=info['frame_t1_number'];depth=read_airsim_pfm(dataset/'image0/depth'/f'{src}.pfm');truth=depth_at(depth,uv);valid=(truth>0)&(z>0)&np.isfinite(truth)
            disp=uv[:,0]-right[:,0];P=transform(r['pose_comparison']['pnp'],'pnp');K=transform(r['pose_comparison']['kabsch'],'kabsch')
            row=dict(index=r['index'],count=len(t),coverage=coverage(uv),median_temporal_displacement_px=np.median(uv1-uv,axis=0).tolist(),depth_m=quantiles(z),
                depth_relative_error=quantiles(abs(z[valid]-truth[valid])/truth[valid]),implied_baseline_m=quantiles(truth[valid]*disp[valid]/610.17784),
                relative_depth_change_per_disparity_pixel=quantiles(1/disp[disp>0]),vertical_stereo_residual_px=quantiles(abs(uv[:,1]-right[:,1])),
                pnp_inliers=r['pose_comparison']['pnp']['summary'].get('num_inliers'),kabsch_inliers=r['pose_comparison']['kabsch']['summary'].get('num_inliers'),
                pnp_kabsch_rotation_difference_deg=float(np.degrees(Rotation.from_matrix(P[:3,:3].T@K[:3,:3]).magnitude())) if P is not None and K is not None else None)
            if folder.name=='new_low_motion':
                first=cv2.imread(str(dataset/'image0/color'/f'{src}.png'),0).astype(np.float32);second=cv2.imread(str(dataset/'image0/color'/f'{dst}.png'),0).astype(np.float32)
                # phaseCorrelate applies its window in-place in this OpenCV build.
                # Measure raw brightness differences before passing the arrays.
                photometric_rmse=float(np.sqrt(np.mean((second-first)**2)))
                shift,response=cv2.phaseCorrelate(first,second,cv2.createHanningWindow((first.shape[1],first.shape[0]),cv2.CV_32F))
                row.update(photometric_rmse_gray=photometric_rmse,phase_correlation_shift_px=list(shift),phase_correlation_response=float(response))
            rows.append(row)
        report[folder.name]=rows
    (out/'measurements.json').write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':main()
