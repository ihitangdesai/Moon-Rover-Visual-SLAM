"""Offline reference-depth and image-region sensitivity experiments.

Reference depth is diagnostic oracle data, NOT a VO correction. It never enters
the production pipeline or the baseline/corrected trajectory comparison.
"""
import argparse
import contextlib
import io
import json
from pathlib import Path
import sys
import numpy as np
import cv2
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.analyze_frontend_capture import read_airsim_pfm,depth_at,rotation_stats
from visual_slam.slam_core import ImprovedVisualSLAM


def main():
    p=argparse.ArgumentParser()
    for k in ('capture','dataset','output'):p.add_argument('--'+k,required=True)
    args=p.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    cal=dict(C=np.zeros(3),A=np.array([0.,0.,1.]),H=np.array([610.17784,0,512.]),V=np.array([0,610.17784,512.]))
    core=ImprovedVisualSLAM(cal,dict(cal,C=np.array([310.,0.,0.])),output_dir=out)
    cv2.setNumThreads(1);report={}
    for folder in Path(args.capture).iterdir():
        if not folder.is_dir() or not (folder/'summary.json').exists():continue
        records=[];rots={k:[] for k in ('stereo_depth_common_support','reference_depth_ORACLE')}
        for path in sorted(folder.glob('[0-9]*.json')):
            meta=json.loads(path.read_text());a=dict(np.load(path.with_suffix('.npz')))
            uv0=a['corr_uv0'];uv1=a['corr_uv1'];xyz=a['corr_xyz0_mm']
            depth=read_airsim_pfm(Path(args.dataset)/'image0/depth'/f'{meta["frame_info"]["frame_t_number"]}.pfm')
            z=depth_at(depth,uv0);valid=np.isfinite(z)&(z>0)&(z<=500.)
            oracle=np.column_stack(((uv0[:,0]-512)/610.17784*z,(uv0[:,1]-512)/610.17784*z,z))*1000
            record=dict(index=meta['index'],common_support=int(valid.sum()),original_support=len(valid))
            for label,points in [('stereo_depth_common_support',xyz),('reference_depth_ORACLE',oracle)]:
                cv2.setRNGSeed(42+meta['index'])
                with contextlib.redirect_stdout(io.StringIO()):
                    _,R,s=core.estimate_pose_change_pnp(points[valid],[dict(kp_t1_pt=x) for x in uv1[valid]],[])
                record[label]=dict(status=s['status'])
                if s['status']=='success':
                    rots[label].append(R);record[label]['rotation_vector_deg']=np.degrees(Rotation.from_matrix(R).as_rotvec()).tolist()
            # Same real stereo observations; remove each fixed image quadrant.
            baseline=np.asarray(meta['comparison']['pnp']['rotation']);quadrant=[]
            bins=(uv1[:,0]>=512).astype(int)+2*(uv1[:,1]>=512).astype(int)
            for q in range(4):
                mask=bins!=q;cv2.setRNGSeed(42+meta['index'])
                with contextlib.redirect_stdout(io.StringIO()):
                    _,R,s=core.estimate_pose_change_pnp(xyz[mask],[dict(kp_t1_pt=x) for x in uv1[mask]],[])
                quadrant.append(dict(removed_quadrant=q,remaining=int(mask.sum()),status=s['status'],
                    rotation_change_deg=float(np.degrees(Rotation.from_matrix(baseline.T@R).magnitude())) if s['status']=='success' else None))
            record['leave_one_quadrant_out']=quadrant;records.append(record)
        report[folder.name]=dict(pairs=len(records),rotation={k:rotation_stats(v) for k,v in rots.items() if len(v)==len(records)})
        (out/f'{folder.name}.json').write_text(json.dumps(records,indent=2,allow_nan=False))
        print('SENSITIVITY',folder.name,{k:(v['sum_angles_deg'],v['endpoint_angle_deg']) for k,v in report[folder.name]['rotation'].items()},flush=True)
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':main()
