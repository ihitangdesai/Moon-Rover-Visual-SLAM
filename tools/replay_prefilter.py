"""Paired estimator ablation from captured correspondences; no image or GT use.

Baseline = exact original post-filter arrays. Candidate = same arrays before
the invalid raw-displacement filter. Both use identical per-pair RNG seeds,
unchanged thresholds, the same pose estimators and original selection rule.
"""
import argparse
import json
from pathlib import Path
import sys
import contextlib
import io
import time
import numpy as np
import cv2
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from visual_slam.slam_core import ImprovedVisualSLAM
from tools.analyze_frontend_capture import transform,rotation_stats


def main():
    p=argparse.ArgumentParser();p.add_argument('--capture',required=True);p.add_argument('--output',required=True)
    args=p.parse_args();root=Path(args.capture);out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    calibration=dict(C=np.zeros(3),A=np.array([0.,0.,1.]),H=np.array([610.17784,0,512.]),V=np.array([0,610.17784,512.]))
    core=ImprovedVisualSLAM(calibration,dict(calibration,C=np.array([310.,0.,0.])),output_dir=out,triangulation_backend='manual')
    cv2.setNumThreads(1);all_summaries={}
    for folder in root.iterdir():
        if not folder.is_dir():continue
        if not (folder/'summary.json').exists():continue
        outcomes={label:[] for label in ('baseline','without_motion_filter','rigid_consensus')}
        poses={label:np.eye(4) for label in outcomes};chains={label:[np.eye(4)] for label in outcomes}
        for path in sorted(folder.glob('[0-9]*.json')):
            original=json.loads(path.read_text());arrays=dict(np.load(path.with_suffix('.npz')))
            if 'stage2_xyz0_mm' not in arrays:raise ValueError('Stage2 capture absent; cannot attribute ablation')
            for label,prefix in [('baseline','corr'),('without_motion_filter','stage2'),('rigid_consensus','stage2')]:
                x,y=arrays[prefix+'_xyz0_mm'],arrays[prefix+'_xyz1_mm'];uv=arrays[prefix+'_uv1']
                prefilter_count=len(x)
                if label=='rigid_consensus':
                    # The same validated SE(3) estimator and unchanged metric
                    # threshold provide a geometric residual test. This is a
                    # separate deterministic prefilter, not GT-based selection.
                    with contextlib.redirect_stdout(io.StringIO()):
                        indices=core.correspondence_finder._remove_statistical_outliers_by_indices(
                            list(zip(x,y)),list(range(len(x))))
                    x,y,uv=x[indices],y[indices],uv[indices]
                np.random.seed(42+original['index']);cv2.setRNGSeed(42+original['index'])
                start=time.perf_counter()
                with contextlib.redirect_stdout(io.StringIO()):
                    tk,rk,sk=core.estimate_pose_change_robust(x,y)
                    tp,rp,sp=core.estimate_pose_change_pnp(x,[dict(kp_t1_pt=pt) for pt in uv],[])
                validk=sk['status']=='success';validp=sp['status']=='success'
                method='pnp' if validp and (not validk or sp['num_inliers']>sk['num_inliers']*.8) else 'kabsch'
                comparison={}
                for name,t,r,s in [('kabsch',tk,rk,sk),('pnp',tp,rp,sp)]:
                    comparison[name]=dict(translation=t.tolist() if s['status']=='success' else None,
                        rotation=r.tolist() if s['status']=='success' else None,summary=s)
                D=transform(comparison[method],method)
                record=dict(index=original['index'],count=len(x),prefilter_input_count=prefilter_count,chosen_method=method,success=D is not None,
                    comparison=comparison,estimator_time_s=time.perf_counter()-start)
                if label=='rigid_consensus':record['prefilter_indices']=indices
                if D is not None:
                    poses[label]=poses[label]@D;chains[label].append(poses[label].copy())
                    record['increment']=D.tolist();record['pose']=poses[label].tolist()
                else:
                    # Do not fabricate a bridge after rejection.
                    poses[label]=np.eye(4);record['increment']=None;record['pose']=None
                outcomes[label].append(record)
        if not outcomes['baseline']:continue
        summary={}
        for label,records in outcomes.items():
            (out/f'{folder.name}_{label}.json').write_text(json.dumps(records,indent=2,allow_nan=False))
            complete=all(r['success'] for r in records)
            if complete:
                pts=np.array(chains[label])[:,:3,3]
                summary[label]=dict(pairs=len(records),failures=0,path_m=float(np.linalg.norm(np.diff(pts,axis=0),axis=1).sum()),
                    displacement_m=float(np.linalg.norm(pts[-1]-pts[0])),
                    rotation=rotation_stats([np.array(r['increment'])[:3,:3] for r in records]),
                    pnp_selected=sum(r['chosen_method']=='pnp' for r in records))
            else:summary[label]=dict(pairs=len(records),failures=sum(not r['success'] for r in records),trajectory_metrics=None)
        all_summaries[folder.name]=summary
        print('REPLAY',folder.name,{label:(v.get('path_m'),v.get('rotation',{}).get('sum_angles_deg')) for label,v in summary.items()},flush=True)
    (out/'summary.json').write_text(json.dumps(all_summaries,indent=2,allow_nan=False))


if __name__=='__main__':main()
