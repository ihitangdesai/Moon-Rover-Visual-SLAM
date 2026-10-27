"""Compare recorded VO runs without fitting a mounting transform or scale.

GT remains body-origin data. Translation magnitudes are own-origin diagnostics,
not camera/body accuracy. Rotation ANGLES are invariant under fixed mounting
conjugation; axis-sensitive orientation errors require the verified extrinsic.
"""
import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from visual_slam.evaluation import load_ground_truth, associate_timestamps


def read_poses(path):
    with path.open() as f:
        rows=list(csv.DictReader(f))
    return rows, np.array([[[float(r[f't{i}{j}']) for j in range(4)] for i in range(4)] for r in rows])


def angle(R):
    return float(np.degrees(Rotation.from_matrix(R).magnitude()))


def equal_axes(ax, points):
    """Use equal metre scales; never magnify micrometre GT height jitter."""
    low,high=np.min(points,axis=0),np.max(points,axis=0)
    centre=(low+high)/2
    radius=max(float(np.max(high-low))/2,1e-4)
    ax.set_xlim(centre[0]-radius,centre[0]+radius)
    ax.set_ylim(centre[1]-radius,centre[1]+radius)
    ax.set_zlim(centre[2]-radius,centre[2]+radius)
    ax.set_box_aspect((1,1,1))


def stats(poses):
    points=poses[:,:3,3]
    steps=np.linalg.norm(np.diff(points,axis=0),axis=1)
    angles=[angle(a[:3,:3].T@b[:3,:3]) for a,b in zip(poses[:-1],poses[1:])]
    return dict(path_m=float(steps.sum()),displacement_m=float(np.linalg.norm(points[-1]-points[0])),
                step_m=steps.tolist(),rotation_steps_deg=angles,rotation_sum_deg=float(sum(angles)),
                endpoint_rotation_deg=angle(poses[0,:3,:3].T@poses[-1,:3,:3]))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',required=True)
    parser.add_argument('--gt',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    root,out=Path(args.root),Path(args.output)
    out.mkdir(parents=True,exist_ok=False)
    gt,timestamps=load_ground_truth(args.gt,'tracked_to_reference')
    # This is the exact baseline source basis conversion, NOT estimated from GT.
    Q=np.eye(4);Q[:3,:3]=[[0,0,1],[0,1,0],[-1,0,0]]
    report=dict(physical_gt_accuracy='unavailable: local camera-to-body extrinsic unverified',
        rotation_angle_note='Angle differences are mount invariant; these are NOT rotational RPE.',
        translation_note='Camera and body origins differ; path ratios are descriptive, NOT scale errors.',
        alignment='No GT alignment, scale fitting, or mounting fit performed.',intervals=[])
    for plan in json.loads((root/'interval_plan.json').read_text()):
        name=plan['name'];results={};arrays={};rows_by={};evals={}
        for label in ('phase3a','phase3b'):
            folder=root/f'{label}_runs'/name
            rows,poses=read_poses(folder/'pose_records.csv')
            evaluation=json.loads((folder/'evaluation.json').read_text())
            rows_by[label]=rows;evals[label]=evaluation
            if len(set(r['segment_id'] for r in rows))!=1 or evaluation['failed_estimates']:
                raise ValueError(f'{name}: disconnected data require per-segment analysis, never join gaps')
            arrays[label]=np.linalg.inv(Q)@poses@Q if label=='phase3a' else poses
            results[label]=stats(arrays[label])
            results[label].update(successes=evaluation['successful_estimates'],failures=evaluation['failed_estimates'],
                methods={method:sum(a['chosen_method']==method for a in evaluation['attempt_records'])
                         for method in set(a['chosen_method'] for a in evaluation['attempt_records'])},
                segments=len(evaluation['segments']))
        a,b=arrays['phase3a'],arrays['phase3b']
        ids=[int(r['timestamp_ns']) for r in rows_by['phase3b']]
        if ids!=[int(r['timestamp_ns']) for r in rows_by['phase3a']]:
            raise ValueError('Different pose association in compared runs')
        indices=associate_timestamps(ids,timestamps)
        if indices!=list(range(plan['start'],plan['start']+plan['count']+1)):
            raise ValueError('Recorded IDs do not match preselected interval')
        truth=np.array([gt[i] for i in indices]);g=stats(truth)
        step_rows=[]
        comp=json.loads((root/'phase3b_runs'/name/'estimator_comparison.json').read_text())
        disagreement=[]
        for i in range(len(ids)-1):
            da=np.linalg.inv(a[i])@a[i+1];db=np.linalg.inv(b[i])@b[i+1]
            methods={}
            for key,value in (comp[i]['comparison'] or {}).items():
                summary=value['summary']
                if summary['status']=='success':
                    T=np.eye(4);T[:3,:3]=value['rotation'];T[:3,3]=value['translation']
                    methods[key]=np.linalg.inv(T) if key=='kabsch' else T
            row=dict(source_id=ids[i],target_id=ids[i+1],gt_index=indices[i],
                baseline_step_m=results['phase3a']['step_m'][i],corrected_step_m=results['phase3b']['step_m'][i],
                gt_body_step_m=g['step_m'][i],estimated_rotation_deg=angle(db[:3,:3]),
                gt_rotation_deg=g['rotation_steps_deg'][i],
                rotation_angle_difference_deg=angle(db[:3,:3])-g['rotation_steps_deg'][i],
                baseline_corrected_translation_difference_m=float(np.linalg.norm(da[:3,3]-db[:3,3])),
                baseline_corrected_rotation_difference_deg=angle(da[:3,:3].T@db[:3,:3]),
                accepted=True,segment_id=int(rows_by['phase3b'][i]['segment_id']))
            for key in ('kabsch','pnp'):
                value=(comp[i]['comparison'] or {}).get(key,{})
                summary=value.get('summary',{})
                row[key+'_status']=summary.get('status')
                row[key+'_inliers']=summary.get('num_inliers')
                row[key+'_residual']=summary.get('mean_error',summary.get('reprojection_error'))
                row[key+'_residual_units']=summary.get('residual_units')
                row[key+'_translation_m']=float(np.linalg.norm(methods[key][:3,3])) if key in methods else None
            if len(methods)==2:
                dk,dp=methods['kabsch'],methods['pnp']
                row['pnp_kabsch_translation_difference_m']=float(np.linalg.norm(dk[:3,3]-dp[:3,3]))
                row['pnp_kabsch_rotation_difference_deg']=angle(dk[:3,:3].T@dp[:3,:3])
                norm=np.linalg.norm(dk[:3,3])*np.linalg.norm(dp[:3,3])
                row['pnp_kabsch_direction_difference_deg']=float(np.degrees(np.arccos(np.clip(dk[:3,3]@dp[:3,3]/norm,-1,1)))) if norm>1e-15 else None
                disagreement.append(row['pnp_kabsch_translation_difference_m'])
            step_rows.append(row)
        with (out/f'{name}_per_frame.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in step_rows for k in r)))
            writer.writeheader();writer.writerows(step_rows)
        item=dict(name=name,selection=plan,**results,gt_body=g,
            max_baseline_corrected_position_difference_m=float(np.max(np.linalg.norm(a[:,:3,3]-b[:,:3,3],axis=1))),
            max_baseline_corrected_rotation_difference_deg=max(angle(x[:3,:3].T@y[:3,:3]) for x,y in zip(a,b)),
            rotation_angle_difference_rmse_deg=float(np.sqrt(np.mean([r['rotation_angle_difference_deg']**2 for r in step_rows]))),
            pnp_kabsch_translation_difference_mean_m=float(np.mean(disagreement)) if disagreement else None,
            raw_ate=None,aligned_ate=None,translation_rpe=None,rotation_rpe=None,
            ground_plane_comparison=None,heading_error=None)
        report['intervals'].append(item)
        fig=plt.figure(figsize=(13,10),layout='constrained')
        ax=fig.add_subplot(231,projection='3d')
        for label,p in arrays.items():ax.plot(*p[:,:3,3].T,label=label)
        ax.set(xlabel='initial optical X (m)',ylabel='initial optical Y (m)',zlabel='initial optical Z (m)',title='VO common optical basis; no fit')
        equal_axes(ax,np.concatenate([p[:,:3,3] for p in arrays.values()]))
        ax.legend()
        ax=fig.add_subplot(232,projection='3d');xyz=truth[:,:3,3]-truth[0,:3,3]
        ax.plot(*xyz.T,color='black');ax.set(xlabel='GT world X (m)',ylabel='GT world Y (m)',zlabel='GT world Z (m)',title='GT body origin; start subtracted only')
        equal_axes(ax,xyz)
        ax=fig.add_subplot(233)
        for label,s in list(results.items())+[('GT body',g)]:ax.plot(np.r_[0,np.cumsum(s['step_m'])],label=label)
        ax.set(title='Accumulated path: different origins',xlabel='relative image index',ylabel='m');ax.legend()
        ax=fig.add_subplot(234)
        ax.plot(results['phase3b']['step_m'],label='VO camera');ax.plot(g['step_m'],label='GT body')
        ax.set(title='Per-step translation magnitude',xlabel='relative interval',ylabel='m');ax.legend()
        ax=fig.add_subplot(235)
        ax.plot(results['phase3b']['rotation_steps_deg'],label='VO');ax.plot(g['rotation_steps_deg'],label='GT')
        ax.set(title='Relative rotation angle (not RPE)',xlabel='relative interval',ylabel='degrees');ax.legend()
        ax=fig.add_subplot(236)
        ax.plot([r.get('kabsch_translation_m') for r in step_rows],label='Kabsch inverse')
        ax.plot([r.get('pnp_translation_m') for r in step_rows],label='PnP')
        ax.set(title='Estimator translation magnitudes',xlabel='relative interval',ylabel='m');ax.legend()
        fig.suptitle(f'{name}: physical camera/body alignment unavailable; accepted {len(step_rows)}/{len(step_rows)}')
        fig.savefig(out/f'{name}_diagnostics.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(len(report['intervals']),1,figsize=(11,7),layout='constrained')
    for ax,item in zip(axes,report['intervals']):
        selection=item['selection']
        xs=np.arange(selection['start'],selection['start']+selection['count'])
        for level,label in enumerate(('phase3a','phase3b')):
            # Disconnected input is rejected above: every plotted marker is
            # backed by a recorded successful attempt, never an inferred fill.
            ax.scatter(xs,np.full(len(xs),level),color='green',marker='s',s=18)
        ax.set(yticks=[0,1],yticklabels=['Phase 3A','Phase 3B'],ylim=(-.5,1.5),
               title=item['name'],xlabel='actual dataset source-image index')
        ax.grid(alpha=.2)
    fig.suptitle('Recorded tracking outcomes: green = accepted; no rejected pairs in these intervals')
    fig.savefig(out/'tracking_timeline.png',dpi=160);plt.close(fig)
    (out/'comparison.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps([{k:v for k,v in i.items() if k not in ('phase3a','phase3b','gt_body')} for i in report['intervals']],indent=2))


if __name__=='__main__':main()
