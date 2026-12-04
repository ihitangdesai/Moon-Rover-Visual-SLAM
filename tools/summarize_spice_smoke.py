"""Offline estimated-camera diagnostics only; never reads GT or fits alignment."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);args=p.parse_args()
    root=Path(args.run);out=root/'analysis';out.mkdir(exist_ok=False)
    records=json.loads((root/'results.json').read_text())
    poses=json.loads((root/'pose_records.json').read_text())
    completion=json.loads((root/'completion.json').read_text())
    resources=json.loads((root/'resource_monitor.json').read_text())
    successful=[r for r in records if r['success']]
    rows=[]
    for r in records:
        row={k:r[k] for k in ('source_id','target_id','source_timestamp_ns','target_timestamp_ns',
            'dt_seconds','success','status','chosen_method','segment_id','elapsed_seconds')}
        for key in ('raw_temporal_matches','temporal_matches','rigid_filter_input','rigid_filter_output','correspondence_count'):
            row[key]=r.get(key)
        for i,name in enumerate(('left_source','right_source','left_target','right_target')):
            row[name+'_features']=r.get('feature_counts',[None]*4)[i]
        for i,name in enumerate(('source','target')):
            row[name+'_stereo_matches']=r.get('stereo_matches',[None]*2)[i]
            geometry=r.get('stereo_geometry',[{},{}])[i]
            row[name+'_valid_points']=geometry.get('valid_points')
            row[name+'_positive_depth']=geometry.get('positive_depth')
            for side in ('P_left','P_right'):
                row[name+'_'+side+'_mean_residual_px']=geometry.get(side+'_residual_px',{}).get('mean')
        for method in ('pnp','kabsch'):
            s=(r.get('pose_comparison') or {}).get(method,{}).get('summary',{})
            row[method+'_status']=s.get('status');row[method+'_inliers']=s.get('num_inliers')
        if r['success']:
            t=np.array(r['translation']);rot=Rotation.from_matrix(r['rotation']).as_rotvec()
            row.update(translation_m=float(np.linalg.norm(t)),rotation_deg=float(np.degrees(np.linalg.norm(rot))))
            row.update({f't_{axis}_m':float(t[j]) for j,axis in enumerate('xyz')})
            row.update({f'r_{axis}_deg':float(np.degrees(rot[j])) for j,axis in enumerate('xyz')})
        rows.append(row)
    columns=list(dict.fromkeys(k for row in rows for k in row))
    with (out/'per_pair.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=columns);w.writeheader();w.writerows(rows)
    segments=[]
    for seg in sorted({p['segment_id'] for p in poses}):
        pp=[p for p in poses if p['segment_id']==seg];T=[np.array(p['pose']) for p in pp]
        for a,b in zip(pp,pp[1:]):
            r=next(r for r in successful if r['source_id']==a['frame_id'] and r['target_id']==b['frame_id'] and r['segment_id']==seg)
            np.testing.assert_allclose(np.array(a['pose'])@r['transformation_matrix'],b['pose'],atol=1e-10)
        segments.append(dict(segment_id=seg,frames=[p['frame_id'] for p in pp],
            path_m=float(sum(np.linalg.norm(b[:3,3]-a[:3,3]) for a,b in zip(T,T[1:]))),
            displacement_m=float(np.linalg.norm(T[-1][:3,3]-T[0][:3,3])),
            final_position_m=T[-1][:3,3].tolist(),
            composed_rotation_deg=float(np.degrees(Rotation.from_matrix(T[0][:3,:3].T@T[-1][:3,:3]).magnitude()))))
    signed=np.array([Rotation.from_matrix(r['rotation']).as_rotvec() for r in successful])
    stage={}
    for r in records:
        for key,values in r.get('stage_seconds',{}).items():stage[key]=stage.get(key,0)+sum(values)
    residuals={}
    for side in ('P_left','P_right'):
        # Source and target reconstructions counted independently, including repeated interior images.
        arrays=[]
        for path in sorted(root.glob('geometry_*.npz')):
            with np.load(path) as z:
                arrays.extend(z[k] for k in z.files if k.endswith(side+'_residual_px'))
        values=np.linalg.norm(np.concatenate(arrays),axis=1)
        residuals[side]=dict(count=len(values),mean_px=float(values.mean()),median_px=float(np.median(values)),p95_px=float(np.percentile(values,95)))
    result=dict(attempted=len(records),accepted=len(successful),rejected=len(records)-len(successful),
        segments=segments,accumulated_rotation_deg=float(sum(row.get('rotation_deg',0) for row in rows)),
        adjacent_opposing_rotation_vectors=sum(bool(np.dot(signed[i],signed[i+1])<0)
            for i in range(len(successful)-1) if successful[i]['segment_id']==successful[i+1]['segment_id']
            and successful[i]['target_id']==successful[i+1]['source_id']),
        angular_diagnostic_limit='Adjacent local-camera bases; descriptive only, not GT rotation error',
        selected_estimators={name:sum(r['chosen_method']==name for r in successful) for name in {r['chosen_method'] for r in successful}},
        stage_seconds_inclusive=stage,stereo_residuals=residuals,completion=completion,resources=resources,
        physical_gt_metrics=False,experiment='OpenCV 4.12 secondary-environment smoke')
    (out/'summary.json').write_text(json.dumps(result,indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig=plt.figure(figsize=(11,4));ax=fig.add_subplot(121,projection='3d')
    for seg in segments:
        xyz=np.array([p['pose'] for p in poses if p['segment_id']==seg['segment_id']])[:,:3,3]
        ax.plot(*xyz.T,marker='.',label=f"Segment {seg['segment_id']}")
    ax.set(xlabel='Anchor-camera x (m)',ylabel='y (m)',zlabel='z (m)',title='Estimated camera trajectory; no GT accuracy claim')
    ax=fig.add_subplot(122)
    for j,axis in enumerate('xyz'):ax.plot([r['target_id'] for r in successful],np.degrees(signed[:,j]),label=axis)
    ax.set(xlabel='Published target image ID',ylabel='Increment rotvec component (degrees)',title='Local camera rotation increments');ax.legend()
    fig.tight_layout();fig.savefig(out/'estimated_trajectory_and_rotation.png',dpi=150);plt.close(fig)


if __name__=='__main__':main()
