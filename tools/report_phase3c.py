"""Aggregate controlled Phase 3C evidence without physical-frame assumptions."""
import argparse,csv,json
from pathlib import Path
import sys
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.analyze_frontend_capture import coverage,quantiles,transform,rotation_stats
from visual_slam.evaluation import load_ground_truth,associate_timestamps


def main():
    p=argparse.ArgumentParser()
    for k in ('root','dataset','output'):p.add_argument('--'+k,required=True)
    args=p.parse_args();root=Path(args.root);dataset=Path(args.dataset);out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    aggregate=json.loads((root/'paired_final/summary.json').read_text());gt,ts=load_ground_truth(dataset/'gt.txt','tracked_to_reference')
    report=dict(physical_accuracy='unavailable: physical camera/body mounting unresolved',intervals={},timing={})
    for name,summary in aggregate.items():
        base=json.loads((root/f'paired_final/{name}_baseline.json').read_text())
        cand=json.loads((root/f'paired_final/{name}_rigid_consensus.json').read_text())
        geometry=json.loads((root/f'geometry_final/{name}_geometry.json').read_text())
        gt_rot=[];points=[];rows=[];max_replay_delta=0.;max_saved_pose=0.;old_rejected_consistent=[]
        oldpath=root.parent/f'phase3b_20261027/phase3b_runs/{name}/pose_records.csv'
        oldposes={}
        if oldpath.exists():
            with oldpath.open() as f:
                for r in csv.DictReader(f):oldposes[int(r['frame_id'])]=np.array([[float(r[f't{i}{j}']) for j in range(4)] for i in range(4)])
        for b,c,g in zip(base,cand,geometry):
            index=b['index'];assert c['index']==g['index']==index
            meta=json.loads((root/f'captures/{name}/{index:04d}.json').read_text());a=dict(np.load(root/f'captures/{name}/{index:04d}.npz'))
            stamps=[meta['frame_info']['frame_t_timestamp_ns'],meta['frame_info']['frame_t1_timestamp_ns']]
            i,j=associate_timestamps(stamps,ts);assert i==index and j==index+1
            if not points:points.append(gt[i][:3,3])
            points.append(gt[j][:3,3]);dg=gt[i][:3,:3].T@gt[j][:3,:3];gt_rot.append(dg)
            if oldposes:max_saved_pose=max(max_saved_pose,float(np.max(abs(np.array(meta['pose'])-oldposes[stamps[1]]))))
            if b['success']:
                original=transform(meta['comparison'][b['chosen_method']],b['chosen_method'])
                max_replay_delta=max(max_replay_delta,float(np.max(abs(np.array(b['increment'])-original))))
            uv=a['stage2_uv1'];x=a['stage2_xyz0_mm']/1000;y=a['stage2_xyz1_mm']/1000
            ids=c.get('prefilter_indices',[]);oldmask=a['stage3_kept'];accepted=np.zeros(len(x),bool);accepted[ids]=True
            row=dict(index=index,baseline_count=b['count'],rigid_count=c['count'],input_count=len(x),
                baseline_success=b['success'],rigid_success=c['success'],gt_angle_deg=float(np.degrees(Rotation.from_matrix(dg).magnitude())),
                baseline_hull=coverage(a['corr_uv1']).get('hull_fraction'),rigid_hull=coverage(uv[accepted]).get('hull_fraction'),
                baseline_condition=g['pnp'].get('scaled_pose_jacobian_condition'),
                source_frame_id=stamps[0],target_frame_id=stamps[1])
            if c['success']:
                ck=c['comparison']['kabsch']
                if ck['summary']['status']=='success':
                    residual=np.linalg.norm(x@np.array(ck['rotation']).T+ck['translation']-y,axis=1)
                    fraction=float(np.mean(residual[~oldmask]<1.)) if (~oldmask).any() else None
                    row['old_rejected_within_rigid_1m_fraction']=fraction
                    if fraction is not None:old_rejected_consistent.append(fraction)
                D=np.array(c['increment']);P=np.linalg.inv(D);rv,_=cv2.Rodrigues(P[:3,:3]);K=np.array([[610.17784,0,512],[0,610.17784,512],[0,0,1.]])
                projected,J=cv2.projectPoints(x[ids],rv,P[:3,3],K,None)
                errors=np.linalg.norm(projected[:,0]-uv[ids],axis=1)
                pnp=c['comparison']['pnp']['summary'];inliers=pnp.get('inlier_indices',[])
                row['rigid_pnp_residual_median_px']=float(np.median(errors[inliers])) if inliers else None
                mask=np.zeros(len(ids),bool);mask[inliers]=True
                jac=J[np.repeat(mask,2),:6].copy();jac[:,3:]*=np.median(x[ids,2])
                sv=np.linalg.svd(jac,compute_uv=False);row['rigid_condition']=float(sv[0]/sv[-1])
            for label,record in [('baseline',b),('rigid',c)]:
                if record['success']:
                    D=np.array(record['increment']);row[label+'_angle_deg']=float(np.degrees(Rotation.from_matrix(D[:3,:3]).magnitude()))
                    row[label+'_step_m']=float(np.linalg.norm(D[:3,3]))
            rows.append(row)
        with (out/f'{name}_comparison.csv').open('w',newline='') as f:
            keys=list(dict.fromkeys(k for r in rows for k in r));w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
        points=np.array(points);truth=rotation_stats(gt_rot)
        item=dict(pairs=len(rows),gt_own_origin_path_m=float(np.linalg.norm(np.diff(points,axis=0),axis=1).sum()),
            gt_own_origin_displacement_m=float(np.linalg.norm(points[-1]-points[0])),gt_rotation=truth,
            methods=summary,max_baseline_replay_increment_difference=max_replay_delta,
            max_capture_vs_saved_phase3b_pose_difference=max_saved_pose if oldposes else None,
            old_rejected_consistent_fraction=quantiles(old_rejected_consistent),
            correspondence_counts={k:quantiles([r[k] for r in rows]) for k in ('input_count','baseline_count','rigid_count')},
            conditioning={k:quantiles([r.get(k,np.nan) for r in rows]) for k in ('baseline_condition','rigid_condition')})
        for label in ('baseline','rigid'):
            values=[r[label+'_angle_deg']-r['gt_angle_deg'] for r in rows if label+'_angle_deg' in r]
            item[label+'_angle_difference_rmse_deg_NOT_RPE']=float(np.sqrt(np.mean(np.square(values))))
        report['intervals'][name]=item
        fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
        for label,key in [('baseline','baseline'),('rigid','rigid_consensus')]:
            s=summary[key]
            axes[0,0].plot([r[label+'_angle_deg'] for r in rows],label=label)
            axes[0,1].plot(np.linalg.norm(s['rotation']['composed_rotvec_deg'],axis=1),label=label)
            axes[1,0].plot([r[label+'_count'] for r in rows],label=label)
            axes[1,1].plot([r[label+'_condition'] for r in rows],label=label)
        axes[0,0].plot(np.linalg.norm(truth['per_step_local_rotvec_deg'],axis=1),label='GT angle',color='black')
        axes[0,1].plot(np.linalg.norm(truth['composed_rotvec_deg'],axis=1),label='GT net angle',color='black')
        for ax,title,y in zip(axes.ravel(),['Per-pair rotation magnitude (not RPE)','Composed orientation angle (not heading error)','Retained correspondence count','Scaled PnP Jacobian condition'],['degrees','degrees','count','condition number']):
            ax.set(title=title,xlabel='pair within interval',ylabel=y);ax.legend();ax.grid(alpha=.2)
        fig.suptitle(name+' — unchanged geometry, thresholds and paired seeds; no mounting fit')
        fig.savefig(out/f'{name}_diagnostics.png',dpi=150);plt.close(fig)
        # Predetermined first pair, display the same sparse point sample in both panels.
        first=base[0]['index'];meta=json.loads((root/f'captures/{name}/{first:04d}.json').read_text());a=dict(np.load(root/f'captures/{name}/{first:04d}.npz'))
        im=cv2.imread(str(dataset/'image0/color'/f'{meta["frame_info"]["frame_t_number"]}.png'),cv2.IMREAD_GRAYSCALE)
        sample=np.arange(0,len(a['stage2_uv0']),max(1,len(a['stage2_uv0'])//250));masks=[a['stage3_kept'],np.isin(np.arange(len(a['stage2_uv0'])),cand[0]['prefilter_indices'])]
        fig,axes=plt.subplots(1,2,figsize=(12,6),layout='constrained')
        for ax,label,mask in zip(axes,['Original raw-motion gate','Rigid consensus'],masks):
            ax.imshow(im,cmap='gray');uv=a['stage2_uv0'][sample]
            for kept,color in [(False,'orange'),(True,'lime')]:
                subset=mask[sample]==kept;ax.scatter(uv[subset,0],uv[subset,1],s=7,c=color,label='retained' if kept else 'rejected')
            ax.set_title(f'{label}: {mask.sum()}/{len(mask)} retained');ax.legend();ax.axis('off')
        fig.suptitle(f'{name} pair {first}: same sparse display sample; all-point counts in titles')
        fig.savefig(out/f'{name}_correspondences.png',dpi=130);plt.close(fig)
    for label in ('baseline','corrected'):
        m=json.loads((root/f'timing_{label}/heldout_pair_100/0100.json').read_text())
        report['timing'][label]=dict(frontend_wall_s=m['frontend_wall_s'],image_load_s=m['image_load_s'],stages=m['timings'])
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':main()
