"""Compare actual image-pipeline runs with the frozen Phase 3C baseline."""
import argparse,csv,json,sys
from pathlib import Path
import numpy as np
import cv2
from scipy.spatial.transform import Rotation
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.analyze_frontend_capture import rotation_stats,coverage,quantiles,transform
from visual_slam.evaluation import load_ground_truth,associate_timestamps


def quality(x,uv,D):
    P=np.linalg.inv(D);rv,_=cv2.Rodrigues(P[:3,:3]);K=np.array([[610.17784,0,512],[0,610.17784,512],[0,0,1.]])
    pred,J=cv2.projectPoints(x,rv,P[:3,3],K,None);res=uv-pred[:,0]
    J=J[:,:6].copy();J[:,3:]*=np.median(x[:,2]);sv=np.linalg.svd(J,compute_uv=False)
    cells=np.clip((uv/256).astype(int),0,3);cells=cells[:,1]*4+cells[:,0]
    return dict(count=len(x),residual_median_px=float(np.median(np.linalg.norm(res,axis=1))),
        signed_residual_mean_px=res.mean(axis=0).tolist(),condition=float(sv[0]/sv[-1]),coverage=coverage(uv),
        cell_mean_residual_px={str(i):res[cells==i].mean(axis=0).tolist() for i in range(16) if np.any(cells==i)})


def main():
    p=argparse.ArgumentParser()
    for k in ('root','previous','dataset','output'):p.add_argument('--'+k,required=True)
    args=p.parse_args();root=Path(args.root);old=Path(args.previous);out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    gt,stamps=load_ground_truth(Path(args.dataset)/'gt.txt','tracked_to_reference');report={}
    for plan in json.loads((root/'candidate_plan.json').read_text()):
        name=plan['name'];candidate=root/'candidate_captures'/name
        assert (candidate/'summary.json').exists(),'Incomplete candidate'
        prior=old/'paired_final'/f'{name}_rigid_consensus.json'
        cached={r['index']:r for r in json.loads(prior.read_text())} if prior.exists() else None
        records=[];methods={k:[] for k in ('baseline','candidate')};truth=[];positions=[]
        for i in range(plan['start'],plan['start']+plan['count']):
            cm=json.loads((candidate/f'{i:04d}.json').read_text());ca=dict(np.load(candidate/f'{i:04d}.npz'))
            path=old/'captures'/name if cached else root/'validation_captures'/name
            bm=json.loads((path/f'{i:04d}.json').read_text());ba=dict(np.load(path/f'{i:04d}.npz'))
            assert bm['frame_info']==cm['frame_info'];assert bm['image_sha256']==cm['image_sha256']
            info=cm['frame_info'];ids=associate_timestamps([info['frame_t_timestamp_ns'],info['frame_t1_timestamp_ns']],stamps)
            assert list(ids)==[i,i+1]
            G=gt[i][:3,:3].T@gt[i+1][:3,:3];truth.append(G)
            if not positions:positions.append(gt[i][:3,3])
            positions.append(gt[i+1][:3,3])
            r=dict(index=i,frame_info=info,gt_angle_deg=float(np.degrees(Rotation.from_matrix(G).magnitude())))
            for label,meta,a in [('baseline',bm,ba),('candidate',cm,ca)]:
                c=cached[i] if label=='baseline' and cached else meta
                method={'PnP+RANSAC':'pnp','Kabsch+RANSAC':'kabsch'}.get(c['chosen_method'],c['chosen_method'])
                D=transform(c['comparison'][method],method) if c.get('success') and method in c['comparison'] else None
                entry=dict(success=D is not None,method=method,frontend_wall_s=meta['frontend_wall_s'])
                if D is not None:
                    if label=='baseline' and cached:
                        j=c['prefilter_indices'];x=a['stage2_xyz0_mm'][j]/1000;uv=a['stage2_uv1'][j]
                    else:x=a['corr_xyz0_mm']/1000;uv=a['corr_uv1']
                    entry.update(increment=D.tolist(),quality=quality(x,uv,D),pnp_inliers=c['comparison']['pnp']['summary'].get('num_inliers'),
                        rotation_deg=float(np.degrees(Rotation.from_matrix(D[:3,:3]).magnitude())),step_m=float(np.linalg.norm(D[:3,3])))
                    K=transform(c['comparison']['kabsch'],'kabsch');P=transform(c['comparison']['pnp'],'pnp')
                    if K is not None and P is not None:
                        entry['pnp_kabsch_rotation_disagreement_deg']=float(np.degrees(Rotation.from_matrix(K[:3,:3].T@P[:3,:3]).magnitude()))
                    methods[label].append(D)
                r[label]=entry
            records.append(r)
        summary=dict(pairs=len(records),gt_rotation=rotation_stats(truth),methods={},independent_validation=name.startswith('validation_'))
        pos=np.array(positions);summary['gt_body_path_m']=float(np.linalg.norm(np.diff(pos,axis=0),axis=1).sum());summary['gt_body_endpoint_m']=float(np.linalg.norm(pos[-1]-pos[0]))
        for label,ds in methods.items():
            s=dict(failures=len(records)-len(ds))
            if not s['failures']:
                pose=np.eye(4)
                for D in ds:pose=pose@D
                s.update(rotation=rotation_stats([D[:3,:3] for D in ds]),camera_path_m=float(sum(np.linalg.norm(D[:3,3]) for D in ds)),
                    camera_endpoint_m=float(np.linalg.norm(pose[:3,3])),
                    angle_magnitude_difference_rmse_deg_NOT_RPE=float(np.sqrt(np.mean([(r[label]['rotation_deg']-r['gt_angle_deg'])**2 for r in records]))),
                    correspondence_count=quantiles([r[label]['quality']['count'] for r in records]),
                    pnp_condition=quantiles([r[label]['quality']['condition'] for r in records]),
                    pnp_kabsch_disagreement=quantiles([r[label].get('pnp_kabsch_rotation_disagreement_deg',np.nan) for r in records]))
            summary['methods'][label]=s
        report[name]=summary
        (out/f'{name}_pairs.json').write_text(json.dumps(records,indent=2,allow_nan=False))
        rows=[]
        for r in records:
            row=dict(index=r['index'],source_id=r['frame_info']['frame_t_number'],target_id=r['frame_info']['frame_t1_number'],gt_angle_deg=r['gt_angle_deg'])
            for label in methods:
                v=r[label];row[label+'_success']=v['success']
                if v['success']:
                    row.update({label+'_'+k:v[k] for k in ('rotation_deg','step_m','pnp_inliers')})
                    row.update({label+'_'+k:v['quality'][k] for k in ('count','condition','residual_median_px')})
            rows.append(row)
        with (out/f'{name}.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
        fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
        for label in methods:
            s=summary['methods'][label]
            if s['failures']:continue
            v=np.array(s['rotation']['per_step_reference_rotvec_deg'])
            for k,axis in enumerate('xyz'):axes[0,0].plot(v[:,k],label=label+' '+axis,linestyle='-' if label=='baseline' else '--')
            axes[0,1].plot(np.linalg.norm(s['rotation']['composed_rotvec_deg'],axis=1),label=label)
            axes[1,0].plot([r[label]['quality']['residual_median_px'] for r in records],label=label)
            axes[1,1].plot([r[label]['quality']['condition'] for r in records],label=label)
        axes[0,1].plot(np.linalg.norm(summary['gt_rotation']['composed_rotvec_deg'],axis=1),color='black',label='GT invariant angle')
        for ax,title,y in zip(axes.ravel(),['Signed rotation vectors in initial optical basis','Composed angle (not full orientation error)','Median reprojection residual','Depth-scaled PnP conditioning'],['degrees','degrees','pixels','condition']):
            ax.set(title=title,xlabel='pair',ylabel=y);ax.grid(alpha=.2);ax.legend(fontsize=8)
        fig.suptitle(name+' — actual image extraction; no fitted mounting or time offset')
        fig.savefig(out/f'{name}.png',dpi=140);plt.close(fig)
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':main()
