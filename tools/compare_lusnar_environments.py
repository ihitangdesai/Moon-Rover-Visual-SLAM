"""Offline comparison of identical images under two recorded environments."""
import argparse,csv,hashlib,json,re,sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from visual_slam.evaluation import load_ground_truth,associate_timestamps
from tools.conditional_rotation import metrics,angle
from tools.analyze_spice_marker_rotation import csv_save


def log_populations(path):
    chunks=re.split(r'Processing frames (\d+) -> (\d+)',path.read_text(errors='replace'));result={}
    for j in range(1,len(chunks),3):
        text=chunks[j+2];features=re.search(r'Features: L_t=(\d+), R_t=(\d+), L_t1=(\d+), R_t1=(\d+)',text)
        def numbers(pattern):return [int(x) for x in re.findall(pattern,text)]
        result[(int(chunks[j]),int(chunks[j+1]))]=dict(features=list(map(int,features.groups())) if features else [],
            stereo_matches=numbers(r'Good stereo matches: (\d+)'),
            initial_temporal=numbers(r'Stage 1 - Initial matches: (\d+)'),
            temporal=numbers(r'Temporal matches: (\d+)'),rigid_support=numbers(r'Final correspondences: (\d+)'))
    return result


def stats(D):
    rv=np.array([R.from_matrix(d[:3,:3]).as_rotvec() for d in D]);T=np.eye(4)
    for d in D:T=T@d
    return dict(count=len(D),angles_deg=np.degrees(np.linalg.norm(rv,axis=1)).tolist(),
        accumulated_deg=float(np.degrees(np.linalg.norm(rv,axis=1)).sum()),
        net_deg=float(np.degrees(R.from_matrix(T[:3,:3]).magnitude())),
        opposing_adjacent=int(np.sum(np.sum(rv[:-1]*rv[1:],axis=1)<0)),
        path_m=float(sum(np.linalg.norm(d[:3,3]) for d in D)),displacement_m=float(np.linalg.norm(T[:3,3])),
        signed_camera_rotvec_deg=np.degrees(rv).tolist())


def main():
    p=argparse.ArgumentParser()
    for key in ('dataset','old','new','output'):p.add_argument('--'+key,required=True)
    a=p.parse_args();old=Path(a.old);new=Path(a.new);out=Path(a.output);out.mkdir(exist_ok=False)
    G,ts=load_ground_truth(Path(a.dataset)/'gt.txt','tracked_to_reference')
    logs=[log_populations(old.parent/'fresh_captures.log'),log_populations(new.parent/'execution.log')]
    summary={};allrows=[]
    for label,folder,start in [('static','new_low_motion',13),('moving','new_strong_turn',797)]:
        oldD=[];newD=[];refs=[];oldsuccess=newsuccess=0;offsets=[]
        for i in range(start,start+8):
            o=json.loads((old/folder/f'{i:04d}.json').read_text());n=json.loads((new/label/f'{i:04d}.json').read_text())
            assert o['frame_info']==n['frame_info'];assert o['image_sha256']==n['image_sha256']
            oldsuccess+=o['success'];newsuccess+=n['success']
            info=n['frame_info'];ids=(info['frame_t_number'],info['frame_t1_number'])
            gi=associate_timestamps(ids,ts);offsets.extend(abs(ids[j]-ts[k]) for j,k in enumerate(gi))
            ref=np.linalg.inv(G[gi[0]])@G[gi[1]]
            row=dict(interval=label,index=i,source_timestamp_ns=ids[0],target_timestamp_ns=ids[1],
                old_success=o['success'],new_success=n['success'],gt_angle_deg=float(np.degrees(R.from_matrix(ref[:3,:3]).magnitude())),
                old_population=logs[0][ids],new_population=logs[1][ids])
            if n['success'] and o['success']:
                method='pnp' if n['chosen_method']=='PnP+RANSAC' else 'kabsch'
                c=n['comparison'][method];D=np.eye(4);D[:3,:3]=c['rotation'];D[:3,3]=c['translation']
                if method=='kabsch':D=np.linalg.inv(D)
                O=np.array(o['vo_increment']);newD.append(D);oldD.append(O);refs.append(ref)
                old_pnp=o['pose_comparison']['pnp'];old_method='pnp' if np.allclose(O[:3,:3],old_pnp['rotation'],atol=1e-12,rtol=0) and np.allclose(O[:3,3],old_pnp['translation'],atol=1e-12,rtol=0) else 'other'
                row.update(old_method=old_method,new_method=method,old_angle_deg=float(np.degrees(R.from_matrix(O[:3,:3]).magnitude())),
                    new_angle_deg=float(np.degrees(R.from_matrix(D[:3,:3]).magnitude())),
                    version_rotation_difference_deg=angle(R.from_matrix(O[:3,:3]),R.from_matrix(D[:3,:3])),
                    old_translation_m=float(np.linalg.norm(O[:3,3])),new_translation_m=float(np.linalg.norm(D[:3,3])),
                    version_translation_vector_difference_m=float(np.linalg.norm(D[:3,3]-O[:3,3])),
                    new_increment=D.tolist(),old_increment=O.tolist())
                for version,comparison in [('old',o['pose_comparison']),('new',n['comparison'])]:
                    for estimator in ('pnp','kabsch'):
                        row[version+'_'+estimator+'_inliers']=comparison[estimator]['summary'].get('num_inliers')
                        row[version+'_'+estimator+'_status']=comparison[estimator]['summary'].get('status')
                with np.load(new/label/f'{i:04d}.npz') as z:
                    selected=n['comparison']['pnp']['summary']['inlier_indices']
                    new_support=np.c_[z['corr_uv0'][selected],z['corr_uv1'][selected]]
                    old_support=np.array([np.r_[t['source_pixels'][0],t['target_pixels'][0]] for t in o['mapping_tracks']])
                    sets=[set(map(tuple,np.round(x,6))) for x in (old_support,new_support)]
                    row.update(old_exported_unique_pixel_pairs=len(sets[0]),new_pnp_unique_pixel_pairs=len(sets[1]),common_unique_pixel_pairs=len(sets[0]&sets[1]))
            allrows.append(row)
        s=dict(attempted=8,old_accepted=oldsuccess,new_accepted=newsuccess,matched_success_count=len(newD),
            gt_max_header_difference_ns=max(offsets),old=stats(oldD),new=stats(newD),reference=stats(refs))
        # These intervals must be complete before reporting a connected composed comparison.
        if len(newD)!=8:
            for key in ('old','new','reference'):s[key]['net_deg']=s[key]['displacement_m']=None
        s['old_scalar']=metrics(s['old']['angles_deg'],s['reference']['angles_deg'])
        s['new_scalar']=metrics(s['new']['angles_deg'],s['reference']['angles_deg']);summary[label]=s
    oldprov=json.loads((old/'provenance.json').read_text());newprov=json.loads((new/'provenance.json').read_text())
    checks={k:newprov['source_sha256'][k]==v for k,v in oldprov['source_sha256'].items()}
    assert all(checks.values())
    summary['provenance']=dict(old_runtime={k:oldprov.get(k) for k in ('python','numpy','opencv','scipy')},
        new_runtime=newprov['runtime'],matching_production_hashes=checks,
        old_poses='raw vo_increment only; mapping and BA outputs excluded',
        support_comparison='Rounded six-decimal source/target left pixel pairs; old mapping export is a subset, not necessarily all raw correspondences',
        gt_sha256=hashlib.sha256((Path(a.dataset)/'gt.txt').read_bytes()).hexdigest())
    (out/'summary.json').write_text(json.dumps(summary,indent=2));(out/'pairs.json').write_text(json.dumps(allrows,indent=2))
    csv_save(out/'pairs.csv',[{k:v for k,v in r.items() if not isinstance(v,(dict,list))} for r in allrows])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,label in zip(axes,('static','moving')):
        s=summary[label]
        for key,name in [('old','OpenCV 5.0'),('new','OpenCV 4.12'),('reference','Body GT scalar')]:ax.plot(s[key]['angles_deg'],'o-',label=name)
        ax.set(title=label,xlabel='Pair offset',ylabel='Relative angle (degrees)');ax.legend()
    fig.tight_layout();fig.savefig(out/'lusnar_version_angles.png',dpi=150);plt.close(fig)


if __name__=='__main__':main()
