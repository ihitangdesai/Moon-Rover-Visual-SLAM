"""SE(3) closure diagnostics with exact source/target conventions; no alignment."""
import argparse,csv,json,sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from visual_slam.evaluation import load_ground_truth,associate_timestamps


def size(T):return dict(rotation_deg=float(np.degrees(Rotation.from_matrix(T[:3,:3]).magnitude())),translation_m=float(np.linalg.norm(T[:3,3])))


def main():
    p=argparse.ArgumentParser();p.add_argument('--experiments',required=True);p.add_argument('--captures',required=True);p.add_argument('--dataset',required=True);a=p.parse_args();out=Path(a.experiments);records=json.loads((out/'summary.json').read_text());by={r['job']['name']:r for r in records};gt,ts=load_ground_truth(Path(a.dataset)/'gt.txt','tracked_to_reference');rows=[];same=[];zeros=[]
    for r in records:
        j=r['job'];row=dict(name=j['name'],source=j['source'],target=j['target'],kind=j['kind'],success=r['success'],status=r['status'],seconds=r['seconds'])
        if not r['success']:rows.append(row);continue
        D=np.array(r['increment']);row.update(size(D))
        z=np.load(out/j['name']/'measurements.npz');obj=z['pnp_object_m'];uv=z['pnp_target_uv'];projected=obj[:,:2]/obj[:,2,None]*610.17784+512
        row.update(raw_temporal=len(z['raw_source_uv']),validated_temporal=len(z['temporal_source_uv']),pnp_points=len(obj),pnp_inliers=len(z['pnp_inliers']),
            left_self_reprojection_rms_px=float(np.sqrt(np.mean(np.sum((z['pnp_source_uv']-projected)**2,axis=1)))),median_pnp_pixel_displacement=np.median(uv-z['pnp_source_uv'],axis=0).tolist())
        label='static' if j['source']<100 else 'moving';folder='new_low_motion' if label=='static' else 'new_strong_turn'
        if j['kind']=='real':
            C=np.eye(4)
            for i in range(j['source'],j['target']):old=json.loads((Path(a.captures)/folder/f'{i:04d}.json').read_text());C=C@np.array(old['vo_increment'])
            row['direct_vs_composed']=size(np.linalg.inv(C)@D)
            indices=associate_timestamps(r['actual_image_ids'],ts);G=np.linalg.inv(gt[indices[0]])@gt[indices[1]];row['gt_angle_deg']=size(G)['rotation_deg'];row['direct_angle_difference_deg']=abs(row['rotation_deg']-row['gt_angle_deg']);row['composed_angle_difference_deg']=abs(size(C)['rotation_deg']-row['gt_angle_deg'])
            if j['name'].endswith('consecutive'):same.append(dict(name=j['name'],max_matrix_difference=float(np.max(abs(C-D)))))
        elif j['kind']=='reverse':
            gap=j['source']-j['target'];name=label+('_consecutive' if gap==1 else f'_gap{gap}_0');F=np.array(by[name]['increment']);row['forward_reverse_closure']=size(F@D)
        elif j['kind']=='zero':zeros.append(dict(name=j['name'],**size(D),exact_temporal_fraction=float(np.mean(np.linalg.norm(uv-z['pnp_source_uv'],axis=1)<1e-9))))
        rows.append(row)
    result=dict(convention='D_ab maps camera b into camera a. Compare inv(composed)@direct; forward@reverse. Reverse synthetic processing timestamps are not GT time.',rows=rows,first_pair_reproduction=same,zero=zeros,completed=len(records),accepted=sum(r['success'] for r in records),peak_working_set=max(r['memory'][1] for r in records),processing_seconds=sum(r['seconds'] for r in records))
    with (out/'temporal_analysis.json').open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps(dict(reproduction=same,zero=zeros,completed=result['completed'],accepted=result['accepted']),indent=2))


if __name__=='__main__':main()
