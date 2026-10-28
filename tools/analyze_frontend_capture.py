"""Offline geometric diagnostics. Dataset depth/GT never enter online VO."""
import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np
import cv2
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from visual_slam.evaluation import load_ground_truth,associate_timestamps


def read_airsim_pfm(path):
    """AirSim Python writer/reader preserve row order (no PFM vertical flip)."""
    with open(path,'rb') as f:
        if f.readline().strip()!=b'Pf':raise ValueError('Expected grayscale PFM')
        width,height=map(int,f.readline().split());scale=float(f.readline())
        if abs(scale)!=1.:raise ValueError('Unverified depth scale')
        data=np.fromfile(f,dtype='<f4' if scale<0 else '>f4')
    if data.size!=width*height:raise ValueError('Truncated depth image')
    return data.reshape(height,width)


def quantiles(values):
    a=np.asarray(values);a=a[np.isfinite(a)]
    if not len(a):return None
    return dict(zip(('min','p10','median','p90','p95','p99','max'),map(float,np.percentile(a,[0,10,50,90,95,99,100]))))


def coverage(uv):
    uv=np.asarray(uv).reshape(-1,2);valid=uv[(uv>=0).all(axis=1)&(uv<1024).all(axis=1)]
    if len(valid)<3:return dict(count=len(uv),valid_count=len(valid))
    bins=np.clip((valid/256).astype(int),0,3);counts=np.bincount(bins[:,1]*4+bins[:,0],minlength=16)
    return dict(count=len(uv),valid_count=len(valid),unique_rounded_pixels=len(np.unique(np.rint(valid),axis=0)),
        hull_fraction=float(cv2.contourArea(cv2.convexHull(valid.astype(np.float32)))/1024**2),
        occupied_4x4_cells=int((counts>0).sum()),largest_cell_fraction=float(counts.max()/len(valid)),cell_counts=counts.tolist())


def depth_at(depth,uv):
    uv=np.asarray(uv).reshape(-1,2);ix=np.rint(uv).astype(int)
    valid=(ix[:,0]>=0)&(ix[:,0]<depth.shape[1])&(ix[:,1]>=0)&(ix[:,1]<depth.shape[0])
    z=np.full(len(uv),np.nan);z[valid]=depth[ix[valid,1],ix[valid,0]]
    z[(z<=0)|~np.isfinite(z)]=np.nan
    return z


def transform(value,method):
    if value.get('summary',{}).get('status')!='success':return None
    T=np.eye(4);T[:3,:3]=value['rotation'];T[:3,3]=value['translation']
    return np.linalg.inv(T) if method=='kabsch' else T


def rotation_stats(rotations):
    cumulative=np.eye(3);local=[];reference=[];composed=[]
    for R in rotations:
        v=Rotation.from_matrix(R).as_rotvec();local.append(v);reference.append(cumulative@v)
        cumulative=cumulative@R;composed.append(Rotation.from_matrix(cumulative).as_rotvec())
    local,reference,composed=map(np.asarray,(local,reference,composed))
    magnitudes=np.linalg.norm(local,axis=1);total=float(magnitudes.sum());net=float(np.linalg.norm(composed[-1]))
    adjacent=np.sum(reference[:-1]*reference[1:],axis=1)
    denom=np.linalg.norm(reference[:-1],axis=1)*np.linalg.norm(reference[1:],axis=1)
    cos=np.divide(adjacent,denom,out=np.zeros_like(adjacent),where=denom>1e-15)
    return dict(sum_angles_deg=float(np.degrees(total)),endpoint_angle_deg=float(np.degrees(net)),
        cancellation_fraction=1-net/total if total else 0.,mean_reference_rotvec_deg=np.degrees(reference.mean(axis=0)).tolist(),
        demeaned_reference_rms_deg=float(np.degrees(np.sqrt(np.mean(np.sum((reference-reference.mean(axis=0))**2,axis=1))))),
        opposing_adjacent_fraction=float(np.mean(cos<0)) if len(cos) else 0.,
        per_step_local_rotvec_deg=np.degrees(local).tolist(),per_step_reference_rotvec_deg=np.degrees(reference).tolist(),
        composed_rotvec_deg=np.degrees(composed).tolist())


def analyze_pair(meta,arrays,depth):
    result=dict(index=meta['index'],timings=meta['timings'],frontend_wall_s=meta['frontend_wall_s'],
        temporal_fallback_calls=len(meta['timings'].get('temporal_descriptor_fallback',[])))
    result['features']={k:coverage(a) for k,a in arrays.items() if k.startswith('features_')}
    result['stereo']={}
    for n in (0,1):
        uv=arrays[f'tri_{n}_uv_left'];right=arrays[f'tri_{n}_uv_right'];xyz=arrays[f'tri_{n}_xyz_mm']/1000
        disparity=uv[:,0]-right[:,0]
        entry=dict(triangulated_count=len(xyz),vertical_residual_px=quantiles(abs(uv[:,1]-right[:,1])),
            disparity_px=quantiles(disparity),depth_m=quantiles(xyz[:,2]),
            relative_depth_sensitivity_per_pixel=quantiles(1/disparity),
            depth_sigma_m_for_one_pixel_disparity=quantiles(xyz[:,2]**2/(610.17784*.31)))
        if n==0:
            truth=depth_at(depth,uv);flipped=depth_at(depth[::-1],uv)
            entry.update(depth_ratio_native=quantiles(xyz[:,2]/truth),depth_ratio_flipped=quantiles(xyz[:,2]/flipped),
                relative_depth_error=quantiles((xyz[:,2]-truth)/truth),
                implied_baseline_m=quantiles(disparity*truth/610.17784))
        result['stereo'][str(n)]=entry
    xyz=arrays['corr_xyz0_mm']/1000;uv=arrays['corr_uv1']
    result['correspondences']=dict(count=len(xyz),spatial_singular_values_m=np.linalg.svd(xyz-xyz.mean(axis=0),compute_uv=False).tolist())
    for method,value in meta['comparison'].items():
        D=transform(value,method)
        if D is None:result[method]=dict(status=value['summary']['status']);continue
        P=np.linalg.inv(D);rv,_=cv2.Rodrigues(P[:3,:3]);K=np.array([[610.17784,0,512],[0,610.17784,512],[0,0,1.]])
        proj,J=cv2.projectPoints(xyz,rv,P[:3,3],K,None);res=proj[:,0]-uv
        mask=np.zeros(len(xyz),dtype=bool);mask[value['summary']['inlier_indices']]=True
        rows=np.repeat(mask,2);J=J[rows,:6].copy();J[:,3:]*=np.median(xyz[:,2])
        sv=np.linalg.svd(J,compute_uv=False)
        result[method]=dict(status='success',inliers=int(mask.sum()),inlier_ratio=float(mask.mean()),
            residual_all_px=quantiles(np.linalg.norm(res,axis=1)),residual_inliers_px=quantiles(np.linalg.norm(res[mask],axis=1)),
            mean_inlier_residual_vector_px=res[mask].mean(axis=0).tolist(),coverage=coverage(uv[mask]),
            scaled_pose_jacobian_condition=float(sv[0]/sv[-1]),scaled_pose_jacobian_singular_values=sv.tolist())
    if 'stage2_xyz0_mm' in arrays:
        points=arrays['stage2_xyz0_mm']/1000;keep=arrays['stage3_kept'];z=depth_at(depth,arrays['stage2_uv0'])
        result['stage3']=dict(before=len(keep),after=int(keep.sum()),kept_fraction=float(keep.mean()),
            depth_relative_bias_kept=quantiles((points[keep,2]-z[keep])/z[keep]),
            depth_relative_bias_rejected=quantiles((points[~keep,2]-z[~keep])/z[~keep]))
    return result


def main():
    p=argparse.ArgumentParser()
    for k in ('capture','dataset','output'):p.add_argument('--'+k,required=True)
    args=p.parse_args();root=Path(args.capture);dataset=Path(args.dataset);out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    gt,ts=load_ground_truth(dataset/'gt.txt','tracked_to_reference');report={}
    for folder in root.iterdir():
        if not folder.is_dir():continue
        results=[];rotations={'pnp':[],'kabsch':[],'gt':[]};summary=[]
        for path in sorted(folder.glob('[0-9]*.json')):
            meta=json.loads(path.read_text());arrays=dict(np.load(path.with_suffix('.npz')))
            depth=read_airsim_pfm(dataset/'image0/depth'/f'{meta["frame_info"]["frame_t_number"]}.pfm')
            d=analyze_pair(meta,arrays,depth);results.append(d)
            indices=associate_timestamps([meta['frame_info']['frame_t_timestamp_ns'],meta['frame_info']['frame_t1_timestamp_ns']],ts)
            rotations['gt'].append(gt[indices[0]][:3,:3].T@gt[indices[1]][:3,:3])
            for method in ('pnp','kabsch'):
                T=transform(meta['comparison'][method],method)
                if T is not None:rotations[method].append(T[:3,:3])
            summary.append(dict(index=meta['index'],pnp_inliers=d['pnp'].get('inliers'),
                pnp_median_reprojection_px=d['pnp'].get('residual_inliers_px',{}).get('median'),
                pnp_coverage=d['pnp'].get('coverage',{}).get('hull_fraction'),
                pnp_jacobian_condition=d['pnp'].get('scaled_pose_jacobian_condition'),
                stage3_kept_fraction=d.get('stage3',{}).get('kept_fraction'),
                depth_median_ratio=d['stereo']['0']['depth_ratio_native']['median'],
                temporal_fallback_calls=d['temporal_fallback_calls'],frontend_wall_s=d['frontend_wall_s']))
        if not results:continue
        (out/f'{folder.name}_geometry.json').write_text(json.dumps(results,indent=2,allow_nan=False))
        with (out/f'{folder.name}_summary.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=summary[0]);writer.writeheader();writer.writerows(summary)
        report[folder.name]={k:rotation_stats(v) for k,v in rotations.items() if len(v)==len(results)}
        report[folder.name]['pairs']=len(results)
    (out/'rotation_analysis.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps({n:{k:{x:v[x] for x in ('sum_angles_deg','endpoint_angle_deg','cancellation_fraction','opposing_adjacent_fraction')} for k,v in r.items() if isinstance(v,dict)} for n,r in report.items()},indent=2))


if __name__=='__main__':main()
