"""Offline only. Poses map rectified left camera i into left camera 0."""
import csv
import json
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation
from tools.kitti_dataset import KittiDataset, sha


def poses(path,count):
    raw = np.loadtxt(path,ndmin=2)
    if raw.shape!=(count,12) or not np.isfinite(raw).all():
        raise ValueError("Expected one finite row of 12 entries per image pair")
    T = np.repeat(np.eye(4)[None],count,axis=0)
    T[:,:3,:] = raw.reshape(count,3,4)
    R = T[:,:3,:3]
    if (not np.allclose(R.transpose(0,2,1)@R,np.eye(3),atol=1e-6,rtol=0)
            or np.any(np.linalg.det(R)<=0) or not np.allclose(T[0],np.eye(4),atol=1e-6)):
        raise ValueError("Invalid KITTI pose convention or rotation")
    # Published decimal matrices contain rounding at ~1e-7.
    U,_,V = np.linalg.svd(R)
    T[:,:3,:3] = U@V
    return T


def error(estimated,reference):
    E = np.linalg.inv(estimated)@reference
    return float(np.linalg.norm(E[:3,3])),float(np.degrees(Rotation.from_matrix(E[:3,:3]).magnitude()))


def evaluate(records,times,gt):
    if not records or len(times)!=len(gt):
        raise ValueError('Missing camera or reference records')
    rows = []
    segments = []
    active = None
    for i,r in enumerate(records):
        j = i+1
        if (r['source_id'],r['target_id'],r['source_timestamp_ns'],r['target_timestamp_ns']) != (i,j,times[i],times[j]):
            raise ValueError('Unmatched or missing attempt')
        row = dict(source=i,target=j,a_ns=times[i],b_ns=times[j],accepted=r['success'],
                   segment=r.get('segment_id'),method=r.get('chosen_method'),status=r['status'])
        rows.append(row)
        if not r['success']:
            active = None
            continue
        if active is None:
            if r['segment_id'] in [s['segment'] for s in segments]:
                raise ValueError('Segment reused after loss')
            active = dict(segment=r['segment_id'],start=i,end=i,vo_path_m=0.,gt_path_m=0.,poses=[np.eye(4).tolist()])
            segments.append(active)
            T = np.eye(4)
        if active['segment']!=r['segment_id']:
            raise ValueError('Unexpected segment change')
        D = np.array(r['transformation_matrix'],float)
        if (D.shape!=(4,4) or not np.all(np.isfinite(D)) or
                not np.allclose(D[3],[0,0,0,1]) or np.linalg.det(D[:3,:3])<=0 or
                not np.allclose(D[:3,:3].T@D[:3,:3],np.eye(3),atol=1e-7,rtol=0)):
            raise ValueError('Invalid increment')
        T = T@D
        np.testing.assert_allclose(T,r['current_pose'],atol=1e-8,rtol=0)
        G = np.linalg.inv(gt[i])@gt[j]
        target = np.linalg.inv(gt[active['start']])@gt[j]
        vo_m,vo_deg = error(np.eye(4),D)
        gt_m,gt_deg = error(np.eye(4),G)
        re,rr = error(D,G)
        ae,ar = error(T,target)
        row.update(vo_m=vo_m,gt_m=gt_m,vo_deg=vo_deg,gt_deg=gt_deg,rpe_m=re,rpe_deg=rr,
                   position_error_m=ae,orientation_error_deg=ar)
        active['end'] = j
        active['vo_path_m'] += vo_m
        active['gt_path_m'] += gt_m
        active['poses'].append(T.tolist())
        active.update(endpoint_error_m=ae,endpoint_orientation_deg=ar,
                      vo_displacement_m=float(np.linalg.norm(T[:3,3])),
                      gt_displacement_m=float(np.linalg.norm(target[:3,3])))
    accepted = [r for r in rows if r['accepted']]
    for s in segments:
        errors = [r['position_error_m'] for r in accepted if r['segment']==s['segment']]
        s['ate_rmse_m'] = float(np.sqrt(np.mean(np.square([0.]+errors))))
    result = dict(attempted=len(rows),accepted=len(accepted),segments=segments,
                  connected=len(accepted)==len(rows) and len(segments)==1)
    for key in ('rpe_m','rpe_deg'):
        errors = [r[key] for r in accepted]
        result[key+'_rmse'] = float(np.sqrt(np.mean(np.square(errors)))) if errors else None
    return rows,result


def main(root,run):
    data = KittiDataset(root)
    path = root/'data_odometry_poses/dataset/poses/00.txt'
    records = json.loads((run/'results.json').read_text())
    if len(records)!=20:
        raise ValueError('Incomplete smoke run')
    rows,result = evaluate(records,data.times,poses(path,len(data.times)))
    result['reference_sha256'] = sha(path)
    for row,r in zip(rows,records):
        row.update(seconds=r['elapsed_seconds'],features=r.get('feature_counts'),stereo=r.get('stereo_matches'),
                   triangulated=[s['valid_points'] for s in r.get('stereo_geometry',[])],
                   temporal=r.get('temporal_matches'),support=r.get('correspondence_count'),
                   translation=r.get('translation'),rotvec_deg=r.get('rotation_vector_deg'))
    with (run/'accuracy.csv').open('x',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    with (run/'accuracy.json').open('x') as f:
        json.dump(result,f,indent=2,allow_nan=False)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
