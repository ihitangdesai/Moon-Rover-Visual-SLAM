"""Offline sequence 04 metrics. No imports from the estimator."""
import csv
import json
import re
from pathlib import Path
import sys

import numpy as np
from scipy.stats import spearmanr
from tools.kitti_dataset import KittiDataset, sha
from tools.kitti_evaluate import poses, error, evaluate

LENGTHS = range(100, 801, 100)


def distances(gt):
    return np.r_[0., np.cumsum(np.linalg.norm(np.diff(gt[:, :3, 3], axis=0), axis=1))]


def windows(gt, segments):
    # Devkit starts on the global frame grid even when tracking is interrupted.
    dist = distances(gt)
    rows = []
    for i in range(0, len(gt), 10):
        for length in LENGTHS:
            j = int(np.searchsorted(dist, dist[i]+length, side='right'))
            if j == len(gt):
                break
            row = dict(start=i, end=j, length=length, actual_m=dist[j]-dist[i], valid=False)
            rows.append(row)
            for seg in segments:
                a = seg['start']
                if a <= i and j <= seg['end']:
                    x, y = (np.array(seg['poses'][k-a]) for k in (i,j))
                    m, deg = error(np.linalg.solve(x,y), np.linalg.solve(gt[i],gt[j]))
                    row.update(valid=True, segment=seg['segment'], translation_pct=100*m/length,
                               rotation_deg_m=deg/length)
                    break
    return rows


def stats(values):
    if not len(values):
        return None
    return dict(mean=float(np.mean(values)), rmse=float(np.sqrt(np.mean(np.square(values)))),
                **dict(zip(('min','p10','median','p90','max'), np.percentile(values,[0,10,50,90,100]))))


def summarize(wins):
    result = {}
    for length in LENGTHS:
        selected = [w for w in wins if w['length']==length]
        valid = [w for w in selected if w['valid']]
        result[length] = dict(available=len(selected), valid=len(valid), excluded=len(selected)-len(valid),
                              coverage_pct=100*len(valid)/len(selected) if selected else None,
                              **{k:stats([w[k] for w in valid]) for k in ('translation_pct','rotation_deg_m')})
    return result


def decompose(gt, seg, rows):
    """Exact vector identity in segment initial coordinates. Interaction assigned to rotation."""
    a = seg['start']
    local = np.linalg.inv(gt[a]) @ gt[a:seg['end']+1]
    v = np.array(seg['poses'])
    shift = np.zeros(3)
    turning = np.zeros(3)
    for k in range(len(v)-1):
        u = np.linalg.solve(v[k], v[k+1])[:3,3]
        g = np.linalg.solve(local[k],local[k+1])[:3,3]
        R = local[k,:3,:3]
        shift += R @ (u-g)
        turning += (v[k,:3,:3]-R) @ u
        delta = v[k+1,:3,3]-local[k+1,:3,3]
        np.testing.assert_allclose(shift+turning,delta,atol=1e-8)
        rows[a+k].update(translation_term_m=np.linalg.norm(shift), rotation_term_m=np.linalg.norm(turning),
                         signed_position_error=delta.tolist())
    seg.update(translation_term=shift.tolist(), rotation_term=turning.tolist())


def read(path):
    return json.loads(path.read_text())


def verify_windows(gt, records, wins):
    """Independent float32 distance scan like evaluate_odometry.cpp, edge-by-edge check."""
    dx = np.diff(gt[:,:3,3],axis=0).astype(np.float32)
    dist = np.zeros(len(gt),dtype=np.float32)
    dist[1:] = np.cumsum(np.sqrt(np.sum(dx**2,axis=1)))
    ids = []
    for a in range(0,len(gt),10):
        for length in LENGTHS:
            for b in range(a,len(gt)):
                if dist[b] > dist[a]+np.float32(length):
                    ids.append((a,b,length))
                    break
    if ids != [(w['start'],w['end'],w['length']) for w in wins]:
        raise ValueError('Mismatch with KITTI float distance scan')
    for w in wins:
        a,b,L = w['start'],w['end'],w['length']
        gaps = [i for i in range(a,b) if not records[i]['success']]
        if w['valid'] != (not gaps):
            raise ValueError('Segment coverage mismatch')
        w.update(missing_edge_sources=gaps, exclusion='tracking gap' if gaps else '')
        if gaps:
            continue
        D = np.eye(4)
        for r in records[a:b]:
            D = D @ r['transformation_matrix']
        ref = gt[a,:3,:3].T @ (gt[b,:3,3]-gt[a,:3,3])
        R = D[:3,:3].T @ gt[a,:3,:3].T @ gt[b,:3,:3]
        angle = np.degrees(np.arccos(np.clip((np.trace(R)-1)/2,-1,1)))
        np.testing.assert_allclose([w['translation_pct'],w['rotation_deg_m']],
            [100*np.linalg.norm(D[:3,3]-ref)/L,angle/L],atol=2e-7,rtol=0)


def audit(run, records, rows, gt):
    prefix = run.parent if (run/'recovery.json').exists() else run
    images = read(run/'provenance.json')['images']
    if len(images)!=542 or any(f['id']!=i//2 for i,f in enumerate(images)):
        raise ValueError('Image provenance mismatch')
    logs = {}
    for folder in dict.fromkeys((prefix,run)):
        chunk = []
        for line in (folder/'execution.log').read_text(errors='replace').splitlines():
            if line.startswith('ATTEMPT '):
                _,a,b,status = line.split()
                if int(a) in logs or int(b)!=int(a)+1:
                    raise ValueError('Repeated or malformed attempt')
                logs[int(a)] = (status,'\n'.join(chunk),folder)
                chunk = []
            else:
                chunk.append(line)
    if set(logs)!=set(range(270)):
        raise ValueError('Missing log attempts')
    for i,(row,r) in enumerate(zip(rows,records)):
        status,text,folder = logs[i]
        file = folder/f'pair_{i:02d}.json'
        if read(file)!=r or status!=r['status']:
            raise ValueError(file)
        row.update(pair_sha256=sha(file), peak_worker_bytes=r['memory_bytes'][1],
                   image_sha256=[f['sha256'] for f in images[2*i:2*i+4]],
                   reference_step_deg=error(gt[i],gt[i+1])[1])
        for k,pattern in [('initial_3d',r'Initial correspondences: (\d+)'),
                          ('spatial',r'Stage 1 \(Spatial\): (\d+)'),
                          ('descriptor',r'Stage 2 \(Descriptor\): (\d+)'),
                          ('rigid',r'Stage 3 \(Rigid consensus\): (\d+)')]:
            match = re.search(pattern,text)
            row[k] = int(match[1]) if match else None
        row['rigid_reason'] = r.get('rigid',{}).get('reason')
        row['pnp_status'] = ((r.get('pose_comparison') or {}).get('pnp') or {}).get('summary',{}).get('status')
        if row['accepted']:
            row.update(delta_m=row['vo_m']-row['gt_m'],delta_deg=row['vo_deg']-row['gt_deg'])
        else:
            if r['transformation_matrix'] is not None or r['current_pose'] is not None:
                raise ValueError('Rejected increment in log')
            if row['rigid']==0 and row['descriptor']:
                row.update(failure_stage='rigid consensus',pnp_status='not reached')
            else:
                row['failure_stage'] = status


def table(file, rows):
    with file.open('x',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def diagnostics(rows, records, dist):
    stages = {}
    for i,(row,r) in enumerate(zip(rows,records)):
        for key,v in r.get('stage_seconds',{}).items():
            stages[key] = stages.get(key,0.) + sum(v)
        src = (r.get('stereo_geometry') or [{}])[0]
        pnp = ((r.get('pose_comparison') or {}).get('pnp') or {}).get('summary',{})
        grid = np.array((r.get('feature_grid') or [[]])[0])
        row.update(distance_m=dist[i+1], reference_step_m=dist[i+1]-dist[i],
                   seconds=r['elapsed_seconds'], reason=r.get('error'), left_mad=r.get('left_mad'),
                   source_features=(r.get('feature_counts') or [None])[0],
                   peak_cell=grid.max()/grid.sum() if grid.sum() else None,
                   stereo=(r.get('stereo_matches') or [None])[0], valid=src.get('valid_points'),
                   positive=src.get('positive_depth'), depth_m=(src.get('depth_p10_med_p90_m') or [None]*3)[1],
                   reproj_px=(src.get('P_left_residual_px') or {}).get('median'),
                   temporal=r.get('temporal_matches'), support=r.get('correspondence_count'),
                   inliers=pnp.get('num_inliers'), inlier_ratio=pnp.get('inlier_ratio'),
                   translation=r.get('translation'), rotvec_deg=r.get('rotation_vector_deg'))
    associations = {}
    for k in ('source_features','peak_cell','stereo','valid','depth_m','reproj_px','temporal','support',
              'inliers','inlier_ratio','gt_deg','gt_m','left_mad','distance_m'):
        subset = [r for r in rows if r['accepted'] and r.get(k) is not None]
        x = [r[k] for r in subset]
        entry = dict(n=len(x), values=stats(x))
        for y in ('rpe_m','rpe_deg'):
            vals = [r[y] for r in subset]
            entry[y] = float(spearmanr(x,vals)[0]) if len(set(x))>1 and len(set(vals))>1 else None
        associations[k] = entry
    return dict(stages_s=stages, associations=associations)


def block(rows):
    good = [r for r in rows if r['accepted']]
    info = dict(first=rows[0]['source'],last=rows[-1]['target'],accepted=len(good),attempted=len(rows))
    for k in ('gt_m','vo_m'):
        info[k] = sum(r[k] for r in good)
    for k in ('rpe_m','rpe_deg'):
        info[k] = stats([r[k] for r in good])
    return info


def main(root,run):
    data = KittiDataset(root,'04')
    p = root/'data_odometry_poses/dataset/poses/04.txt'
    records = read(run/'results.json')
    if (len(records)!=270 or len(data.times)!=271 or sha(p)!=read(run/'input_audit.json')['gt_sha256']
            or data.contract!=read(run/'provenance.json')['calibration'] or read(run/'resources.json')['stop_reason']):
        raise ValueError('Run incomplete or identity mismatch')
    gt = poses(p,271)
    rows, result = evaluate(records,data.times,gt)
    audit(run,records,rows,gt)
    dist = distances(gt)
    info = diagnostics(rows,records,dist)
    segments = result['segments']
    recorded = {(r['segment_id'],r['frame_id']):r for r in read(run/'pose_records.json')}
    for seg in segments:
        for i,T in enumerate(seg['poses'],seg['start']):
            r = recorded[seg['segment'],i]
            if r['timestamp_ns']!=data.times[i]:
                raise ValueError('Pose timestamp mismatch')
            np.testing.assert_allclose(T,r['pose'],atol=1e-9,rtol=0)
        decompose(gt,seg,rows)
    wins = windows(gt,segments)
    verify_windows(gt,records,wins)
    result['local'] = {k:stats([abs(r[k]) for r in rows if r['accepted']])
                       for k in ('delta_m','delta_deg','rpe_m','rpe_deg')}
    table(run/'components.csv',[{k:v for k,v in s.items() if k!='poses'} for s in segments])
    result.update(reference_sha256=sha(p), total_reference_m=dist[-1], windows=summarize(wins),
                  thirds=[block(rows[i:i+90]) for i in (0,90,180)],
                  ends=[block(rows[:10]),block(rows[-10:])], **info)
    table(run/'accuracy.csv',rows)
    table(run/'windows.csv',wins)
    with (run/'accuracy.json').open('x') as f:
        json.dump(result,f,indent=2,allow_nan=False)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
