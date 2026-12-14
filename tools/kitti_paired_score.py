"""KITTI 04 paired offline evaluation. Never substitute a repeat fit."""
import csv
from collections import Counter
from pathlib import Path
import sys
import numpy as np

from tools.kitti_paired import (read_edge, compare, load, sha, atomic, seed,
                                KittiDataset, ImprovedVisualSLAM)
from tools.kitti04_metrics import (distances, windows, verify_windows, summarize, stats,
                                    evaluate, poses, table, decompose, error)
from tools.kitti_rigid_fit import fit, grid
from tools.kitti_recovery_score import check_fit
from tools.kitti_review import angle


def verify_run(run):
    seal = load(run/'seal.json')
    usage = load(run/'usage.json')
    if usage['limit'] or usage['returncode']!=0:
        raise ValueError('Incomplete run')
    chain = sha(run/'config.json')
    if seal['count']!=270 or seal['config']!=chain:
        raise ValueError('Invalid provenance')
    cfg = load(run/'config.json')
    for name,h in cfg['sources'].items():
        if sha(Path(name))!=h:
            raise ValueError('Source mismatch '+name)
    records = []
    for i in range(270):
        path = run/f'edge_{i:03}.npz'
        r,arr = read_edge(path)
        if (r['prev']!=chain or r['images']!=cfg['images'][i:i+2] or
                r['times']!=cfg['times'][i:i+2] or compare(r['A'],r['B'])!=r['equal']):
            raise ValueError('Invalid paired evidence')
        for key in ('A','B'):
            x = r[key]
            rec = x['recovery']
            if rec['pre_gate_count']!=len(arr.get('xyz',[])):
                raise ValueError('Mismatched population')
            if rec['attempted'] and (rec['accepted']!=x['success'] or
                                     (rec['accepted'] and x['ransac']!=[rec['ransac_support']])):
                raise ValueError('Inconsistent recovery record')
            if x['success']:
                if x['motion_convention']!='T_output_prev_output_next' or x['pose_frame']!='left_optical_camera':
                    raise ValueError('Wrong pose convention')
            elif any(x[k] is not None for k in ('transformation_matrix','segment_id','current_pose')):
                raise ValueError('Invented increment')
        chain = sha(path)
        records.append(r)
    if chain!=seal['chain']:
        raise ValueError('Broken seal')
    return records,cfg


def repeat(vo,row,arr,record):
    xyz,uv = arr['xyz'],arr['uv']
    T = np.array(record['transformation_matrix'])
    e,z = check_fit(dict(T=T),xyz,uv,vo.camera_matrix)
    idx = np.flatnonzero((z>0)&(e<8))
    pnp = record['pose_comparison']['pnp']['summary']
    np.testing.assert_array_equal(idx,pnp['inlier_indices'])
    physical = (len(idx)==row['validated'] and min(len(idx),row['ransac'])>=vo._required_support(len(xyz))
                and all(vo._valid_geometry(x) for x in (xyz[:,0],xyz[idx,0])))
    row.update(positive=int(sum(z>0)),cells=len(np.unique(grid(uv[idx,2]))),
               median_px=np.median(e),p90_px=np.percentile(e,90),max_px=max(e),
               inlier_mean_px=np.mean(e[idx]),physical=bool(physical))
    np.testing.assert_allclose(row['inlier_mean_px'],pnp['mean_error'],atol=1e-8)
    for s in (7,123):
        f = fit(vo,xyz,uv,np.random.default_rng(s).permutation(len(xyz)),s)
        row[f'status{s}'] = f['status']
        if 'T' in f:
            row[f'order{s}_m'],row[f'order{s}_deg'] = error(T,f['T'])
    row['unstable'] = any(row.get(f'order{s}_m',np.inf)>.05 or row.get(f'order{s}_deg',np.inf)>.10
                          for s in (7,123))
    row['catastrophic'] = not physical or row['rpe_m']>.250 or row['rpe_deg']>.5
    row['concern'] = row['catastrophic'] or row['rpe_m']>.10 or row['rpe_deg']>.18


def group(rows):
    return dict(n=len(rows),**{k:stats([r[k] for r in rows]) for k in
                ('rpe_m','rpe_deg','delta_m','delta_deg')},
                gt_m=sum(r['gt_m'] for r in rows),vo_m=sum(r['vo_m'] for r in rows))


def decision(s):
    a,b = s['A'],s['B']
    n = s['groups']['recovered']
    if (s['regressions'] or s['catastrophic'] or b['accepted']<=a['accepted'] or
            b['windows'][100]['valid']<=a['windows'][100]['valid']):
        return 'C'
    ok = (b['connected'] and n['n']>=.8*s['losses'] and n['n'] and
          n['rpe_m']['rmse']<=.045 and n['rpe_deg']['rmse']<=.075 and
          not s['concern'] and not s['unstable'] and
          b['segments'][0]['endpoint_error_m']<=.05*s['distance_m'] and
          all(b['windows'][k]['translation_pct']['mean']<=5 and
              b['windows'][k]['rotation_deg_m']['mean']<=.02 for k in (100,200,300)))
    return 'A' if ok else 'B'


def main(root,run,old):
    rows,cfg = verify_run(run)
    audit = load(run/'audit.json')
    ref = root/'data_odometry_poses/dataset/poses/04.txt'
    if sha(ref)!=audit['gt_sha256']:
        raise ValueError('Reference mismatch')
    gt = poses(ref,271)
    dist = distances(gt)
    data = KittiDataset(root,'04')
    if cfg['times']!=data.times or cfg['calibration']!=data.contract:
        raise ValueError('Metadata mismatch')
    seed()
    dest = run/'scores'
    vo = ImprovedVisualSLAM(data.left_camera,data.right_camera,output_dir=run/'offline',
                            triangulation_backend='manual')
    if cfg['settings']!=vo.adaptive_params.params:
        raise ValueError('Changed effective parameters')
    with (old/'resume_057/accuracy.csv').open(newline='') as file:
        history = list(csv.DictReader(file))
    s = dict(distance_m=dist[-1],reference_hash=sha(ref),seal=sha(run/'seal.json'),
             regressions=[i for i,r in enumerate(rows) if not r['equal']],
             losses=sum(r['A']['recovery']['rigid_status']=='rejected_estimate' for r in rows),
             stage_seconds={k:sum(r['seconds'][k] for r in rows) for k in rows[0]['seconds']})
    comp,allwins,allrows,trajectory = [],[],{},[]
    for key in ('A','B'):
        records = [r[key] for r in rows]
        pairs,rep = evaluate(records,data.times,gt)
        allrows[key] = pairs
        for i,(r,x,raw) in enumerate(zip(pairs,records,rows)):
            rec = x['recovery']
            summary = ((x['pose_comparison'] or {}).get('pnp') or {}).get('summary',{})
            r.update(profile=key,category=('recovered' if rec['accepted'] else 'native' if x['success']
                      else 'failed fallback' if rec['attempted'] else 'rejected'),
                     distance_m=dist[i+1],reference_step_m=dist[i+1]-dist[i],error=x['error'],
                     rigid_status=rec['rigid_status'],rigid_reason=rec['rigid_reason'],
                     attempted=rec['attempted'],fallback_error=rec['rejection'],pre_gate=rec['pre_gate_count'],
                     retained=len((x['rigid'] or {}).get('inlier_indices',[])),pnp_input=x['num_3d_correspondences']
                     if x['ransac'] else None,ransac=x['ransac'][0] if x['ransac'] else None,
                     validated=summary.get('num_inliers',rec['validated_support']),
                     mean_px=summary.get('mean_error'),hash=raw['hash_'+key.lower()],images=raw['images'],
                     seconds=raw['seconds'][key],worker_peak=raw['memory'][1],
                     increment=x['transformation_matrix'],pose=x['current_pose'])
            if r['accepted']:
                D = np.asarray(x['transformation_matrix'])
                g = np.linalg.solve(gt[i],gt[i+1])
                np.testing.assert_allclose(r['rpe_m'],np.linalg.norm(D[:3,3]-g[:3,3]),atol=1e-9)
                np.testing.assert_allclose(r['rpe_deg'],angle(D[:3,:3].T@g[:3,:3]),atol=1e-9)
                r.update(delta_m=r['vo_m']-r['gt_m'],delta_deg=r['vo_deg']-r['gt_deg'])
            if rec['accepted']:
                _,arr = read_edge(run/f'edge_{i:03}.npz')
                repeat(vo,r,arr,x)
        segments = rep['segments']
        for seg in segments:
            decompose(gt,seg,pairs)
            seg['edges'] = seg['end']-seg['start']
            seg['distance_error_pct'] = 100*(seg['vo_path_m']/seg['gt_path_m']-1)
            comp.append(dict(profile=key,**{k:v for k,v in seg.items() if k!='poses'}))
            for i,T in enumerate(seg['poses'],seg['start']):
                G = np.linalg.solve(gt[seg['start']],gt[i])
                trajectory.append(dict(profile=key,segment=seg['segment'],id=i,time_ns=data.times[i],
                                       distance_m=dist[i],estimate=T,local_reference=G.tolist()))
        w = windows(gt,segments)
        verify_windows(gt,records,w)
        allwins.extend(dict(profile=key,**x) for x in w)
        rep.update(windows=summarize(w),categories=dict(Counter(x['category'] for x in pairs)),
                   length_counts=dict(Counter(seg['edges'] for seg in segments)))
        s[key] = rep
    a,b = allrows['A'],allrows['B']
    recs = [r for r in b if r['category']=='recovered']
    for k in ('catastrophic','concern','unstable'):
        s[k] = [r['source'] for r in recs if r[k]]
    s['groups'] = dict(shared=group([x for x,y in zip(a,b) if x['accepted'] and y['category']=='native']),
                       recovered=group(recs),a_only=group([x for x,y in zip(a,b) if x['accepted'] and not y['accepted']]),
                       A=group([r for r in a if r['accepted']]),B=group([r for r in b if r['accepted']]))
    historic = []
    for i,(x,y,h,r) in enumerate(zip(a,b,history,rows,strict=True)):
        assert int(h['source'])==i and int(h['a_ns'])==x['a_ns']
        source = (old if i<57 else old/'resume_057')/f'pair_{i:02}.json'
        if sha(source)!=h['pair_sha256']:
            raise ValueError('Historical pair hash mismatch')
        oldrow = load(source)
        prior = (oldrow['feature_counts']+oldrow['stereo_matches']+
                 [oldrow['temporal_matches'],int(h['descriptor']),oldrow['correspondence_count']])
        historic.append(dict(source=i,historical=h['accepted']=='True',A=x['accepted'],B=y['accepted'],
                             same_counts=prior==r['counts'],original=prior,current=r['counts'],
                             **{k+'_s':v for k,v in r['seconds'].items()}))
    s['decision'] = decision(s)
    dest.mkdir()
    for name,items in [('pairs',a+b),('recovered',recs),('windows',allwins),('components',comp),
                       ('trajectory',trajectory),('historical',historic)]:
        table(dest/(name+'.csv'),items)
    atomic(dest/'summary.json',s)
    print(s['decision'],s['A']['categories'],s['B']['categories'])


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
