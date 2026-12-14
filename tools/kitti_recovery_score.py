"""Offline Phase 4 only. Confirm sealed predictions before reading the camera reference."""
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from tools.kitti_recovery_run import PAIRS, LOSSES, CONTROLS, load, save, sha, signature
from tools.kitti_rigid_score import metrics
from tools.kitti_evaluate import error, poses
from tools.kitti04_metrics import stats, table
from tools.kitti_review import angle


def check_fit(f,xyz,uv,K):
    T = np.array(f['T'])
    np.testing.assert_allclose(T[3],[0,0,0,1])
    np.testing.assert_allclose(T[:3,:3].T@T[:3,:3],np.eye(3),atol=1e-9)
    np.testing.assert_allclose(np.linalg.det(T[:3,:3]),1,atol=1e-9)
    q = (K@np.linalg.inv(T)[:3]@np.c_[xyz[:,0]/1000,np.ones(len(xyz))].T).T
    e = np.linalg.norm(q[:,:2]/q[:,2,None]-uv[:,2],axis=1)
    return e,q[:,2]


def assess(row,checks,data,K):
    b = checks['42']
    x,uv = data['xyz'],data['uv']
    e,z = check_fit(b,x,uv,K)
    valid = np.flatnonzero((e<8)&(z>0))
    np.testing.assert_array_equal(valid,b['inliers'])
    required = max(4,(len(x)+1)//2)
    assert row['validated']==len(valid)>=required and row['ransac']==len(b['ransac'])>=required
    for pts in (x[:,0],x[valid,0]):
        s = np.linalg.svd(pts-pts.mean(axis=0),compute_uv=False)
        assert s[1]>s[0]*1e-8
    train,h = np.array(checks['train']),np.array(checks['held'])
    for col in np.column_stack([data['ids'],data['right']]).T:
        assert not np.intersect1d(col[train],col[h]).size
    gap = min(cKDTree(eye[h]).query(eye[train])[0].min() for eye in uv.transpose(1,0,2))
    assert gap>2
    row.update(gap_px=gap,held=len(h),train=len(train),cells=np.count_nonzero(b['grid']),
               ratio=len(valid)/len(x),positive=int(sum(z>0)),fit_med=np.median(e),fit_p90=np.percentile(e,90))
    training = checks['training']
    if 'T' in training:
        err,depth = check_fit(training,x,uv,K)
        np.testing.assert_allclose(np.percentile(err[h],[50,90,99]),training['held'],atol=1e-8)
        row.update(held_med=training['held'][0],held_p90=training['held'][1],
                   held_positive=int(sum(depth[h]>0)))
    stability = [error(np.array(b['T']),np.array(checks[k]['T']))
                 for k in ('7','123','order7','order123') if 'T' in checks[k]]
    if stability:
        row['stability_m'],row['stability_deg'] = np.max(stability,axis=0)
    row['stable'] = len(stability)==4 and row['stability_m']<=.05 and row['stability_deg']<=.10
    row['prediction'] = ('T' in training and len(h)>=30 and row['held_med']<=2 and row['held_p90']<=8)
    row['catastrophic'] = row['rpe_m']>.25 or row['rpe_deg']>.5
    row['credible'] = bool(row['stable'] and row['prediction'] and row['cells']>=6
                           and row['rpe_m']<=.10 and row['rpe_deg']<=.18)


def summarize(rows):
    losses = [r for r in rows if r['historical_loss']]
    native = [r for r in rows if r['native']]
    controls = [r for r in native if not r['historical_loss']]
    reproduced = [r for r in losses if r['rigid_status']=='rejected_estimate']
    recovered = [r for r in reproduced if r['recovered']]
    all_b = [r for r in rows if r['recovered']]
    result = dict(losses=len(losses),controls_native=len(controls),reproduced=len(reproduced),
                  recovered=len(recovered),native=len(native),attempts=sum(r['attempted'] for r in rows),
                  all_recoveries=len(all_b),credible=sum(r['credible'] for r in recovered),
                  gate_violations=[r['source'] for r in all_b if not r['credible']],
                  off_equal=all(r['off_equal'] for r in rows),
                  native_equal=all(r['native_equal'] and not r['attempted'] for r in native))
    for group,subset in [('recovery',recovered),('controls',controls),('native_all',native),
                         ('all_fallbacks',all_b)]:
        result[group] = {k:stats([r[k] for r in subset]) for k in ('rpe_m','rpe_deg')}
    enough = len(reproduced)>=16 and len(controls)>=8
    passed = (result['off_equal'] and result['native_equal'] and not result['gate_violations']
              and bool(recovered) and len(recovered)>=.8*len(reproduced)
              and result['recovery']['rpe_m']['rmse']<=.045 and result['recovery']['rpe_deg']['rmse']<=.075)
    result['decision'] = ('GO' if passed else 'NO-GO') if enough else 'INCONCLUSIVE'
    return result


def main(root,out):
    manifest = load(out/'frozen.json')
    for name,h in manifest['hashes'].items():
        if sha(out/name)!=h:
            raise ValueError(name)
    assert all(f'{i:03}.json' in manifest['hashes'] for i in PAIRS)
    file = root/'data_odometry_poses/dataset/poses/04.txt'
    if sha(file)!='4e1e0a630543706d76904b45f6ee2dbfa8b03b6e4319d6fc268ef302062806e1':
        raise ValueError('Changed reference')
    G = poses(file,271)
    K = np.array(manifest['calibration']['P_left'])[:,:3]
    rows,variants = [],[]
    for i in PAIRS:
        f = load(out/f'{i:03}.json')
        a,b = f['A'],f['B']
        rec = b['recovery']
        assert not a['recovery']['attempted'] and not a['recovery']['enabled'] and rec['enabled']
        assert a['rigid']==b['rigid'] and f['historical_loss']==(i in LOSSES)
        assert all((v['source_frame_id'],v['target_frame_id'])==(i,i+1) for v in (a,b,f['baseline']))
        gt = np.linalg.solve(G[i],G[i+1])
        r = dict(source=i,target=i+1,historical_loss=i in LOSSES,prior_reason=f['prior_reason'],
                 prior_n=f['prior_counts'][-2],n=f['counts'][-2],retained=f['counts'][-1],
                 counts_match=f['prior_counts']==f['counts'],native=a['success'],accepted=b['success'],
                 off_equal=signature(a)==signature(f['baseline']),
                 native_equal=signature(b)==signature(f['baseline']) if a['success'] else None,
                 method=b['chosen_method'],rigid_status=rec['rigid_status'],rigid_reason=rec['rigid_reason'],
                 attempted=rec['attempted'],recovered=rec['accepted'],reason=rec['rejection'],
                 ransac=rec['ransac_support'],validated=rec['validated_support'])
        if b['success']:
            T = np.array(b['transformation_matrix'])
            r.update(metrics(T,gt))
            np.testing.assert_allclose(r['rpe_m'],np.linalg.norm(T[:3,3]-gt[:3,3]),atol=1e-9)
            np.testing.assert_allclose(r['rpe_deg'],angle(T[:3,:3].T@gt[:3,:3]),atol=1e-9)
        if rec['attempted']:
            assert rec['rigid_status']=='rejected_estimate' and not a['success']
            if rec['accepted']:
                np.testing.assert_array_equal(T,f['checks']['42']['T'])
                with np.load(out/f'{i:03}.npz') as data:
                    assess(r,f['checks'],data,K)
            for key in ('42','7','123','order7','order123','training'):
                c = f['checks'][key]
                vals = metrics(c['T'],gt) if 'T' in c else {}
                variants.append(dict(source=i,variant=key,status=c['status'],**vals))
        rows.append(r)
    summary = summarize(rows)
    summary.update(gt_sha256=sha(file),seal=sha(out/'frozen.json'))
    dest = out/'scores'
    dest.mkdir()
    table(dest/'pairs.csv',rows)
    table(dest/'variants.csv',variants)
    save(dest/'summary.json',summary)
    save(dest/'pairs.json',rows)
    print(summary)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
