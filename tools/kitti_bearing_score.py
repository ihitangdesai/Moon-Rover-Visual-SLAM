"""Offline reference scoring for the sealed Phase 7 matched experiment."""
import csv
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from tools.kitti_bearing import points, check_a, verify, population, digest, encoded, sha, load, atomic, BASE6
from tools.kitti_rotation import reference, length, project, fields, audit
from tools.kitti04_metrics import distances, evaluate, error, windows, verify_windows, summarize, table, stats
from tools.kitti_rigid_fit import residual, grid


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def integrate(records,times,gt):
    # Independent quaternion and translated-vector chain vs matrix evaluator.
    r = Rotation.identity()
    p = np.zeros(3)
    steps = []
    for i,row in enumerate(records):
        T = np.array(row['full']['T'])
        p = p+r.apply(T[:3,3])
        r = r*Rotation.from_matrix(T[:3,:3])
        V = np.eye(4)
        V[:3] = np.c_[r.as_matrix(),p]
        steps.append(dict(success=True,status='success',segment_id=0,source_id=i,target_id=i+1,
                          source_timestamp_ns=times[i],target_timestamp_ns=times[i+1],
                          transformation_matrix=T,current_pose=V))
    pairs,s = evaluate(steps,times,gt)
    w = windows(gt,s['segments'])
    verify_windows(gt,steps,w)
    component = s['segments'][0]
    poses = component.pop('poses')
    s.update(trajectory=component,windows=summarize(w))
    D = np.array([x['transformation_matrix'] for x in steps])
    _,fixed,cum = audit(gt[:,:3,:3],D[:,:3,:3])
    for i,row in enumerate(pairs):
        fields(row,'step',fixed[i])
        fields(row,'cum',cum[i])
        np.testing.assert_allclose([row['rpe_deg'],row['orientation_error_deg']],
                                   length([fixed[i],cum[i]]),atol=1e-9)
    return pairs,s,w,poses,fixed,cum


def metrics(v):
    return dict(n=len(v),median=np.median(v),p90=np.percentile(v,90),rmse=np.sqrt(np.mean(v**2)),worst=max(v))


def decision(s):
    a,b = s['A'],s['B']
    t = 'trajectory'
    gain = b[t]['endpoint_orientation_deg']<=.8*a[t]['endpoint_orientation_deg']
    lengths = (100,200,300)
    def drift(k,L):
        return s[k]['windows'][L]['rotation_deg_m']['mean']
    better = sum(drift('B',L)<drift('A',L) for L in lengths)
    def stable(old,new):
        return new<=1.05*old
    p = s['prediction']
    checks = dict(endpoint=gain,rotation_windows=better==3 and all(drift('B',L)<=.020 for L in lengths),
        translation_rpe=stable(a['rpe_m_rmse'],b['rpe_m_rmse']),
        rotation_rpe=stable(a['rpe_deg_rmse'],b['rpe_deg_rmse']),
        ate=stable(a[t]['ate_rmse_m'],b[t]['ate_rmse_m']),
        endpoint_position=stable(a[t]['endpoint_error_m'],b[t]['endpoint_error_m']),
        translation_windows=all(stable(a['windows'][L]['translation_pct'][k],
                                       b['windows'][L]['translation_pct'][k])
                                for L in lengths for k in ('mean','median')),
        signed=all((s['groups'][0]['B_'+k]<=.8*s['groups'][0]['A_'+k]) for k in ('norm','absolute'))
               and all(g['B_absolute']<g['A_absolute'] for g in s['groups'][1:]),
        coverage=b['accepted']==270 and not s['catastrophic'] and not s['repeat_changes'],
        held_coverage=all(p[y]['positive']>=p[x]['positive']-.001*p['held'] for x,y in
                          [('AA','BB'),('AA','BA'),('AB','BB')]),
        prediction=all(stable(p[x][k],p[y][k]) for x,y in [('AA','BB'),('AA','BA'),('AB','BB')]
                       for k in ('median','p90','rmse')))
    s['checks'] = checks
    return 'C' if s['catastrophic'] or (not gain and better<2) else 'A' if all(checks.values()) else 'B'


def main(root,run,prior,out):
    if not __debug__:
        raise ValueError('Require Python assertions')
    data,cfg = verify(root,run)
    assert sha(prior/'SHA256SUMS.txt')==BASE6
    for line in (prior/'SHA256SUMS.txt').read_text().splitlines():
        h,n = line.split('  ',1)
        assert sha(prior/n)==h
    fits = {}
    for key in 'AB':
        seal = load(out/(key+'_seal.json'))
        assert seal['script']==sha(Path('tools/kitti_bearing.py'))
        assert seal['plan']==sha(Path('KITTI_PHASE7_PLAN.md'))
        path = out/(key+'.json')
        assert seal['hash']==sha(path)
        fits[key] = load(path)
        assert len(fits[key])==270 and all('T' in row[m] for row in fits[key] for m in ('full','spatial'))
    gt = reference(root,run)
    K = data.P[0][:,:3]
    dist = distances(gt)
    s = dict(catastrophic=[],repeat_changes=[],warnings=[],groups=[])
    trajectories,winrows,edges,spatial = [],[],[],[]
    results,steps = {},{}
    for k in 'AB':
        results[k],s[k],w,poses,steps[k],cum = integrate(fits[k],data.times,gt)
        if k=='A':
            axis = cum[-1]/length(cum[-1])
            old = load(run/'scores/summary.json')['B']['segments'][0]
            np.testing.assert_array_equal(old['poses'],poses)
            ids = [(x['start'],x['end'],x['length']) for x in w]
        else:
            assert ids==[(x['start'],x['end'],x['length']) for x in w]
        winrows.extend(dict(variant=k,**x) for x in w)
        for i,V in enumerate(poses):
            trajectories.append(dict(variant=k,id=i,ns=data.times[i],distance=dist[i],pose=V,reference=gt[i].tolist()))
    prior_rows = read(prior/'measurements.csv')
    pools = {x+y:[] for x in 'AB' for y in 'AB'}
    positive = dict.fromkeys(pools,0)
    original = np.eye(4)
    for i,old in enumerate(prior_rows):
        b,a,idx = population(run,i,cfg)
        A,B = fits['A'][i],fits['B'][i]
        original = check_a(A,b,original)
        assert A['meta']==B['meta'] and A['meta']['original']==digest(a)
        assert A['meta']['indices']==idx.tolist() and int(old['source'])==i
        held = np.array(A['meta']['held'])
        uv = a['uv']
        geo = {k:points(a,K,k)[:,0] for k in 'AB'}
        bearing = length(project(geo['A'],K)-uv[:,0])
        r = dict(source=i,target=i+1,route=A['meta']['route'],distance=dist[i+1],n=len(idx),
                 input_hash=digest(a),bearing_mean=bearing.mean(),bearing_p90=np.percentile(bearing,90))
        h = dict(source=i,route=r['route'],held=len(held),train=len(A['meta']['train']))
        errors,front = {},{}
        for k in 'AB':
            f = fits[k][i]['full']
            aux = fits[k][i]['spatial']
            T = np.array(f['T'])
            assert digest(dict(x=geo[k]))==fits[k][i]['xyz']
            e,z = residual(T,geo[k],uv[:,2],K)
            mask = (e<8)&(z>0)
            np.testing.assert_array_equal(np.flatnonzero(mask),f['inliers'])
            assert min(mask.sum(),len(set(f['ransac'])))>=max(4,(len(idx)+1)//2)
            for tag,m in [('full',f),('spatial',aux)]:
                if not m['repeat']:
                    s['repeat_changes'].append([i,k,tag])
                if m['warnings']:
                    s['warnings'].append([i,k,tag,m['warnings']])
            score = results[k][i]
            if score['rpe_m']>.25 or score['rpe_deg']>.5:
                s['catastrophic'].append([i,k])
            r.update({k+'_'+key:v for key,v in score.items() if key not in
                      ('source','target','segment','method')})
            r.update({k+'_'+key:v for key,v in dict(T=T.tolist(),positive=sum(z>0),ransac=len(set(f['ransac'])),
                      validated=sum(mask),cells=np.count_nonzero(f['grid']),median_px=np.median(e),
                      inlier_mean_px=e[mask].mean(),axis=steps[k][i]@axis).items()})
            h[k+'_inliers'] = len(aux['inliers'])
            h[k+'_cells'] = np.count_nonzero(aux['grid'])
            for g in 'AB':
                e,z = residual(np.array(aux['T']),geo[g][held],uv[held,2],K)
                errors[k+g] = e
                front[k+g] = z>0
                positive[k+g] += int(sum(z>0))
        common = np.logical_and.reduce(list(front.values()))
        h['common'] = sum(common)
        for key,e in errors.items():
            pools[key].append(e[common])
            h[key+'_positive'] = sum(front[key])
            h.update({key+'_'+m:v for m,v in metrics(e[common]).items()})
        spatial.append(h)
        r['change_m'],r['change_deg'] = error(np.array(A['full']['T']),np.array(B['full']['T']))
        for key in ('inliers','ransac'):
            x,y = (set(f['full'][key]) for f in (A,B))
            r[key+'_lost'],r[key+'_added'] = len(x-y),len(y-x)
        fields(r,'predicted',-np.array([float(old['off_'+k]) for k in 'xyz']))
        fields(r,'observed',steps['B'][i]-steps['A'][i])
        edges.append(r)
    s['prediction'] = dict(held=sum(h['held'] for h in spatial))
    for key,v in pools.items():
        s['prediction'][key] = dict(positive=positive[key],**metrics(np.concatenate(v)))
    for name in ('all','native','recovery',0,1,2):
        sel = [i for i,r in enumerate(edges) if name in ('all',r['route'],i//90)]
        row = dict(group=name,n=len(sel))
        for k in 'AB':
            W = steps[k][sel]
            proj = W@axis
            fields(row,k,W.mean(0))
            row.update({k+'_'+key:v for key,v in dict(norm=length(W.sum(0)),positive=sum(proj>0),
                absolute=abs(sum(proj)),signed=sum(proj),angle_rms=np.sqrt(np.mean(length(W)**2)),
                trans_rms=np.sqrt(np.mean([results[k][i]['rpe_m']**2 for i in sel]))).items()})
        s['groups'].append(row)
    s['decision'] = decision(s)
    for name,t in [('edges',edges),('prediction',spatial),('windows',winrows),
                   ('trajectories',trajectories),('groups',s['groups'])]:
        table(out/(name+'.csv'),t)
    atomic(out/'summary.json',s)
    print(s['decision'],s['checks'])


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
