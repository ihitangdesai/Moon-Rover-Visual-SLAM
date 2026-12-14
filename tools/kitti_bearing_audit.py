"""Check the saved Phase 7 tables, with no estimator, scoring module or dataset access."""
from pathlib import Path
import csv
import hashlib
import json
import sys

import numpy as np
from scipy.spatial.transform import Rotation


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def signed(poses, reference):
    # Relative changes of the *global* orientation discrepancy, not Euler differences.
    q = Rotation.from_matrix(poses[:,:3,:3])*Rotation.from_matrix(reference[:,:3,:3]).inv()
    return np.rad2deg((q[:-1].inv()*q[1:]).as_rotvec()), np.rad2deg(q.as_rotvec())


def rms(a):
    return np.sqrt(np.mean(np.square(a)))


def main(folder):
    if not __debug__:
        raise RuntimeError('Assertions required')

    def data(name):
        return json.loads((folder/(name+'.json')).read_text())

    def csv_rows(name):
        with (folder/(name+'.csv')).open(newline='') as f:
            return list(csv.DictReader(f))

    def check(a,b):
        np.testing.assert_allclose(a,b,rtol=0,atol=1e-8)

    s = data('summary')
    edges,poses,wins,pred = map(csv_rows,['edges','trajectories','windows','prediction'])
    assert (len(edges),len(poses),len(wins),len(pred))==(270,542,86,270)
    report = {}
    ref = np.array([json.loads(r['reference']) for r in poses[:271]])
    distance = np.r_[0,np.cumsum(np.linalg.norm(np.diff(ref[:,:3,3],axis=0),axis=1))]
    ids = []
    for i in range(0,271,10):
        for L in (100,200,300):
            end = np.flatnonzero(distance>distance[i]+L)
            if len(end):
                ids.append((i,int(end[0]),L))
    assert len(ids)==43

    for k in 'AB':
        seal = data(k+'_seal')
        assert seal['hash']==sha(folder/(k+'.json'))
        assert seal['script']==sha(Path('tools/kitti_bearing.py'))
        assert seal['plan']==sha(Path('KITTI_PHASE7_PLAN.md'))
        fitted = data(k)
        assert len(fitted)==270
        if k=='A':
            meta = [r['meta'] for r in fitted]
        assert [r['meta'] for r in fitted]==meta
        pop = [r for r in poses if r['variant']==k]
        assert [int(r['id']) for r in pop]==list(range(271))
        check([json.loads(r['reference']) for r in pop],ref)
        traj = np.array([json.loads(r['pose']) for r in pop])
        check(traj[0],np.eye(4))
        for i,r in enumerate(fitted):
            m = r['meta']
            assert i==int(edges[i]['source'])==int(pred[i]['source'])==m['source']
            assert int(edges[i]['target'])==m['target']==i+1
            assert m['original']==edges[i]['input_hash'] and m['route']==edges[i]['route']
            assert len(m['indices'])==int(edges[i]['n']) and len(m['held'])==int(pred[i]['held'])
            assert set(m['train']).isdisjoint(m['held'])
            for part in ('full','spatial'):
                f = r[part]
                assert f['status']=='success' and f['repeat'] and not f['warnings']
                T = np.asarray(f['T'])
                assert np.isfinite(T).all()
                check(T[3],[0,0,0,1])
                check(T[:3,:3].T@T[:3,:3],np.eye(3))
                check(np.linalg.det(T[:3,:3]),1)
            check(traj[i]@r['full']['T'],traj[i+1])
            assert set(r['spatial']['inliers']).issubset(m['train'])
            assert len(r['full']['inliers'])==int(edges[i][k+'_validated'])
        w,c = signed(traj,ref)
        if k=='A':
            axis = c[-1]/np.linalg.norm(c[-1])
        for label,arr in [('step',w),('cum',c[1:])]:
            check([[float(r[k+'_'+label+'_'+d]) for d in 'xyz'] for r in edges],arr)
        check([float(r[k+'_axis']) for r in edges],w@axis)
        def delta(t,i,j):
            return t[i,:3,:3].T@(t[j,:3,3]-t[i,:3,3])
        local = [np.linalg.norm(delta(traj,i,i+1)-delta(ref,i,i+1)) for i in range(270)]
        theta = np.linalg.norm(w,axis=1)
        check([float(r[k+'_rpe_m']) for r in edges],local)
        check([float(r[k+'_rpe_deg']) for r in edges],theta)
        check([rms(local),rms(theta)],[s[k]['rpe_m_rmse'],s[k]['rpe_deg_rmse']])
        pos = np.linalg.norm(traj[:,:3,3]-ref[:,:3,3],axis=1)
        t = s[k]['trajectory']
        check([rms(pos),pos[-1],np.linalg.norm(c[-1])],
              [t['ate_rmse_m'],t['endpoint_error_m'],t['endpoint_orientation_deg']])
        report[k] = dict(endpoint_vector=c[-1].tolist(),positive=int(sum(w@axis>0)),
                         worst_translation_source=int(np.argmax(local)),worst_rotation_source=int(np.argmax(theta)),
                         above_concern=np.flatnonzero((np.array(local)>.1)|(theta>.18)).tolist(),
                         catastrophic=np.flatnonzero((np.array(local)>.25)|(theta>.5)).tolist())
        ws = [r for r in wins if r['variant']==k]
        assert ids==[(int(r['start']),int(r['end']),int(r['length'])) for r in ws]
        for r,(i,j,L) in zip(ws,ids):
            assert r['valid']=='True'
            check(100*np.linalg.norm(delta(traj,i,j)-delta(ref,i,j))/L,float(r['translation_pct']))
            check(np.linalg.norm(signed(traj[[i,j]],ref[[i,j]])[0])/L,float(r['rotation_deg_m']))
        for L in ('100','200','300'):
            for col in ('rotation_deg_m','translation_pct'):
                x = [float(r[col]) for r in ws if r['length']==L]
                v = s[k]['windows'][L][col]
                check([np.mean(x),np.median(x),max(x)],[v['mean'],v['median'],v['max']])
    p = s['prediction']
    for k in ('AA','AB','BA','BB'):
        n = np.array([int(r[k+'_n']) for r in pred])
        assert sum(n)==p[k]['n']==sum(int(r['common']) for r in pred)
        assert sum(int(r[k+'_positive']) for r in pred)==p[k]['positive']
        e = np.array([float(r[k+'_rmse']) for r in pred])
        check(np.sqrt(np.average(e**2,weights=n)),p[k]['rmse'])
        check(max(float(r[k+'_worst']) for r in pred),p[k]['worst'])
    # Pooled quantiles are preserved from the original score. Per-edge
    # quantiles cannot be combined into a pooled quantile.
    report['held_percent_changes'] = {
        x+' to '+y:{key:100*(p[y][key]/p[x][key]-1) for key in ('median','p90','rmse')}
        for x,y in [('AA','BB'),('AA','BA'),('AB','BB')]}
    report['worse_fixed_A_medians'] = sum(float(r['BA_median'])>float(r['AA_median']) for r in pred)
    report['worse_fixed_A_and_better_rotation'] = sum(
        float(r['BA_median'])>float(r['AA_median']) and float(e['B_rpe_deg'])<float(e['A_rpe_deg'])
        for r,e in zip(pred,edges))
    print(json.dumps(report,indent=2))
    with (folder/'audit.json').open('x') as f:
        json.dump(report,f,indent=2)


if __name__=='__main__':
    main(Path(sys.argv[1]))
