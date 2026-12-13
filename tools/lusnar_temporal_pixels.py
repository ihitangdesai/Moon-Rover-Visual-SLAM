"""Bounded target-only perturbations using archived Moon_1 PnP calls."""
import sys
from pathlib import Path
import json
import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R

from tools.lusnar_pnp_depth import core, solve, project, camera, jacobian
from tools.lusnar_depth_validation import read, sha, WINDOWS, angle, save_csv


def motions():
    def make(w,t):
        d = np.eye(4)
        d[:3,:3] = R.from_rotvec(np.radians(w)).as_matrix()
        d[:3,3] = t
        return d
    cases = {'zero':np.eye(4)}
    for letter,e in zip('xyz',np.eye(3)):
        cases['r'+letter] = make(.01*e,np.zeros(3))
        cases['t'+letter] = make(np.zeros(3),.001*e)
    cases['low'] = make([.01,-.006,.004],[.001,-.0005,.001])
    cases['drive'] = make([.2,1.5,-.1],[.02,-.04,.24])
    return cases


def fields(uv,i,j):
    rng = np.random.default_rng(41000+i)
    x,y = (uv.T-512)/512
    noise = rng.normal(size=uv.shape)
    uniform = np.tile([1.,.5],(len(uv),1))
    smooth = np.column_stack([np.sin(np.pi*x),np.cos(np.pi*y)])
    affine = np.column_stack([x+.5*y,.5*x-y])
    for v in (smooth,affine):
        v -= v.mean(axis=0)
    patterns = dict(B=noise,C=uniform,D=smooth,E=affine,F=rng.permutation(smooth),constant=uniform)
    return {k:v/np.sqrt(np.mean(np.sum(v*v,axis=1)))*(1 if k=='constant' else (-1)**j)
            for k,v in patterns.items()}


def support(a,b,ids,xyz):
    targets = [camera(xyz,d) for d in motions().values()]
    pixels = [project(y) for y in targets]
    ok = np.logical_and.reduce([(y[:,2]>0)&(p>=2).all(1)&(p<1022).all(1)
                                for y,p in zip(targets,pixels)])
    col,row = (a//64).astype(int).T
    hold = ok & ((col+2*row)%5==0)
    train = ok & ~hold
    for arr in [a,b,*pixels,ids[:,0:1],ids[:,1:2]]:
        keys = np.rint(arr).astype(int)
        used = set(map(tuple,keys[hold]))
        train &= np.array([tuple(k) not in used for k in keys])
        assert not set(map(tuple,keys[train])).intersection(used)
    return tuple(np.flatnonzero(q) for q in (ok,train,hold))


def verified(v):
    prior = v/'lusnar_pnp_phase3'
    check = read(prior/'checkpoint.json')
    assert check['commit'].startswith('9d11d64')
    assert all(sha(prior/k)==h for k,h in check['sha256'].items())
    captures = v/'cross_dataset_rotation_20261207/lusnar_controls_412/captures'
    prov = read(captures/'provenance.json')
    assert cv2.__version__==prov['runtime']['opencv']=='4.12.0'
    assert all(sha(Path(k))==h for k,h in prov['source_sha256'].items())
    frozen = {x['path']:x['sha256'] for x in read(captures.parents[1]/'artifact_manifest_final.json')}
    assert sha(captures/'provenance.json')==frozen[str(captures/'provenance.json')]
    for label,start in WINDOWS.items():
        for i in range(start,start+8):
            path = captures/label/f'{i:04d}.npz'
            with np.load(prior/'analysis'/path.name) as d:
                ids,a,b,x = [d[k] for k in ('ids','uv0','uv1','xyz_mm')]
            for f in (path,path.with_suffix('.json')):
                assert sha(f)==frozen[str(f)]
            with np.load(path) as raw:
                for k,u in enumerate([a,b]):
                    np.testing.assert_array_equal(raw[f'corr_uv{k}'],u)
                    np.testing.assert_array_equal(raw[f'features_{2*k}_uv'][ids[:,k]],u)
                np.testing.assert_array_equal(raw['corr_xyz0_mm'],x)
            yield label,i,read(path.with_suffix('.json')),ids,a,b,x


def evaluate(solver,x,target,splits,truth=None,clean=None,linear=None):
    full,train,test = splits
    row = dict(n=len(full),train_n=len(train),test_n=len(test))
    for prefix,idx in [('',full),('refit_',train)]:
        D,r = solve(solver,x,target,idx)
        for key in ['status','seconds','warnings','grid','D','rv_deg','deg','metres','mean_px']:
            row[prefix+key] = r.get(key)
        for k in ['ransac','final']:
            row[prefix+k] = len(r.get(k,[]))
        if D is None:
            raise RuntimeError(str(r))
        def errors(index,uv):
            return np.linalg.norm(project(camera(x[index]/1000,D))-uv[index],axis=1)
        for key,sub in ([('train',train),('test',test)] if prefix else [('all',full)]):
            for k,obs in [('measured',target),('clean',clean)]:
                if obs is not None:
                    row[key+'_'+k+'_rmse'] = np.sqrt(np.mean(errors(sub,obs)**2))
        if truth is not None:
            err = R.from_matrix(D[:3,:3]@truth[:3,:3].T)
            row[prefix+'error_deg'] = angle(err)
            row[prefix+'error_rv'] = np.degrees(err.as_rotvec()).tolist()
            row[prefix+'error_m'] = np.linalg.norm(D[:3,3]-truth[:3,3])
            if not prefix:
                # Left perturbation of object-to-target inverse gives -R_D dw in source.
                dw = (linear@(target[full]-clean[full]).ravel())[3:]
                vec = -truth[:3,:3]@np.degrees(dw)
                row['linear_deg'] = np.linalg.norm(vec)
                row['linear_delta_deg'] = np.linalg.norm(vec-row['error_rv'])
    return row


def synthetic(solver,inputs,perturbed):
    records = []
    for label,i,_,ids,a,b,x in inputs:
        splits = support(a,b,ids,x/1000)
        idx = splits[0]
        patterns = fields(a[idx],i,i-WINDOWS[label]) if perturbed else {}
        for name,d in motions().items():
            if perturbed and name not in ('zero','low','drive'):
                continue
            y = camera(x/1000,d)
            ideal = project(y)
            linear = np.linalg.pinv(jacobian(y[idx]).reshape(-1,6))
            for amp in ([.01,.05,.10] if perturbed else [0.]):
                for k,field in (patterns.items() if perturbed else [('A',0.)]):
                    uv = ideal.copy()
                    uv[idx] += amp*field
                    assert ((uv[idx]>=0)&(uv[idx]<1024)).all()
                    row = evaluate(solver,x,uv,splits,d,ideal,linear)
                    if not perturbed:
                        for prefix in ('','refit_'):
                            assert row[prefix+'error_deg']<.0001 and row[prefix+'error_m']<.00001, row
                    records.append(dict(interval=label,index=i,case=name,field=k,rms_px=amp,**row))
    return records


def summarize(records):
    groups = {}
    for r in records:
        groups.setdefault((r['interval'],r['case'],r['field'],r['rms_px']),[]).append(r)
    rows = []
    for (label,case,k,amp),group in groups.items():
        assert len(group)==8
        row = dict(interval=label,case=case,field=k,rms_px=amp)
        for key in ['error_deg','error_m','linear_delta_deg','train_clean_rmse','test_clean_rmse',
                    'train_measured_rmse','test_measured_rmse','refit_error_deg','refit_error_m']:
            weights = [r['test_n' if key.startswith('test') else 'train_n'] for r in group] if 'rmse' in key else None
            row[key] = np.sqrt(np.average([r[key]**2 for r in group],weights=weights))
        for key in ['n','ransac','final','train_n','test_n','refit_ransac','refit_final','seconds','refit_seconds','error_deg']:
            row['sum_'+key] = sum(r[key] for r in group)
        for key in ['error_rv','rv_deg']:
            vec = np.array([r[key] for r in group])
            row['opposing_'+key] = int(np.sum((vec[:-1]*vec[1:]).sum(axis=1)<0))
        rows.append(row)
    return rows


def main(v,out):
    if not __debug__:
        raise RuntimeError('Enable verification')
    out.mkdir(exist_ok=False)
    cv2.setNumThreads(1)
    solver = core(out)
    inputs = list(verified(v))
    baseline = []
    for label,i,info,ids,a,b,x in inputs:
        d,r = solve(solver,x,b,np.arange(len(x)))
        orig = info['comparison']['pnp']
        np.testing.assert_array_equal(d[:3,:3],orig['rotation'])
        np.testing.assert_array_equal(d[:3,3],orig['translation'])
        assert r['final']==orig['summary']['inlier_indices']
        baseline.append(dict(index=i,**r))
    (out/'baseline.json').write_text(json.dumps(baseline,allow_nan=False))
    print('Verified 16 full replays',flush=True)
    exact = synthetic(solver,inputs,False)
    save_csv(out/'exact.csv',exact)
    print('Exact checks passed',flush=True)
    samples = synthetic(solver,inputs,True)
    save_csv(out/'perturbations.csv',samples)
    save_csv(out/'conditions.csv',summarize(exact+samples))
    print(len(exact),len(samples),flush=True)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
