"""Offline 04 fits. No ground-truth pose inputs."""
import sys
from pathlib import Path
from unittest.mock import patch

import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree

from tools.kitti_rigid_capture import IDS, setup, load, save, sha

SEEDS = (42,7,123)
SIZE = np.array([1226.,370.])
CELL = SIZE/[6,4]


def grid(xy):
    c,r = np.clip(np.floor(xy/CELL).astype(int),0,[5,3]).T
    return 6*r+c


def split(uv,ids,right):
    xy = uv[:,2]
    g = grid(xy)
    held = (g%6+2*(g//6))%4==0
    train = ~held
    for k in range(24):
        if (k%6+2*(k//6))%4==0:
            origin = np.array([k%6,k//6])*CELL
            train &= ~np.all((xy>=origin-4)&(xy<=origin+CELL+4),axis=1)
    for j,col in enumerate((ids[:,0],right[:,0],ids[:,1],right[:,1])):
        train &= ~np.isin(col,col[held])
        train &= cKDTree(uv[held,j]).query(uv[:,j])[0]>2
    return np.flatnonzero(train),np.flatnonzero(held)


def trace(vo,xyz,seed):
    """Mirror the frozen finite-input Kabsch path. Cross-check its native return."""
    n = len(xyz)
    a,b = np.asarray(xyz,float).transpose(1,0,2)/1000
    native = vo.estimate_pose_change_robust
    t,R,s = native(xyz[:,0],xyz[:,1],rng=np.random.default_rng(seed))
    valid = vo._valid_geometry
    req = vo._required_support(n)
    out = dict(n=n,required=req,degenerate=0,history=[],status=s['status'],reason=s.get('reason'),
               accepted=s.get('inlier_indices',[]))
    if n<req or not valid(a) or not valid(b):
        if s['status']=='success':
            raise ValueError('Unexpected native success')
        return out
    rng = np.random.default_rng(seed)
    score = (0,-np.inf)
    best = None
    for _ in range(1000):
        idx = rng.choice(n,3,replace=False)
        if not valid(a[idx]) or not valid(b[idx]):
            out['degenerate'] += 1
            continue
        T = vo._estimate_transformation_kabsch(a[idx],b[idx])
        e = np.linalg.norm(a@T[:3,:3].T+T[:3,3]-b,axis=1)
        mask = e<.5
        rank = (int(mask.sum()),-np.mean(e[mask]**2) if mask.any() else -np.inf)
        if rank>score:
            score,best = rank,mask
            out.update(best=T,count=rank[0],fraction=rank[0]/n,margin=rank[0]-req,
                       residual_p10_med_p90_m=np.percentile(e,[10,50,90]))
    reason = 'Insufficient consensus support'
    if best is not None and score[0]>=req:
        reason = 'Consensus refit did not stabilize'
        for _ in range(20):
            if not valid(a[best]) or not valid(b[best]):
                reason = 'Consensus geometry is unobservable'
                break
            T = vo._estimate_transformation_kabsch(a[best],b[best])
            mask = np.linalg.norm(a@T[:3,:3].T+T[:3,3]-b,axis=1)<.5
            out['history'].append(int(mask.sum()))
            if mask.sum()<req:
                reason = 'Refit lost consensus'
                break
            if np.array_equal(mask,best):
                reason = None
                np.testing.assert_array_equal(np.flatnonzero(mask),out['accepted'])
                np.testing.assert_allclose(T[:3],np.c_[R,t],atol=1e-12)
                break
            best = mask
    if reason!=out['reason'] or (reason is None)!=(s['status']=='success'):
        raise ValueError('Trace diverged from production')
    return out


def residual(T,x,uv,K):
    # T maps target camera into source camera. Invert before predicting pixels.
    q = (x/1000-T[:3,3])@T[:3,:3]
    h = q@K.T
    return np.linalg.norm(h[:,:2]/h[:,2,None]-uv,axis=1),q[:,2]


def fit(vo,xyz,uv,idx,seed,held=None):
    cv.setRNGSeed(seed)
    raw = []
    native = cv.solvePnPRansac

    def capture(*args,**kw):
        ret = native(*args,**kw)
        if ret[3] is not None:
            raw.extend(idx[ret[3].ravel()].tolist())
        return ret

    out = dict(seed=seed,n=len(idx),ransac=raw)
    if not len(idx):
        return dict(out,status='not reached')
    with patch.object(cv,'solvePnPRansac',capture):
        t,R,s = vo.estimate_pose_change_pnp(xyz[idx,0],[dict(kp_t1_pt=p) for p in uv[idx,2]],None)
    out.update(status=s['status'],reason=s.get('reason'))
    if s['status']!='success':
        return out
    T = np.eye(4)
    T[:3] = np.c_[R,t]
    if not vo._valid_motion(t,R):
        raise ValueError('Invalid pose')
    valid = idx[s['inlier_indices']]
    e,z = residual(T,xyz[:,0],uv[:,2],vo.camera_matrix)
    np.testing.assert_array_equal(valid,idx[(e[idx]<8)&(z[idx]>0)])
    out.update(T=T,inliers=valid,positive=int(sum(z[idx]>0)),grid=np.bincount(grid(uv[valid,2]),minlength=24),
               residual=np.percentile(e[idx],[50,90,99]),common=np.percentile(e,[50,90,99]))
    if held is not None:
        out.update(held=np.percentile(e[held],[50,90,99]),held_positive=int(sum(z[held]>0)))
    return out


def main(root,out):
    manifest = load(out/'capture.json')
    folder = out/'fits'
    folder.mkdir()
    data,vo = setup(root,folder/'vo')
    if manifest['settings']!=vo.adaptive_params.params or manifest['calibration']!=data.contract:
        raise ValueError('Capture settings differ')
    hashes = {}
    for i in IDS:
        path = out/f'{i:03}.npz'
        if sha(path)!=manifest['pairs'][str(i)]['sha256']:
            raise ValueError(path)
        with np.load(path) as arr:
            xyz,uv = arr['xyz'],arr['uv']
            train,held = split(uv,arr['ids'],arr['right'])
            full = np.arange(len(xyz))
            gates = [trace(vo,xyz,s) for s in SEEDS]
            np.testing.assert_array_equal(gates[0]['accepted'],arr['mask'])
            gate_train = trace(vo,xyz[train],42)
            fit_a = fit(vo,xyz,uv,arr['mask'],42)
            sub = train[np.array(gate_train['accepted'],int)]
            candidates = dict(A=fit_a,B=fit(vo,xyz,uv,full,42),
                              A_train=fit(vo,xyz,uv,sub,42,held),B_train=fit(vo,xyz,uv,train,42,held))
            for seed in SEEDS[1:]:
                candidates[f'seed{seed}'] = fit(vo,xyz,uv,full,seed)
                order = np.random.default_rng(seed).permutation(full)
                candidates[f'order{seed}'] = fit(vo,xyz,uv,order,seed)
        f = folder/f'{i:03}.json'
        save(f,dict(source=i,gates=gates,train_gate=gate_train,train=train,held=held,candidates=candidates))
        hashes[f.name] = sha(f)
        print('FROZEN',i,flush=True)
    save(folder/'frozen.json',dict(files=hashes,manifest=sha(out/'capture.json'),source_hash=sha(Path(__file__))))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
