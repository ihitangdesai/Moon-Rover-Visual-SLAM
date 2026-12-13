"""Frozen Moon_1 PnP calls. GT is joined only in offline scoring."""
from pathlib import Path
from unittest.mock import patch
import sys
import json
import csv
import time
import warnings

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R

from tools.lusnar_depth_validation import F, WINDOWS, lift, load_depth, read, sha, sample, angle, motion, save_csv
from visual_slam.slam_core import ImprovedVisualSLAM


def core(folder):
    camera = dict(C=np.zeros(3),A=np.array([0.,0.,1.]),H=np.array([F,0.,512.]),V=np.array([0.,F,512.]))
    solver = ImprovedVisualSLAM(camera,dict(camera,C=np.array([310.,0.,0.])),
                                output_dir=folder,triangulation_backend="manual")
    np.testing.assert_array_equal(solver.left_camera.optical_pose(),np.eye(4))
    return solver


def rendered(z, uv):
    x,y = np.floor(uv).astype(int).T
    valid = (x>=0)&(x+1<z.shape[1])&(y>=0)&(y+1<z.shape[0])
    q = np.full((len(x),4),np.nan)
    for i in range(4):
        q[valid,i] = z[y[valid]+i//2,x[valid]+i%2]
    good = np.isfinite(q).all(axis=1)&(q>0).all(axis=1)&(q<65504).all(axis=1)
    edge = good & (np.ptp(q,axis=1)>.05*q.min(axis=1))
    u,v = uv.T-[x,y]
    depth = (1-v)*((1-u)*q[:,0]+u*q[:,1])+v*((1-u)*q[:,2]+u*q[:,3])
    return depth,good,edge


def split(a,b,keep):
    col,row = (a//64).astype(int).T
    test = keep & ((col+2*row)%5==0)
    train = keep & ~test
    for uv in (a,b):
        keys = np.rint(uv).astype(int)
        used = set(map(tuple,keys[test]))
        train &= np.array([tuple(k) not in used for k in keys])
    return train,test


def variants(xyz_mm,a,z):
    return dict(A=xyz_mm.copy(), B=lift(a,xyz_mm[:,2]), C=lift(a,z)*1000)


def solve(solver,points_mm,pixels,index):
    """Record raw OpenCV consensus without changing inputs or returned values."""
    xyz = points_mm[index]
    uv = pixels[index]
    info = [dict(kp_t1_pt=tuple(x)) for x in uv]
    cv2.setRNGSeed(42)
    native = cv2.solvePnPRansac
    captured = {}
    def observe(obj,im,k,dist,**params):
        np.testing.assert_array_equal(obj.reshape(-1,3),xyz/1000)
        np.testing.assert_array_equal(im.reshape(-1,2),uv)
        assert obj.dtype==im.dtype==np.float64
        assert params==dict(iterationsCount=1000,reprojectionError=8.,confidence=.99)
        result = native(obj,im,k,dist,**params)
        captured['settings'] = params
        captured['ransac'] = [] if result[3] is None else index[result[3].ravel()].tolist()
        return result
    with patch.object(cv2,'solvePnPRansac',observe),warnings.catch_warnings(record=True) as log:
        warnings.simplefilter('always')
        start = time.perf_counter()
        t,r,summary = solver.estimate_pose_change_pnp(xyz,info,None)
        elapsed = time.perf_counter()-start
    rec = dict(n=len(index),status=summary['status'],seconds=elapsed,warnings=[str(w.message) for w in log],
               **captured)
    if summary['status']!='success':
        return None,dict(rec,reason=str(summary))
    D = np.eye(4)
    D[:3,:3],D[:3,3] = r,t
    final = index[summary['inlier_indices']]
    grid = (pixels[final]*3//1024).astype(int)
    rec.update(final=final.tolist(),mean_px=summary['mean_error'],D=D.tolist(),
               grid=np.bincount(3*grid[:,1]+grid[:,0],minlength=9).tolist(),
               rv_deg=np.degrees(R.from_matrix(r).as_rotvec()).tolist(),
               deg=angle(R.from_matrix(r)),metres=np.linalg.norm(t))
    return D,rec


def camera(x,D):
    return (x-D[:3,3])@D[:3,:3]


def project(y):
    return F*y[:,:2]/y[:,2,None]+512


def residual(x_mm,D,pixels,index):
    y = camera(x_mm[index]/1000,D)
    if not (y[:,2]>0).all():
        raise ValueError("Nonpositive evaluation depth")
    return np.linalg.norm(project(y)-pixels[index],axis=1)


def jacobian(y):
    """Left perturbation of target coordinates, metres then radians."""
    x,v,z = y.T
    J = np.zeros((len(y),2,3))
    J[:,0,0] = J[:,1,1] = F/z
    J[:,:,-1] = -F*y[:,:2]/z[:,None]**2
    skew = np.zeros((len(y),3,3))
    skew[:,0,1],skew[:,0,2],skew[:,1,2] = -z,v,-x
    return np.concatenate([J,J@(skew.transpose(0,2,1)-skew)],axis=2)


def leverage(y):
    j = jacobian(y).reshape(-1,6)
    t,r = j[:,:3],j[:,3:]
    u = r-t@np.linalg.lstsq(t,r,rcond=None)[0]
    left,s,_ = np.linalg.svd(u,full_matrices=False)
    return (left**2).reshape(len(y),-1).sum(axis=1)/3,s


def pair(file,ids,solver,depth,out):
    with np.load(file) as cap:
        xyz,a,b = [cap[k] for k in ('corr_xyz0_mm','corr_uv0','corr_uv1')]
        for k,uv in enumerate((a,b)):
            np.testing.assert_array_equal(cap[f'features_{2*k}_uv'][ids[:,k]],uv)
    z,good,edge = rendered(depth,a)
    keep = good & ~edge
    assert np.isfinite(xyz).all() and np.all(xyz[:,2]>0)
    train,test = split(a,b,keep)
    X = variants(xyz,a,z)
    band = np.digitize(z,[5.,10.,20.])
    common = np.flatnonzero(keep)
    base = read(file.with_suffix('.json'))
    arrays = dict(ids=ids,xyz_mm=xyz,uv0=a,uv1=b,rendered_m=z,good=good,edge=edge,
                  common=keep,train=train,test=test,band=band,B_mm=X['B'],C_mm=X['C'])
    record = dict(index=base['index'],frame=base['frame_info'],original=len(a),common=len(common),
                  centre_invalid=int(sum(~np.isfinite(sample(depth,a)))),footprint_invalid=int(sum(~good)),
                  discontinuity=int(sum(edge)),train=int(sum(train)),test=int(sum(test)),
                  purged=int(sum(keep & ~train & ~test)),fits={})
    poses = {}
    for name,pts,indices in [('full',xyz,np.arange(len(a)))]+[
            (prefix+k,points,idx) for prefix,idx in [('',common),('hold_',np.flatnonzero(train))]
            for k,points in X.items()]:
        D,r = solve(solver,pts,b,indices)
        record['fits'][name] = r
        if D is None:
            continue
        poses[name] = D
        if name=='full':
            old = base['comparison']['pnp']
            np.testing.assert_array_equal(D[:3,:3],old['rotation'])
            np.testing.assert_array_equal(D[:3,3],old['translation'])
            assert r['final']==old['summary']['inlier_indices']
        scoring = np.flatnonzero(test) if name.startswith('hold_') else common
        for k,model in X.items():
            err = residual(model,D,b,scoring)
            arrays[name+'_'+k+'_px'] = err
            r['score_'+k] = dict(n=len(err),mean=np.mean(err),median=np.median(err),
                                rmse=np.sqrt(np.mean(err**2)),p95=np.percentile(err,95))
    if 'B' in poses:
        D = poses['B']
        lev,s = leverage(camera(X['B'][common]/1000,D))
        arrays['angular_leverage_common'] = lev
        record.update(singular=s.tolist(),condition=s[0]/s[-1],bands=[])
        for j in range(4):
            use = keep & (band==j)
            hybrid = X['B'].copy()
            hybrid[use] = X['C'][use]
            M,r = solve(solver,hybrid,b,common)
            item = dict(n=int(sum(use)),leverage=sum(lev[use[common]]).item() if use.any() else 0.,
                        median_abs_z_m=np.median(abs(z[use]-xyz[use,2]/1000)) if use.any() else None,
                        support={k:int(sum(use[record['fits'][k]['final']])) for k in X if k in poses},fit=r)
            if M is not None:
                item.update(change_deg=angle(R.from_matrix(D[:3,:3].T@M[:3,:3])),
                            change_m=np.linalg.norm(D[:3,3]-M[:3,3]))
            record['bands'].append(item)
    np.savez_compressed(out/file.name,**arrays)
    return record

def summarize(records,gt):
    result = {}
    for name in records[0]['fits']:
        fits = [r['fits'][name] for r in records]
        successes = [f for f in fits if f['status']=='success']
        summary = dict(success=len(successes),seconds=sum(f['seconds'] for f in fits))
        result[name] = summary
        if len(successes)!=len(fits):
            continue
        D = [np.array(f['D']) for f in fits]
        summary.update(motion([R.from_matrix(d[:3,:3]) for d in D],[d[:3,3] for d in D],gt))
        summary.update(n=sum(f['n'] for f in fits),final=sum(len(f['final']) for f in fits),
                       ransac=sum(len(f['ransac']) for f in fits))
        trajectory = [np.eye(4)]
        for d in D:
            trajectory.append(trajectory[-1]@d)
        summary['trajectory'] = np.array(trajectory).tolist()
        for k in 'ABC':
            scores = [f['score_'+k] for f in fits]
            summary['pooled_rmse_'+k] = np.sqrt(np.average([s['rmse']**2 for s in scores],
                                                           weights=[s['n'] for s in scores]))
    return result


def main(v,ids,out):
    if not __debug__ or not (ids/'verified.txt').exists():
        raise RuntimeError("Verify IDs first")
    cv2.setNumThreads(1)
    np.random.seed(42)
    prior = v/'cross_dataset_rotation_20261207'
    captures = prior/'lusnar_controls_412/captures'
    evidence = read(v/'lusnar_depth_20261213/provenance.json')
    assert all(sha(Path(k))==h for k,h in evidence['hashes'].items())
    assert cv2.__version__==evidence['capture']['runtime']['opencv']=='4.12.0'
    dataset = Path(evidence['capture']['arguments']['dataset'])
    out.mkdir(exist_ok=False)
    solver = core(out)
    records = {}
    for label,start in WINDOWS.items():
        records[label] = []
        for i in range(start,start+8):
            file = captures/label/f'{i:04d}.npz'
            frame = read(file.with_suffix('.json'))['frame_info']
            depth,_ = load_depth(dataset,frame['frame_t_number'],{})
            record = pair(file,np.load(ids/f'{i:04d}.npy'),solver,depth,out)
            records[label].append(record)
            print(i,record['common'],[x['status'] for x in record['fits'].values()],flush=True)
    (out/'fits.json').write_text(json.dumps(records,allow_nan=False))
    ref = {int(x['index']):x for x in csv.DictReader((prior/'lusnar_comparison/pairs.csv').read_text().splitlines())}
    summary,rows = {},[]
    for label,items in records.items():
        gt = []
        for r in items:
            g = ref[r['index']]
            assert int(g['source_timestamp_ns'])==r['frame']['frame_t_number']
            assert int(g['target_timestamp_ns'])==r['frame']['frame_t1_number']
            gt.append(float(g['gt_angle_deg']))
            for k,f in r['fits'].items():
                rows.append(dict(source=r['index'],target=r['index']+1,variant=k,
                        source_ns=g['source_timestamp_ns'],target_ns=g['target_timestamp_ns'],
                        n=f['n'],status=f['status'],ransac=len(f.get('ransac',[])),final=len(f.get('final',[])),
                        deg=f.get('deg'),metres=f.get('metres'),gt_deg=gt[-1],seconds=f['seconds'],
                        grid=f.get('grid'),rv_deg=f.get('rv_deg'),D=f.get('D'),warnings=f['warnings'],
                        **{'rmse_'+x:f.get('score_'+x,{}).get('rmse') for x in 'ABC'}))
        summary[label] = summarize(items,np.array(gt))
    save_csv(out/'pairs.csv',rows)
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
