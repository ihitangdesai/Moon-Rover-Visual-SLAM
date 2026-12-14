"""Bounded KITTI 04 rotation study. Fit and reference analysis run separately."""
import csv
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from tools.kitti_paired import read_edge, load, sha, atomic, seed, KittiDataset, ImprovedVisualSLAM
from tools.kitti_rigid_fit import fit, grid
from tools.kitti04_metrics import table
from tools.lusnar_pnp_depth import jacobian, F

MANIFEST = '84f2dbcddc18b28cd61524b110b3965e3a1431e7c63386fefc4a8e73fa1b1820'
AXES = 'xyz'


def verify(root, run):
    manifest = run/'SHA256SUMS.txt'
    assert sha(manifest)==MANIFEST
    for line in manifest.read_text().splitlines():
        h,n = line.split('  ',1)
        assert sha(run/n)==h, n
    cfg = load(run/'config.json')
    for name,h in cfg['sources'].items():
        assert sha(Path(name))==h
    data = KittiDataset(root,'04')
    assert data.contract==cfg['calibration'] and data.times==cfg['times']
    assert cv2.__version__==cfg['opencv'] and np.__version__==cfg['numpy']
    return data,cfg


def population(run,i,cfg):
    r,a = read_edge(run/f'edge_{i:03}.npz')
    b = r['B']
    assert r['equal'] and b['success'] and b['segment_id']==0
    assert r['images']==cfg['images'][i:i+2]
    assert (b['source_id'],b['target_id'])==(i,i+1)
    assert [b['source_timestamp_ns'],b['target_timestamp_ns']]==cfg['times'][i:i+2]
    assert b['motion_convention']=='T_output_prev_output_next'
    assert b['pose_frame']=='left_optical_camera'
    rec = b['recovery']['accepted']
    assert rec!=r['A']['success']
    idx = np.arange(len(a['xyz'])) if rec else np.array(b['rigid']['inlier_indices'])
    assert len(idx)==b['num_3d_correspondences']
    return b,{k:v[idx] for k,v in a.items()},idx


def halves(a):
    x = a['uv'][:,:,0]
    left,right = np.flatnonzero(np.all(x<609,axis=1)),np.flatnonzero(np.all(x>=617,axis=1))
    for col in np.column_stack([a['ids'],a['right']]).T:
        assert not np.intersect1d(col[left],col[right]).size
    return dict(left=left,right=right)


def fit_halves(root,run,out):
    data,cfg = verify(root,run)
    out.mkdir()
    vo = ImprovedVisualSLAM(data.left_camera,data.right_camera,output_dir=out/'scratch',
                            triangulation_backend='manual')
    assert cfg['settings']==vo.adaptive_params.params
    np.testing.assert_array_equal(vo.left_camera.optical_pose(),np.eye(4))
    results = []
    for i in range(270):
        b,a,idx = population(run,i,cfg)
        item = dict(source=i,original_indices=idx)
        masks = halves(a)
        for side,mask in masks.items():
            seed()
            f = fit(vo,a['xyz'],a['uv'],mask,42) if len(mask)>=4 else dict(status='insufficient')
            item[side] = dict(f,indices=mask)
        results.append(item)
    atomic(out/'halves.json',results)
    print(sha(out/'halves.json'))


def logrot(R):
    return np.degrees(Rotation.from_matrix(R).as_rotvec())


def audit(g,d):
    """g and d are rotations camera-to-initial and next-to-current."""
    for v in [g,d]:
        np.testing.assert_allclose(v.transpose(0,2,1)@v,np.broadcast_to(np.eye(3),v.shape),atol=1e-9,rtol=0)
        assert np.all(np.linalg.det(v)>0)
    ref = g[:-1].transpose(0,2,1)@g[1:]
    local = logrot(ref.transpose(0,2,1)@d)
    fixed = np.einsum('nij,nj->ni',g[1:],local)
    q = Rotation.identity()
    v = Rotation.identity()
    cumulative = []
    for j,(step,w) in enumerate(zip(d,fixed)):
        v = v*Rotation.from_matrix(step)
        q = q*Rotation.from_rotvec(np.radians(w))
        np.testing.assert_allclose(q.as_matrix(),v.as_matrix()@g[j+1].T,atol=1e-9)
        cumulative.append(np.degrees(q.as_rotvec()))
    return local,fixed,np.array(cumulative)


def project(y,K):
    h = y@K.T
    return h[:,:2]/h[:,2:]


def target(D,X):
    return (X-D[:3,3])@D[:3,:3]


def derivatives(y,K):
    assert K[0,0]==K[1,1] and K[0,1]==0
    return jacobian(y)*(K[0,0]/F)


def response(J,res):
    # Linear pixel -> inverse camera orientation influence with translation removed.
    M = J.reshape(-1,6)
    t,r = M[:,:3],M[:,3:]
    u = r-t@np.linalg.lstsq(t,r,rcond=1e-10)[0]
    s = np.linalg.svd(u,compute_uv=False)
    if s[-1]<=1e-10*s[0]:
        raise ValueError('unobservable')
    return -np.degrees(np.linalg.pinv(u)@res.reshape(-1)),s[0]/s[-1]


def normal_response(y,t,K,res):
    # The line spans the translated point and epipole. Focal lengths equal.
    n = np.cross(y,t)[:,:2]
    norm = np.linalg.norm(n,axis=1)
    if np.any(norm<1e-12):
        raise ValueError('undefined epipolar line')
    n = n/norm[:,None]
    J = np.einsum('ni,nij->nj',n,derivatives(y,K))
    val = np.sum(n*res,axis=1)
    return response(J,val)


if __name__=='__main__' and sys.argv[-1]=='fit':
    fit_halves(*map(Path,sys.argv[1:-1]))


def fields(row,name,vec):
    row.update({name+'_'+k:float(x) for k,x in zip(AXES,vec)})


def length(a):
    return np.linalg.norm(a,axis=-1)


def reference(root,run):
    path = root/'data_odometry_poses/dataset/poses/04.txt'
    assert sha(path)==load(run/'audit.json')['gt_sha256']
    g = np.broadcast_to(np.eye(4),(271,4,4)).copy()
    g[:,:3] = np.loadtxt(path).reshape(271,3,4)
    R = g[:,:3,:3]
    print('GT orthogonality max',np.max(abs(R.transpose(0,2,1)@R-np.eye(3))))
    assert np.all(np.linalg.det(R)>0) and np.max(abs(R.transpose(0,2,1)@R-np.eye(3)))<1e-6
    np.testing.assert_allclose(g[0],np.eye(4),atol=1e-6)
    # Polar iteration independent of the Phase 5 SVD.
    for _ in range(2):
        R[:] = .5*(R+np.linalg.inv(R).transpose(0,2,1))
    return np.linalg.inv(g[0])@g


def angles(root,run,out):
    data,cfg = verify(root,run)
    g = reference(root,run)
    records = [population(run,i,cfg)[0] for i in range(270)]
    d = np.array([b['transformation_matrix'] for b in records])
    pose = np.eye(4)
    for b,T in zip(records,d):
        pose = pose@T
        np.testing.assert_allclose(pose,b['current_pose'],atol=1e-10)
        np.testing.assert_array_equal(T[:3,:3],b['pose_comparison']['pnp']['rotation'])
        np.testing.assert_allclose(T[:3,3],b['pose_comparison']['pnp']['translation'],atol=1e-10)
    local,w,cum = audit(g[:,:3,:3],d[:,:3,:3])
    z = np.linalg.inv(pose)@g[-1]
    theta = np.degrees(np.arccos((np.trace(z[:3,:3])-1)/2))
    np.testing.assert_allclose(theta,length(cum[-1]),atol=1e-9)
    with (run/'scores/signed_drift.csv').open() as f:
        prior = list(csv.DictReader(f))
    np.testing.assert_allclose(w,[json.loads(r['signed_step_deg']) for r in prior],atol=1e-9)
    with (run/'scores/pairs.csv').open() as f:
        orig = list(csv.DictReader(f))[270:]
    np.testing.assert_allclose(length(w),[float(r['rpe_deg']) for r in orig],atol=1e-9)
    dist = np.cumsum(length(np.diff(g[:,:3,3],axis=0)))
    gtstep = np.linalg.inv(g[:-1])@g[1:]
    rate = length(logrot(gtstep[:,:3,:3]))
    straight = np.argsort(rate,kind='stable')[:135]
    rows = []
    for i,b in enumerate(records):
        row = dict(source=i,target=i+1,category='recovery' if b['recovery']['accepted'] else 'native',
                   third=i//90,region='straight' if i in straight else 'turn',gt_deg=rate[i],
                   gt_m=length(gtstep[i,:3,3]),estimate_m=length(d[i,:3,3]),distance=dist[i],
                   degrees=length(w[i]),drift=length(cum[i]),axial=w[i]@cum[-1]/theta)
        for key,a in [('local',local),('fixed',w),('cum',cum)]:
            fields(row,key,a[i])
        rows.append(row)
    print('endpoint',theta,cum[-1],length(z[:3,3]),'threshold',max(rate[straight]))
    for k in ['native','recovery']:
        sel = [a for a in rows if a['category']==k]
        print(k,len(sel),sum(a['axial']>0 for a in sel))
    table(out/'rotation.csv',rows)


if __name__=='__main__' and sys.argv[-1]=='angles':
    angles(*map(Path,sys.argv[1:-1]))


def details(root,run,out):
    data,cfg = verify(root,run)
    assert sha(out/'halves.json')=='cc80d1a4ba0ed306cd74ba50b1f495840ada13e02d3538d622b231bc9a8f7c45'
    g = reference(root,run)
    P,H = data.P
    K = P[:,:3]
    with (out/'rotation.csv').open() as file:
        rows = list(csv.DictReader(file))
    buckets,tests = [],[]
    for i,h in enumerate(load(out/'halves.json')):
        row = rows[i]
        b,a,idx = population(run,i,cfg)
        assert int(row['source'])==h['source']==i
        np.testing.assert_array_equal(h['original_indices'],idx)
        X = a['xyz'][:,0]/1000
        left,right,obs = a['uv'][:,:3].transpose(1,0,2)
        T = np.array(b['transformation_matrix'])
        D = np.linalg.solve(g[i],g[i+1])
        U = g[i+1,:3,:3]
        screen = project(X,K)
        left_err = left-screen
        right_err = right-project(X-np.array([data.contract['baseline_m'],0,0]),K)
        Xray = (np.c_[left,np.ones(len(left))]@np.linalg.inv(K).T)*X[:,2,None]
        y,yr,v = (target(D,X),target(D,Xray),target(T,X))
        ref = obs-project(y,K)
        frozen = obs-project(v,K)
        ray = obs-project(yr,K)
        off = ref-ray
        summary = b['pose_comparison']['pnp']['summary']
        valid = (length(frozen)<8)&(v[:,2]>0)
        np.testing.assert_array_equal(np.flatnonzero(valid),summary['inlier_indices'])
        np.testing.assert_allclose(length(frozen[valid]).mean(),summary['mean_error'],atol=1e-8)
        front = (y[:,2]>0)&(yr[:,2]>0)
        row['nonpositive_reference'] = sum(~front)
        assert np.all(front[valid])
        cells = grid(obs)
        bands = np.searchsorted([10,20,40],X[:,2],side='right')
        row.update(n=len(X),inliers=sum(valid),ratio=np.mean(valid),cells=len(np.unique(cells[valid])),
                   peak=np.bincount(cells[valid]).max()/sum(valid),depth=np.median(X[valid,2]),
                   far=np.mean(X[valid,2]>=40),stereo=np.mean(length(left_err[valid])),
                   right=np.mean(length(right_err[valid])),temporal=length(frozen[valid]).mean(),
                   off_px=np.mean(length(off[valid])),ref_px=np.mean(length(ref[valid])),
                   cx=np.mean(obs[valid,0]),cy=np.mean(obs[valid,1]))
        for name,vec in [('gt',ref),('fit',frozen),('source',left_err),('flow',obs-left)]:
            row[name+'_u'],row[name+'_v'] = vec[valid].mean(axis=0)
        for name,labels in [('cell',cells),('depth',bands)]:
            for label in np.unique(labels):
                accept = (labels==label)&valid
                s = dict(source=i,category=row['category'],group=name,label=label,n=sum(labels==label),
                         used=sum(accept))
                if s['used']:
                    for key,res in [('gt',ref),('fit',frozen),('left',left_err),('right',right_err),('ray',ray)]:
                        s[key+'_u'],s[key+'_v'] = res[accept].mean(axis=0)
                        s[key+'_norm'] = length(res[accept]).mean()
                    s['z_m'] = np.median(X[accept,2])
                buckets.append(s)

        def actual(M):
            return U@logrot(D[:3,:3].T@M[:3,:3])

        k = b['pose_comparison']['kabsch']
        row['kabsch'] = k['summary']['status']
        if row['kabsch']=='success':
            kr = np.array(k['rotation'])
            fields(row,'kerr',actual(kr))
            row['k_deg'] = length(actual(kr))
            row['k_gap_deg'] = length(logrot(kr.T@T[:3,:3]))

        def predict(mask):
            assert np.all(front[mask])
            J = derivatives(y[mask],K)
            w,cond = response(J,ref[mask])
            normal,ncond = normal_response(yr[mask],np.linalg.inv(D)[:3,3],K,ray[mask])
            return dict(linear=U@w,normal=U@normal,off=U@response(J,off[mask])[0]),cond,ncond

        preds,row['condition'],row['normal_condition'] = predict(valid)
        for key,val in preds.items():
            fields(row,key,val)
        masks = halves(a)
        for name,other in [('left','right'),('right','left')]:
            own,opp = h[name],h[other]
            np.testing.assert_array_equal(own['indices'],masks[name])
            assert own['status']==opp['status']=='success'
            held = masks[other]
            tr = np.array(own['T'])
            pred,cond,ncond = predict(np.array(own['inliers']))
            test = target(tr,X[held])
            ok = (test[:,2]>0)&front[held]
            px = length(obs[held][ok]-project(test[ok],K))
            s = dict(source=i,category=row['category'],side=name,train=own['n'],used=len(own['inliers']),
                     held=len(held),positive=sum(ok),median=np.median(px),p90=np.percentile(px,90),
                     ref_median=np.median(length(ref[held][ok])),condition=cond,normal_condition=ncond)
            for key,val in dict(pred,own=actual(tr),opposite=actual(np.array(opp['T']))).items():
                fields(s,key,val)
            tests.append(s)
    for name,items in [('measurements',rows),('regions',buckets),('spatial',tests)]:
        table(out/(name+'.csv'),items)


if __name__=='__main__' and sys.argv[-1]=='details':
    details(*map(Path,sys.argv[1:-1]))
