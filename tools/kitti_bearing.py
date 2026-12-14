"""Matched Phase 7 PnP only. No reference poses read by the solver."""
from pathlib import Path
import sys
import warnings

import numpy as np
from scipy.spatial import cKDTree

from tools.kitti_paired import atomic, digest, encoded, load, sha, seed, ImprovedVisualSLAM
from tools.kitti_rotation import verify, population, project, length
from tools.kitti_rigid_fit import fit, split

BASE6 = '0cef890d098acda509c1b62b5d5d98d477a7a6e296aa86387b16e264157d15b7'


def bearing(x,uv,K):
    """Optical millimetres. The last coordinate is perpendicular depth."""
    x = np.asarray(x,dtype=float)
    if (x.ndim!=2 or x.shape[1]!=3 or uv.shape!=(len(x),2)
            or not np.isfinite(x).all() or not np.isfinite(uv).all() or np.any(x[:,2]<=0)):
        raise ValueError('Invalid geometry')
    result = x.copy()
    result[:,:2] = (uv-K[:2,2])*x[:,2,None]/K.diagonal()[:2]
    return result


def points(a,K,key):
    xyz = a['xyz'].astype(float,copy=True)
    if key=='B':
        xyz[:,0] = bearing(xyz[:,0],a['uv'][:,0],K)
        np.testing.assert_allclose(project(xyz[:,0],K),a['uv'][:,0],rtol=0,atol=1e-10)
    np.testing.assert_array_equal(xyz[:,:,2],a['xyz'][:,:,2])
    np.testing.assert_array_equal(xyz[:,1],a['xyz'][:,1])
    return xyz


def separation(a):
    train,held = split(a['uv'],a['ids'],a['right'])
    assert len(held) and len(train)
    for col in np.column_stack([a['ids'],a['right']]).T:
        assert not np.intersect1d(col[train],col[held]).size
    for xy in a['uv'].transpose(1,0,2):
        assert cKDTree(xy[held]).query(xy[train])[0].min()>2
    return train,held


def replay(vo,xyz,uv,idx):
    with warnings.catch_warnings(record=True) as messages:
        warnings.simplefilter('always')
        seed()
        f = fit(vo,xyz,uv,idx,42)
        seed()
        second = fit(vo,xyz,uv,idx,42)
    return dict(f,repeat=encoded(f)==encoded(second),warnings=[str(m.message) for m in messages])


def check_a(row,b,pose):
    f = row['full']
    assert f['status']=='success' and f['repeat']
    np.testing.assert_array_equal(f['T'],b['transformation_matrix'])
    summary = b['pose_comparison']['pnp']['summary']
    np.testing.assert_array_equal(f['inliers'],summary['inlier_indices'])
    assert [len(set(f['ransac']))]==b['ransac']
    pose = pose@f['T']
    np.testing.assert_array_equal(pose,b['current_pose'])
    return pose


def main(root,run,prior,out,key):
    if not __debug__ or key not in ('A','B'):
        raise ValueError('Require Python assertions and explicit variant')
    data,cfg = verify(root,run)
    assert sha(prior/'SHA256SUMS.txt')==BASE6
    if key=='A':
        out.mkdir()
        baseline = None
    else:
        assert sha(out/'A.json')==load(out/'A_seal.json')['hash']
        baseline = load(out/'A.json')
    seed()
    vo = ImprovedVisualSLAM(data.left_camera,data.right_camera,output_dir=out/'scratch',
                            triangulation_backend='manual')
    K = vo.camera_matrix
    assert not vo.pnp_recovery and vo.adaptive_params.params==cfg['settings']
    np.testing.assert_array_equal(vo.left_camera.optical_pose(),np.eye(4))
    np.testing.assert_array_equal(K,data.P[0][:,:3])
    np.testing.assert_array_equal(data.P[0][2],[0,0,1,0])
    results = []
    pose = np.eye(4)
    for i in range(270):
        b,a,idx = population(run,i,cfg)
        assert b['recovery']['accepted']==b['recovery']['attempted']
        assert b['recovery']['accepted']==(b['recovery']['rigid_status']=='rejected_estimate')
        assert np.isfinite(a['uv']).all() and np.isfinite(a['xyz']).all()
        assert np.all(a['xyz'][:,0,2]>0)
        raw = digest(a)
        train,held = separation(a)
        meta = dict(source=i,target=i+1,original=raw,indices=idx,train=train,held=held,
                    shared=digest(dict(uv=a['uv'],ids=a['ids'],right=a['right'],z=a['xyz'][:,0,2])),
                    route='recovery' if b['recovery']['accepted'] else 'native')
        if baseline is not None:
            assert encoded(meta)==encoded(baseline[i]['meta'])
        xyz = points(a,K,key)
        row = dict(meta=meta,xyz=digest(dict(x=xyz[:,0])),
                   full=replay(vo,xyz,a['uv'],np.arange(len(idx))),
                   spatial=replay(vo,xyz,a['uv'],train))
        if key=='A':
            pose = check_a(row,b,pose)
        assert raw==digest(a)
        results.append(row)
    path = out/(key+'.json')
    atomic(path,results)
    seal = dict(hash=sha(path),script=sha(Path(__file__)),plan=sha(Path('KITTI_PHASE7_PLAN.md')),
                config=sha(run/'config.json'),n=len(results))
    atomic(out/(key+'_seal.json'),seal)
    print(key,seal,sum('T' in r['full'] for r in results),sum('T' in r['spatial'] for r in results))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:5]),sys.argv[5])
