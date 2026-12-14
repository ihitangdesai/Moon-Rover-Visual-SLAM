"""Independent audit of fixed-support identities, geometry, predictions and GT scores."""
from pathlib import Path
import sys
import csv
import numpy as np
from scipy.spatial import cKDTree
from tools.kitti_rigid_capture import IDS,load,sha,save
from tools.kitti_evaluate import poses
from tools.kitti_review import angle


def main(root,out):
    scores = load(out/'scores/scores.json')
    m = load(out/'capture.json')
    seal = load(out/'fits/frozen.json')
    gt = poses(root/'data_odometry_poses/dataset/poses/04.txt',271)
    K = np.array(m['calibration']['P_left'])[:,:3]
    with (out/'scores/models.csv').open(newline='') as f:
        models = {(int(r['source']),r['method']):r for r in csv.DictReader(f)}
    checks = []
    for i,r in zip(IDS,scores,strict=True):
        path = out/f'fits/{i:03}.json'
        if sha(path)!=seal['files'][path.name] or i!=r['source']:
            raise ValueError(path)
        fits = load(path)
        with np.load(out/f'{i:03}.npz') as arr:
            uv = arr['uv']
            ids = np.column_stack([arr['ids'],arr['right']])
            x,y = arr['xyz'].transpose(1,0,2).astype(float)/1000
            tr,h = np.array(fits['train']),np.array(fits['held'])
            train_a = tr[np.asarray(fits['train_gate']['accepted'],int)]
            a = arr['mask']
        for col in ids.T:
            if np.intersect1d(col[tr],col[h]).size:
                raise ValueError('Shared identity')
        gap = min(cKDTree(eye[h]).query(eye[tr])[0].min() for eye in uv.transpose(1,0,2))
        if gap<=2:
            raise ValueError('Shared pixels')
        G = np.linalg.solve(gt[i],gt[i+1])
        predicted = (x-G[:3,3])@G[:3,:3]
        far = np.linalg.norm(predicted-y,axis=1)>=.5
        q = predicted@K.T
        consistent = (predicted[:,2]>0)&(np.linalg.norm(q[:,:2]/q[:,2,None]-uv[:,2],axis=1)<8)
        if (~far).sum()!=r['gt_support']:
            raise ValueError('Direction or units mismatch')
        checks.append(dict(source=i,train_hold_gap=gap,n=len(x),outside_3d=far.sum(),
                           outside_3d_inside_2d=(far&consistent).sum(),inside_2d=consistent.sum(),
                           rejected=not r['kept']))
        for name,c in fits['candidates'].items():
            if 'T' not in c:
                continue
            idx = dict(A=a,A_train=train_a,B_train=tr).get(name,np.arange(len(x)))
            T = np.array(c['T'])
            np.testing.assert_allclose(T[:3,:3].T@T[:3,:3],np.eye(3),atol=1e-10)
            np.testing.assert_allclose(np.linalg.det(T[:3,:3]),1.,atol=1e-10)
            rec = models[i,name]
            np.testing.assert_allclose(float(rec['rpe_deg']),angle(G[:3,:3].T@T[:3,:3]),atol=1e-9)
            np.testing.assert_allclose(float(rec['rpe_m']),np.linalg.norm(G[:3,3]-T[:3,3]),atol=1e-9)
            q = (K@np.linalg.inv(T)[:3]@np.c_[x,np.ones(len(x))].T).T
            e = np.linalg.norm(q[:,:2]/q[:,2,None]-uv[:,2],axis=1)
            valid = idx[(q[idx,2]>0)&(e[idx]<8)]
            np.testing.assert_array_equal(np.sort(c['inliers']),np.sort(valid))
            if name.endswith('_train'):
                np.testing.assert_allclose(np.percentile(e[h],[50,90,99]),c['held'],atol=1e-8)
    save(out/'scores/independent.json',checks)
    for rejected in [True,False]:
        group = [x for x in checks if x['rejected']==rejected]
        print(rejected,{k:sum(int(x[k]) for x in group) for k in
                        ('n','outside_3d','outside_3d_inside_2d','inside_2d')})
    print('Min distance in any eye:',min(x['train_hold_gap'] for x in checks))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
