"""Sealed-prefix scoring only. No fitting or estimator imports."""
import csv
import json
import sys
from pathlib import Path
import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree
from tools.kitti_dataset import KittiDataset, sha
from tools.kitti_evaluate import error, poses

root = Path('/mnt/e/KITTI-Odometry/verified')


def held(images, archive, K, baseline):
    left, right, nxt, _ = images
    a = cv.goodFeaturesToTrack(left,1500,.005,8).reshape(-1,2)
    h,w = left.shape

    def valid(p,j):
        return ((p>=0).all(1) & (p<[w,h]).all(1)
                & (cKDTree(archive['kp'+str(j)]).query(p)[0]>4))

    def lk(img,j):
        kwargs = dict(winSize=(21,21),maxLevel=3)
        b,s,_ = cv.calcOpticalFlowPyrLK(left,img,a,None,**kwargs)
        back,t,_ = cv.calcOpticalFlowPyrLK(img,left,b,None,**kwargs)
        return b, (s.ravel() & t.ravel()).astype(bool) & valid(b,j) & (np.linalg.norm(back-a,axis=1)<=.5)

    b,r = lk(right,1)
    c,t = lk(nxt,2)
    d = a[:,0]-b[:,0]
    keep = valid(a,0) & r & t & (abs(a[:,1]-b[:,1])<=1) & (d>1)
    Z = K[0,0]*baseline/d[keep].astype(float)
    x = (np.c_[a[keep],np.ones(len(Z))]@np.linalg.inv(K).T)*Z[:,None]
    return x,c[keep],len(a)


def score(X, gt):
    pos,ang = np.array([error(a,b) for a,b in zip(X,gt)]).T
    steps = np.linalg.inv(X[:-1])@X[1:]
    truth = np.linalg.inv(gt[:-1])@gt[1:]
    e = np.array([error(a,b) for a,b in zip(steps,truth)])
    rmse = np.sqrt((e**2).mean(0))
    return dict(edges=len(e),rpe_mm=rmse[0]*1000,rpe_deg=rmse[1],
                ate_m=np.sqrt(np.mean(pos**2)),end_m=pos[-1],end_deg=ang[-1],
                path_m=np.linalg.norm(steps[:,:3,3],axis=1).sum()),pos,ang,e


def main(run,out):
    seal = json.loads((run/'seal.json').read_text())
    assert len(seal)==41 and all(sha(run/k)==v for k,v in seal.items())
    cfg = json.loads((run/'config.json').read_text())
    assert all(sha(Path(p))==h for p,h in cfg['inputs'].items())
    ref = root/'data_odometry_poses/dataset/poses/04.txt'
    assert sha(ref)=='4e1e0a630543706d76904b45f6ee2dbfa8b03b6e4319d6fc268ef302062806e1'
    gt = poses(ref,271)[:41]
    gt = np.linalg.inv(gt[0])@gt
    d = KittiDataset(root,'04')
    K = d.P[0][:,:3]
    files = sorted(run.glob('edge*.npz'))
    rows = []
    for i,f in enumerate(files):
        with np.load(f) as z:
            row = json.loads(z['record'].tobytes())
        assert row['equal']
        for k in ['A','B']:
            v = row[k]
            assert (v['source_frame_id'],v['target_frame_id'])==(i,i+1)
            assert [v['source_timestamp_ns'],v['target_timestamp_ns']]==d.times[i:i+2]
        rows.append(row)
    out.mkdir()
    cv.setNumThreads(1)
    mapped = [r['B'] for r in rows if 'mapping' in r['B']]
    n = len(mapped)
    assert n and all('mapping' in r['B'] for r in rows[:n])
    X = np.array([np.eye(4)]+[r['A']['current_pose'] for r in rows])
    H = mapped[-1]['history']
    assert [r['image_id'] for r in H]==list(range(n+1))
    paths = dict(A=X[:n+1],online=np.array([np.eye(4)]+[r['mapping']['pose'] for r in mapped]),
                 retro=np.array([r['pose'] for r in H]))
    summary = dict(seal=sha(run/'seal.json'),gt=sha(ref),A_full=score(X,gt)[0],
                   reference_m=score(gt[:n+1],gt)[0]['path_m'],prefix=n)
    per = []
    for i,r in enumerate(rows):
        v = r['B']
        m = v.get('mapping',{})
        ba = m.get('ba',{})
        recovery = v['recovery']
        per.append(dict(i=i,j=i+1,recovered=recovery['accepted'],method=v['chosen_method'],
             shared_s=sum(r['shared'].values()),a_s=r['A']['seconds'],b_s=v['seconds'],rss_kib=r['rss_kib'],
             tracks=v['tracks'] if m else None,associations=v.get('associations'),persistent=v.get('persistent'),
             active=m.get('active_landmarks'),tracked=m.get('tracked_landmarks'),kf=v.get('keyframes'),
             ba=ba.get('status'),iterations=ba.get('iterations'),window=m.get('active_keyframes'),
             factors=2*ba['stereo_observations']+1 if ba.get('committed') else None,
             rms_pre=ba.get('rms_before_px'),rms_post=ba.get('rms_after_px')))
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig,axes=plt.subplots(2,1,figsize=(8,6),sharex=True)
    for key,path in dict(A_full=X,**paths).items():
        metrics,p,a,e = score(path,gt)
        summary[key] = metrics
        if key!='A':
            axes[0].plot(p,label=key)
            axes[1].plot(a,label=key)
        for j,edge in enumerate(e):
            per[j].update({key+'_rpe_mm':edge[0]*1000,key+'_rpe_deg':edge[1],
                           key+'_pos_m':p[j+1],key+'_ori_deg':a[j+1]})
    axes[0].set_ylabel('Position error (m)')
    axes[0].legend()
    axes[1].set_ylabel('Orientation error (deg)')
    axes[1].set_xlabel('Sequence 04 frame')
    fig.tight_layout()
    fig.savefig(out/'drift.png')
    (out/'poses.json').write_text(json.dumps(
        dict(A=X.tolist(),B_online=paths['online'].tolist(),B_retro=paths['retro'].tolist(),
             reference=gt.tolist(),timestamps_ns=d.times[:41]),allow_nan=False))
    fig,ax=plt.subplots(figsize=(9,4))
    frame=np.arange(1,n+1)
    ax.bar(frame,[r['tracked'] for r in per[:n]],label='All tracked (including new)')
    ax.bar(frame,[r['associations'] for r in per[:n]],label='Transferred from previous frame')
    ax.axhline(6,color='black',ls='--',label='Minimum shared for BA')
    ax.set_xticks(frame)
    ax.set_xlabel('Target frame')
    ax.set_ylabel('Landmarks')
    ax.legend()
    fig.tight_layout()
    fig.savefig(out/'support.png')
    errors = {k:[] for k in paths}
    records = {}
    for i,(_,_,images) in enumerate(d.pairs(range(n+1))):
        with np.load(files[i]) as z:
            x,y,total = held(images,z,K,d.contract['baseline_m'])
        predictions = {}
        common = np.ones(len(x),bool)
        for key,path in paths.items():
            T = np.linalg.inv(path[i+1])@path[i]
            q = (x@T[:3,:3].T+T[:3,3])@K.T
            common &= (q[:,2]>0) & np.isfinite(q).all(axis=1)
            predictions[key]=np.linalg.norm(q[:,:2]/q[:,2,None]-y,axis=1)
        per[i].update(corners=total,held=len(y),visible=int(common.sum()))
        records[str(i)] = np.c_[x,y,common,*predictions.values()]
        for key,err in predictions.items():
            errors[key].extend(err[common])
            per[i][key+'_held_median']=float(np.median(err[common])) if common.any() else None
    np.savez_compressed(out/'held.npz',**records)
    for key,err in errors.items():
        if err:
            summary[key]['held_px']=dict(n=len(err),median=np.median(err),p90=np.percentile(err,90),
                                         rmse=np.sqrt(np.mean(np.square(err))))
    with (out/'edges.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in per for k in row)))
        w.writeheader()
        w.writerows(per)
    summary.update(wall=rows[-1]['wall'],peak_mib=rows[-1]['rss_kib']/1024)
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
