"""Score sealed PnP/rigid fits, never provide reference transforms to a solver."""
from pathlib import Path
import sys
import numpy as np
from tools.kitti_evaluate import poses, error
from tools.kitti04_metrics import table
from tools.kitti_rigid_capture import IDS, load, sha, save
from tools.kitti_rigid_fit import grid, residual


def metrics(T,G):
    T = np.array(T)
    m,r = error(T,G)
    mag,deg = error(np.eye(4),T)
    gt_m,gt_deg = error(np.eye(4),G)
    return dict(m=mag,deg=deg,rpe_m=m,rpe_deg=r,delta_m=mag-gt_m,delta_deg=deg-gt_deg)


def screen(b,train,orders,held):
    if not all('T' in f for f in [b,train,*orders]):
        return dict(credible=False,missing_fit=True)
    dm,dr = np.max([error(np.array(b['T']),np.array(f['T'])) for f in orders],axis=0)
    return dict(order_m=dm,order_deg=dr,credible=bool(dm<=.05 and dr<=.10 and
        np.count_nonzero(b['grid'])>=6 and len(held)>=30 and train['held'][0]<=2 and train['held'][1]<=8
        and b['rpe_m']<=.10 and b['rpe_deg']<=.18))


def summaries(arrays,mask):
    a = {k:v[mask] for k,v in arrays.items()}
    row = dict(n=int(mask.sum()))
    if mask.any():
        for k,v in a.items():
            row[k] = np.mean(v) if v.dtype==bool else np.median(v)
        row['p90_3d_m'] = np.percentile(a['error3d_m'],90)
    return row


def geometry(arr,gate,G,P):
    x,y = arr['xyz'].astype(float).transpose(1,0,2)/1000
    uv = arr['uv']
    K = P[0,:,:3]
    T = np.linalg.inv(G)
    pred = x@T[:3,:3].T+T[:3,3]
    diff = pred-y
    E = np.linalg.norm(diff,axis=1)
    M = np.array(gate['best'])
    raw = np.linalg.norm(x@M[:3,:3].T+M[:3,3]-y,axis=1)
    assert (raw<.5).sum()==gate['count']
    pixel = residual(G,arr['xyz'][:,0],uv[:,2],K)[0]
    # Derivatives of target-coordinate mismatch with fixed left bearings;
    # one source and one target disparity perturbation in isolation.
    fb = -P[1,0,3]
    dx = -(x*x[:,2,None]/fb)@T[:3,:3].T
    dy = y*y[:,2,None]/fb
    along = y/np.linalg.norm(y,axis=1)[:,None]
    longitudinal = (diff*along).sum(1)
    a = dict(depth=x[:,2],target_depth=y[:,2],disparity=uv[:,0,0]-uv[:,1,0],
             target_disparity=uv[:,2,0]-uv[:,3,0],raw_inlier=raw<.5,gt_inlier=E<.5,
             raw_error_m=raw,error3d_m=E,axial_m=np.abs(diff[:,2]),
             transverse_m=np.linalg.norm(diff-along*longitudinal[:,None],axis=1),
             along_ray_m=np.abs(longitudinal),target_pixel_error=pixel,within8=pixel<8,
             src_response_m=.1*np.linalg.norm(dx,axis=1),dst_response_m=.1*np.linalg.norm(dy,axis=1))
    for j in range(4):
        q = (x if j<2 else y)@P[j%2,:,:3].T + P[j%2,:,3]
        a['stereo_px_'+str(j)] = np.linalg.norm(q[:,:2]/q[:,2,None]-uv[:,j],axis=1)
    return a


def main(root,out):
    manifest = load(out/'capture.json')
    seal = load(out/'fits/frozen.json')
    if sha(out/'capture.json')!=seal['manifest']:
        raise ValueError('Changed capture manifest')
    for i in IDS:
        f = out/f'fits/{i:03}.json'
        if sha(f)!=seal['files'][f.name] or sha(out/f'{i:03}.npz')!=manifest['pairs'][str(i)]['sha256']:
            raise ValueError(f)
    file = root/'data_odometry_poses/dataset/poses/04.txt'
    if sha(file)!='4e1e0a630543706d76904b45f6ee2dbfa8b03b6e4319d6fc268ef302062806e1':
        raise ValueError('Reference mismatch')
    gt = poses(file,271)
    P = np.array([manifest['calibration'][k] for k in ['P_left','P_right']])
    scores,models,regions,bands,all_pts = [],[],[],[],[]
    for i in IDS:
        orig = manifest['pairs'][str(i)]
        item = load(out/f'fits/{i:03}.json')
        gates = item['gates']
        gate = gates[0]
        G = np.linalg.inv(gt[i])@gt[i+1]
        group = next(k for k,v in manifest['groups'].items() if i in v)
        common = dict(source=i,target=i+1,historical=group)
        candidates = item['candidates']
        for name,f in candidates.items():
            row = dict(**common,method=name,status=f['status'],n=f['n'],ransac=len(f['ransac']))
            if 'T' in f:
                f.update(metrics(f['T'],G))
                row.update(metrics(f['T'],G),validated=len(f['inliers']),positive=f['positive'],
                           cells=np.count_nonzero(f['grid']),median_fit=f['residual'][0],
                           p90_fit=f['residual'][1],median_all=f['common'][0],p90_all=f['common'][1])
                if 'held' in f:
                    row.update(held=len(item['held']),median_held=f['held'][0],p90_held=f['held'][1],
                               held_positive=f['held_positive'])
            models.append(row)
        if orig['prior_success']:
            models.append(dict(**common,method='historical',**metrics(orig['prior_transform'],G)))
        for seed,g in zip([42,7,123],gates):
            models.append(dict(**common,method=f'raw_{seed}',status=g['status'],n=g['n'],
                               **metrics(np.linalg.inv(g['best']),G)))
        b = candidates['B']
        train = candidates['B_train']
        row = dict(**common,prior_n=orig['prior'][-2],prior_kept=orig['prior'][-1],
                   n=gate['n'],best=gate['count'],required=gate['required'],margin=gate['margin'],
                   fraction=gate['fraction'],history=gate['history'],reason=gate['reason'],
                   kept=len(gate['accepted']),degenerate=gate['degenerate'],
                   seed_counts=[g['count'] for g in gates],seed_pass=[bool(g['accepted']) for g in gates],
                   held=len(item['held']),train=len(item['train']),status=b['status'],
                   **screen(b,train,[candidates['order7'],candidates['order123']],item['held']))
        if 'T' in b:
            row.update(metrics(b['T'],G),ransac=len(b['ransac']),valid=len(b['inliers']),
                       grid=np.count_nonzero(b['grid']),median_all=b['common'][0],p90_all=b['common'][1])
            row['seed_max_deg'] = max(error(np.array(b['T']),np.array(candidates[k]['T']))[1]
                                      for k in ('seed7','seed123') if 'T' in candidates[k])
        if 'T' in train:
            row.update(median_held=train['held'][0],p90_held=train['held'][1])
        with np.load(out/f'{i:03}.npz') as arr:
            a = geometry(arr,gate,G,P)
            cells = grid(arr['uv'][:,2])
        row.update(gt_support=int(a['gt_inlier'].sum()),gt_3d_med=np.median(a['error3d_m']))
        scores.append(row)
        all_pts.append(a)
        for k in range(24):
            regions.append(dict(**common,cell=k,**summaries(a,cells==k)))
        for k in range(5):
            bands.append(dict(**common,band=k,**summaries(a,np.digitize(a['depth'],[10,20,40,60])==k)))
    for label,subset in [('all',all_pts),('gate_rejected',[v for v,r in zip(all_pts,scores) if not r['kept']]),
                         ('gate_passed',[v for v,r in zip(all_pts,scores) if r['kept']])]:
        if subset:
            a = {k:np.concatenate([v[k] for v in subset]) for k in subset[0]}
            for k in range(5):
                bands.append(dict(source=label,band=k,**summaries(a,np.digitize(a['depth'],[10,20,40,60])==k)))
    dest = out/'scores'
    dest.mkdir()
    for name,rows in [('pairs',scores),('models',models),('regions',regions),('bands',bands)]:
        table(dest/(name+'.csv'),rows)
    save(dest/'scores.json',scores)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
