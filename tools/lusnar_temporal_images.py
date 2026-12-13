"""Actual Moon_1 temporal measurements, no fitted flow poses."""
from pathlib import Path
import csv
import sys
from collections import Counter
import numpy as np
import cv2
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as R
from tools.lusnar_temporal_pixels import (read, sha, save_csv, verified, support, evaluate,
                                         core, camera, project, angle)


def lk(img,next_img,a):
    cfg = dict(winSize=(21,21),maxLevel=3,
               criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01))
    p = a.astype('f')
    q,ok,_ = cv2.calcOpticalFlowPyrLK(img,next_img,p,None,**cfg)
    back,valid,_ = cv2.calcOpticalFlowPyrLK(next_img,img,q,None,**cfg)
    fb = np.linalg.norm(back-p,axis=1)
    keep = (ok.ravel()>0)&(valid.ravel()>0)&(fb<=.5)
    for u in (q,back):
        keep &= ((u>=0)&(u<1024)).all(axis=1)
    return q-a,keep,fb


def unique(uv):
    return np.sort(np.unique(np.rint(uv),axis=0,return_index=True)[1])


def corr(x,values,seed):
    """Centered vector cosine across nearest-neighbour pairs with a permutation control."""
    idx = unique(x)
    nn = cKDTree(x[idx]).query(x[idx],k=2)[1][:,1]
    v = values[idx]-values[idx].mean(axis=0)
    def score(z):
        return float(np.sum(z*z[nn])/(np.linalg.norm(z)*np.linalg.norm(z[nn])))
    return score(v),score(np.random.default_rng(seed).permutation(v))


def chains(prev,cur):
    left = prev['ids'][:,1]
    right = cur['ids'][:,0]
    c1,c2 = Counter(left),Counter(right)
    to = {k:i for i,k in enumerate(right)}
    pairs = [(i,to[k]) for i,k in enumerate(left) if c1[k]==c2[k]==1
             and np.array_equal(prev['b'][i],cur['a'][to[k]])]
    i,j = np.array(pairs).T
    valid = prev['valid'][i]&cur['valid'][j]
    result = dict(n=len(i),both=int(sum(valid)))
    for name in ['feature','flow','difference']:
        x,y = prev[name][i],cur[name][j]
        opposite = np.sum(x*y,axis=1)<0
        result[name] = int(sum(opposite[valid]))
        if name=='feature':
            result['all_feature'] = int(sum(opposite))
    return result


def main(v,dataset,out):
    if not __debug__:
        raise RuntimeError('Assertions required')
    cv2.setNumThreads(1)
    phase = read(v/'phase5a_rotation_20261029/image_sensor/checks.json')
    baseline = {r['index']:r for r in read(out/'baseline.json')}
    obs = out/'observations'
    obs.mkdir(exist_ok=False)
    solver = core(obs)
    rows,regions,tracks,paired = [],[],[],[]
    prev = None
    for label,i,info,ids,a,b,x in verified(v):
        phase_row = next(r for r in phase[label]['rows'] if r['index']==i)
        times = [info['frame_info'][k] for k in ('frame_t_number','frame_t1_number')]
        images = []
        for t in times:
            name = Path('image0/color')/f'{t}.png'
            assert sha(dataset/name)==info['image_sha256'][str(name)]
            images.append(cv2.imread(str(dataset/name),0))
        flow,valid,fb = lk(*images,a)
        feat = b-a
        diff = feat-flow
        D = np.array(baseline[i]['D'])
        residual = b-project(camera(x/1000,D))
        matched = support(a,b,ids,x/1000)
        paired.append(dict(index=i,**evaluate(solver,x,b,matched)))
        u = images[0].astype(np.float64)
        var = cv2.blur(u*u,(9,9))-cv2.blur(u,(9,9))**2
        tex = np.sqrt(np.maximum(0,var))[tuple(np.rint(a).astype(int).T[::-1])]
        magnitude = np.linalg.norm(feat,axis=1)
        k = info['comparison']['kabsch']
        row = dict(interval=label,index=i,start=times[0],end=times[1],n=len(a),
                   vo_deg=baseline[i]['deg'],vo_m=baseline[i]['metres'],
                   gt_deg=phase_row['gt_angle_deg'],phase=phase_row['whole']['shift_px'],
                   response=phase_row['whole']['response'],kabsch_status=k['summary']['status'],
                   exact=int(sum(magnitude==0)),tiny=int(sum(magnitude<.01)),
                   same_source=len(a)-len(np.unique(a,axis=0)),same_target=len(b)-len(np.unique(b,axis=0)),
                   rounded_source=len(a)-len(unique(a)),rounded_target=len(a)-len(unique(b)),
                   valid=int(sum(valid)),fb_med=np.median(fb[valid]),texture_median=np.median(tex[valid]))
        if row['kabsch_status']=='success':
            K = R.from_matrix(k['rotation']).inv()
            row.update(kabsch_deg=angle(K),kabsch_m=np.linalg.norm(k['translation']),
                       kabsch_vs_pnp_deg=angle(K.inv()*R.from_matrix(D[:3,:3])))
        for key,p in [('source',a),('target',b)]:
            for j in range(2):
                fraction = p[:,j]%1
                row[f'{key}_{j}_hist'] = np.histogram(fraction,bins=10,range=(0,1))[0].tolist()
                row[f'{key}_{j}_near_integer'] = np.mean(np.minimum(fraction,1-fraction)<.05)
        vectors = dict(feature=feat,flow=flow,difference=diff,postfit=residual)
        for key,z in vectors.items():
            row[key+'_nn'],row[key+'_shuffle'] = corr(a[valid],z[valid],51000+i)
            row[key+'_med'] = np.median(z[valid],axis=0).tolist()
            row[key+'_mag'] = np.median(np.linalg.norm(z[valid],axis=1))
            for name,h in [('low',tex<row['texture_median']),('high',tex>=row['texture_median'])]:
                row[key+'_'+name] = np.median(np.linalg.norm(z[valid&h],axis=1))
        cells = (a[:,0]//256+4*(a[:,1]//256)).astype(int)
        for cell in range(16):
            mask = valid & (cells==cell)
            stats = dict(index=i,cell=cell,total=int(sum(cells==cell)),lk=int(sum(mask)))
            for name,z in vectors.items():
                stats[name] = z[mask].mean(axis=0).tolist() if mask.any() else None
            regions.append(stats)
        cur = dict(index=i,ids=ids,a=a,b=b,valid=valid,texture=tex,fb=fb,**vectors)
        if prev is not None and prev['index']==i-1:
            tracks.append(dict(interval=label,middle=i,**chains(prev,cur)))
        prev = cur
        np.savez_compressed(obs/f'{i:04d}.npz',**cur)
        rows.append(row)
    for name,items in [('measurements',rows),('regions',regions),('chains',tracks),('matched_real',paired)]:
        save_csv(obs/(name+'.csv'),items)


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]))
