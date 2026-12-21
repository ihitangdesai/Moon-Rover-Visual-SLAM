"""Offline evaluation of the preregistered 04 eviction comparison."""
from pathlib import Path
import csv
import json
import sys
import hashlib
import numpy as np
import cv2 as cv
from tools.kitti_wsl_score import held, score, poses, root, KittiDataset, sha


def table(path,rows):
    with path.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def prefix(rows,key):
    for i,row in enumerate(rows):
        if 'stop' in row[key] or 'audit' not in row[key]:
            return i
    return len(rows)


def trajectory(rows,n,keys):
    paths={'A':np.array([np.eye(4)]+[r['A']['current_pose'] for r in rows[:n]])}
    for key in keys:
        hist=rows[n-1][key]['history']
        assert [h['image_id'] for h in hist]==list(range(n+1))
        paths[key+'_online']=np.array([np.eye(4)]+[r[key]['mapping']['pose'] for r in rows[:n]])
        paths[key+'_retro']=np.array([h['pose'] for h in hist])
    return paths


def inventory(rows):
    records=[]
    for key in ('A','B0','B1'):
        for i,row in enumerate(rows):
            v=row[key]
            m=v.get('mapping',{})
            ba=m.get('ba',{})
            a=v.get('audit')
            entry=dict(source=i,target=i+1,route=key,accepted=v['success'],method=v['chosen_method'],
                       recovery=v['recovery']['accepted'],vo_sha256=v['digest'],vo_equal=v['vo_match'],
                       old_equal=v.get('historical_match'),keypoints_equal=row['kp_equal'],
                       frontend_s=sum(row['shared'].values()),route_s=v['seconds'],
                       high_water_mib=v['high_water_kib']/1024,stop=v.get('stop'))
            if a:
                g=a['graph']
                stats=m['association_counts']
                entry.update(export=v['tracks'],transfer=len(a['transferred']),born=len(a['born']),
                             capacity=stats['seed_rejections'].get('capacity',0),retired=len(a['retired']),
                             reserved=len(stats.get('expiring_ids',[])),active=len(a['active']),
                             total=v['persistent'],tracked=m['tracked_landmarks'],key=m['keyframe_id'],
                             window=v['window'],ba=ba['status'],coverage=m['keyframe_decision']['coverage'],
                             pixels=m['keyframe_decision']['image_displacement_px'],violations=a['violations'])
                if g:
                    entry.update(shared=len(g['pre']['shared']),final_shared=len(g['post']['shared']),
                                 connected=g['post']['connected'],anchor=g['post']['anchor'],gauge=g['gauge'],
                                 iterations=ba.get('iterations'),stereo=ba.get('stereo_observations'),
                                 before=ba.get('rms_before_px'),after=ba.get('rms_after_px'))
            records.append(entry)
    return records


def evaluate(paths,gt,samples,out,label):
    metrics={}
    edges=[]
    stored={}
    residuals={k:[] for k in paths}
    for key,path in paths.items():
        metrics[key],pos,angle,errors=score(path,gt)
        for i,e in enumerate(errors):
            edges.append(dict(route=key,target=i+1,rpe_mm=1000*e[0],rpe_deg=e[1],
                              position_m=pos[i+1],orientation_deg=angle[i+1]))
    for i,(x,y,total,K) in enumerate(samples):
        common=np.ones(len(x),bool)
        err={}
        for k,path in paths.items():
            T=np.linalg.inv(path[i+1])@path[i]
            q=(x@T[:3,:3].T+T[:3,3])@K.T
            common &= np.isfinite(q).all(1)&(q[:,2]>0)
            err[k]=np.linalg.norm(q[:,:2]/q[:,2,None]-y,axis=1)
        stored[str(i)]=np.c_[x,y,common,*err.values()]
        for k in paths:
            residuals[k].extend(err[k][common])
    for k,a in residuals.items():
        if a:
            metrics[k].update(held_n=len(a),median=np.median(a),p90=np.percentile(a,90),
                              rms=np.sqrt(np.mean(np.square(a))))
    table(out/(label+'_edges.csv'),edges)
    np.savez_compressed(out/(label+'_held.npz'),**stored)
    np.savez_compressed(out/(label+'_poses.npz'),**paths,reference=gt[:len(samples)+1])
    return dict(routes=metrics,gt_m=score(gt[:len(samples)+1],gt)[0]['path_m'],
                corners=sum(s[2] for s in samples),held=sum(len(s[0]) for s in samples))


def gate(metrics):
    base=metrics['A']
    ratios={k:{f:metrics[k][f]/base[f] for f in
             ['rpe_mm','rpe_deg','ate_m','end_m','end_deg','median','p90','rms']}
            for k in ('B1_online','B1_retro')}
    return dict(ratios=ratios,benefit=bool(min(ratios['B1_retro'][f] for f in ['ate_m','median'])<=.95),
                preservation=all(v<=1.05 for r in ratios.values() for v in r.values()))


def main(run,out):
    seal=json.loads((run/'seal.json').read_text())
    assert len(seal)==41 and all(sha(run/k)==h for k,h in seal.items())
    cfg=json.loads((run/'config.json').read_text())
    assert all(sha(Path(k))==h for k,h in cfg['inputs'].items())
    ref=root/'data_odometry_poses/dataset/poses/04.txt'
    assert sha(ref)=='4e1e0a630543706d76904b45f6ee2dbfa8b03b6e4319d6fc268ef302062806e1'
    gt=poses(ref,271)[:41]
    gt=np.linalg.inv(gt[0])@gt
    d=KittiDataset(root,'04')
    files=sorted(run.glob('edge*.npz'))
    rows=[]
    for i,file in enumerate(files):
        with np.load(file) as z:
            r=json.loads(z['record'].tobytes())
        for k in ('A','B0','B1'):
            v=r[k]
            assert [v['source_frame_id'],v['target_frame_id']]==[i,i+1]
            assert [v['source_timestamp_ns'],v['target_timestamp_ns']]==d.times[i:i+2]
            assert hashlib.sha256(np.array(v['transformation_matrix'],dtype='<f8').tobytes()).hexdigest()==v['digest']
        rows.append(r)
    out.mkdir()
    records=inventory(rows)
    table(out/'inventory.csv',records)
    ends={k:prefix(rows,k) for k in ('B0','B1')}
    n=ends['B1']
    cv.setNumThreads(1)
    samples=[]
    for i,(_,_,images) in enumerate(d.pairs(range(n+1))):
        with np.load(files[i]) as z:
            K=d.P[0][:,:3]
            samples.append((*held(images,z,K,d.contract['baseline_m']),K))
    summary=dict(ends=ends,seal=sha(run/'seal.json'),gt=sha(ref),wall=rows[-1]['wall_s'],
                 peak=max(r['high_water_mib'] for r in records),
                 historical=all(r['old_equal'] is not False for r in records),
                 exact=all(r['vo_equal'] and r['keypoints_equal'] for r in records))
    for label,length,keys in [('common',min(ends.values()),('B0','B1')),('available',n,('B1',))]:
        if length:
            result=evaluate(trajectory(rows,length,keys),gt,samples[:length],out,label)
            if result['held'] and 'median' in result['routes']['A']:
                result['gate']=gate(result['routes'])
            summary[label]=result
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
