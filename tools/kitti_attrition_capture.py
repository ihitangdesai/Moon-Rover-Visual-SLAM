"""Single 04 prefix replay. Read-only taps on the same WSL runner, no pose labels."""
import json
import sys
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tools.kitti_wsl_ba import (root, KittiDataset, ImprovedVisualSLAM, measurements, step,
                               StereoMappingPipeline, LocalBundleAdjuster, atomic, seed, sha)
from visual_slam.local_mapping import LocalMap


def snapshot(m):
    return dict(window=list(m.window), pose=m.current_pose.copy(),
                landmarks=[[j,l.position.copy(),l.state,list(l.observations),l.tracked_frames]
                           for j,l in m.landmarks.items()],
                keys=[[k,f.image_id,f.pose.copy(),[j for j,o in f.observations.items() if o.active]]
                      for k,f in m.keyframes.items()],
                tracked=[[int(i),int(j),p.copy()] for i,(j,p) in m.previous_tracks.items()])


def pairs(ms):
    return [[m.queryIdx,m.trainIdx,m.distance] for m in ms]


def canonical(data):
    return json.loads(json.dumps(data,default=lambda x:x.tolist()))


def stable(obj):
    if isinstance(obj,dict):
        return {k:stable(v) for k,v in obj.items() if k!='seconds'}
    if isinstance(obj,list):
        return [stable(v) for v in obj]
    return obj


def capture(src,out):
    seal=json.loads((src/'seal.json').read_text())
    assert sha(src/'seal.json')=='d6f862e1e8c6819e9de50630b8f6de49cb6e8f6dfd68d8133dda596ce65b3eb3'
    cfg=json.loads((src/'config.json').read_text())
    assert sha(src/'config.json')==seal['config.json']
    assert all(sha(Path(k))==v for k,v in cfg['sources'].items())
    seed()
    d=KittiDataset(root,'04')
    assert d.times[:12]==cfg['times'][:12] and d.contract==cfg['calibration']
    for i in range(12):
        for p in (d.frame(i).left,d.frame(i).right):
            assert sha(p)==cfg['inputs'][str(p)]
    out.mkdir()
    def make():
        return ImprovedVisualSLAM(d.left_camera,d.right_camera,output_dir=out/'vo',
                                  triangulation_backend='manual',pnp_recovery=True)
    front,a,b=make(),make(),make()
    pipe=StereoMappingPipeline(b,backend=LocalBundleAdjuster())
    assert asdict(pipe.config)==cfg['config'] and vars(pipe.backend)==cfg['backend']
    initial=front.temporal_matcher._initial_temporal_matching
    raw=front.asift.match_features
    def observe_initial(*args):
        ms=initial(*args)
        log['initial']=pairs(ms)
        return ms
    def observe_stereo(*args):
        ms=raw(*args)
        log['raw'].append(pairs(ms))
        return ms
    front.temporal_matcher._initial_temporal_matching=observe_initial
    front.asift.match_features=observe_stereo
    pnp=b.estimate_pose_change_pnp
    def observe_pnp(x,info,*args,**kwargs):
        result=pnp(x,info,*args,**kwargs)
        log['pnp_ids']=[c['match_idx'] for c in info]
        log['inliers']=result[2]['inlier_indices']
        return result
    b.estimate_pose_change_pnp=observe_pnp
    process=b.process_frame_pair
    def observe_vo(*args,**kw):
        r=process(*args,**kw)
        log['tracks']=[asdict(t) for t in r.get('mapping_tracks',[])]
        return r
    b.process_frame_pair=observe_vo
    old_seed=LocalMap._seed
    add=LocalMap._add_keyframe
    def observe_seed(m,point,pixels,pose):
        before=m._seed_rejections.copy()
        lm=old_seed(m,point,pixels,pose)
        reason=next((k for k,v in m._seed_rejections.items() if v!=before.get(k)),None)
        t=sys._getframe(1).f_locals['t']
        log['seeds'].append([m._pending_image_id,t.source_feature,t.target_feature,lm,reason])
        return lm
    def observe_key(m,image_id,timestamp,tracked):
        k=add(m,image_id,timestamp,tracked)
        log['keys'].append(dict(image=image_id,id=k,links=[[int(i),int(j),p] for i,(j,p) in tracked.items()],
                                state=snapshot(m)))
        return k
    prev=None
    for s,t,imgs in d.pairs(range(12)):
        i=s.image_id
        f=src/f'edge{i:02}.npz'
        assert sha(f)==seal[f.name]
        log=dict(raw=[],seeds=[],keys=[],shape=imgs[0].shape)
        inputs,_=measurements(front,imgs,prev)
        feats,stereo,tri,temporal=inputs
        prev=feats[2:]
        arrays={'kp'+str(j):np.array([k.pt for k in ks]) for j,(ks,_) in enumerate(feats)}
        for j,(xyz,indices) in enumerate(tri):
            arrays['xyz'+str(j)]=np.array(xyz)
            arrays['valid'+str(j)]=np.array(indices)
            arrays['stereo'+str(j)]=np.array(stereo[j])
        frame=dict(frame_t_number=i,frame_t1_number=i+1,frame_t_timestamp_ns=s.timestamp_ns,
                   frame_t1_timestamp_ns=t.timestamp_ns)
        A=step(a,inputs,imgs,frame)
        with patch.object(LocalMap,'_seed',observe_seed),patch.object(LocalMap,'_add_keyframe',observe_key):
            B=step(b,inputs,imgs,frame,pipe)
        log.update(A=A,B=B,temporal=pairs(temporal),after=snapshot(pipe.current))
        with np.load(f) as z:
            old=json.loads(z['record'].tobytes())
            checks={k:np.array_equal(arrays[k],z[k]) for k in z.files if k!='record'}
        for k,row in [('A',A),('B',B)]:
            checks[k]=stable(canonical(row))==stable(old[k])
        log['checks']=checks
        atomic(out/f.name,canonical(log),arrays)
        print('AUDIT',i,checks,flush=True)
        if not all(checks.values()):
            raise ValueError('Non-identical capture')
    atomic(out/'seal.json',{p.name:sha(p) for p in out.glob('*.npz')})


if __name__=='__main__':
    capture(*map(Path,sys.argv[1:]))
