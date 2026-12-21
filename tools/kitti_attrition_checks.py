"""Validate denominators and saved observation links without fitting poses."""
from collections import Counter
import csv
import json
from pathlib import Path
import sys
import numpy as np
from scipy.spatial import cKDTree
from tools.kitti_attrition import read, points, view, write, StereoRig


def main(src,run,audit,out):
    cfg=json.loads((src/'config.json').read_text())['calibration']
    E=np.eye(4);E[0,3]=cfg['baseline_m']
    rig=StereoRig(np.array(cfg['P_left'])[:,:3],np.array(cfg['P_right'])[:,:3],E)
    with (audit/'frames.csv').open() as f:
        frame=list(csv.DictReader(f))
    checks=[]; observed=[];seen=set()
    for i,(r,z) in enumerate(read(run)):
        j=i+1
        state=r['after']
        b=r['B']
        old=frame[i]
        stats=b['mapping']['association_counts']
        before=sum(int(old[k]) for k in ('duplicate_target_pixels','no_prior','attempts'))
        assert before==len(r['tracks'])==b['tracks']
        assert stats['invalid_tracks']==stats['conflicting_identity_tracks']==0
        assert int(old['attempts'])==sum(int(old[k]) for k in
               ('transfer','geometry_rejected','ambiguous','duplicate_landmark_identity'))
        assert len(r['inliers'])>=before and len(r['temporal'])>=len(r['pnp_ids'])
        if not i:
            anchor=r['keys'][0]
            assert len(r['tracks'])==stats['duplicate_source_pixels']+sum(s[0]==0 for s in r['seeds'])
            for f,lm,pix in anchor['links']:
                observed.append(dict(frame=0,lm=lm,kf=0,left=f,right=int(dict(z['valid0'])[f]),pixels=pix))
                seen.add(lm)
        ids={lm for _,lm,_ in state['tracked']}
        assert len(ids)==len(state['tracked'])
        assert len(ids&seen)==b['associations']
        assert len(ids-seen)==sum(s[0]==j and s[3] is not None for s in r['seeds'])
        seen=ids
        right=dict(z['valid1'])
        for f,lm,pix in state['tracked']:
            assert np.array_equal(pix,[z['kp2'][f],z['kp3'][right[f]]])
            observed.append(dict(frame=j,lm=lm,kf=b['mapping']['keyframe_id'],
                                 left=f,right=int(right[f]),pixels=pix))
        valid=z['valid1']
        uv=np.stack([z['kp2'][valid[:,0]],z['kp3'][valid[:,1]]],axis=1)
        tree=cKDTree(uv[:,0])
        hits=[view(rig,state['pose'],p,r['shape'],tree,uv) for p in points(state).values()]
        k=b['mapping']['keyframe_id']
        eligible=sum(s[0]==j for s in r['seeds'])
        dup=stats['duplicate_seed_pixels']
        bypass=before-eligible-dup if k is not None else 0
        assert bypass>=0
        assert Counter(s[4] for s in r['seeds'] if s[4])==stats['seed_rejections']
        assert int(old['active_before'])-int(old['retired'])+len([s for s in r['seeds']
            if s[0]==j and s[3] is not None])==len(points(state))
        assert all(any(jj==lm and key in refs for jj,_,_,refs,_ in state['landmarks'])
                   for key,_,_,ids in state['keys'] for lm in ids)
        checks.append(dict(frame=j,temporal=len(r['temporal']),initial=len(r['initial']),
            seed_skip_tracked_or_rejected=bypass,seed_duplicate=dup,seed_calls=eligible,
            no_promotion=before if k is None else 0,
            inside_after=sum(x for x,y in hits),near_after=sum(x and y>0 for x,y in hits),
            tracked=len(state['tracked']),window=state['window'],
            retired=[lm for lm,_,s,refs,_ in state['landmarks'] if s=='retired' and
                     max(refs)==state['window'][0]-1 and k is not None]))
    out.mkdir()
    write(out,'observations',observed)
    write(out,'ledger',checks)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
