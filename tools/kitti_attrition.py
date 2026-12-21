"""Accounting on sealed observations only. No VO, pose reference or optimization."""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import json
import sys
import numpy as np
from scipy.spatial import cKDTree
from visual_slam.local_mapping import StereoRig, LocalMap, Landmark, _consistent
from tools.kitti_dataset import sha


def read(run):
    seal=json.loads((run/'seal.json').read_text())
    assert len(seal)==11
    for i in range(11):
        p=run/f'edge{i:02}.npz'
        assert sha(p)==seal[p.name]
        with np.load(p) as z:
            r=json.loads(z['record'].tobytes())
            assert all(r['checks'].values())
            yield r,{k:z[k] for k in z.files if k!='record'}


def write(out,name,rows):
    with (out/(name+'.csv')).open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def close(uv,pixels):
    return np.all(np.linalg.norm(np.asarray(pixels).reshape(-1,2,2)-uv,axis=2)<2,axis=1)


def points(state):
    return {j:np.array(x) for j,x,s,_,_ in state['landmarks'] if s=='active'}


def associate(rig,pose,xyz,prior,tracks):
    """Mirror the ordered map transfer loop. Includes failed and skipped rows."""
    accepted=[]
    ids=list(prior)
    uv=list(prior.values())
    live={}
    events=[]
    for h,t in enumerate(tracks):
        candidates=[ids[j] for j in np.flatnonzero(close(t['source_pixels'],uv))]
        if close(t['target_pixels'],accepted).any():
            status='duplicate_target_pixels'
        elif not candidates:
            status='no_prior'
        elif len(candidates)>1:
            status='ambiguous'
        elif candidates[0] in live:
            status='duplicate_landmark_identity'
        elif not _consistent(rig,3.,pose,xyz[candidates[0]],np.array(t['target_pixels'])):
            status='geometry_rejected'
        else:
            status='transfer'
            live[candidates[0]]=t
            accepted.append(t['target_pixels'])
        events.append(dict(row=h,src=t['source_feature'],dst=t['target_feature'],
                           candidates=candidates,status=status))
    return live,events


def connectivity(state):
    keys=state['window']
    obs={k:set(ids) for k,_,_,ids in state['keys'] if k in keys}
    return {k:len(obs[k]&obs[keys[-1]]) for k in keys[:-1]},len(obs[keys[-1]] &
        set().union(*(obs[k] for k in keys[:-1]))),sum(map(len,obs.values()))


def stages(r,z):
    # Furthest reached stage per source feature, independent of landmark IDs.
    old,new=[dict(zip(z[f'valid{i}'][:,0],z[f'xyz{i}'])) for i in (0,1)]
    initial={a for a,b,d in r['initial']}
    raw={a for a,b,d in r['raw'][1]}
    stereo=set(z['stereo1'][:,0])
    target={a:(j,b,d) for j,(a,b,d) in enumerate(r['temporal'])}
    assert len(target)==len(r['temporal'])
    pnp=set(r['pnp_ids'])
    valid={r['pnp_ids'][i] for i in r['inliers']}
    exported={t['source_feature'] for t in r['tracks']}
    stages={}
    for a,x in old.items():
        if a not in initial: reason='no_initial_temporal'
        elif a not in target: reason='temporal_filter'
        else:
            j,b,d=target[a]
            if b not in raw: reason='no_right_match'
            elif b not in stereo: reason='epipolar'
            elif b not in new: reason='triangulation'
            elif np.linalg.norm(x-new[b])>=2000: reason='spatial_2m'
            elif d>=300: reason='descriptor'
            elif j not in pnp: reason='rigid'
            elif j not in valid: reason='pnp'
            elif a not in exported: reason='export'
            else: reason='mapped_input'
        stages[int(a)]=reason
    return stages


def view(rig,pose,point,shape,tree,uv):
    try:
        p=rig.project(pose,point)
    except ValueError:
        return False,0
    inside=bool(np.all((p>=0)&(p<shape[::-1])))
    hits=tree.query_ball_point(p[0],3)
    return inside,int(np.sum(np.all(np.linalg.norm(uv[hits]-p,axis=2)<=3,axis=1)))


def audit(data,out,rig):
    events=[]; histories={}; timeline=[]; frames=[]; keys=[]; seedlog=[]; losses=[]
    prev=None
    order='no_initial_temporal temporal_filter no_right_match epipolar triangulation spatial_2m descriptor rigid pnp export mapped_input'.split()
    for i,(r,z) in enumerate(data):
        j=i+1
        B=r['B']; m=B['mapping']; after=r['after']
        if not i:
            prev=r['keys'][0]['state']
            prev['tracked']=r['keys'][0]['links']
        prior={lm:p for a,lm,p in prev['tracked']}
        xyz=points(prev)
        pose=np.array(prev['pose'])@B['transformation_matrix']
        live,rows=associate(rig,pose,xyz,prior,r['tracks'])
        actual={lm:(f,p) for f,lm,p in after['tracked']}
        assert set(live)==set(actual)&set(xyz), (i,len(live),len(actual),list(set(live)^(set(actual)&set(xyz)))[:8])
        for lm,t in live.items():
            assert actual[lm]==(t['target_feature'],t['target_pixels'])
        counts=Counter(e['status'] for e in rows)
        stats=m['association_counts']
        for field in ['ambiguous','geometry_rejected','duplicate_landmark_identity','duplicate_target_pixels']:
            assert counts[field]==stats[field]
        assert len(live)==B['associations'] and len(actual)==m['tracked_landmarks']
        events.extend(dict(frame=j,**e) for e in rows)
        stage=stages(r,z)
        left=z['valid0'][:,0]
        src=np.stack([z['kp0'][left],z['kp1'][z['valid0'][:,1]]],axis=1)
        uv=np.stack([z['kp2'][z['valid1'][:,0]],z['kp3'][z['valid1'][:,1]]],axis=1)
        tree=cKDTree(uv[:,0])
        vis={lm:view(rig,pose,p,r['shape'],tree,uv) for lm,p in xyz.items()}
        lost=Counter()
        for fid,lm,pix in prev['tracked']:
            ids=left[close(pix,src)].tolist()
            outcome=max((stage[a] for a in ids),key=order.index,default='no_source_stereo')
            attempts=[e for e in rows if lm in e['candidates']]
            if lm in live:
                outcome='transfer'
            else:
                if attempts:
                    outcome='geometry_rejected' if any(e['status']=='geometry_rejected' for e in attempts) else attempts[0]['status']
                lost[outcome]+=1
            losses.append(dict(frame=j,lm=lm,feature=fid,source_candidates=ids,
                feature_stages=[stage[a] for a in ids],attempt_rows=[e['row'] for e in attempts],
                result=outcome,inside=vis[lm][0],proximity_hits=vis[lm][1],
                used_source=live[lm]['source_feature'] if lm in live else None))
        assert len(live)+sum(lost.values())==len(prior)
        seedcounts=Counter()
        for image,a,b,lm,reason in r['seeds']:
            src_seed=image==0
            f=a if src_seed else b
            side=0 if src_seed else 1
            right=int(dict(z['valid'+str(side)])[f]) if lm is not None else None
            seedlog.append(dict(frame=image,source=a,target=b,lm=lm,rejection=reason))
            if image==j:seedcounts[reason or 'admit']+=1
            if lm is not None:
                k=next(key['id'] for key in r['keys'] if key['image']==image)
                tr=next(t for t in r['tracks'] if (t['source_feature'],t['target_feature'])==(a,b))
                prefix='source_' if src_seed else 'target_'
                histories[lm]=dict(lm=lm,birth=image,kf=k,left=f,right=right,
                    pixels=tr[prefix+'pixels'],optical_xyz=tr[prefix+'point'],observed=[image],retired=None)
        for lm in live:histories[lm]['observed'].append(j)
        active=points(after)
        retired=set(xyz)-set(active)
        for lm in retired:histories[lm]['retired']=j
        for lm,pos,state,refs,n in after['landmarks']:
            h=histories[lm]
            h.update(last=h['observed'][-1],state=state,refs=refs)
            assert n==len(h['observed'])
            in_window=set(refs)&set(after['window'])
            assert bool(in_window)==(state=='active')
            assert all(lm in after['keys'][k][3] for k in refs)
            timeline.append(dict(frame=j,lm=lm,state=state,before=lm in xyz,prior=lm in prior,
                inside=vis.get(lm,('',''))[0],candidate_hits=vis.get(lm,('',''))[1],
                observed=lm in actual,left=actual.get(lm,('',))[0],active_refs=sorted(in_window),
                multi_view=len(in_window)>1,retired_now=lm in retired))
        for k in r['keys']:
            state=k['state']
            overlaps,shared,total=connectivity(state)
            decision=m['keyframe_decision']
            reasons=['initial'] if k['image']==0 else [name for name,yes in [
                ('coverage',decision['coverage']<.6),('pixels',(decision['image_displacement_px'] or 0)>=20),
                ('rotation',decision['rotation_deg']>=3),('gap',j-keys[-1]['frame']>=5)] if yes]
            assert reasons
            keys.append(dict(frame=k['image'],key=k['id'],window=state['window'],reason=reasons,
                shared_by_key=overlaps,shared=shared,window_observations=total,
                active=len(points(state)),ba=m['ba']['status'] if k['id'] else 'anchor'))
        frames.append(dict(frame=j,recovery=B['recovery']['accepted'],target_stereo=len(uv),
            pnp=len(r['pnp_ids']),inliers=len(r['inliers']),export=len(rows),prior=len(prior),
            candidates=sum(bool(e['candidates']) for e in rows),
            attempts=len(rows)-counts['duplicate_target_pixels']-counts['no_prior'],
            **{k:counts[k] for k in ['duplicate_target_pixels','no_prior','ambiguous','geometry_rejected',
                                     'duplicate_landmark_identity','transfer']},
            lost=dict(lost),active_before=len(xyz),inside=sum(v[0] for v in vis.values()),
            hits=sum(v[1]>0 for v in vis.values()),seeds=sum(seedcounts.values()),
            seed_outcomes=dict(seedcounts),retired=len(retired),active_after=len(active),
            tracked=len(actual),coverage=m['keyframe_decision']['coverage'],
            pixels=m['keyframe_decision']['image_displacement_px'],key=m['keyframe_id'],
            shared=keys[-1]['shared'] if m['keyframe_id'] is not None else None))
        prev=after
    out.mkdir()
    for name,rows in [('frames',frames),('graph',keys),('landmarks',list(histories.values())),
                      ('lifecycle',timeline),('association_rows',events),('prior',losses),('seeds',seedlog)]:
        write(out,name,rows)


def main(src,run,out):
    cfg=json.loads((src/'config.json').read_text())['calibration']
    E=np.eye(4);E[0,3]=cfg['baseline_m']
    rig=StereoRig(np.array(cfg['P_left'])[:,:3],np.array(cfg['P_right'])[:,:3],E)
    data=list(read(run))
    audit(data,out,rig)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
