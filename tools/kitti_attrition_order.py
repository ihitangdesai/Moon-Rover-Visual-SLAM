"""Single frozen-pose accounting counterfactual. No BA, tracking or reference input."""
from collections import Counter
import ast
import csv
import json
from pathlib import Path
import sys
import numpy as np

from tools.kitti_attrition import (StereoRig, LocalMap, Landmark, _consistent, associate,
                                    points, read, write)


def export_detail(r,z,rig):
    """Explain the first failed identity/stereo condition for each recovery inlier."""
    counts=[[Counter(column) for column in z['valid'+str(k)].T] for k in (0,1)]
    maps=[{a:(b,x/1000) for (a,b),x in zip(z[f'valid{k}'],z[f'xyz{k}'])} for k in (0,1)]
    rows=[r['temporal'][r['pnp_ids'][i]][:2] for i in r['inliers']]
    ca,cb=map(Counter,zip(*rows))
    reported={(t['source_feature'],t['target_feature']) for t in r['tracks']}
    outcome={}
    for a,b in rows:
        reason='pass'
        if ca[a]>1 or cb[b]>1:
            reason='temporal_identity_conflict'
        else:
            for k,i in enumerate((a,b)):
                right,x=maps[k][i]
                if counts[k][0][i]>1 or counts[k][1][right]>1:
                    reason=['source','target'][k]+'_stereo_identity_conflict'
                    break
                pix=np.array([z['kp'+str(2*k)][i],z['kp'+str(2*k+1)][right]])
                if not _consistent(rig,3.,np.eye(4),x,pix):
                    reason=['source','target'][k]+'_stereo_projection'
                    break
        assert ((a,b) in reported)==(reason=='pass')
        outcome[a]=(b,reason)
    return outcome


def released_slots(data,rig):
    r=data[8][0]
    state=r['keys'][0]['state']
    assert state['window']==[1,2,3,4,5]
    sim=LocalMap(rig,0)
    sim.landmarks={j:Landmark(j,p) for j,p in points(state).items()}
    sim._next_landmark=200
    prior={j:p for _,j,p in r['after']['tracked']}
    pixels=list(prior.values())
    candidates=[]
    by_ids={(t['source_feature'],t['target_feature']):t for t in r['tracks']}
    pose=np.array(state['pose'])
    final=np.array(r['after']['pose'])
    xyz=points(r['after'])
    admitted=[]
    for frame,a,b,_,reason in r['seeds']:
        if reason!='capacity':continue
        t=by_ids[a,b]
        p=np.array(t['target_pixels'])
        lm=None
        if sim._duplicate(p,pixels):
            why='duplicate_pixels'
        else:
            before=sim._seed_rejections.copy()
            lm=sim._seed(np.array(t['target_point']),p,pose)
            why=next((k for k,v in sim._seed_rejections.items() if v!=before.get(k)),'admitted')
        if lm is not None:
            admitted.append(lm)
            prior[lm]=p
            pixels.append(p)
            xyz[lm]=(final@np.r_[t['target_point'],1])[:3]
        candidates.append(dict(source=a,target=b,sim_id=lm,decision=why))
    assert len(sim.landmarks)<=200
    surviving={}
    for j in (10,11):
        row=data[j-1][0]
        pose=final@row['B']['transformation_matrix']
        live,events=associate(rig,pose,xyz,prior,row['tracks'])
        original={lm for a,lm,p in row['after']['tracked'] if lm<200}
        surviving[j]=dict(original=sorted(original),retained=sorted(set(live)&original),
            extra=sorted(set(live)&set(admitted)),total=len(live))
        for c in candidates:
            if c['sim_id'] in live:
                track=live[c['sim_id']]
                c[f'edge_to_{j}']=[track['source_feature'],track['target_feature']]
        prior={lm:t['target_pixels'] for lm,t in live.items()}
        final=np.array(row['after']['pose'])
    # Check the same rank and six-link criterion at every anchor expansion.
    old=data[10][0]['keys'][0]['state']
    sets={k:set(ids) for k,_,_,ids in old['keys'] if k in old['window']}
    sets[5].update(admitted)
    sets[6]=set(live)
    visible=sets[2].copy()
    supports=[]
    for k in [3,4,5,6]:
        common=sets[k]&visible
        cloud=np.array([xyz[j] for j in sorted(common)])
        singular=np.linalg.svd(cloud-cloud.mean(axis=0),compute_uv=False)
        supported=len(common)>=6 and singular[1]>1e-6*max(singular[0],1e-12)
        supports.append(dict(key=k,shared=len(common),singular=singular.tolist(),supported=bool(supported)))
        if supported:visible.update(sets[k])
    return candidates,dict(counts=Counter(c['decision'] for c in candidates),
                           surviving=surviving,rank=supports)


def main(src,run,audit,out):
    cfg=json.loads((src/'config.json').read_text())['calibration']
    E=np.eye(4);E[0,3]=cfg['baseline_m']
    rig=StereoRig(np.array(cfg['P_left'])[:,:3],np.array(cfg['P_right'])[:,:3],E)
    data=list(read(run))
    details=[];lost=[]
    with (audit/'prior.csv').open() as f:
        prior=list(csv.DictReader(f))
    for j,(r,z) in enumerate(data,1):
        if not r['B']['recovery']['accepted']:continue
        causes=export_detail(r,z,rig)
        details.extend(dict(frame=j,left=a,target=b,outcome=reason) for a,(b,reason) in causes.items())
        for row in prior:
            if int(row['frame'])==j and row['result']=='export':
                lost.append(dict(frame=j,lm=row['lm'],reasons={a:causes[a] for a in
                    ast.literal_eval(row['source_candidates']) if a in causes}))
    candidates,result=released_slots(data,rig)
    out.mkdir()
    write(out,'simulated_seeds',candidates)
    write(out,'recovery',details)
    write(out,'export_losses',lost)
    (out/'support.json').write_text(json.dumps(result,indent=2))
    print(result)
    print(lost)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
