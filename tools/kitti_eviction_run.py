"""One live chronological pass with three independent states. No reference poses."""
import hashlib
import json
import resource
import sys
import time
from dataclasses import asdict
from pathlib import Path
import numpy as np

from tools.kitti_attrition_capture import canonical, stable
from tools.kitti_wsl_ba import (KittiDataset, ImprovedVisualSLAM, StereoMappingPipeline,
    LocalBundleAdjuster, verify, step, measurements, seed, root, atomic, sha)
from visual_slam.local_mapping import MapConfig


def active(m):
    return {i for i,p in m.landmarks.items() if p.state=='active'} if m else set()


def graph(m):
    keys=list(m.window)
    obs={k:{j for j,o in m.keyframes[k].observations.items() if o.active} for k in keys}
    older=set().union(*(obs[k] for k in keys[:-1]))
    shared=obs[keys[-1]] & older
    reached={keys[0]}
    seen=obs[keys[0]].copy()
    for _ in keys:
        for k in keys:
            common=obs[k]&seen
            if k in reached or len(common)<m.config.min_shared:
                continue
            x=np.array([m.landmarks[j].position for j in sorted(common)])
            s=np.linalg.svd(x-x.mean(0),compute_uv=False)
            if s[1]>1e-6*max(s[0],1e-12):
                reached.add(k)
                seen.update(obs[k])
    return dict(anchor=keys[0],connected=len(reached)==len(keys),shared=sorted(shared),
                obs={str(k):sorted(ids) for k,ids in obs.items()})


class AuditBA(LocalBundleAdjuster):
    def optimize(self,m):
        pre=graph(m)
        anchor=m.keyframes[pre['anchor']]
        before=anchor.pose.copy()
        result=super().optimize(m)
        self.audit=dict(pre=pre,post=graph(m),gauge=float(abs(before-anchor.pose).max()))
        return result


def inspect_map(pipe,row,before,count):
    m=pipe.current
    now=active(m)
    born=set(range(count,len(m.landmarks)))
    mapped=row['mapping']
    ba=mapped['ba']
    attempt=ba['status']!='not_requested'
    audit=pipe.backend.audit if attempt else None
    used={j for j,p in m.previous_tracks.values()}
    tracks=[(int(f),int(j),p) for f,(j,p) in m.previous_tracks.items()]
    references={j for k in m.window for j,o in m.keyframes[k].observations.items() if o.active}
    violations=[]
    if len(now)>200 or references!=now or len(m.window)>5:
        violations.append('capacity or references')
    if not used<=now or len(used)!=len(tracks):
        violations.append('invalid track IDs')
    if audit and ba.get('committed') and (audit['gauge']>1e-8 or
            not audit['post']['connected'] or len(audit['post']['shared'])<6):
        violations.append('graph or gauge')
    return dict(before=sorted(before),active=sorted(now),retired=sorted((before|born)-now),
                born=sorted(born),transferred=sorted(used-born),tracks=tracks,
                graph=audit,violations=violations)


def main(old,out):
    start=time.perf_counter()
    assert sha(old/'seal.json')=='d6f862e1e8c6819e9de50630b8f6de49cb6e8f6dfd68d8133dda596ce65b3eb3'
    archived=json.loads((old/'seal.json').read_text())
    assert all(sha(old/k)==v for k,v in archived.items())
    seed()
    d=KittiDataset(root,'04')
    inputs=verify(d)
    out.mkdir()
    def make():
        return ImprovedVisualSLAM(d.left_camera,d.right_camera,output_dir=out/'vo',
                                  triangulation_backend='manual',pnp_recovery=True)
    front=make()
    vo={k:make() for k in ['A','B0','B1']}
    pipes={k:StereoMappingPipeline(vo[k],MapConfig(eviction_aware_seeding=k=='B1'),AuditBA())
           for k in ('B0','B1')}
    atomic(out/'config.json',dict(inputs=inputs,times=d.times[:41],calibration=d.contract,seed=42,threads=1,
           recovery=True,configs={k:asdict(v.config) for k,v in pipes.items()},ba=vars(pipes['B1'].backend),
           sources={str(p):sha(p) for p in [*Path('visual_slam').rglob('*.py'),Path(__file__),
                  Path('tools/kitti_wsl_ba.py'),Path('tools/kitti_paired.py'),Path('KITTI_EVICTION_PLAN.md')]}))
    prev=None
    for s,t,imgs in d.pairs(range(41)):
        i=s.image_id
        frame=dict(frame_t_number=i,frame_t1_number=i+1,frame_t_timestamp_ns=s.timestamp_ns,
                   frame_t1_timestamp_ns=t.timestamp_ns)
        data,times=measurements(front,imgs,prev)
        prev=data[0][2:]
        kp={'kp'+str(j):np.array([k.pt for k in ks]) for j,(ks,_) in enumerate(data[0])}
        name=f'edge{i:02}.npz'
        with np.load(old/name) as z:
            oldrow=json.loads(z['record'].tobytes())
            record=dict(shared=times,kp_equal=all(np.array_equal(a,z[k]) for k,a in kp.items()))
        for key,v in vo.items():
            pipe=pipes.get(key)
            before=active(pipe.current) if pipe else set()
            count=len(pipe.current.landmarks) if pipe and pipe.current else 0
            row=step(v,data,imgs,frame,pipe)
            record[key]=row
            if key in ('A','B0'):
                row['historical_match']=stable(canonical(row))==stable(oldrow['A' if key=='A' else 'B'])
            row['vo_match']=all(np.array_equal(row[k],record['A'][k]) for k in
                                ['success','current_pose','transformation_matrix','chosen_method','recovery'])
            row['digest']=hashlib.sha256(np.asarray(row['transformation_matrix'],dtype='<f8').tobytes()).hexdigest()
            row['high_water_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            if pipe:
                if row['success']:
                    row['audit']=audit=inspect_map(pipe,row,before,count)
                    ba=row['mapping']['ba']
                    if audit['violations'] or row['mapping_error'] or not pipe.current.window or (
                            ba['status']!='not_requested' and not ba.get('committed')):
                        row['stop']=audit['violations'] or row['mapping_error'] or ba['status']
                else:
                    row['stop']='tracking loss'
                if 'stop' in row:
                    del pipes[key]
                    v.export_mapping_data=False
        record['wall_s']=time.perf_counter()-start
        atomic(out/name,canonical(record),kp)
        print('RESULT',t.image_id,[(k,record[k].get('associations'),
              record[k].get('mapping',{}).get('ba',{}).get('status')) for k in ('B0','B1')],flush=True)
        if record['B1']['high_water_kib']>=2**21 or sum(p.stat().st_size for p in out.rglob('*'))>=2**30:
            raise RuntimeError('Budget exceeded')
    atomic(out/'seal.json',{p.name:sha(p) for p in out.iterdir() if p.is_file()})


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
