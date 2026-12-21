"""Lifecycle and timing summaries from sealed records. No estimator calls."""
from pathlib import Path
import json
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tools.kitti_eviction_score import inventory, sha, table


def main(run,score,out):
    summary=json.loads((score/'summary.json').read_text())
    assert sha(run/'seal.json')==summary['seal']
    assert all(sha(run/k)==v for k,v in json.loads((run/'seal.json').read_text()).items())
    rows=[]
    for file in sorted(run.glob('edge*.npz')):
        with np.load(file) as f:
            rows.append(json.loads(f['record'].tobytes()))
    records=inventory(rows)
    cohorts=[]
    timing=[]
    out.mkdir()
    fig,axes=plt.subplots(3,1,figsize=(10,9),layout='constrained')
    for key,color in [('B0','#bc4e12'),('B1','#075985')]:
        n=summary['ends'][key]
        observed=[r for r in records if r['route']==key and 'ba' in r]
        attempts=[r for r in observed if r['ba']!='not_requested']
        valid=[r for r in attempts if r['ba']=='success']
        print(key,'successful prefix',n,'attempts',len(attempts),'commits',len(valid))
        print('schedule',[(r['target'],r['shared'],r['final_shared']) for r in attempts])
        print('pre/post pooled RMS (repeat window observations)',
              [np.sqrt(np.average([r[k]**2 for r in valid],weights=[r['stereo'] for r in valid])) for k in ('before','after')])
        print('iters',min(r['iterations'] for r in valid),max(r['iterations'] for r in valid),
              'max gauge',max(r['gauge'] for r in attempts))
        print('seeds',sum(r['born'] for r in observed),'retire',sum(r['retired'] for r in observed),
              'capacity',sum(r['capacity'] for r in observed))
        print('max active',max(r['active'] for r in observed),'stops',[r['stop'] for r in observed if r['stop']])
        axes[0].plot([r['target'] for r in observed],[r['transfer'] for r in observed],
                     label=key,color=color,lw=1.7)
        axes[0].scatter([r['target'] for r in attempts],[r['final_shared'] for r in attempts],
                        color=color,s=20)
        all_ids=set()
        for i,r in enumerate(rows):
            v=r[key]
            if 'audit' not in v:continue
            a=v['audit']
            born=set(a['born'])
            assert not born&all_ids
            all_ids.update(born)
            assert (set(a['before'])|born)-set(a['retired'])==set(a['active'])
            assert set(a['transferred'])<=set(a['before'])
            assert len(a['active'])<=200 and not a['violations']
            if not born:continue
            seen=set()
            shared=set()
            for j,later in enumerate(rows[i+1:n],i+2):
                b=later[key]['audit']
                seen.update(born.intersection(b['transferred']))
                if b['graph']:
                    shared.update(born.intersection(b['graph']['post']['shared']))
                cohorts.append(dict(route=key,seed_call_edge=i+1,frame=j,born=len(born),
                                    transferred=len(born.intersection(b['transferred'])),
                                    ever_transferred=len(seen),ever_shared=len(shared)))
        print('frame 9 cohort',[(r['frame'],r['transferred']) for r in cohorts
               if r['route']==key and r['seed_call_edge']==9][:6])
    for n in sorted(set([*summary['ends'].values(),40])):
        for key in ('A','B0','B1'):
            if key!='A' and n>summary['ends'][key]:continue
            rr=[r for r in records if r['route']==key][:n]
            shared=sum(r['frontend_s'] for r in rr)
            extra=sum(r['route_s'] for r in rr)
            timing.append(dict(route=key,n=n,shared=shared,incremental=extra,total=shared+extra))
    print(timing)
    table(out/'time.csv',timing)
    table(out/'cohorts.csv',cohorts)
    axes[0].axhline(6,ls=':',color='black',label='BA minimum')
    axes[0].set_ylabel('Transferred IDs')
    axes[0].set_title('KITTI 04    |    Dots mark shared support at BA attempts')
    axes[0].legend()
    for k,c in [('A','#444444'),('B1_online','#059669'),('B1_retro','#075985')]:
        with np.load(score/'available_poses.npz') as paths:
            gt=paths['reference']
            poses=paths[k]
        axes[1].plot(np.linalg.norm(poses[:,:3,3]-gt[:,:3,3],axis=1),color=c,label=k)
        R=poses[:,:3,:3].transpose(0,2,1)@gt[:,:3,:3]
        theta=np.degrees(np.arccos(np.clip((np.trace(R,axis1=1,axis2=2)-1)/2,-1,1)))
        axes[2].plot(theta,color=c,label=k)
        ref=summary['available']['routes'][k]
        np.testing.assert_allclose(theta[-1],ref['end_deg'],atol=1e-7)
        def dt(X):
            return np.einsum('nij,ni->nj',X[:-1,:3,:3],np.diff(X[:,:3,3],axis=0))
        np.testing.assert_allclose(1000*np.sqrt(np.mean(((dt(gt)-dt(poses))**2).sum(1))),ref['rpe_mm'])
    axes[1].set_ylabel('Position error (m)')
    axes[1].legend()
    axes[2].set_ylabel('Orientation error (deg)')
    axes[2].set_xlabel('Frame')
    fig.savefig(out/'evidence.png',dpi=150)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
