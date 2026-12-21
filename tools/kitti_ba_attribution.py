"""Read-only geometry and error accounting on sealed states. No fitting."""
import csv
import json
import sys
from pathlib import Path
import numpy as np
from numpy.linalg import inv, norm
from scipy.spatial.transform import Rotation
from tools.kitti_ba_reconstruct import record
from tools.kitti_dataset import sha
from tools.kitti_wsl_score import score


def close(a,b):
    np.testing.assert_allclose(a,b,atol=1e-8,rtol=1e-8)


def vec(prefix,x):
    return dict(zip((prefix+c for c in 'xyz'),x))


def rot(T):
    return Rotation.from_matrix(T[:3,:3]).as_rotvec(degrees=True)


def rms(x):
    return np.sqrt(np.mean(np.square(x)))


def stats(x):
    return dict(n=len(x),median=np.median(x),p90=np.percentile(x,90),rmse=rms(x),
                over8=int(np.sum(np.asarray(x)>8)))


def decompose(a,b):
    """Change orientations first, then body translations. Also reverse the order."""
    ra,rb=(t[:-1,:3,:3] for t in (a,b))
    ta,tb=((inv(t[:-1])@t[1:])[:,:3,3,None] for t in (a,b))
    parts={}
    for name,x in zip(('R','T','T_first','R_last'),
                      ((rb-ra)@ta,rb@(tb-ta),ra@(tb-ta),(rb-ra)@tb)):
        parts[name]=np.vstack([np.zeros(3),x[:,:,0].cumsum(0)])
    parts['total']=b[:,:3,3]-a[:,:3,3]
    close(parts['R']+parts['T'],parts['total'])
    close(parts['R_last']+parts['T_first'],parts['total'])
    return parts


def propagated(a,pre,post,j):
    tail=(inv(a[j])@a[j:])[:,:3,3]
    return (post[:3,3]-pre[:3,3])+tail@(post[:3,:3]-pre[:3,:3]).T


def predict(t,u,h,K):
    d=inv(u)@t
    q=(h[:,:3]@d[:3,:3].T+d[:3,3])@K.T
    assert np.isfinite(q).all() and (q[:,2]>0).all()
    return norm(q[:,:2]/q[:,2:]-h[:,3:5],axis=1)


def project(T,p,P):
    x=inv(T)@np.r_[p,1.]
    q=P@x
    assert np.all(q[:,2]>0)
    return x[2],q[:,:2]/q[:,2:]


def train(s,j,P,gt,birth,rows):
    a,b=s['pre'],s['post']
    keys=a['keys']
    fs=s['factors']
    result=s['result']
    assert keys==b['keys'] and a['ids']==b['ids'] and result['excluded_observations']==0
    assert result['anchor_keyframe']==keys[0] and len(fs)==result['stereo_observations']
    close(a['poses'][0],b['poses'][0])
    members={l:set() for l in a['ids']}
    for k,l,_ in fs:
        members[l].add(k)
    seen={keys[0]}
    for _ in keys:
        for group in members.values():
            if seen & group:
                seen.update(group)
    assert seen==set(keys) and all(members.values())
    for k,f,t,u in zip(keys,a['frames'],a['poses'],b['poses']):
        t,u=np.array(t),np.array(u)
        delta=inv(t)@u
        ref=gt[f]
        rows['poses'].append(dict(update=j,key=k,frame=f,anchor=k==keys[0],
            pre=json.dumps(t.tolist()),post=json.dumps(u.tolist()),
            **vec('local_deg_',rot(delta)),**vec('local_m_',delta[:3,3]),
            **vec('world_m_',u[:3,3]-t[:3,3]),before_m=norm(t[:3,3]-ref[:3,3]),
            after_m=norm(u[:3,3]-ref[:3,3]),before_deg=norm(rot(inv(ref)@t)),
            after_deg=norm(rot(inv(ref)@u))))
    err=[[],[]]
    newest=[]
    ids={l:i for i,l in enumerate(a['ids'])}
    for k,l,pix in fs:
        pix=np.array(pix)
        f=a['frames'][keys.index(k)]
        r=dict(update=j,key=k,frame=f,lm=l,views=len(members[l]),u=pix[0,0],v=pix[0,1],
               ur=pix[1,0],vr=pix[1,1],dv=pix[0,1]-pix[1,1])
        for i,c in enumerate((a,b)):
            z,q=project(c['poses'][keys.index(k)],c['xyz'][ids[l]],P)
            e=q-pix
            m=norm(e,axis=1)
            err[i].extend(m)
            tag=('pre','post')[i]
            r.update(zip([tag+x for x in ('Z','Lu','Lv','Ru','Rv','L','R')],[z,*e.flatten(),*m]))
        birth.setdefault(l,(f,r['preL'],r['dv']))
        r.update(age=j-birth[l][0],birthL=birth[l][1],birthDV=birth[l][2])
        rows['factors'].append(r)
        if f==j and r['views']>1:
            newest.append(r)
    for x,y,l in zip(a['xyz'],b['xyz'],a['ids']):
        rows['points'].append(dict(update=j,lm=l,born=birth[l][0],views=len(members[l]),
            **vec('pre_',x),**vec('post_',y),**vec('world_delta_',np.subtract(y,x)),shift=norm(np.subtract(y,x))))
    for x,tag in zip(err,['before','after']):
        x=np.asarray(x)
        close(rms(x),result['rms_'+tag+'_px'])
        close(np.where(x<=1.345,x*x/2,1.345*(x-1.345/2)).sum(),result['objective_'+tag])
    assert len(newest)>=6
    vals=lambda k: np.array([r[k] for r in newest])
    return dict(key=keys[-1],anchor=keys[0],window=str(a['frames']),projection_factors=2*len(fs),
        support=len(newest),bins=len(set(zip(vals('u')//(1226/6),vals('v')//(370/4)))),
        depth=np.median(vals('preZ')),z90=np.percentile(vals('preZ'),90),age=np.median(vals('age')),
        vertical=np.median(vals('dv')),birth_left=np.median(vals('birthL')),
        left_before=np.median(vals('preL')),left_after=np.median(vals('postL')),
        **{k:v for k,v in result.items() if k!='seconds'})


def main(p,q,out):
    seal=json.loads((q/'seal.json').read_text())
    assert len(seal['files'])==31 and all(sha(q/k)==h for k,h in seal['files'].items())
    cal=json.loads((p/'run/config.json').read_text())['calibration']
    P=np.array([cal['P_left'],cal['P_right']])
    K=P[0,:,:3]
    z=np.load(p/'verified/available_poses.npz')
    a,b,c,g=[z[k] for k in ('A','B1_online','B1_retro','reference')]
    h=np.load(p/'verified/available_held.npz')
    rows={k:[] for k in ('poses','points','factors','updates','held','components','motion','revisions')}
    paths=dict(A=a,online=b,retro=c)
    summary={}
    errors=[]
    for n,(name,path) in enumerate(paths.items()):
        metrics,d,r,steps=score(path,g)
        e=[]
        for i in range(40):
            H=h[str(i)]
            assert (H[:,5]==1).all()
            res=predict(path[i],path[i+1],H,K)
            close(res,H[:,6+n])
            rows['held'].append(dict(route=name,target=i+1,positive=len(res),**stats(res)))
            rows['motion'].append(dict(route=name,target=i+1,position=d[i+1],angle=r[i+1],
                step_m=steps[i,0],step_deg=steps[i,1],**vec('error_',path[i+1,:3,3]-g[i+1,:3,3])))
            e.append(res)
        errors.append(e)
        summary[name]=dict(metrics,held=stats(np.concatenate(e)))
    threshold=summary['A']['held']['p90']
    for n,e in enumerate(errors):
        for i,x in enumerate(e):
            rows['held'][40*n+i].update(above_A90=int(sum(x>threshold)),
                omit90=np.percentile(np.concatenate(e[:i]+e[i+1:]),90))
    for name,x,y in [('GA',g,a),('GO',g,b),('GR',g,c),('AO',a,b),('AR',a,c),('OR',b,c)]:
        parts=decompose(x,y)
        summary[name]={k:[v[-1].tolist(),norm(v[-1]),rms(norm(v,axis=1))] for k,v in parts.items()}
        for i in range(41):
            row=dict(pair=name,frame=i)
            for k,v in parts.items():
                row.update(vec(k+'_',v[i]))
            rows['components'].append(row)
    prior=b[:1]
    anchors=[0]
    birth={}
    shifts=np.zeros((41,3))
    for j in range(1,41):
        rec=record(p/'run'/f'edge{j-1:02}.npz')['B1']
        step=rec['transformation_matrix']
        close(a[j-1]@step,a[j])
        pre=b[j-1]@step
        before=np.concatenate([prior,pre[None]])
        post=np.array([r['pose'] for r in rec['history']])
        close(post[-1],b[j])
        if rec['mapping']['keyframe_id'] is not None:
            s=json.loads((q/f'update{j:02}.json').read_text())
            anchors.append(j)
            for key,path in [('pre',before),('post',post)]:
                close(path[s[key]['frames']],s[key]['poses'])
            info=train(s,j,P,g,birth,rows)
            gain=propagated(a,pre,b[j],j)
            shifts[j:]+=gain
            first=s['pre']['frames'][0]
            close(before[:first+1],post[:first+1])
            for i in range(first,j):
                x,y=[predict(t[i],t[i+1],h[str(i)],K) for t in (before,post)]
                rows['revisions'].append(dict(update=j,target=i+1,n=len(x),
                    **{f'{k}_{l}':v for k,t in [('pre',x),('post',y)] for l,v in stats(t).items()}))
            pos=lambda t:norm(t[:3,3]-g[j,:3,3])
            rows['updates'].append(dict(frame=j,**info,delta_error=pos(b[j])-pos(pre),
                move=norm(gain[0]),**vec('shift_',gain[0]),**vec('future_',gain[-1]-gain[0]),
                **vec('endpoint_',gain[-1])))
        else:
            close(before,post)
        for i in range(j+1):
            k=max(m for m in anchors if m<=i)
            close(post[k]@inv(a[k])@a[i],post[i])
        prior=post
    close(prior,c)
    close(shifts,b[:,:3,3]-a[:,:3,3])
    out.mkdir()
    for name,data in rows.items():
        with (out/(name+'.csv')).open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    (out/'metrics.json').write_text(json.dumps(summary,indent=2))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
