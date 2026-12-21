"""One no-image replay of the recorded 04 BA graphs, without any pose reference."""
from pathlib import Path
import sys
import json
import numpy as np
from tools.kitti_dataset import cameras, sha
from tools.kitti_paired import atomic
from tools.kitti_eviction_run import graph
from visual_slam.config import DatasetAdaptiveParameters
from visual_slam.data_structures import CAHVCamera
from visual_slam.triangulation import RobustTriangulator
from visual_slam.local_mapping import LocalMap, StereoRig, MapConfig
from visual_slam.local_ba import LocalBundleAdjuster


def record(f):
    with np.load(f) as z:
        return json.loads(z['record'].tobytes())


def snapshot(m):
    keys=list(m.window)
    ids=sorted(j for j,l in m.landmarks.items() if l.state=='active')
    return dict(keys=keys,ids=ids,frames=[m.keyframes[k].image_id for k in keys],
                poses=[m.keyframes[k].pose for k in keys],
                xyz=[m.landmarks[j].position for j in ids])


def main(run,first,out):
    assert sha(run/'seal.json')=='6a65bb157ecf86cb288b0e05ce6a8966c4410ca5be5aa6b44a93010b88f189cd'
    assert sha(first)=='8a8869a23b94379a9c10f8d8978452c4ea790494f55f75f8878f4e0344a1a590'
    assert all(sha(run/k)==v for k,v in json.loads((run/'seal.json').read_text()).items())
    cfg=json.loads((run/'config.json').read_text())
    assert all(sha(Path(p))==h for p,h in cfg['sources'].items())
    left,right=cameras(*(np.array(cfg['calibration'][k]) for k in ('P_left','P_right')))
    a,b=CAHVCamera(**left),CAHVCamera(**right)
    tri=RobustTriangulator(a,b,DatasetAdaptiveParameters(left,right))
    m=LocalMap(StereoRig.from_cahv(a,b),0,MapConfig(**cfg['configs']['B1']))
    solver=LocalBundleAdjuster(**cfg['ba'])
    initial=record(first)
    edge0=record(run/'edge00.npz')['B1']
    assert initial['after']['tracked']==edge0['audit']['tracks']
    for k in ['transformation_matrix','current_pose','links','source_timestamp_ns']:
        assert initial['B'][k]==edge0[k]
    out.mkdir()
    def insert(j,tracks,born):
        links={}
        for f,lm,pixels in tracks:
            uv=np.array(pixels)
            if lm in born:
                p=tri.triangulate_point_robust(*uv)
                assert p is not None
                world=m.current_pose@np.r_[p/1000,1.]
                from visual_slam.local_mapping import Landmark
                assert lm not in m.landmarks
                m.landmarks[lm]=Landmark(lm,world[:3])
            links[f]=(lm,uv)
        assert len(links)==len(tracks)
        return m._add_keyframe(j,cfg['times'][j],links)
    insert(0,initial['keys'][0]['links'],edge0['audit']['born'])
    np.testing.assert_array_equal(snapshot(m)['xyz'],[p[1] for p in initial['keys'][0]['state']['landmarks']])
    checks=[]
    for j in range(1,41):
        r=record(run/f'edge{j-1:02}.npz')['B1']
        ma=r['mapping']
        audit=r['audit']
        m.current_pose=m.current_pose@r['transformation_matrix']
        if ma['keyframe_id'] is not None:
            assert insert(j,audit['tracks'],audit['born'])==ma['keyframe_id']
            pre=snapshot(m)
            assert graph(m)==audit['graph']['pre']
            factors=[[k,l,o.pixels] for k in m.window for l,o in m.keyframes[k].observations.items() if o.active]
            result=solver.optimize(m)
            post=snapshot(m)
            check=graph(m)==audit['graph']['post']
            atomic(out/f'update{j:02}.json',dict(pre=pre,post=post,factors=factors,result=result,graph_match=check))
            assert check and result['committed'] and result.keys()==ma['ba'].keys()
            for k,v in result.items():
                if k=='seconds': continue
                if isinstance(v,float):
                    np.testing.assert_allclose(v,ma['ba'][k],atol=1e-8,rtol=1e-8)
                else:
                    assert v==ma['ba'][k]
            checks.append(dict(frame=j,exact=all(v==ma['ba'][k] for k,v in result.items() if k!='seconds')))
        else:
            assert ma['ba']['status']=='not_requested'
        anchor=m.window[-1]
        m.frames.append(dict(image_id=j,anchor=anchor,relative=np.linalg.inv(m.keyframes[anchor].pose)@m.current_pose))
        err=np.max(np.abs(m.current_pose-ma['pose']))
        print(j,ma['ba']['status'],err,flush=True)
        np.testing.assert_allclose(m.current_pose,ma['pose'],atol=1e-8,rtol=1e-8)
        for k in m.window:
            key=m.keyframes[k]
            np.testing.assert_allclose(key.pose,r['history'][key.image_id]['pose'],atol=1e-8,rtol=1e-8)
    assert len(checks)==31
    atomic(out/'seal.json',dict(checks=checks,files={p.name:sha(p) for p in out.glob('update*.json')}))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
