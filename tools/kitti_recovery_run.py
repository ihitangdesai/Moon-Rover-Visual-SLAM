"""Isolated held-out edges. Replay shared stereo and temporal measurements. No pose reference."""
import csv
import json
import platform
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import cv2 as cv
import numpy as np

from tools.kitti_rigid_capture import IDS, load, save, sha, KittiDataset, ImprovedVisualSLAM
from tools.kitti_rigid_fit import split, fit, SEEDS

BASE = '7d5d8c9c349bdb656174b9ed1844e9536886b917'
LOSSES = [10,23,33,47,53,62,73,83,108,121,128,132,137,143,154,157,162,205,214,220,224,229,232,242]
CONTROLS = [0,26,48,81,97,113,146,172,193,221,255,269]
PAIRS = sorted(LOSSES+CONTROLS)


def git(*args):
    return subprocess.check_output(['git','-c','safe.directory='+Path.cwd().as_posix(),*args])


def legacy():
    # Execute only the two frozen tracked modules from the pinned local commit.
    modules = []
    for name in ('correspondence_validation','slam_core'):
        path = 'visual_slam/'+name+'.py'
        module = ModuleType('baseline_'+name)
        exec(compile(git('show',BASE+':'+path),path,'exec'),module.__dict__)
        modules.append(module)
    modules[1].Enhanced3DCorrespondenceFinder = modules[0].Enhanced3DCorrespondenceFinder
    return modules[1].ImprovedVisualSLAM


def seed():
    np.random.seed(42)
    cv.setNumThreads(1)
    cv.setRNGSeed(42)


def shared(vo,imgs):
    feats = [vo.extract_features(im) for im in imgs]
    pairs = [(*feats[k],*feats[k+1]) for k in (0,2)]
    stereo = [vo.match_stereo_features(*p) for p in pairs]
    tri = [vo.triangulate_stereo_points(p[0],p[2],m) for p,m in zip(pairs,stereo)]
    temporal = vo.temporal_matcher.match_temporal_features_smart(*feats[0],*feats[2])
    return feats,stereo,tri,temporal


def route(vo,inputs,imgs,frame):
    seed()
    feats,stereo,tri,temporal = inputs
    # Only the frontend observations are cached. Finder, gate, PnP,
    # method selection, integration and tracking state execute normally.
    keys,matches,points = iter(feats),iter(stereo),iter(tri)
    vo.extract_features = lambda *a:next(keys)
    vo.match_stereo_features = lambda *a:next(matches)
    vo.triangulate_stereo_points = lambda *a:next(points)
    vo.temporal_matcher.match_temporal_features_smart = lambda *a:temporal
    vo.visualization_system.save_stereo_matches = lambda *a:None
    vo.visualization_system.save_temporal_matches = lambda *a:None
    state = {}
    finder = vo.correspondence_finder
    validate = finder._validate_correspondences_complete_3stage
    gate = finder._remove_statistical_outliers_by_indices

    def collect(points,info,*args):
        state['info'] = info
        return validate(points,info,*args)

    def observe(points,indices):
        state['xyz'] = np.array([points[j] for j in indices])
        state['selected'] = [state['info'][j] for j in indices]
        return gate(points,indices)

    finder._validate_correspondences_complete_3stage = collect
    finder._remove_statistical_outliers_by_indices = observe
    res = vo.process_frame_pair(*imgs,frame_info=frame)
    fields = ('source_frame_id','target_frame_id','source_timestamp_ns','target_timestamp_ns',
              'success','status','chosen_method','error','pose_comparison','transformation_matrix',
              'current_pose','recovery','num_3d_correspondences','motion_convention')
    result = {k:res.get(k) for k in fields}
    # Missing estimates use NaN placeholders internally. Archive them as null.
    for pose in (result['pose_comparison'] or {}).values():
        if pose['summary']['status']!='success':
            for k in ('translation','rotation'):
                if k in pose and not np.isfinite(pose[k]).all():
                    pose[k] = None
    result['rigid'] = finder.last_rigid_summary
    return result,state


def signature(result):
    return json.dumps({k:v for k,v in result.items() if k!='recovery'},sort_keys=True,
                      default=lambda x:x.tolist())


def pack(inputs,state):
    feats,_,tri,_ = inputs
    info = state['selected']
    ids = np.array([[q['left_idx_t'],q['left_idx_t1']] for q in info])
    maps = [dict(t[1]) for t in tri]
    right = np.column_stack([[m[k] for k in col] for m,col in zip(maps,ids.T)])
    uv = np.array([[f[0][n].pt for f,n in zip(feats,indices)]
                   for indices in np.column_stack([ids[:,0],right[:,0],ids[:,1],right[:,1]])])
    np.testing.assert_array_equal(uv[:,2],[q['kp_t1_pt'] for q in info])
    return dict(xyz=state['xyz'],uv=uv,ids=ids,right=right,match=[q['match_idx'] for q in info],
                descriptor_distance=[q['match_distance'] for q in info])


def validate_recovery(vo,arr,result):
    xyz,uv = arr['xyz'],arr['uv']
    train,held = split(uv,arr['ids'],arr['right'])
    idx = np.arange(len(xyz))
    checks = {'train':train,'held':held,'training':fit(vo,xyz,uv,train,42,held)}
    for s in SEEDS:
        checks[str(s)] = fit(vo,xyz,uv,idx,s)
        if s!=42:
            checks['order'+str(s)] = fit(vo,xyz,uv,np.random.default_rng(s).permutation(idx),s)
    if result['success']:
        np.testing.assert_array_equal(result['transformation_matrix'],checks['42']['T'])
        np.testing.assert_array_equal(result['pose_comparison']['pnp']['summary']['inlier_indices'],
                                      checks['42']['inliers'])
    return checks


def main(root,old,out):
    if (platform.python_version(),cv.__version__,Path(sys.prefix).name)!=('3.10.18','4.12.0','moon_slam'):
        raise RuntimeError('Unexpected runtime')
    with (old/'resume_057/accuracy.csv').open(newline='') as f:
        rows = {int(r['source']):(r['accepted']=='True',int(r['descriptor']),r['rigid_reason'])
                for r in csv.DictReader(f)}
    for group,flag in [(LOSSES,False),(CONTROLS,True)]:
        pool = [i for i,(ok,_,_) in rows.items() if ok==flag and all(abs(i-j)>1 for j in IDS)]
        assert [pool[j] for j in np.rint(np.linspace(0,len(pool)-1,len(group))).astype(int)]==group
    d = KittiDataset(root,'04')
    hist = load(old/'provenance.json')
    assert hist['calibration']==d.contract
    old_class = legacy()
    out.mkdir()
    params = load(old/'effective_parameters.json')
    provenance = dict(commit=git('rev-parse','HEAD').decode().strip(),baseline=BASE,python=platform.python_version(),
        numpy=np.__version__,opencv=cv.__version__,settings=params,calibration=d.contract,threads=1,seed=42,
        backend='manual',images={},hashes={},sources={str(p):sha(p) for p in
        list(Path('visual_slam').glob('*.py'))+list(Path('tools').glob('kitti*.py'))+[Path('KITTI_RECOVERY_PLAN.md')]})
    save(out/'config.json',provenance)
    for i in PAIRS:
        seed()
        for j in (i,i+1):
            for eye,path in enumerate([d.frame(j).left,d.frame(j).right]):
                item = hist['images'][2*j+eye]
                if item['id']!=j or d.times[j]!=item['timestamp_ns'] or sha(path)!=item['sha256']:
                    raise ValueError(path)
                provenance['images'][str(path)] = item
        a,b,imgs = next(d.pairs([i,i+1]))
        frame = dict(frame_t_number=i,frame_t1_number=i+1,frame_t_timestamp_ns=a.timestamp_ns,
                     frame_t1_timestamp_ns=b.timestamp_ns)
        def make(cls,**kw):
            obj = cls(d.left_camera,d.right_camera,output_dir=out/'vo',triangulation_backend='manual',**kw)
            assert obj.adaptive_params.params==params
            return obj
        original = make(old_class)
        inputs = shared(original,imgs)
        off,on = make(ImprovedVisualSLAM),make(ImprovedVisualSLAM,pnp_recovery=True)
        base,s0 = route(original,inputs,imgs,frame)
        A,s1 = route(off,inputs,imgs,frame)
        B,s2 = route(on,inputs,imgs,frame)
        for state in [s1,s2]:
            np.testing.assert_array_equal(s0.get('xyz'),state.get('xyz'))
            assert s0.get('selected')==state.get('selected')
        result = dict(source=i,baseline=base,A=A,B=B,off_equal=signature(base)==signature(A),
                      native_equal=signature(base)==signature(B) if base['success'] else None,
                      historical_loss=i in LOSSES,prior_reason=rows[i][2])
        feats,stereo,tri,temporal = inputs
        prior = load((old if i<57 else old/'resume_057')/f'pair_{i:02}.json')
        result['prior_counts'] = prior['feature_counts']+prior['stereo_matches']+[
            prior['temporal_matches'],rows[i][1],prior['correspondence_count']]
        result['counts'] = [len(f[0]) for f in feats]+list(map(len,stereo))+[
            len(temporal),A['recovery']['pre_gate_count'],A['num_3d_correspondences']]
        if 'selected' in s0:
            arr = pack(inputs,s0)
            path = out/f'{i:03}.npz'
            with path.open('xb') as f:
                np.savez_compressed(f,**arr)
            provenance['hashes'][path.name] = sha(path)
            if B['recovery']['attempted']:
                result['checks'] = validate_recovery(on,arr,B)
        path = out/f'{i:03}.json'
        save(path,result)
        provenance['hashes'][path.name] = sha(path)
        print('DONE',i,result['off_equal'],result['native_equal'],B['recovery']['attempted'],flush=True)
    save(out/'frozen.json',provenance)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
