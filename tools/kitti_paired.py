"""Paired KITTI 04 worker. Never opens reference poses. One atomic file per edge."""
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from uuid import uuid4

import cv2 as cv
import numpy as np

from tools.kitti_recovery_run import git, seed, route, pack, signature, load, sha, KittiDataset, ImprovedVisualSLAM
from tools.run_spice_smoke import process_memory, windows_memory_info

BASE = 'e9d5146b6219775de5c706cae3d8990cb6100143'
CLOCK = time.perf_counter


def encoded(obj):
    return json.dumps(obj,default=lambda a:a.tolist(),sort_keys=True,allow_nan=False).encode()


def atomic(path, data, arrays=None, replace=False):
    tmp = path.with_name(path.name+'.'+uuid4().hex+'.tmp')
    with tmp.open('xb') as f:
        if arrays is None:
            f.write(encoded(data))
        else:
            np.savez_compressed(f,record=np.frombuffer(encoded(data),np.uint8),**arrays)
        f.flush()
        os.fsync(f.fileno())
    if replace:
        tmp.replace(path)
    else:
        if path.exists():
            raise FileExistsError(path)
        tmp.rename(path)


def digest(arrays):
    h = hashlib.sha256()
    for k,v in sorted(arrays.items()):
        a = np.ascontiguousarray(v)
        h.update(encoded([k,a.shape,str(a.dtype)]))
        h.update(a.tobytes())
    return h.hexdigest()


def read_edge(path):
    with np.load(path,allow_pickle=False) as f:
        row = json.loads(f['record'].tobytes())
        arr = {k:f[k] for k in f.files if k!='record'}
    if digest(arr)!=row['hash_a'] or row['hash_a']!=row['hash_b']:
        raise ValueError('Correspondence identity mismatch')
    return row,arr


def restore(vo, records):
    """Rebuild exactly the production accumulation and segment state, without pose fitting."""
    if not records:
        return
    pose = np.eye(4)
    sid,last,lost = 0,0,False
    history = []
    trajectory = [pose.copy()]
    for i,r in enumerate(records):
        if (r['source_id'],r['target_id'])!=(i,i+1):
            raise ValueError('Noncontiguous edge log')
        def append(j,stamp,status):
            history.append(dict(frame_id=j,timestamp_ns=stamp,segment_id=sid,pose=pose.copy(),
                                status=status,identity_source='image_id'))
        if not i:
            append(0,r['source_timestamp_ns'],'initial')
        if not r['success']:
            if any(r[k] is not None for k in ('transformation_matrix','current_pose','segment_id')):
                raise ValueError('Invalid rejected edge')
            lost = True
            continue
        if lost:
            sid += 1
            pose = np.eye(4)
            append(i,r['source_timestamp_ns'],'segment_anchor')
        pose = pose @ np.asarray(r['transformation_matrix'])
        if sid!=r['segment_id'] or not np.array_equal(pose,r['current_pose']):
            raise ValueError('Checkpoint pose mismatch')
        append(i+1,r['target_timestamp_ns'],'estimated')
        if not sid:
            trajectory.append(pose.copy())
        last,lost = i+1,False
    vo._last_accepted_frame,vo._tracking_lost,vo.segment_id = last,lost,sid
    vo.current_pose,vo.pose_records,vo.trajectory = pose,history,trajectory
    vo.frame_results = list(records)


def measurements(front,imgs,prev):
    seed()
    t = CLOCK()
    feats = (prev if prev is not None else [front.extract_features(x) for x in imgs[:2]])
    feats = feats+[front.extract_features(x) for x in imgs[2:]]
    for _,desc in feats:
        if desc is not None:
            desc.flags.writeable = False
    t1 = CLOCK()
    seed()
    pairs = [(*feats[i],*feats[i+1]) for i in (0,2)]
    stereo = [front.match_stereo_features(*p) for p in pairs]
    t2 = CLOCK()
    tri = [front.triangulate_stereo_points(p[0],p[2],m) for p,m in zip(pairs,stereo)]
    t3 = CLOCK()
    temporal = front.temporal_matcher.match_temporal_features_smart(*feats[0],*feats[2])
    times = dict(features=t1-t,stereo=t2-t1,triangulation=t3-t2,temporal=CLOCK()-t3)
    return (feats,stereo,tri,temporal),times


def branch(vo,inputs,imgs,frame):
    # The Phase 4 single-edge helper installs observation hooks. Remove them
    # after each call to prevent retaining prior frame closures on persistent VO.
    finder = vo.correspondence_finder
    original = (finder._validate_correspondences_complete_3stage,finder._remove_statistical_outliers_by_indices)
    native = cv.solvePnPRansac
    counts = []
    def count(*args,**kwargs):
        result = native(*args,**kwargs)
        counts.append(0 if result[3] is None else len(np.unique(result[3])))
        return result
    try:
        cv.solvePnPRansac = count
        start = CLOCK()
        row,state = route(vo,inputs,imgs,frame)
        elapsed = CLOCK()-start
    finally:
        cv.solvePnPRansac = native
        finder._validate_correspondences_complete_3stage,finder._remove_statistical_outliers_by_indices = original
        for key in ('extract_features','match_stereo_features','triangulate_stereo_points'):
            vo.__dict__.pop(key,None)
        vo.temporal_matcher.__dict__.pop('match_temporal_features_smart',None)
    arr = pack(inputs,state) if state.get('selected') else {}
    row['ransac'] = counts
    row.update(source_id=row['source_frame_id'],target_id=row['target_frame_id'],
               segment_id=vo.frame_results[-1]['segment_id'],pose_frame=vo.pose_frame)
    return row,arr,elapsed


def compare(a,b):
    if a['recovery']['attempted'] or a['recovery']['enabled'] or not b['recovery']['enabled']:
        raise ValueError('Invalid flags')
    if b['recovery']['attempted'] and (a['success'] or a['recovery']['rigid_status']!='rejected_estimate'):
        raise ValueError('Ineligible fallback')
    if a['rigid']!=b['rigid']:
        raise ValueError('Rigid decisions differ')
    # Different trajectory gauges and positions must not affect local decisions.
    def local(r):
        return signature({k:v for k,v in r.items() if k not in ('current_pose','segment_id')})
    return local(a)==local(b) if not b['recovery']['attempted'] else True


def worker(root,out):
    seed()
    d = KittiDataset(root,'04')
    def make(flag):
        return ImprovedVisualSLAM(d.left_camera,d.right_camera,output_dir=out/'vo',
                                  triangulation_backend='manual',pnp_recovery=flag)
    front,a,b = make(False),make(False),make(True)
    if (platform.python_version(),cv.__version__,Path(sys.prefix).name)!=('3.10.18','4.12.0','moon_slam'):
        raise RuntimeError('Environment mismatch')
    imgsums = [[sha(d.frame(i).left),sha(d.frame(i).right)] for i in range(271)]
    config = dict(base=BASE,python=platform.python_version(),opencv=cv.__version__,numpy=np.__version__,
        seed=42,threads=cv.getNumThreads(),backend='manual',times=d.times,images=imgsums,
        settings=a.adaptive_params.params,calibration=d.contract,flags=[a.pnp_recovery,b.pnp_recovery],
        sources={str(p):sha(p) for p in list(Path('visual_slam').rglob('*.py'))+
                 [Path(__file__),Path('tools/kitti_recovery_run.py'),Path('tools/kitti_dataset.py'),
                  Path('tools/kitti_rigid_capture.py'),Path('KITTI_PHASE5_PLAN.md')]})
    cfg = out/'config.json'
    if cfg.exists():
        if encoded(load(cfg))!=encoded(config):
            raise ValueError('Source or data changed')
    else:
        atomic(cfg,config)
    files = sorted(out.glob('edge_*.npz'))
    chain = sha(cfg)
    records = []
    for i,p in enumerate(files):
        r,_ = read_edge(p)
        if (p.name!=f'edge_{i:03}.npz' or r['prev']!=chain or r['images']!=imgsums[i:i+2]
                or r['times']!=d.times[i:i+2]):
            raise ValueError('Incomplete prefix')
        chain = sha(p)
        records.append(r)
    for vo,key in ((a,'A'),(b,'B')):
        restore(vo,[r[key] for r in records])
    prev = None
    for s,t,imgs in d.pairs(range(len(files),271)):
        i = s.image_id
        frame = dict(frame_t_number=i,frame_t1_number=i+1,frame_t_timestamp_ns=s.timestamp_ns,
                     frame_t1_timestamp_ns=t.timestamp_ns)
        inputs,times = measurements(front,imgs,prev)
        prev = inputs[0][2:]
        feats,stereo,tri,temporal = inputs
        A,x,times['A'] = branch(a,inputs,imgs,frame)
        B,y,times['B'] = branch(b,inputs,imgs,frame)
        ha,hb = digest(x),digest(y)
        if ha!=hb or A['recovery']['pre_gate_count']!=B['recovery']['pre_gate_count']:
            raise ValueError('Inputs differ')
        row = dict(A=A,B=B,prev=chain,hash_a=ha,hash_b=hb,equal=compare(A,B),times=d.times[i:i+2],
                   images=imgsums[i:i+2],seconds=times,memory=windows_memory_info(),
                   counts=[len(f[0]) for f in feats]+list(map(len,stereo))+[len(temporal),
                   A['recovery']['pre_gate_count'],A['num_3d_correspondences']])
        p = out/f'edge_{i:03}.npz'
        atomic(p,row,x)
        chain = sha(p)
        print('EDGE',i,A['success'],B['success'],row['equal'],flush=True)
    atomic(out/'seal.json',dict(count=270,chain=chain,config=sha(cfg)))


def supervise(root,out,resume):
    import msvcrt
    from tools.kitti04_check import verify
    if git('diff','--name-only',BASE,'--','visual_slam','tools/kitti_recovery_run.py','tools/kitti_dataset.py'):
        raise ValueError('Production or helper edits')
    if not resume:
        out.mkdir()
    with (out/'run.lock').open('a+b') as lock:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        if (out/'seal.json').exists():
            raise ValueError('Already sealed')
        audit = verify(root)
        if resume:
            if load(out/'audit.json')!=audit:
                raise ValueError('Changed inputs')
            last = load(out/'usage.json')
            if last['limit']:
                raise ValueError('Limit reached')
            charged = last['elapsed']+5
            peak = last['peak']
        else:
            atomic(out/'audit.json',audit)
            charged,peak = 0.,0
        if charged>=5395:
            raise RuntimeError('Budget exhausted')
        start = CLOCK()
        tag = uuid4().hex
        atomic(out/('start_'+tag+'.json'),dict(commit=git('rev-parse','HEAD').decode().strip(),charged=charged))
        with (out/(tag+'.log')).open('x') as f:
            p = subprocess.Popen([sys.executable,'-u','-m','tools.kitti_paired',str(root),str(out),'--worker'],
                                 stdout=f,stderr=subprocess.STDOUT)
            def sample():
                elapsed = CLOCK()-start+charged
                size = sum(q.stat().st_size for q in out.rglob('*') if q.suffix!='.tmp' and q.is_file())
                limit = elapsed>=5398 or peak>=2**31 or size>=2**31-64*2**20
                atomic(out/'usage.json',dict(elapsed=elapsed,peak=peak,size=size,limit=limit,
                      worker=p.pid,returncode=p.poll()),replace=True)
                return limit
            try:
                while p.poll() is None:
                    try:
                        peak = max(peak,process_memory(p.pid)[1]+windows_memory_info()[1])
                    except OSError:
                        if p.poll() is None:
                            raise
                    if sample():
                        break
                    time.sleep(.5)
            finally:
                if p.poll() is None:
                    p.terminate()
                p.wait()
                limit = sample()
            if p.returncode or limit:
                raise RuntimeError(load(out/'usage.json'))
            print(load(out/'usage.json'))


if __name__=='__main__':
    root,out = map(Path,sys.argv[1:3])
    if sys.argv[3:]==['--worker']:
        worker(root,out)
    elif sys.argv[3:] in ([],['--resume']):
        supervise(root,out,'--resume' in sys.argv)
    else:
        raise ValueError('Expected verified root and new output directory')
