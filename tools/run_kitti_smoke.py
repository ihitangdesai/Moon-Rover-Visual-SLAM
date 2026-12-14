"""Default 00:0–20 or explicit --seq04 04:0–270. No reference pose access."""
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

import cv2
import numpy as np

from tools.kitti_dataset import KittiDataset,sha
from tools.run_spice_smoke import (save as write_json,stereo_diagnostics,process_memory,
                                   windows_memory_info)
from visual_slam.slam_core import ImprovedVisualSLAM


def save(path, data):
    tmp = path.with_suffix('.partial')
    write_json(tmp, data)
    tmp.replace(path)


def budget_reason(elapsed, peak, size, extended):
    if elapsed >= (3600 if extended else 600):
        return 'wall time limit'
    if peak >= 2*1024**3:
        return 'combined working set limit'
    if size >= 1024**3:
        return 'artifact limit'


def restore04(vo, data, out):
    """Recover the interrupted v1 prefix. Never write to the original record files."""
    old = out.parent
    read = lambda p: json.loads(p.read_text())
    prior, now = [read(path/'provenance.json') for path in (old,out)]
    for k in prior.keys()-{'commit','source_hashes'}:
        if prior[k]!=now[k]:
            raise ValueError('Run identity changed: '+k)
    for k,v in prior['source_hashes'].items():
        if not k.endswith('run_kitti_smoke.py') and now['source_hashes'][k]!=v:
            raise ValueError(k)
    if read(old/'effective_parameters.json')!=read(out/'effective_parameters.json'):
        raise ValueError('Parameters changed')
    paths = [old/f'pair_{i:02d}.json' for i in range(57)]
    if set(paths)!=set(old.glob('pair_*.json')) or list(old.glob('*.partial')):
        raise ValueError('Expected exactly the original 57 committed attempts')
    records = list(map(read,paths))
    saved = read(old/'pose_records.json')
    successes = [r for r in records if r['success']]
    if records[-1]['success'] or len(successes)!=39 or saved[-1]['frame_id']!=55:
        raise ValueError('Unexpected loss boundary')
    expected = []
    for i,r in enumerate(records):
        if (r['source_id'],r['target_id'],r['source_timestamp_ns'],r['target_timestamp_ns']) != (
                i,i+1,data.times[i],data.times[i+1]):
            raise ValueError('Prefix timestamp or ID mismatch')
        if not r['success']:
            if r['correspondence_count']!=0 or r['transformation_matrix'] is not None:
                raise ValueError('Unexpected rejection')
            continue
        if not i or not records[i-1]['success']:
            pose = np.eye(4)
            expected.append((i,r['segment_id'],pose))
        pose = pose @ r['transformation_matrix']
        expected.append((i+1,r['segment_id'],pose))
        # Only the final Kabsch call consumes global NumPy draws.
        # Rigid prefilter creates its own generator on every call.
        if r['pose_comparison']['kabsch']['summary']['status']!='success':
            raise ValueError('Unknown RNG consumption')
        for _ in range(vo.adaptive_params.get_param('ransac_iterations')):
            np.random.choice(r['correspondence_count'],3,replace=False)
    for (i,s,T),entry in zip(expected,saved,strict=True):
        if (entry['frame_id'],entry['segment_id'],entry['timestamp_ns'])!=(i,s,data.times[i]):
            raise ValueError('Inconsistent prefix pose log')
        np.testing.assert_allclose(T,entry['pose'],atol=1e-9,rtol=0)
        entry['pose'] = np.array(entry['pose'])
    vo.pose_records = saved
    vo.current_pose = saved[-1]['pose'].copy()
    vo.segment_id = saved[-1]['segment_id']
    vo._tracking_lost = True
    vo._last_accepted_frame = saved[-1]['frame_id']
    vo.trajectory = [r['pose'] for r in saved if r['segment_id']==0]
    vo.frame_results = records.copy()
    save(out/'recovery.json',dict(prefix_hashes={p.name:sha(p) for p in paths},
         charged_seconds=420,opencv_rng='seed 42 restarted, native state unavailable',next_source=57))
    return records


def worker(root,out,extended=False,resume=False):
    if cv2.__version__!='4.12.0' or Path(sys.prefix).name!='moon_slam':
        raise RuntimeError('Expected moon_slam OpenCV 4.12.0')
    cv2.setNumThreads(1)
    np.random.seed(42)
    cv2.setRNGSeed(42)
    if extended and platform.python_version() != '3.10.18':
        raise RuntimeError('Unexpected Python version')
    data = KittiDataset(root,'04' if extended else '00')
    indices = range(271 if extended else 21)
    images = [dict(id=i,timestamp_ns=data.times[i],path=str(p),sha256=sha(p))
              for i in indices for p in (data.frame(i).left,data.frame(i).right)]
    source = Path(__file__).resolve().parents[1]
    paths = list((source/'visual_slam').rglob('*.py'))+[source/'tools'/name for name in
            ['kitti_dataset.py','run_kitti_smoke.py','run_spice_smoke.py','run_local_mapping.py']]
    git = ['git','-c',f'safe.directory={source.as_posix()}']
    save(out/'provenance.json',dict(commit=subprocess.check_output(git+['rev-parse','HEAD'],text=True).strip(),
         source_hashes={str(p.relative_to(source)):sha(p) for p in paths},images=images,
         python=platform.python_version(),executable=sys.executable,numpy=np.__version__,opencv=cv2.__version__,
         seed=42,threads=cv2.getNumThreads(),backend='manual',gt_online=False,mapping=False,ba=False,
         loop_closure=False,frame='left optical',calibration=data.contract))
    vo = ImprovedVisualSLAM(data.left_camera,data.right_camera,output_dir=out/'vo',triangulation_backend='manual')
    save(out/'effective_parameters.json',vo.adaptive_params.params)
    vo.visualization_system.save_stereo_matches = lambda *a,**k:None
    vo.visualization_system.save_temporal_matches = lambda *a,**k:None
    state = {}

    def watch(obj,name,field,measure,repeat=False):
        native = getattr(obj,name)
        def call(*args,**kwargs):
            start = time.perf_counter()
            result = native(*args,**kwargs)
            state.setdefault('stage_seconds',{}).setdefault(name,[]).append(time.perf_counter()-start)
            value = measure(args,result)
            if repeat:
                state.setdefault(field,[]).append(value)
            else:
                state[field] = value
            return result
        setattr(obj,name,call)

    def stereo(args,result):
        item,arrays = stereo_diagnostics(data.contract,args,result)
        depth = arrays['points_m'][:,2]
        item['depth_p10_med_p90_m'] = np.percentile(depth,[10,50,90]).tolist() if len(depth) else None
        return item

    def features(args,result):
        if extended:
            h,w = args[0].shape[:2]
            xy = np.array([k.pt for k in result[0]]).reshape(-1,2)
            grid = np.histogram2d(xy[:,1],xy[:,0],bins=(3,4),range=((0,h),(0,w)))[0]
            state.setdefault('feature_grid',[]).append(grid.astype(int).tolist())
        return len(result[0])

    watch(vo,'extract_features','feature_counts',features,True)
    watch(vo,'match_stereo_features','stereo_matches',lambda a,r:len(r),True)
    watch(vo,'triangulate_stereo_points','stereo_geometry',stereo,True)
    watch(vo.temporal_matcher,'match_temporal_features_smart','temporal_matches',lambda a,r:len(r))
    watch(vo.correspondence_finder,'find_3d_correspondences','correspondence_count',lambda a,r:len(r[0]))
    records = restore04(vo,data,out) if resume else []
    if resume:
        indices = indices[len(records):]
    for a,b,images in data.pairs(indices):
        state.clear()
        if resume:
            vo.correspondence_finder.last_rigid_summary = None
        if extended:
            state['left_mad'] = float(np.abs(images[0].astype(float)-images[2]).mean())
        start = time.perf_counter()
        res = vo.process_frame_pair(*images,frame_info=dict(frame_t_number=a.image_id,
            frame_t1_number=b.image_id,frame_t_timestamp_ns=a.timestamp_ns,frame_t1_timestamp_ns=b.timestamp_ns))
        row = dict(state,source_id=a.image_id,target_id=b.image_id,source_timestamp_ns=a.timestamp_ns,
                   target_timestamp_ns=b.timestamp_ns,elapsed_seconds=time.perf_counter()-start,
                   memory_bytes=windows_memory_info())
        for k in ('success','status','error','chosen_method','pose_comparison','translation','rotation',
                  'rotation_vector_deg','current_pose','segment_id','connected_to_initial','transformation_matrix'):
            row[k] = res.get(k)
        if not row['success']:
            for k in ('translation','rotation','rotation_vector_deg','transformation_matrix','current_pose'):
                row[k] = None
        if resume:
            summary = vo.correspondence_finder.last_rigid_summary or {}
            row['rigid'] = {k:v for k,v in summary.items() if k!='inlier_indices'}
        records.append(row)
        save(out/f'pair_{a.image_id:02d}.json',row)
        save(out/'pose_records.json',vo.pose_records)
        print('ATTEMPT',a.image_id,b.image_id,row['status'],flush=True)
        if not row['success'] and not extended:
            save(out/'partial.json',records)
            raise RuntimeError('Stopped on unsuccessful smoke pair')
    save(out/'results.json',records)


def supervise(root,out,extended=False,resume=False):
    if resume:
        if out.name!='resume_057' or not extended:
            raise ValueError('Unexpected continuation directory')
        checked = json.loads((out.parent/'input_audit.json').read_text())
    elif extended:
        from tools.kitti04_check import verify
        checked = verify(root)
    else:
        checked = json.loads((root/'preflight.json').read_text())['00']
        if len(checked['images'])!=42 or any(sha(Path(i['path']))!=i['sha256'] for i in checked['images']):
            raise RuntimeError('Smoke images no longer match preflight')
    if subprocess.call(['git','-c',f'safe.directory={Path.cwd().as_posix()}',
                        'diff','--quiet','ecdc6f3','--','visual_slam']):
        raise RuntimeError('Production changes detected')
    out.mkdir(parents=True,exist_ok=False)
    if extended:
        save(out/'input_audit.json',checked)
    start = time.perf_counter()
    peak = size = 0
    reason = None
    with (out/'execution.log').open('x') as log:
        worker_process = subprocess.Popen([sys.executable,'-u','-m','tools.run_kitti_smoke',str(root),str(out),
                                            '--worker']+(['--seq04'] if extended else [])+(['--resume'] if resume else []),
                                           stdout=log,stderr=subprocess.STDOUT)
        try:
            while worker_process.poll() is None:
                time.sleep(.25)
                if worker_process.poll() is not None:
                    break
                try:
                    _,observed = process_memory(worker_process.pid)
                except OSError:
                    if worker_process.poll() is not None:
                        break
                    raise
                peak = max(peak,observed+windows_memory_info()[0])
                size = sum(p.stat().st_size for p in out.rglob('*')
                           if p.suffix!='.partial' and p.is_file())
                reason = budget_reason(time.perf_counter()-start+(420 if resume else 0),peak,
                                       size+(16*1024**2 if resume else 0),extended)
                if reason:
                    break
        finally:
            if worker_process.poll() is None:
                reason = reason or 'supervisor interrupted'
                worker_process.terminate()
            code = worker_process.wait()
            elapsed = time.perf_counter()-start
            size = sum(p.stat().st_size for p in out.rglob('*') if p.is_file())
            reason = reason or budget_reason(elapsed+(420 if resume else 0),peak,size,extended)
            save(out/'resources.json',dict(elapsed_s=elapsed,combined_peak_bytes=peak,
                 artifact_bytes=size,stop_reason=reason,returncode=code))
    if code or reason:
        raise RuntimeError(reason or 'Worker failed, see execution.log')
    print('Completed',270 if extended else 20,'pairs',elapsed,peak)


if __name__=='__main__':
    root,out = map(Path,sys.argv[1:3])
    if sys.argv[3:]==['--worker','--seq04','--resume']:
        worker(root,out,True,True)
    elif sys.argv[3:]==['--seq04','--resume']:
        supervise(root,out,True,True)
    elif sys.argv[3:] in (['--worker'],['--worker','--seq04']):
        worker(root,out,'--seq04' in sys.argv)
    elif sys.argv[3:] in ([],['--seq04']):
        supervise(root,out,'--seq04' in sys.argv)
    else:
        raise SystemExit('Expected verified root and new output directory')
