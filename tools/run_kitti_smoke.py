"""Only sequence 00, published indices 0..20. No reference pose access."""
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

import cv2
import numpy as np

from tools.kitti_dataset import KittiDataset,sha
from tools.run_spice_smoke import (save,stereo_diagnostics,process_memory,
                                   windows_memory_info,budget_reason)
from visual_slam.slam_core import ImprovedVisualSLAM


def worker(root,out):
    if cv2.__version__!='4.12.0' or Path(sys.prefix).name!='moon_slam':
        raise RuntimeError('Expected moon_slam OpenCV 4.12.0')
    cv2.setNumThreads(1)
    np.random.seed(42)
    cv2.setRNGSeed(42)
    data = KittiDataset(root)
    images = [dict(id=i,timestamp_ns=data.times[i],path=str(p),sha256=sha(p))
              for i in range(21) for p in (data.frame(i).left,data.frame(i).right)]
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

    watch(vo,'extract_features','feature_counts',lambda a,r:len(r[0]),True)
    watch(vo,'match_stereo_features','stereo_matches',lambda a,r:len(r),True)
    watch(vo,'triangulate_stereo_points','stereo_geometry',stereo,True)
    watch(vo.temporal_matcher,'match_temporal_features_smart','temporal_matches',lambda a,r:len(r))
    watch(vo.correspondence_finder,'find_3d_correspondences','correspondence_count',lambda a,r:len(r[0]))
    records = []
    for a,b,images in data.pairs(range(21)):
        state.clear()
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
        records.append(row)
        save(out/f'pair_{a.image_id:02d}.json',row)
        save(out/'pose_records.json',vo.pose_records)
        print('ATTEMPT',a.image_id,b.image_id,row['status'],flush=True)
        if not row['success']:
            save(out/'partial.json',records)
            raise RuntimeError('Stopped on unsuccessful smoke pair')
    save(out/'results.json',records)


def supervise(root,out):
    checked = json.loads((root/'preflight.json').read_text())['00']
    if len(checked['images'])!=42 or any(sha(Path(i['path']))!=i['sha256'] for i in checked['images']):
        raise RuntimeError('Smoke images no longer match preflight')
    if subprocess.call(['git','-c',f'safe.directory={Path.cwd().as_posix()}',
                        'diff','--quiet','ecdc6f3','--','visual_slam']):
        raise RuntimeError('Production changes detected')
    out.mkdir(parents=True,exist_ok=False)
    start = time.perf_counter()
    peak = size = 0
    reason = None
    with (out/'execution.log').open('x') as log:
        worker_process = subprocess.Popen([sys.executable,'-u','-m','tools.run_kitti_smoke',str(root),str(out),
                                            '--worker'],stdout=log,stderr=subprocess.STDOUT)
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
                size = sum(p.stat().st_size for p in out.rglob('*') if p.is_file())
                reason = budget_reason(time.perf_counter()-start,peak,size)
                if reason:
                    break
        finally:
            if worker_process.poll() is None:
                reason = reason or 'supervisor interrupted'
                worker_process.terminate()
            code = worker_process.wait()
            elapsed = time.perf_counter()-start
            size = sum(p.stat().st_size for p in out.rglob('*') if p.is_file())
            reason = reason or budget_reason(elapsed,peak,size)
            save(out/'resources.json',dict(elapsed_s=elapsed,combined_peak_bytes=peak,
                 artifact_bytes=size,stop_reason=reason,returncode=code))
    if code or reason:
        raise RuntimeError(reason or 'Worker failed, see execution.log')
    print('Completed 20 pairs',elapsed,peak)


if __name__=='__main__':
    root,out = map(Path,sys.argv[1:3])
    if sys.argv[3:]==['--worker']:
        worker(root,out)
    elif len(sys.argv)==3:
        supervise(root,out)
    else:
        raise SystemExit('Expected verified root and new output directory')
