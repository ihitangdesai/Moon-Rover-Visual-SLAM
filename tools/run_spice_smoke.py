"""Exactly 20 pure-VO pairs; diagnostic wrappers do not change estimator outputs.

Parent supervises the worker's time, working set and artifact budget. No GT read.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import ctypes
from ctypes import wintypes
import numpy as np
import cv2
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.spice_dataset import SpiceDataset
from tools.run_local_mapping import encode, windows_memory_info
from visual_slam.slam_core import ImprovedVisualSLAM


def save(path, data):
    path.write_text(json.dumps(data,default=encode,indent=2))


def summary(values):
    a=np.asarray(values)
    return dict(count=a.size,mean=float(a.mean()),median=float(np.median(a)),
                p95=float(np.percentile(a,95)),maximum=float(a.max())) if a.size else dict(count=0)


def stereo_diagnostics(contract, keypoints, result):
    """Observe, never change, the triangulator's accepted correspondence order."""
    p=np.asarray(result[0]).reshape(-1,3)/1000
    item=dict(valid_points=len(p),positive_depth=int(np.sum(p[:,2]>0)))
    arrays={'points_m':p}
    for c,key in enumerate(('P_left','P_right')):
        uv=np.array([keypoints[c][m[c]].pt for m in result[1]]).reshape(-1,2)
        q=np.c_[p,np.ones(len(p))]@np.array(contract[key]).T
        residual=q[:,:2]/q[:,2,None]-uv
        item[key+'_residual_px']=summary(np.linalg.norm(residual,axis=1))
        arrays[key+'_residual_px']=residual
        arrays[key+'_observed_px']=uv
    return item,arrays


def budget_reason(elapsed,working,size):
    if elapsed>600:return '600-second execution budget exceeded'
    if working>2*1024**3:return '2-GiB combined working-set budget exceeded'
    if size>1024**3:return '1-GiB artifact budget exceeded'
    return None


def worker(root,out):
    start=time.perf_counter();data=SpiceDataset(root)
    np.random.seed(42);cv2.setRNGSeed(42);cv2.setNumThreads(1)
    source=Path(__file__).resolve().parents[1]
    import scipy
    provenance=dict(python=platform.python_version(),numpy=np.__version__,opencv=cv2.__version__,
        scipy=scipy.__version__,python_executable=sys.executable,conda_prefix=os.environ.get('CONDA_PREFIX'),
        environment_path=os.environ.get('PATH'),opencv_module=cv2.__file__,
        experiment_label='secondary moon_slam environment; not an OpenCV 5.0 reproduction',
        source_commit=subprocess.check_output(['git','-c',f'safe.directory={source.as_posix()}',
            'rev-parse','HEAD'],text=True).strip(),seed=42,opencv_threads=1,
        triangulation='manual',mapping=False,ba=False,loop_closure=False,gt_online=False,
        physical_gt_metrics_enabled=False,pose_frame='left_optical',
        transform='^C_source T_C_target; poses map camera into segment anchor',
        calibration=data.contract,
        source_sha256={str(p.relative_to(source)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in list((source/'visual_slam').glob('*.py'))+[Path(__file__),source/'tools/spice_dataset.py']},
        images=[dict(image_id=f.image_id,timestamp_ns=f.timestamp_ns,left=str(f.left),right=str(f.right),
                     left_pixel_sha256=f.left_hash,right_pixel_sha256=f.right_hash)
                for f in (data.frames[i] for i in range(21))])
    save(out/'provenance.json',provenance)
    vo=ImprovedVisualSLAM(data.left_camera,data.right_camera,output_dir=out/'vo',triangulation_backend='manual')
    vo.visualization_system.save_stereo_matches=lambda *a,**k:None
    vo.visualization_system.save_temporal_matches=lambda *a,**k:None
    state={};arrays={}
    def wrap(obj,name,observe):
        original=getattr(obj,name)
        def call(*args,**kwargs):
            t=time.perf_counter();result=original(*args,**kwargs)
            state.setdefault('stage_seconds',{}).setdefault(name,[]).append(time.perf_counter()-t)
            observe(args,result)
            return result
        setattr(obj,name,call)
    wrap(vo,'extract_features',lambda a,r:state.setdefault('feature_counts',[]).append(len(r[0])))
    wrap(vo,'match_stereo_features',lambda a,r:state.setdefault('stereo_matches',[]).append(len(r)))
    def triangulation(a,r):
        item,values=stereo_diagnostics(data.contract,a,r)
        index=len(state.setdefault('stereo_geometry',[]))
        arrays.update({f'stereo_{index}_{key}':value for key,value in values.items()})
        state['stereo_geometry'].append(item)
    wrap(vo,'triangulate_stereo_points',triangulation)
    wrap(vo.temporal_matcher,'_initial_temporal_matching',lambda a,r:state.update(raw_temporal_matches=len(r)))
    wrap(vo.temporal_matcher,'match_temporal_features_smart',lambda a,r:state.update(temporal_matches=len(r)))
    wrap(vo.correspondence_finder,'_validate_correspondences_complete_3stage',
         lambda a,r:state.update(rigid_filter_input=len(a[0]),rigid_filter_output=len(r[0])))
    wrap(vo.correspondence_finder,'find_3d_correspondences',lambda a,r:state.update(correspondence_count=len(r[0])))
    records=[]
    for a,b,images in data.pairs(range(21)):
        state.clear();arrays.clear();t=time.perf_counter()
        result=vo.process_frame_pair(*images,frame_info=dict(frame_t_number=a.image_id,
            frame_t1_number=b.image_id,frame_t_timestamp_ns=a.timestamp_ns,frame_t1_timestamp_ns=b.timestamp_ns))
        record=dict(state,source_id=a.image_id,target_id=b.image_id,source_timestamp_ns=a.timestamp_ns,
            target_timestamp_ns=b.timestamp_ns,dt_seconds=(b.timestamp_ns-a.timestamp_ns)/1e9,
            elapsed_seconds=time.perf_counter()-t,memory_bytes=windows_memory_info())
        for k in ('success','status','error','chosen_method','pose_comparison','translation','rotation',
                  'rotation_vector_deg','current_pose','segment_id','connected_to_initial','transformation_matrix'):
            record[k]=result.get(k)
        if not result.get('success'):
            record['translation']=record['rotation']=None
        records.append(record)
        save(out/f'pair_{a.image_id:02d}_{b.image_id:02d}.json',record)
        np.savez_compressed(out/f'geometry_{a.image_id:02d}.npz',**arrays)
        save(out/'pose_records.json',vo.pose_records)
        print(f'COMPLETED {a.image_id}->{b.image_id} success={result.get("success")}',flush=True)
    save(out/'results.json',records)
    save(out/'completion.json',dict(attempted=len(records),accepted=sum(r['success'] for r in records),
        elapsed_seconds=time.perf_counter()-start,memory_bytes=windows_memory_info(),complete=True))


def process_memory(pid):
    class Counters(ctypes.Structure):
        _fields_=[('cb',wintypes.DWORD),('faults',wintypes.DWORD)]+[(x,ctypes.c_size_t)
            for x in ('peak','working','a','b','c','d','e','f')]
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.OpenProcess.restype=wintypes.HANDLE
    kernel.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD]
    handle=kernel.OpenProcess(0x410,False,pid)
    if not handle:raise ctypes.WinError(ctypes.get_last_error())
    try:
        query=ctypes.WinDLL('psapi').GetProcessMemoryInfo
        query.argtypes=[wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD]
        c=Counters();c.cb=ctypes.sizeof(c)
        if not query(handle,ctypes.byref(c),c.cb):raise ctypes.WinError()
        return c.working,c.peak
    finally:
        kernel.CloseHandle.argtypes=[wintypes.HANDLE];kernel.CloseHandle(handle)


def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--output',required=True)
    p.add_argument('--worker',action='store_true');args=p.parse_args();out=Path(args.output)
    if args.worker:return worker(args.dataset,out)
    out.mkdir(parents=True,exist_ok=False)
    t=time.perf_counter();peak=0;combined_peak=0;reason=None
    with (out/'execution.log').open('w') as log:
        child=subprocess.Popen([sys.executable,'-u',__file__,'--dataset',args.dataset,'--output',str(out),'--worker'],stdout=log,stderr=subprocess.STDOUT)
        try:
            while child.poll() is None:
                time.sleep(.25)
                if child.poll() is not None:break
                try:working,observed_peak=process_memory(child.pid)
                except OSError:
                    if child.poll() is not None:break
                    raise
                peak=max(peak,observed_peak)
                combined_peak=max(combined_peak,max(working,peak)+windows_memory_info()[0])
                size=sum(f.stat().st_size for f in out.rglob('*') if f.is_file())
                reason=budget_reason(time.perf_counter()-t,combined_peak,size)
                if reason:child.terminate();break
        finally:
            if child.poll() is None and reason is None:child.terminate();reason='supervisor interrupted'
            child.wait()
            save(out/'resource_monitor.json',dict(elapsed_seconds=time.perf_counter()-t,peak_working_set_bytes=peak,
                conservative_combined_peak_bytes=combined_peak,
                returncode=child.returncode,stop_reason=reason,limits=dict(seconds=600,working_bytes=2*1024**3,artifact_bytes=1024**3)))
    if child.returncode:raise SystemExit(child.returncode)


if __name__=='__main__':main()
