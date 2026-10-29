"""Bounded real-image stereo mapping experiment with an independent VO trace.

GT is not loaded. Mapping/no-BA controls consume identical frontend outputs.
"""
import argparse,contextlib,hashlib,io,json,platform,sys,time,shutil
from pathlib import Path
from dataclasses import asdict,is_dataclass
from collections import OrderedDict
import numpy as np
import cv2
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from visual_slam.slam_core import ImprovedVisualSLAM
from visual_slam.local_mapping import StereoMappingPipeline,LocalMap,StereoRig,MapConfig
from visual_slam.local_ba import LocalBundleAdjuster


def encode(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if is_dataclass(x):return asdict(x)
    raise TypeError(type(x).__name__)


def windows_memory_info():
    """Read this process's working set without requiring psutil."""
    import ctypes
    from ctypes import wintypes
    class Counters(ctypes.Structure):
        _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)]+[
            (name,ctypes.c_size_t) for name in ('PeakWorkingSetSize','WorkingSetSize',
            'QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage',
            'QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage')]
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.GetCurrentProcess.restype=wintypes.HANDLE
    query=ctypes.WinDLL('psapi',use_last_error=True).GetProcessMemoryInfo
    query.argtypes=[wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD]
    query.restype=wintypes.BOOL
    counters=Counters();counters.cb=ctypes.sizeof(counters)
    if not query(kernel.GetCurrentProcess(),ctypes.byref(counters),counters.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return counters.WorkingSetSize,counters.PeakWorkingSetSize


def main():
    p=argparse.ArgumentParser()
    for k in ('dataset','plan','output'):p.add_argument('--'+k,required=True)
    p.add_argument('--mode',choices=('vo','mapping','map_tracking'),default='vo')
    p.add_argument('--mapping-policy',choices=('phase4b','tracking','quality','balanced','keyframes','phase4c'),default='phase4b',help='Opt-in map_tracking mode ablation; ignored by VO and Phase 4A mapping modes')
    args=p.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    import scipy,importlib.metadata
    try:
        import psutil
        process=psutil.Process()
    except ImportError:process=None
    root=Path(__file__).resolve().parents[1]
    try:gtsam_version=importlib.metadata.version('gtsam')
    except importlib.metadata.PackageNotFoundError:gtsam_version=None
    if args.mode!='vo' and gtsam_version is None:
        raise RuntimeError('Mapping/BA mode requires the verified GTSAM environment; pure VO does not')
    enabled=args.mode=='map_tracking';policy=args.mapping_policy
    config=MapConfig(map_tracking=enabled and policy in ('tracking','phase4b','phase4c'),balanced_seeding=enabled and policy in ('balanced','quality','phase4b','phase4c'),geometric_keyframes=enabled and policy in ('keyframes','quality','phase4b','phase4c'),stable_lifecycle=enabled and policy=='phase4c',information_guard=enabled and policy=='phase4c')
    manifest=dict(arguments=vars(args),python=platform.python_version(),numpy=np.__version__,opencv=cv2.__version__,
        scipy=scipy.__version__,gtsam=gtsam_version,seed=42,opencv_threads=1,
        triangulation='manual',global_optimization=False,loop_closure=False,map_config=asdict(config),
        source_sha256={str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest() for f in (root/'visual_slam').glob('*.py')},
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out/'provenance.json').write_text(json.dumps(manifest,indent=2))
    shutil.copytree(root/'visual_slam',out/'source'/'visual_slam',ignore=shutil.ignore_patterns('__pycache__'))
    dataset=Path(args.dataset);files=sorted((dataset/'image0/color').glob('*.png'),key=lambda f:int(f.stem))
    for plan in json.loads(Path(args.plan).read_text()):
        folder=out/plan['name'];folder.mkdir();np.random.seed(42);cv2.setRNGSeed(42);cv2.setNumThreads(1)
        K=dict(C=np.zeros(3),A=np.array([0.,0.,1.]),H=np.array([610.17784,0,512.]),V=np.array([0,610.17784,512.]))
        vo=ImprovedVisualSLAM(K,dict(K,C=np.array([310.,0,0])),output_dir=folder,triangulation_backend='manual')
        vo.visualization_system.save_stereo_matches=lambda *a,**k:None
        vo.visualization_system.save_temporal_matches=lambda *a,**k:None
        # Same bounded extraction cache in VO and mapping modes.
        extract=vo.extract_features;cache=OrderedDict()
        def cached(image):
            key=hashlib.sha256(image.tobytes()).digest()
            if key not in cache:
                cache[key]=extract(image)
                if len(cache)>4:cache.popitem(last=False)
            else:cache.move_to_end(key)
            return cache[key]
        vo.extract_features=cached
        pipeline=StereoMappingPipeline(vo,config=config,backend=LocalBundleAdjuster()) if args.mode!='vo' else None
        shadow=None;shadow_maps=[];records=[];rss=[]
        for i in range(plan['start'],plan['start']+plan['count']):
            paths=[files[i],dataset/'image1/color'/files[i].name,files[i+1],dataset/'image1/color'/files[i+1].name]
            images=[cv2.imread(str(f),0) for f in paths]
            if any(im is None for im in images):raise ValueError('Unreadable stereo input')
            info=dict(frame_t_number=int(files[i].stem),frame_t1_number=int(files[i+1].stem),
                frame_t_timestamp_ns=int(files[i].stem),frame_t1_timestamp_ns=int(files[i+1].stem))
            start=time.perf_counter()
            if pipeline:combined=pipeline.process_frame_pair(*images,frame_info=info);v=combined['vo'];mapped=combined['mapping']
            else:v=vo.process_frame_pair(*images,frame_info=info);mapped=None
            seconds=time.perf_counter()-start;control=None
            for estimate in v.get('pose_comparison',{}).values():
                if estimate['summary'].get('status')!='success':
                    estimate['translation']=estimate['rotation']=None
            if pipeline and v['success']:
                if shadow is None or shadow.segment_id!=v['segment_id'] or shadow.last_image_id!=v['source_frame_id']:
                    shadow=LocalMap(StereoRig.from_cahv(vo.left_camera,vo.right_camera),v['segment_id']);shadow_maps.append(shadow)
                control=shadow.consume(v['source_frame_id'],v['target_frame_id'],v['source_timestamp_ns'],v['target_timestamp_ns'],
                    v['transformation_matrix'],v['mapping_tracks'])
                assert np.allclose(control['pose'],v['current_pose'],atol=1e-8)
            elif pipeline:shadow=None
            record=dict(index=i,frame_info=info,success=v['success'],status=v['status'],segment_id=v.get('segment_id'),
                vo_pose=v.get('current_pose'),vo_increment=v.get('transformation_matrix'),mapping=mapped,no_ba_map=control,
                seconds=seconds,pose_comparison=v.get('pose_comparison'),
                image_sha256={str(f.relative_to(dataset)):hashlib.sha256(f.read_bytes()).hexdigest() for f in paths})
            if process:
                mem=process.memory_info();rss.append(mem.rss);record['rss_bytes']=mem.rss
                record['process_peak_wset_bytes']=getattr(mem,'peak_wset',None)
            elif sys.platform=='win32':
                working,peak=windows_memory_info();rss.append(working)
                record.update(rss_bytes=working,process_peak_wset_bytes=peak)
            # Retain actual observations for reproducible backend-only replay.
            record['mapping_tracks']=v.get('mapping_tracks',[])
            (folder/f'{i:04d}.json').write_text(json.dumps(record,default=encode,indent=2,allow_nan=False))
            records.append({k:val for k,val in record.items() if k not in ('mapping_tracks','pose_comparison')})
            print('MAPPING',plan['name'],i-plan['start']+1,'/',plan['count'],mapped and mapped['ba']['status'],flush=True)
        maps=[]
        if pipeline:
            for m in pipeline.maps:
                maps.append(dict(segment_id=m.segment_id,keyframes=m.keyframes,landmarks=m.landmarks,
                    active_window=list(m.window),frames=m.frame_poses(),optimizations=m.optimizations))
        summary=dict(plan=plan,mode=args.mode,records=records,vo_records=getattr(vo,'pose_records',[]),maps=maps,
            shadow_frames=[r for m in shadow_maps for r in m.frame_poses()],max_sampled_rss_bytes=max(rss) if rss else None)
        (folder/'summary.json').write_text(json.dumps(summary,default=encode,indent=2,allow_nan=False))


if __name__=='__main__':main()
