"""Read-only instrumentation of frozen VO; cache geometry for offline diagnosis.

No ground truth/depth is read here. Wrappers forward identical arguments and
return original results without consuming random numbers. Arrays are written
after each pair, and source/config/runtime hashes are saved at launch.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import cv2


def encode(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    raise TypeError(type(x).__name__)


def main():
    p=argparse.ArgumentParser()
    for name in ('source','dataset','plan','output'):p.add_argument('--'+name,required=True)
    p.add_argument('--feature-cache', action='store_true', help='Bounded deterministic extraction cache; no matching or pose caching')
    args=p.parse_args();source=Path(args.source).resolve();out=Path(args.output)
    out.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(source))
    from visual_slam.slam_core import ImprovedVisualSLAM
    import scipy,platform
    manifest=dict(arguments=vars(args),source_sha256={str(f.relative_to(source)):hashlib.sha256(f.read_bytes()).hexdigest()
        for f in (source/'visual_slam').rglob('*.py')},runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        runtime=dict(python=platform.python_version(),numpy=np.__version__,opencv=cv2.__version__,scipy=scipy.__version__),
        seed=42,opencv_threads=1,backend='manual',graph_optimization=False,loop_closure=False)
    (out/'provenance.json').write_text(json.dumps(manifest,indent=2))
    dataset=Path(args.dataset)
    files=sorted((dataset/'image0/color').glob('*.png'),key=lambda f:int(f.stem))
    calibration=dict(C=np.zeros(3),A=np.array([0.,0.,1.]),H=np.array([610.17784,0,512.]),V=np.array([0,610.17784,512.]))
    for plan in json.loads(Path(args.plan).read_text()):
        folder=out/plan['name'];folder.mkdir()
        np.random.seed(42);cv2.setRNGSeed(42);cv2.setNumThreads(1)
        core=ImprovedVisualSLAM(calibration,dict(calibration,C=np.array([310.,0.,0.])),output_dir=folder,triangulation_backend='manual')
        if args.feature_cache:
            from collections import OrderedDict
            feature_cache = OrderedDict()
            extract = core.extract_features
            def cached_extract(image):
                key = (image.shape, image.dtype.str, hashlib.sha256(image.tobytes()).digest())
                if key not in feature_cache:
                    feature_cache[key] = extract(image)
                    if len(feature_cache) > 4:
                        feature_cache.popitem(last=False)
                else:
                    feature_cache.move_to_end(key)
                return feature_cache[key]
            core.extract_features = cached_extract
        core.visualization_system.save_stereo_matches=lambda *a,**k:None
        core.visualization_system.save_temporal_matches=lambda *a,**k:None
        state={}
        def wrap(obj,name,label,capture=None):
            original=getattr(obj,name)
            def call(*a,**kw):
                start=time.perf_counter();result=original(*a,**kw);duration=time.perf_counter()-start
                index=len(state['timings'].setdefault(label,[]));state['timings'][label].append(duration)
                if capture is not None:capture(a,result,index)
                return result
            setattr(obj,name,call)
        def features(a,r,n):state['arrays'][f'features_{n}_uv']=np.array([k.pt for k in r[0]])
        def stereo(a,r,n):
            state['arrays'][f'stereo_{n}_uv_left']=np.array([a[0][i].pt for i,j in r])
            state['arrays'][f'stereo_{n}_uv_right']=np.array([a[2][j].pt for i,j in r])
        def triangulated(a,r,n):
            state['arrays'][f'tri_{n}_xyz_mm']=np.asarray(r[0])
            state['arrays'][f'tri_{n}_uv_left']=np.array([a[0][i].pt for i,j in r[1]])
            state['arrays'][f'tri_{n}_uv_right']=np.array([a[1][j].pt for i,j in r[1]])
        def correspondence(a,r,n):
            for key,values in [('corr_xyz0_mm',r[0]),('corr_xyz1_mm',r[1])]:state['arrays'][key]=np.array(values)
            for side in (0,1):
                state['arrays'][f'corr_uv{side}']=np.array([x['kp_t_pt' if side==0 else 'kp_t1_pt'] for x in r[2]])
        def stage3(a,r,n):
            state['stage2_indices']=list(a[1]);state['stage3_indices']=list(r)
            state['arrays']['stage2_xyz0_mm']=np.array([a[0][i][0] for i in a[1]])
            state['arrays']['stage2_xyz1_mm']=np.array([a[0][i][1] for i in a[1]])
            state['arrays']['stage3_kept']=np.array([i in set(r) for i in a[1]],dtype=bool)
        def validation(a,r,n):
            if 'stage2_indices' in state:
                for side in (0,1):
                    state['arrays'][f'stage2_uv{side}']=np.array([a[1][i]['kp_t_pt' if side==0 else 'kp_t1_pt'] for i in state['stage2_indices']])
        wrap(core,'extract_features','feature_extraction',features)
        wrap(core,'match_stereo_features','stereo_matching',stereo)
        wrap(core,'triangulate_stereo_points','triangulation',triangulated)
        wrap(core.temporal_matcher,'match_temporal_features_smart','temporal_matching')
        wrap(core.temporal_matcher,'_distance_based_filtering','temporal_descriptor_fallback')
        wrap(core.correspondence_finder,'find_3d_correspondences','correspondence_validation',correspondence)
        wrap(core.correspondence_finder,'_remove_statistical_outliers_by_indices','stage3',stage3)
        wrap(core.correspondence_finder,'_validate_correspondences_complete_3stage','validation_all',validation)
        wrap(core,'estimate_pose_change_robust','kabsch')
        wrap(core,'estimate_pose_change_pnp','pnp')
        records=[]
        for index in range(plan['start'],plan['start']+plan['count']):
            state.clear();state.update(arrays={},timings={})
            paths=[files[index],dataset/'image1/color'/files[index].name,
                   files[index+1],dataset/'image1/color'/files[index+1].name]
            start=time.perf_counter();images=[cv2.imread(str(p),cv2.IMREAD_GRAYSCALE) for p in paths]
            if any(im is None for im in images):raise ValueError('Unreadable image')
            load_s=time.perf_counter()-start
            info=dict(frame_t_number=int(files[index].stem),frame_t1_number=int(files[index+1].stem),
                frame_t_timestamp_ns=int(files[index].stem),frame_t1_timestamp_ns=int(files[index+1].stem))
            start=time.perf_counter();result=core.process_frame_pair(*images,frame_info=info);wall=time.perf_counter()-start
            comparison=result.get('pose_comparison',{})
            for value in comparison.values():
                if value['summary']['status']!='success':value['translation']=value['rotation']=None
            record=dict(index=index,frame_info=info,success=result['success'],status=result['status'],
                comparison=comparison,pose=result.get('current_pose'),chosen_method=result.get('chosen_method'),
                segment_id=result.get('segment_id'),timings=state['timings'],frontend_wall_s=wall,image_load_s=load_s,
                image_sha256={str(p.relative_to(dataset)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
            np.savez_compressed(folder/f'{index:04d}.npz',**state['arrays'])
            (folder/f'{index:04d}.json').write_text(json.dumps(record,default=encode,indent=2,allow_nan=False))
            records.append({k:v for k,v in record.items() if k!='comparison'})
            print(f'CAPTURE {plan["name"]} {index-plan["start"]+1}/{plan["count"]}',flush=True)
        (folder/'summary.json').write_text(json.dumps(dict(plan=plan,records=records),default=encode,indent=2))


if __name__=='__main__':main()
