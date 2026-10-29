"""Bounded frozen-VO temporal/zero/image-warp probes; never loads GT or depth."""
import argparse,hashlib,json,platform,shutil,sys,time
from collections import OrderedDict
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from visual_slam.slam_core import ImprovedVisualSLAM
from tools.run_local_mapping import encode,windows_memory_info


def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--output',required=True);a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    repo=Path(__file__).resolve().parents[1];dataset=Path(a.dataset);files=sorted((dataset/'image0/color').glob('*.png'),key=lambda f:int(f.stem));jobs=[]
    for label,start in [('static',13),('moving',797)]:
        jobs.append(dict(name=label+'_consecutive',source=start,target=start+1,kind='real'))
        for gap,offsets in [(2,[0,2,4,6]),(4,[0,4]),(8,[0])]:
            for offset in offsets:jobs.append(dict(name=f'{label}_gap{gap}_{offset}',source=start+offset,target=start+offset+gap,kind='real'))
        for gap in [1,2,8]:jobs.append(dict(name=f'{label}_reverse{gap}',source=start+gap,target=start,kind='reverse'))
        jobs.append(dict(name=label+'_zero',source=start,target=start,kind='zero'))
    for name,shift in [('xplus',[.125,0]),('xminus',[-.125,0]),('yplus',[0,.125])]:jobs.append(dict(name='warp_'+name,source=13,target=13,kind='warp',shift_px=shift))
    (out/'plan.json').write_text(json.dumps(jobs,indent=2));shutil.copyfile(repo/'PHASE5A_PLAN.md',out/'PHASE5A_PLAN.md')
    shutil.copytree(repo/'visual_slam',out/'source/visual_slam',ignore=shutil.ignore_patterns('__pycache__'))
    (out/'provenance.json').write_text(json.dumps(dict(source_checkpoint='020cf59',source_sha256={str(f.relative_to(repo)):hashlib.sha256(f.read_bytes()).hexdigest() for f in (repo/'visual_slam').glob('*.py')},runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),python=platform.python_version(),numpy=np.__version__,opencv=cv2.__version__,seed_per_call=42,opencv_threads=1,manual_triangulation=True,graph_optimization=False,loop_closure=False,warp='INTER_LINEAR BORDER_REFLECT_101 equally both target cameras; pixel motion not 3D truth'),indent=2))
    cache=OrderedDict();cache_dir=out/'features';cache_dir.mkdir();records=[];cv2.setNumThreads(1)
    for job in jobs:
        folder=out/job['name'];folder.mkdir();np.random.seed(42);cv2.setRNGSeed(42)
        K=dict(C=np.zeros(3),A=np.array([0.,0.,1.]),H=np.array([610.17784,0,512.]),V=np.array([0,610.17784,512.]))
        core=ImprovedVisualSLAM(K,dict(K,C=np.array([310.,0,0])),output_dir=folder,triangulation_backend='manual')
        core.visualization_system.save_stereo_matches=lambda *x,**kw:None;core.visualization_system.save_temporal_matches=lambda *x,**kw:None
        extract=core.extract_features
        def cached(image):
            key=hashlib.sha256(image.tobytes()).hexdigest();path=cache_dir/(key+'.npz')
            if key not in cache:
                if path.exists():
                    with np.load(path) as z:
                        kp=[cv2.KeyPoint(float(x),float(y),float(size),float(angle),float(response),int(octave),int(class_id)) for x,y,size,angle,response,octave,class_id in z['keypoints']];desc=z['descriptors'].copy()
                else:
                    kp,desc=extract(image);np.savez_compressed(path,keypoints=np.array([[*k.pt,k.size,k.angle,k.response,k.octave,k.class_id] for k in kp]),descriptors=desc)
                cache[key]=(kp,desc)
                if len(cache)>4:cache.popitem(last=False)
            cache.move_to_end(key);return cache[key]
        core.extract_features=cached;arrays={};state={}
        original_initial=core.temporal_matcher._initial_temporal_matching
        def initial(*args):
            matches=original_initial(*args);state['initial_matches']=[(m.queryIdx,m.trainIdx) for m in matches];return matches
        core.temporal_matcher._initial_temporal_matching=initial
        original_temporal=core.temporal_matcher.match_temporal_features_smart
        def temporal(*args):
            result=original_temporal(*args)
            for label,matches in [('raw',state['initial_matches']),('temporal',[(m.queryIdx,m.trainIdx) for m in result])]:
                arrays[label+'_source_uv']=np.array([args[0][i].pt for i,j in matches]);arrays[label+'_target_uv']=np.array([args[2][j].pt for i,j in matches])
            return result
        core.temporal_matcher.match_temporal_features_smart=temporal
        original_pnp=core.estimate_pose_change_pnp
        def pnp(*args):
            result=original_pnp(*args);arrays['pnp_object_m']=np.array(args[0])/1000.;arrays['pnp_source_uv']=np.array([v['kp_t_pt'] for v in args[1]]);arrays['pnp_target_uv']=np.array([v['kp_t1_pt'] for v in args[1]]);arrays['pnp_inliers']=np.array(result[2].get('inlier_indices',[]),dtype=int);return result
        core.estimate_pose_change_pnp=pnp
        paths=[files[job['source']],dataset/'image1/color'/files[job['source']].name,files[job['target']],dataset/'image1/color'/files[job['target']].name];images=[cv2.imread(str(f),0) for f in paths]
        if any(im is None for im in images):raise ValueError('Missing image')
        if job['kind']=='warp':
            M=np.array([[1.,0.,job['shift_px'][0]],[0.,1.,job['shift_px'][1]]]);images[2:]=[cv2.warpAffine(im,M,(im.shape[1],im.shape[0]),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101) for im in images[2:]]
        actual=[int(files[job[x]].stem) for x in ['source','target']];synthetic=job['kind']!='real'
        info=dict(frame_t_number=actual[0],frame_t1_number=actual[1] if not synthetic else actual[0]+1,frame_t_timestamp_ns=actual[0] if not synthetic else 0,frame_t1_timestamp_ns=actual[1] if not synthetic else 1)
        start=time.perf_counter();r=core.process_frame_pair(*images,frame_info=info);elapsed=time.perf_counter()-start
        comparison=r.get('pose_comparison',{})
        for value in comparison.values():
            value['summary'].pop('inlier_indices',None)
            if value['summary']['status']!='success':value['translation']=value['rotation']=None
        record=dict(job=job,actual_image_ids=actual,processing_frame_info=info,synthetic_processing_identity=synthetic,success=r['success'],status=r['status'],chosen_method=r.get('chosen_method'),increment=r.get('transformation_matrix'),comparison=comparison,seconds=elapsed,memory=windows_memory_info(),image_sha256={str(f.relative_to(dataset)):hashlib.sha256(f.read_bytes()).hexdigest() for f in paths},input_gray_sha256=[hashlib.sha256(im.tobytes()).hexdigest() for im in images])
        np.savez_compressed(folder/'measurements.npz',**arrays);(folder/'result.json').write_text(json.dumps(record,default=encode,indent=2,allow_nan=False));records.append(record)
        print('PHASE5A',len(records),'/',len(jobs),job['name'],r['status'],flush=True)
    (out/'summary.json').write_text(json.dumps(records,default=encode,indent=2,allow_nan=False))


if __name__=='__main__':main()
