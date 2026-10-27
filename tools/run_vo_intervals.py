"""Stream predeclared intervals through either checkpoint or current VO.

No GT enters the estimator. Use the same old Python runtime for both branches.
Visualization writes are disabled equally; feature/estimator code is unchanged.
"""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
import cv2
import hashlib


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--checkpoint', action='store_true')
    args = parser.parse_args()
    sys.path.insert(0, str(Path(args.source).resolve()))
    import visual_slam
    from visual_slam.slam_core import ImprovedVisualSLAM
    from visual_slam.evaluation import load_ground_truth, write_evaluation_bundle
    # Historical code auto-selects backend: run it only in a GTSAM-free runtime.
    if args.checkpoint and visual_slam.GTSAM_AVAILABLE:
        raise RuntimeError('Phase 3A comparison requires a GTSAM-free runtime')
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    # Capture source bytes before running, rather than hashing a working tree
    # which might be edited while a long experiment is in progress.
    source_root = Path(args.source).resolve()
    (output/'launch_provenance.json').write_text(json.dumps(dict(
        arguments=vars(args), source_sha256={str(p.relative_to(source_root)):
        hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted((source_root/'visual_slam').rglob('*.py'))},
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2))
    dataset = Path(args.dataset)
    left = sorted((dataset/'image0/color').glob('*.png'), key=lambda p:int(p.stem))
    right = {int(p.stem):p for p in (dataset/'image1/color').glob('*.png')}
    if any(int(p.stem) not in right for p in left):
        raise ValueError('Unpaired stereo input')
    gt, stamps = load_ground_truth(dataset/'gt.txt')
    f = 610.17784
    lc = dict(C=np.zeros(3), A=np.array([0.,0.,1.]), H=np.array([f,0.,512.]), V=np.array([0.,f,512.]))
    rc = dict(lc, C=np.array([310.,0.,0.]))
    for interval in json.loads(Path(args.plan).read_text()):
        folder = output/interval['name']
        folder.mkdir()
        np.random.seed(42)
        cv2.setRNGSeed(42)
        cv2.setNumThreads(1)
        kwargs = {} if args.checkpoint else {'triangulation_backend':'manual'}
        slam = ImprovedVisualSLAM(lc,rc,output_dir=folder,**kwargs)
        slam.visualization_system.save_stereo_matches = lambda *a,**kw: None
        slam.visualization_system.save_temporal_matches = lambda *a,**kw: None
        attempts, comparisons = [], []
        start = time.monotonic()
        for i in range(interval['start'], interval['start']+interval['count']):
            paths = [left[i],right[int(left[i].stem)],left[i+1],right[int(left[i+1].stem)]]
            images = [cv2.imread(str(p),cv2.IMREAD_GRAYSCALE) for p in paths]
            if any(im is None for im in images):
                raise RuntimeError(f'Unreadable image at index {i}')
            info = dict(frame_t_number=int(left[i].stem),frame_t1_number=int(left[i+1].stem),
                        frame_t_timestamp_ns=int(left[i].stem),frame_t1_timestamp_ns=int(left[i+1].stem))
            result = slam.process_frame_pair(*images,frame_info=info)
            keep = ('success','status','source_frame_id','target_frame_id','source_timestamp_ns',
                'target_timestamp_ns','segment_id','connected_to_initial','chosen_method',
                'pose_estimation_summary','error','translation_magnitude_m','rotation_angle_deg')
            attempts.append({k:result.get(k) for k in keep})
            comparisons.append(dict(index=i,frame_info=info,comparison=result.get('pose_comparison')))
            print(f'INTERVAL {interval["name"]} {i-interval["start"]+1}/{interval["count"]}',flush=True)
            del result, images
        report = write_evaluation_bundle(folder,slam,attempts,gt,stamps,
            metadata=dict(interval=interval,source_root=str(Path(args.source).resolve()),
                dataset=str(dataset),triangulation_backend='manual',loop_closure=False,
                graph_optimization=False,numpy_seed=42,opencv_seed=42,opencv_threads=1,
                visualization_disabled=True,elapsed_s=time.monotonic()-start))
        def encode(value):
            if isinstance(value,np.ndarray):return value.tolist()
            if isinstance(value,np.generic):return value.item()
            raise TypeError(type(value).__name__)
        # Failure motion arrays are NaN: retain statuses but serialize absent
        # estimates as null, not invalid JSON or a successful identity.
        for item in comparisons:
            for value in (item['comparison'] or {}).values():
                if value.get('summary',{}).get('status') != 'success':
                    value['translation']=value['rotation']=None
        (folder/'estimator_comparison.json').write_text(json.dumps(comparisons,default=encode,indent=2,allow_nan=False))
        print('DONE',interval['name'],report['successful_estimates'],report['attempts'],flush=True)


if __name__ == '__main__':
    main()
