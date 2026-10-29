"""Replay final map/backend code on saved, unchanged real-image VO observations."""
import argparse,hashlib,json,sys,time,shutil
from pathlib import Path
from dataclasses import asdict
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from visual_slam.local_mapping import StereoRig,StereoTrack,LocalMap,MapConfig
from visual_slam.local_ba import LocalBundleAdjuster
from tools.run_local_mapping import encode
from tools.diagnose_mapping_predictions import paired_predictions


def main():
    p=argparse.ArgumentParser();p.add_argument('--captures',required=True,nargs='+');p.add_argument('--output',required=True)
    p.add_argument('--policy',choices=('phase4a','tracking','quality','balanced','keyframes','phase4b'),default='phase4a')
    p.add_argument('--intervals',nargs='+',help='Optional named intervals for diagnostic-only ablations')
    args=p.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=False);root=Path(__file__).resolve().parents[1]
    config=MapConfig(map_tracking=args.policy in ('tracking','phase4b'),balanced_seeding=args.policy in ('balanced','quality','phase4b'),geometric_keyframes=args.policy in ('keyframes','quality','phase4b'))
    shutil.copytree(root/'visual_slam',out/'source'/'visual_slam',ignore=shutil.ignore_patterns('__pycache__'))
    (out/'provenance.json').write_text(json.dumps(dict(arguments=vars(args),config=asdict(config),prediction_order=['candidate','phase4a','no_ba'],
        source_sha256={str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest() for f in (root/'visual_slam').glob('*.py')}),indent=2))
    K=np.array([[610.17784,0,512],[0,610.17784,512],[0,0,1.]])
    E=np.eye(4);E[0,3]=.31;rig=StereoRig(K,K.copy(),E)
    for capture in args.captures:
        for folder in sorted(Path(capture).iterdir()):
            if not folder.is_dir() or not (folder/'summary.json').exists():continue
            if args.intervals and folder.name not in args.intervals:continue
            original=json.loads((folder/'summary.json').read_text());dest=out/folder.name;dest.mkdir()
            maps=[];shadows=[];references=[];current=None;shadow=None;reference=None;records=[]
            for f in sorted(folder.glob('[0-9]*.json')):
                r=json.loads(f.read_text());info=r['frame_info'];source=info['frame_t_number'];target=info['frame_t1_number']
                if not r['success']:
                    current=shadow=reference=None;records.append(r);continue
                if current is None or current.segment_id!=r['segment_id'] or current.last_image_id!=source:
                    current=LocalMap(rig,r['segment_id'],config);shadow=LocalMap(rig,r['segment_id']);reference=LocalMap(rig,r['segment_id']);maps.append(current);shadows.append(shadow);references.append(reference)
                tracks=[StereoTrack(**{k:np.array(v) if isinstance(v,list) else v for k,v in t.items()}) for t in r['mapping_tracks']]
                args_pair=(source,target,info['frame_t_timestamp_ns'],info['frame_t1_timestamp_ns'],np.array(r['vo_increment']),tracks)
                predictions=paired_predictions([current,reference,shadow],tracks,np.array(r['vo_increment']))
                start=time.perf_counter();mapped=current.consume(*args_pair,backend=LocalBundleAdjuster());seconds=time.perf_counter()-start
                reference_result=reference.consume(*args_pair,backend=LocalBundleAdjuster())
                control=shadow.consume(*args_pair);assert np.allclose(control['pose'],r['vo_pose'],atol=1e-8)
                r.update(mapping=mapped,no_ba_map=control,phase4a=reference_result,prospective_predictions=predictions,mapping_replay_seconds=seconds)
                r.pop('mapping_tracks',None);r.pop('pose_comparison',None)
                records.append(r)
            summary=dict(plan=original['plan'],mode='mapping_replay',policy=args.policy,capture_source=str(folder),records=records,
                vo_records=original['vo_records'],maps=[dict(segment_id=m.segment_id,keyframes=m.keyframes,landmarks=m.landmarks,
                    active_window=list(m.window),frames=m.frame_poses(),optimizations=m.optimizations) for m in maps],
                shadow_frames=[r for m in shadows for r in m.frame_poses()],max_sampled_rss_bytes=original['max_sampled_rss_bytes'])
            summary['phase4a_frames']=[r for m in references for r in m.frame_poses()]
            (dest/'summary.json').write_text(json.dumps(summary,default=encode,indent=2,allow_nan=False))
            print('REPLAY',folder.name,len(records),flush=True)


if __name__=='__main__':main()
