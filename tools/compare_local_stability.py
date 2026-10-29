"""Frozen A/B/C/D/E measurement comparisons; no GT input, paired predictions."""
import argparse,hashlib,json,shutil,sys,time
from pathlib import Path
from dataclasses import asdict
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from visual_slam.local_mapping import LocalMap,MapConfig,StereoRig,StereoTrack
from visual_slam.local_ba import LocalBundleAdjuster
from tools.run_local_mapping import encode,windows_memory_info
from tools.diagnose_mapping_predictions import paired_predictions


def policy_config(policy):
    return MapConfig(map_tracking=policy!='phase4a',balanced_seeding=policy not in ('phase4a','tracking'),
        geometric_keyframes=policy not in ('phase4a','tracking','phase4c_original_keyframes'),
        stable_lifecycle=policy in ('lifecycle','phase4c','phase4c_original_keyframes'),
        information_guard=policy in ('information','phase4c','phase4c_original_keyframes'))


def main():
    p=argparse.ArgumentParser();p.add_argument('--captures',nargs='+',required=True);p.add_argument('--output',required=True)
    p.add_argument('--intervals',nargs='+');p.add_argument('--policies',nargs='+',default=['phase4a','tracking','phase4b','phase4c'],choices=['phase4a','tracking','phase4b','lifecycle','information','phase4c','phase4c_original_keyframes'])
    args=p.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=False);root=Path(__file__).resolve().parents[1]
    configs={k:policy_config(k) for k in args.policies};cv2.setNumThreads(1);np.random.seed(42)
    shutil.copytree(root/'visual_slam',out/'source'/'visual_slam',ignore=shutil.ignore_patterns('__pycache__'))
    (out/'provenance.json').write_text(json.dumps(dict(arguments=vars(args),configurations={k:asdict(c) for k,c in configs.items()},
        source_sha256={str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest() for f in (root/'visual_slam').glob('*.py')},runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2))
    K=np.array([[610.17784,0,512],[0,610.17784,512],[0,0,1.]]);E=np.eye(4);E[0,3]=.31;rig=StereoRig(K,K.copy(),E)
    memory=[]
    for capture in args.captures:
        for folder in sorted(Path(capture).iterdir()):
            if not (folder/'summary.json').exists() or (args.intervals and folder.name not in args.intervals):continue
            original=json.loads((folder/'summary.json').read_text());current={};maps={k:[] for k in configs};records={k:[] for k in configs}
            for f in sorted(folder.glob('[0-9]*.json')):
                r=json.loads(f.read_text());info=r['frame_info'];source=info['frame_t_number'];target=info['frame_t1_number']
                if not r['success']:
                    current={}
                    for k in configs:records[k].append({a:v for a,v in r.items() if a not in ('mapping_tracks','pose_comparison')})
                    continue
                for k in configs:
                    if k not in current or current[k].segment_id!=r['segment_id'] or current[k].last_image_id!=source:
                        current[k]=LocalMap(rig,r['segment_id'],configs[k]);maps[k].append(current[k])
                tracks=[StereoTrack(**{k:np.array(v) if isinstance(v,list) else v for k,v in t.items()}) for t in r['mapping_tracks']];D=np.array(r['vo_increment'])
                predictions={k:{ref:paired_predictions([current[k],current[ref]],tracks,D) for ref in ('phase4a','tracking','phase4b') if ref in current and (ref=='phase4a' or k=='phase4c')} for k in current}
                call=(source,target,info['frame_t_timestamp_ns'],info['frame_t1_timestamp_ns'],D,tracks)
                for k,m in current.items():
                    start=time.perf_counter();result=m.consume(*call,backend=LocalBundleAdjuster());seconds=time.perf_counter()-start
                    record={a:r[a] for a in ('index','frame_info','success','status','segment_id','vo_pose','vo_increment','seconds')}
                    record.update(mapping=result,mapping_replay_seconds=seconds,prospective_by_control=predictions[k]);records[k].append(record)
                if sys.platform=='win32':memory.append(windows_memory_info())
            for k in configs:
                dest=out/k/folder.name;dest.mkdir(parents=True)
                summary=dict(plan=original['plan'],policy=k,capture_source=str(folder),records=records[k],vo_records=original['vo_records'],
                    maps=[dict(segment_id=m.segment_id,keyframes=m.keyframes,landmarks=m.landmarks,active_window=list(m.window),frames=m.frame_poses(),optimizations=m.optimizations) for m in maps[k]])
                (dest/'summary.json').write_text(json.dumps(summary,default=encode,indent=2,allow_nan=False))
                print(folder.name,k,'pairs',len(records[k]),'map',sum(r.get('mapping',{}).get('map_tracking',{}).get('accepted',False) for r in records[k]),flush=True)
    (out/'memory.json').write_text(json.dumps(dict(scope='whole sequential multi-policy replay process, not per-policy',max_sampled_working_set=max([x[0] for x in memory],default=None),peak_working_set=max([x[1] for x in memory],default=None)),indent=2))


if __name__=='__main__':main()
