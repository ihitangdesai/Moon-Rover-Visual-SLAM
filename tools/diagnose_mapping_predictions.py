"""Prospective paired map predictions: current pixels never enter prior BA."""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from visual_slam.local_mapping import LocalMap,StereoRig,StereoTrack
from visual_slam.local_ba import LocalBundleAdjuster
from tools.run_local_mapping import encode


def prior_associations(m,tracks):
    """Source-only identity association; no target-pixel residual selection."""
    prior=[(lm,uv) for lm,uv in m.previous_tracks.values() if m.landmarks[lm].state=='active']
    if not prior:return {}
    ids=np.array([x[0] for x in prior]);pixels=np.array([x[1] for x in prior])
    matches={};used=set();accepted=[]
    for i,t in enumerate(tracks):
        candidates=set(ids[np.all(np.linalg.norm(pixels-t.source_pixels,axis=2)<m.config.duplicate_pixels,axis=1)])
        if len(candidates)!=1:continue
        lm=next(iter(candidates))
        if lm in used or m._duplicate(t.source_pixels,accepted):continue
        matches[i]=int(lm);used.add(lm);accepted.append(t.source_pixels)
    return matches


def paired_predictions(maps,tracks,increment):
    associations=[prior_associations(m,tracks) for m in maps]
    common=sorted(set.intersection(*(set(a) for a in associations)))
    values=[]
    for i in common:
        row={'track_index':i,'source_feature':tracks[i].source_feature,'target_feature':tracks[i].target_feature,'errors_px':[]}
        for m,a in zip(maps,associations):
            try:e=m.rig.project(m.current_pose@increment,m.landmarks[a[i]].position)-tracks[i].target_pixels
            except ValueError:e=None
            row['errors_px'].append(None if e is None else e.tolist())
        values.append(row)
    return values


def main():
    p=argparse.ArgumentParser();p.add_argument('--captures',nargs='+',required=True);p.add_argument('--output',required=True)
    args=p.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    K=np.array([[610.17784,0,512],[0,610.17784,512],[0,0,1.]])
    E=np.eye(4);E[0,3]=.31;rig=StereoRig(K,K.copy(),E);report={}
    for root in args.captures:
        for folder in sorted(Path(root).iterdir()):
            if not (folder/'summary.json').exists():continue
            maps=[LocalMap(rig,0),LocalMap(rig,0)];rows=[]
            for f in sorted(folder.glob('[0-9]*.json')):
                r=json.loads(f.read_text());info=r['frame_info']
                if not r['success']:
                    maps=[LocalMap(rig,r.get('segment_id',0)),LocalMap(rig,r.get('segment_id',0))];continue
                tracks=[StereoTrack(**{k:np.asarray(v) if isinstance(v,list) else v for k,v in t.items()}) for t in r['mapping_tracks']]
                tracks,_=maps[0]._validated_tracks(tracks);D=np.array(r['vo_increment'])
                predicted=paired_predictions(maps,tracks,D)
                results=[m.consume(info['frame_t_number'],info['frame_t1_number'],info['frame_t_timestamp_ns'],info['frame_t1_timestamp_ns'],D,tracks,LocalBundleAdjuster() if j==0 else None) for j,m in enumerate(maps)]
                rows.append(dict(index=r['index'],predictions=predicted,mapping=results[0],no_ba=results[1]))
            all_e=[x['errors_px'] for r in rows for x in r['predictions'] if all(e is not None for e in x['errors_px'])]
            errors=np.array(all_e);norms=np.linalg.norm(errors,axis=3) if len(errors) else np.empty((0,2,2))
            report[folder.name]=dict(paired_points=len(errors),median_px=np.median(norms,axis=(0,2)).tolist(),rms_px=np.sqrt(np.mean(norms**2,axis=(0,2))).tolist(),order=['phase4a_ba','no_ba'],rows=rows)
            print(folder.name,report[folder.name]['paired_points'],report[folder.name]['median_px'],flush=True)
    (out/'predictions.json').write_text(json.dumps(report,default=encode,allow_nan=False,indent=2))


if __name__=='__main__':main()
