"""Report local-map structure and camera/invariant diagnostics, never body ATE."""
import argparse,csv,json,sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from visual_slam.evaluation import load_ground_truth,associate_timestamps
from tools.analyze_frontend_capture import rotation_stats,quantiles


def trajectory_metrics(poses):
    poses=np.asarray(poses);D=np.linalg.inv(poses[:-1])@poses[1:]
    return dict(path_m=float(np.linalg.norm(np.diff(poses[:,:3,3],axis=0),axis=1).sum()),
        endpoint_m=float(np.linalg.norm(poses[-1,:3,3]-poses[0,:3,3])),rotation=rotation_stats(D[:,:3,:3]),
        step_translation_m=np.linalg.norm(D[:,:3,3],axis=1).tolist())


def main():
    p=argparse.ArgumentParser()
    for k in ('captures','dataset','output'):p.add_argument('--'+k,required=True)
    args=p.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    gt,ts=load_ground_truth(Path(args.dataset)/'gt.txt','tracked_to_reference');report={}
    for folder in sorted(Path(args.captures).iterdir()):
        if not folder.is_dir() or not (folder/'summary.json').exists():continue
        s=json.loads((folder/'summary.json').read_text());maps=s['maps'];records=s['records']
        optimizations=[r for m in maps for r in m['optimizations']];accepted=[r for r in optimizations if r['committed']]
        lm=[v for m in maps for v in m['landmarks'].values()]
        item=dict(attempts=len(records),tracking_failures=sum(not r['success'] for r in records),segments=len(maps),
            keyframes=sum(len(m['keyframes']) for m in maps),landmarks_created=len(lm),
            active_landmarks=sum(l['state']=='active' for l in lm),retired_landmarks=sum(l['state']=='retired' for l in lm),
            landmark_track_frames=quantiles([l['tracked_frames'] for l in lm]),
            landmarks_seen_at_least_three_frames=sum(l['tracked_frames']>=3 for l in lm),
            stereo_observations=sum(len(l['observations']) for l in lm),
            ba_attempts=len(optimizations),ba_commits=len(accepted),ba_status_counts={k:sum(r['status']==k for r in optimizations) for k in {r['status'] for r in optimizations}},
            ba_rms_before_px=quantiles([r['rms_before_px'] for r in accepted]),ba_rms_after_px=quantiles([r['rms_after_px'] for r in accepted]),
            ba_seconds=quantiles([r.get('seconds',np.nan) for r in optimizations]),
            mapping_only_replay_seconds=quantiles([r.get('mapping_replay_seconds',np.nan) for r in records]),
            original_image_pipeline_seconds=quantiles([r['seconds'] for r in records]),
            max_sampled_rss_bytes=s['max_sampled_rss_bytes'],
            max_graph_keyframes=max([r['keyframes'] for r in accepted],default=0),
            max_graph_landmarks=max([r['landmarks'] for r in accepted],default=0),
            prediction_before_gate_ba_px=quantiles([r['mapping'].get('prediction_residual_median_px',np.nan) for r in records if r.get('mapping') and r['mapping'].get('prediction_residual_median_px') is not None]),
            prediction_before_gate_no_ba_px=quantiles([r['no_ba_map'].get('prediction_residual_median_px',np.nan) for r in records if r.get('no_ba_map') and r['no_ba_map'].get('prediction_residual_median_px') is not None]),segments_metrics=[])
        counts={};seed_counts={}
        for record in records:
            for key,value in (record.get('mapping') or {}).get('association_counts',{}).items():
                if key=='seed_rejections':
                    for reason,n in value.items():seed_counts[reason]=seed_counts.get(reason,0)+n
                else:counts[key]=counts.get(key,0)+value
        item['association_event_counts']=counts
        item['seed_rejection_event_counts']=seed_counts
        rows=[]
        for m in maps:
            segment=m['segment_id'];frames=m['frames'];ids=[f['image_id'] for f in frames]
            vo={r['frame_id']:r for r in s['vo_records'] if r['segment_id']==segment}
            assert all(i in vo for i in ids)
            original=np.array([vo[i]['pose'] for i in ids]);mapped=np.array([f['pose'] for f in frames])
            gi=associate_timestamps([f['timestamp_ns'] for f in frames],ts);truth=np.array([gt[i] for i in gi])
            V=trajectory_metrics(original);M=trajectory_metrics(mapped);G=trajectory_metrics(truth)
            ga=np.linalg.norm(G['rotation']['per_step_local_rotvec_deg'],axis=1)
            for d in (V,M):d['angle_difference_rmse_deg_NOT_RPE']=float(np.sqrt(np.mean((np.linalg.norm(d['rotation']['per_step_local_rotvec_deg'],axis=1)-ga)**2)))
            item['segments_metrics'].append(dict(segment_id=segment,vo=V,local_ba=M,gt_body_own_origin=G,
                camera_position_change_m=quantiles(np.linalg.norm(mapped[:,:3,3]-original[:,:3,3],axis=1))))
            for n,(f,A,B) in enumerate(zip(frames,original,mapped)):
                row=dict(image_id=f['image_id'],timestamp_ns=f['timestamp_ns'],segment_id=segment)
                for label,T in [('vo',A),('local_ba',B)]:
                    row.update({f'{label}_t{i}{j}':float(T[i,j]) for i in range(4) for j in range(4)})
                rows.append(row)
            fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
            axes[0,0].plot(original[:,0,3],original[:,2,3],label='VO');axes[0,0].plot(mapped[:,0,3],mapped[:,2,3],label='local BA')
            axes[0,0].set(title='Camera-reference X/Z (not a body ground plane)',xlabel='X m',ylabel='Z m');axes[0,0].axis('equal')
            for label,data in [('VO',V),('local BA',M),('GT invariant angle',G)]:
                axes[0,1].plot(np.linalg.norm(data['rotation']['per_step_local_rotvec_deg'],axis=1),label=label)
                axes[1,0].plot(np.linalg.norm(data['rotation']['composed_rotvec_deg'],axis=1),label=label)
            axes[0,1].set(title='Per-step angle (not full rotational RPE)',xlabel='pair',ylabel='degrees')
            axes[1,0].set(title='Composed angle (not heading error)',xlabel='pair',ylabel='degrees')
            axes[1,1].plot([r['rms_before_px'] for r in accepted],label='before');axes[1,1].plot([r['rms_after_px'] for r in accepted],label='after')
            axes[1,1].set(title='BA training residual, accepted factors',xlabel='committed update',ylabel='stereo camera RMS px')
            for ax in axes.ravel():ax.legend();ax.grid(alpha=.2)
            fig.suptitle(folder.name+' — bounded local BA; no GT factors or mounting fit')
            fig.savefig(out/f'{folder.name}_segment{segment}.png',dpi=140);plt.close(fig)
        with (out/f'{folder.name}_poses.csv').open('w',newline='') as f:
            if rows:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
        report[folder.name]=item
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':main()
