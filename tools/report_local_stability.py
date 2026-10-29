"""Offline A-E metrics and coverage; GT never feeds the compared estimators."""
import argparse,csv,json,sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from visual_slam.evaluation import load_ground_truth,associate_timestamps
from tools.report_local_mapping import trajectory_metrics
from tools.analyze_frontend_capture import quantiles


def main():
    p=argparse.ArgumentParser();p.add_argument('--comparisons',nargs='+',required=True);p.add_argument('--dataset');p.add_argument('--output',required=True)
    p.add_argument('--reference-report',help='Reuse previously associated GT diagnostics, verifying identical interval/segment/image IDs; no dataset read')
    args=p.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    reference=json.loads(Path(args.reference_report).read_text()) if args.reference_report else None
    if reference is None:
        if not args.dataset:p.error('--dataset or --reference-report is required')
        gt,ts=load_ground_truth(Path(args.dataset)/'gt.txt','tracked_to_reference')
    report={};flat=[]
    labels={'vo':'A VO','phase4a':'B Phase4A','tracking':'C tracking only','phase4b':'D Phase4B combined','phase4c':'E Phase4C'}
    for root in args.comparisons:
        for mode in sorted(Path(root).iterdir()):
            if not mode.is_dir() or mode.name=='source':continue
            for folder in sorted(mode.iterdir()):
                if not (folder/'summary.json').exists():continue
                s=json.loads((folder/'summary.json').read_text());records=s['records'];maps=s['maps'];attempts=[r['mapping']['ba'] for r in records if r.get('mapping',{}).get('ba',{}).get('status') not in (None,'not_requested')]
                accepted=[r for r in attempts if r['committed']];lm=[l for m in maps for l in m['landmarks'].values()];track=[r['mapping']['map_tracking'] for r in records if r.get('mapping')]
                item=dict(pairs=len(records),vo_failures=sum(not r['success'] for r in records),map_accepted=sum(t['accepted'] for t in track),
                    map_reasons={str(reason):sum(t.get('reason',t['status'])==reason for t in track) for reason in {t.get('reason',t['status']) for t in track}},
                    keyframes=sum(len(m['keyframes']) for m in maps),landmarks_created=len(lm),active_graph_landmarks=sum(l['state']=='active' for l in lm),
                    landmarks_eligible=sum(l.get('tracking_state')=='eligible' for l in lm) if mode.name in ('lifecycle','phase4c','phase4c_original_keyframes') else None,
                    landmarks_dormant=sum(l.get('tracking_state')=='dormant' for l in lm) if mode.name in ('lifecycle','phase4c','phase4c_original_keyframes') else None,
                    landmarks_archived=sum(l['state']=='retired' for l in lm),
                    track_lengths=quantiles([l['tracked_frames'] for l in lm]),
                    stereo_observations=sum(len(l['observations']) for l in lm),ba_attempts=len(attempts),ba_commits=len(accepted),
                    ba_status={status:sum(r['status']==status for r in attempts) for status in {r['status'] for r in attempts}},
                    useful_tracks=quantiles([r['mapping']['tracked_landmarks'] for r in records if r.get('mapping')]),
                    seconds=quantiles([r['mapping_replay_seconds'] for r in records if 'mapping_replay_seconds' in r]),
                    rms_before=quantiles([r['rms_before_px'] for r in accepted]),rms_after=quantiles([r['rms_after_px'] for r in accepted]),
                    prospective={},segments=[])
                refs=set().union(*(set(r.get('prospective_by_control',{})) for r in records))
                for ref in refs:
                    predictions=[v for r in records for v in r.get('prospective_by_control',{}).get(ref,[])]
                    valid=[v['errors_px'] for v in predictions if all(e is not None for e in v['errors_px'])]
                    e=np.linalg.norm(np.array(valid),axis=3) if valid else None
                    item['prospective'][ref]=dict(points=len(predictions),invalid=len(predictions)-len(valid),median_px=np.median(e,axis=(0,2)).tolist() if valid else None,rms_px=np.sqrt(np.mean(e**2,axis=(0,2))).tolist() if valid else None)
                detail=[];previous={}
                for r in records:
                    if not r.get('mapping'):continue
                    m=r['mapping'];t=m['map_tracking'];segment=r['segment_id'];before=previous.get(segment,np.eye(4))@np.array(r['vo_increment'])
                    if t['accepted']:before=np.array(t['pose'])
                    after=np.array(m['pose']);correction=float(np.degrees(Rotation.from_matrix(before[:3,:3].T@after[:3,:3]).magnitude()));previous[segment]=after
                    detail.append(dict(index=r['index'],source_id=r['frame_info']['frame_t_number'],target_id=r['frame_info']['frame_t1_number'],map_accepted=t['accepted'],
                        map_candidates=t.get('independent_candidates'),tracked=m['tracked_landmarks'],graph_active=m['active_landmarks'],eligible=(m.get('lifecycle_counts') or {}).get('eligible'),
                        dormant=(m.get('lifecycle_counts') or {}).get('dormant'),archived=(m.get('lifecycle_counts') or {}).get('archived'),
                        new_landmarks=m['association_counts']['new_landmarks'],ba_status=m['ba']['status'],ba_committed=m['ba'].get('committed',False),anchor=m['ba'].get('anchor_keyframe'),
                        ba_rotation_correction_deg=correction,information_std=(m['ba'].get('information') or {}).get('max_pixel_equivalent_std'),
                        withheld=m['ba'].get('withheld_observations'),keyframe=m['keyframe_id'],seconds=r.get('mapping_replay_seconds')))
                item['ba_rotation_corrections_deg']=quantiles([r['ba_rotation_correction_deg'] for r in detail])
                with (out/f'{folder.name}_{mode.name}_tracking.csv').open('w',newline='') as f:
                    if detail:w=csv.DictWriter(f,fieldnames=detail[0]);w.writeheader();w.writerows(detail)
                for m in maps:
                    frames=m['frames'];vo={r['frame_id']:r for r in s['vo_records'] if r['segment_id']==m['segment_id']};ids=[f['image_id'] for f in frames]
                    poses=np.array([f['pose'] for f in frames]);A=np.array([vo[i]['pose'] for i in ids])
                    v,estimated=[trajectory_metrics(x) for x in (A,poses)]
                    if reference is not None:
                        prior=[s for s in reference[folder.name][mode.name]['segments'] if s['segment']==m['segment_id']]
                        if len(prior)!=1 or prior[0]['image_ids']!=ids:raise ValueError('Cached GT identity mismatch')
                        truth=prior[0]['gt_body_own_origin']
                    else:
                        gi=associate_timestamps([f['timestamp_ns'] for f in frames],ts);G=np.array([gt[i] for i in gi]);truth=trajectory_metrics(G)
                    angles=np.linalg.norm(truth['rotation']['per_step_local_rotvec_deg'],axis=1)
                    for d in (v,estimated):d['angle_magnitude_rmse_deg_NOT_RPE']=float(np.sqrt(np.mean((np.linalg.norm(d['rotation']['per_step_local_rotvec_deg'],axis=1)-angles)**2)))
                    item['segments'].append(dict(segment=m['segment_id'],estimate=estimated,vo=v,gt_body_own_origin=truth,poses=poses.tolist(),image_ids=ids))
                report.setdefault(folder.name,{})[mode.name]=item
                if len(item['segments'])==1:
                    met=item['segments'][0]['estimate'];flat.append(dict(interval=folder.name,policy=mode.name,pairs=item['pairs'],map_accepted=item['map_accepted'],keyframes=item['keyframes'],landmarks=item['landmarks_created'],ba_commits=item['ba_commits'],path_m=met['path_m'],endpoint_m=met['endpoint_m'],angle_magnitude_rmse_deg=met['angle_magnitude_rmse_deg_NOT_RPE']))
    for interval,modes in report.items():
        fig,axes=plt.subplots(2,2,figsize=(13,8),layout='constrained');first=next(iter(modes.values()))
        if len(first['segments'])!=1:plt.close(fig);continue
        v=first['segments'][0]['vo'];g=first['segments'][0]['gt_body_own_origin']
        for name,d in [('A VO',v),('GT invariant magnitude',g)]:
            axes[0,0].plot(np.linalg.norm(d['rotation']['per_step_local_rotvec_deg'],axis=1),label=name)
            axes[0,1].plot(np.linalg.norm(d['rotation']['composed_rotvec_deg'],axis=1),label=name)
        for mode,item in modes.items():
            if mode not in labels or len(item['segments'])!=1:continue
            d=item['segments'][0]['estimate'];label=labels[mode]
            axes[0,0].plot(np.linalg.norm(d['rotation']['per_step_local_rotvec_deg'],axis=1),label=label)
            axes[0,1].plot(np.linalg.norm(d['rotation']['composed_rotvec_deg'],axis=1),label=label)
            rows=list(csv.DictReader((out/f'{interval}_{mode}_tracking.csv').open()))
            axes[1,0].plot([int(r['tracked']) for r in rows],label=label)
            axes[1,1].plot([float(r['ba_rotation_correction_deg']) for r in rows],label=label)
        for ax,title in zip(axes.ravel(),['Per-step angle: not full RPE','Composed angle: not heading','Useful tracked landmarks','BA rotation correction magnitude']):ax.set_title(title);ax.set_xlabel('pair');ax.grid(alpha=.2);ax.legend(fontsize=7)
        axes[0,0].set_ylabel('degrees');axes[0,1].set_ylabel('degrees');axes[1,1].set_ylabel('degrees')
        fig.suptitle(interval+' — camera-frame local stability; no physical mounting fit');fig.savefig(out/f'{interval}.png',dpi=140);plt.close(fig)
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    with (out/'comparison.csv').open('w',newline='') as f:
        if flat:w=csv.DictWriter(f,fieldnames=flat[0]);w.writeheader();w.writerows(flat)


if __name__=='__main__':main()
