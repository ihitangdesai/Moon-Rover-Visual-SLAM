"""Offline frozen-control motion diagnostics, causal versus final map poses."""
import argparse,csv,json,sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.report_local_mapping import trajectory_metrics


def scalar_error(metrics,truth):
    a=np.linalg.norm(metrics['rotation']['per_step_local_rotvec_deg'],axis=1)
    b=np.linalg.norm(truth['rotation']['per_step_local_rotvec_deg'],axis=1)
    return float(np.sqrt(np.mean((a-b)**2)))


def main():
    p=argparse.ArgumentParser();p.add_argument('--reports',nargs='+',required=True);p.add_argument('--comparisons',nargs='+',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();out=Path(a.output);out.mkdir(exist_ok=False,parents=True);summaries={};results=[];signed=[];predictions=[]
    for path in a.reports:summaries.update(json.loads(Path(path).read_text()))
    for interval,modes in summaries.items():
        for policy in ['vo','phase4a','tracking','phase4c']:
            s=modes['phase4a' if policy=='vo' else policy]
            sources=[Path(r)/policy/interval/'summary.json' for r in a.comparisons if (Path(r)/policy/interval/'summary.json').exists()]
            raw=json.loads(sources[0].read_text()) if sources else None
            for seg in s['segments']:
                metrics=seg['vo'] if policy=='vo' else seg['estimate'];online=None
                if raw:
                    frames=[r for r in raw['records'] if r['success'] and r['segment_id']==seg['segment']]
                    online=trajectory_metrics(np.array([np.eye(4)]+[r['mapping']['pose'] for r in frames]))
                rot=metrics['rotation'];reference=np.array(rot['per_step_reference_rotvec_deg']);demeaned=reference-reference.mean(axis=0)
                _,singular,Vt=np.linalg.svd(demeaned,full_matrices=False);component=demeaned@Vt[0]
                lag=float(np.corrcoef(component[:-1],component[1:])[0,1]) if len(component)>2 and np.std(component)>1e-12 else None
                results.append(dict(interval=interval,policy=policy,pairs=s['pairs'],failures=s['vo_failures'],segment=seg['segment'],path_m=metrics['path_m'],endpoint_m=metrics['endpoint_m'],
                    angle_magnitude_rmse_deg_NOT_RPE=scalar_error(metrics,seg['gt_body_own_origin']),causal_angle_magnitude_rmse_deg_NOT_RPE=scalar_error(online,seg['gt_body_own_origin']) if online else None,
                    accumulated_rotation_deg=rot['sum_angles_deg'],net_rotation_deg=rot['endpoint_angle_deg'],cancellation_fraction=rot['cancellation_fraction'],opposing_adjacent_fraction=rot['opposing_adjacent_fraction'],principal_rotation_lag1=lag,
                    map_accepted=s['map_accepted'] if policy not in ('vo','phase4a') else None,vo_fallback=s['pairs']-s['map_accepted'] if policy not in ('vo','phase4a') else None,
                    keyframes=s['keyframes'] if policy!='vo' else None,landmarks=s['landmarks_created'] if policy!='vo' else None,
                    track_lifetime_median=s['track_lengths']['median'] if policy!='vo' else None,ba_accepted=s['ba_commits'] if policy!='vo' else None,
                    ba_rejected=s['ba_attempts']-s['ba_commits'] if policy!='vo' else None,median_mapping_seconds=s['seconds']['median'] if policy!='vo' else None))
                for i,(local,ref,composed,t) in enumerate(zip(rot['per_step_local_rotvec_deg'],reference,rot['composed_rotvec_deg'],metrics['step_translation_m'])):
                    signed.append(dict(interval=interval,policy=policy,segment=seg['segment'],source_id=seg['image_ids'][i],target_id=seg['image_ids'][i+1],translation_m=t,
                        local_rx_deg=local[0],local_ry_deg=local[1],local_rz_deg=local[2],reference_rx_deg=ref[0],reference_ry_deg=ref[1],reference_rz_deg=ref[2],composed_rx_deg=composed[0],composed_ry_deg=composed[1],composed_rz_deg=composed[2]))
            if policy!='vo':
                for control,d in s['prospective'].items():
                    if control not in ['phase4a','tracking']:continue
                    predictions.append(dict(interval=interval,policy=policy,control=control,points=d['points'],invalid=d['invalid'],candidate_rms_px=d['rms_px'][0] if d['rms_px'] else None,control_rms_px=d['rms_px'][1] if d['rms_px'] else None))
    for name,rows in [('motion.csv',results),('signed_motion.csv',signed),('paired_predictions.csv',predictions)]:
        with (out/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    (out/'metrics_contract.json').write_text(json.dumps(dict(accuracy_unavailable=['body ATE','same-origin translation RPE','full rotational RPE','physical heading'],
        reason='Unverified camera/body mount and physical synchronization; GT used only offline.',causal='Each mapped pose as returned at its image time; final-map history can revise older poses.',signed_basis='Local and initial left-optical-camera bases; no body-axis assignment.',scope='Full intervals, all recorded pairs; prospective statistics use explicitly counted matched source observations.'),indent=2))


if __name__=='__main__':main()
