"""Conditional marker-angle comparison; no extrinsics, fitted offset, or VO execution."""
import argparse,csv,hashlib,json,sys
from pathlib import Path
import numpy as np
import cv2
from scipy.spatial.transform import Rotation as R
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.conditional_rotation import normalized_xyzw,interpolate,angle,metrics
from tools.spice_dataset import SpiceDataset


def csv_save(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)


def phase(a,b):
    window=cv2.createHanningWindow((a.shape[1],a.shape[0]),cv2.CV_32F)
    shift,response=cv2.phaseCorrelate(a.astype(np.float32),b.astype(np.float32),window)
    return dict(shift_px=list(shift),response=float(response))


def main():
    p=argparse.ArgumentParser()
    for key in ('dataset','run','output'):p.add_argument('--'+key,required=True)
    a=p.parse_args();d=Path(a.dataset);run=Path(a.run);out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    audit=d/'manifests/final_audit_20261030';gt=list(csv.DictReader((audit/'verified_raw_gt.csv').open()))
    times=[int(r['header_ns']) for r in gt]
    assert all(b>a for a,b in zip(times,times[1:])), 'GT must be unique and sorted'
    raw_q=np.array([[float(r[k]) for k in ('qx','qy','qz','qw')] for r in gt]);q=normalized_xyzw(raw_q)
    association={int(r['frame_id']):r for r in csv.DictReader((audit/'verified_stereo_gt_associations.csv').open())}
    records=json.loads((run/'results.json').read_text());poses=json.loads((run/'pose_records.json').read_text())
    assert len(records)==20 and all(r['success'] for r in records)
    assert [r['source_id'] for r in records]==list(range(20))
    assert len({r['segment_id'] for r in records})==1
    data=SpiceDataset(d);cv2.setNumThreads(1);cv2.setRNGSeed(42)
    checks={}
    for item in json.loads((d/'manifests/final_manifest.json').read_text())['files']:
        actual=hashlib.sha256(Path(item['path']).read_bytes()).hexdigest()
        assert actual==item['sha256'];checks[item['path']]=actual
    for f in json.loads((run/'provenance.json').read_text())['images']:
        assert data.frames[f['image_id']].timestamp_ns==f['timestamp_ns']
        assert data.frames[f['image_id']].left_hash==f['left_pixel_sha256']
        assert data.frames[f['image_id']].right_hash==f['right_pixel_sha256']
    results=[];summaries={}
    vo_angles=[float(np.degrees(R.from_matrix(r['rotation']).magnitude())) for r in records]
    for shift in (-20,-10,0,10,20):
        orientations=[];meta=[]
        for i in range(21):
            timestamp=data.frames[i].timestamp_ns
            rr,m=interpolate(times,q,timestamp+shift*1_000_000)
            if 'lower' in m:
                m.update(lower_ns=times[m['lower']],upper_ns=times[m['upper']],
                    lower_raw_record=int(gt[m['lower']]['raw_record']),upper_raw_record=int(gt[m['upper']]['raw_record']))
            if shift==0:
                row=association[i]
                assert m['lower_raw_record']==int(row['gt_lower_raw_record'])
                assert m['upper_raw_record']==int(row['gt_upper_raw_record'])
                assert m['gap_ns']==int(row['gt_gap_ns'])
            orientations.append(rr);meta.append(m)
        rows=[]
        for i,r in enumerate(records):
            assert r['source_timestamp_ns']==data.frames[i].timestamp_ns
            assert r['target_timestamp_ns']==data.frames[i+1].timestamp_ns
            valid=orientations[i] is not None and orientations[i+1] is not None
            ref=angle(orientations[i],orientations[i+1]) if valid else None
            row=dict(shift_ms=shift,source_id=i,target_id=i+1,
                source_camera_ns=data.frames[i].timestamp_ns,target_camera_ns=data.frames[i+1].timestamp_ns,
                query_source_ns=data.frames[i].timestamp_ns+shift*1_000_000,
                query_target_ns=data.frames[i+1].timestamp_ns+shift*1_000_000,
                dt_ns=data.frames[i+1].timestamp_ns-data.frames[i].timestamp_ns,evaluable=valid,
                vo_angle_deg=vo_angles[i],marker_angle_deg=ref,difference_deg=vo_angles[i]-ref if valid else None)
            for prefix,m in zip(('source','target'),meta[i:i+2]):row.update({prefix+'_'+k:v for k,v in m.items()})
            rows.append(row)
        valid=[r for r in rows if r['evaluable']]
        summaries[shift]=dict(metrics([r['vo_angle_deg'] for r in valid],[r['marker_angle_deg'] for r in valid]),
            evaluable_ids=[r['source_id'] for r in valid],attempted=20,
            marker_net_deg=angle(orientations[0],orientations[-1]) if len(valid)==20 else None)
        results.extend(rows)
    common=set.intersection(*(set(s['evaluable_ids']) for s in summaries.values()))
    for shift,s in summaries.items():
        rows=[r for r in results if r['shift_ms']==shift and r['source_id'] in common]
        s['common_population']=metrics([r['vo_angle_deg'] for r in rows],[r['marker_angle_deg'] for r in rows])
    csv_save(out/'rotation_pairs_all_shifts.csv',results)
    nominal=[r for r in results if r['shift_ms']==0];csv_save(out/'rotation_pairs_nominal.csv',nominal)
    image_rows=[]
    for i,r in enumerate(records):
        im0,_=data.frames[i].load();im1,_=data.frames[i+1].load()
        with np.load(run/f'geometry_{i:02d}.npz') as z:
            seeds=np.unique(z['stereo_0_P_left_observed_px'],axis=0).astype(np.float32)
        seeds=seeds[(seeds[:,0]>=0)&(seeds[:,0]<640)&(seeds[:,1]>=0)&(seeds[:,1]<360)].reshape(-1,1,2)
        kw=dict(winSize=(21,21),maxLevel=3,criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,30,.01))
        target,ok,_=cv2.calcOpticalFlowPyrLK(im0,im1,seeds,None,**kw)
        back,okb,_=cv2.calcOpticalFlowPyrLK(im1,im0,target,None,**kw)
        error=np.linalg.norm(back-seeds,axis=2).ravel();uv=target[:,0]
        good=(ok.ravel()!=0)&(okb.ravel()!=0)&np.isfinite(error)&(error<=1)&np.isfinite(uv).all(axis=1)&(uv[:,0]>=0)&(uv[:,0]<640)&(uv[:,1]>=0)&(uv[:,1]<360)
        flow=(target-seeds)[:,0][good];mad=np.abs(im1.astype(float)-im0)
        regions=[dict(cell=[x,y],**phase(im0[y*180:(y+1)*180,x*320:(x+1)*320],im1[y*180:(y+1)*180,x*320:(x+1)*320])) for y in range(2) for x in range(2)]
        pnp=r['pose_comparison']['pnp'];kab=r['pose_comparison']['kabsch']
        row=dict(source_id=i,target_id=i+1,dt_ns=nominal[i]['dt_ns'],image_mean_abs_difference=float(mad.mean()),
            phase=phase(im0,im1),regions=regions,lk_seed_count=len(seeds),lk_accepted=int(good.sum()),lk_rejected=int((~good).sum()),
            lk_median_displacement_px=np.median(flow,axis=0).tolist(),lk_median_magnitude_px=float(np.median(np.linalg.norm(flow,axis=1))),
            lk_fb_median_px=float(np.median(error[good])),temporal_descriptor_count=r['temporal_matches'],
            rigid_support=r['rigid_filter_output'],stereo_geometry=r['stereo_geometry'],
            pnp_rotation_deg=float(np.degrees(R.from_matrix(pnp['rotation']).magnitude())),
            kabsch_rotation_deg=float(np.degrees(R.from_matrix(kab['rotation']).magnitude())),
            estimator_rotation_disagreement_deg=angle(R.from_matrix(pnp['rotation']),R.from_matrix(kab['rotation']).inv()),
            pnp_translation_m=float(np.linalg.norm(pnp['translation'])),kabsch_translation_m=float(np.linalg.norm(kab['translation'])),
            marker_angle_deg=nominal[i]['marker_angle_deg'])
        image_rows.append(row)
        if i in (13,14,15):
            np.savez_compressed(out/f'flow_{i:02d}.npz',source=seeds[:,0],target=target[:,0],accepted=good,fb_error=error)
    (out/'image_diagnostics.json').write_text(json.dumps(image_rows,indent=2))
    net=angle(R.from_matrix(np.array(poses[0]['pose'])[:3,:3]),R.from_matrix(np.array(poses[-1]['pose'])[:3,:3]))
    (out/'summary.json').write_text(json.dumps(dict(conditional_assumptions=['rigid camera-marker mounting','physical times correspond to header queries'],
        timing_shifts_ms=[-20,-10,0,10,20],max_gt_gap_ns=100000000,quaternion_order='xyzw',
        raw_quaternion_max_norm_deviation=float(np.max(abs(np.linalg.norm(raw_q,axis=1)-1))),
        marker_records=len(gt),nominal_brackets_verified=True,vo_net_deg=net,shifts=summaries,
        common_evaluable_pairs=sorted(common),audit_hash_checks=checks,physical_full_rpe=False),indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(11,4));ax[0].plot(range(20),vo_angles,'o-',label='VO camera')
    ax[0].plot(range(20),[r['marker_angle_deg'] for r in nominal],'o-',label='Marker, header-time SLERP')
    ax[0].set(xlabel='Source published ID',ylabel='Relative angle (degrees)',title='Conditional scalar comparison, not full RPE');ax[0].legend()
    ax[1].plot(range(20),[r['lk_median_magnitude_px'] for r in image_rows],'o-',label='Bidirectional LK median')
    ax[1].set(xlabel='Source published ID',ylabel='Displacement (px)',title='Alternative image-motion diagnostic');ax[1].legend()
    fig.tight_layout();fig.savefig(out/'marker_and_image_motion.png',dpi=150);plt.close(fig)


if __name__=='__main__':main()
