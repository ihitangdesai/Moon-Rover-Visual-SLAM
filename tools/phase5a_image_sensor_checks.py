"""Offline fixed-grid image, feature-chain, GT and IMU diagnostics."""
import argparse,csv,json,sys
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from visual_slam.evaluation import load_ground_truth,associate_timestamps
from tools.analyze_frontend_capture import rotation_stats,quantiles


def phase(a,b):
    w=cv2.createHanningWindow((a.shape[1],a.shape[0]),cv2.CV_32F)
    shift,response=cv2.phaseCorrelate(a.copy(),b.copy(),w)
    reverse,rr=cv2.phaseCorrelate(b.copy(),a.copy(),w)
    return dict(shift_px=list(shift),response=float(response),reverse_shift_px=list(reverse),reverse_response=float(rr),reverse_closure_px=float(np.linalg.norm(np.array(shift)+reverse)),image_std=float(a.std()),raw_rmse=float(np.sqrt(np.mean((b-a)**2))))


def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--captures',required=True);p.add_argument('--output',required=True)
    args=p.parse_args();d=Path(args.dataset);out=Path(args.output);out.mkdir(parents=True,exist_ok=False);cv2.setNumThreads(1)
    G,gt_ts=load_ground_truth(d/'gt.txt','tracked_to_reference');imu=list(csv.reader((d/'imu.txt').open()))[1:];it=np.array([int(r[0]) for r in imu],dtype=np.int64);time=(it-it[0])/1e9;gyro=np.array([[float(v) for v in r[1:4]] for r in imu]);report={}
    for label,folder,start in [('static','new_low_motion',13),('moving','new_strong_turn',797)]:
        records=[json.loads((Path(args.captures)/folder/f'{i:04d}.json').read_text()) for i in range(start,start+8)];rows=[];chains=[]
        ids=[r['frame_info']['frame_t_number'] for r in records]+[records[-1]['frame_info']['frame_t1_number']];gi=associate_timestamps(ids,gt_ts);gt=np.array([G[i] for i in gi]);gd=np.linalg.inv(gt[:-1])@gt[1:]
        for j,r in enumerate(records):
            a=cv2.imread(str(d/'image0/color'/f'{ids[j]}.png'),0).astype(np.float32);b=cv2.imread(str(d/'image0/color'/f'{ids[j+1]}.png'),0).astype(np.float32);regions=[]
            for y in range(4):
                for x in range(4):regions.append(dict(cell=[x,y],**phase(a[y*256:(y+1)*256,x*256:(x+1)*256],b[y*256:(y+1)*256,x*256:(x+1)*256])))
            begin=(ids[j]-int(it[0]))/1e9;end=(ids[j+1]-int(it[0]))/1e9;tt=np.r_[begin,time[(time>begin)&(time<end)],end];w=np.array([np.interp(tt,time,gyro[:,k]) for k in range(3)]).T;R=np.eye(3)
            for k,dt in enumerate(np.diff(tt)):R=R@Rotation.from_rotvec((w[k]+w[k+1])*.5*dt).as_matrix()
            row=dict(index=r['index'],whole=phase(a,b),regions=regions,gt_angle_deg=float(np.degrees(Rotation.from_matrix(gd[j,:3,:3]).magnitude())),raw_gyro_angle_deg=float(np.degrees(Rotation.from_matrix(R).magnitude())),vo_rotvec_deg=np.degrees(Rotation.from_matrix(np.array(r['vo_increment'])[:3,:3]).as_rotvec()).tolist())
            rows.append(row)
            if j+1<len(records):
                prior={};next_by={}
                for t in r['mapping_tracks']:prior.setdefault(t['target_feature'],[]).append(t)
                for t in records[j+1]['mapping_tracks']:next_by.setdefault(t['source_feature'],[]).append(t)
                for fid in sorted(set(prior)&set(next_by)):
                    if len(prior[fid])!=1 or len(next_by[fid])!=1:continue
                    u,v=prior[fid][0],next_by[fid][0]
                    if not np.allclose(u['target_pixels'],v['source_pixels'],atol=1e-6,rtol=0):continue
                    a0=np.array(u['source_pixels'][0]);a1=np.array(u['target_pixels'][0]);a2=np.array(v['target_pixels'][0]);v0=a1-a0;v1=a2-a1
                    chains.append(dict(index=r['index'],feature=fid,x=float(a1[0]),y=float(a1[1]),depth_m=u['target_point'][2],dx0=float(v0[0]),dy0=float(v0[1]),dx1=float(v1[0]),dy1=float(v1[1]),opposing=bool(v0@v1<0)))
            if j==0:
                canvas=cv2.cvtColor(a.astype(np.uint8),cv2.COLOR_GRAY2BGR)
                for region in regions:
                    x,y=region['cell'];origin=(x*256+128,y*256+128);delta=np.clip(np.array(region['shift_px'])*200,-110,110);target=tuple(np.rint(np.array(origin)+delta).astype(int));cv2.arrowedLine(canvas,origin,target,(0,0,255),2);cv2.rectangle(canvas,(x*256,y*256),((x+1)*256-1,(y+1)*256-1),(0,200,0),1)
                cv2.putText(canvas,'Regional phase shifts x200, clipped at 110px; see response/texture CSV',(10,30),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,0,255),1);cv2.imwrite(str(out/(label+'_regions.png')),canvas)
        report[label]=dict(start=start,rows=rows,vo=rotation_stats([np.array(r['vo_increment'])[:3,:3] for r in records]),gt=rotation_stats(gd[:,:3,:3]),feature_chain_count=len(chains),feature_chain_opposing_fraction=float(np.mean([c['opposing'] for c in chains])),
            gt_max_timestamp_offset_ns=max(abs(ids[j]-gt_ts[k]) for j,k in enumerate(gi)))
        with (out/(label+'_feature_chains.csv')).open('w',newline='') as f:
            if chains:w=csv.DictWriter(f,fieldnames=chains[0]);w.writeheader();w.writerows(chains)
    (out/'checks.json').write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':main()
