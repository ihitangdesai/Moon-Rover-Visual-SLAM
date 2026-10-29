"""Offline LuSNAR archive/timestamp checks; no inferred time correction."""
import argparse,csv,hashlib,json,sys,zipfile
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from visual_slam.evaluation import load_ground_truth,associate_timestamps
from tools.analyze_frontend_capture import quantiles


def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--output',required=True);a=p.parse_args();root=Path(a.dataset);out=Path(a.output);out.mkdir(exist_ok=False)
    archives={}
    for file in sorted(root.glob('Moon_*.zip')):
        with zipfile.ZipFile(file) as z:
            names=z.namelist();gt=[n for n in names if n.endswith('/gt.txt') or n=='gt.txt'];text=z.read(gt[0]) if len(gt)==1 else b''
            archives[file.name]=dict(bytes=file.stat().st_size,entries=len(names),formats=dict(Counter(Path(n).suffix for n in names if not n.endswith('/'))),
                calibration_candidates=[n for n in names if Path(n).suffix.lower() in ('.yaml','.yml','.json','.ini','.xml','.cahv')],
                gt_path=gt,gt_header=text.decode().splitlines()[:1],gt_sha256=hashlib.sha256(text).hexdigest(),gt_rows=len(text.splitlines())-1)
    m=root/'Moon_1';gt,ts=load_ground_truth(m/'gt.txt','tracked_to_reference');ids=sorted(int(f.stem) for f in (m/'image0/color').glob('*.png'));gi=associate_timestamps(ids,ts)
    manifest_checks={}
    for f in m.glob('image*/*timestamp.txt'):
        rows=list(csv.reader(f.open()))[1:];values=[int(r[0]) for r in rows];filenames=[r[1].strip() for r in rows]
        manifest_checks[str(f.relative_to(m))]=dict(all_equal_image_ids=values==ids,filenames_match_timestamp=all(Path(n).stem==str(t) for n,t in zip(filenames,values)),all_files_exist=all((f.parent/f.stem.replace('_timestamp','')/n).exists() for n in filenames))
    rows=list(csv.reader((m/'imu.txt').open()))[1:];it=np.array([int(r[0]) for r in rows],dtype=np.int64);gyro=np.array([[float(v) for v in r[1:4]] for r in rows]);time=(it-it[0])/1e9
    G=np.array([gt[i] for i in gi]);gd=np.degrees(Rotation.from_matrix(G[:-1,:3,:3].transpose(0,2,1)@G[1:,:3,:3]).magnitude());imu_angles=[]
    for t0,t1 in zip(ids[:-1],ids[1:]):
        start=(t0-int(it[0]))/1e9;end=(t1-int(it[0]))/1e9;inside=time[(time>start)&(time<end)];tt=np.r_[start,inside,end]
        w=np.array([np.interp(tt,time,gyro[:,j]) for j in range(3)]).T;R=np.eye(3)
        for j,dt in enumerate(np.diff(tt)):R=R@Rotation.from_rotvec(.5*(w[j]+w[j+1])*dt).as_matrix()
        imu_angles.append(float(np.degrees(Rotation.from_matrix(R).magnitude())))
    result=dict(archives=archives,moon1_archive_gt_matches_local=archives['Moon_1.zip']['gt_sha256']==hashlib.sha256((m/'gt.txt').read_bytes()).hexdigest(),manifest_checks=manifest_checks,
        imu_rows=len(rows),imu_strictly_increasing=bool((np.diff(it)>0).all()),imu_dt_s=quantiles(np.diff(it)/1e9),
        gyro_integrated_angle_vs_gt=dict(rmse_deg=float(np.sqrt(np.mean((np.array(imu_angles)-gd)**2))),absolute_difference_deg=quantiles(np.abs(np.array(imu_angles)-gd))),
        caveat='Raw gyro, trapezoidal rate integration, no fitted offset/bias or assumed IMU/body rotation. Angle-only consistency diagnostic, not ground truth or synchronization proof.')
    (out/'inventory_timing.json').write_text(json.dumps(result,indent=2))
    with (out/'gyro_gt_angles.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['index','source_timestamp_ns','target_timestamp_ns','gt_angle_deg','integrated_gyro_angle_deg']);w.writerows(zip(range(len(gd)),ids[:-1],ids[1:],gd,imu_angles))
    print(json.dumps(dict(archives=list(archives),gt_archive_equal=result['moon1_archive_gt_matches_local'],imu=result['gyro_integrated_angle_vs_gt']),indent=2))


if __name__=='__main__':main()
