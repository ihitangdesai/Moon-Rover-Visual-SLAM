"""Read-only, zero-offset IMU/GT timing and rotation-magnitude comparison."""
import argparse,csv,json,sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.analyze_frontend_capture import quantiles,rotation_stats


def read(path):
    with path.open() as f:
        rows=[r for r in csv.reader(f) if r and not r[0].startswith('#')]
    return np.array([int(r[0]) for r in rows],np.int64),np.array([[float(x) for x in r[1:]] for r in rows])


def main():
    p=argparse.ArgumentParser()
    for k in ('dataset','plan','output'):p.add_argument('--'+k,required=True)
    args=p.parse_args();dataset=Path(args.dataset)
    ti,imu=read(dataset/'imu.txt');tg,gt=read(dataset/'gt.txt');origin=min(ti[0],tg[0])
    it=(ti-origin)/1e9;gt_seconds=(tg-origin)/1e9
    rotations=Rotation.from_quat(gt[:,[4,5,6,3]]).as_matrix();result={}
    for plan in json.loads(Path(args.plan).read_text()):
        records=[];gyro_rotations=[];gt_rotations=[]
        for index in range(plan['start'],plan['start']+plan['count']):
            a,b=gt_seconds[index:index+2];ts=np.r_[a,it[(it>a)&(it<b)],b]
            w=np.column_stack([np.interp(ts,it,imu[:,axis]) for axis in range(3)])
            R=np.eye(3);total=0.
            for dt,v in zip(np.diff(ts),(w[:-1]+w[1:])/2):
                R=R@Rotation.from_rotvec(v*dt).as_matrix();total+=np.linalg.norm(v*dt)
            G=rotations[index].T@rotations[index+1];gyro_rotations.append(R);gt_rotations.append(G)
            records.append(dict(index=index,duration_s=float(b-a),imu_samples_inside=int(((it>a)&(it<b)).sum()),
                gyro_net_angle_deg=float(np.degrees(Rotation.from_matrix(R).magnitude())),
                gyro_accumulated_angle_deg=float(np.degrees(total)),gt_angle_deg=float(np.degrees(Rotation.from_matrix(G).magnitude()))))
        result[plan['name']]=dict(pairs=records,gyro_rotation=rotation_stats(gyro_rotations),gt_rotation=rotation_stats(gt_rotations),
            gyro_gt_angle_difference_deg=quantiles([r['gyro_net_angle_deg']-r['gt_angle_deg'] for r in records]))
    with Path(args.output).open('x') as f:
        json.dump(dict(method='Raw gyro rad/s; timestamps as integer ns; endpoint interpolation and trapezoidal SO(3) integration. No fitted offset, bias correction or axis/mount fitting. Header units trusted; sensor calibration not independently known.',intervals=result),f,indent=2,allow_nan=False)


if __name__=='__main__':main()
