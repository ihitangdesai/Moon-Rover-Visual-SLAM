"""Independent checks and plots after the completed 00 smoke. Sequence 04 metadata only."""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from tools.kitti_dataset import KittiDataset,sha
from tools.kitti_evaluate import poses


def lengths(x):
    return np.r_[0,np.cumsum(np.linalg.norm(np.diff(x[:,:3,3],axis=0),axis=1))]


def angle(r):
    v = r-r.T
    return np.degrees(np.arctan2(np.linalg.norm(v)/np.sqrt(2),np.trace(r)-1))


def main(root,run):
    summary = json.loads((run/'accuracy.json').read_text())
    if not summary['connected'] or summary['accepted']!=20:
        raise ValueError('Only review a connected, successful smoke')
    estimate = np.array(summary['segments'][0]['poses'])
    reference = poses(root/'data_odometry_poses/dataset/poses/00.txt',len(KittiDataset(root).times))[:21]
    reference = np.linalg.inv(reference[0])@reference
    rows = list(csv.DictReader((run/'accuracy.csv').read_text().splitlines()))
    tracking = json.loads((run/'pose_records.json').read_text())
    if [p['frame_id'] for p in tracking]!=list(range(21)) or len(rows)!=20:
        raise ValueError('Unexpected tracking identities')
    np.testing.assert_allclose(estimate,[r['pose'] for r in tracking],atol=1e-9)
    position = np.linalg.norm(estimate[:,:3,3]-reference[:,:3,3],axis=1)
    np.testing.assert_allclose(np.sqrt(np.mean(position**2)),summary['segments'][0]['ate_rmse_m'])
    np.testing.assert_allclose(position[1:],np.array([r['position_error_m'] for r in rows],float))
    def delta(x,j):
        rotation = x[j,:3,:3].T
        return np.column_stack([rotation@x[j+1,:3,:3],rotation@(x[j+1,:3,3]-x[j,:3,3])])
    for i,r in enumerate(rows):
        obs,gt = delta(estimate,i),delta(reference,i)
        np.testing.assert_allclose([np.linalg.norm(obs[:,3]-gt[:,3]),angle(obs[:,:3].T@gt[:,:3])],
                                   [float(r['rpe_m']),float(r['rpe_deg'])],atol=1e-10)
    # No feature or motion processing on 04.
    seq = KittiDataset(root,'04')
    path = root/'data_odometry_poses/dataset/poses/04.txt'
    distances = lengths(poses(path,len(seq.times)))
    plan = dict(sequence='04',count=len(distances),reference_hash=sha(path),
                duration_s=seq.times[-1]/1e9,distance_m=distances[-1],segments={})
    for target in range(100,801,100):
        ends = np.searchsorted(distances,distances[::10]+target,side='right')
        plan['segments'][target] = int((ends<len(distances)).sum())
    elapsed = json.loads((run/'resources.json').read_text())['elapsed_s']
    plan['extrapolated_seconds'] = elapsed/20*(len(distances)-1)
    with (run/'sequence04_plan.json').open('x') as f:
        json.dump(plan,f,indent=2)
    fig,axes = plt.subplots(1,3,figsize=(12,4.5),layout='constrained')
    for name,p,c in [('Reference',reference,'#306275'),('VO',estimate,'#b94923')]:
        axes[0].plot(p[:,0,3],p[:,2,3],'.-',label=name,color=c,lw=1.5)
    axes[0].set_aspect('equal',adjustable='datalim')
    axes[0].set_xlabel('Right x (m)')
    axes[0].set_ylabel('Forward z (m)')
    axes[0].legend()
    axes[0].set_title('Left camera · initial frame')
    axes[1].plot(range(21),position*100,'.-',color='#306275')
    axes[1].set_ylabel('Position error (cm)')
    axes[1].set_title('3D position')
    axes[2].plot(range(21),[0]+[float(r['orientation_error_deg']) for r in rows],'.-',color='#b94923')
    axes[2].set_ylabel('Orientation error (°)')
    axes[2].set_title('Full rotation')
    for ax in axes[1:]:
        ax.set_xlabel('Frame ID')
        ax.set_xticks(range(0,21,5))
    for ax in axes:
        ax.grid(alpha=.25)
    fig.suptitle('KITTI 00 · 20-pair smoke test · no trajectory fitting')
    with (run/'smoke.png').open('xb') as f:
        fig.savefig(f,format='png',dpi=150)
    plt.close(fig)
    print(plan)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
