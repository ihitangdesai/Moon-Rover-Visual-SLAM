"""Plot only measured edges and explicitly separate local camera gauges."""
import sys
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from tools.kitti_evaluate import poses


def main(root, run):
    gt = poses(root/'data_odometry_poses/dataset/poses/04.txt',271)
    result = json.loads((run/'accuracy.json').read_text())
    with (run/'accuracy.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))

    def col(field):
        return np.array([float(r[field]) if r.get(field) else np.nan for r in rows])

    dist = col('distance_m')
    good = np.array([r['accepted']=='True' for r in rows])
    teal, red, navy = '#00766c','#c7492a','#283858'
    fig, axes = plt.subplots(5,1,figsize=(12,10),sharex=True,layout='constrained')
    fig.suptitle(f'KITTI 04   /   Frozen stereo VO   ·   {good.sum()} of 270 increments accepted',fontsize=16)
    axes[0].scatter(dist,col('descriptor'),s=6,color=navy,label='Descriptor-valid')
    axes[0].scatter(dist,col('support'),s=7,color=teal,label='Retained 3D pairs')
    axes[0].scatter(dist[~good],np.zeros(sum(~good)),marker='x',color=red,label='Rejected edge')
    axes[0].legend(ncol=3,fontsize=9)
    axes[0].set_ylabel('Support')
    for ax,key,label in zip(axes[1:],['rpe_m','rpe_deg','position_error_m','orientation_error_deg'],
                            ['Step RPE (m)','Step RPE (°)','Local position (m)','Local orientation (°)']):
        ax.plot(dist,col(key),'.-',ms=4,lw=1,color=navy)
        ax.set_ylabel(label)
        for i in np.flatnonzero(~good):
            ax.axvspan(dist[i-1] if i else 0,dist[i],color=red,alpha=.15,lw=0)
    for ax in axes:
        ax.grid(alpha=.18)
        ax.set_xlim(0,dist[-1]+1)
    axes[-1].set_xlabel('KITTI reference path (m)   ·   shaded intervals lost   ·   local errors restart at each component')
    with (run/'coverage.png').open('xb') as f:
        fig.savefig(f,dpi=150)
    plt.close(fig)

    segs = result['segments']
    fig,axes = plt.subplots(1,3,figsize=(12,5),layout='constrained')
    axes[0].plot(gt[:,0,3],gt[:,2,3],color='#cad2d8',lw=3)
    for i,ok in enumerate(good):
        axes[0].plot(gt[i:i+2,0,3],gt[i:i+2,2,3],color=teal if ok else red,lw=2)
    axes[0].set_title('Reference only · lost in red')
    axes[0].set_ylabel('Forward z (m)')
    axes[0].set_xlabel('Right x (m)')
    for seg in segs:
        a,b = seg['start'],seg['end']
        axes[1].plot([a,b],[seg['segment']]*2,color=teal,lw=2)
        longest = max(segs,key=lambda s:s['gt_path_m'])
        if seg is longest:
            g = np.linalg.inv(gt[a])@gt[a:b+1]
            for T,color,label in [(g,navy,'Reference'),(np.array(seg['poses']),teal,'VO')]:
                axes[2].plot(T[:,0,3],T[:,2,3],'.-',label=label,color=color,ms=4)
            axes[2].legend()
            axes[2].set_title(f'Longest path · frames {a}–{b}')
    axes[1].set_title('Independent VO components')
    axes[1].set_xlabel('Frame ID')
    axes[1].set_ylabel('Component ID')
    axes[2].set_xlabel('Local right x (m)')
    axes[2].set_ylabel('Local forward z (m)')
    for ax in axes:
        ax.grid(alpha=.18)
    fig.suptitle('KITTI 04   /   No alignment across gaps   ·   x and z shown at different scales')
    with (run/'components.png').open('xb') as f:
        fig.savefig(f,dpi=150)
    plt.close(fig)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
