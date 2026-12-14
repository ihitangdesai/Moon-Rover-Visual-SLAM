"""Summarize source-only sensitivity and plot full-sequence signed errors."""
import csv
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tools.kitti_rotation_summary import col,vec,describe,table


def main(o):
    def read(name):
        with (o/(name+'.csv')).open() as f:
            return list(csv.DictReader(f))

    r = read('measurements')
    halves = read('spatial')
    src = read('source_response')
    # Local error and identity sensitivity share next-camera axial labels
    # to first order. Compare before transport to avoid GT in prediction.
    full = [x for x in src if x['side']=='full']
    w = vec(r,'local')
    summary = []
    for name in ['source_response','u','v']+['band'+str(j) for j in range(4)]+['column'+str(j) for j in range(6)]:
        item = describe(name,vec(full,name),w)
        if name.startswith('column'):
            j = name[-1]
            item['points'] = int(sum(col(full,'count'+j)))
            item['dv'] = sum(col(full,'dv_sum'+j))/item['points']
        summary.append(item)
    table(o/'source_summary_valid.csv',summary)
    if (o/'rotation.png').exists():
        return
    fig,axes = plt.subplots(2,2,figsize=(12,8),layout='constrained')
    fig.suptitle('KITTI 04   /   Rotation error across 270 edges',fontsize=16)
    x = col(r,'distance')
    colors = ['#17786f','#b86715','#274b81']
    ax = axes[0,0]
    for k,c in zip('xyz',colors):
        ax.plot(x,col(r,'cum_'+k),label=k,color=c)
    ax.plot(x,col(r,'drift'),label='Angle',color='#222222')
    ax.set(xlabel='Reference distance (m)',ylabel='Degrees',title='Composed error in initial camera axes')
    ax.legend(ncol=4)
    ax = axes[0,1]
    for name,c in zip(['native','recovery'],colors):
        mask = np.array([z['category']==name for z in r])
        ax.scatter(x[mask],col(r,'axial')[mask],s=9,color=c,label=name)
    ax.axhline(0,color='#666666',lw=.8)
    ax.set(xlabel='Reference distance (m)',ylabel='Degrees per edge',title='Signed step along final drift axis')
    ax.legend()
    ax = axes[1,0]
    ax.bar(np.arange(6),[z['dv'] for z in summary[-6:]],color=colors[2])
    ax.set(xticks=range(6),xlabel='Source image column (left to right)',ylabel='Left minus right v (px)',
           title='Mean vertical stereo disparity')
    ax = axes[1,1]
    for side,c in zip(['left','right'],colors):
        a = [z for z in halves if z['side']==side]
        ax.scatter(col(a,'used'),col(a,'median'),s=9,color=c,label='Fit '+side)
    ax.set(xscale='log',yscale='log',xlabel='Fit inliers',ylabel='Opposite-side median error (px)',
           title='Spatial transfer including weak fits')
    ax.legend()
    for ax in axes.flat:
        ax.grid(alpha=.16)
        ax.spines[['top','right']].set_visible(False)
    with (o/'rotation.png').open('xb') as f:
        fig.savefig(f,dpi=160)


if __name__=='__main__':
    main(Path(sys.argv[1]))
