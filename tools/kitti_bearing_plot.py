"""Phase 7 display of sealed matched results."""
import csv
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from tools.kitti_paired import load


def main(out):
    s = load(out/'summary.json')
    with (out/'edges.csv').open() as f:
        r = list(csv.DictReader(f))
    def col(k):
        return np.array([float(x[k]) for x in r])
    x = col('distance')
    fig,axes = plt.subplots(2,2,figsize=(12,7.5),layout='constrained')
    fig.suptitle('KITTI 04    /    Matched PnP inputs, 270 edges',fontsize=16)
    for k,c,txt in [('A','#294a77','A   Stereo XYZ'),('B','#008071','B   Left bearing, same Z')]:
        for a,field,label in [(axes[0,0],'orientation_error_deg','Orientation error (°)'),
                              (axes[0,1],'position_error_m','Position error (m)')]:
            a.plot(x,col(k+'_'+field),color=c,label=txt)
            a.set(ylabel=label,xlabel='Reference distance (m)')
        mean = [s[k]['windows'][L]['rotation_deg_m']['mean'] for L in ('100','200','300')]
        axes[1,0].plot([100,200,300],mean,'o-',color=c)
    axes[0,0].legend()
    axes[1,0].axhline(.02,ls='--',color='#93512a',label='Study target')
    axes[1,0].set(xticks=[100,200,300],xlabel='Window length (m)',ylabel='Mean rotation error (°/m)',ylim=(0,.03))
    axes[1,0].legend()
    p = s['prediction']
    ax = axes[1,1]
    for j,k in enumerate(('median','p90','rmse')):
        delta = [100*(p[y][k]/p[z][k]-1) for z,y in [('AA','BB'),('AA','BA'),('AB','BB')]]
        ax.bar(np.arange(3)+.24*(j-1),delta,width=.23,label=k.upper(),color=['#008071','#294a77','#b57d46'][j])
    ax.axhline(5,ls='--',color='#b02536',label='5% limit')
    ax.axhline(0,color='#444444',lw=.7)
    ax.set(xticks=range(3),xticklabels=['Own geometry','Fixed A','Fixed B'],ylabel='Held-out pixel error change (%)',ylim=(-12,11))
    ax.legend(ncol=4,fontsize=8)
    for a in axes.flat:
        a.spines[['top','right']].set_visible(False)
        a.grid(alpha=.18)
    with (out/'comparison.png').open('xb') as f:
        fig.savefig(f,dpi=160)


if __name__=='__main__':
    main(Path(sys.argv[1]))
