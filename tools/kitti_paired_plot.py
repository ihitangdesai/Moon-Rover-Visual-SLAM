"""Display every attempted edge, component and eligible KITTI window."""
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

NAVY,TEAL,ORANGE,RED = '#284b73','#007b74','#bf6300','#b03542'
COLORS = dict(native=NAVY,recovered=TEAL,rejected=RED)
COLORS['failed fallback'] = RED


def main(out):
    dest = out/'scores'
    def rows(name):
        with (dest/(name+'.csv')).open(newline='') as f:
            return list(csv.DictReader(f))

    def save(fig,name):
        for ax in fig.axes:
            ax.grid(alpha=.15)
            ax.spines[['top','right']].set_visible(False)
        with (dest/(name+'.png')).open('xb') as f:
            fig.savefig(f,dpi=155)
        plt.close(fig)

    pairs = rows('pairs')
    b = pairs[270:]
    x = np.array([float(r['distance_m']) for r in b])
    frame = np.arange(1,271)
    fig,axes = plt.subplots(4,1,figsize=(12,8),height_ratios=[1,1,2,2],layout='constrained')
    fig.suptitle('KITTI 04   /   Tracking and one-step camera errors',fontsize=16)
    for j,coord in enumerate([frame,x]):
        ax = axes[j]
        for y,rr in enumerate([b,pairs[:270]]):
            ax.scatter(coord,[y]*270,c=[COLORS[r['category']] for r in rr],marker='|',s=200)
        ax.set(yticks=[0,1],yticklabels=['B','A'],ylim=(-.6,1.6),xlim=(0,coord[-1]+1),
               xlabel='Target frame' if j==0 else 'Reference distance (m)')
    axes[0].set_title('Blue = native    /    green = recovered    /    red = rejected',fontsize=10)
    for ax,key,title,scale in [(axes[2],'rpe_m','Translation (mm)',1000),(axes[3],'rpe_deg','Rotation (°)',1)]:
        for cat,color in [('native',NAVY),('recovered',TEAL)]:
            ids = [j for j,r in enumerate(b) if r['category']==cat]
            ax.scatter(x[ids],[scale*float(b[j][key]) for j in ids],s=12,color=color,
                       label='Shared native' if cat=='native' else 'B recovery')
        ax.set(xlim=(0,x[-1]+1),ylabel=title,ylim=(0,None))
    axes[2].legend(ncol=2,fontsize=9)
    axes[3].set_xlabel('Reference distance (m)')
    save(fig,'tracking')

    summary = json.loads((dest/'summary.json').read_text())
    fig,axes = plt.subplots(2,2,figsize=(12,8),layout='constrained')
    fig.suptitle('KITTI 04   /   Component-local drift · no fitted alignment',fontsize=16)
    for label,c,rr in [('A',ORANGE,pairs[:270]),('B',TEAL,b)]:
        segs = summary[label]['segments']
        for j,s in enumerate(segs):
            axes[0,0].plot([s['start'],s['end']],[s['segment']]*2,lw=3,color=c,
                           label=label if j==0 else None)
        for ax,k,title in zip(axes[1],['position_error_m','orientation_error_deg'],
                              ['3D position error (m)','Full orientation error (°)']):
            values = [float(r[k]) if r[k] else np.nan for r in rr]
            ax.plot(x,values,'.-',ms=3,lw=1,color=c,label=label)
            ax.set(xlabel='Reference distance (m)',ylabel=title)
    axes[0,0].set(xlabel='Frame',ylabel='Component ID',title='Connected runs only')
    traj = rows('trajectory')
    ax = axes[0,1]
    for j,s in enumerate(summary['B']['segments']):
        subset = [r for r in traj if r['profile']=='B' and int(r['segment'])==s['segment']]
        for col,name,c in [('local_reference','Reference',NAVY),('estimate','B',TEAL)]:
            T = np.array([json.loads(r[col]) for r in subset])
            ax.plot(T[:,2,3],T[:,0,3],color=c,lw=1.6,label=name if j==0 else None)
    ax.set(xlabel='Forward z (m)',ylabel='Right x (m)',title='B and reference · local origins, unequal axes')
    for ax in fig.axes:
        ax.legend()
    save(fig,'drift')

    wins = rows('windows')
    fig,axes = plt.subplots(2,3,figsize=(13,6),layout='constrained',sharey='row')
    fig.suptitle('KITTI 04   /   Distance windows · missing windows excluded from errors',fontsize=15)
    for j,L in enumerate((100,200,300)):
        for z,(k,unit) in enumerate([('translation_pct','Translation (%)'),('rotation_deg_m','Rotation (°/m)')]):
            ax = axes[z,j]
            counts = []
            for name,color in [('A',ORANGE),('B',TEAL)]:
                pop = [r for r in wins if r['profile']==name and int(r['length'])==L]
                valid = [r for r in pop if r['valid']=='True']
                counts.append(f'{name} {len(valid)}/{len(pop)}')
                ax.scatter([int(r['start']) for r in valid],[float(r[k]) for r in valid],s=28,c=color,label=name)
            ax.set_xlim(-5,max(int(r['start']) for r in pop)+5)
            if not z:
                ax.set_title(f'{L} m   ·   '+', '.join(counts))
            if j==0:
                ax.set_ylabel(unit)
            if z:
                ax.set_xlabel('Start frame')
    axes[0,0].legend()
    for ax in axes[:,0]:
        ax.set_ylim(bottom=0)
    save(fig,'windows')


if __name__=='__main__':
    main(Path(sys.argv[1]))
