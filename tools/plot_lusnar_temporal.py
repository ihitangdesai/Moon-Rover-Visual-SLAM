"""Render saved temporal measurements only."""
import ast
import csv
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main(out):
    def rows(path):
        return list(csv.DictReader((out/path).read_text().splitlines()))
    data = rows('conditions.csv')
    obs = rows('observations/measurements.csv')
    fig,ax = plt.subplots(2,2,figsize=(12,7),layout='constrained')
    for j,label in enumerate(['static','moving']):
        for k,name,color in zip('BCDEF',['Independent','Uniform','Smooth','Affine','Shuffled smooth'],
                                ['#486795','#9160aa','#007b69','#bb4818','#879299']):
            x = [r for r in data if r['interval']==label and r['case']=='zero' and r['field']==k]
            ax[0,j].plot([float(r['rms_px']) for r in x],[float(r['error_deg']) for r in x],
                         '.-' if k!='F' else 'x--',label=name,color=color)
        ax[0,j].set_title(['Quiet geometry','Moving geometry'][j]+' · synthetic identity')
        ax[0,j].set_ylabel('Rotation error RMS (°, log)')
        ax[0,j].set_yscale('log')
        ax[0,j].set_xlabel('Injected displacement RMS (px)')
        ax[0,j].legend(fontsize=8,ncol=2)
        ax[0,j].grid(alpha=.2)
        x = [r for r in obs if r['interval']==label]
        for k,name,color in [('feature_med','Descriptor','#486795'),('flow_med','LK','#007b69'),
                             ('phase','Phase correlation','#bb4818')]:
            ax[1,j].plot([r['index'] for r in x],[ast.literal_eval(r[k])[0] for r in x],'.-',label=name,color=color)
        ax[1,j].set_title('Recorded horizontal displacement'+(' · weak phase response' if j else ''))
        ax[1,j].set_xlabel('Source index')
        ax[1,j].set_ylabel('Horizontal shift (px)')
        ax[1,j].axhline(0,color='#888888',lw=.7)
        ax[1,j].grid(alpha=.2)
        ax[1,j].legend(fontsize=8,ncol=3)
    with (out/'summary.png').open('xb') as f:
        fig.savefig(f,format='png',dpi=150)
    plt.close(fig)


if __name__=='__main__':
    main(Path(sys.argv[1]))
