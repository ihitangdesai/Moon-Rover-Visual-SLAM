"""Display measured support separately from frozen-pose eligibility."""
import csv
import json
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot(out):
    with (out/'audit/frames.csv').open() as f:
        rows=list(csv.DictReader(f))
    sim=json.loads((out/'order/support.json').read_text())
    fig,(ax,bx)=plt.subplots(1,2,figsize=(11,4.6),layout='constrained')
    x=range(12)
    ax.step(x,[200]+[int(r['active_after']) for r in rows],where='post',color='#657389',label='Active after update')
    ax.plot(x,[200]+[int(r['transfer']) for r in rows],'-o',color='#075985',label='Original IDs still tracked')
    ax.axhline(6,color='#b91c1c',ls=':',label='Minimum shared for BA')
    ax.set(xticks=x,xlabel='Frame',ylabel='Landmarks',title='Original window and tracked identities')
    ax.legend(fontsize=8)
    for idx,k in enumerate([10,11]):
        vals=sim['surviving'][str(k)]
        actual=len(vals['original'])
        bx.bar(idx-.17,actual,width=.32,color='#075985',label='Measured transfers' if not idx else None)
        bx.bar(idx+.17,vals['total'],width=.32,color='#0f766e',label='Simulated eligible transfers' if not idx else None)
        for pos,n in [(idx-.17,actual),(idx+.17,vals['total'])]:
            bx.text(pos,n+1,str(n),ha='center')
    bx.set(xticks=[0,1],xticklabels=['Frame 10','Frame 11'],ylim=(0,62),
           title='Frame 9 capacity release, fixed poses',ylabel='Transfers')
    bx.legend(fontsize=8)
    fig.savefig(out/'support.png',dpi=155)


if __name__=='__main__':
    plot(Path(sys.argv[1]))
