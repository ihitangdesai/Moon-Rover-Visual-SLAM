"""Describe all events and fixed-population tail influence without refitting."""
import sys
import csv
from pathlib import Path
import numpy as np


def table(name):
    with (Path(sys.argv[1])/(name+'.csv')).open() as f:
        rows=list(csv.DictReader(f))
    def values(key):
        return np.array([float(r[key]) for r in rows])
    return values


if __name__=='__main__':
    np.set_printoptions(precision=6,suppress=True)
    u=table('updates')
    print('harmful',sum(u('delta_error')>0),'factors',sum(u('projection_factors')))
    top=np.argsort(-u('delta_error'))[:5]
    print('top',u('frame')[top])
    for key in 'support depth z90 age bins vertical birth_left left_before left_after move'.split():
        print(key,np.median(u(key)[top]),np.median(np.delete(u(key),top)))
    for key in ['shift_z','future_z','delta_error']:
        x=u(key)
        print(key,'positive',sum(x>0),'top5 sum',sum(x[top]),'total',sum(x))
    for r in np.array_split(np.arange(40),4):
        ind=np.isin(u('frame'),r+1)
        print('through',r[-1]+1,'instantaneous xyz sum',np.array([u('shift_'+k)[ind].sum() for k in 'xyz']))
    for name in ['poses','points','factors','revisions']:
        a=table(name)
        print(name,len(a('update')))
        if name=='points':
            print('point shift',np.percentile(a('shift'),[50,90,100]),len(set(a('lm'))))
        if name=='factors':
            for stage in ('pre','post'):
                e=np.hstack([np.hypot(a(stage+k+'u'),a(stage+k+'v')) for k in 'LR'])
                print(stage,np.percentile(e,[50,90,100]),np.sqrt(np.mean(e**2)))
        if name=='revisions':
            for j in u('frame')[top]:
                i=np.flatnonzero((a('update')==j)&(a('target')==j))[0]
                print(j,a('pre_p90')[i],a('post_p90')[i])
    h=table('held')
    for key in ['p90','above_A90','omit90']:
        x,y,z=h(key).reshape(3,40)
        d=z-x
        print(key,'worse better equal',sum(d>1e-8),sum(d< -1e-8),sum(abs(d)<=1e-8),
              'totals',x.sum(),z.sum(),'range',min(d),max(d))
        i=np.argsort(-d)[:5]
        print(i+1,d[i])
    m=table('motion')
    for k in ('position','error_z'):
        print(k,m(k).reshape(3,40)[:,9::10])
    a=table('components')
    for j in (0,2):
        R,T=[np.array([a(name+'_'+k).reshape(6,41)[j] for k in 'xyz']) for name in 'RT']
        print('mean cross term',2*np.mean(np.sum(R*T,axis=0)))
