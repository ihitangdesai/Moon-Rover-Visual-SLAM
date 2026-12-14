"""Summaries from sealed 04 predictions and diagnostic tables."""
import csv
from pathlib import Path
import sys
import numpy as np
from scipy.stats import spearmanr
from tools.kitti_rotation import length, fields, table


def col(rows,key):
    return np.array([float(r[key]) for r in rows])


def vec(rows,name):
    return np.column_stack([col(rows,name+'_'+k) for k in 'xyz'])


def rms(x):
    return np.sqrt(np.mean(x**2))


def describe(name,p,t):
    denom = length(p)*length(t)
    valid = denom>0
    cos = (p*t).sum(1)[valid]/denom[valid]
    s = dict(test=name,n=len(p),pred_rms=rms(length(p)),actual_rms=rms(length(t)),
             diff_rms=rms(length(p-t)),direction_count=len(cos),
             positive=np.mean(cos>0),median_cos=np.median(cos))
    fields(s,'mean',p.mean(0))
    fields(s,'target',t.mean(0))
    fields(s,'pearson',[np.corrcoef(x,y)[0,1] for x,y in zip(p.T,t.T)])
    return s


def main(o):
    def read(name):
        with (o/(name+'.csv')).open() as f:
            return list(csv.DictReader(f))
    m,s,r = map(read,['measurements','spatial','regions'])
    groups,models = [],[]
    for k,values in [('all',['all']),('category',['native','recovery']),('third',['0','1','2']),
                     ('region',['straight','turn'])]:
        for val in values:
            a = [x for x in m if k=='all' or x[k]==val]
            w = vec(a,'fixed')
            d = dict(group=val,n=len(a),positive=sum(col(a,'axial')>0),projection=sum(col(a,'axial')),
                     rms=rms(length(w)),gt_angle=np.mean(col(a,'gt_deg')))
            fields(d,'mean',w.mean(0))
            for name in ['depth','far','cells','inliers','condition','gt_u','gt_v','fit_u','fit_v','stereo','temporal']:
                d[name] = np.median(col(a,name))
            groups.append(d)
            for z in ('linear','normal','off'):
                models.append(describe(val+'_'+z,vec(a,z),w))
    for side in ['both','left','right']:
        pop = [x for x in s if side=='both' or x['side']==side]
        for key in ['linear','normal','own']:
            models.append(describe(side+'_'+key,vec(pop,key),vec(pop,'opposite')))
    assoc = []
    for k in ('gt_m','estimate_m','gt_deg','distance','depth','far','cx','cy','n','inliers','ratio','cells',
              'peak','condition','stereo','right','off_px','temporal','ref_px','gt_u','gt_v','fit_u','fit_v','flow_u','flow_v'):
        x = col(m,k)
        assoc.append(dict(key=k,median=np.median(x),**{j:spearmanr(x,col(m,j)).statistic
            for j in ['degrees','axial','fixed_x','fixed_y','fixed_z']}))
    regions = []
    for group,n in [('cell',24),('depth',4)]:
        for i in range(n):
            a = [x for x in r if x['group']==group and int(x['label'])==i and int(x['used'])]
            weights = col(a,'used')
            if len(a):
                regions.append(dict(group=group,label=i,edges=len(a),points=int(sum(weights)),
                    **{k:np.average(col(a,k),weights=weights) for k in a[0] if k.endswith(('_u','_v','_norm'))}))
    for name,rows in [('groups',groups),('response',models),('associations',assoc),('field',regions)]:
        table(o/(name+'.csv'),rows)


if __name__=='__main__':
    main(Path(sys.argv[1]))
