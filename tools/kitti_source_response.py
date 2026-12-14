"""Supplementary source-only linear sensitivity. No target motion or GT in predictor."""
from pathlib import Path
import sys
import numpy as np
from tools.kitti_rotation import (verify, population, halves, derivatives, project,
                                  table, fields, seed)


def contributions(X,L,K):
    J = derivatives(X,K).reshape(-1,6)
    t,r = J[:,:3],J[:,3:]
    u = r-t@np.linalg.lstsq(t,r,rcond=1e-10)[0]
    influence = -np.degrees(np.linalg.pinv(u)).reshape(3,len(X),2)
    return influence*(L-project(X,K))[None,:,:]


def main(root,run,out):
    seed()
    data,cfg = verify(root,run)
    K = data.P[0][:,:3]
    rows = []
    for i in range(270):
        b,a,_ = population(run,i,cfg)
        X,L,R = a['xyz'][:,0]/1000,a['uv'][:,0],a['uv'][:,1]
        for name,idx in dict(full=np.arange(len(X)),**halves(a)).items():
            parts = contributions(X[idx],L[idx],K)
            row = dict(source=i,side=name,n=len(idx))
            fields(row,'source_response',parts.sum(axis=(1,2)))
            for j,axis in enumerate('uv'):
                fields(row,axis,parts[:,:,j].sum(axis=1))
            for j in range(4):
                band = np.searchsorted([10,20,40],X[idx,2],side='right')==j
                fields(row,'band'+str(j),parts[:,band].sum(axis=(1,2)))
            for j in range(6):
                zone = np.clip((L[idx,0]*6/1226).astype(int),0,5)==j
                dv = (L[idx,1]-R[idx,1])[zone]
                row['count'+str(j)] = len(dv)
                row['dv_sum'+str(j)] = sum(dv)
                fields(row,'column'+str(j),parts[:,zone].sum(axis=(1,2)))
            rows.append(row)
    table(out/'source_response.csv',rows)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
