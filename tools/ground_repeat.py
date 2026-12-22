# Offset of each wrong long match in fixed world axes, from estimated poses only. No true path.
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from tools.window_score import match
O=Path('/mnt/e/LuSNAR_results');Q=O/'leftover_tilt_v1'
with ProcessPoolExecutor(14) as pool:
    for name,d in (('Moon_2','precise5_Moon_2'),('Moon_3','moon3_precise')):
        M={}
        for g in (5,10,15):
            fs=sorted((Q/d/'step5' if g==5 else O/'local_map_v1'/name/f'step{g}').glob('*.npz'))
            M[g]=dict(zip([int(f.stem)//5 for f in fs],pool.map(match,[(f,g) for f in fs],chunksize=4)))
        P=[np.eye(4)]
        for j in sorted(M[5]): P.append(P[-1]@M[5][j][42][0])
        for g in (10,15):
            rows=[]
            for j,r in M[g].items():
                if r[42] is None: continue
                k=j-g//5; X=P[k]@r[42][0]; rows.append((j*5,*(X[:3,3]-P[j][:3,3]),np.linalg.norm(r[42][0][:3,3]),np.linalg.norm((np.linalg.inv(P[k])@P[j])[:3,3]),len(r[42][2])))
            a=np.array(rows);n=np.linalg.norm(a[:,1:4],axis=1);w=n>1.;tile=(abs(n-4.12)<.3)|(abs(n-4.12*2**.5)<.3)
            print(name,'gap',g,'over 1 m',int(w.sum()),'of',len(a),'at one tile or one diagonal',int(tile.sum()),'between .3 and 1 m',int(((n>.3)&~w).sum()),'size histogram .3-7 m by .5:',np.histogram(n[w],np.arange(.3,7.4,.5))[0])
            for r in a[w][::max(1,int(w.sum()/9))]: print('   frame %d offset right %.2f down %.2f forward %.2f | measured %.2f chained %.2f | points %d'%tuple(r))
