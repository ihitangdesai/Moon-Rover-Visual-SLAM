# Compares each long match with the chained 5-frame motion. No true path.
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from tools.window_score import match,SEEDS
O=Path('/mnt/e/LuSNAR_results');Q=O/'leftover_tilt_v1'
with ProcessPoolExecutor(14) as pool:
    for name,d in (('Moon_1','precise5_Moon_1'),('Moon_2','precise5_Moon_2'),('Moon_3','moon3_precise')):
        F={g:sorted((Q/d/'step5' if g==5 else O/'local_map_v1'/name/f'step{g}').glob('*.npz')) for g in (5,10,15)}
        M={g:dict(zip([int(f.stem)//5 for f in fs],pool.map(match,[(f,g) for f in fs],chunksize=4))) for g,fs in F.items()}
        bad=[]
        for g in (10,15):
            for j,row in M[g].items():
                for s in SEEDS:
                    if row[s] is None: continue
                    T=np.eye(4)
                    for k in range(j-g//5+1,j+1): T=T@M[5][k][s][0]
                    D=np.linalg.inv(T)@row[s][0];m=np.linalg.norm(D[:3,3]);a=np.degrees(np.arccos(np.clip((np.trace(D[:3,:3])-1)/2,-1,1)))
                    bad.append((m,a,g,j*5,s,len(row[s][2]),np.sqrt(np.linalg.eigvalsh(row[s][1])[0])))
        b=np.array(bad);print(name,'disagreement median mm',round(1000*np.median(b[:,0]),1),'99% mm',round(1000*np.percentile(b[:,0],99),1),'over .3 m or 3 deg:',int(((b[:,0]>.3)|(b[:,1]>3)).sum()),'of',len(b))
        for r in sorted(bad,reverse=True)[:6]: print('   m %.2f deg %.1f gap %d frame %d seed %d points %d weakest info %.1f'%r)
