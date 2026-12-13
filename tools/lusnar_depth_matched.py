"""Exploratory paired comparison. Same input identities and IRLS rule throughout."""
from pathlib import Path
import sys
import numpy as np
from tools.lusnar_depth_validation import (WINDOWS,read,sha,load_depth,sample,support_indices,
                                           fit,lift,angle,save_csv)


def main(dataset,captures,out):
    manifest = read(out/'provenance.json')['hashes']
    rows = []
    for label,start in WINDOWS.items():
        for i in range(start,start+8):
            f = captures/label/f'{i:04d}.npz'
            assert all(sha(p)==manifest[str(p)] for p in [f,f.with_suffix('.json')])
            r = read(f.with_suffix('.json'))['frame_info']
            hashes = {}
            z = [load_depth(dataset,r[k],hashes)[0] for k in ['frame_t_number','frame_t1_number']]
            assert all(manifest[k]==v for k,v in hashes.items())
            with np.load(f) as data:
                uv = [data[f'stage2_uv{j}'] for j in range(2)]
                depth = [sample(m,u) for m,u in zip(z,uv)]
                idx = support_indices(*uv,*depth)
                stereo = [data[f'stage2_xyz{j}_mm'][idx]/1000 for j in range(2)]
            assert all(np.all(x[:,2]>0) for x in stereo)
            row = dict(source=i,n=len(idx))
            for name,cloud in [('stereo',stereo),
                    ('bearing',[lift(u[idx],x[:,2]) for u,x in zip(uv,stereo)]),
                    ('pfm',[lift(u[idx],d[idx]) for u,d in zip(uv,depth)])]:
                rot,t,e = fit(cloud[1],cloud[0])
                row[name+'_deg'] = angle(rot)
                row[name+'_m'] = np.linalg.norm(t)
                row[name+'_residual_m'] = e
            rows.append(row)
    save_csv(out/'matched.csv',rows)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
