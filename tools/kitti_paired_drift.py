"""Descriptive attribution of the continuous B endpoint. No estimator calls."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from tools.kitti04_metrics import table


def main(run):
    directory = run/'scores'
    def read(name):
        with (directory/name).open(newline='') as f:
            return [r for r in csv.DictReader(f) if r['profile']=='B']

    traj = read('trajectory.csv')
    edges = read('pairs.csv')
    if len(traj)!=271 or len(edges)!=270 or len({r['segment'] for r in traj})!=1:
        raise ValueError('Requires one complete track')
    # Q_i = V_i G_i^T in the initial camera basis. Q_i^T Q_{i+1}
    # is the increment error conjugated by G_i into that same basis.
    v,g = (np.array([json.loads(r[k]) for r in traj]) for k in ('estimate','local_reference'))
    q = v[:,:3,:3] @ g[:,:3,:3].transpose(0,2,1)
    w = np.degrees(Rotation.from_matrix(q[:-1].transpose(0,2,1) @ q[1:]).as_rotvec())
    final = np.degrees(Rotation.from_matrix(q[-1]).as_rotvec())
    unit = final/np.linalg.norm(final)
    np.testing.assert_allclose(np.linalg.norm(w,axis=1),[float(r['rpe_deg']) for r in edges],atol=1e-9)
    direct = np.diff(g[:,:3,3],axis=0)
    delta = np.diff(v[:,:3,3],axis=0)
    rotated = np.einsum('kji,kj->ki',q[:-1],delta)
    shift,turn = rotated-direct,delta-rotated
    np.testing.assert_allclose((shift+turn).sum(axis=0),v[-1,:3,3]-g[-1,:3,3],atol=1e-8)
    rows = []
    for i,r in enumerate(edges):
        assert int(r['source'])==i and int(traj[i]['id'])==i
        rows.append(dict(source=i,category=r['category'],signed_step_deg=w[i].tolist(),
                         along_endpoint_axis_deg=w[i]@unit,shift_m=shift[i].tolist(),turn_m=turn[i].tolist()))
    print('Final rotation vector in degrees',final)
    for label in ('native','recovered'):
        mask = np.array([r['category']==label for r in edges])
        print(label,mask.sum(),'positive',sum(w[mask]@unit>0),'sum of step vectors',
              w[mask].sum(axis=0),'axial sum',sum(w[mask]@unit),'direct translation',shift[mask].sum(axis=0))
    table(directory/'signed_drift.csv',rows)


if __name__=='__main__':
    main(Path(sys.argv[1]))
