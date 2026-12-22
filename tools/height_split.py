"""Where does the height error come from: rotation or translation? python -m tools.height_split RECORDING Moon_1

Rotation part: our rotations with the reference's steps. Translation part: reference rotations with our steps.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from tools.leftover_tilt import solve
from tools.recordings import photo_poses
from tools.rotation_sources import chain
from tools.tilt_score import ROW, pnp


def step(job):
    with np.load(job) as z:
        o = z['obs42'].astype(float)
    o = o[(np.abs(o[:, 1]-o[:, 3]) <= ROW) & (np.abs(o[:, 5]-o[:, 7]) <= ROW)]
    T, ids = pnp(o)
    if T is None:
        raise ValueError(f'No motion for {job}: the path cannot be chained')
    return solve(o[ids], T)


def main(folder, name):
    G = photo_poses(name)[::5]
    with ProcessPoolExecutor(14) as pool:
        T = np.array(list(pool.map(step, [Path(folder)/f'step5/{5*i:04}.npz' for i in range(1, len(G))], chunksize=4)))
    ref = np.linalg.inv(G[:-1]) @ G[1:]
    up = -G[0][:3, :3][2]  # world z down in the first camera's axes
    height = lambda S: (chain(S)[:, :3, 3]-chain(ref)[:, :3, 3]) @ up
    mix = lambda R, t: np.concatenate([np.concatenate([R[:, :3, :3], t[:, :3, 3:]], 2), ref[:, 3:]], 1)
    parts = dict(all=height(T), rotation=height(mix(T, ref)), translation=height(mix(ref, T)))
    marks = np.linspace(0, len(G)-1, 7).astype(int)
    print(name, 'height error in m, up is positive, at', (100*marks/(len(G)-1)).round().astype(int), '% of the route')
    for k, v in parts.items():
        print(f'  {k:12}', v[marks].round(2))
    D = np.linalg.inv(ref) @ T
    r = Rotation.from_matrix(D[:, :3, :3]).as_rotvec(degrees=True)
    still = np.linalg.norm(ref[:, :3, 3], axis=1) < .3
    ok = np.ones(len(r), bool)
    if name == 'Moon_1':
        ok[23:27] = False  # frames 115-135, where the reference is unreliable
    for title, m in (('all', ok), ('first third', ok & (np.arange(len(r)) < len(r)/3)), ('last third', ok & (np.arange(len(r)) >= 2*len(r)/3)),
                     ('hardly moving', ok & still), ('moving', ok & ~still)):
        if m.sum() > 5:
            print(f'  pitch error per 5-frame step, {title:13} {r[m, 0].mean():+.5f} ± {r[m, 0].std()/np.sqrt(m.sum()):.5f} deg, median {np.median(r[m, 0]):+.5f}, {m.sum()} steps')
    d = np.linalg.norm(T[:, :3, 3], axis=1).sum()/np.linalg.norm(ref[:, :3, 3], axis=1).sum()
    q = T[~still, :3, 3]/np.linalg.norm(T[~still, :3, 3], axis=1)[:, None]-ref[~still, :3, 3]/np.linalg.norm(ref[~still, :3, 3], axis=1)[:, None]
    print(f'  length ratio {d:.5f}, direction of travel off by x {np.degrees(q[:, 0].mean()):+.4f} y {np.degrees(q[:, 1].mean()):+.4f} deg (y down)')
    size = np.linalg.norm(ref[:, :3, 3], axis=1)
    turn = np.linalg.norm(Rotation.from_matrix(ref[:, :3, :3]).as_rotvec(degrees=True), axis=1)
    pitch = Rotation.from_matrix(ref[:, :3, :3]).as_rotvec(degrees=True)[:, 0]
    print('  correlation of pitch error with step length %.2f, turn %.2f, reference pitch %.2f' % tuple(np.corrcoef(r[ok, 0], x[ok])[0, 1] for x in (size, turn, pitch)))
    return r


if __name__ == '__main__':
    main(*sys.argv[1:])
