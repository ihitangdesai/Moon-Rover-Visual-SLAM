"""Does aligning ground patches remove the leftover tilt? python -m tools.patch_test RECORDING Moon_1 GAPS.npz OUT.json"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.spatial.transform import Rotation

from tools.leftover_tilt import DEPTHS, solve
from tools.live_view import LUSNAR
from tools.lunar_score import angle, rms
from tools.recordings import photo_poses
from tools.rotation_sources import chain
from tools.tilt_score import ROW, pnp
from visual_slam.patch_align import align_four
from visual_slam.stereo_motion import triangulate
from tools.tilt_score import CAMERA


def step(job):
    folder, name, files, i = job
    cv.setNumThreads(1)
    with np.load(folder/f'step5/{i:04}.npz') as z:
        o = z['obs42'].astype(float)
    o = o[(np.abs(o[:, 1]-o[:, 3]) <= ROW) & (np.abs(o[:, 5]-o[:, 7]) <= ROW)]
    T0, ids = pnp(o)
    if T0 is None:
        raise ValueError(f'No motion for frame {i}: the path cannot be chained')
    o = o[ids]
    images = [cv.imread(str(LUSNAR/name/k/'color'/files[j]), cv.IMREAD_GRAYSCALE) for j in (i-5, i) for k in ('image0', 'image1')]
    n, good = align_four(images, o)
    T = solve(o, T0)
    good &= (np.abs(n[:, 1]-n[:, 3]) <= ROW) & (np.abs(n[:, 5]-n[:, 7]) <= ROW)
    enough = good.sum() >= 30
    a, b = o[good], n[good]
    out = dict(before=T, same_points=solve(a, T) if enough else T, aligned=solve(b, T) if enough else T)
    z = triangulate(o[:, :4], *CAMERA)[good, 2] if enough else np.zeros(0)
    move = b-a
    table = np.array([np.r_[move[m][:, 2:].sum(0), m.sum()] for m in ((z >= lo) & (z < hi) for lo, hi in zip(DEPTHS[:-1], DEPTHS[1:]))])
    return out, table, len(o), int(good.sum()), enough


def main(folder, name, gaps, out):
    files = sorted(p.name for p in (LUSNAR/name/'image0/color').glob('*.png'))
    last = (len(files)-1)//5*5
    with ProcessPoolExecutor(14) as pool:
        rows = list(pool.map(step, [(Path(folder), name, files, i) for i in range(5, last+1, 5)]))
    with np.load(gaps) as z:
        ij, R = z['ij'], z['R']
    truth = photo_poses(name)[::5]
    ref = np.linalg.inv(truth[0]) @ truth
    print(f'{name}: matches kept {sum(r[3] for r in rows)} of {sum(r[2] for r in rows)}, fewest {min(r[3] for r in rows)}, '
          f'steps left unaligned {sum(not r[4] for r in rows)}')
    result = {}
    for k in rows[0][0]:
        P = chain(np.array([r[0][k] for r in rows]))
        t = np.array([Rotation.from_matrix(r.T @ P[i//5][:3, :3].T @ P[j//5][:3, :3]).as_rotvec(degrees=True) for (i, j), r in zip(ij, R)])
        e = np.linalg.norm(P[:, :3, 3]-ref[:, :3, 3], axis=1)
        result[k] = v = dict(tilt=t[:, 0].mean(), tilt_se=t[:, 0].std()/np.sqrt(len(t)/4), gap_deg=np.median(np.linalg.norm(t, axis=1)),
                             height=-(truth[0][:3, :3] @ (P[-1]-ref[-1])[:3, 3])[2], ate=rms(e), end=e[-1],
                             end_deg=float(angle(P[-1][:3, :3].T @ ref[-1][:3, :3])))
        print(f'{k:12}', ' '.join(f'{a} {b:+.4f}' for a, b in v.items()))
    s = sum(r[1] for r in rows)
    print('mean move by depth: source right u v, target left u v, target right u v, count')
    for lo, a in zip(DEPTHS, s):
        print(f'  {lo:4.0f} m', (a[:6]/max(a[6], 1)).round(3), int(a[6]))
    Path(out).write_text(json.dumps({k: {a: float(b) for a, b in v.items()} for k, v in result.items()}, indent=1))


if __name__ == '__main__':
    main(*sys.argv[1:])
