"""Exploratory follow-up to LUNAR_BASELINE_PLAN.md: is the published mount consistent with Moon_1?"""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from tools.lunar_score import angle, load, published_mount, reference, rms


def main(out):
    rows = load(Path(out))
    G = reference(rows)
    D = np.array([r['T'] for r in rows])
    B = np.linalg.inv(G[:-1]) @ G[1:]
    M = published_mount()
    step, turn = np.linalg.norm(B[:, :3, 3], axis=1), angle(B[:, :3, :3])
    straight = (turn < .05) & (step > .05)
    # Travel direction while driving straight does not depend on the lever arm much.
    unit = lambda x: x/np.linalg.norm(x, axis=1, keepdims=True)
    cam, body = unit(D[straight, :3, 3]) @ M[:3, :3].T, unit(B[straight, :3, 3])
    mean = np.degrees((cam-body).mean(0))
    print('straight edges', straight.sum(), 'mean direction offset deg (yaw, pitch):', mean[1:].round(3))
    turning = turn > .2
    for name, lever in (('published', M[:3, 3]), ('zero', np.zeros(3)), ('no forward', M[:3, 3]*[0, 1, 1]),
                        ('no height', M[:3, 3]*[1, 1, 0])):
        X = M.copy()
        X[:3, 3] = lever
        E = np.linalg.inv(X) @ B @ X
        d = np.linalg.norm(E[turning, :3, 3]-D[turning, :3, 3], axis=1)
        print(f'lever {name:10s} turning edges {turning.sum()} translation rmse {1000*rms(d):.2f} mm')
    E = np.linalg.inv(M) @ B @ M
    wd, wb = (np.degrees(Rotation.from_matrix(X[:, :3, :3]).as_rotvec()) for X in (D, E))
    print('frame: vo rotvec | reference rotvec (camera x right, y down, z forward, deg)')
    for i in range(116, 131):
        print(i, wd[i].round(3), wb[i].round(3))
    e = wd-wb
    print('error mean', e.mean(0).round(4), 'sd', e.std(0).round(4))
    c = [float(np.corrcoef(e[:-1, k], e[1:, k])[0, 1]) for k in range(3)]
    print('lag-1 correlation', np.round(c, 3))
    for lag in (-1, 0, 1):
        a, b = wd[max(0, lag):len(wd)+min(0, lag)], wb[max(0, -lag):len(wb)+min(0, -lag)]
        print('reference shift', lag, 'rotation rmse', round(rms(np.linalg.norm(a-b, axis=1)), 4))
    P = Q = np.eye(4)
    dist = 0
    for i in range(1093):
        P, Q, dist = P @ D[i], Q @ E[i], dist+step[i]
        if (i+1) % 156 == 0 or i == 1092:
            v = P[:3, 3]-Q[:3, 3]
            print(f'frame {i+1} at {dist:.0f} m: error {np.linalg.norm(v):.2f} m {v.round(2)} rotation {angle(P[:3,:3].T@Q[:3,:3]):.2f} deg')


if __name__ == '__main__':
    main(sys.argv[1])
