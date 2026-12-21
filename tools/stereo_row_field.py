"""Exploratory: vertical stereo offset (left minus right row) by image column, without SIFT.

KITTI 04 frames 0-40 step 4. Shi-Tomasi corners, pyramidal LK left to right, forward-backward
check, no epipolar constraint. Compared with single-view SIFT. No reference poses.
"""
import cv2 as cv
import numpy as np

from tools.kitti_dataset import KittiDataset

EDGES = np.linspace(0, 1226, 7)


def flow(a, b):
    p = cv.goodFeaturesToTrack(a, 3000, .01, 6)
    opt = dict(winSize=(21, 21), maxLevel=5,
               criteria=(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 50, .001))
    q, ok, _ = cv.calcOpticalFlowPyrLK(a, b, p, None, **opt)
    r, back, _ = cv.calcOpticalFlowPyrLK(b, a, q, None, **opt)
    keep = (ok[:, 0] == 1) & (back[:, 0] == 1) & (np.linalg.norm(p-r, axis=2)[:, 0] < .1)
    return p[keep, 0], q[keep, 0]


def sift(a, b):
    s = cv.SIFT_create(3000)
    (ka, da), (kb, db) = s.detectAndCompute(a, None), s.detectAndCompute(b, None)
    m = [x for x, y in cv.BFMatcher().knnMatch(da, db, k=2) if x.distance < .7*y.distance]
    return tuple(np.array([k[i].pt for i in ids]) for k, ids in
                 ((ka, [x.queryIdx for x in m]), (kb, [x.trainIdx for x in m])))


def main():
    d = KittiDataset('/mnt/e/KITTI-Odometry/verified', '04')
    for name, match in (('LK flow', flow), ('SIFT one view', sift)):
        parts = []
        for i in range(0, 41, 4):
            a, b = match(*[cv.imread(str(p), 0) for p in (d.frame(i).left, d.frame(i).right)])
            ok = (a[:, 0]-b[:, 0] > 1) & (np.abs(a[:, 1]-b[:, 1]) < 3)
            parts.append(np.c_[np.full(ok.sum(), i), a[ok, 0], a[ok, 1]-b[ok, 1]])
        z = np.vstack(parts)
        col = np.digitize(z[:, 1], EDGES[1:-1])
        print(name, 'n', np.bincount(col, minlength=6))
        print('  median dy px', [round(float(np.median(z[col == c, 2])), 3) for c in range(6)])
        per = [[np.median(z[(col == c) & (z[:, 0] == i), 2]) for i in range(0, 41, 4)
                if ((col == c) & (z[:, 0] == i)).sum() > 5] for c in range(6)]
        print('  sd over frames ', [round(float(np.std(v)), 3) for v in per])


if __name__ == '__main__':
    main()
