"""Turn a recorded lunar run into compact files for the replay site.

  python -m tools.export_web RUN OUT

Points and matches are thinned for display. True counts are kept in run.json.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.spatial.transform import Rotation

from tools.lunar_score import angle, load, published_mount, reference
from tools.lunar_run import ROOT

SIZE, FEATURES, MATCHES = 640, 1400, 420
HERO = range(290, 362)  # full-size photos for the opening
# Body axes (forward, right, down) to screen axes (right, up, back).
VIEW = np.array([[0, 1, 0], [0, 0, -1], [-1, 0, 0.]])


def thin(points, count, cell):
    """Spread the choice over the image: one per cell first, then fill at random."""
    order = np.random.default_rng(0).permutation(len(points))
    _, first = np.unique((points[order, :2]//cell).astype(int), axis=0, return_index=True)
    chosen = order[np.sort(first)]
    if len(chosen) > count:
        chosen = np.random.default_rng(1).choice(chosen, count, replace=False)
    return chosen


def frame(job):
    run, out, i, name = job
    cv.setNumThreads(1)
    pair = [cv.imread(str(ROOT/k/'color'/name), cv.IMREAD_GRAYSCALE) for k in ('image0', 'image1')]
    for side, im in zip('LR', pair):
        cv.imwrite(str(out/'images'/f'{side}{i:04}.webp'), cv.resize(im, (SIZE, SIZE), interpolation=cv.INTER_AREA),
                   [cv.IMWRITE_WEBP_QUALITY, 66])
    with np.load(run/'frames'/f'{i:04}.npz') as z:
        z = {k: z[k] for k in z.files}
    left, right = (z[k][thin(z[k], FEATURES, 14)] for k in ('left', 'right'))
    s, xyz = z['stereo'], z['xyz_m']
    row = np.abs(s[:, 1]-s[:, 3]) < 1.5
    s, xyz = s[row], xyz[row]
    pick = thin(s, MATCHES, 34)
    t = z['motion'][z['inlier']] if 'motion' in z else np.zeros((0, 4), np.float32)
    flow = t[thin(t, MATCHES, 34)] if len(t) else t
    blocks = [left, right, np.c_[s[pick], xyz[pick]], flow]
    head = np.array([len(b) for b in blocks], '<u4')
    (out/'frames'/f'{i:04}.bin').write_bytes(head.tobytes()+b''.join(b.astype('<f4').tobytes() for b in blocks))
    # Candidate map points: tight stereo row agreement, within 45 m.
    near = (np.abs(s[:, 1]-s[:, 3]) < .75) & (xyz[:, 2] < 45)
    uv = np.clip(s[near, :2].round().astype(int), 0, 1023)
    # Features sit on the brightest and darkest specks, so shade by the ground around them.
    shade = cv.GaussianBlur(pair[0], (0, 0), 5)[uv[:, 1], uv[:, 0]]
    return xyz[near], shade


def main(run, out):
    run, out = Path(run), Path(out)
    for k in ('images', 'frames', 'hero'):
        (out/k).mkdir(parents=True, exist_ok=True)
    names = sorted(p.name for p in (ROOT/'image0/color').glob('*.png'))
    for i in HERO:
        cv.imwrite(str(out/'hero'/f'{i:04}.webp'), cv.imread(str(ROOT/'image0/color'/names[i]), cv.IMREAD_GRAYSCALE),
                   [cv.IMWRITE_WEBP_QUALITY, 68])
    rows, path = load(run), json.loads((run/'path.json').read_text())
    G, M = reference(rows), published_mount()
    B = np.linalg.inv(G[:-1]) @ G[1:]
    E = np.linalg.inv(M) @ B @ M
    turn = VIEW @ M[:3, :3]
    poses = [np.eye(4)]
    for r in rows:
        poses.append(poses[-1] @ np.array(r['T']))
    np.testing.assert_allclose([p[:3, 3] for p in poses], [p['vo'] for p in path], atol=1e-9)
    dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(G[:, :3, 3], axis=0), axis=1))]

    seen, position, shades, ends = set(), [], [], []
    with ProcessPoolExecutor(14) as pool:
        for i, (xyz, shade) in enumerate(pool.map(frame, [(run, out, i, n) for i, n in enumerate(names)], chunksize=4)):
            world = (xyz @ poses[i][:3, :3].T+poses[i][:3, 3]) @ turn.T
            # Fine spacing near the rover, coarse for distant terrain. First sighting wins.
            size = np.where(xyz[:, 2] < 6, .03, np.where(xyz[:, 2] < 14, .09, .4))
            keys = np.c_[(world/size[:, None]).round().astype(int), (size*1000).astype(int)]
            for key, p, c in zip(map(tuple, keys.tolist()), world, shade):
                if key not in seen:
                    seen.add(key)
                    position.append(p)
                    shades.append(c)
            ends.append(len(position))
    P = np.array(position)
    low, span = P.min(0), float(np.ptp(P, axis=0).max())
    q = np.round((P-low)/span*65535).astype('<u2')
    (out/'map.bin').write_bytes(q.tobytes()+np.array(shades, np.uint8).tobytes())

    frames = []
    for i in range(len(names)):
        r = rows[i-1] if i else None
        with np.load(run/'frames'/f'{i:04}.npz') as z:
            counts = [len(z['left']), len(z['right']), len(z['stereo'])]
        T = np.array(r['T']) if i else np.eye(4)
        D = np.linalg.inv(T) @ E[i-1] if i else np.eye(4)
        frames.append(dict(
            p=(turn @ poses[i][:3, 3]).round(4).tolist(), truth=(turn @ path[i]['reference']).round(4).tolist(),
            q=Rotation.from_matrix(turn @ poses[i][:3, :3]).as_quat().round(6).tolist(),
            d=round(float(dist[i]), 3), err=round(path[i]['error_m'], 4), errDeg=round(path[i]['error_deg'], 4),
            move=round(float(np.linalg.norm(T[:3, 3])), 4), turn=round(float(angle(T[:3, :3])), 4),
            moveErr=round(float(np.linalg.norm(D[:3, 3])), 5), turnErr=round(float(angle(D[:3, :3])), 4),
            counts=counts+([r['temporal'], r['used'], r['inliers']] if i else [0, 0, 0]),
            t=round((int(names[i][:-4])-int(names[0][:-4]))/1e9, 3)))
    (out/'run.json').write_text(json.dumps(dict(
        name='Moon_1', source='LuSNAR', size=1024, focal=610.17784, baseline=.31,
        map=dict(count=len(P), low=low.tolist(), span=span, ends=ends), frames=frames), separators=(',', ':')))
    print('map points', len(P), 'extent', np.ptp(P, axis=0).round(1))


if __name__ == '__main__':
    main(*sys.argv[1:])
