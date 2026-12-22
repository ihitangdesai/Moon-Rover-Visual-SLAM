"""Save features, stereo matches and 3D points of keyframes, so that loop studies need no second extraction.

  python -m tools.loop_features OUT Moon_2 FIRST LAST [STEP] [WORKERS]

Photos FIRST..LAST in steps of STEP (5). One file per photo, five seeds. The same command resumes. Never opens a true path.
"""
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from tools.live_view import LUSNAR
from tools.lunar_run import LEFT, RIGHT
from tools.recordings import check_settings
from tools.stream_replay import quiet
from tools.tilt_record import SEEDS
from visual_slam.keyframe_vo import KeyframeStereoVO


def estimator(workers=2, cameras=(LEFT, RIGHT), **kwargs):
    return quiet(KeyframeStereoVO, *cameras, workers=workers, window=5, output_dir='/tmp/claude-1000/loop_vo',
                 triangulation_backend='manual', **kwargs)


def pack(keys):
    return np.array([(*k.pt, k.size, k.angle, k.response) for k in keys], np.float32).reshape(-1, 5), \
        np.array([k.octave for k in keys], np.int32)


def unpack(a, octave):
    return [cv.KeyPoint(x, y, s, g, r, int(o)) for (x, y, s, g, r), o in zip(a.tolist(), octave)]


def save(file, features, stereo):
    data = {}
    for side, (keys, desc) in zip('lr', features):
        small = desc.astype(np.uint8)
        if not np.array_equal(small, desc):
            raise ValueError('Descriptors are not whole numbers from 0 to 255')
        data[side+'k'], data[side+'o'] = pack(keys)
        data[side+'d'] = small
    for seed, (matches, (points, _)) in stereo.items():
        data[f'm{seed}'] = np.array(matches, np.int32).reshape(-1, 2)
        data[f'p{seed}'] = np.array(points, float).reshape(-1, 3)
    new = file.with_suffix('.tmp.npz')
    np.savez(new, **data)
    new.replace(file)


def load(file):
    """Everything push() keeps of a keyframe: features, and matches and points per seed."""
    with np.load(file) as z:
        features = [(unpack(z[s+'k'], z[s+'o']), z[s+'d'].astype(np.float32)) for s in 'lr']
        stereo = {}
        for seed in SEEDS:
            matches = [tuple(m) for m in z[f'm{seed}'].tolist()]
            stereo[seed] = matches, (list(z[f'p{seed}']), matches)
    return features, stereo


def main(out, name, first, last, step=5, workers=4):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    check_settings(out, dict(name=name, detector='precise', seeds=list(SEEDS)), '*.npz')
    cv.setNumThreads(1)
    names = sorted(p.name for p in (LUSNAR/name/'image0/color').glob('*.png'))
    core = estimator(int(workers)).core
    for i in range(int(first), int(last)+1, int(step)):
        file = out/f'{i:04}.npz'
        if file.exists():
            continue
        images = [cv.imread(str(LUSNAR/name/k/'color'/names[i]), cv.IMREAD_GRAYSCALE) for k in ('image0', 'image1')]
        features = quiet(core.extract_pair, images)
        save(file, features, {s: quiet(core.stereo, features, s) for s in SEEDS})
    core.close()
    print('done', name, first, last)


if __name__ == '__main__':
    main(*sys.argv[1:])
