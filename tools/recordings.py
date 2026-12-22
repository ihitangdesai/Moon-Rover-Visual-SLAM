"""Shared checks for recordings: whose settings a folder holds, and which true pose belongs to which photo."""
import json
import time
from pathlib import Path

import numpy as np

from tools.live_view import LUSNAR, true_path


def check_settings(out, settings, data='step5/*.json'):
    """One kind of recording per folder. The first part to arrive writes the settings, every other part must match them."""
    note = Path(out)/'settings.json'
    if not note.exists() and any(Path(out).glob(data)) and not note.exists():
        raise SystemExit(f'{out} holds a recording without settings')
    try:
        with note.open('x') as f:
            f.write(json.dumps(settings))
    except FileExistsError:
        pass
    for _ in range(100):  # another part may still be writing it
        try:
            found = json.loads(note.read_text())
            break
        except json.JSONDecodeError:
            time.sleep(.05)
    else:
        raise SystemExit(f'{note} is damaged')
    if found != settings:
        raise SystemExit(f'{out} holds a recording with other settings')


def photo_times(name):
    return sorted(int(f.stem) for f in (LUSNAR/name/'image0/color').glob('*.png'))


def require(folder, name, detector):
    """Stop unless folder is a complete 5-frame recording of this sequence with this detector."""
    folder = Path(folder)
    note = folder/'settings.json'
    if note.exists():
        found = json.loads(note.read_text())
        if (found['name'], found['detector']) != (name, detector):
            raise SystemExit(f"{folder} is {found['name']} with the {found['detector']} detector, not {name} with {detector}")
    elif detector != 'default':  # recordings from before the settings file all used the default detector
        raise SystemExit(f'{folder} does not say which detector it used')
    count, want = len(list((folder/'step5').glob('*.npz'))), (len(photo_times(name))-1)//5
    if count != want:
        raise SystemExit(f'{folder} has {count} steps, {name} needs {want}')


def poses_at(photos, times, poses):
    """True poses matched to photos by time. Rows can be repeated in the file, so counting rows is not safe."""
    photos, times = np.asarray(photos), np.asarray(times)
    at = np.abs(times[None]-photos[:, None]).argmin(1)
    if np.abs(times[at]-photos).max() > 1000:
        raise ValueError('A photo has no true pose')
    values, counts = np.unique(times, return_counts=True)
    for t in values[counts > 1]:
        same = poses[times == t]
        if np.abs(same-same[0]).max() > 1e-3:
            raise ValueError('Repeated true poses disagree')
    return poses[at]


def photo_poses(name):
    return poses_at(photo_times(name), *true_path(name))
