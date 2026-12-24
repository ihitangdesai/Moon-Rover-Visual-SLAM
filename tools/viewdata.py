"""What the site and the live view draw for one frame. Display only: nothing here feeds the estimator."""
import cv2 as cv
import numpy as np

FEATURES, MATCHES = 1400, 420
# Body axes (forward, right, down) to screen axes (right, up, back).
VIEW = np.array([[0, 1, 0], [0, 0, -1], [-1, 0, 0.]])


def watch(core):
    """Record the matches the estimator uses. Every call passes through unchanged."""
    seen = {}
    temporal, pnp = core.temporal, core.estimate_pose_change_pnp

    def watch_temporal(a, b, seed=None):
        matches = temporal(a, b, seed)
        if getattr(core, 'side_match', False):
            return matches
        seen['temporal'] = np.array([(*a[0][m.queryIdx].pt, *b[0][m.trainIdx].pt) for m in matches],
                                    np.float32).reshape(-1, 4)
        return matches

    def watch_pnp(points, info, *args, **kwargs):
        result = pnp(points, info, *args, **kwargs)
        if getattr(core, 'side_match', False):
            return result
        used = np.array([(*q['kp_t_pt'], *q['kp_t1_pt']) for q in info], np.float32).reshape(-1, 4)
        mask = np.zeros(len(used), bool)
        mask[result[2].get('inlier_indices', [])] = True
        seen.update(motion=used, inlier=mask)
        return result
    core.temporal, core.estimate_pose_change_pnp = watch_temporal, watch_pnp
    return seen


def stereo_arrays(now):
    """Keypoints, stereo matches and points in metres, from the state StreamingStereoVO keeps."""
    if now['features'] is None:  # a photo that was only followed, without ASIFT
        none = lambda width: np.zeros((0, width), np.float32)
        return dict(left=none(2), right=none(2), stereo=none(4), xyz_m=none(3))
    left, right = (cv.KeyPoint_convert(ks).reshape(-1, 2).astype(np.float32) for ks, _ in now['features'])
    xyz, pairs = now['points']
    ids = np.array(pairs, int).reshape(-1, 2)
    return dict(left=left, right=right, stereo=np.c_[left[ids[:, 0]], right[ids[:, 1]]],
                xyz_m=(np.array(xyz).reshape(-1, 3)/1000).astype(np.float32))


def thin(points, count, cell):
    """Spread the choice over the image: one per cell first, then fill at random."""
    order = np.random.default_rng(0).permutation(len(points))
    _, first = np.unique((points[order, :2]//cell).astype(int), axis=0, return_index=True)
    chosen = order[np.sort(first)]
    if len(chosen) > count:
        chosen = np.random.default_rng(1).choice(chosen, count, replace=False)
    return chosen


def pack(z, image):
    """Overlay file for one frame, and its candidate map points with their shade."""
    left, right = (z[k][thin(z[k], FEATURES, 14)] for k in ('left', 'right'))
    s, xyz = z['stereo'], z['xyz_m']
    row = np.abs(s[:, 1]-s[:, 3]) < 1.5
    s, xyz = s[row], xyz[row]
    pick = thin(s, MATCHES, 34)
    t = z['motion'][z['inlier']] if 'motion' in z else np.zeros((0, 4), np.float32)
    flow = t[thin(t, MATCHES, 34)] if len(t) else t
    blocks = [left, right, np.c_[s[pick], xyz[pick]], flow]
    data = np.array([len(b) for b in blocks], '<u4').tobytes()+b''.join(b.astype('<f4').tobytes() for b in blocks)
    # Candidate map points: tight stereo row agreement, within 45 m.
    near = (np.abs(s[:, 1]-s[:, 3]) < .75) & (xyz[:, 2] < 45)
    uv = np.clip(s[near, :2].round().astype(int), 0, np.array(image.shape[1::-1])-1)
    # Features sit on the brightest and darkest specks, so shade by the ground around them.
    return data, xyz[near], cv.GaussianBlur(image, (0, 0), 5)[uv[:, 1], uv[:, 0]]


def fresh(xyz, world, seen):
    """Indices of points in map cells not seen before. Fine cells near the rover, coarse for distant ground."""
    size = np.where(xyz[:, 2] < 6, .03, np.where(xyz[:, 2] < 14, .09, .4))
    keys = np.c_[(world/size[:, None]).round().astype(int), (size*1000).astype(int)]
    keep = []
    for i, key in enumerate(map(tuple, keys.tolist())):
        if key not in seen:
            seen.add(key)
            keep.append(i)
    return keep
