"""Phase 3D cached-coordinate ablations; no GT enters any estimator."""
import argparse
import contextlib
import io
import json
from pathlib import Path
import sys
import numpy as np
import cv2
from scipy.spatial.transform import Rotation
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visual_slam.slam_core import ImprovedVisualSLAM
from tools.analyze_frontend_capture import quantiles, rotation_stats, coverage


def diagnostic_core():
    cal = dict(C=np.zeros(3), A=np.array([0., 0., 1.]),
               H=np.array([610.17784, 0, 512.]), V=np.array([0, 610.17784, 512.]))
    with contextlib.redirect_stdout(io.StringIO()):
        return ImprovedVisualSLAM(cal, dict(cal, C=np.array([310., 0., 0.])), triangulation_backend='manual')


def estimate(core, x, uv, index):
    cv2.setRNGSeed(42 + index)
    with contextlib.redirect_stdout(io.StringIO()):
        t, R, summary = core.estimate_pose_change_pnp(x * 1000, [dict(kp_t1_pt=p) for p in uv], [])
    if summary['status'] != 'success':
        return dict(status=summary['status'], count=len(x))
    D = np.eye(4); D[:3, :3] = R; D[:3, 3] = t
    return dict(status='success', count=len(x), increment=D.tolist(), inliers=summary['num_inliers'])


def stereo_covariance(x, f=610.17784, baseline=.31):
    """Assumed independent 1 px u,v,disparity noise; sensitivity, not calibration."""
    z = x[:, 2]; J = np.zeros((len(x), 3, 3))
    J[:, 0, 0] = z/f; J[:, 1, 1] = z/f
    J[:, :, 2] = -x * (z/(f*baseline))[:, None]
    return J @ J.transpose(0, 2, 1)


def analyze(core, x, y, uv0, uv1, index):
    n = len(x); rng = np.random.default_rng(1901 + index)
    _, unique = np.unique(np.rint(np.column_stack([uv0, uv1])), axis=0, return_index=True)
    bins = np.clip((uv1/256).astype(int), 0, 3); cells = bins[:, 1]*4 + bins[:, 0]
    balanced = np.concatenate([np.flatnonzero(cells == c)[:64] for c in range(16)])
    median_z = np.median(x[:, 2]); all_ids = np.arange(n)
    region_noise = rng.normal(0, .1, (16, 2))
    variants = dict(baseline=(all_ids, uv1), unique_pixel_pair=(np.sort(unique), uv1),
        balanced_64_per_cell=(balanced, uv1), near_half=(np.flatnonzero(x[:, 2] <= median_z), uv1),
        far_half=(np.flatnonzero(x[:, 2] > median_z), uv1), shift_u_01=(all_ids, uv1+[.1, 0]),
        shift_v_01=(all_ids, uv1+[0, .1]), independent_noise_01=(all_ids, uv1+rng.normal(0, .1, uv1.shape)),
        correlated_cell_noise_01=(all_ids, uv1+region_noise[cells]))
    result = dict(index=index, depth_m=quantiles(x[:, 2]), unique_pixel_pairs=len(unique), count=n,
                  spatial_coverage=coverage(uv1), variants={})
    for label, (ids, pixels) in variants.items():
        result['variants'][label] = estimate(core, x[ids], pixels[ids], index)
    b = result['variants']['baseline']
    if b['status'] != 'success': return result
    D = np.asarray(b['increment']); P = np.linalg.inv(D)
    rv, _ = cv2.Rodrigues(P[:3, :3]); pred, J = cv2.projectPoints(x, rv, P[:3, 3], core.camera_matrix, None)
    residual = uv1-pred[:, 0]
    result['signed_residual_mean_px'] = residual.mean(axis=0).tolist()
    result['region_residual_means_px'] = {str(c): residual[cells == c].mean(axis=0).tolist() for c in range(16) if np.any(cells == c)}
    result['residual_px'] = quantiles(np.linalg.norm(residual, axis=1))
    result['per_pixel_rotation_linear_response_deg'] = np.degrees(np.linalg.pinv(J[:, :6])[:3] @ np.tile(np.eye(2), (n, 1))).tolist()
    for v in result['variants'].values():
        if v['status'] == 'success':
            T = np.asarray(v['increment'])
            v['rotation_change_deg'] = float(np.degrees(Rotation.from_matrix(D[:3, :3].T @ T[:3, :3]).magnitude()))
    reverse = estimate(core, y, uv0, index)
    result['reverse_pnp'] = reverse
    if reverse['status'] == 'success':
        closure = D @ np.asarray(reverse['increment'])
        result['forward_reverse_rotation_disagreement_deg'] = float(np.degrees(Rotation.from_matrix(closure[:3, :3]).magnitude()))
        result['forward_reverse_translation_disagreement_m'] = float(np.linalg.norm(closure[:3, 3]))
    e = x @ P[:3, :3].T + P[:3, 3] - y
    C = P[:3, :3] @ stereo_covariance(x) @ P[:3, :3].T + stereo_covariance(y)
    mahalanobis = np.einsum('ni,nij,nj->n', e, np.linalg.inv(C), e)
    result['rigid_gate_sensitivity'] = dict(assumed_pixel_sigma=1., euclidean_m=quantiles(np.linalg.norm(e, axis=1)),
        normalized_squared=quantiles(mahalanobis), depth_strata={})
    for lo, hi in ((0, 5), (5, 20), (20, 100), (100, 1e6)):
        m = (x[:, 2] >= lo) & (x[:, 2] < hi)
        result['rigid_gate_sensitivity']['depth_strata'][f'{lo}-{hi}m'] = dict(count=int(m.sum()),
            disparity_1px_z_sensitivity_m=quantiles(x[m, 2]**2/(610.17784*.31)),
            normalized_squared=quantiles(mahalanobis[m]))
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--capture', required=True); p.add_argument('--phase3c-paired')
    p.add_argument('--output', required=True)
    args = p.parse_args(); out = Path(args.output); out.mkdir(parents=True, exist_ok=False)
    core = diagnostic_core(); cv2.setNumThreads(1); summaries = {}
    for folder in sorted(Path(args.capture).iterdir()):
        if not folder.is_dir() or not (folder/'summary.json').exists(): continue
        paired = {}
        if args.phase3c_paired:
            paired = {r['index']:r for r in json.loads((Path(args.phase3c_paired)/f'{folder.name}_rigid_consensus.json').read_text())}
        results = []
        for path in sorted(folder.glob('[0-9]*.npz')):
            i = int(path.stem); a = dict(np.load(path))
            if paired:
                ids = paired[i]['prefilter_indices']; x, y = a['stage2_xyz0_mm'][ids], a['stage2_xyz1_mm'][ids]
                uv0, uv1 = a['stage2_uv0'][ids], a['stage2_uv1'][ids]
            else:
                x, y, uv0, uv1 = (a[k] for k in ('corr_xyz0_mm', 'corr_xyz1_mm', 'corr_uv0', 'corr_uv1'))
            results.append(analyze(core, x/1000, y/1000, uv0, uv1, i))
        summary = {}
        for label in results[0]['variants']:
            records = [r['variants'][label] for r in results]
            s = dict(failures=sum(v['status'] != 'success' for v in records),
                     rotation_change_deg=quantiles([v.get('rotation_change_deg', np.nan) for v in records]))
            if not s['failures']:
                increments = [np.asarray(v['increment']) for v in records]
                s['rotation'] = rotation_stats([D[:3, :3] for D in increments])
                s['path_m'] = float(sum(np.linalg.norm(D[:3, 3]) for D in increments))
            summary[label] = s
        summaries[folder.name] = summary
        (out/f'{folder.name}.json').write_text(json.dumps(results, indent=2, allow_nan=False))
        print('DIAGNOSED', folder.name, len(results), flush=True)
    (out/'summary.json').write_text(json.dumps(summaries, indent=2, allow_nan=False))


if __name__ == '__main__': main()
