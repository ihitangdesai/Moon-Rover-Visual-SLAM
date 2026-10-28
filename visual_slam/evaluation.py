"""Identity-aware VO evaluation. Never infer physical GT frame conventions.

Pose records map a declared tracked frame into a segment reference frame.
GT poses must be converted to that SAME tracked frame before opting in to
accuracy metrics. No scale fitting; disconnected segments are never joined.
"""
import csv
import hashlib
import json
import platform
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


def load_ground_truth(path, quaternion_direction=None):
    """Read integer ns and metre positions. Unknown rotation is NaN, not identity.

    File quaternion storage order is w,x,y,z. Direction is an independent,
    mandatory declaration for orientation use: tracked_to_reference or inverse.
    Invalid rows raise rather than silently shifting all subsequent associations.
    """
    if quaternion_direction not in (None, 'tracked_to_reference', 'reference_to_tracked'):
        raise ValueError('Unknown quaternion direction')
    poses, timestamps = [], []
    with open(path) as f:
        for row in csv.reader(f):
            if not row or row[0].strip().startswith('#'):
                continue
            timestamp = int(row[0].strip())
            position = np.asarray(row[1:4], dtype=float)
            if position.shape != (3,) or not np.isfinite(position).all():
                raise ValueError('Invalid GT position')
            T = np.eye(4)
            T[:3, 3] = position
            T[:3, :3] = np.nan
            if quaternion_direction is not None:
                q = np.asarray(row[4:8], dtype=float)
                if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) == 0:
                    raise ValueError('Invalid GT quaternion')
                R = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
                T[:3, :3] = R if quaternion_direction == 'tracked_to_reference' else R.T
            timestamps.append(timestamp)
            poses.append(T)
    if len(set(timestamps)) != len(timestamps):
        raise ValueError('Duplicate GT timestamps')
    if timestamps != sorted(timestamps):
        raise ValueError('GT timestamps must be ordered')
    return poses, timestamps


def associate_timestamps(image_timestamps, gt_timestamps, tolerance_ns=1_000_000):
    """Unique nearest association; reject missing, duplicate, ambiguous matches."""
    if tolerance_ns < 0:
        raise ValueError('Negative timestamp tolerance')
    if len(set(gt_timestamps)) != len(gt_timestamps):
        raise ValueError('Duplicate GT timestamps')
    if any(t is None or not isinstance(t, (int, np.integer)) for t in image_timestamps):
        raise ValueError('Actual integer image timestamps required')
    indices, used = [], set()
    for timestamp in image_timestamps:
        distances = [abs(int(t) - int(timestamp)) for t in gt_timestamps]
        if not distances or min(distances) > tolerance_ns:
            raise ValueError(f'No GT within tolerance for {timestamp}')
        closest = [i for i, d in enumerate(distances) if d == min(distances)]
        if len(closest) != 1 or closest[0] in used:
            raise ValueError('Ambiguous or non-unique timestamp association')
        indices.append(closest[0])
        used.add(closest[0])
    return indices


def distance_statistics(poses):
    if not poses:
        return {'path_length_m': None, 'displacement_m': None, 'step_translation_m': []}
    p = np.asarray([T[:3, 3] for T in poses])
    d = np.linalg.norm(np.diff(p, axis=0), axis=1)
    return {'path_length_m': float(d.sum()), 'displacement_m': float(np.linalg.norm(p[-1]-p[0])),
            'step_translation_m': d.tolist()}


def aligned_errors(est, gt):
    """Position-only SE(3) alignment; rotation can be underdetermined on a line."""
    x, y = np.asarray([p[:3, 3] for p in est]), np.asarray([p[:3, 3] for p in gt])
    xc, yc = x-x.mean(0), y-y.mean(0)
    U, _, Vt = np.linalg.svd(xc.T @ yc)
    R = Vt.T @ np.diag([1, 1, np.linalg.det(Vt.T @ U.T)]) @ U.T
    t = y.mean(0)-R @ x.mean(0)
    return np.linalg.norm(x @ R.T+t-y, axis=1), R, t, int(np.linalg.matrix_rank(xc))


def rotation_angle(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R)-1)/2, -1, 1))))


def evaluate_records(records, attempts, gt_poses, gt_timestamps, convention=None):
    """Evaluate each segment independently with actual timestamps.

    convention=None is the production default until calibration is verified.
    Explicit opt-in requires tracked_frame, quaternion_direction and evidence.
    Poses supplied by the caller must already obey that convention; this
    function does not guess or fit a camera/body extrinsic.
    """
    if len(gt_poses) != len(gt_timestamps):
        raise ValueError('GT pose/timestamp count mismatch')
    success = sum(bool(r.get('success', False)) for r in attempts)
    report = {'attempts': len(attempts), 'successful_estimates': success,
              'failed_estimates': len(attempts)-success,
              'success_rate': success/len(attempts) if attempts else None,
              'frame_convention': convention, 'segments': [],
              'accuracy_status': 'unavailable',
              'accuracy_reason': 'Physical tracked origin, axes and GT quaternion direction unverified',
              'gt_own_origin_distances': distance_statistics(gt_poses),
              'total_travelled_distance_m': None, 'start_to_end_displacement_m': None}
    if convention is not None:
        if not all(convention.get(k) for k in ('tracked_frame', 'quaternion_direction', 'evidence')):
            raise ValueError('An explicit documented frame convention is required')
        if convention['quaternion_direction'] != 'tracked_to_reference':
            raise ValueError('GT poses must be converted to tracked_to_reference before evaluation')
        report.update(accuracy_status='available', accuracy_reason=None)
    identities = [(r['segment_id'], r['frame_id']) for r in records]
    if len(identities) != len(set(identities)):
        raise ValueError('Duplicate frame identity within segment')
    for sid in sorted(set(r['segment_id'] for r in records)):
        segment = [r for r in records if r['segment_id'] == sid]
        poses = [np.asarray(r['pose']) for r in segment]
        if any(T.shape != (4, 4) or not np.isfinite(T).all() for T in poses):
            raise ValueError('Invalid estimated pose record')
        item = {'segment_id': sid, 'frame_ids': [r['frame_id'] for r in segment],
                'timestamps_ns': [r['timestamp_ns'] for r in segment],
                'distances': distance_statistics(poses), 'metrics': None}
        try:
            indices = associate_timestamps(item['timestamps_ns'], gt_timestamps)
            if indices != sorted(indices):
                raise ValueError('Segment timestamps are not ordered')
            item['gt_indices'] = indices
            item['association_status'] = 'available'
        except ValueError as exc:
            item.update(association_status='unavailable', association_reason=str(exc))
            report['segments'].append(item)
            continue
        if convention is not None and len(poses) >= 2:
            truth = [np.asarray(gt_poses[i]) for i in indices]
            for T in poses + truth:
                if (T.shape != (4, 4) or not np.isfinite(T).all()
                        or not np.allclose(T[3], [0,0,0,1])
                        or not np.allclose(T[:3,:3].T @ T[:3,:3], np.eye(3), atol=1e-7)
                        or not np.isclose(np.linalg.det(T[:3,:3]), 1.)):
                    raise ValueError('Invalid or unknown pose orientation')
            errors, R, t, rank = aligned_errors(poses, truth)
            raw = np.linalg.norm(np.asarray([p[:3,3] for p in poses])-
                                 np.asarray([p[:3,3] for p in truth]), axis=1)
            steps = []
            # A missing GT association never silently changes a one-frame RPE interval.
            for i in range(len(poses)-1):
                de = np.linalg.inv(poses[i]) @ poses[i+1]
                dg = np.linalg.inv(truth[i]) @ truth[i+1]
                error = np.linalg.inv(dg) @ de
                steps.append({'from_frame_id': segment[i]['frame_id'],
                    'to_frame_id': segment[i+1]['frame_id'],
                    'delta_gt_samples': indices[i+1]-indices[i],
                    'translation_error_m': float(np.linalg.norm(error[:3,3])),
                    'rotation_error_deg': rotation_angle(error[:3,:3]),
                    'estimated_rotation_deg': rotation_angle(de[:3,:3]),
                    'gt_rotation_deg': rotation_angle(dg[:3,:3])})
            rmse = lambda values: float(np.sqrt(np.mean(np.square(values)))) if values else None
            item['metrics'] = {
                'raw_ate_rmse_m': rmse(raw.tolist()) if convention.get('same_world_frame') else None,
                'aligned_ate_rmse_m': rmse(errors.tolist()),
                'aligned_ate_per_pose_m': errors.tolist(), 'alignment_R': R.tolist(),
                'alignment_t_m': t.tolist(), 'alignment_position_rank': rank,
                'rpe_translation_rmse_m': rmse([x['translation_error_m'] for x in steps]),
                'rpe_rotation_rmse_deg': rmse([x['rotation_error_deg'] for x in steps]),
                'relative_intervals': steps, 'heading_error_deg': None,
                'heading_reason': 'Ground plane and heading axis not declared',
                'gt_associated_distances': distance_statistics(truth)}
        report['segments'].append(item)
    report['observed_segment_path_sum_m'] = sum(s['distances']['path_length_m'] or 0
                                                for s in report['segments'])
    # Whole-run distance is unknown whenever an interval was rejected or disconnected.
    if len(report['segments']) == 1 and attempts and report['failed_estimates'] == 0:
        d = report['segments'][0]['distances']
        report['total_travelled_distance_m'] = d['path_length_m']
        report['start_to_end_displacement_m'] = d['displacement_m']
    if convention is not None:
        available = sum(s['metrics'] is not None for s in report['segments'])
        if not available:
            report.update(accuracy_status='unavailable', accuracy_reason='No evaluable associated segment')
        elif available != len(report['segments']):
            report.update(accuracy_status='partial', accuracy_reason='Some segments lack associations or sufficient poses')
    return report


def compact_attempt(result):
    """Retain evaluation diagnostics, never images or growing pose histories."""
    keys = ('success', 'status', 'source_frame_id', 'target_frame_id',
            'source_timestamp_ns', 'target_timestamp_ns', 'segment_id',
            'connected_to_initial', 'error', 'chosen_method', 'pose_estimation_summary',
            'translation_magnitude_m', 'rotation_angle_deg', 'pair_number')
    return {key: result.get(key) for key in keys}


def write_evaluation_bundle(output_dir, core, attempts, gt_poses, gt_timestamps,
                            convention=None, metadata=None):
    """Write JSON with null unavailable values and identity-preserving pose CSV."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    records = getattr(core, 'pose_records', [])
    report = evaluate_records(records, attempts, gt_poses, gt_timestamps, convention)
    report['metadata'] = metadata or {}
    import cv2
    import scipy
    report['runtime'] = {'python': platform.python_version(), 'numpy': np.__version__,
                         'opencv': cv2.__version__, 'scipy': scipy.__version__}
    report['estimator_configuration'] = getattr(getattr(core, 'adaptive_params', None), 'params', None)
    report['cahv_calibration'] = {}
    for side in ('left', 'right'):
        camera = getattr(core, f'{side}_camera', None)
        if camera is not None:
            report['cahv_calibration'][side] = {key: np.asarray(getattr(camera,key)).tolist()
                                               for key in ('C','A','H','V')}
    report['pose_frame'] = getattr(core,'pose_frame','unknown_legacy_frame')
    report['correspondence_filter'] = getattr(getattr(core,'correspondence_finder',None),'filter_model',None)
    report['triangulation_backend'] = getattr(getattr(core,'triangulator',None),'backend',None)
    report['T_body_left'] = (core.T_body_left.tolist() if getattr(core,'T_body_left',None) is not None else None)
    report['extrinsic_provenance'] = getattr(core,'extrinsic_provenance',None)
    root = Path(__file__).resolve().parents[1]
    report['source_sha256'] = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob('*.py')) if '.git' not in p.parts}
    report['attempt_records'] = [{k: r.get(k) for k in (
        'success', 'status', 'source_frame_id', 'target_frame_id', 'source_timestamp_ns',
        'target_timestamp_ns', 'segment_id', 'connected_to_initial', 'error',
        'chosen_method', 'pose_estimation_summary')} for r in attempts]
    if not records:
        report['accuracy_status'] = 'unavailable'
        report['accuracy_reason'] = 'No trustworthy pose identity records (legacy implementation or no input)'
    report['tracking_status_basis'] = ('validated_modular_contract' if records else
        'reported_status_only; legacy internal validity is not established')
    with (output/'evaluation.json').open('w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, allow_nan=False)
    with (output/'pose_records.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['frame_id','timestamp_ns','segment_id','status'] +
                        [f't{i}{j}' for i in range(4) for j in range(4)])
        for r in records:
            writer.writerow([r[k] for k in ('frame_id','timestamp_ns','segment_id','status')] +
                            np.asarray(r['pose']).ravel().tolist())
    return report
