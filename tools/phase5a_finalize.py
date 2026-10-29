"""Summarize completed diagnostics without rerunning image estimation."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--experiments', required=True)
    a = p.parse_args()
    root = Path(a.experiments)
    out = root / 'final'
    out.mkdir(exist_ok=False)
    load = lambda name: json.loads((root / name).read_text())
    temporal = load('temporal_analysis.json')
    fixed = load('fixed_support_results_v2.json')
    previous = load('fixed_support_results.json')
    provenance = load('provenance.json')
    repo = Path(__file__).resolve().parents[1]
    hashes = {name: hashlib.sha256((repo / name).read_bytes()).hexdigest() == digest
              for name, digest in provenance['source_sha256'].items()}
    assert all(hashes.values()), 'Frozen production source changed'
    assert temporal['completed'] == temporal['accepted'] == 27
    assert all(r['max_matrix_difference'] == 0 for r in temporal['first_pair_reproduction'])
    support = {}
    for name, rows in fixed['fixed_support'].items():
        old = previous['fixed_support'][name]
        assert all(np.array_equal(r['forward'], s['forward']) and
                   np.array_equal(r['reverse'], s['reverse']) for r, s in zip(rows, old))
        support[name] = dict(
            input_points=[r['points'] for r in rows],
            common_inliers=[r['common_inliers'] for r in rows],
            all_inputs_accepted_in_both=all(r['points'] == r['common_inliers'] for r in rows),
            median_closure_deg=float(np.median([r['closure']['rotation_deg'] for r in rows])),
            median_bearing_closure_deg=float(np.median([r['bearing_counterfactual_closure']['rotation_deg'] for r in rows])))
    summary = dict(production_hash_checks=hashes, fixed_support=support,
                   completed=temporal['completed'], accepted=temporal['accepted'],
                   peak_working_set_bytes=temporal['peak_working_set'],
                   processing_seconds=temporal['processing_seconds'])
    (out / 'verification.json').write_text(json.dumps(summary, indent=2))
    columns = ['name', 'source', 'target', 'success', 'pnp_points', 'pnp_inliers',
               'rotation_deg', 'translation_m', 'left_self_reprojection_rms_px',
               'comparison', 'closure_rotation_deg', 'closure_translation_m']
    with (out / 'temporal_results.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, columns)
        w.writeheader()
        for row in temporal['rows']:
            r = {k: row.get(k) for k in columns}
            for key in ['direct_vs_composed', 'forward_reverse_closure']:
                if key in row:
                    r.update(comparison=key, closure_rotation_deg=row[key]['rotation_deg'],
                             closure_translation_m=row[key]['translation_m'])
            w.writerow(r)
    sensor = load('image_sensor/checks.json')
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), constrained_layout=True)
    for i, label in enumerate(['static', 'moving']):
        rows = sensor[label]['rows']
        idx = [r['index'] for r in rows]
        vectors = np.array([r['vo_rotvec_deg'] for r in rows])
        for j, axis in enumerate('xyz'):
            axes[i, 0].plot(idx, vectors[:, j], '.-', label=axis)
        axes[i, 0].set(title=label + ': local optical-basis rotation vectors', ylabel='degrees', xlabel='source image index')
        axes[i, 0].legend()
        axes[i, 1].plot(idx, np.linalg.norm(vectors, axis=1), '.-', label='VO')
        axes[i, 1].plot(idx, [r['gt_angle_deg'] for r in rows], '.-', label='GT body angle')
        axes[i, 1].plot(idx, [r['raw_gyro_angle_deg'] for r in rows], '.-', label='raw gyro integral')
        axes[i, 1].set(title='Scalar angle comparison; not full rotational RPE', ylabel='degrees', xlabel='source image index')
        axes[i, 1].legend()
    fig.savefig(out / 'rotation_diagnostics.png', dpi=160)
    plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
