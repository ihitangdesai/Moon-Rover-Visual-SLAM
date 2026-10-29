"""Check completed Phase 4C artifacts against frozen controls, without image reruns."""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests.test_local_mapping import map_scene
from visual_slam.local_ba import LocalBundleAdjuster


def read(path):
    return json.loads(path.read_text())


def poses(summary):
    return np.array([f['pose'] for m in summary['maps'] for f in m['frames']])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--artifacts', required=True, help='Parent of phase4a/4b/4c output directories')
    args = p.parse_args(); root = Path(args.artifacts)
    a = root/'phase4a_20261028'; b = root/'phase4b_20261029'; c = root/'phase4c_20261029'
    evidence = {'controls': [], 'bounds': [], 'source_snapshots': []}
    for group in ('diagnostic_comparison', 'prior_validation', 'new_validation'):
        manifest = read(c/group/'provenance.json')
        for name, expected in manifest['source_sha256'].items():
            actual = hashlib.sha256((c/group/'source'/name).read_bytes()).hexdigest()
            assert actual == expected, (group, name)
        evidence['source_snapshots'].append(group)
        for folder in (c/group/'phase4a').iterdir():
            name = folder.name
            # Old raw captures predate the final Phase 4A association repair.
            # Compare their replay to the frozen FINAL replay, not capture-time BA.
            control = (Path(read(folder/'summary.json')['capture_source'])/'summary.json'
                       if group == 'new_validation' else a/'final_replay_v2'/name/'summary.json')
            paths = [('phase4a', control)]
            if group != 'new_validation':
                paths.append(('phase4b', b/'candidate_replay_validated'/name/'summary.json'))
            if group == 'diagnostic_comparison':
                paths.append(('tracking', b/'tracking_ablation_validated'/name/'summary.json'))
            for policy, old in paths:
                current = read(c/group/policy/name/'summary.json'); frozen = read(old)
                error = float(np.max(np.abs(poses(current)-poses(frozen))))
                assert error < 1e-10, (name, policy, error)
                evidence['controls'].append(dict(interval=name, policy=policy, max_pose_difference=error, frozen=str(old)))
            for policy in ('phase4a', 'tracking', 'phase4b', 'phase4c'):
                s = read(c/group/policy/name/'summary.json')
                assert len(s['records']) == s['plan']['count']
                if policy == 'phase4c':
                    eligible = max(r['mapping']['lifecycle_counts']['eligible'] for r in s['records'])
                    active = max(r['mapping']['active_landmarks'] for r in s['records'])
                    assert eligible <= 200 and active <= 1000
                    evidence['bounds'].append(dict(interval=name, eligible_max=eligible, active_graph_max=active))
    new = read(c/'image_integration/translation_smoke/summary.json')
    vo = read(c/'pure_vo_check/translation_smoke/summary.json')
    frozen = read(a/'frozen_vo/translation_smoke/summary.json')
    replay = read(c/'diagnostic_comparison/phase4c/translation_smoke/summary.json')
    differences = []
    for i, (n, v, f) in enumerate(zip(new['records'], vo['records'], frozen['records'])):
        assert n['frame_info'] == v['frame_info'] == f['frame_info']
        assert n['image_sha256'] == v['image_sha256'] == f['image_sha256']
        assert n['success'] == v['success'] == f['success']
        delta = max(np.max(np.abs(np.array(n['vo_pose'])-f['pose'])), np.max(np.abs(np.array(v['vo_pose'])-f['pose'])))
        mapped = np.max(np.abs(np.array(n['mapping']['pose'])-replay['records'][i]['mapping']['pose']))
        assert delta < 1e-12 and mapped < 1e-12
        differences.append(dict(index=n['index'], vo_max_difference=float(delta), replay_max_difference=float(mapped)))
    evidence['image_pipeline'] = differences
    evidence['image_runtime'] = {mode:dict(seconds=[r['seconds'] for r in s['records']], max_sampled_rss_bytes=s['max_sampled_rss_bytes']) for mode,s in [('phase4c',new),('vo',vo)]}
    m, truth_points, truth_poses = map_scene(True); m.config.information_guard = True
    def truth_error():
        return dict(point_rmse_m=float(np.sqrt(np.mean([np.sum((l.position-truth_points[i])**2) for i,l in m.landmarks.items()]))),
                    pose_translation_rmse_m=float(np.sqrt(np.mean([np.sum((k.pose[:3,3]-truth_poses[i][:3,3])**2) for i,k in m.keyframes.items()]))))
    before = truth_error(); result = LocalBundleAdjuster().optimize(m); after = truth_error()
    assert result['committed'] and after['point_rmse_m'] < before['point_rmse_m']
    evidence['guarded_synthetic'] = dict(before=before, after=after, optimization=result)
    dest = c/'completion_evidence.json'
    with dest.open('x') as f: json.dump(evidence, f, indent=2, allow_nan=False)
    print('Verified controls, source snapshots, capacity bounds, image pipeline and synthetic truth:', dest)


if __name__ == '__main__': main()
