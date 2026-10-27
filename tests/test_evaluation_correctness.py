"""Association and reporting regressions; no dataset/GTSAM needed."""
import ast
import contextlib
import io
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import importlib
import numpy as np
import tempfile
import json
from scipy.spatial.transform import Rotation
from visual_slam.evaluation import (evaluate_records, load_ground_truth,
    associate_timestamps, distance_statistics, write_evaluation_bundle)


ROOT = Path(__file__).resolve().parents[1]


def load_function(file, name):
    tree = ast.parse((ROOT/file).read_text(encoding='utf-8'))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    ns = dict(np=np, traceback=SimpleNamespace(print_exc=lambda: None))
    exec(compile(ast.Module(body=[node], type_ignores=[]), file, 'exec'), ns)
    return ns[name]


class LegacyEvaluationRegression(unittest.TestCase):
    def test_verifier_preserves_failure(self):
        run = load_function('verify_slam_lusnar.py', 'run_slam_system')
        pair = dict(frame_t_number=100, frame_t1_number=101,
                    left_t=None, right_t=None, left_t1=None, right_t1=None)
        loader = SimpleNamespace(iter_consecutive_pairs=lambda **kw: [pair])
        slam = SimpleNamespace(trajectory=[np.eye(4)],
            process_frame_pair_with_loop_closure=lambda *a, **kw: {'success':False})
        with contextlib.redirect_stdout(io.StringIO()):
            _, results, count = run(slam, loader, 1, 'test')
        self.assertEqual(count, 0)
        self.assertFalse(results[0]['success'])

    def test_metric_helpers_refuse_unconfirmed_frames_and_truncation(self):
        for file, name in [('analyse_moon1_full.py','compute_rpe'),
                           ('analyse_moon1_full_hpc.py','compute_rpe'),
                           ('verify_slam_lusnar.py','compute_rpe')]:
            fn = load_function(file,name)
            with self.subTest(file=file), self.assertRaises(ValueError):
                fn([np.eye(4)]*3, [np.eye(4)]*2)


CONVENTION = dict(tracked_frame='synthetic_camera', quaternion_direction='tracked_to_reference',
                  evidence='Analytically constructed identical physical frames', same_world_frame=True)


def pose(x=0, angle=0):
    T = np.eye(4)
    T[0,3] = x
    T[:3,:3] = Rotation.from_rotvec([0,0,angle]).as_matrix()
    return T


def record(i, T, segment=0):
    return dict(frame_id=f'image_{i}', timestamp_ns=10_000+i*100,
                segment_id=segment, pose=T, status='estimated')


class IdentityEvaluationRegression(unittest.TestCase):
    def test_initial_pose_and_nonuniform_trajectory(self):
        truth = [pose(x) for x in [0,1,3,6]]
        records = [record(i,T) for i,T in enumerate(truth)]
        report = evaluate_records(records, [{'success':True}]*3, truth,
                                  [10_000+i*100 for i in range(4)], CONVENTION)
        s = report['segments'][0]
        self.assertEqual(s['gt_indices'], [0,1,2,3])
        self.assertEqual(s['metrics']['raw_ate_rmse_m'], 0.)
        self.assertEqual(s['metrics']['rpe_translation_rmse_m'], 0.)

    def test_gap_has_no_cross_segment_rpe_or_total_distance(self):
        truth = [pose(x) for x in [0,1,3,6]]
        records = [record(0,pose()),record(1,pose(1)),record(2,pose(),1),record(3,pose(3),1)]
        report = evaluate_records(records, [{'success':True},{'success':False},{'success':True}],
                                  truth, [10_000+i*100 for i in range(4)], CONVENTION)
        self.assertEqual(report['successful_estimates'],2)
        self.assertEqual(report['failed_estimates'],1)
        self.assertIsNone(report['total_travelled_distance_m'])
        self.assertIsNone(report['start_to_end_displacement_m'])
        self.assertEqual([s['gt_indices'] for s in report['segments']], [[0,1],[2,3]])
        for s in report['segments']:
            self.assertEqual(len(s['metrics']['relative_intervals']),1)
            self.assertEqual(s['metrics']['rpe_translation_rmse_m'],0.)

    def test_unknown_convention_is_null_not_zero(self):
        report = evaluate_records([record(0,pose()),record(1,pose(1))], [{'success':True}],
                                  [pose(),pose(1)], [10_000,10_100])
        self.assertEqual(report['accuracy_status'],'unavailable')
        self.assertIsNone(report['segments'][0]['metrics'])
        json.dumps(report,allow_nan=False)

    def test_path_and_displacement_differ(self):
        s = distance_statistics([pose(0),pose(1),pose(0)])
        self.assertEqual(s['path_length_m'],2.)
        self.assertEqual(s['displacement_m'],0.)

    def test_no_scale_fitting(self):
        truth = [pose(x) for x in [0,1,2]]
        records = [record(i,pose(2*i)) for i in range(3)]
        report = evaluate_records(records, [{'success':True}]*2, truth,
                                  [10_000,10_100,10_200], CONVENTION)
        self.assertAlmostEqual(report['segments'][0]['metrics']['aligned_ate_rmse_m'], np.sqrt(2/3))

    def test_rotation_and_translation_rpe_independently(self):
        records = [record(0,pose()),record(1,pose(2,.2))]
        report = evaluate_records(records,[{'success':True}], [pose(),pose(1)],
                                  [10_000,10_100], CONVENTION)
        m = report['segments'][0]['metrics']
        self.assertAlmostEqual(m['rpe_translation_rmse_m'],1.)
        self.assertAlmostEqual(m['rpe_rotation_rmse_deg'],np.degrees(.2))

    def test_timestamp_precision_and_unknown_rotation(self):
        ts = 1693274724086398300
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'gt.txt'
            path.write_text(f'{ts},0,0,0,1,0,0,0\n{ts+2000},1,0,0,1,0,0,0\n')
            poses, stamps = load_ground_truth(path)
        self.assertEqual(stamps,[ts,ts+2000])
        self.assertTrue(np.isnan(poses[0][:3,:3]).all())
        self.assertEqual(associate_timestamps([ts-92,ts+2010],stamps),[0,1])

    def test_missing_duplicate_ambiguous_associations_rejected(self):
        for images, gt in [([100],[1]),([100,101],[100]),([100],[99,101]),([None],[100])]:
            with self.subTest(images=images), self.assertRaises(ValueError):
                associate_timestamps(images,gt,tolerance_ns=5)

    def test_bundle_retains_initial_and_all_segment_ids(self):
        core = SimpleNamespace(pose_records=[record(0,pose()),record(1,pose(1))])
        with tempfile.TemporaryDirectory() as d:
            write_evaluation_bundle(d,core,[{'success':True}],[pose(),pose(1)],[10_000,10_100])
            rows = (Path(d)/'pose_records.csv').read_text().splitlines()
            self.assertIn('image_0,10000,0', rows[1])
            self.assertIn('image_1,10100,0', rows[2])
            saved = json.loads((Path(d)/'evaluation.json').read_text())
            self.assertIsNone(saved['segments'][0]['metrics'])

    def test_analysis_entrypoints_preserve_ids_and_do_not_seed_gt(self):
        # Execute both real main() paths with only the image frontend replaced.
        from tests.test_vo_correctness import frontend
        import visual_slam.slam_enhanced as enhanced
        class Loader:
            def __init__(self,*a,**kw):
                self.stereo_pairs = [{'frame_number':10000+i*100} for i in range(4)]
            def __len__(self):
                return 4
            def iter_consecutive_pairs(self,**kw):
                return [dict(frame_t_number=10000+i*100,frame_t1_number=10100+i*100,
                    frame_t_timestamp_ns=10000+i*100,frame_t1_timestamp_ns=10100+i*100,
                    left_t=None,right_t=None,left_t1=None,right_t1=None) for i in range(3)]
        class System:
            def __init__(self,*a,**kw):
                if kw.get('initial_pose') is not None or kw.get('enable_loop_closure'):
                    raise AssertionError('GT seed or loop closure enabled')
                self.original_slam = frontend()
                self.outcomes = iter([True,False,True])
            @property
            def trajectory(self):
                return self.original_slam.trajectory
            def process_frame_pair_with_loop_closure(self,*a,**kw):
                good = next(self.outcomes)
                self.original_slam.estimate_pose_change_robust = lambda *x: (
                    np.array([0.,0.,-.1]),np.eye(3),
                    {'status':'success' if good else 'rejected_estimate','num_inliers':12})
                return self.original_slam.process_frame_pair(*a,**kw)
        for name in ['analyse_moon1_full','analyse_moon1_full_hpc']:
            module = importlib.import_module(name)
            with tempfile.TemporaryDirectory() as d:
                gtfile = Path(d)/'gt.txt'
                gtfile.write_text(''.join(f'{10000+i*100},{i},0,0,1,0,0,0\n' for i in range(4)))
                with patch.object(module,'OUTPUT_DIR',Path(d)/'out'), patch.object(module,'GT_FILE',str(gtfile)), \
                     patch.object(module,'LuSNARLoader',Loader), patch.object(enhanced,'EnhancedVisualSLAMWithLoopClosure',System), \
                     contextlib.redirect_stdout(io.StringIO()):
                    module.main()
                report = json.loads((Path(d)/'out/evaluation.json').read_text())
                self.assertEqual(report['failed_estimates'],1)
                self.assertEqual([s['gt_indices'] for s in report['segments']],[[0,1],[2,3]])
                self.assertEqual(report['accuracy_status'],'unavailable')


if __name__ == '__main__':
    unittest.main()
