"""Bounded image loading and compact attempt retention."""
import importlib
import unittest
import numpy as np


class StreamingTests(unittest.TestCase):
    def test_loaders_are_lazy_and_keep_exact_ids(self):
        for name in ('analyse_moon1_full', 'analyse_moon1_full_hpc', 'verify_slam_lusnar'):
            with self.subTest(module=name):
                cls = importlib.import_module(name).LuSNARLoader
                loader = cls.__new__(cls)
                loader.stereo_pairs = [{'frame_number': 100+i*17} for i in range(1000)]
                reads = []
                def read(i):
                    reads.append(i)
                    return np.zeros((2,2)), np.zeros((2,2))
                loader.get_stereo_pair = read
                pairs = loader.iter_consecutive_pairs(start_index=7, count=2)
                self.assertEqual(reads, [])
                first = next(pairs)
                self.assertEqual(reads, [7,8])
                self.assertEqual(first['frame_t_number'], 219)
                self.assertEqual(first['frame_t1_timestamp_ns'], 236)
                second = next(pairs)
                self.assertEqual(second['frame_t_number'], 236)
                with self.assertRaises(StopIteration): next(pairs)
                self.assertEqual(reads, [7,8,8,9])

    def test_compact_attempt_drops_images_and_history(self):
        from visual_slam.evaluation import compact_attempt
        record = compact_attempt(dict(success=False, status='rejected_estimate',
            source_frame_id=10, target_frame_id=20, left_image=np.zeros((10,10)),
            trajectory=[np.eye(4)], frame_info={'left_t':np.zeros((10,10))}))
        self.assertEqual(record['source_frame_id'], 10)
        self.assertFalse(record['success'])
        self.assertNotIn('left_image', record)
        self.assertNotIn('trajectory', record)
        self.assertNotIn('frame_info', record)
