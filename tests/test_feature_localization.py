"""Known image coordinates, independent of rover ground truth."""
import unittest
import numpy as np
import cv2
from visual_slam.feature_extraction import OptimizedASIFTMatcher


def gaussian_grid():
    y, x = np.mgrid[:256, :256]
    centers = np.array([[u, v] for v in (50, 120, 200) for u in (50, 120, 200)])
    image = np.zeros((256, 256), float)
    for u, v in centers:
        image += 240 * np.exp(-((x-u)**2 + (y-v)**2) / 32.)
    return np.uint8(np.rint(image)), centers


class FeatureLocalizationTests(unittest.TestCase):
    @staticmethod
    def candidate():
        matcher = OptimizedASIFTMatcher(None)
        # Experimental candidate only: mixed real-data results do not justify
        # changing the production detector's Phase 3C setting.
        matcher.detector = cv2.SIFT_create(nfeatures=1200, contrastThreshold=.04,
            edgeThreshold=10, sigma=1.6, enable_precise_upscale=True)
        return matcher

    def test_known_gaussian_centers_have_no_pyramid_coordinate_bias(self):
        image, centers = gaussian_grid()
        matcher = self.candidate()
        points = np.array([k.pt for k in matcher.detector.detect(image, None)])
        self.assertGreaterEqual(len(points), len(centers))
        errors = np.linalg.norm(points[:, None] - centers, axis=2).min(axis=1)
        self.assertLess(float(errors.max()), .02)

    def test_affine_inverse_maps_known_warped_point_exactly(self):
        from types import SimpleNamespace
        matcher = OptimizedASIFTMatcher(None)
        image, _ = gaussian_grid()
        _, mask, inverse = matcher._affine_skew(np.sqrt(2), 37., image)
        original = np.array([110., 90., 1.])
        forward = np.linalg.inv(np.vstack([inverse, [0, 0, 1]]))
        warped = forward @ original
        matcher.detector = SimpleNamespace(detectAndCompute=lambda *args:
            ([cv2.KeyPoint(float(warped[0]), float(warped[1]), 3.)], np.ones((1, 128), np.float32)))
        points, _ = matcher._detect_features_in_view((np.sqrt(2), 37., image, mask, inverse))
        np.testing.assert_allclose(points[0].pt, original[:2], atol=2e-5)

    def test_precise_sift_repeated_extraction_is_identical(self):
        image, _ = gaussian_grid()
        matcher = self.candidate()
        a, da = matcher.detector.detectAndCompute(image, None)
        b, db = matcher.detector.detectAndCompute(image, None)
        np.testing.assert_array_equal([k.pt for k in a], [k.pt for k in b])
        np.testing.assert_array_equal(da, db)

    def test_fractional_centers_and_image_scales(self):
        for scale in (.5, 1., 2.):
            with self.subTest(scale=scale):
                y, x = np.mgrid[:int(256*scale), :int(256*scale)]
                center = np.array([100.25, 110.375])*scale
                image = np.uint8(np.rint(240*np.exp(-((x-center[0])**2+(y-center[1])**2)/(2*(4*scale)**2))))
                points = np.array([k.pt for k in self.candidate().detector.detect(image,None)])
                self.assertGreater(len(points),0)
                self.assertLess(float(np.max(np.linalg.norm(points-center,axis=1)))/scale,.05)

    def test_boundary_support_is_measured_not_assumed(self):
        y,x=np.mgrid[:128,:128];center=np.array([16.25,64.375])
        image=np.uint8(np.rint(240*np.exp(-((x-center[0])**2+(y-center[1])**2)/32.)))
        points=np.array([k.pt for k in self.candidate().detector.detect(image,None)])
        self.assertGreater(len(points),0)
        self.assertLess(float(np.max(np.linalg.norm(points-center,axis=1))),.05)

    def test_repeated_orientations_are_not_independent_locations(self):
        image,centers=gaussian_grid()
        points=np.array([k.pt for k in self.candidate().detector.detect(image,None)])
        self.assertGreater(len(points),len(centers))
        self.assertEqual(len(np.unique(np.rint(points),axis=0)),len(centers))
