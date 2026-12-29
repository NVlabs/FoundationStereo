import unittest

import numpy as np

from scripts.run_demo_batch import disparity_to_depth_mm


class BatchDepthTest(unittest.TestCase):
    def test_invalid_depth_does_not_wrap_on_export(self):
        disp = np.array([[-1, -10, 0, np.nan, np.inf, -np.inf, 1, 10, 3]], dtype=np.float32)
        with np.errstate(all="raise"):
            depth = disparity_to_depth_mm(disp, 100000)
            encoded = depth.astype(np.uint16)

        np.testing.assert_array_equal(depth[0, :7], np.zeros(7))
        np.testing.assert_array_equal(encoded, [[0, 0, 0, 0, 0, 0, 0, 10000, 33333]])
        self.assertAlmostEqual(float(depth[0, -1]), 100000 / 3, places=2)

    def test_maximum_uint16_depth_is_valid(self):
        disp = np.array([[1, 0.5]], dtype=np.float32)
        depth = disparity_to_depth_mm(disp, 65535)
        np.testing.assert_array_equal(depth, [[65535, 0]])
