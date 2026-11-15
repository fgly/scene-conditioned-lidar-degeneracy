"""PointCloud2 conversion must preserve signed times and original point order."""
import unittest
from types import SimpleNamespace as NS

import numpy as np

from prepare_cache import decode_scan


class CacheCheck(unittest.TestCase):
    def test_signed_time_and_finite_filter(self):
        fields = [NS(name=n, offset=4 * i, datatype=7, count=1)
                  for i, n in enumerate(['x', 'y', 'z', 'time'])]
        data = np.array([[1., 2., 3., -.1], [np.nan, 1., 2., 0.],
                         [0., 0., 0., 0.], [4., 5., 6., 0.]], dtype='<f4')
        msg = NS(fields=fields, point_step=16, row_step=64, width=4, height=1,
                 is_bigendian=False, data=data.tobytes(),
                 header=NS(stamp=NS(sec=100, nanosec=0)))
        packed = decode_scan(msg)
        self.assertEqual(packed['x'].tolist(), [1., 4.])
        np.testing.assert_allclose(packed['t'], [100. + float(data[0, 3]), 100.], atol=0, rtol=0)
        self.assertEqual(packed.itemsize, 24)
        data[0, 3] = 2.
        msg.data = data.tobytes()
        with self.assertRaises(ValueError):
            decode_scan(msg)


if __name__ == '__main__':
    unittest.main()
