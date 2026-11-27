import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import torch
from rosbags.rosbag1 import Writer
from rosbags.typesys import Stores, get_typestore

from run import decode_scan, prepare_cache
from data_utils.DegSceneDataLoader import checkpoint_input_options, pc_normalize, sample_raw_xyz
from models.pointcloud_ops import farthest_point_sample


class IntegrationChecks(unittest.TestCase):
    def test_checkpoint_cache_input_and_livox_clock(self):
        xyz = np.random.default_rng(9).uniform(-20., 20., (5000, 3)).astype(np.float32)
        xyz[:3] = [[0., 0., 0.], [90., 0., 0.], [np.nan, 0., 0.]]
        chosen = np.random.default_rng(42).choice(len(xyz) - 3, 4096, replace=False)
        for count in [1024, 2048]:
            options = checkpoint_input_options({'args': {'num_point': count, 'input_sampling': 'cache'}})
            self.assertEqual(options, (count, 'cache', True))
            np.testing.assert_array_equal(sample_raw_xyz(xyz, *options), pc_normalize(xyz[3:][chosen[:count]]))
        msg = NS(timebase=27_000_000_000, point_num=2,
                 header=NS(stamp=NS(sec=1_700_000_000, nanosec=0)),
                 points=[NS(x=1., y=2., z=3., offset_time=0), NS(x=2., y=3., z=4., offset_time=100_000_000)])
        np.testing.assert_array_equal(decode_scan(msg)['t'], [1_700_000_000., 1_700_000_000.1])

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
        np.testing.assert_array_equal(packed['t'], [100. + float(data[0, 3]), 100.])
        data[0, 3] = 2.
        msg.data = data.tobytes()
        with self.assertRaises(ValueError):
            decode_scan(msg)

    def test_bag_export_generates_its_own_frame_table(self):
        store = get_typestore(Stores.ROS1_NOETIC)
        types = store.types
        header = types['std_msgs/msg/Header'](0, types['builtin_interfaces/msg/Time'](100, 0), 'lidar')
        fields = [types['sensor_msgs/msg/PointField'](n, 4 * i, 7, 1)
                  for i, n in enumerate(['x', 'y', 'z', 'time'])]
        data = np.array([[1., 2., 3., -.1], [4., 5., 6., 0.]], dtype='<f4')
        cloud = types['sensor_msgs/msg/PointCloud2'](header, 1, 2, fields, False, 16, 32,
                                                  np.frombuffer(data.tobytes(), dtype=np.uint8), True)
        with tempfile.TemporaryDirectory() as folder:
            bag, output = Path(folder) / 'scan.bag', Path(folder) / 'cache'
            with Writer(bag) as writer:
                connection = writer.add_connection('/points', 'sensor_msgs/msg/PointCloud2', typestore=store)
                writer.write(connection, 100_000_000_000, store.serialize_ros1(cloud, connection.msgtype))
            prepare_cache(bag, '/points', output, 1)
            with (output / 'frames.csv').open(newline='') as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 1)
            self.assertEqual((int(rows[0]['offset_bytes']), int(rows[0]['kept_points'])), (0, 2))
            self.assertEqual((output / 'points.bin').read_bytes(), decode_scan(cloud).tobytes())

    def test_training_fps_order(self):
        for device in ['cpu'] + (['cuda'] if torch.cuda.is_available() else []):
            torch.manual_seed(42)
            xyz = torch.tensor([[[0., 0., 0.], [1., 0., 0.],
                                 [0., 1., 0.], [1., 1., 0.]]], device=device)
            self.assertEqual(farthest_point_sample(xyz, 4).cpu().tolist(), [[2, 1, 0, 3]])


if __name__ == '__main__':
    unittest.main()
