"""The training FPS starts from the CPU RNG on both CPU and CUDA."""
import unittest

from predict import training_fps, torch


class SamplingCheck(unittest.TestCase):
    def test_square_has_expected_farthest_point_order(self):
        for device in ['cpu'] + (['cuda'] if torch.cuda.is_available() else []):
            torch.manual_seed(42)
            xyz = torch.tensor([[[0., 0., 0.], [1., 0., 0.],
                                 [0., 1., 0.], [1., 1., 0.]]], device=device)
            self.assertEqual(training_fps(xyz, 4).cpu().tolist(), [[2, 1, 0, 3]])


if __name__ == '__main__':
    unittest.main()
