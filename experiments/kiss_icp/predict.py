"""Generate fresh PointNeXt priors from packed scans or sampled raw-LiDAR XYZ.

For exact historical replay, use the included predictions.csv files. A fresh
single-sequence inference has a different FPS RNG history from the original
five-sequence batch run, even with the same seed and checkpoint.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
from data_utils.DegSceneDataLoader import farthest_point_sample, pc_normalize
from models.deg_scene_model import DegSceneModel
from models import pointnext_backbone

PACKED = np.dtype({'names': ['x', 'y', 'z', 't'],
                   'formats': ['<f4', '<f4', '<f4', '<f8'],
                   'offsets': [0, 4, 8, 16], 'itemsize': 24})


def training_fps(xyz, npoint):
    """Match the training helper's CPU RNG initialization, including on CUDA."""
    batch, count, _ = xyz.shape
    centroids = torch.zeros(batch, npoint, dtype=torch.long).to(xyz.device)
    distance = torch.ones(batch, count).to(xyz.device) * 1e10
    farthest = torch.randint(0, count, (batch,), dtype=torch.long).to(xyz.device)
    indices = torch.arange(batch, dtype=torch.long).to(xyz.device)
    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = xyz[indices, farthest, :].view(batch, 1, 3)
        dist = torch.sum((xyz - centroid) ** 2, -1)
        mask = dist < distance
        distance[mask] = dist[mask]
        farthest = torch.max(distance, -1)[1]
    return centroids


def main():
    config = json.loads((ROOT / 'config.json').read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sequence', choices=config['sequences'], required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--samples', type=Path, help='Little-endian float32 [frames,2048,3], raw XYZ')
    inputs.add_argument('--cache', type=Path, help='Packed points.bin; raw NumPy FPS is slower')
    parser.add_argument('--output', type=Path, required=True, help='New predictions CSV')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    checkpoint = ROOT.parents[1] / config['checkpoint']
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != config['checkpoint_sha256']:
        parser.error('Checkpoint SHA256 differs from the released PointNeXt model')
    torch.set_num_threads(4)
    torch.manual_seed(42)
    np.random.seed(42)
    torch.use_deterministic_algorithms(True)
    pointnext_backbone.farthest_point_sample = training_fps
    model = DegSceneModel(backbone='pointnext', input_channel=3, num_dir_bins=12).to(args.device).eval()
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)['model_state_dict']
    model.load_state_dict(state, strict=True)
    with (ROOT / 'results' / args.sequence / 'frames.csv').open(newline='') as f:
        frames = list(csv.DictReader(f))
    if args.samples:
        if args.samples.stat().st_size != len(frames) * 2048 * 3 * 4:
            parser.error('Sample cache has the wrong byte count')
        sampled = np.memmap(args.samples, dtype='<f4', mode='r', shape=(len(frames), 2048, 3))
    else:
        if (args.cache / 'frames.csv').read_bytes() != (ROOT / 'results' / args.sequence / 'frames.csv').read_bytes():
            parser.error('frames.csv differs from the archived input')

    def sample(index):
        if args.samples:
            xyz = np.array(sampled[index], copy=True)
        else:
            row = frames[index]
            with (args.cache / 'points.bin').open('rb') as f:
                f.seek(int(row['offset_bytes']))
                raw = np.frombuffer(f.read(int(row['kept_points']) * 24), dtype=PACKED)
            xyz = np.column_stack([raw[k] for k in 'xyz'])
            if not len(xyz) or not np.isfinite(xyz).all():
                raise ValueError('Empty or nonfinite point cloud')
            xyz = (farthest_point_sample(xyz, 2048, start_idx=int(np.argmax(np.sum(xyz**2, axis=1))))
                   if len(xyz) >= 2048 else xyz[np.arange(2048) % len(xyz)])
        if not np.isfinite(xyz).all():
            raise ValueError('Nonfinite sampled points')
        return pc_normalize(xyz)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = ['frame', 'timestamp', 'class_id', 'class_confidence', 'dir_exist_prob',
              'dir_bin_prob', 'axis_lidar_x', 'axis_lidar_y', 'axis_lidar_z', 'eligible']
    with args.output.open('x', newline='') as f, torch.inference_mode():
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for base in range(0, len(frames), 16):
            batch = np.stack([sample(i) for i in range(base, min(base + 16, len(frames)))])
            result = model(torch.from_numpy(batch).transpose(2, 1).contiguous().to(args.device))
            classes = result['class_logits'].softmax(-1).cpu().numpy()
            bins = result['dir_bin_logits'].softmax(-1).cpu().numpy()
            for j in range(len(batch)):
                k, b = int(classes[j].argmax()), int(bins[j].argmax())
                theta = math.radians((b + .5) * 15.)
                row = frames[base + j]
                writer.writerow(dict(frame=base + j, timestamp=float(row['time_min']) +
                    (float(row['time_max']) - float(row['time_min'])) * .5,
                    class_id=k, class_confidence=float(classes[j, k]), dir_exist_prob=0.,
                    dir_bin_prob=float(bins[j, b]), axis_lidar_x=math.cos(theta) if k == 0 else 0.,
                    axis_lidar_y=math.sin(theta) if k == 0 else 0., axis_lidar_z=0.,
                    eligible=int(k != 2 and classes[j, k] >= .5)))
            print(f'{base + len(batch)}/{len(frames)}', flush=True)


if __name__ == '__main__':
    main()
