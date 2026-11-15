"""Run PointNeXt-assisted KISS-ICP from a ROS1 bag or a packed scan cache."""
import argparse
import csv
import json
import math
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
from data_utils.DegSceneDataLoader import farthest_point_sample, pc_normalize
from models import pointnext_backbone
from models.deg_scene_model import DegSceneModel

PACKED = np.dtype({'names': ['x', 'y', 'z', 't'],
                   'formats': ['<f4', '<f4', '<f4', '<f8'],
                   'offsets': [0, 4, 8, 16], 'itemsize': 24})
TYPES = {1: 'i1', 2: 'u1', 3: 'i2', 4: 'u2', 5: 'i4', 6: 'u4', 7: 'f4', 8: 'f8'}


def decode_scan(msg):
    fields = {f.name: f for f in msg.fields}
    temporal = next((n for n in ['timestamp', 't', 'time'] if n in fields), None)
    names = ['x', 'y', 'z', temporal]
    if any(n not in fields or fields[n].count != 1 for n in names):
        raise ValueError('Expected scalar XYZ and native timestamp/t/time fields')
    if fields[temporal].datatype not in ([6] if temporal == 't' else [7, 8]):
        raise ValueError('Expected uint32 nanoseconds for t; floating seconds otherwise')
    if msg.row_step < msg.width * msg.point_step or len(msg.data) != msg.row_step * msg.height:
        raise ValueError('Invalid PointCloud2 row stride/payload size')
    endian = '>' if msg.is_bigendian else '<'
    dtype = np.dtype({'names': names, 'formats': [endian + TYPES[fields[n].datatype] for n in names],
                      'offsets': [fields[n].offset for n in names], 'itemsize': msg.point_step})
    a = np.ndarray((msg.height, msg.width), dtype=dtype, buffer=msg.data,
                   strides=(msg.row_step, msg.point_step))
    xyz = np.column_stack([a[n].ravel() for n in names[:3]])
    times = a[temporal].ravel().astype(np.float64) * (1e-9 if temporal == 't' else 1.)
    keep = np.isfinite(xyz).all(axis=1) & np.any(xyz != 0, axis=1)
    if not keep.any() or not np.isfinite(times[keep]).all():
        raise ValueError('No valid points or nonfinite native point time')
    if temporal != 'timestamp':
        if np.any(np.abs(times[keep]) > 1.):
            raise ValueError('Implausible relative point time (>1 second)')
        times = msg.header.stamp.sec + msg.header.stamp.nanosec / 1e9 + times
    if not 0 < np.ptp(times[keep]) < 1.:
        raise ValueError('Invalid point-time span')
    packed = np.zeros(int(keep.sum()), dtype=PACKED)
    for i, name in enumerate('xyz'):
        packed[name] = xyz[keep, i]
    packed['t'] = times[keep]
    return packed


def prepare_cache(bag, topic, output, count=None):
    from rosbags.highlevel import AnyReader

    output.mkdir()
    fields = ['frame', 'offset_bytes', 'kept_points', 'time_min', 'time_max']
    total = 0
    with AnyReader([bag]) as reader, (output / 'points.bin').open('xb') as points, (output / 'frames.csv').open('x', newline='') as table:
        connections = [c for c in reader.connections if c.topic == topic]
        if not connections:
            raise ValueError(f'Point-cloud topic missing: {topic}')
        writer = csv.DictWriter(table, fieldnames=fields)
        writer.writeheader()
        for connection, _, raw in reader.messages(connections=connections):
            packed = decode_scan(reader.deserialize(raw, connection.msgtype))
            writer.writerow(dict(frame=total, offset_bytes=points.tell(), kept_points=len(packed),
                                 time_min=packed['t'].min(), time_max=packed['t'].max()))
            points.write(packed.tobytes())
            total += 1
            if total == count:
                break
    if not total or (count is not None and total != count):
        raise ValueError(f'Expected {count or "at least one"} scans, found {total}')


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


def predict(cache, frames, checkpoint, output, device, samples=None):
    torch.set_num_threads(4)
    torch.manual_seed(42)
    np.random.seed(42)
    torch.use_deterministic_algorithms(True)
    pointnext_backbone.farthest_point_sample = training_fps
    model = DegSceneModel(backbone='pointnext', input_channel=3, num_dir_bins=12).to(device).eval()
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)['model_state_dict']
    model.load_state_dict(state, strict=True)
    sampled = None
    if samples:
        if samples.stat().st_size % (2048 * 3 * 4) or samples.stat().st_size < len(frames) * 2048 * 3 * 4:
            raise ValueError('Invalid float32 [frames,2048,3] sample cache size')
        sampled = np.memmap(samples, dtype='<f4', mode='r').reshape(-1, 2048, 3)
    fields = ['frame', 'timestamp', 'class_id', 'class_confidence',
              'axis_lidar_x', 'axis_lidar_y', 'axis_lidar_z']
    with (cache / 'points.bin').open('rb') as points, output.open('x', newline='') as f, torch.inference_mode():
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for base in range(0, len(frames), 16):
            batch = []
            for i in range(base, min(base + 16, len(frames))):
                if sampled is not None:
                    xyz = np.array(sampled[i], copy=True)
                else:
                    row = frames[i]
                    count = int(row['kept_points'])
                    points.seek(int(row['offset_bytes']))
                    raw = np.frombuffer(points.read(count * 24), dtype=PACKED)
                    if len(raw) != count or count < 1:
                        raise ValueError(f'Truncated or empty scan {i}')
                    xyz = np.column_stack([raw[k] for k in 'xyz'])
                    if not np.isfinite(xyz).all():
                        raise ValueError(f'Nonfinite points in scan {i}')
                    xyz = (farthest_point_sample(xyz, 2048, start_idx=int(np.argmax(np.sum(xyz**2, axis=1))))
                           if len(xyz) >= 2048 else xyz[np.arange(2048) % len(xyz)])
                if not np.isfinite(xyz).all():
                    raise ValueError(f'Nonfinite sampled points in scan {i}')
                batch.append(pc_normalize(xyz))
            result = model(torch.from_numpy(np.stack(batch)).transpose(2, 1).contiguous().to(device))
            classes = result['class_logits'].softmax(-1).cpu().numpy()
            bins = result['dir_bin_logits'].argmax(-1).cpu().numpy()
            for j, row in enumerate(frames[base:base + len(batch)]):
                k = int(classes[j].argmax())
                theta = math.radians((int(bins[j]) + .5) * 15.)
                row_time = float(row['time_min']) + (float(row['time_max']) - float(row['time_min'])) * .5
                writer.writerow(dict(frame=base + j, timestamp=row_time, class_id=k,
                                     class_confidence=float(classes[j, k]),
                                     axis_lidar_x=math.cos(theta) if k == 0 else 0.,
                                     axis_lidar_y=math.sin(theta) if k == 0 else 0., axis_lidar_z=0.))
            print(f'PointNeXt: {base + len(batch)}/{len(frames)}', flush=True)


def main():
    config = json.loads((ROOT / 'config.json').read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sequence', choices=config['sequences'], required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--bag', type=Path)
    source.add_argument('--cache', type=Path, help='Directory with points.bin and frames.csv')
    parser.add_argument('--output', type=Path, required=True, help='New output directory')
    parser.add_argument('--binary', type=Path, default=ROOT / 'build/kiss_pointnext')
    parser.add_argument('--checkpoint', type=Path, default=ROOT.parents[1] / config['checkpoint'])
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--count', type=int, help='Process the first N scans')
    parser.add_argument('--samples', type=Path, help='Optional raw float32 [frames,2048,3] samples')
    args = parser.parse_args()
    if args.count is not None and args.count < 1:
        parser.error('--count must be positive')
    if not args.binary.is_file() or not args.checkpoint.is_file():
        parser.error('Build kiss_pointnext and provide a PointNeXt checkpoint first')
    sequence = config['sequences'][args.sequence]
    args.output.mkdir(parents=True, exist_ok=False)
    cache = args.cache or args.output / 'cache'
    if args.bag:
        prepare_cache(args.bag, sequence['topic'], cache, args.count)
    with (cache / 'frames.csv').open(newline='') as f:
        frames = list(csv.DictReader(f))
    if not frames or (args.count is not None and args.count > len(frames)):
        parser.error('Requested scan count exceeds the cache')
    if args.count is not None:
        frames = frames[:args.count]
    if [int(row['frame']) for row in frames] != list(range(len(frames))):
        parser.error('Cache frames must start at zero and be consecutive')
    predictions = args.output / 'predictions.csv'
    predict(cache, frames, args.checkpoint, predictions, args.device, args.samples)
    kiss = config['kiss']
    command = [str(args.binary.resolve()), str((cache / 'points.bin').resolve()),
               str((cache / 'frames.csv').resolve()), str(predictions.resolve()), str(len(frames)),
               str(sequence['voxel_size']), *map(str, sequence['up_world']),
               str((args.output / 'trajectory.tum').resolve()), str(sequence['open_weight']),
               str(kiss['min_range']), str(kiss['max_range']), str(kiss['max_points_per_voxel']),
               str(kiss['initial_threshold']), str(kiss['min_motion_th'])]
    subprocess.run(command, check=True)


if __name__ == '__main__':
    main()
