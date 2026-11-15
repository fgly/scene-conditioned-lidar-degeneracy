"""Export the original ROS1 PointCloud2 sequence to the archived PACKED24 format."""
import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
TYPES = {1: 'i1', 2: 'u1', 3: 'i2', 4: 'u2', 5: 'i4', 6: 'u4', 7: 'f4', 8: 'f8'}
PACKED = np.dtype({'names': ['x', 'y', 'z', 't'],
                   'formats': ['<f4', '<f4', '<f4', '<f8'],
                   'offsets': [0, 4, 8, 16], 'itemsize': 24})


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


def main():
    from rosbags.highlevel import AnyReader

    config = json.loads((ROOT / 'config.json').read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sequence', choices=config['sequences'], required=True)
    parser.add_argument('--bag', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='New cache directory')
    args = parser.parse_args()
    seq = config['sequences'][args.sequence]
    archived = ROOT / 'results' / args.sequence / 'frames.csv'
    with archived.open(newline='') as f:
        frames = list(csv.DictReader(f))
    args.output.mkdir(parents=True, exist_ok=False)
    digest = hashlib.sha256()
    count = 0
    with AnyReader([args.bag]) as reader, (args.output / 'points.bin').open('xb') as dst:
        connections = [c for c in reader.connections if c.topic == seq['pointcloud_topic']]
        if not connections:
            raise ValueError('Point-cloud topic missing from bag')
        for connection, _, raw in reader.messages(connections=connections):
            if count >= len(frames):
                raise ValueError('More scans than archived input')
            packed = decode_scan(reader.deserialize(raw, connection.msgtype))
            row = frames[count]
            if len(packed) != int(row['kept_points']) or dst.tell() != int(row['offset_bytes']):
                raise ValueError(f'Point count/offset differs at frame {count}')
            np.testing.assert_allclose([packed['t'].min(), packed['t'].max()],
                                       [float(row['time_min']), float(row['time_max'])], atol=5e-7, rtol=0)
            payload = packed.tobytes()
            dst.write(payload)
            digest.update(payload)
            count += 1
    if count != seq['frames'] or digest.hexdigest() != seq['input_points_sha256']:
        raise ValueError('Raw cache frame count/SHA256 mismatch; do not use this cache')
    shutil.copyfile(archived, args.output / 'frames.csv')
    print(f'PASS: {count} frames; packed point SHA256 matches the archived input')


if __name__ == '__main__':
    main()
