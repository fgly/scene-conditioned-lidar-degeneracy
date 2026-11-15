"""Recompute paired APE/PIE10 from TUM trajectories and an external reference.

Retains the historical position-only, independent SE(3), fixed-scale protocol.
PIE10 compares world displacement vectors over 10 consecutive input scans.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def interpolate(reference, times, max_gap):
    t = reference[:, 0] - reference[0, 0]
    x = np.asarray(times) - reference[0, 0]
    hi = np.clip(np.searchsorted(t, x), 0, len(t) - 1)
    lo = np.maximum(hi - 1, 0)
    valid = ((x >= t[0]) & (x <= t[-1]) &
             ((t[hi] == x) | ((t[hi] - t[lo]) <= max_gap)))
    positions = np.full((len(x), 3), np.nan)
    for j in range(3):
        positions[valid, j] = np.interp(x[valid], t, reference[:, j + 1])
    return positions, valid


def align(positions, reference):
    p = positions - positions.mean(axis=0)
    g = reference - reference.mean(axis=0)
    u, _, vh = np.linalg.svd(g.T @ p / len(p))
    sign = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vh) < 0:
        sign[-1, -1] = -1
    rotation = u @ sign @ vh
    return p @ rotation.T + reference.mean(axis=0)


def displacement_pairs(valid, delta=10):
    return np.array([(i, i + delta) for i in range(len(valid) - delta)
                     if valid[i:i + delta + 1].all()], dtype=int).reshape(-1, 2)


def main():
    config = json.loads((ROOT / 'config.json').read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sequence', choices=config['sequences'], required=True)
    parser.add_argument('--reference', type=Path, required=True, help='Original external reference TUM')
    parser.add_argument('--a', type=Path, help='Defaults to the archived baseline')
    parser.add_argument('--b', type=Path, help='Defaults to the archived PointNeXt trajectory')
    parser.add_argument('--verify-saved', action='store_true', help='Compare with released metrics (atol=1e-8 m)')
    args = parser.parse_args()
    seq = config['sequences'][args.sequence]
    if hashlib.sha256(args.reference.read_bytes()).hexdigest() != seq['reference_sha256']:
        parser.error('Reference SHA256 differs from the experiment reference')
    reference = np.loadtxt(args.reference, ndmin=2)
    reference = reference[np.argsort(reference[:, 0], kind='stable')]
    reference = reference[np.r_[True, np.diff(reference[:, 0]) > 0]]
    if not np.isfinite(reference).all() or len(reference) < 2:
        parser.error('Reference must have at least two finite records')
    folder = ROOT / 'results' / args.sequence
    a = np.loadtxt(args.a or folder / 'A.tum', ndmin=2)
    b = np.loadtxt(args.b or folder / 'B.tum', ndmin=2)
    for trajectory in (a, b):
        if trajectory.shape != (seq['frames'], 8) or not np.isfinite(trajectory).all():
            parser.error('Only complete finite full-sequence TUM trajectories are scored')
        if not np.all(np.diff(trajectory[:, 0]) > 0):
            parser.error('Trajectory timestamps must increase')
    np.testing.assert_allclose(a[:, 0], b[:, 0], atol=5e-7, rtol=0)
    with (folder / 'frames.csv').open(newline='') as f:
        frames = list(csv.DictReader(f))
    times = np.array([(float(r['time_min']) + (float(r['time_max']) - float(r['time_min'])) * .5)
                      for r in frames])
    np.testing.assert_allclose(a[:, 0], times, atol=5e-7, rtol=0)
    np.testing.assert_array_equal(seq['reference_right_multiply'], np.eye(4))
    gt, valid = interpolate(reference, times, seq['gt_max_gap_s'])
    pairs = displacement_pairs(valid)
    if valid.sum() < 20 or not len(pairs):
        parser.error('Insufficient common reference support')
    output = {'sequence': args.sequence, 'reference_supported_frames': int(valid.sum()),
              'PIE10_pairs': len(pairs), 'methods': {}}
    for method, trajectory in [('KISS-ICP', a), ('Ours', b)]:
        full = np.full_like(gt, np.nan)
        full[valid] = align(trajectory[valid, 1:4], gt[valid])
        ape = np.linalg.norm(full[valid] - gt[valid], axis=1)
        i, j = pairs.T
        pie = np.linalg.norm((full[j] - full[i]) - (gt[j] - gt[i]), axis=1)
        output['methods'][method] = {'APE_RMSE_m': float(np.sqrt(np.mean(ape**2))),
                                     'PIE10_RMSE_m': float(np.sqrt(np.mean(pie**2)))}
    if args.verify_saved:
        with (ROOT / 'results/metrics_summary.csv').open(newline='') as f:
            expected = [r for r in csv.DictReader(f) if r['configuration'] == seq['configuration']
                        and r['frames'] == str(seq['frames'])]
        assert len(expected) == 2
        for row in expected:
            assert int(row['reference_supported_frames']) == valid.sum()
            for metric in ('APE_RMSE_m', 'PIE10_RMSE_m'):
                np.testing.assert_allclose(output['methods'][row['method']][metric],
                                           float(row[metric]), atol=1e-8, rtol=0)
        output['saved_metrics_match'] = True
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
