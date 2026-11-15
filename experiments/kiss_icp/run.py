"""Replay one sequence with the archived PointNeXt predictions; no GT is read."""
import argparse
import csv
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    config = json.loads((ROOT / 'config.json').read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sequence', choices=config['sequences'], required=True)
    parser.add_argument('--cache', type=Path, required=True, help='points.bin and frames.csv')
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--method', choices=['A', 'B'], required=True)
    parser.add_argument('--output', type=Path, required=True, help='New output directory')
    parser.add_argument('--count', type=int, help='Prefix check only; omit for full sequence')
    parser.add_argument('--predictions', type=Path, help='Optional newly generated predictions')
    args = parser.parse_args()
    seq = config['sequences'][args.sequence]
    count = seq['frames'] if args.count is None else args.count
    if not 1 <= count <= seq['frames']:
        parser.error('--count is outside the sequence')
    archived = ROOT / 'results' / args.sequence
    # A frame table mismatch can silently pair network priors with different scans.
    if (args.cache / 'frames.csv').read_bytes() != (archived / 'frames.csv').read_bytes():
        parser.error('frames.csv differs from the archived input; use the documented cache format')
    predictions = args.predictions or archived / 'predictions.csv'
    with predictions.open(newline='') as f:
        rows = list(csv.DictReader(f))
    if len(rows) != seq['frames'] or [int(r['frame']) for r in rows] != list(range(seq['frames'])):
        parser.error('prediction frame count/order mismatch')
    args.output.mkdir(parents=True, exist_ok=False)
    kiss = config['kiss']
    command = [str(args.binary.resolve()), str((args.cache / 'points.bin').resolve()),
               str((args.cache / 'frames.csv').resolve()), str(predictions.resolve()),
               '0', str(count), str(seq['voxel_size']), str(int(args.method == 'B')),
               *map(str, seq['up_world']), str((args.output / 'trajectory').resolve()),
               str(seq['omega_open_translation']), '0', str(kiss['min_range']),
               str(kiss['max_range']), str(kiss['max_points_per_voxel']),
               str(kiss['initial_threshold']), str(kiss['min_motion_th']), '1']
    (args.output / 'command.json').write_text(json.dumps(command, indent=2) + '\n')
    subprocess.run(command, check=True)


if __name__ == '__main__':
    main()
