# PointNeXt + KISS-ICP validation

This directory packages the existing single-scan PointNeXt priors, a small KISS-ICP integration, and paired downstream odometry results. The repository's training, model, and inference source files are unchanged. KISS-ICP is LiDAR odometry here: no loop closure, pose fusion, or backend optimization is added.

## Upstream and integration

- Original project: [PRBonn/kiss-icp](https://github.com/PRBonn/kiss-icp), MIT license; see [LICENSE.KISS-ICP](LICENSE.KISS-ICP).
- Version: **v0.3.0**, commit [`460c6f2cc3616c122c42006898036df9c20b636f`](https://github.com/PRBonn/kiss-icp/tree/460c6f2cc3616c122c42006898036df9c20b636f). This integration targets that API, not current KISS-ICP releases.
- [pipeline.patch](pipeline.patch) changes only the pose-update hook and the associated pipeline declarations. [WeakCorrection.hpp](WeakCorrection.hpp) supplies the correction; [replay.cpp](replay.cpp) feeds scans and PointNeXt predictions into the native pipeline. Full upstream source and compiled binaries are not vendored.
- [CMakeLists.txt](CMakeLists.txt) compiles the original ICP core from an external checkout. It builds the original baseline separately and patches two **build-directory copies** for the PointNeXt executable. It neither edits the external checkout nor depends on the old local static library.

The right increment is `xi = Log(T_pred^-1 T_icp)`, ordered `tx,ty,tz,rx,ry,rz`. For a confident tunnel prediction, the translation correction along the predicted LiDAR-frame axis is suppressed by 0.5. For an open prediction, the correction in the plane orthogonal to measured gravity is suppressed by the configured weight. Rotation suppression is zero; other/low-confidence predictions return the ICP pose directly. Corrected poses feed the map, adaptive threshold, motion history, subsequent deskew, and prediction. ICP correspondences, residuals, robust kernel, and solver remain the upstream implementation.

Classes are `0=tunnel_like`, `1=open_like`, `2=nondeg_or_other`; the confidence threshold is 0.5. Tunnel direction uses the trained 12-bin head, with axial angle `(bin + 0.5) * 15 degrees`. The untrained direction-existence, continuous-vector, and yaw heads do not gate correction. Initial calibrated IMU acceleration supplies gravity only; GT is never read by the replay program.

## Selected results and limits

Units are meters. A is original KISS-ICP; B is PointNeXt + KISS-ICP. Every pair uses the same scans, range limits, and voxel size.

| Sequence | Frames / reference support | Voxel / Open weight | APE RMSE A → B | PIE10 RMSE A → B |
|---|---:|---:|---:|---:|
| GEODE Tunneling4 Alpha | 2128 / 1829 | 0.5 / 0.5 | 0.24831 → 0.22834 | 0.23683 → 0.21669 |
| GEODE Offroad3 Beta | 3264 / 2720 | 1.0 / 0.2 | 9.29287 → 1.73278 | 1.31895 → 0.64521 |
| Oxford Christ Church 03 | 3123 / 3123 | 0.5 / 0.5 | 0.07125 → 0.07228 | 0.08340 → 0.08168 |

These three configurations were selected **post hoc by the lowest full-trajectory B APE among recorded candidates**, separately for each sequence. They are illustrative selections, not a common fixed-configuration benchmark or an independent test-set selection. Offroad3 may overlap the model's training sources. Oxford represents an everyday environment; this is not a per-frame nondegeneracy ground-truth label. Its APE slightly worsens, and 2154/3123 frames received tunnel correction.

The broader results are retained to make configuration sensitivity visible:

- [pointnext_all_configurations.csv](results/pointnext_all_configurations.csv): all ten original fixed-weight comparisons across five sequences and two voxel sizes. APE improves in 5/10 pairs; both APE and PIE10 improve in 2/10. Offroad3 APE worsens from 9.29287 to 13.60814 m with Open weight 0.5 at voxel 1.0 m.
- [offroad3_tuning.csv](results/offroad3_tuning.csv): the later P5/P9/R0 full and suffix comparisons. The development-selected P5 baseline reaches 2.09738 m APE, while its matched B reaches 20.49879 m. The illustrated R0 is a favorable post-hoc full-trajectory selection, not the development winner.
- [metrics_summary.csv](results/metrics_summary.csv): the six rows corresponding to the displayed maps and selected trajectories.

Small differences have not been established as robust across compilers, threads, or repeated runs. Original A/B wall times came from different execution loads and exclude offline inference/FPS preparation; they do not support a speedup or end-to-end real-time claim. Suppression biases the ICP update toward the motion prediction; it does not add observable constraints.

The main README references the three original PNG files in `../../assets/` once each. They are accumulated maps, not individual network input scans: every fifth scan and the last scan, midpoint SE(3) deskew using saved B poses, 0.5 m display voxels, gravity-leveled top view, at most 110,000 displayed points. Height colors saturate outside the 2nd–98th percentiles. Source experiment names and parameters are recorded in [config.json](config.json).

## Reproduction

### 1. Check the delivered records

From the repository root:

```bash
python experiments/kiss_icp/verify.py
python -m unittest discover -s experiments/kiss_icp -p 'test_*.py'
```

The first command checks SHA256 and byte counts without external data. The tests need NumPy and the repository's PyTorch installation. The released checkpoint is reused, not uploaded again:

```text
log/deg_scene/smoke_pointnext_bs8_ep2/checkpoints/best_model.pth
SHA256 d7def7645e6d90d1363ab0febf9d2d1e525e6424ae29edb855926a4671e0cac5
```

It strictly loads 163 state entries / 4,518,259 parameters. Its directory name is historical; the training log contains 100 epochs and the checkpoint was saved at zero-based epoch 69. This package validates its SLAM integration and does not certify all manuscript classification tables or losses.

### 2. Build the native programs (Linux / WSL)

C++17, CMake >=3.16, Git, and the upstream Eigen/Sophus/TBB/robin-map dependencies are required. CMake prefers system packages and falls back to the versions pinned by KISS-ICP v0.3.0; network access is needed for missing dependencies. Python dependencies are those in the main installation instructions, including a separately installed PyTorch. ROS is not required.

```bash
git clone --branch v0.3.0 --depth 1 https://github.com/PRBonn/kiss-icp.git ../kiss-icp-v030
cmake -S experiments/kiss_icp -B experiments/kiss_icp/build \
  -DKISS_ICP_SOURCE="$(realpath ../kiss-icp-v030)"
cmake --build experiments/kiss_icp/build -j4
ctest --test-dir experiments/kiss_icp/build --output-on-failure
```

Keep the checkout's `cpp/kiss_icp` files pristine. The three native checks cover tilted gravity and axis sign, independent translation weights and rotation behavior, exact pass-through, corrected map insertion, and motion-state feedback. Assertions stay enabled in Release builds.

### 3. Prepare the external scans

Raw datasets and reference trajectories are not redistributed. Obtain the matching [GEODE](https://thisparticle.github.io/geode/) and [Oxford Spires](https://huggingface.co/datasets/ori-drs/oxford_spires_dataset) sequences under their own terms:

| CLI sequence | ROS1 bag | Point-cloud topic | Expected scans |
|---|---|---|---:|
| `tunneling4` | `Tunneling_tunnel4_alpha.bag` | `/velodyne_points` | 2128 |
| `offroad3` | `Offroad3_beta.bag` | `/ouster/points` | 3264 |
| `oxford_cc03` | `1710755015_2024-03-18-09-43-36_0.bag` | `/hesai/pandar` | 3123 |

For each sequence, run the exporter with its bag and a new output directory:

```bash
python experiments/kiss_icp/prepare_cache.py \
  --sequence tunneling4 --bag /data/Tunneling_tunnel4_alpha.bag \
  --output /data/cache/tunneling4
```

The exporter uses `rosbags`, preserves point order, removes only nonfinite/zero XYZ, and checks the complete packed-byte SHA256 against `config.json` before installing the archived frame table. Velodyne uses header time plus signed `time` seconds; Ouster uses header time plus uint32 `t` nanoseconds; Hesai uses absolute float64 `timestamp`. No point time is synthesized. Failed/partial exports have no valid frame table and must not be used.

For an existing cache, the binary is a concatenation of 24-byte little-endian point records: float32 x/y/z at offsets 0/4/8, four zero padding bytes, float64 absolute seconds at offset 16. The supplied `results/<sequence>/frames.csv` records byte offsets, kept-point counts, and time extents. Raw cache SHA256 values are in `config.json`. Network inputs use raw LiDAR XYZ before ICP cropping/deskew; ICP uses range 5–100 m, midpoint deskew, 20 points/voxel, initial threshold 2.0, and minimum motion 0.1 m.

### 4. Replay matched A/B trajectories

The included per-frame PointNeXt predictions make replay independent of GPU RNG differences. Run both methods from frame zero into separate new directories; replace `tunneling4` and its cache path for the other sequences:

```bash
python experiments/kiss_icp/run.py \
  --sequence tunneling4 --cache /data/cache/tunneling4 \
  --binary experiments/kiss_icp/build/kiss_original --method A \
  --output experiments/kiss_icp/reruns/tunneling4/A
python experiments/kiss_icp/run.py \
  --sequence tunneling4 --cache /data/cache/tunneling4 \
  --binary experiments/kiss_icp/build/kiss_pointnext --method B \
  --output experiments/kiss_icp/reruns/tunneling4/B
```

`run.py` reads `config.json`, enforces the archived frame table and prediction order, and refuses an existing output directory. The native replay uses one TBB thread. Outputs are TUM trajectory, per-frame predicted/ICP/corrected poses, increments/projectors, and the command arguments. Add `--count 20` for a prefix check; prefix trajectories are not full-sequence results. To check disabled equivalence, also run `kiss_pointnext` with `--method A` and compare its TUM bytes with `kiss_original`.

The class threshold 0.5, Tunnel weight 0.5, rotation weight 0, and enabled deskew are fixed adapter settings recorded in `config.json`; those entries are not runtime tuning switches. Voxel size and Open weight select the released per-sequence configurations.

### 5. Recompute the metrics

Prepare the exact external reference recorded by SHA256 in `config.json`:

- Tunneling4: original GEODE `groundtruth/traj/metro_tunnel/Tunneling_tunnel4.txt`, position reference; retain the original bytes.
- Offroad3: original GEODE `groundtruth/traj/offroad/Offroad3.txt` (raw SHA256 `dabaa600e823c7af2374377e449a8a41c7ff000e37e94836cf52d34ccbed5255`). Stable-sort its nonempty lines by numeric timestamp, preserve all values, and join with CRLF plus a final CRLF to reproduce `Offroad3_gt_sorted.tum`.
- Oxford: use the sequence's official `gt-tum.txt` in the base frame and convert to the LiDAR frame as below. This conversion is only for offline evaluation.

Oxford reference conversion (requires SciPy):

```python
import numpy as np
from scipy.spatial.transform import Rotation

gt = np.loadtxt('/data/Christ Church 03/gt-tum.txt', ndmin=2)
lidar = gt.copy()
lidar[:, 1:4] += Rotation.from_quat(gt[:, 4:8]).apply([0., 0., .124])
lidar[:, 4:8] = (Rotation.from_quat(gt[:, 4:8]) * Rotation.from_quat([0., 0., 1., 0.])).as_quat()
with open('/data/groundtruth_lidar.tum', 'w', newline='\n') as f:
    np.savetxt(f, lidar, fmt='%.12f')
```

The evaluator defaults to the saved A/B trajectories:

```bash
python experiments/kiss_icp/evaluate.py --sequence tunneling4 \
  --reference /data/Tunneling_tunnel4.txt --verify-saved
```

Repeat with `offroad3` / `Offroad3_gt_sorted.tum` and `oxford_cc03` / `groundtruth_lidar.tum`. For new full replays, pass `--a .../A/trajectory.tum --b .../B/trajectory.tum`; omit `--verify-saved` if evaluating newly inferred priors or numerically different trajectories.

Evaluation uses scan-midpoint timestamps, zero time offset, independently fitted SE(3) position alignment with fixed scale 1, and common reference support. Reference interpolation gaps are capped at 1.0 s / 0.1 s / 0.15 s for tunnel / offroad / Oxford. PIE10 is the world displacement-vector error over ten **consecutive original scans**, excluding every pair crossing a reference gap. It is not full-pose RPE, a 10 m interval, or ten compressed valid-reference samples. These three references use identity right-multiply after the preparation above; reference attitude is not used in the reported metrics.

### 6. Optional fresh PointNeXt inference

```bash
python experiments/kiss_icp/predict.py --sequence tunneling4 \
  --cache /data/cache/tunneling4 --device cuda \
  --output experiments/kiss_icp/reruns/tunneling4/predictions.csv
```

Pass that file to `run.py --predictions ...`. Raw outer NumPy FPS can be slow; `--samples /data/samples.f32` instead accepts an existing little-endian float32 `[frames,2048,3]` raw-XYZ cache. Outer FPS starts at the point farthest from the origin, followed by centering/unit-radius normalization; scans with fewer points repeat indices. The experiment-local FPS helper retains the training implementation's CPU RNG initialization without modifying the repository backbone. CUDA deterministic workspace configuration is set before importing PyTorch.

Historical inference used Windows Python 3.11, PyTorch 2.7.1+cu118, RTX 4070 SUPER, seed 42 and batch size 16. The original five-sequence processing order is recorded in `config.json`; resetting inference for a selected sequence changes later sequences' internal FPS RNG history. Fresh inference is therefore a new run, not guaranteed to recreate every saved probability. Use the archived predictions for reproducing the reported SLAM comparisons.

## Checks performed for this release

[release_verification.json](results/release_verification.json) records the verification scope. The package was compiled with GCC 9.4 / CMake 3.22.1 in WSL Ubuntu 20.04; all three native checks and four Python checks passed. All three sequences' A/B and disabled variants were rerun for the first 20 scans: all six trajectory prefixes exactly matched their archives and disabled variants were byte-identical to original KISS-ICP. First-scan conversion from each source bag matched the original packed bytes; the first 16 tunnel PointNeXt probability vectors matched exactly. All six full saved trajectories were rescored against the original external references and matched the reported metrics within 1e-8 m.

Full-sequence odometry and all five-sequence neural inference were **not rerun for this packaging task**. Complete historical selected trajectories/predictions are supplied, together with full comparison tables and SHA256 provenance. No new end-to-end benchmark claim is made.
