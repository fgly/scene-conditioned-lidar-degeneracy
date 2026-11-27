# PointNeXt + KISS-ICP

A LiDAR odometry integration using [KISS-ICP v0.3.0](https://github.com/PRBonn/kiss-icp/tree/v0.3.0), commit `460c6f2cc3616c122c42006898036df9c20b636f`. Upstream code is fetched separately and used under its [MIT license](LICENSE.KISS-ICP).

## Build

Use Linux or WSL with C++17, CMake >=3.16, Git, and Python. Install PyTorch for your device, then `python -m pip install numpy rosbags`. CMake uses installed Eigen, Sophus, TBB and robin-map packages where available, otherwise it downloads the upstream pinned versions. ROS is not required.

From the repository root:

```bash
git clone --branch v0.3.0 --depth 1 https://github.com/PRBonn/kiss-icp.git ../kiss-icp-v030
cmake -S experiments/kiss_icp -B experiments/kiss_icp/build \
  -DKISS_ICP_SOURCE="$(realpath ../kiss-icp-v030)"
cmake --build experiments/kiss_icp/build -j4
```

`pipeline.patch` is applied to build-directory copies. Keep the upstream checkout unmodified.

## Run

```bash
python experiments/kiss_icp/run.py \
  --sequence tunneling4 --bag /data/Tunneling_tunnel4_alpha.bag \
  --checkpoint /path/to/best_model.pth --output outputs/tunneling4
```

The runner exports the scans, predicts PointNeXt priors, and writes `trajectory.tum`. The output directory must be new. Use `--count 20` for a short run or `--device cpu` without CUDA. `--binary` overrides the default build path. To reproduce an uncorrected baseline with the same native engine, pass `--baseline` in place of `--checkpoint`.

For an existing cache, replace `--bag` with `--cache /data/cache`. A cache contains `points.bin` and `frames.csv`. Run Python and the native executable in the same Linux/WSL environment.

| Sequence | ROS1 topic | Voxel (m) | Open weight |
|---|---|---:|---:|
| `tunneling4` | `/velodyne_points` | 0.5 | 0.5 |
| `offroad3` | `/ouster/points` | 1.0 | 0.2 |
| `oxford_cc03` | `/hesai/pandar` | 0.5 | 0.5 |

`config.json` holds the ICP parameters and sequence settings. Use `--config` to supply your own sequence settings. `up_world` is the calibrated gravity direction in the first LiDAR frame. Obtain scans separately from [GEODE](https://thisparticle.github.io/geode/) or [Oxford Spires](https://huggingface.co/datasets/ori-drs/oxford_spires_dataset).

Cache records contain float32 XYZ, four padding bytes and float64 epoch seconds in 24 little-endian bytes. Each frame-table row contains `frame,offset_bytes,kept_points,time_min,time_max`. Velodyne point time is header plus signed `time` seconds, Ouster is header plus `t` nanoseconds, and Hesai uses absolute `timestamp` seconds. For Livox CustomMsg, use native per-point offsets with the ROS scan header as the epoch anchor when the device counter is relative.

## Method

PointNeXt uses the point count and sampling convention recorded in the training checkpoint. In `cache` mode, the raw scan is filtered to finite XYZ at ranges in (0.5, 80] m, sampled without replacement to at most 4096 points with per-scan seed 42, then truncated or padded in order to the model's input count. Inference uses centering, unit-radius scaling, and batches of 16. `--num_point` and `--sampling` override metadata. Optional `--samples /data/samples.f32` accepts sampled raw float32 `[frames,num_point,3]` points and applies the checkpoint's normalization.

For `xi = Log(T_pred^-1 T_icp)`, the hook suppresses tunnel-axis translation by 0.5 or gravity-orthogonal translation by the configured Open weight. Class confidence must be at least 0.5. Tunnel axes come from the 12-bin direction head; angle is `(bin + 0.5) * 15 degrees`, with opposite directions equivalent. Other predictions pass through unchanged. Rotation suppression is zero; untrained auxiliary heads are unused.

Corrected poses feed the map, adaptive threshold, motion history and subsequent deskew. ICP correspondences, residuals and solver are unchanged. Changing batch boundaries or sequence order can change FPS draws and predictions.

## Check

```bash
python experiments/kiss_icp/test_run.py
```

The checks cover native point times, cache export, and CPU/CUDA FPS initialization.
