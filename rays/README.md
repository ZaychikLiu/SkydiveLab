# Does a pinhole camera preserve thin triangles at 8K?

A robot simulator can generate a plausible image while missing geometry. This experiment checks two queries per pixel on an extruded folded mesh. One finds the closest triangle. The second asks if anything lies before a fixed clipping plane. All camera tests use [TPU-RTX](https://github.com/ZaychikLiu/tpu-rtx/tree/9ad99c9b687be0d2171e123e55b4059b0b5d91bd) with isolated changes to the experimental OptiX-style adapter. The [robot control trials](../robot/CYCLES.md) use a different rendering path. These results do not measure path tracing, policy speed or closed-loop robot performance.

## What is checked

The [surface](folds.py) has alternating material stripes and a sinusoidal cross section. With the pinhole at z = 4, each image column has a fixed horizontal slope. The [FP64 reference](perspective.py) solves each candidate strip intersection analytically and rejects out-of-range y for each row before choosing the nearest surviving point. It uses the actual FP32 vertices. One ray can hit several ridges. A separate [exhaustive test](test_perspective.py) uses individual triangle intersections on a smaller mesh, checking depth, color, hit flags, clipped visibility and layer count at three angles. It also rejects forged results.

A pixel fails for an incorrect hit flag, an incorrect clipped hit flag, absolute depth error above 0.0002 or maximum albedo channel error above 0.0002. Counts overlap. We count their union once. A view passes if the number of errors is at most floor(pixels / 10000), output is finite, direction error stays below 0.000001 and coverage checks pass. We also compare the warmup and last render bitwise. Vertex normals are constant and unscored. Alternating materials cannot identify every triangle. The diagnostic repeats up to 16,384 failing intersections with the emitted FP32 directions. It does not replace the ideal reference.

Each stage uses one host, four TPU devices, Python 3.12, JAX 0.10.2 and NumPy 2.5.5. Timings are medians of three synchronized device executions after warmup. They include raster generation and diagnostic outputs. They exclude mesh construction, camera upload, compilation, readback and host scoring. A pair uses the same host. Separate jobs can use different hosts.

## 4K boundary tests

At 3840 × 2160 the mesh has 8,388,608 triangles. The per-view allowance is 829 pixels. Errors below are sums across six full images per camera. The first three slopes are left, right and steep. The next three are high, low and edge. We reused these views after examining the first results.

| Experiment | Camera origin | Near-plane origin |
|---|---:|---:|
| [Rebased intersection](pinpair.json) | 11 | 7 |
| [Projected edge test](edgepair.json) | 5 | 1 |
| [Projected edges, contiguous axes](tilepair.json) | 5 | 1 |

The reference kernel includes [a single winner for tied distances](tie_probe.py) and [local origin shifts](rebase.py). For the near-plane version, z = 1 is in front of the entire mesh. We start there, shorten the interval and add the skipped distance back. Geometry in the skipped region would invalidate this transformation. The base version took about 50 ms longer per frame with near-plane origins. On the first six-view comparison, [17 of 18 discrepancies](boundary.py) lay within 0.00018 of a triangle edge in unit cell coordinates. The projected test computes signed edges in the plane perpendicular to the z axis after eliminating the ray parameter. It keeps the original distance calculation. This variant is for rays with z direction bounded away from zero. It has no general watertightness guarantee.

Reading contiguous coordinate axes once per device and broadcasting them across the raster preserved the SHA-256 digest of all 12 output tensors. The two jobs used the same TPU v4 type on different workers. The camera-origin path saved 53.6–53.8 ms per view. The near-plane path saved 104.1–104.4 ms. With contiguous axes, the near-plane times ranged from 334.09 to 540.23 ms per frame. See [axis_tiles.py](axis_tiles.py). This change has only been timed at 4K.

## 8K scale tests

At 7680 × 4320 the grid doubles on both axes. There are 33,554,432 triangles and a budget of 3,317 errors per view. The original absolute determinant cutoff rejects intersections below a fixed magnitude independent of triangle size. The [host calculation](cutoff.py) predicts that 3,073 reference winners in column 1214 of high fail this cutoff, beginning at row 854. Their determinant magnitudes range from 6.78 to 8.56 billionths. The cutoff is ten billionths.

| 8K run | Origin | First view | Second view | Third view |
|---|---|---:|---:|---:|
| [Absolute cutoff](pin8k.json) | Camera | 3,225 | **7,294** | 72 |
| Absolute cutoff | Near | **5,988** | 8 | 17 |
| [Relative cutoff](rel8k.json) | Camera | 153 | **7,294** | 72 |
| Relative cutoff | Near | 2,915 | 8 | 17 |
| [Fresh angles, relative cutoff](test8k.json) | Camera | 9 | 9 | 370 |
| Fresh angles, relative cutoff | Near | 4 | 4 | 1 |

Columns are high, low and edge for the first two runs and south, north and rim for the last run. Bold values exceed the per-view limit. All jobs used TPU v4. The initial 8K job failed its gate. The relative job returned a successful process status because the near-plane candidate passed all three views. Its camera-origin control still failed on low.

[Relative rejection](relative.py) uses one millionth of the product of the two edge infinity norms, floored at 1e-30 for unit rays. On high the near-plane miss count dropped from 3,075 to 2, agreeing with the predicted reduction. The camera-origin miss count went from 3,078 to 6. With near-plane origins 2,915 pixels still disagreed on material, and only three remained discrepant when checking the same pixels against the emitted rays. Rounding the camera inputs is a separate problem. The near-plane candidate took 2.07, 1.72 and 1.66 seconds respectively. The fresh angles avoid the original cutoff problem and cannot establish the effect of threshold scaling on their own.

The projected-edge and relative-threshold experiments were separate. The results do not establish the performance of a combined kernel. The 8K scene consumed about 3,088 MiB of mesh acceleration data per device as reported by the builder. This excludes other allocations.

## Reproduction

Run from this directory on a single Linux TPU host with at least four devices. Use a new work directory for each variant. The preparation step checks the original kernel digest and makes a separate copy. No device work occurs during preparation. The scripts assume normal Python assertions are enabled. The upstream adapter is licensed under [Apache 2.0](LICENSE-TPU-RTX). The patch generators identify their modifications and require the pinned source.

```sh
python -m pip install 'jax[tpu]==0.10.2' numpy==2.5.5
git clone https://github.com/ZaychikLiu/tpu-rtx.git /tmp/rtx-source
git -C /tmp/rtx-source checkout --detach 9ad99c9b687be0d2171e123e55b4059b0b5d91bd
export JAX_PLATFORMS=tpu
python prepare.py /tmp/rtx-source /tmp/rtx-base --variant base
python pair_views.py /tmp/rtx-base/variant 4k-bvh
python pair_views.py /tmp/rtx-base/variant 8k-bvh
```

Use the same commands with new directories and variants edges or tiled for 4K. For 8K use relative, then repeat with the extra flag --fresh. Each command emits a JSON object per stage. The driver finishes both sides even if a quality gate fails and exits nonzero on failed near-plane quality. Check every stage status, including camera-origin failures. The saved arrays omit environment-specific stderr. The [record audit](score_views.py) checks versions, schedules, error bounds, reference coverage, device identity and timing consistency. It cannot authenticate logs from an untrusted producer.

```sh
python -m unittest -q
python score_views.py
python boundary.py pinpair.json pin8k.json
python cutoff.py
```
