# HKM26.1 D1 results: depth model benchmark on the D0 labels (2026-12-20)

Code: [`../../depth/`](../../depth/) (`bench.py`, `bench_metrics.py`, `da3metric.py`; README: how to run). Labels: D0 curated labels (tier 1 direct LiDAR always, tier 2 accumulated only on valid frames).
Raw results (per-frame sums): `~/media/hackeye-models/learned/depth/bench/results/`; every table of every recording and variant: `bench/report.md` there (regenerate with `bench.py report`).
Nothing is committed. 0019 is validation, 0021 test: **0021 is reported and was not used for any choice**. 0014 and 0018 are future training data, reported for information only.

## Decisions

| | Decision | Evidence (0019 unless stated) |
|---|---|---|
| **D2 teacher** | **DA3METRIC-LARGE at 504 px long side** (network input 504x280), Apache-2.0, 0.35 B parameters, 44 ms on this card | Best raw metric model in every band: AbsRel 0.104 / 0.119 / 0.153 / 0.217 / 0.287 (0-3 / 3-6 / 6-10 / 10-20 / 20-30 m), bias about 0 (median ln pred/gt -0.01 .. +0.02 in the 0-20 m bands), 9 % of the frames fail (frame delta1 < 0.5). The runner-up UniDepth-v2-S (CC BY-NC) has overall AbsRel 0.46 raw (0.116 for DA3METRIC) and fails 55 % of the frames. 504 px is as good as 924 px (0.116 vs 0.125 overall) at 2.8x less time. 0021 ranks the same (0.092 vs 0.260 overall). |
| **Student target form** | **Metric depth in canonical focal space** (output x f / canonical f, K known), **not** relative + plane anchor. Keep the plane anchor as an optional check or fallback, not as the scale source. | Scale is the larger part of the near-range error, structure the larger part of the far-range error (table below), so a model fine-tuned on metric labels removes the biggest near-range error directly. A relative model needs a per-frame scale: a frozen anchor fails 19-31 % of the frames on 0019 / 0021 (AbsRel 0.16-0.23), a per-frame plane anchor is good (0.083) but exists on only 79-91 % of the frames and anchoring the metric model this way is worse than its own scale (0.131 vs 0.116). The affine-inverse-depth form of ZipDepth cannot be anchored by one scale at all (0.265). |
| **Bar for D2** | See "The bar to beat" | |

## What was measured

- **Frames.** Every k-th frame of each recording (all labelled frames are candidates; tier 1 is scored everywhere, tier 2 only where the frame is valid): 0014 every 12th (1064 frames, 51 % valid), 0018 every 6th (954, 75 %), 0019 every 3rd (583, 95 %), 0021 every 3rd (1360, 60 %).
- **Input.** The D0 1280x720 JPEG (RGB), K = the frame's `k_rgb` (fx, fy, cx, cy at 1280x720), scaled to each model's input. Predictions are resized to the label size 640x360 (INTER_AREA when larger, bilinear when smaller). Labels and every prediction are planar z (the labels are z; DA2 metric, UniDepth and DA3 give z-depth; no range-to-z conversion was needed).
- **Pixels scored.** Labelled pixels with 0 < z < 30 m, bands 0-3 / 3-6 / 6-10 / 10-20 / 20-30 m by the label depth. A prediction hole counts as a 0.1 m prediction (an error, not a skip). Metric predictions are clipped to the Lab's [0.1, 200] m.
- **Metrics.** AbsRel, delta1 (max(p/g, g/p) < 1.25), signed bias (median of ln(pred/gt) from a 0.01-wide histogram; + = too far), MAE (m), pooled over frames per band and tier; 95 % CI of AbsRel from 1000 frame-level bootstrap resamples; scale-failure rate = share of frames (at least 200 labelled pixels) with frame delta1 < 0.5 (all bands, tiers 1 + 2). The "all" column pools all bands and is dominated by the near bands. Boundary F1 (named in the plan) was not part of this task and was not run.
- **Variants** (one set per model and input size):
  - `raw metric`: the metric output as the model gives it (DA2, DA3METRIC, UniDepth).
  - `oracle scale`: per frame the scale s minimising sum ((s p - g) / g)^2 over the frame's labelled pixels (an upper bound that knows the labels). For ZipDepth the scale is fitted on the inverse depth (no shift).
  - `oracle scale+shift`: per frame s, b minimising sum ((s p + b - g) / g)^2 (weights 1/g^2) in depth; ZipDepth in its authors' protocol: plain least squares on the disparity 1/g, then depth = 1/clip(s p + b, 1e-3). An upper bound.
  - Plane anchor (runtime, no LiDAR; this is what a phone without LiDAR but with an IMU has): the engine's `depthscale.anchors.plane_fit` / `PlaneAnchor` with
    the Lab's own pieces: class grid 240x135 from the Lab's segmentation path (default profile 960x544 input, `Yolo26m-sem-HackEye26.1-48-1280.pt`), `walking_region`, the depth map as the Lab stores it (120x68, INTER_AREA, metric clipped / relative floored), the lens from the frame's K scaled to the grid,
    `motionMinRowsBelowHorizon` 8 converted by the Lab's phone cell scale (12 rows), `distance` config of `collision.json`, **camera height prior = the Lab's no-LiDAR phone prior: heightRatioMobile 0.79 x user height 1.78 m = 1.406 m** (D0 measured 1.35 m with the LiDAR on 0014, so the prior is about 4 % high there).
    Horizon: `gravity` = the row where the frame's gravity vector (D0 `up_cam`) puts the horizon at the principal column (often above the image: the phone looks 7-24 degrees down), or `Lab` = the fixed 0.45 of the chest preset (`anchorHorizon fixed`).
    Scale modes: `per-frame` (s = H / fitted height of that frame), `one-shot/10 s` (PlaneAnchor as the Lab uses it: median of the first 6 valid fits, frozen; restarted every 10 s here to get many samples instead of one per recording), `track` (PlaneAnchor with the Lab's `planeTrack` gain; its constants were tuned on DA2, so it is only scored for DA2 and that row is **today's Lab pipeline**).
    A frame without a valid plane fit (no region, fewer than 150 cells, plane rejected) has no anchor and is left out of that variant; the coverage is given, and the oracle scale is also given on the same frames.
- **Models and inputs used.**
  - DA2-Metric-Outdoor-Small: `DepthModel` as the Lab (HF processor, short side 518 -> network input 924x518); metric output.
  - DA3-SMALL, DA3-BASE: `DepthModel` / `model.inference`, `process_res` 504 (the Lab and the DA3 default: network input 504x280) and 924 (short side 518: 924x518). Relative depth.
  - DA3METRIC-LARGE: new wrapper `da3metric.py`. The model is a plain `DepthAnything3Net` (DINOv2-L + DPT, no camera head) whose output is canonical depth; metres = depth x f / 300 with f = (fx + fy) / 2 **in pixels of the network input** (the package does this in `apply_metric_scaling`, `scale_factor` 300, inside the nested model only). Same two sizes. Sky is set to the 99th percentile depth by the package.
  - UniDepth-v2-S: default pixel bounds (internal 1036x588 for a 1280x720 frame), `K` = the frame's intrinsics passed to `infer`; also `noK` = the Lab's way (no camera, the model estimates its own).
  - ZipDepth: `zipdepth_base_npu.pth` (the NPU variant, convex upsampling without unfold), `--input-size` 384 (default, input 672x384) and 518 (rounded to a multiple of 32: 928x512). It predicts affine-invariant inverse depth.
- **Timing.** `bench.py time`: 80 frames of 0019, the model call alone with its own pre/post-processing (JPEG decode, resizing to 640x360 and the metrics excluded), nothing else of this tool on the GPU. The Lab container was up and idle, the card is shared with other jobs, so treat it as +-10 %. It is this desktop GPU, not the A14.

## ZipDepth licence

[fabiotosi92/ZipDepth](https://github.com/fabiotosi92/ZipDepth) (ECCV 2026, University of Bologna), commit `91f3fd2`: **MIT License** (Copyright (c) 2026 Fabio Tosi) for the code and the two checkpoints that live in the repository (`zipdepth_base.pth`, `zipdepth_base_npu.pth`), so research use is allowed and it was cloned to `~/models/zipdepth` (central models dir, README row added).
Caveat on the weights: the README says it was trained by distillation from Depth Anything V2 **Large** pseudo labels (that model is CC BY-NC 4.0) on 14.1 M images of 17 datasets including Cityscapes, ADE20K, Mapillary and SA-1B. Whether those non-commercial terms reach the weights is unsettled, so the checkpoint is treated as non-commercial here, like the Vistas models (noted in `THIRD_PARTY_LICENSES.md`, together with UniDepth's CC BY-NC 4.0 and the Apache-2.0 Depth Anything models).

## Results

### Where the error is: structure vs scale (0019, tier 1 + tier 2, AbsRel per band)

| DA3METRIC-LARGE @ 504 | 0-3 m | 3-6 m | 6-10 m | 10-20 m | 20-30 m | all |
|---|---|---|---|---|---|---|
| raw | 0.104 | 0.119 | 0.153 | 0.217 | 0.287 | 0.116 |
| after the per-frame oracle scale (scale removed, structure left) | 0.043 | 0.042 | 0.081 | 0.156 | 0.250 | 0.048 |
| after oracle scale + shift | 0.026 | 0.038 | 0.059 | 0.112 | 0.212 | 0.035 |

Near range (0-6 m): about 60 % of the raw error is scale (0.104 -> 0.043, 0.119 -> 0.042). Far range (10-30 m): scale removes only 13-28 % (0.217 -> 0.156, 0.287 -> 0.250), the rest is structure, which fine-tuning has to fix. The same on 0021: 0.092 raw, 0.061 scale, 0.051 scale+shift (0.088 / 0.060 at 0-3 m, 0.213 / 0.171 at 10-20 m).
After the oracle scale DA3METRIC (0.048), UniDepth-v2-S (0.049) and DA3-BASE (0.050) are the same: the three have the same structure quality, the difference between them is the scale they bring.

**Scale stability per frame** (sd of ln(oracle scale) over frames; a constant scale would miss by about this much): DA3METRIC 0.16 (0019) / 0.17 (0021), median ln scale -0.01 / -0.04 (the raw model is calibrated); DA3-SMALL/BASE 0.19-0.26 / 0.33-0.42 (arbitrary units that move from frame to frame); UniDepth 0.34 / 0.29 (median -0.25 / -0.18, too far); DA2 0.13 / 0.17 (median -0.92 / -0.96: 2.5x too far).

### Summary per recording: AbsRel over all bands / scale-failure rate (frames with frame delta1 < 0.5)

#### 0019 (validation): AbsRel over all bands, tier 1 + tier 2 / scale-failure rate (frame delta1 < 0.5)

| model @ input | raw metric | oracle scale | oracle scale+shift | plane per-frame (gravity horizon) | plane one-shot/10 s (gravity horizon) | plane per-frame (Lab horizon) | plane one-shot/10 s (Lab horizon) | plane track (Lab horizon) |
|---|---|---|---|---|---|---|---|---|
| DA2-Metric-Outdoor-S @ native (924x518) | 1.535 / 100 % | 0.087 / 1 % | 0.075 / 1 % | 0.192 / 26 % | 0.206 / 25 % | 0.282 / 47 % | 0.291 / 51 % | 0.212 / 46 % |
| DA3-SMALL @ 504 (504x280) | - | 0.077 / 1 % | 0.046 / 1 % | 0.095 / 2 % | 0.199 / 27 % | 0.096 / 2 % | 0.203 / 28 % | - |
| DA3-SMALL @ 924 (924x518) | - | 0.065 / 1 % | 0.042 / 1 % | 0.081 / 1 % | 0.225 / 31 % | 0.086 / 1 % | 0.231 / 31 % | - |
| DA3-BASE @ 504 (504x280) | - | 0.050 / 1 % | 0.038 / 1 % | 0.083 / 1 % | 0.158 / 19 % | 0.093 / 1 % | 0.165 / 20 % | - |
| DA3-BASE @ 924 (924x518) | - | 0.047 / 1 % | 0.037 / 1 % | 0.096 / 1 % | 0.191 / 26 % | 0.100 / 1 % | 0.194 / 27 % | - |
| DA3METRIC-LARGE @ 504 (504x280) | 0.116 / 9 % | 0.048 / 1 % | 0.035 / 1 % | 0.131 / 4 % | 0.146 / 10 % | 0.160 / 8 % | 0.170 / 17 % | - |
| DA3METRIC-LARGE @ 924 (924x518) | 0.125 / 12 % | 0.056 / 1 % | 0.038 / 1 % | 0.155 / 5 % | 0.157 / 10 % | 0.158 / 7 % | 0.157 / 11 % | - |
| UniDepth-v2-S @ K (1036x588) | 0.461 / 55 % | 0.049 / 2 % | 0.037 / 1 % | 0.095 / 1 % | 0.294 / 35 % | 0.088 / 1 % | 0.295 / 33 % | - |
| UniDepth-v2-S @ noK (1036x588) | 0.403 / 45 % | 0.050 / 2 % | 0.038 / 1 % | 0.102 / 2 % | 0.301 / 35 % | 0.094 / 1 % | 0.301 / 32 % | - |
| ZipDepth (NPU) @ 384 (672x384) | - | 0.265 / 3 % | 0.060 / 1 % | 0.518 / 67 % | 0.576 / 62 % | 0.454 / 50 % | 0.507 / 50 % | - |
| ZipDepth (NPU) @ 518 (928x512) | - | 0.264 / 3 % | 0.061 / 1 % | 0.478 / 52 % | 0.528 / 54 % | 0.486 / 54 % | 0.526 / 54 % | - |

#### 0021 (test): AbsRel over all bands, tier 1 + tier 2 / scale-failure rate (frame delta1 < 0.5)

| model @ input | raw metric | oracle scale | oracle scale+shift | plane per-frame (gravity horizon) | plane one-shot/10 s (gravity horizon) | plane per-frame (Lab horizon) | plane one-shot/10 s (Lab horizon) | plane track (Lab horizon) |
|---|---|---|---|---|---|---|---|---|
| DA2-Metric-Outdoor-S @ native (924x518) | 1.649 / 100 % | 0.095 / 8 % | 0.078 / 5 % | 0.312 / 64 % | 0.332 / 69 % | 0.346 / 79 % | 0.349 / 73 % | 0.131 / 8 % |
| DA3-SMALL @ 504 (504x280) | - | 0.069 / 6 % | 0.051 / 4 % | 0.083 / 0 % | 0.198 / 28 % | 0.087 / 0 % | 0.201 / 28 % | - |
| DA3-SMALL @ 924 (924x518) | - | 0.066 / 6 % | 0.051 / 4 % | 0.082 / 0 % | 0.213 / 30 % | 0.087 / 0 % | 0.215 / 30 % | - |
| DA3-BASE @ 504 (504x280) | - | 0.060 / 5 % | 0.049 / 4 % | 0.079 / 0 % | 0.173 / 21 % | 0.085 / 0 % | 0.177 / 21 % | - |
| DA3-BASE @ 924 (924x518) | - | 0.059 / 5 % | 0.048 / 4 % | 0.089 / 0 % | 0.191 / 23 % | 0.093 / 0 % | 0.192 / 24 % | - |
| DA3METRIC-LARGE @ 504 (504x280) | 0.092 / 3 % | 0.061 / 6 % | 0.051 / 4 % | 0.097 / 0 % | 0.106 / 1 % | 0.107 / 1 % | 0.114 / 2 % | - |
| DA3METRIC-LARGE @ 924 (924x518) | 0.100 / 4 % | 0.065 / 6 % | 0.052 / 4 % | 0.107 / 0 % | 0.115 / 1 % | 0.099 / 0 % | 0.107 / 1 % | - |
| UniDepth-v2-S @ K (1036x588) | 0.260 / 43 % | 0.068 / 7 % | 0.052 / 5 % | 0.103 / 0 % | 0.162 / 16 % | 0.105 / 0 % | 0.167 / 17 % | - |
| UniDepth-v2-S @ noK (1036x588) | 0.203 / 29 % | 0.071 / 8 % | 0.053 / 5 % | 0.105 / 0 % | 0.165 / 17 % | 0.107 / 0 % | 0.169 / 18 % | - |
| ZipDepth (NPU) @ 384 (672x384) | - | 0.152 / 3 % | 0.066 / 3 % | 0.335 / 37 % | 0.356 / 44 % | 0.275 / 20 % | 0.299 / 31 % | - |
| ZipDepth (NPU) @ 518 (928x512) | - | 0.142 / 5 % | 0.068 / 4 % | 0.272 / 24 % | 0.307 / 35 % | 0.277 / 27 % | 0.314 / 37 % | - |

#### 0014 (train (information)): AbsRel over all bands, tier 1 + tier 2 / scale-failure rate (frame delta1 < 0.5)

| model @ input | raw metric | oracle scale | oracle scale+shift | plane per-frame (gravity horizon) | plane one-shot/10 s (gravity horizon) | plane per-frame (Lab horizon) | plane one-shot/10 s (Lab horizon) | plane track (Lab horizon) |
|---|---|---|---|---|---|---|---|---|
| DA2-Metric-Outdoor-S @ native (924x518) | 1.353 / 100 % | 0.155 / 17 % | 0.125 / 11 % | 0.301 / 31 % | 0.311 / 32 % | 0.318 / 34 % | 0.320 / 34 % | 0.216 / 16 % |
| DA3-SMALL @ 504 (504x280) | - | 0.095 / 7 % | 0.074 / 4 % | 0.111 / 2 % | 0.183 / 18 % | 0.117 / 2 % | 0.189 / 19 % | - |
| DA3-SMALL @ 924 (924x518) | - | 0.097 / 7 % | 0.077 / 4 % | 0.104 / 1 % | 0.174 / 15 % | 0.106 / 1 % | 0.175 / 15 % | - |
| DA3-BASE @ 504 (504x280) | - | 0.093 / 7 % | 0.071 / 4 % | 0.100 / 1 % | 0.194 / 22 % | 0.102 / 1 % | 0.195 / 22 % | - |
| DA3-BASE @ 924 (924x518) | - | 0.095 / 7 % | 0.074 / 4 % | 0.099 / 1 % | 0.202 / 23 % | 0.100 / 1 % | 0.202 / 23 % | - |
| DA3METRIC-LARGE @ 504 (504x280) | 0.172 / 7 % | 0.097 / 8 % | 0.076 / 4 % | 0.095 / 1 % | 0.101 / 2 % | 0.098 / 1 % | 0.103 / 2 % | - |
| DA3METRIC-LARGE @ 924 (924x518) | 0.174 / 6 % | 0.100 / 9 % | 0.078 / 4 % | 0.099 / 1 % | 0.104 / 2 % | 0.101 / 2 % | 0.107 / 3 % | - |
| UniDepth-v2-S @ K (1036x588) | 0.235 / 37 % | 0.107 / 10 % | 0.078 / 5 % | 0.105 / 1 % | 0.144 / 9 % | 0.106 / 1 % | 0.145 / 9 % | - |
| UniDepth-v2-S @ noK (1036x588) | 0.234 / 36 % | 0.108 / 10 % | 0.078 / 5 % | 0.107 / 1 % | 0.157 / 12 % | 0.108 / 1 % | 0.158 / 12 % | - |
| ZipDepth (NPU) @ 384 (672x384) | - | 0.158 / 2 % | 0.109 / 2 % | 0.255 / 15 % | 0.295 / 23 % | 0.234 / 12 % | 0.277 / 20 % | - |
| ZipDepth (NPU) @ 518 (928x512) | - | 0.150 / 3 % | 0.118 / 2 % | 0.257 / 19 % | 0.300 / 26 % | 0.262 / 21 % | 0.305 / 27 % | - |

#### 0018 (train (information)): AbsRel over all bands, tier 1 + tier 2 / scale-failure rate (frame delta1 < 0.5)

| model @ input | raw metric | oracle scale | oracle scale+shift | plane per-frame (gravity horizon) | plane one-shot/10 s (gravity horizon) | plane per-frame (Lab horizon) | plane one-shot/10 s (Lab horizon) | plane track (Lab horizon) |
|---|---|---|---|---|---|---|---|---|
| DA2-Metric-Outdoor-S @ native (924x518) | 1.341 / 100 % | 0.102 / 8 % | 0.082 / 3 % | 0.244 / 27 % | 0.265 / 33 % | 0.277 / 38 % | 0.289 / 39 % | 0.151 / 7 % |
| DA3-SMALL @ 504 (504x280) | - | 0.065 / 3 % | 0.051 / 2 % | 0.111 / 2 % | 0.193 / 20 % | 0.120 / 3 % | 0.201 / 23 % | - |
| DA3-SMALL @ 924 (924x518) | - | 0.066 / 4 % | 0.054 / 2 % | 0.105 / 1 % | 0.193 / 20 % | 0.105 / 2 % | 0.191 / 20 % | - |
| DA3-BASE @ 504 (504x280) | - | 0.065 / 3 % | 0.050 / 2 % | 0.126 / 3 % | 0.221 / 27 % | 0.133 / 4 % | 0.226 / 28 % | - |
| DA3-BASE @ 924 (924x518) | - | 0.064 / 3 % | 0.048 / 2 % | 0.124 / 2 % | 0.246 / 31 % | 0.125 / 3 % | 0.246 / 32 % | - |
| DA3METRIC-LARGE @ 504 (504x280) | 0.124 / 4 % | 0.068 / 3 % | 0.054 / 2 % | 0.109 / 1 % | 0.120 / 3 % | 0.107 / 1 % | 0.119 / 3 % | - |
| DA3METRIC-LARGE @ 924 (924x518) | 0.117 / 3 % | 0.070 / 4 % | 0.055 / 2 % | 0.111 / 1 % | 0.120 / 2 % | 0.103 / 1 % | 0.111 / 2 % | - |
| UniDepth-v2-S @ K (1036x588) | 0.206 / 33 % | 0.074 / 5 % | 0.054 / 2 % | 0.117 / 1 % | 0.154 / 12 % | 0.115 / 1 % | 0.153 / 12 % | - |
| UniDepth-v2-S @ noK (1036x588) | 0.171 / 23 % | 0.075 / 5 % | 0.055 / 2 % | 0.117 / 1 % | 0.153 / 12 % | 0.115 / 2 % | 0.152 / 13 % | - |
| ZipDepth (NPU) @ 384 (672x384) | - | 0.137 / 1 % | 0.081 / 1 % | 0.271 / 25 % | 0.326 / 32 % | 0.234 / 15 % | 0.291 / 26 % | - |
| ZipDepth (NPU) @ 518 (928x512) | - | 0.132 / 3 % | 0.088 / 2 % | 0.229 / 17 % | 0.285 / 27 % | 0.229 / 16 % | 0.284 / 27 % | - |

Reading: the raw metric models (DA2: every frame fails, UniDepth 33-55 % of the frames, DA3METRIC 3-9 %) differ almost only by scale; oracle scale puts every model except ZipDepth at 0.05-0.10 overall (0.15 on 0014). For the relative models the per-frame plane anchor keeps the failures at 0-4 % (on the frames that have a plane), a frozen anchor (one-shot) lets 15-32 % of the frames fail (DA3-SMALL/BASE, all four recordings), because their scale moves by 20-40 % between frames. DA3METRIC with a frozen anchor fails only 1-10 %: its own scale is stable.

### Plane anchor: scale error and coverage

The plane scale is s = H / (fitted camera height in model units); "median / sd" are of ln(plane scale / oracle scale) over the frames that have an anchor (coverage in brackets). A median of +0.04 .. +0.13 is the camera height prior (1.406 m; D0 measured 1.35 m with the LiDAR on 0014) plus the plane fit; the sd is what limits the AbsRel.

#### 0019: scale of the frames. Median and sd of ln(oracle scale) per frame (sd = how much one constant scale would miss); plane anchor: median and sd of ln(plane scale / oracle scale), frames with an anchor

| model @ input | oracle median | oracle sd | plane per-frame (gravity horizon) median / sd (cover) | plane one-shot/10 s (gravity horizon) median / sd (cover) | plane per-frame (Lab horizon) median / sd (cover) | plane one-shot/10 s (Lab horizon) median / sd (cover) | plane track (Lab horizon) median / sd (cover) |
|---|---|---|---|---|---|---|---|
| DA2-Metric-Outdoor-S @ native | -0.92 | 0.13 | +0.10 / 0.19 (37 %) | +0.06 / 0.21 (77 %) | +0.21 / 0.15 (90 %) | +0.22 / 0.14 (99 %) | -0.21 / 0.15 (100 %) |
| DA3-SMALL @ 504 | +1.34 | 0.22 | -0.05 / 0.09 (79 %) | -0.01 / 0.24 (97 %) | -0.05 / 0.09 (77 %) | -0.00 / 0.24 (97 %) | +4.73 / 0.41 (100 %) |
| DA3-SMALL @ 924 | +1.44 | 0.26 | -0.01 / 0.08 (84 %) | +0.02 / 0.27 (98 %) | -0.00 / 0.09 (82 %) | +0.04 / 0.27 (98 %) | +5.09 / 0.54 (100 %) |
| DA3-BASE @ 504 | +1.19 | 0.19 | +0.04 / 0.08 (89 %) | +0.05 / 0.19 (99 %) | +0.06 / 0.08 (90 %) | +0.06 / 0.20 (99 %) | +4.57 / 0.34 (100 %) |
| DA3-BASE @ 924 | +1.28 | 0.22 | +0.06 / 0.09 (90 %) | +0.06 / 0.23 (99 %) | +0.07 / 0.09 (90 %) | +0.06 / 0.23 (99 %) | +4.81 / 0.39 (100 %) |
| DA3METRIC-LARGE @ 504 | -0.01 | 0.16 | +0.11 / 0.08 (91 %) | +0.11 / 0.14 (99 %) | +0.13 / 0.09 (91 %) | +0.13 / 0.14 (99 %) | +1.77 / 0.22 (100 %) |
| DA3METRIC-LARGE @ 924 | -0.04 | 0.15 | +0.13 / 0.10 (91 %) | +0.12 / 0.13 (99 %) | +0.13 / 0.10 (91 %) | +0.12 / 0.14 (99 %) | +1.65 / 0.20 (100 %) |
| UniDepth-v2-S @ K | -0.25 | 0.34 | +0.07 / 0.09 (90 %) | +0.04 / 0.35 (99 %) | +0.06 / 0.09 (89 %) | +0.04 / 0.35 (99 %) | +0.92 / 0.52 (100 %) |
| UniDepth-v2-S @ noK | -0.19 | 0.34 | +0.08 / 0.09 (90 %) | +0.06 / 0.35 (99 %) | +0.07 / 0.09 (89 %) | +0.06 / 0.35 (99 %) | +1.10 / 0.50 (100 %) |
| ZipDepth (NPU) @ 384 | -2.01 | 0.34 | +0.49 / 0.28 (90 %) | +0.51 / 0.34 (99 %) | +0.45 / 0.28 (91 %) | +0.46 / 0.34 (99 %) | -2.04 / 0.36 (100 %) |
| ZipDepth (NPU) @ 518 | -2.06 | 0.36 | +0.52 / 0.31 (90 %) | +0.53 / 0.36 (99 %) | +0.52 / 0.31 (90 %) | +0.53 / 0.37 (99 %) | -1.90 / 0.42 (100 %) |

#### 0021: scale of the frames. Median and sd of ln(oracle scale) per frame (sd = how much one constant scale would miss); plane anchor: median and sd of ln(plane scale / oracle scale), frames with an anchor

| model @ input | oracle median | oracle sd | plane per-frame (gravity horizon) median / sd (cover) | plane one-shot/10 s (gravity horizon) median / sd (cover) | plane per-frame (Lab horizon) median / sd (cover) | plane one-shot/10 s (Lab horizon) median / sd (cover) | plane track (Lab horizon) median / sd (cover) |
|---|---|---|---|---|---|---|---|
| DA2-Metric-Outdoor-S @ native | -0.96 | 0.17 | +0.27 / 0.14 (62 %) | +0.28 / 0.14 (90 %) | +0.29 / 0.13 (91 %) | +0.29 / 0.15 (96 %) | -0.02 / 0.17 (100 %) |
| DA3-SMALL @ 504 | +1.46 | 0.39 | +0.02 / 0.14 (91 %) | +0.02 / 0.26 (97 %) | +0.02 / 0.14 (91 %) | +0.03 / 0.26 (97 %) | +5.20 / 0.39 (100 %) |
| DA3-SMALL @ 924 | +1.55 | 0.42 | +0.04 / 0.14 (90 %) | +0.05 / 0.27 (95 %) | +0.05 / 0.14 (90 %) | +0.06 / 0.27 (95 %) | +5.56 / 0.40 (100 %) |
| DA3-BASE @ 504 | +1.30 | 0.33 | +0.04 / 0.12 (90 %) | +0.06 / 0.22 (95 %) | +0.06 / 0.12 (91 %) | +0.07 / 0.22 (95 %) | +4.88 / 0.39 (100 %) |
| DA3-BASE @ 924 | +1.38 | 0.35 | +0.06 / 0.14 (91 %) | +0.08 / 0.23 (96 %) | +0.06 / 0.14 (91 %) | +0.09 / 0.22 (96 %) | +5.16 / 0.41 (100 %) |
| DA3METRIC-LARGE @ 504 | -0.04 | 0.17 | +0.07 / 0.15 (90 %) | +0.08 / 0.16 (94 %) | +0.09 / 0.15 (90 %) | +0.09 / 0.16 (94 %) | +1.58 / 0.21 (100 %) |
| DA3METRIC-LARGE @ 924 | -0.06 | 0.18 | +0.09 / 0.16 (90 %) | +0.10 / 0.16 (94 %) | +0.08 / 0.16 (90 %) | +0.09 / 0.16 (94 %) | +1.55 / 0.23 (100 %) |
| UniDepth-v2-S @ K | -0.18 | 0.29 | +0.08 / 0.22 (92 %) | +0.08 / 0.25 (97 %) | +0.08 / 0.22 (91 %) | +0.08 / 0.25 (97 %) | +1.17 / 0.57 (100 %) |
| UniDepth-v2-S @ noK | -0.10 | 0.30 | +0.08 / 0.24 (91 %) | +0.09 / 0.26 (97 %) | +0.08 / 0.24 (91 %) | +0.08 / 0.27 (97 %) | +1.38 / 0.52 (100 %) |
| ZipDepth (NPU) @ 384 | -1.80 | 0.44 | +0.31 / 0.23 (90 %) | +0.32 / 0.27 (94 %) | +0.26 / 0.23 (90 %) | +0.27 / 0.27 (94 %) | -2.10 / 0.38 (100 %) |
| ZipDepth (NPU) @ 518 | -1.77 | 0.46 | +0.25 / 0.26 (89 %) | +0.27 / 0.31 (94 %) | +0.25 / 0.27 (89 %) | +0.27 / 0.31 (94 %) | -2.07 / 0.43 (100 %) |

The plane anchor against the oracle scale on the same frames (a plane variant only exists where a plane was fitted; the oracle scale is shown on exactly those frames so that the comparison is fair):

#### 0019: plane anchor against the oracle scale on the SAME frames (frames with a valid plane fit only), AbsRel over all bands, tier 1 + tier 2

| model @ input | variant | frames | plane | oracle scale | oracle scale+shift |
|---|---|---|---|---|---|
| DA2-Metric-Outdoor-S @ native | plane per-frame (gravity horizon) | 214 / 583 | 0.192 | 0.081 | 0.070 |
| DA2-Metric-Outdoor-S @ native | plane one-shot/10 s (gravity horizon) | 450 / 583 | 0.206 | 0.087 | 0.074 |
| DA2-Metric-Outdoor-S @ native | plane track (Lab horizon) | 581 / 583 | 0.212 | 0.087 | 0.075 |
| DA3-SMALL @ 504 | plane per-frame (gravity horizon) | 458 / 583 | 0.095 | 0.072 | 0.046 |
| DA3-SMALL @ 504 | plane one-shot/10 s (gravity horizon) | 568 / 583 | 0.199 | 0.077 | 0.046 |
| DA3-SMALL @ 924 | plane per-frame (gravity horizon) | 487 / 583 | 0.081 | 0.061 | 0.041 |
| DA3-SMALL @ 924 | plane one-shot/10 s (gravity horizon) | 571 / 583 | 0.225 | 0.065 | 0.042 |
| DA3-BASE @ 504 | plane per-frame (gravity horizon) | 521 / 583 | 0.083 | 0.048 | 0.037 |
| DA3-BASE @ 504 | plane one-shot/10 s (gravity horizon) | 576 / 583 | 0.158 | 0.050 | 0.038 |
| DA3-BASE @ 924 | plane per-frame (gravity horizon) | 526 / 583 | 0.096 | 0.046 | 0.036 |
| DA3-BASE @ 924 | plane one-shot/10 s (gravity horizon) | 576 / 583 | 0.191 | 0.047 | 0.037 |
| DA3METRIC-LARGE @ 504 | plane per-frame (gravity horizon) | 529 / 583 | 0.131 | 0.048 | 0.035 |
| DA3METRIC-LARGE @ 504 | plane one-shot/10 s (gravity horizon) | 576 / 583 | 0.146 | 0.048 | 0.035 |
| DA3METRIC-LARGE @ 924 | plane per-frame (gravity horizon) | 528 / 583 | 0.155 | 0.056 | 0.038 |
| DA3METRIC-LARGE @ 924 | plane one-shot/10 s (gravity horizon) | 576 / 583 | 0.157 | 0.056 | 0.038 |
| UniDepth-v2-S @ K | plane per-frame (gravity horizon) | 527 / 583 | 0.095 | 0.047 | 0.036 |
| UniDepth-v2-S @ K | plane one-shot/10 s (gravity horizon) | 576 / 583 | 0.294 | 0.049 | 0.037 |
| UniDepth-v2-S @ noK | plane per-frame (gravity horizon) | 527 / 583 | 0.102 | 0.049 | 0.037 |
| UniDepth-v2-S @ noK | plane one-shot/10 s (gravity horizon) | 576 / 583 | 0.301 | 0.051 | 0.038 |
| ZipDepth (NPU) @ 384 | plane per-frame (gravity horizon) | 526 / 583 | 0.518 | 0.247 | 0.057 |
| ZipDepth (NPU) @ 384 | plane one-shot/10 s (gravity horizon) | 576 / 583 | 0.576 | 0.264 | 0.060 |
| ZipDepth (NPU) @ 518 | plane per-frame (gravity horizon) | 523 / 583 | 0.478 | 0.253 | 0.057 |
| ZipDepth (NPU) @ 518 | plane one-shot/10 s (gravity horizon) | 576 / 583 | 0.528 | 0.263 | 0.061 |


#### 0021: plane anchor against the oracle scale on the SAME frames (frames with a valid plane fit only), AbsRel over all bands, tier 1 + tier 2

| model @ input | variant | frames | plane | oracle scale | oracle scale+shift |
|---|---|---|---|---|---|
| DA2-Metric-Outdoor-S @ native | plane per-frame (gravity horizon) | 839 / 1360 | 0.312 | 0.090 | 0.071 |
| DA2-Metric-Outdoor-S @ native | plane one-shot/10 s (gravity horizon) | 1223 / 1360 | 0.332 | 0.089 | 0.073 |
| DA2-Metric-Outdoor-S @ native | plane track (Lab horizon) | 1358 / 1360 | 0.131 | 0.095 | 0.078 |
| DA3-SMALL @ 504 | plane per-frame (gravity horizon) | 1238 / 1360 | 0.083 | 0.063 | 0.047 |
| DA3-SMALL @ 504 | plane one-shot/10 s (gravity horizon) | 1314 / 1360 | 0.198 | 0.065 | 0.048 |
| DA3-SMALL @ 924 | plane per-frame (gravity horizon) | 1225 / 1360 | 0.082 | 0.056 | 0.044 |
| DA3-SMALL @ 924 | plane one-shot/10 s (gravity horizon) | 1292 / 1360 | 0.213 | 0.057 | 0.044 |
| DA3-BASE @ 504 | plane per-frame (gravity horizon) | 1230 / 1360 | 0.079 | 0.052 | 0.042 |
| DA3-BASE @ 504 | plane one-shot/10 s (gravity horizon) | 1297 / 1360 | 0.173 | 0.053 | 0.043 |
| DA3-BASE @ 924 | plane per-frame (gravity horizon) | 1237 / 1360 | 0.089 | 0.052 | 0.043 |
| DA3-BASE @ 924 | plane one-shot/10 s (gravity horizon) | 1302 / 1360 | 0.191 | 0.053 | 0.044 |
| DA3METRIC-LARGE @ 504 | plane per-frame (gravity horizon) | 1222 / 1360 | 0.097 | 0.052 | 0.043 |
| DA3METRIC-LARGE @ 504 | plane one-shot/10 s (gravity horizon) | 1284 / 1360 | 0.106 | 0.052 | 0.043 |
| DA3METRIC-LARGE @ 924 | plane per-frame (gravity horizon) | 1222 / 1360 | 0.107 | 0.054 | 0.044 |
| DA3METRIC-LARGE @ 924 | plane one-shot/10 s (gravity horizon) | 1284 / 1360 | 0.115 | 0.055 | 0.044 |
| UniDepth-v2-S @ K | plane per-frame (gravity horizon) | 1245 / 1360 | 0.103 | 0.063 | 0.048 |
| UniDepth-v2-S @ K | plane one-shot/10 s (gravity horizon) | 1318 / 1360 | 0.162 | 0.065 | 0.050 |
| UniDepth-v2-S @ noK | plane per-frame (gravity horizon) | 1239 / 1360 | 0.105 | 0.064 | 0.048 |
| UniDepth-v2-S @ noK | plane one-shot/10 s (gravity horizon) | 1313 / 1360 | 0.165 | 0.067 | 0.051 |
| ZipDepth (NPU) @ 384 | plane per-frame (gravity horizon) | 1222 / 1360 | 0.335 | 0.141 | 0.059 |
| ZipDepth (NPU) @ 384 | plane one-shot/10 s (gravity horizon) | 1285 / 1360 | 0.356 | 0.144 | 0.059 |
| ZipDepth (NPU) @ 518 | plane per-frame (gravity horizon) | 1215 / 1360 | 0.272 | 0.126 | 0.059 |
| ZipDepth (NPU) @ 518 | plane one-shot/10 s (gravity horizon) | 1283 / 1360 | 0.307 | 0.133 | 0.060 |


Sanity check of the gravity: the pitch of the fitted ground plane minus the pitch of the frame's gravity vector (degrees). DA3 / UniDepth / DA3METRIC agree with the IMU within 0.1-4 degrees (sd 0.6-2.5); DA2 and ZipDepth are 2-5 degrees off.

#### Fitted plane pitch minus the gravity pitch (degrees; median / sd over frames with a valid fit), and the camera pitch below the horizon

| model @ input | 0019: gravity horizon / Lab horizon | 0021: gravity horizon / Lab horizon | 0014: gravity horizon / Lab horizon | 0018: gravity horizon / Lab horizon |
|---|---|---|---|---|
| DA2-Metric-Outdoor-S @ native | -0.9 / 5.3 / -4.5 / 3.4 (pitch 24) | -4.5 / 2.1 / -5.5 / 1.7 (pitch 21) | -0.7 / 2.4 / -0.8 / 2.7 (pitch 7) | -1.8 / 1.8 / -2.7 / 2.0 (pitch 14) |
| DA3-SMALL @ 504 | +4.4 / 2.4 / +4.3 / 2.5 (pitch 24) | +1.5 / 2.0 / +1.2 / 2.1 (pitch 21) | -0.3 / 1.0 / -0.6 / 1.1 (pitch 7) | +0.4 / 1.1 / +0.1 / 1.2 (pitch 14) |
| DA3-SMALL @ 924 | +3.3 / 2.1 / +3.2 / 2.5 (pitch 24) | +0.8 / 1.4 / +0.7 / 1.5 (pitch 21) | +0.1 / 0.9 / +0.1 / 0.9 (pitch 7) | +0.5 / 0.9 / +0.6 / 1.0 (pitch 14) |
| DA3-BASE @ 504 | +1.9 / 1.6 / +1.2 / 1.6 (pitch 24) | +0.8 / 1.2 / +0.4 / 1.1 (pitch 21) | -0.4 / 0.7 / -0.5 / 0.7 (pitch 7) | -0.1 / 0.8 / -0.3 / 0.9 (pitch 14) |
| DA3-BASE @ 924 | +1.3 / 2.0 / +1.1 / 2.1 (pitch 24) | +0.4 / 1.0 / +0.3 / 1.0 (pitch 21) | -0.3 / 0.6 / -0.3 / 0.6 (pitch 7) | -0.0 / 0.7 / +0.0 / 0.8 (pitch 14) |
| DA3METRIC-LARGE @ 504 | +0.3 / 1.7 / -0.7 / 2.0 (pitch 24) | +0.3 / 0.9 / -0.1 / 1.3 (pitch 21) | +0.5 / 1.2 / +0.7 / 1.4 (pitch 7) | +0.6 / 1.1 / +0.9 / 1.4 (pitch 14) |
| DA3METRIC-LARGE @ 924 | -0.0 / 2.0 / -0.0 / 2.4 (pitch 24) | +0.1 / 0.9 / +0.5 / 1.2 (pitch 21) | +1.1 / 1.2 / +1.4 / 1.3 (pitch 7) | +0.6 / 1.2 / +1.3 / 1.5 (pitch 14) |
| UniDepth-v2-S @ K | +1.2 / 1.4 / +1.7 / 1.6 (pitch 24) | +0.2 / 1.4 / +0.1 / 1.5 (pitch 21) | -0.2 / 0.8 / -0.2 / 0.8 (pitch 7) | +0.2 / 0.7 / +0.4 / 0.8 (pitch 14) |
| UniDepth-v2-S @ noK | +1.0 / 1.5 / +1.6 / 1.8 (pitch 24) | +0.2 / 1.3 / +0.0 / 1.4 (pitch 21) | -0.2 / 0.8 / -0.2 / 0.9 (pitch 7) | +0.3 / 0.7 / +0.4 / 0.8 (pitch 14) |
| ZipDepth (NPU) @ 384 | -3.8 / 2.6 / -1.9 / 2.8 (pitch 24) | -3.1 / 1.5 / -1.4 / 1.6 (pitch 21) | -0.6 / 1.8 / -0.4 / 1.5 (pitch 7) | -1.7 / 1.8 / -0.6 / 1.6 (pitch 14) |
| ZipDepth (NPU) @ 518 | -3.1 / 2.5 / -3.2 / 3.1 (pitch 24) | -2.2 / 1.5 / -2.0 / 1.9 (pitch 21) | -0.8 / 1.7 / -0.8 / 1.9 (pitch 7) | -1.0 / 2.3 / -0.8 / 2.6 (pitch 14) |

#### GPU time per frame (this card, the model call alone incl. its own pre/post-processing, 80 frames)

| model variant | input | median ms | p90 ms | peak VRAM GiB |
|---|---|---|---|---|
| DA2-Metric-Outdoor-S @ native | 924x518 | 55.0 | 55.9 | 0.40 |
| DA3-SMALL @ 504 | 504x280 | 18.3 | 22.2 | 0.29 |
| DA3-SMALL @ 924 | 924x518 | 40.4 | 44.5 | 0.51 |
| DA3-BASE @ 504 | 504x280 | 29.3 | 33.7 | 0.85 |
| DA3-BASE @ 924 | 924x518 | 82.0 | 84.2 | 1.23 |
| DA3METRIC-LARGE @ 504 | 504x280 | 43.6 | 45.2 | 2.05 |
| DA3METRIC-LARGE @ 924 | 924x518 | 121.2 | 123.5 | 2.55 |
| UniDepth-v2-S @ K | 1036x588 | 37.6 | 38.5 | 1.39 |
| UniDepth-v2-S @ noK | 1036x588 | 36.8 | 37.7 | 1.39 |
| ZipDepth (NPU) @ 384 | 672x384 | 5.8 | 6.1 | 0.32 |
| ZipDepth (NPU) @ 518 | 928x512 | 7.7 | 8.2 | 0.32 |

## Tables (0019 and 0021 selected rows, all tiers and bands; all variants and recordings are in `bench/report.md`)

Rows are `model @ network input size`. "plane per-frame / one-shot" use the gravity horizon; the Lab-horizon rows are in `report.md` (for DA3 / DA3METRIC / UniDepth they differ by 0.005-0.03 AbsRel, the gravity horizon slightly better; for DA2 and ZipDepth the choice moves the result by 0.05-0.1 either way, and the plane fit itself is unreliable there). "% of frames" = coverage of a plane variant.

#### 0019 (validation), pixels per band

tier 1 0-3 m: 63,272,716, 3-6 m: 37,953,508, 6-10 m: 2,802,032, 10-20 m: 0, 20-30 m: 0; tier 2 0-3 m: 848,838, 3-6 m: 2,961,207, 6-10 m: 6,718,984, 10-20 m: 2,436,226, 20-30 m: 159,418

#### 0019 AbsRel [95 % CI], tier 1 + tier 2

| model @ input | variant | 0-3 m | 3-6 m | 6-10 m | 10-20 m | 20-30 m | all |
|---|---|---|---|---|---|---|---|
| DA2-Metric-Outdoor-S @ native (924x518) | raw metric | 1.643 [1.615, 1.667] | 1.515 [1.487, 1.541] | 1.116 [1.089, 1.142] | 0.744 [0.719, 0.772] | 0.333 [0.297, 0.370] | 1.535 |
| DA2-Metric-Outdoor-S @ native (924x518) | plane track (Lab horizon) | 0.185 [0.179, 0.192] | 0.213 [0.205, 0.221] | 0.324 [0.315, 0.334] | 0.451 [0.441, 0.463] | 0.605 [0.587, 0.623] | 0.212 |
| DA2-Metric-Outdoor-S @ native (924x518) | oracle scale | 0.072 [0.069, 0.075] | 0.079 [0.075, 0.083] | 0.168 [0.160, 0.176] | 0.296 [0.286, 0.308] | 0.471 [0.452, 0.493] | 0.087 |
| DA3-SMALL @ 504 (504x280) | oracle scale+shift | 0.038 [0.035, 0.040] | 0.044 [0.041, 0.047] | 0.076 [0.071, 0.083] | 0.162 [0.152, 0.173] | 0.288 [0.264, 0.315] | 0.046 |
| DA3-SMALL @ 504 (504x280) | plane per-frame (gravity horizon) (79 % of frames) | 0.055 [0.050, 0.062] | 0.111 [0.104, 0.117] | 0.199 [0.187, 0.210] | 0.303 [0.285, 0.320] | 0.408 [0.375, 0.438] | 0.095 |
| DA3-BASE @ 504 (504x280) | oracle scale | 0.041 [0.038, 0.045] | 0.045 [0.042, 0.049] | 0.096 [0.089, 0.103] | 0.167 [0.154, 0.179] | 0.251 [0.225, 0.280] | 0.050 |
| DA3-BASE @ 504 (504x280) | oracle scale+shift | 0.030 [0.028, 0.033] | 0.039 [0.036, 0.042] | 0.063 [0.058, 0.069] | 0.118 [0.108, 0.128] | 0.205 [0.183, 0.229] | 0.038 |
| DA3-BASE @ 504 (504x280) | plane per-frame (gravity horizon) (89 % of frames) | 0.071 [0.066, 0.076] | 0.083 [0.077, 0.088] | 0.127 [0.118, 0.136] | 0.199 [0.183, 0.215] | 0.273 [0.242, 0.304] | 0.083 |
| DA3-BASE @ 504 (504x280) | plane one-shot/10 s (gravity horizon) (99 % of frames) | 0.172 [0.153, 0.194] | 0.134 [0.125, 0.141] | 0.152 [0.142, 0.162] | 0.213 [0.198, 0.231] | 0.293 [0.262, 0.325] | 0.158 |
| DA3-BASE @ 924 (924x518) | oracle scale+shift | 0.028 [0.026, 0.031] | 0.039 [0.036, 0.042] | 0.060 [0.055, 0.066] | 0.116 [0.106, 0.126] | 0.197 [0.176, 0.221] | 0.037 |
| DA3METRIC-LARGE @ 504 (504x280) | raw metric | 0.104 [0.096, 0.112] | 0.119 [0.111, 0.127] | 0.153 [0.142, 0.163] | 0.217 [0.200, 0.232] | 0.287 [0.258, 0.317] | 0.116 |
| DA3METRIC-LARGE @ 504 (504x280) | oracle scale | 0.043 [0.039, 0.047] | 0.042 [0.038, 0.047] | 0.081 [0.075, 0.089] | 0.156 [0.143, 0.169] | 0.250 [0.225, 0.279] | 0.048 |
| DA3METRIC-LARGE @ 504 (504x280) | oracle scale+shift | 0.026 [0.024, 0.029] | 0.038 [0.035, 0.042] | 0.059 [0.054, 0.065] | 0.112 [0.102, 0.123] | 0.212 [0.192, 0.237] | 0.035 |
| DA3METRIC-LARGE @ 504 (504x280) | plane per-frame (gravity horizon) (91 % of frames) | 0.115 [0.109, 0.121] | 0.139 [0.130, 0.147] | 0.172 [0.160, 0.183] | 0.243 [0.223, 0.262] | 0.305 [0.271, 0.339] | 0.131 |
| DA3METRIC-LARGE @ 924 (924x518) | raw metric | 0.106 [0.096, 0.115] | 0.135 [0.124, 0.144] | 0.180 [0.168, 0.192] | 0.263 [0.242, 0.282] | 0.321 [0.289, 0.359] | 0.125 |
| UniDepth-v2-S @ K (1036x588) | raw metric | 0.522 [0.437, 0.631] | 0.398 [0.362, 0.436] | 0.365 [0.341, 0.390] | 0.320 [0.296, 0.346] | 0.369 [0.326, 0.416] | 0.461 |
| UniDepth-v2-S @ noK (1036x588) | raw metric | 0.457 [0.378, 0.559] | 0.344 [0.310, 0.378] | 0.319 [0.297, 0.344] | 0.294 [0.272, 0.319] | 0.362 [0.320, 0.409] | 0.403 |
| UniDepth-v2-S @ K (1036x588) | oracle scale | 0.041 [0.037, 0.046] | 0.045 [0.042, 0.050] | 0.085 [0.079, 0.092] | 0.156 [0.144, 0.168] | 0.253 [0.225, 0.282] | 0.049 |
| UniDepth-v2-S @ K (1036x588) | oracle scale+shift | 0.027 [0.024, 0.030] | 0.040 [0.037, 0.044] | 0.060 [0.055, 0.065] | 0.111 [0.102, 0.121] | 0.212 [0.189, 0.239] | 0.037 |
| ZipDepth (NPU) @ 384 (672x384) | oracle scale | 0.104 [0.084, 0.128] | 0.298 [0.275, 0.324] | 0.766 [0.713, 0.824] | 1.803 [1.632, 1.985] | 2.938 [2.565, 3.323] | 0.265 |
| ZipDepth (NPU) @ 384 (672x384) | oracle scale+shift | 0.049 [0.046, 0.052] | 0.064 [0.061, 0.067] | 0.087 [0.081, 0.094] | 0.183 [0.152, 0.237] | 0.349 [0.261, 0.469] | 0.060 |
| ZipDepth (NPU) @ 518 (928x512) | oracle scale+shift | 0.050 [0.047, 0.054] | 0.065 [0.062, 0.069] | 0.089 [0.083, 0.096] | 0.150 [0.108, 0.206] | 0.307 [0.201, 0.448] | 0.061 |

#### 0019 AbsRel [95 % CI], tier 1 only

| model @ input | variant | 0-3 m | 3-6 m | 6-10 m | 10-20 m | 20-30 m | all |
|---|---|---|---|---|---|---|---|
| DA2-Metric-Outdoor-S @ native (924x518) | raw metric | 1.638 [1.613, 1.663] | 1.522 [1.495, 1.550] | 1.168 [1.142, 1.191] | - | - | 1.583 |
| DA2-Metric-Outdoor-S @ native (924x518) | plane track (Lab horizon) | 0.181 [0.174, 0.188] | 0.208 [0.200, 0.217] | 0.312 [0.302, 0.322] | - | - | 0.194 |
| DA2-Metric-Outdoor-S @ native (924x518) | oracle scale | 0.068 [0.065, 0.070] | 0.072 [0.069, 0.075] | 0.133 [0.126, 0.140] | - | - | 0.071 |
| DA3-SMALL @ 504 (504x280) | oracle scale+shift | 0.034 [0.032, 0.036] | 0.039 [0.037, 0.041] | 0.050 [0.046, 0.054] | - | - | 0.036 |
| DA3-SMALL @ 504 (504x280) | plane per-frame (gravity horizon) (79 % of frames) | 0.050 [0.045, 0.056] | 0.104 [0.098, 0.110] | 0.161 [0.152, 0.171] | - | - | 0.074 |
| DA3-BASE @ 504 (504x280) | oracle scale | 0.037 [0.034, 0.039] | 0.038 [0.036, 0.040] | 0.064 [0.060, 0.068] | - | - | 0.038 |
| DA3-BASE @ 504 (504x280) | oracle scale+shift | 0.026 [0.025, 0.029] | 0.034 [0.032, 0.036] | 0.040 [0.037, 0.044] | - | - | 0.030 |
| DA3-BASE @ 504 (504x280) | plane per-frame (gravity horizon) (89 % of frames) | 0.067 [0.062, 0.071] | 0.077 [0.072, 0.082] | 0.096 [0.089, 0.103] | - | - | 0.071 |
| DA3-BASE @ 504 (504x280) | plane one-shot/10 s (gravity horizon) (99 % of frames) | 0.165 [0.148, 0.186] | 0.129 [0.121, 0.138] | 0.127 [0.117, 0.135] | - | - | 0.151 |
| DA3-BASE @ 924 (924x518) | oracle scale+shift | 0.025 [0.023, 0.027] | 0.034 [0.032, 0.036] | 0.040 [0.036, 0.044] | - | - | 0.028 |
| DA3METRIC-LARGE @ 504 (504x280) | raw metric | 0.097 [0.089, 0.104] | 0.110 [0.102, 0.118] | 0.117 [0.107, 0.126] | - | - | 0.102 |
| DA3METRIC-LARGE @ 504 (504x280) | oracle scale | 0.038 [0.035, 0.041] | 0.034 [0.031, 0.036] | 0.053 [0.049, 0.056] | - | - | 0.037 |
| DA3METRIC-LARGE @ 504 (504x280) | oracle scale+shift | 0.022 [0.021, 0.024] | 0.033 [0.031, 0.036] | 0.040 [0.037, 0.045] | - | - | 0.027 |
| DA3METRIC-LARGE @ 504 (504x280) | plane per-frame (gravity horizon) (91 % of frames) | 0.109 [0.103, 0.115] | 0.132 [0.124, 0.139] | 0.142 [0.131, 0.153] | - | - | 0.119 |
| DA3METRIC-LARGE @ 924 (924x518) | raw metric | 0.098 [0.089, 0.106] | 0.124 [0.114, 0.133] | 0.133 [0.122, 0.146] | - | - | 0.108 |
| UniDepth-v2-S @ K (1036x588) | raw metric | 0.515 [0.435, 0.612] | 0.391 [0.355, 0.431] | 0.318 [0.292, 0.347] | - | - | 0.465 |
| UniDepth-v2-S @ noK (1036x588) | raw metric | 0.451 [0.376, 0.541] | 0.336 [0.303, 0.373] | 0.267 [0.242, 0.296] | - | - | 0.404 |
| UniDepth-v2-S @ K (1036x588) | oracle scale | 0.037 [0.034, 0.040] | 0.039 [0.036, 0.041] | 0.059 [0.055, 0.063] | - | - | 0.038 |
| UniDepth-v2-S @ K (1036x588) | oracle scale+shift | 0.024 [0.022, 0.026] | 0.036 [0.033, 0.038] | 0.041 [0.037, 0.045] | - | - | 0.029 |
| ZipDepth (NPU) @ 384 (672x384) | oracle scale | 0.091 [0.076, 0.108] | 0.268 [0.249, 0.288] | 0.505 [0.469, 0.543] | - | - | 0.166 |
| ZipDepth (NPU) @ 384 (672x384) | oracle scale+shift | 0.045 [0.043, 0.048] | 0.059 [0.057, 0.062] | 0.071 [0.062, 0.083] | - | - | 0.051 |
| ZipDepth (NPU) @ 518 (928x512) | oracle scale+shift | 0.046 [0.043, 0.049] | 0.060 [0.057, 0.063] | 0.073 [0.065, 0.082] | - | - | 0.052 |

#### 0019 AbsRel [95 % CI], tier 2 only

| model @ input | variant | 0-3 m | 3-6 m | 6-10 m | 10-20 m | 20-30 m | all |
|---|---|---|---|---|---|---|---|
| DA2-Metric-Outdoor-S @ native (924x518) | raw metric | 1.992 [1.574, 2.466] | 1.413 [1.318, 1.506] | 1.095 [1.064, 1.122] | 0.744 [0.719, 0.772] | 0.333 [0.297, 0.370] | 1.150 |
| DA2-Metric-Outdoor-S @ native (924x518) | plane track (Lab horizon) | 0.461 [0.405, 0.524] | 0.268 [0.240, 0.297] | 0.330 [0.319, 0.341] | 0.451 [0.441, 0.463] | 0.605 [0.587, 0.623] | 0.350 |
| DA2-Metric-Outdoor-S @ native (924x518) | oracle scale | 0.392 [0.330, 0.468] | 0.173 [0.146, 0.199] | 0.183 [0.173, 0.192] | 0.296 [0.286, 0.308] | 0.471 [0.452, 0.493] | 0.218 |
| DA3-SMALL @ 504 (504x280) | oracle scale+shift | 0.322 [0.264, 0.399] | 0.110 [0.087, 0.134] | 0.087 [0.081, 0.095] | 0.162 [0.152, 0.173] | 0.288 [0.264, 0.315] | 0.124 |
| DA3-SMALL @ 504 (504x280) | plane per-frame (gravity horizon) (79 % of frames) | 0.512 [0.441, 0.593] | 0.211 [0.169, 0.259] | 0.216 [0.203, 0.230] | 0.303 [0.285, 0.320] | 0.408 [0.375, 0.438] | 0.253 |
| DA3-BASE @ 504 (504x280) | oracle scale | 0.386 [0.327, 0.461] | 0.145 [0.112, 0.181] | 0.109 [0.101, 0.118] | 0.167 [0.154, 0.179] | 0.251 [0.225, 0.280] | 0.147 |
| DA3-BASE @ 504 (504x280) | oracle scale+shift | 0.300 [0.245, 0.383] | 0.103 [0.084, 0.122] | 0.073 [0.066, 0.080] | 0.118 [0.108, 0.128] | 0.205 [0.183, 0.229] | 0.104 |
| DA3-BASE @ 504 (504x280) | plane per-frame (gravity horizon) (89 % of frames) | 0.553 [0.463, 0.638] | 0.160 [0.129, 0.200] | 0.141 [0.129, 0.152] | 0.199 [0.183, 0.215] | 0.273 [0.242, 0.304] | 0.178 |
| DA3-BASE @ 504 (504x280) | plane one-shot/10 s (gravity horizon) (99 % of frames) | 0.699 [0.578, 0.801] | 0.194 [0.170, 0.220] | 0.163 [0.152, 0.175] | 0.213 [0.198, 0.231] | 0.293 [0.262, 0.325] | 0.216 |
| DA3-BASE @ 924 (924x518) | oracle scale+shift | 0.305 [0.249, 0.389] | 0.104 [0.085, 0.123] | 0.068 [0.062, 0.075] | 0.116 [0.106, 0.126] | 0.197 [0.176, 0.221] | 0.102 |
| DA3METRIC-LARGE @ 504 (504x280) | raw metric | 0.661 [0.563, 0.773] | 0.240 [0.198, 0.285] | 0.168 [0.155, 0.180] | 0.217 [0.200, 0.232] | 0.287 [0.258, 0.317] | 0.226 |
| DA3METRIC-LARGE @ 504 (504x280) | oracle scale | 0.437 [0.342, 0.541] | 0.146 [0.105, 0.193] | 0.093 [0.084, 0.103] | 0.156 [0.143, 0.169] | 0.250 [0.225, 0.279] | 0.141 |
| DA3METRIC-LARGE @ 504 (504x280) | oracle scale+shift | 0.296 [0.234, 0.383] | 0.102 [0.083, 0.121] | 0.067 [0.061, 0.075] | 0.112 [0.102, 0.123] | 0.212 [0.192, 0.237] | 0.100 |
| DA3METRIC-LARGE @ 504 (504x280) | plane per-frame (gravity horizon) (91 % of frames) | 0.696 [0.569, 0.823] | 0.231 [0.189, 0.276] | 0.185 [0.171, 0.198] | 0.243 [0.223, 0.262] | 0.305 [0.271, 0.339] | 0.232 |
| DA3METRIC-LARGE @ 924 (924x518) | raw metric | 0.686 [0.581, 0.828] | 0.273 [0.232, 0.316] | 0.200 [0.186, 0.214] | 0.263 [0.242, 0.282] | 0.321 [0.289, 0.359] | 0.261 |
| UniDepth-v2-S @ K (1036x588) | raw metric | 0.972 [0.681, 1.502] | 0.488 [0.435, 0.543] | 0.384 [0.358, 0.408] | 0.320 [0.296, 0.346] | 0.369 [0.326, 0.416] | 0.434 |
| UniDepth-v2-S @ noK (1036x588) | raw metric | 0.933 [0.658, 1.445] | 0.445 [0.393, 0.498] | 0.341 [0.316, 0.365] | 0.294 [0.272, 0.319] | 0.362 [0.320, 0.409] | 0.394 |
| UniDepth-v2-S @ K (1036x588) | oracle scale | 0.387 [0.321, 0.476] | 0.133 [0.101, 0.170] | 0.096 [0.088, 0.105] | 0.156 [0.144, 0.168] | 0.253 [0.225, 0.282] | 0.136 |
| UniDepth-v2-S @ K (1036x588) | oracle scale+shift | 0.287 [0.226, 0.380] | 0.099 [0.082, 0.116] | 0.067 [0.062, 0.074] | 0.111 [0.102, 0.121] | 0.212 [0.189, 0.239] | 0.099 |
| ZipDepth (NPU) @ 384 (672x384) | oracle scale | 1.082 [0.680, 1.616] | 0.686 [0.599, 0.809] | 0.875 [0.803, 0.940] | 1.803 [1.632, 1.985] | 2.938 [2.565, 3.323] | 1.043 |
| ZipDepth (NPU) @ 384 (672x384) | oracle scale+shift | 0.309 [0.232, 0.412] | 0.119 [0.108, 0.129] | 0.094 [0.088, 0.100] | 0.183 [0.152, 0.237] | 0.349 [0.261, 0.469] | 0.133 |
| ZipDepth (NPU) @ 518 (928x512) | oracle scale+shift | 0.328 [0.261, 0.422] | 0.131 [0.119, 0.141] | 0.096 [0.089, 0.103] | 0.150 [0.108, 0.206] | 0.307 [0.201, 0.448] | 0.131 |

#### 0019 delta1, tier 1 + tier 2

| model @ input | variant | 0-3 m | 3-6 m | 6-10 m | 10-20 m | 20-30 m | all |
|---|---|---|---|---|---|---|---|
| DA2-Metric-Outdoor-S @ native (924x518) | raw metric | 0.002 | 0.005 | 0.008 | 0.056 | 0.426 | 0.006 |
| DA2-Metric-Outdoor-S @ native (924x518) | plane track (Lab horizon) | 0.584 | 0.470 | 0.161 | 0.028 | 0.002 | 0.498 |
| DA2-Metric-Outdoor-S @ native (924x518) | oracle scale | 0.970 | 0.943 | 0.690 | 0.193 | 0.016 | 0.920 |
| DA3-SMALL @ 504 (504x280) | oracle scale+shift | 0.986 | 0.980 | 0.948 | 0.704 | 0.302 | 0.974 |
| DA3-SMALL @ 504 (504x280) | plane per-frame (gravity horizon) (79 % of frames) | 0.985 | 0.877 | 0.539 | 0.269 | 0.172 | 0.888 |
| DA3-BASE @ 504 (504x280) | oracle scale | 0.985 | 0.982 | 0.902 | 0.698 | 0.461 | 0.971 |
| DA3-BASE @ 504 (504x280) | oracle scale+shift | 0.988 | 0.982 | 0.958 | 0.837 | 0.569 | 0.980 |
| DA3-BASE @ 504 (504x280) | plane per-frame (gravity horizon) (89 % of frames) | 0.987 | 0.957 | 0.820 | 0.634 | 0.444 | 0.954 |
| DA3-BASE @ 504 (504x280) | plane one-shot/10 s (gravity horizon) (99 % of frames) | 0.791 | 0.833 | 0.751 | 0.577 | 0.396 | 0.797 |
| DA3-BASE @ 924 (924x518) | oracle scale+shift | 0.988 | 0.982 | 0.960 | 0.849 | 0.653 | 0.980 |
| DA3METRIC-LARGE @ 504 (504x280) | raw metric | 0.916 | 0.870 | 0.785 | 0.633 | 0.466 | 0.883 |
| DA3METRIC-LARGE @ 504 (504x280) | oracle scale | 0.985 | 0.985 | 0.954 | 0.772 | 0.543 | 0.977 |
| DA3METRIC-LARGE @ 504 (504x280) | oracle scale+shift | 0.990 | 0.980 | 0.962 | 0.860 | 0.640 | 0.981 |
| DA3METRIC-LARGE @ 504 (504x280) | plane per-frame (gravity horizon) (91 % of frames) | 0.965 | 0.883 | 0.752 | 0.586 | 0.469 | 0.909 |
| DA3METRIC-LARGE @ 924 (924x518) | raw metric | 0.887 | 0.828 | 0.728 | 0.565 | 0.434 | 0.846 |
| UniDepth-v2-S @ K (1036x588) | raw metric | 0.418 | 0.444 | 0.415 | 0.454 | 0.403 | 0.428 |
| UniDepth-v2-S @ noK (1036x588) | raw metric | 0.505 | 0.547 | 0.506 | 0.502 | 0.418 | 0.519 |
| UniDepth-v2-S @ K (1036x588) | oracle scale | 0.979 | 0.980 | 0.944 | 0.750 | 0.525 | 0.971 |
| UniDepth-v2-S @ K (1036x588) | oracle scale+shift | 0.986 | 0.982 | 0.965 | 0.863 | 0.615 | 0.980 |
| ZipDepth (NPU) @ 384 (672x384) | oracle scale | 0.951 | 0.600 | 0.195 | 0.081 | 0.039 | 0.747 |
| ZipDepth (NPU) @ 384 (672x384) | oracle scale+shift | 0.985 | 0.978 | 0.915 | 0.744 | 0.329 | 0.971 |
| ZipDepth (NPU) @ 518 (928x512) | oracle scale+shift | 0.985 | 0.971 | 0.911 | 0.883 | 0.667 | 0.972 |

#### 0019 signed bias (median ln pred/gt, + = too far), tier 1 + tier 2

| model @ input | variant | 0-3 m | 3-6 m | 6-10 m | 10-20 m | 20-30 m | all |
|---|---|---|---|---|---|---|---|
| DA2-Metric-Outdoor-S @ native (924x518) | raw metric | +0.945 | +0.905 | +0.745 | +0.555 | +0.235 | - |
| DA2-Metric-Outdoor-S @ native (924x518) | plane track (Lab horizon) | -0.185 | -0.235 | -0.395 | -0.605 | -0.935 | - |
| DA2-Metric-Outdoor-S @ native (924x518) | oracle scale | +0.015 | -0.005 | -0.165 | -0.325 | -0.625 | - |
| DA3-SMALL @ 504 (504x280) | oracle scale+shift | +0.005 | +0.005 | -0.055 | -0.155 | -0.345 | - |
| DA3-SMALL @ 504 (504x280) | plane per-frame (gravity horizon) (79 % of frames) | -0.005 | -0.085 | -0.205 | -0.355 | -0.545 | - |
| DA3-BASE @ 504 (504x280) | oracle scale | +0.015 | -0.015 | -0.055 | -0.095 | -0.215 | - |
| DA3-BASE @ 504 (504x280) | oracle scale+shift | +0.005 | -0.005 | -0.035 | -0.055 | -0.165 | - |
| DA3-BASE @ 504 (504x280) | plane per-frame (gravity horizon) (89 % of frames) | +0.055 | +0.025 | -0.015 | -0.065 | -0.205 | - |
| DA3-BASE @ 504 (504x280) | plane one-shot/10 s (gravity horizon) (99 % of frames) | +0.075 | +0.015 | -0.035 | -0.105 | -0.255 | - |
| DA3-BASE @ 924 (924x518) | oracle scale+shift | +0.005 | -0.005 | -0.025 | -0.025 | -0.095 | - |
| DA3METRIC-LARGE @ 504 (504x280) | raw metric | -0.015 | +0.015 | +0.015 | +0.025 | -0.055 | - |
| DA3METRIC-LARGE @ 504 (504x280) | oracle scale | -0.015 | +0.005 | -0.005 | +0.005 | -0.035 | - |
| DA3METRIC-LARGE @ 504 (504x280) | oracle scale+shift | +0.005 | -0.005 | -0.025 | -0.025 | -0.065 | - |
| DA3METRIC-LARGE @ 504 (504x280) | plane per-frame (gravity horizon) (91 % of frames) | +0.095 | +0.105 | +0.105 | +0.105 | +0.055 | - |
| DA3METRIC-LARGE @ 924 (924x518) | raw metric | +0.005 | +0.045 | +0.075 | +0.105 | +0.055 | - |
| UniDepth-v2-S @ K (1036x588) | raw metric | +0.255 | +0.235 | +0.245 | +0.175 | +0.035 | - |
| UniDepth-v2-S @ noK (1036x588) | raw metric | +0.195 | +0.165 | +0.185 | +0.135 | +0.015 | - |
| UniDepth-v2-S @ K (1036x588) | oracle scale | -0.005 | -0.015 | -0.015 | -0.025 | -0.085 | - |
| UniDepth-v2-S @ K (1036x588) | oracle scale+shift | +0.005 | -0.015 | -0.015 | -0.025 | -0.055 | - |
| ZipDepth (NPU) @ 384 (672x384) | oracle scale | -0.025 | +0.175 | +0.395 | +0.675 | +1.045 | - |
| ZipDepth (NPU) @ 384 (672x384) | oracle scale+shift | -0.005 | +0.005 | -0.045 | -0.135 | -0.285 | - |
| ZipDepth (NPU) @ 518 (928x512) | oracle scale+shift | +0.005 | -0.005 | -0.015 | -0.015 | +0.005 | - |

#### 0019 MAE in m, tier 1 + tier 2

| model @ input | variant | 0-3 m | 3-6 m | 6-10 m | 10-20 m | 20-30 m | all |
|---|---|---|---|---|---|---|---|
| DA2-Metric-Outdoor-S @ native (924x518) | raw metric | 3.62 | 6.12 | 8.09 | 9.26 | 7.55 | 4.98 |
| DA2-Metric-Outdoor-S @ native (924x518) | plane track (Lab horizon) | 0.40 | 0.90 | 2.42 | 5.87 | 14.14 | 0.87 |
| DA2-Metric-Outdoor-S @ native (924x518) | oracle scale | 0.16 | 0.34 | 1.27 | 3.89 | 11.05 | 0.40 |
| DA3-SMALL @ 504 (504x280) | oracle scale+shift | 0.08 | 0.18 | 0.58 | 2.15 | 6.77 | 0.21 |
| DA3-SMALL @ 504 (504x280) | plane per-frame (gravity horizon) (79 % of frames) | 0.12 | 0.48 | 1.50 | 3.97 | 9.55 | 0.48 |
| DA3-BASE @ 504 (504x280) | oracle scale | 0.09 | 0.20 | 0.72 | 2.19 | 5.90 | 0.23 |
| DA3-BASE @ 504 (504x280) | oracle scale+shift | 0.06 | 0.16 | 0.48 | 1.57 | 4.82 | 0.17 |
| DA3-BASE @ 504 (504x280) | plane per-frame (gravity horizon) (89 % of frames) | 0.15 | 0.35 | 0.95 | 2.62 | 6.38 | 0.35 |
| DA3-BASE @ 504 (504x280) | plane one-shot/10 s (gravity horizon) (99 % of frames) | 0.36 | 0.55 | 1.13 | 2.79 | 6.85 | 0.55 |
| DA3-BASE @ 924 (924x518) | oracle scale+shift | 0.06 | 0.16 | 0.45 | 1.55 | 4.60 | 0.17 |
| DA3METRIC-LARGE @ 504 (504x280) | raw metric | 0.23 | 0.50 | 1.14 | 2.84 | 6.67 | 0.46 |
| DA3METRIC-LARGE @ 504 (504x280) | oracle scale | 0.09 | 0.18 | 0.61 | 2.08 | 5.83 | 0.21 |
| DA3METRIC-LARGE @ 504 (504x280) | oracle scale+shift | 0.06 | 0.16 | 0.44 | 1.51 | 4.97 | 0.16 |
| DA3METRIC-LARGE @ 504 (504x280) | plane per-frame (gravity horizon) (91 % of frames) | 0.26 | 0.57 | 1.28 | 3.20 | 7.08 | 0.53 |
| DA3METRIC-LARGE @ 924 (924x518) | raw metric | 0.23 | 0.56 | 1.34 | 3.44 | 7.43 | 0.51 |
| UniDepth-v2-S @ K (1036x588) | raw metric | 1.08 | 1.64 | 2.66 | 4.13 | 8.56 | 1.47 |
| UniDepth-v2-S @ noK (1036x588) | raw metric | 0.94 | 1.42 | 2.33 | 3.81 | 8.41 | 1.29 |
| UniDepth-v2-S @ K (1036x588) | oracle scale | 0.09 | 0.19 | 0.64 | 2.07 | 5.91 | 0.22 |
| UniDepth-v2-S @ K (1036x588) | oracle scale+shift | 0.06 | 0.17 | 0.45 | 1.49 | 4.98 | 0.16 |
| ZipDepth (NPU) @ 384 (672x384) | oracle scale | 0.23 | 1.31 | 5.83 | 24.19 | 67.91 | 1.65 |
| ZipDepth (NPU) @ 384 (672x384) | oracle scale+shift | 0.11 | 0.26 | 0.65 | 2.47 | 8.21 | 0.27 |
| ZipDepth (NPU) @ 518 (928x512) | oracle scale+shift | 0.11 | 0.28 | 0.66 | 2.03 | 7.24 | 0.26 |

#### 0021 (test), pixels per band

tier 1 0-3 m: 132,062,876, 3-6 m: 84,784,312, 6-10 m: 7,768,936, 10-20 m: 0, 20-30 m: 0; tier 2 0-3 m: 923,677, 3-6 m: 3,454,431, 6-10 m: 7,982,545, 10-20 m: 3,889,238, 20-30 m: 377,405

#### 0021 AbsRel [95 % CI], tier 1 + tier 2

| model @ input | variant | 0-3 m | 3-6 m | 6-10 m | 10-20 m | 20-30 m | all |
|---|---|---|---|---|---|---|---|
| DA2-Metric-Outdoor-S @ native (924x518) | raw metric | 1.694 [1.668, 1.722] | 1.671 [1.658, 1.685] | 1.366 [1.351, 1.382] | 0.887 [0.866, 0.911] | 0.397 [0.371, 0.423] | 1.649 |
| DA2-Metric-Outdoor-S @ native (924x518) | plane track (Lab horizon) | 0.141 [0.134, 0.147] | 0.104 [0.101, 0.108] | 0.146 [0.141, 0.151] | 0.301 [0.292, 0.310] | 0.490 [0.479, 0.501] | 0.131 |
| DA2-Metric-Outdoor-S @ native (924x518) | oracle scale | 0.097 [0.092, 0.102] | 0.079 [0.076, 0.082] | 0.121 [0.117, 0.126] | 0.274 [0.266, 0.283] | 0.452 [0.441, 0.463] | 0.095 |
| DA3-SMALL @ 504 (504x280) | oracle scale+shift | 0.045 [0.041, 0.049] | 0.049 [0.046, 0.052] | 0.076 [0.072, 0.081] | 0.164 [0.156, 0.172] | 0.277 [0.264, 0.290] | 0.051 |
| DA3-SMALL @ 504 (504x280) | plane per-frame (gravity horizon) (91 % of frames) | 0.071 [0.066, 0.077] | 0.083 [0.080, 0.086] | 0.139 [0.134, 0.145] | 0.244 [0.234, 0.255] | 0.353 [0.336, 0.370] | 0.083 |
| DA3-BASE @ 504 (504x280) | oracle scale | 0.059 [0.054, 0.065] | 0.049 [0.047, 0.052] | 0.091 [0.087, 0.095] | 0.183 [0.174, 0.191] | 0.271 [0.256, 0.287] | 0.060 |
| DA3-BASE @ 504 (504x280) | oracle scale+shift | 0.044 [0.041, 0.049] | 0.048 [0.045, 0.051] | 0.072 [0.067, 0.077] | 0.147 [0.140, 0.154] | 0.239 [0.226, 0.253] | 0.049 |
| DA3-BASE @ 504 (504x280) | plane per-frame (gravity horizon) (90 % of frames) | 0.073 [0.069, 0.077] | 0.074 [0.071, 0.076] | 0.115 [0.110, 0.120] | 0.213 [0.204, 0.224] | 0.287 [0.272, 0.304] | 0.079 |
| DA3-BASE @ 504 (504x280) | plane one-shot/10 s (gravity horizon) (95 % of frames) | 0.185 [0.175, 0.198] | 0.154 [0.146, 0.161] | 0.168 [0.160, 0.176] | 0.233 [0.221, 0.245] | 0.285 [0.269, 0.302] | 0.173 |
| DA3-BASE @ 924 (924x518) | oracle scale+shift | 0.042 [0.038, 0.046] | 0.049 [0.046, 0.052] | 0.071 [0.067, 0.076] | 0.146 [0.138, 0.153] | 0.224 [0.211, 0.238] | 0.048 |
| DA3METRIC-LARGE @ 504 (504x280) | raw metric | 0.088 [0.083, 0.093] | 0.087 [0.084, 0.091] | 0.125 [0.119, 0.131] | 0.213 [0.202, 0.226] | 0.287 [0.271, 0.302] | 0.092 |
| DA3METRIC-LARGE @ 504 (504x280) | oracle scale | 0.060 [0.055, 0.066] | 0.054 [0.050, 0.057] | 0.084 [0.079, 0.089] | 0.171 [0.162, 0.180] | 0.257 [0.243, 0.270] | 0.061 |
| DA3METRIC-LARGE @ 504 (504x280) | oracle scale+shift | 0.042 [0.038, 0.046] | 0.055 [0.052, 0.059] | 0.082 [0.076, 0.088] | 0.149 [0.141, 0.158] | 0.235 [0.221, 0.249] | 0.051 |
| DA3METRIC-LARGE @ 504 (504x280) | plane per-frame (gravity horizon) (90 % of frames) | 0.092 [0.088, 0.096] | 0.093 [0.090, 0.097] | 0.128 [0.122, 0.134] | 0.214 [0.202, 0.226] | 0.280 [0.264, 0.296] | 0.097 |
| DA3METRIC-LARGE @ 924 (924x518) | raw metric | 0.095 [0.090, 0.101] | 0.094 [0.090, 0.097] | 0.141 [0.134, 0.149] | 0.226 [0.213, 0.239] | 0.293 [0.276, 0.309] | 0.100 |
| UniDepth-v2-S @ K (1036x588) | raw metric | 0.274 [0.264, 0.285] | 0.240 [0.233, 0.247] | 0.248 [0.237, 0.260] | 0.265 [0.250, 0.283] | 0.348 [0.322, 0.377] | 0.260 |
| UniDepth-v2-S @ noK (1036x588) | raw metric | 0.215 [0.206, 0.225] | 0.182 [0.175, 0.189] | 0.199 [0.190, 0.210] | 0.245 [0.231, 0.261] | 0.359 [0.333, 0.390] | 0.203 |
| UniDepth-v2-S @ K (1036x588) | oracle scale | 0.069 [0.062, 0.076] | 0.056 [0.052, 0.061] | 0.093 [0.087, 0.099] | 0.187 [0.177, 0.198] | 0.321 [0.301, 0.341] | 0.068 |
| UniDepth-v2-S @ K (1036x588) | oracle scale+shift | 0.043 [0.039, 0.047] | 0.055 [0.052, 0.059] | 0.082 [0.076, 0.089] | 0.154 [0.144, 0.164] | 0.277 [0.261, 0.293] | 0.052 |
| ZipDepth (NPU) @ 384 (672x384) | oracle scale | 0.084 [0.076, 0.093] | 0.159 [0.153, 0.164] | 0.435 [0.416, 0.455] | 1.006 [0.939, 1.072] | 1.752 [1.595, 1.924] | 0.152 |
| ZipDepth (NPU) @ 384 (672x384) | oracle scale+shift | 0.065 [0.056, 0.078] | 0.059 [0.057, 0.061] | 0.088 [0.073, 0.111] | 0.175 [0.156, 0.200] | 0.316 [0.278, 0.360] | 0.066 |
| ZipDepth (NPU) @ 518 (928x512) | oracle scale+shift | 0.069 [0.060, 0.082] | 0.058 [0.056, 0.061] | 0.084 [0.077, 0.095] | 0.188 [0.157, 0.231] | 0.315 [0.277, 0.358] | 0.068 |

#### 0021 AbsRel [95 % CI], tier 1 only

| model @ input | variant | 0-3 m | 3-6 m | 6-10 m | 10-20 m | 20-30 m | all |
|---|---|---|---|---|---|---|---|
| DA2-Metric-Outdoor-S @ native (924x518) | raw metric | 1.674 [1.650, 1.700] | 1.666 [1.653, 1.679] | 1.407 [1.393, 1.420] | - | - | 1.662 |
| DA2-Metric-Outdoor-S @ native (924x518) | plane track (Lab horizon) | 0.135 [0.129, 0.141] | 0.101 [0.098, 0.105] | 0.125 [0.120, 0.130] | - | - | 0.122 |
| DA2-Metric-Outdoor-S @ native (924x518) | oracle scale | 0.094 [0.090, 0.099] | 0.076 [0.073, 0.079] | 0.099 [0.095, 0.104] | - | - | 0.088 |
| DA3-SMALL @ 504 (504x280) | oracle scale+shift | 0.043 [0.040, 0.047] | 0.046 [0.044, 0.049] | 0.058 [0.053, 0.063] | - | - | 0.045 |
| DA3-SMALL @ 504 (504x280) | plane per-frame (gravity horizon) (91 % of frames) | 0.066 [0.062, 0.071] | 0.081 [0.078, 0.083] | 0.116 [0.112, 0.121] | - | - | 0.074 |
| DA3-BASE @ 504 (504x280) | oracle scale | 0.057 [0.052, 0.062] | 0.046 [0.044, 0.050] | 0.070 [0.065, 0.074] | - | - | 0.053 |
| DA3-BASE @ 504 (504x280) | oracle scale+shift | 0.043 [0.039, 0.047] | 0.045 [0.043, 0.049] | 0.054 [0.050, 0.059] | - | - | 0.044 |
| DA3-BASE @ 504 (504x280) | plane per-frame (gravity horizon) (90 % of frames) | 0.069 [0.065, 0.072] | 0.071 [0.069, 0.074] | 0.096 [0.092, 0.099] | - | - | 0.071 |
| DA3-BASE @ 504 (504x280) | plane one-shot/10 s (gravity horizon) (95 % of frames) | 0.182 [0.171, 0.194] | 0.153 [0.145, 0.160] | 0.155 [0.147, 0.163] | - | - | 0.169 |
| DA3-BASE @ 924 (924x518) | oracle scale+shift | 0.040 [0.037, 0.044] | 0.046 [0.044, 0.049] | 0.054 [0.049, 0.059] | - | - | 0.043 |
| DA3METRIC-LARGE @ 504 (504x280) | raw metric | 0.083 [0.078, 0.087] | 0.083 [0.080, 0.087] | 0.098 [0.094, 0.102] | - | - | 0.083 |
| DA3METRIC-LARGE @ 504 (504x280) | oracle scale | 0.057 [0.052, 0.063] | 0.050 [0.047, 0.054] | 0.064 [0.059, 0.069] | - | - | 0.055 |
| DA3METRIC-LARGE @ 504 (504x280) | oracle scale+shift | 0.040 [0.036, 0.044] | 0.053 [0.050, 0.056] | 0.065 [0.059, 0.070] | - | - | 0.046 |
| DA3METRIC-LARGE @ 504 (504x280) | plane per-frame (gravity horizon) (90 % of frames) | 0.088 [0.085, 0.091] | 0.091 [0.087, 0.094] | 0.109 [0.104, 0.115] | - | - | 0.090 |
| DA3METRIC-LARGE @ 924 (924x518) | raw metric | 0.090 [0.085, 0.095] | 0.090 [0.086, 0.093] | 0.111 [0.106, 0.116] | - | - | 0.091 |
| UniDepth-v2-S @ K (1036x588) | raw metric | 0.269 [0.260, 0.280] | 0.236 [0.229, 0.243] | 0.219 [0.211, 0.228] | - | - | 0.255 |
| UniDepth-v2-S @ noK (1036x588) | raw metric | 0.211 [0.202, 0.220] | 0.178 [0.171, 0.185] | 0.167 [0.159, 0.175] | - | - | 0.197 |
| UniDepth-v2-S @ K (1036x588) | oracle scale | 0.066 [0.060, 0.073] | 0.053 [0.049, 0.058] | 0.072 [0.066, 0.078] | - | - | 0.061 |
| UniDepth-v2-S @ K (1036x588) | oracle scale+shift | 0.041 [0.038, 0.045] | 0.052 [0.049, 0.056] | 0.064 [0.059, 0.071] | - | - | 0.046 |
| ZipDepth (NPU) @ 384 (672x384) | oracle scale | 0.077 [0.070, 0.086] | 0.149 [0.143, 0.154] | 0.337 [0.325, 0.349] | - | - | 0.113 |
| ZipDepth (NPU) @ 384 (672x384) | oracle scale+shift | 0.058 [0.052, 0.067] | 0.056 [0.053, 0.058] | 0.088 [0.058, 0.132] | - | - | 0.058 |
| ZipDepth (NPU) @ 518 (928x512) | oracle scale+shift | 0.062 [0.056, 0.071] | 0.055 [0.052, 0.058] | 0.071 [0.058, 0.090] | - | - | 0.060 |

#### 0021 AbsRel [95 % CI], tier 2 only

| model @ input | variant | 0-3 m | 3-6 m | 6-10 m | 10-20 m | 20-30 m | all |
|---|---|---|---|---|---|---|---|
| DA2-Metric-Outdoor-S @ native (924x518) | raw metric | 4.550 [4.180, 5.014] | 1.801 [1.760, 1.843] | 1.326 [1.306, 1.348] | 0.887 [0.866, 0.911] | 0.397 [0.371, 0.423] | 1.480 |
| DA2-Metric-Outdoor-S @ native (924x518) | plane track (Lab horizon) | 0.950 [0.823, 1.110] | 0.183 [0.172, 0.194] | 0.166 [0.159, 0.173] | 0.301 [0.292, 0.310] | 0.490 [0.479, 0.501] | 0.252 |
| DA2-Metric-Outdoor-S @ native (924x518) | oracle scale | 0.442 [0.363, 0.577] | 0.153 [0.143, 0.163] | 0.143 [0.137, 0.148] | 0.274 [0.266, 0.283] | 0.452 [0.441, 0.463] | 0.199 |
| DA3-SMALL @ 504 (504x280) | oracle scale+shift | 0.306 [0.243, 0.405] | 0.110 [0.102, 0.120] | 0.094 [0.089, 0.101] | 0.164 [0.156, 0.172] | 0.277 [0.264, 0.290] | 0.130 |
| DA3-SMALL @ 504 (504x280) | plane per-frame (gravity horizon) (91 % of frames) | 1.074 [0.810, 1.419] | 0.150 [0.141, 0.159] | 0.164 [0.156, 0.172] | 0.244 [0.234, 0.255] | 0.353 [0.336, 0.370] | 0.222 |
| DA3-BASE @ 504 (504x280) | oracle scale | 0.427 [0.336, 0.569] | 0.120 [0.110, 0.131] | 0.112 [0.106, 0.118] | 0.183 [0.174, 0.191] | 0.271 [0.256, 0.287] | 0.151 |
| DA3-BASE @ 504 (504x280) | oracle scale+shift | 0.294 [0.236, 0.388] | 0.109 [0.100, 0.120] | 0.089 [0.083, 0.095] | 0.147 [0.140, 0.154] | 0.239 [0.226, 0.253] | 0.121 |
| DA3-BASE @ 504 (504x280) | plane per-frame (gravity horizon) (90 % of frames) | 1.095 [0.747, 1.551] | 0.134 [0.124, 0.143] | 0.135 [0.129, 0.142] | 0.213 [0.204, 0.224] | 0.287 [0.272, 0.304] | 0.189 |
| DA3-BASE @ 504 (504x280) | plane one-shot/10 s (gravity horizon) (95 % of frames) | 1.059 [0.782, 1.481] | 0.184 [0.172, 0.197] | 0.181 [0.170, 0.191] | 0.233 [0.221, 0.245] | 0.285 [0.269, 0.302] | 0.227 |
| DA3-BASE @ 924 (924x518) | oracle scale+shift | 0.294 [0.238, 0.386] | 0.116 [0.107, 0.128] | 0.089 [0.083, 0.095] | 0.146 [0.138, 0.153] | 0.224 [0.211, 0.238] | 0.122 |
| DA3METRIC-LARGE @ 504 (504x280) | raw metric | 0.822 [0.580, 1.268] | 0.176 [0.163, 0.189] | 0.150 [0.141, 0.162] | 0.213 [0.202, 0.226] | 0.287 [0.271, 0.302] | 0.211 |
| DA3METRIC-LARGE @ 504 (504x280) | oracle scale | 0.465 [0.367, 0.621] | 0.132 [0.121, 0.145] | 0.104 [0.098, 0.111] | 0.171 [0.162, 0.180] | 0.257 [0.243, 0.270] | 0.149 |
| DA3METRIC-LARGE @ 504 (504x280) | oracle scale+shift | 0.294 [0.240, 0.386] | 0.126 [0.116, 0.137] | 0.098 [0.091, 0.106] | 0.149 [0.141, 0.158] | 0.235 [0.221, 0.249] | 0.130 |
| DA3METRIC-LARGE @ 504 (504x280) | plane per-frame (gravity horizon) (90 % of frames) | 1.479 [0.942, 2.131] | 0.170 [0.158, 0.183] | 0.148 [0.140, 0.157] | 0.214 [0.202, 0.226] | 0.280 [0.264, 0.296] | 0.204 |
| DA3METRIC-LARGE @ 924 (924x518) | raw metric | 0.838 [0.592, 1.278] | 0.198 [0.184, 0.214] | 0.170 [0.159, 0.182] | 0.226 [0.213, 0.239] | 0.293 [0.276, 0.309] | 0.229 |
| UniDepth-v2-S @ K (1036x588) | raw metric | 0.902 [0.740, 1.177] | 0.339 [0.319, 0.360] | 0.276 [0.262, 0.292] | 0.265 [0.250, 0.283] | 0.348 [0.322, 0.377] | 0.323 |
| UniDepth-v2-S @ noK (1036x588) | raw metric | 0.864 [0.704, 1.146] | 0.284 [0.265, 0.302] | 0.231 [0.218, 0.247] | 0.245 [0.231, 0.261] | 0.359 [0.333, 0.390] | 0.283 |
| UniDepth-v2-S @ K (1036x588) | oracle scale | 0.480 [0.387, 0.621] | 0.134 [0.123, 0.145] | 0.114 [0.108, 0.121] | 0.187 [0.177, 0.198] | 0.321 [0.301, 0.341] | 0.160 |
| UniDepth-v2-S @ K (1036x588) | oracle scale+shift | 0.292 [0.232, 0.387] | 0.125 [0.115, 0.135] | 0.099 [0.093, 0.107] | 0.154 [0.144, 0.164] | 0.277 [0.261, 0.293] | 0.132 |
| ZipDepth (NPU) @ 384 (672x384) | oracle scale | 1.045 [0.750, 1.539] | 0.409 [0.381, 0.436] | 0.530 [0.501, 0.558] | 1.006 [0.939, 1.072] | 1.752 [1.595, 1.924] | 0.673 |
| ZipDepth (NPU) @ 384 (672x384) | oracle scale+shift | 1.039 [0.377, 2.763] | 0.136 [0.127, 0.146] | 0.088 [0.084, 0.092] | 0.175 [0.156, 0.200] | 0.316 [0.278, 0.360] | 0.176 |
| ZipDepth (NPU) @ 518 (928x512) | oracle scale+shift | 1.067 [0.382, 2.816] | 0.141 [0.131, 0.152] | 0.097 [0.092, 0.103] | 0.188 [0.157, 0.231] | 0.315 [0.277, 0.358] | 0.186 |

#### 0021 delta1, tier 1 + tier 2

| model @ input | variant | 0-3 m | 3-6 m | 6-10 m | 10-20 m | 20-30 m | all |
|---|---|---|---|---|---|---|---|
| DA2-Metric-Outdoor-S @ native (924x518) | raw metric | 0.003 | 0.003 | 0.000 | 0.033 | 0.393 | 0.004 |
| DA2-Metric-Outdoor-S @ native (924x518) | plane track (Lab horizon) | 0.868 | 0.904 | 0.742 | 0.237 | 0.031 | 0.862 |
| DA2-Metric-Outdoor-S @ native (924x518) | oracle scale | 0.905 | 0.948 | 0.839 | 0.287 | 0.054 | 0.905 |
| DA3-SMALL @ 504 (504x280) | oracle scale+shift | 0.958 | 0.965 | 0.932 | 0.692 | 0.355 | 0.954 |
| DA3-SMALL @ 504 (504x280) | plane per-frame (gravity horizon) (91 % of frames) | 0.980 | 0.957 | 0.776 | 0.458 | 0.250 | 0.948 |
| DA3-BASE @ 504 (504x280) | oracle scale | 0.942 | 0.972 | 0.930 | 0.638 | 0.409 | 0.947 |
| DA3-BASE @ 504 (504x280) | oracle scale+shift | 0.958 | 0.967 | 0.939 | 0.755 | 0.479 | 0.956 |
| DA3-BASE @ 504 (504x280) | plane per-frame (gravity horizon) (90 % of frames) | 0.988 | 0.981 | 0.883 | 0.580 | 0.377 | 0.971 |
| DA3-BASE @ 504 (504x280) | plane one-shot/10 s (gravity horizon) (95 % of frames) | 0.758 | 0.801 | 0.741 | 0.548 | 0.371 | 0.769 |
| DA3-BASE @ 924 (924x518) | oracle scale+shift | 0.959 | 0.964 | 0.937 | 0.767 | 0.535 | 0.956 |
| DA3METRIC-LARGE @ 504 (504x280) | raw metric | 0.964 | 0.959 | 0.870 | 0.630 | 0.409 | 0.950 |
| DA3METRIC-LARGE @ 504 (504x280) | oracle scale | 0.936 | 0.963 | 0.944 | 0.709 | 0.454 | 0.942 |
| DA3METRIC-LARGE @ 504 (504x280) | oracle scale+shift | 0.960 | 0.954 | 0.916 | 0.767 | 0.525 | 0.951 |
| DA3METRIC-LARGE @ 504 (504x280) | plane per-frame (gravity horizon) (90 % of frames) | 0.990 | 0.964 | 0.875 | 0.649 | 0.419 | 0.966 |
| DA3METRIC-LARGE @ 924 (924x518) | raw metric | 0.952 | 0.948 | 0.847 | 0.627 | 0.421 | 0.937 |
| UniDepth-v2-S @ K (1036x588) | raw metric | 0.530 | 0.557 | 0.554 | 0.567 | 0.443 | 0.542 |
| UniDepth-v2-S @ noK (1036x588) | raw metric | 0.660 | 0.698 | 0.676 | 0.592 | 0.415 | 0.673 |
| UniDepth-v2-S @ K (1036x588) | oracle scale | 0.919 | 0.957 | 0.929 | 0.679 | 0.374 | 0.929 |
| UniDepth-v2-S @ K (1036x588) | oracle scale+shift | 0.955 | 0.950 | 0.915 | 0.770 | 0.460 | 0.947 |
| ZipDepth (NPU) @ 384 (672x384) | oracle scale | 0.958 | 0.797 | 0.357 | 0.221 | 0.190 | 0.847 |
| ZipDepth (NPU) @ 384 (672x384) | oracle scale+shift | 0.963 | 0.974 | 0.944 | 0.724 | 0.351 | 0.961 |
| ZipDepth (NPU) @ 518 (928x512) | oracle scale+shift | 0.954 | 0.971 | 0.926 | 0.794 | 0.506 | 0.955 |

#### 0021 signed bias (median ln pred/gt, + = too far), tier 1 + tier 2

| model @ input | variant | 0-3 m | 3-6 m | 6-10 m | 10-20 m | 20-30 m | all |
|---|---|---|---|---|---|---|---|
| DA2-Metric-Outdoor-S @ native (924x518) | raw metric | +0.935 | +0.975 | +0.855 | +0.635 | +0.275 | - |
| DA2-Metric-Outdoor-S @ native (924x518) | plane track (Lab horizon) | -0.055 | -0.015 | -0.125 | -0.355 | -0.715 | - |
| DA2-Metric-Outdoor-S @ native (924x518) | oracle scale | -0.035 | +0.025 | -0.095 | -0.315 | -0.635 | - |
| DA3-SMALL @ 504 (504x280) | oracle scale+shift | +0.005 | -0.005 | -0.035 | -0.135 | -0.305 | - |
| DA3-SMALL @ 504 (504x280) | plane per-frame (gravity horizon) (91 % of frames) | +0.035 | -0.005 | -0.065 | -0.205 | -0.435 | - |
| DA3-BASE @ 504 (504x280) | oracle scale | +0.005 | -0.015 | -0.045 | -0.105 | -0.265 | - |
| DA3-BASE @ 504 (504x280) | oracle scale+shift | +0.005 | -0.005 | -0.035 | -0.075 | -0.215 | - |
| DA3-BASE @ 504 (504x280) | plane per-frame (gravity horizon) (90 % of frames) | +0.055 | +0.025 | -0.005 | -0.075 | -0.255 | - |
| DA3-BASE @ 504 (504x280) | plane one-shot/10 s (gravity horizon) (95 % of frames) | +0.075 | +0.025 | -0.025 | -0.085 | -0.295 | - |
| DA3-BASE @ 924 (924x518) | oracle scale+shift | +0.005 | -0.005 | -0.025 | -0.055 | -0.145 | - |
| DA3METRIC-LARGE @ 504 (504x280) | raw metric | +0.025 | +0.025 | +0.025 | -0.005 | -0.135 | - |
| DA3METRIC-LARGE @ 504 (504x280) | oracle scale | -0.005 | -0.005 | -0.025 | -0.045 | -0.145 | - |
| DA3METRIC-LARGE @ 504 (504x280) | oracle scale+shift | +0.005 | -0.015 | -0.035 | -0.055 | -0.135 | - |
| DA3METRIC-LARGE @ 504 (504x280) | plane per-frame (gravity horizon) (90 % of frames) | +0.075 | +0.065 | +0.055 | +0.025 | -0.105 | - |
| DA3METRIC-LARGE @ 924 (924x518) | raw metric | +0.035 | +0.035 | +0.065 | +0.035 | -0.075 | - |
| UniDepth-v2-S @ K (1036x588) | raw metric | +0.165 | +0.165 | +0.155 | +0.065 | -0.095 | - |
| UniDepth-v2-S @ noK (1036x588) | raw metric | +0.085 | +0.075 | +0.085 | +0.005 | -0.135 | - |
| UniDepth-v2-S @ K (1036x588) | oracle scale | -0.005 | -0.015 | -0.015 | -0.065 | -0.215 | - |
| UniDepth-v2-S @ K (1036x588) | oracle scale+shift | +0.005 | -0.015 | -0.025 | -0.065 | -0.185 | - |
| ZipDepth (NPU) @ 384 (672x384) | oracle scale | -0.015 | +0.095 | +0.285 | +0.455 | +0.615 | - |
| ZipDepth (NPU) @ 384 (672x384) | oracle scale+shift | -0.005 | -0.005 | -0.015 | -0.115 | -0.295 | - |
| ZipDepth (NPU) @ 518 (928x512) | oracle scale+shift | -0.005 | -0.015 | -0.015 | -0.035 | -0.115 | - |

#### 0021 MAE in m, tier 1 + tier 2

| model @ input | variant | 0-3 m | 3-6 m | 6-10 m | 10-20 m | 20-30 m | all |
|---|---|---|---|---|---|---|---|
| DA2-Metric-Outdoor-S @ native (924x518) | raw metric | 3.62 | 6.74 | 9.80 | 11.15 | 9.09 | 5.30 |
| DA2-Metric-Outdoor-S @ native (924x518) | plane track (Lab horizon) | 0.28 | 0.42 | 1.09 | 4.07 | 11.55 | 0.46 |
| DA2-Metric-Outdoor-S @ native (924x518) | oracle scale | 0.20 | 0.32 | 0.91 | 3.72 | 10.67 | 0.36 |
| DA3-SMALL @ 504 (504x280) | oracle scale+shift | 0.09 | 0.20 | 0.57 | 2.23 | 6.55 | 0.21 |
| DA3-SMALL @ 504 (504x280) | plane per-frame (gravity horizon) (91 % of frames) | 0.14 | 0.35 | 1.03 | 3.27 | 8.30 | 0.34 |
| DA3-BASE @ 504 (504x280) | oracle scale | 0.12 | 0.21 | 0.68 | 2.48 | 6.38 | 0.23 |
| DA3-BASE @ 504 (504x280) | oracle scale+shift | 0.09 | 0.20 | 0.53 | 2.00 | 5.63 | 0.20 |
| DA3-BASE @ 504 (504x280) | plane per-frame (gravity horizon) (90 % of frames) | 0.15 | 0.30 | 0.85 | 2.87 | 6.73 | 0.31 |
| DA3-BASE @ 504 (504x280) | plane one-shot/10 s (gravity horizon) (95 % of frames) | 0.40 | 0.62 | 1.23 | 3.09 | 6.69 | 0.59 |
| DA3-BASE @ 924 (924x518) | oracle scale+shift | 0.08 | 0.20 | 0.53 | 1.99 | 5.27 | 0.19 |
| DA3METRIC-LARGE @ 504 (504x280) | raw metric | 0.18 | 0.36 | 0.92 | 2.86 | 6.73 | 0.34 |
| DA3METRIC-LARGE @ 504 (504x280) | oracle scale | 0.12 | 0.22 | 0.63 | 2.33 | 6.02 | 0.23 |
| DA3METRIC-LARGE @ 504 (504x280) | oracle scale+shift | 0.08 | 0.23 | 0.60 | 2.04 | 5.52 | 0.21 |
| DA3METRIC-LARGE @ 504 (504x280) | plane per-frame (gravity horizon) (90 % of frames) | 0.20 | 0.38 | 0.95 | 2.88 | 6.56 | 0.37 |
| DA3METRIC-LARGE @ 924 (924x518) | raw metric | 0.19 | 0.39 | 1.04 | 3.02 | 6.85 | 0.37 |
| UniDepth-v2-S @ K (1036x588) | raw metric | 0.58 | 0.97 | 1.80 | 3.50 | 8.20 | 0.86 |
| UniDepth-v2-S @ noK (1036x588) | raw metric | 0.45 | 0.74 | 1.46 | 3.26 | 8.49 | 0.68 |
| UniDepth-v2-S @ K (1036x588) | oracle scale | 0.13 | 0.23 | 0.69 | 2.55 | 7.57 | 0.26 |
| UniDepth-v2-S @ K (1036x588) | oracle scale+shift | 0.09 | 0.23 | 0.61 | 2.10 | 6.54 | 0.21 |
| ZipDepth (NPU) @ 384 (672x384) | oracle scale | 0.16 | 0.69 | 3.25 | 13.71 | 41.45 | 0.84 |
| ZipDepth (NPU) @ 384 (672x384) | oracle scale+shift | 0.12 | 0.24 | 0.64 | 2.41 | 7.47 | 0.25 |
| ZipDepth (NPU) @ 518 (928x512) | oracle scale+shift | 0.13 | 0.24 | 0.62 | 2.58 | 7.45 | 0.25 |

#### 0014 (train (information)) AbsRel [95 % CI], tier 1 + tier 2

| model @ input | variant | 0-3 m | 3-6 m | 6-10 m | 10-20 m | 20-30 m | all |
|---|---|---|---|---|---|---|---|
| DA2-Metric-Outdoor-S @ native (924x518) | raw metric | 1.745 [1.699, 1.792] | 1.123 [1.095, 1.150] | 1.173 [1.146, 1.202] | 1.089 [1.047, 1.130] | 0.801 [0.746, 0.858] | 1.353 |
| DA2-Metric-Outdoor-S @ native (924x518) | plane track (Lab horizon) | 0.342 [0.318, 0.365] | 0.136 [0.128, 0.144] | 0.161 [0.151, 0.170] | 0.235 [0.222, 0.248] | 0.381 [0.349, 0.411] | 0.216 |
| DA2-Metric-Outdoor-S @ native (924x518) | oracle scale | 0.172 [0.163, 0.181] | 0.139 [0.131, 0.147] | 0.152 [0.143, 0.162] | 0.242 [0.229, 0.256] | 0.404 [0.374, 0.434] | 0.155 |
| DA3-SMALL @ 504 (504x280) | oracle scale+shift | 0.066 [0.061, 0.071] | 0.065 [0.060, 0.070] | 0.120 [0.110, 0.131] | 0.206 [0.190, 0.224] | 0.385 [0.353, 0.418] | 0.074 |
| DA3-SMALL @ 504 (504x280) | plane per-frame (gravity horizon) (94 % of frames) | 0.134 [0.117, 0.152] | 0.084 [0.080, 0.089] | 0.136 [0.128, 0.143] | 0.231 [0.215, 0.247] | 0.414 [0.378, 0.450] | 0.111 |
| DA3-BASE @ 504 (504x280) | oracle scale | 0.093 [0.083, 0.104] | 0.082 [0.075, 0.090] | 0.116 [0.107, 0.127] | 0.217 [0.203, 0.232] | 0.404 [0.369, 0.437] | 0.093 |
| DA3-BASE @ 504 (504x280) | oracle scale+shift | 0.062 [0.057, 0.068] | 0.062 [0.057, 0.068] | 0.118 [0.108, 0.129] | 0.206 [0.191, 0.225] | 0.388 [0.355, 0.423] | 0.071 |
| DA3-BASE @ 504 (504x280) | plane per-frame (gravity horizon) (94 % of frames) | 0.118 [0.103, 0.133] | 0.074 [0.070, 0.078] | 0.131 [0.123, 0.139] | 0.245 [0.227, 0.263] | 0.427 [0.386, 0.465] | 0.100 |
| DA3-BASE @ 504 (504x280) | plane one-shot/10 s (gravity horizon) (97 % of frames) | 0.232 [0.208, 0.258] | 0.162 [0.151, 0.173] | 0.197 [0.183, 0.210] | 0.278 [0.261, 0.298] | 0.427 [0.389, 0.463] | 0.194 |
| DA3-BASE @ 924 (924x518) | oracle scale+shift | 0.064 [0.059, 0.069] | 0.064 [0.059, 0.070] | 0.122 [0.112, 0.134] | 0.212 [0.196, 0.232] | 0.397 [0.364, 0.432] | 0.074 |
| DA3METRIC-LARGE @ 504 (504x280) | raw metric | 0.206 [0.188, 0.223] | 0.145 [0.140, 0.150] | 0.161 [0.153, 0.169] | 0.246 [0.228, 0.264] | 0.421 [0.383, 0.462] | 0.172 |
| DA3METRIC-LARGE @ 504 (504x280) | oracle scale | 0.096 [0.085, 0.109] | 0.088 [0.080, 0.097] | 0.120 [0.110, 0.132] | 0.204 [0.190, 0.219] | 0.387 [0.354, 0.422] | 0.097 |
| DA3METRIC-LARGE @ 504 (504x280) | oracle scale+shift | 0.064 [0.059, 0.069] | 0.067 [0.062, 0.073] | 0.126 [0.115, 0.138] | 0.213 [0.196, 0.232] | 0.392 [0.360, 0.428] | 0.076 |
| DA3METRIC-LARGE @ 504 (504x280) | plane per-frame (gravity horizon) (94 % of frames) | 0.110 [0.095, 0.125] | 0.077 [0.073, 0.080] | 0.110 [0.104, 0.115] | 0.197 [0.185, 0.210] | 0.383 [0.345, 0.419] | 0.095 |
| DA3METRIC-LARGE @ 924 (924x518) | raw metric | 0.215 [0.197, 0.233] | 0.142 [0.137, 0.147] | 0.158 [0.150, 0.165] | 0.245 [0.228, 0.262] | 0.422 [0.383, 0.464] | 0.174 |
| UniDepth-v2-S @ K (1036x588) | raw metric | 0.263 [0.243, 0.284] | 0.208 [0.200, 0.217] | 0.241 [0.230, 0.253] | 0.313 [0.292, 0.335] | 0.545 [0.488, 0.609] | 0.235 |
| UniDepth-v2-S @ noK (1036x588) | raw metric | 0.266 [0.245, 0.286] | 0.205 [0.197, 0.215] | 0.242 [0.228, 0.257] | 0.321 [0.298, 0.346] | 0.553 [0.496, 0.617] | 0.234 |
| UniDepth-v2-S @ K (1036x588) | oracle scale | 0.107 [0.095, 0.120] | 0.095 [0.087, 0.105] | 0.131 [0.119, 0.144] | 0.223 [0.208, 0.240] | 0.457 [0.416, 0.498] | 0.107 |
| UniDepth-v2-S @ K (1036x588) | oracle scale+shift | 0.066 [0.061, 0.072] | 0.067 [0.062, 0.073] | 0.136 [0.124, 0.148] | 0.228 [0.210, 0.248] | 0.421 [0.389, 0.458] | 0.078 |
| ZipDepth (NPU) @ 384 (672x384) | oracle scale | 0.139 [0.124, 0.157] | 0.123 [0.114, 0.134] | 0.288 [0.259, 0.323] | 0.610 [0.543, 0.685] | 1.128 [0.993, 1.287] | 0.158 |
| ZipDepth (NPU) @ 384 (672x384) | oracle scale+shift | 0.113 [0.101, 0.128] | 0.083 [0.079, 0.088] | 0.161 [0.134, 0.196] | 0.333 [0.272, 0.419] | 0.590 [0.491, 0.702] | 0.109 |
| ZipDepth (NPU) @ 518 (928x512) | oracle scale+shift | 0.118 [0.107, 0.131] | 0.091 [0.083, 0.100] | 0.174 [0.140, 0.214] | 0.417 [0.331, 0.534] | 0.641 [0.532, 0.759] | 0.118 |

#### 0018 (train (information)) AbsRel [95 % CI], tier 1 + tier 2

| model @ input | variant | 0-3 m | 3-6 m | 6-10 m | 10-20 m | 20-30 m | all |
|---|---|---|---|---|---|---|---|
| DA2-Metric-Outdoor-S @ native (924x518) | raw metric | 1.409 [1.371, 1.446] | 1.307 [1.287, 1.327] | 1.270 [1.245, 1.295] | 1.068 [1.026, 1.113] | 0.614 [0.507, 0.733] | 1.341 |
| DA2-Metric-Outdoor-S @ native (924x518) | plane track (Lab horizon) (99 % of frames) | 0.144 [0.135, 0.154] | 0.148 [0.142, 0.155] | 0.172 [0.163, 0.181] | 0.216 [0.202, 0.229] | 0.437 [0.399, 0.473] | 0.151 |
| DA2-Metric-Outdoor-S @ native (924x518) | oracle scale | 0.109 [0.103, 0.116] | 0.091 [0.087, 0.095] | 0.102 [0.097, 0.106] | 0.176 [0.166, 0.185] | 0.451 [0.412, 0.485] | 0.102 |
| DA3-SMALL @ 504 (504x280) | oracle scale+shift | 0.044 [0.040, 0.049] | 0.047 [0.044, 0.050] | 0.075 [0.070, 0.080] | 0.140 [0.133, 0.148] | 0.398 [0.345, 0.444] | 0.051 |
| DA3-SMALL @ 504 (504x280) | plane per-frame (gravity horizon) (91 % of frames) | 0.092 [0.086, 0.100] | 0.108 [0.103, 0.112] | 0.164 [0.154, 0.172] | 0.238 [0.225, 0.252] | 0.368 [0.312, 0.422] | 0.111 |
| DA3-BASE @ 504 (504x280) | oracle scale | 0.064 [0.058, 0.070] | 0.053 [0.050, 0.058] | 0.096 [0.092, 0.101] | 0.187 [0.177, 0.196] | 0.342 [0.297, 0.387] | 0.065 |
| DA3-BASE @ 504 (504x280) | oracle scale+shift | 0.042 [0.039, 0.046] | 0.047 [0.044, 0.050] | 0.074 [0.069, 0.079] | 0.137 [0.129, 0.145] | 0.373 [0.318, 0.426] | 0.050 |
| DA3-BASE @ 504 (504x280) | plane per-frame (gravity horizon) (91 % of frames) | 0.106 [0.099, 0.116] | 0.120 [0.115, 0.126] | 0.188 [0.177, 0.197] | 0.284 [0.265, 0.301] | 0.368 [0.329, 0.411] | 0.126 |
| DA3-BASE @ 504 (504x280) | plane one-shot/10 s (gravity horizon) (97 % of frames) | 0.247 [0.222, 0.275] | 0.191 [0.181, 0.202] | 0.225 [0.210, 0.240] | 0.294 [0.274, 0.316] | 0.345 [0.299, 0.391] | 0.221 |
| DA3-BASE @ 924 (924x518) | oracle scale+shift | 0.041 [0.038, 0.045] | 0.046 [0.043, 0.049] | 0.071 [0.065, 0.076] | 0.133 [0.126, 0.141] | 0.360 [0.306, 0.413] | 0.048 |
| DA3METRIC-LARGE @ 504 (504x280) | raw metric | 0.111 [0.105, 0.118] | 0.116 [0.111, 0.121] | 0.179 [0.169, 0.191] | 0.273 [0.256, 0.289] | 0.404 [0.360, 0.450] | 0.124 |
| DA3METRIC-LARGE @ 504 (504x280) | oracle scale | 0.064 [0.058, 0.071] | 0.059 [0.055, 0.065] | 0.093 [0.087, 0.098] | 0.174 [0.164, 0.183] | 0.361 [0.316, 0.407] | 0.068 |
| DA3METRIC-LARGE @ 504 (504x280) | oracle scale+shift | 0.045 [0.042, 0.049] | 0.052 [0.049, 0.055] | 0.074 [0.068, 0.081] | 0.131 [0.123, 0.139] | 0.384 [0.330, 0.436] | 0.054 |
| DA3METRIC-LARGE @ 504 (504x280) | plane per-frame (gravity horizon) (91 % of frames) | 0.103 [0.091, 0.118] | 0.095 [0.091, 0.100] | 0.158 [0.149, 0.167] | 0.250 [0.235, 0.266] | 0.404 [0.353, 0.447] | 0.109 |
| DA3METRIC-LARGE @ 924 (924x518) | raw metric | 0.107 [0.100, 0.114] | 0.105 [0.101, 0.110] | 0.173 [0.163, 0.185] | 0.269 [0.252, 0.284] | 0.415 [0.370, 0.461] | 0.117 |
| UniDepth-v2-S @ K (1036x588) | raw metric | 0.204 [0.193, 0.215] | 0.196 [0.187, 0.206] | 0.233 [0.220, 0.250] | 0.309 [0.287, 0.333] | 0.416 [0.356, 0.477] | 0.206 |
| UniDepth-v2-S @ noK (1036x588) | raw metric | 0.171 [0.162, 0.182] | 0.158 [0.151, 0.166] | 0.200 [0.187, 0.215] | 0.285 [0.265, 0.307] | 0.423 [0.362, 0.486] | 0.171 |
| UniDepth-v2-S @ K (1036x588) | oracle scale | 0.071 [0.063, 0.079] | 0.064 [0.058, 0.071] | 0.101 [0.094, 0.108] | 0.191 [0.179, 0.202] | 0.379 [0.318, 0.439] | 0.074 |
| UniDepth-v2-S @ K (1036x588) | oracle scale+shift | 0.044 [0.041, 0.048] | 0.052 [0.049, 0.055] | 0.079 [0.072, 0.087] | 0.141 [0.131, 0.152] | 0.394 [0.338, 0.450] | 0.054 |
| ZipDepth (NPU) @ 384 (672x384) | oracle scale | 0.096 [0.082, 0.111] | 0.118 [0.112, 0.123] | 0.288 [0.266, 0.310] | 0.586 [0.535, 0.648] | 2.213 [1.499, 3.070] | 0.137 |
| ZipDepth (NPU) @ 384 (672x384) | oracle scale+shift | 0.075 [0.065, 0.093] | 0.078 [0.075, 0.083] | 0.106 [0.094, 0.121] | 0.129 [0.111, 0.153] | 0.539 [0.358, 0.788] | 0.081 |
| ZipDepth (NPU) @ 518 (928x512) | oracle scale+shift | 0.086 [0.075, 0.104] | 0.079 [0.076, 0.082] | 0.123 [0.097, 0.154] | 0.135 [0.116, 0.157] | 0.559 [0.374, 0.814] | 0.088 |

## The bar to beat (AbsRel per band, tier 1 + tier 2)

| 0019 (validation) | 0-3 m | 3-6 m | 6-10 m | 10-20 m | 20-30 m |
|---|---|---|---|---|---|
| Today's Lab (DA2 + plane track, Lab horizon) | 0.185 | 0.213 | 0.324 | 0.451 | 0.605 |
| DA3METRIC-LARGE @ 504 raw (teacher, every frame) | 0.104 | 0.119 | 0.153 | 0.217 | 0.287 |
| DA3-BASE @ 504 + plane per-frame (89 % of the frames) | 0.071 | 0.083 | 0.127 | 0.199 | 0.273 |
| oracle scale + shift of DA3METRIC (floor of a scale-corrected model) | 0.026 | 0.038 | 0.059 | 0.112 | 0.212 |

| 0021 (test, not used for choices) | 0-3 m | 3-6 m | 6-10 m | 10-20 m | 20-30 m |
|---|---|---|---|---|---|
| Today's Lab (DA2 + plane track, Lab horizon) | 0.141 | 0.104 | 0.146 | 0.301 | 0.490 |
| DA3METRIC-LARGE @ 504 raw | 0.088 | 0.087 | 0.125 | 0.213 | 0.287 |
| DA3-BASE @ 504 + plane per-frame (90 % of the frames) | 0.073 | 0.074 | 0.115 | 0.213 | 0.287 |
| oracle scale + shift of DA3METRIC | 0.042 | 0.055 | 0.082 | 0.149 | 0.235 |

- Today's Lab pipeline is the worst deployable model in every band and biased too near with distance (median ln pred/gt -0.19 at 0-3 m to -0.94 at 20-30 m on 0019): any D1 model beats it, DA3METRIC-LARGE by 44 / 44 / 53 / 52 / 53 % in AbsRel on 0019.
- D2 gate "AbsRel at 5-20 m at least 25 % better than the best D1 model": the bands are 3-6, 6-10 and 10-20 m (5 m is not a band edge). If the best D1 model is the raw teacher the 25 % bar is **6-10 m <= 0.115, 10-20 m <= 0.163** (0019); if the best D1 model is the DA3-BASE plane per-frame (which only exists on 90 % of the frames) it is **<= 0.095 and <= 0.149**. The oracle scale+shift floor of the teacher itself is 0.059 and 0.112, so the 0.149 bar needs a student that almost reaches the oracle on far structure; the label noise there is not negligible (D0: residual travel bias 0.06-0.54 m at 10 m, 0.12-1.09 m at 20 m, i.e. 1-5 %). Decide which bar before D2.
- Far-band numbers come from tier 2 only (the LiDAR ends at 8 m): 2.4 M (0019) / 3.9 M (0021) pixels at 10-20 m, 159 k / 377 k at 20-30 m, from 583 / 1360 frames; the CIs of the 20-30 m band are wide (+-0.03).

## Surprises and known issues

- **DA2 raw is 2.5x too far** (AbsRel 1.5-1.7, bias +0.9 in ln), on all four recordings. The Lab never uses it raw: its plane anchor / planeTrack rescales it, and after an oracle scale its structure is fine at 0-6 m (0.07-0.08). That rescaling is what "today" is above. The Lab additionally multiplies static objects by `objectFactor` 0.75 (not part of a depth-map benchmark, not applied here).
- **UniDepth with the true K is worse than without** (raw AbsRel 0.461 vs 0.403 on 0019, 0.260 vs 0.203 on 0021, equal on 0014 / 0018). It is biased too far by 17-25 %. Not investigated (the licence, CC BY-NC, makes it a reference only).
- **A relative model with a per-frame plane anchor beats the raw metric teacher at 0-10 m** (0.071 / 0.083 / 0.127 vs 0.104 / 0.119 / 0.153 on 0019; 0.073 / 0.074 / 0.115 vs 0.088 / 0.087 / 0.125 on 0021) and ties it beyond; the cost is a ground that must be visible and segmented (79-91 % of the frames have a valid plane; DA2's own plane fits are valid on only 37 % / 62 % with the gravity horizon) and the height prior. The metric student is chosen because its scale does not depend on either, and its measured near-range scale error (0.104 -> 0.043) is exactly what the labels train away; if D2's student cannot beat 0.083 at 0-6 m, relative + per-frame plane is the fallback (D1 already shows it works).
- **Anchoring a metric model with the plane makes it worse** (DA3METRIC 0.116 -> 0.131 on 0019, 0.092 -> 0.097 on 0021; UniDepth 0.461 -> 0.095, which is the one metric model the anchor helps, because its own scale is off by 20 %). The height prior is about 4 % high (against D0's 1.35 m on 0014), and the camera height the plane fit sees in the metric models' own depth varies by recording (DA3METRIC: 1.27 m on 0019, 1.35 on 0021, 1.61 on 0014, 1.42 on 0018), so the plane scale adds its own error to a calibrated metric output.
- **Tier-2 labels at 0-3 m disagree with every model** (AbsRel 0.26-0.30 after the oracle scale+shift for DA3METRIC, DA3-BASE and UniDepth on 0019, 0021, 0014 and 0018, against 0.038 (0019) / 0.057 (0021) for tier 1 in the same band after the oracle scale; 0.66 / 0.82 raw for DA3METRIC). Three independent models agreeing on the same 0.29 points at the labels (near-field accumulated pixels the LiDAR did not see), not at the models. They are about 1 % of the 0-3 m pixels; for the 0-3 m band read the tier-1-only table. This is a D0 label issue to look at before D2 trains on them.
- **ZipDepth** needs scale and shift: with scale only (what a plane anchor can give) its AbsRel is 0.26 (0019) and 0.14-0.15 (0021), at 10-20 m 1.8 / 1.0; with scale+shift (the oracle) 0.060 / 0.066, close to DA3-SMALL (0.046 / 0.051) at 6 ms per frame, but its far bands are worse (10-20 m 0.18 vs 0.16, 20-30 m 0.35 vs 0.29 for DA3-SMALL). It is a useful size reference for the student (6.1 M parameters, conv only), not a teacher and not an anchorable form.
- **504 px is the right size for the DA3 family** (DA3METRIC 504 vs 924: same or better, 2.8x faster; DA3-BASE 924 is better with the oracle only at 0-3 m); 924 px costs 40-120 ms.
- **0014 is harder than the others** (DA3METRIC raw 0.172, oracle scale 0.097; DA2 oracle scale 0.155 with 17 % failing frames), which fits its 51 % valid labels and its weak-geometry walk; 0018 / 0014 are not used for any choice here.
- The plane diagnostics key `grav_pitch` of the first run was overwritten (key clash, fixed in the code); the pitch table above is recomputed from the stored gravity (`bench/gravity_pitch_*.npy`). No metric uses it.
- Not done: boundary F1 (outside this task's list), a second seg model for the walking region, other camera-height priors (a calibrated user height would remove the +4 % prior bias), model fp16, the A14.

## Reproduce

```
learned/depth/run.sh bench.py prepare                       # ~4 min, GPU (class grids of the Lab's segmentation model)
learned/depth/run.sh bench.py run da2 da3s da3b da3m uni zip   # ~50 min for all 11 variants, three processes in parallel were used
learned/depth/run.sh bench.py time                          # GPU ms per frame, alone
DEPTH_GPU=0 learned/depth/run.sh bench.py report
learned/test.sh depth                                       # 47 tests, 15 of them for the benchmark's metric code
```

## SANPO baselines (2026-12-20)

**Which model.** The SANPO paper (arXiv 2309.12172) says its "mobile-friendly, pre-trained models for semantic segmentation and depth" are open-sourced under CC BY 4.0, but the dataset repository ([google-research-datasets/sanpo_dataset](https://github.com/google-research-datasets/sanpo_dataset)) and the GCS bucket (`gs://gresearch/sanpo_dataset/v0/`: `sanpo-real`, `sanpo-synthetic`, label maps) contain data and loaders only, no weights. The paper's Application section points to Project Guideline, which "open-sourced their models trained on SANPO": [google-research/project-guideline](https://github.com/google-research/project-guideline) `project_guideline/vision/models/`. That is the only public weight set:
- `depth.tflite` (10.8 MB, TFLite fp16, U-Net with MobileNetV2 encoder, 16.2 M weights, **Apache-2.0** per its model card, released July 2023). Input 1x192x192x3 uint8, output 1x192x192x1 float32 **inverse depth, relative** (card: `metric = 1 / (a * output + b)`, a and b to be calibrated; Project Guideline fits them by RANSAC on ARCore feature points). Pre-trained on 8 M OpenImages with DPT pseudo labels (1 M steps), fine-tuned on SANPO 100 k steps; card says delta1 0.805 on a 25 % SANPO hold-out with per-image aligned a, b. Card: "typical mobile rear camera (about 70-90 deg FOV)", "resize to 192 x 192, using center-crop for best results", outdoor only.
- The BinsFormer depth and kMax-DeepLab segmentation models of the paper table (ResNet-50 / ConvNeXt-L, 1089x1921) were **not released** (no link in the paper, the repository or the bucket). The mobile MidasNet depth (192x192) and quantised MobileNetV3 segmentation (512x512) baselines of the paper's obstacle benchmark are not published either; `depth.tflite` is the nearest public thing to the former.
- Segmentation: only `guideline.tflite` (+ `guideline_f32input_singlechannel.tflite`), a purple line ground-marking detector (RGB about 144,99,205), not a SANPO scene segmenter. Nothing to benchmark. (The repository README links the depth card's "TFLite model" to `guideline.tflite` by mistake; the depth file is `depth.tflite`.)

Stored in `~/models/sanpo/` (`depth.tflite`, `guideline_depth_model_card.pdf`, `LICENSE-project-guideline`); `~/models/README.md` row added; `THIRD_PARTY_LICENSES.md` line added.

**How it was run.** `bench.py` family `sanpo` (new): `ai-edge-litert` (pip `--no-deps` inside the throwaway `run.sh` container via `DEPTH_PIP`; the image is unchanged), CPU XNNPACK, 4 threads, `BENCH_CPU=1` (no CUDA context at all: the D2 teacher fine-tune had the card at 13.5 of 16 GB, so no GPU was used) and `prepare --no-grids` (no segmentation, so **no plane-anchor variants** for this model). The same frames, labels, bands and metrics as D1. The model is relative, so only the oracle variants exist, **oracle scale+shift in inverse depth** (the ZipDepth protocol: least squares on 1/g) is the one that matches the card's own protocol; the scale-only variant is meaningless for it (the output has an offset: AbsRel 1.9-2.5) and is left out here (it is in `bench/report.md`). Two inputs: `full` = the whole 1280x720 frame area-resized (squashed) to 192x192, scored on all pixels (comparable with every other D1 row); `crop` = the card's way, centre 720x720 square to 192x192, scored **only on the central 360x360 of the 640x360 label** (a narrower view, easier near the horizon; not comparable to the full-frame rows). Input 192x192, 16.2 M weights, median **9 ms/frame on 4 CPU threads** (pre-processing included; the D2 job was loading the CPU, so +-30 %); no GPU time measured. ZipDepth 384 (6.1 M params, GPU) rows are the closest reference.


**0019 (validation)** (oracle scale+shift in inverse depth, tier 1 + 2)

| input | metric | 0-3 m | 3-6 m | 6-10 m | 10-20 m | 20-30 m | all |
|---|---|---|---|---|---|---|---|
| SANPO full | AbsRel | 0.082 | 0.102 | 0.230 | 0.642 | 1.937 | 0.115 |
|  | delta1 | 0.933 | 0.873 | 0.734 | 0.503 | 0.242 | 0.886 |
|  | bias | +0.02 | -0.03 | +0.04 | +0.13 | +0.29 | |
|  | MAE m | 0.17 | 0.44 | 1.76 | 8.96 | 45.56 | 0.64 |
| SANPO crop | AbsRel | 0.066 | 0.085 | 0.207 | 0.646 | 1.672 | 0.111 |
|  | delta1 | 0.951 | 0.914 | 0.806 | 0.551 | 0.304 | 0.907 |
|  | bias | +0.00 | -0.03 | +0.04 | +0.12 | +0.31 | |
|  | MAE m | 0.14 | 0.37 | 1.62 | 8.95 | 39.24 | 0.76 |
| ZipDepth 384 (ref) | AbsRel | 0.049 | 0.064 | 0.087 | 0.183 | 0.349 | 0.060 |
|  | delta1 | 0.985 | 0.978 | 0.915 | 0.744 | 0.329 | 0.971 |
|  | bias | -0.00 | +0.00 | -0.04 | -0.14 | -0.28 | |
|  | MAE m | 0.11 | 0.26 | 0.65 | 2.47 | 8.21 | 0.27 |


**0021 (test)** (oracle scale+shift in inverse depth, tier 1 + 2)

| input | metric | 0-3 m | 3-6 m | 6-10 m | 10-20 m | 20-30 m | all |
|---|---|---|---|---|---|---|---|
| SANPO full | AbsRel | 0.098 | 0.110 | 0.281 | 0.491 | 0.667 | 0.122 |
|  | delta1 | 0.910 | 0.888 | 0.770 | 0.570 | 0.352 | 0.886 |
|  | bias | +0.02 | -0.02 | +0.00 | -0.00 | -0.08 | |
|  | MAE m | 0.20 | 0.47 | 2.09 | 6.53 | 15.78 | 0.55 |
| SANPO crop | AbsRel | 0.048 | 0.057 | 0.162 | 0.496 | 0.938 | 0.076 |
|  | delta1 | 0.980 | 0.966 | 0.902 | 0.714 | 0.421 | 0.959 |
|  | bias | +0.00 | -0.01 | +0.02 | +0.02 | -0.00 | |
|  | MAE m | 0.10 | 0.24 | 1.26 | 6.81 | 22.25 | 0.50 |
| ZipDepth 384 (ref) | AbsRel | 0.065 | 0.059 | 0.088 | 0.175 | 0.316 | 0.066 |
|  | delta1 | 0.963 | 0.974 | 0.944 | 0.724 | 0.351 | 0.961 |
|  | bias | -0.00 | -0.00 | -0.01 | -0.11 | -0.29 | |
|  | MAE m | 0.12 | 0.24 | 0.64 | 2.41 | 7.47 | 0.25 |


Frame-failure rate after the oracle scale+shift (frame delta1 < 0.5): SANPO full 5.2 % (0019) / 7.8 % (0021), crop 5.0 % / 1.1 % (crop frames only see the centre), ZipDepth 384 0.5 % / 3.0 %. Information only (0014 / 0018, scale+shift, all bands AbsRel): full 0.111 / 0.102, crop 0.075 / 0.063, ZipDepth 0.109 / 0.081.

**Reading.** The SANPO depth model is a usable near-range relative model but not a competitor to what D1 selected: with the oracle alignment its AbsRel is 0.08-0.10 at 0-3 m and 0.10-0.11 at 3-6 m (ZipDepth 0.05-0.07 and 0.06), about 2x worse overall (0.115 / 0.122 against 0.060 / 0.066) and far worse beyond 10 m (20-30 m AbsRel 1.94 on 0019, 0.67 on 0021, against 0.35 / 0.32; delta1 0.24 / 0.35); the 192 px input cannot resolve distant structure. DA3METRIC-LARGE (the D2 teacher) is 3x better still (0.035 / 0.051 oracle scale+shift) and is metric without any alignment. SANPO has no scale of its own, so on a phone it would need the plane anchor or LiDAR, like ZipDepth. It does run at 9 ms on 4 CPU threads, so it is a speed reference for the D4 student (a 16 M U-Net at 192x192 reaches AbsRel 0.115 with a perfect per-frame alignment), not an accuracy bar. There is no raw metric number: the output is an inverse depth with an unknown affine map, and that map moves from frame to frame (the scale-only variant fails 22-26 % of the frames).
