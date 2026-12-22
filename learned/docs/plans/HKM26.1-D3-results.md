# HKM26.1 D3 results: pseudo-label corpus of the D2 teacher (2026-12-20)

Code: [`../../depth/`](../../depth/) (`pseudo_label.py`, `pseudo_io.py`, `pseudo_check.py`, `pseudo.json`, tests `tests/test_pseudo.py`; how to run and the data layout: README, D3 section). Nothing is committed.
Data: `~/media/hackeye-models/learned/depth/pseudo/` (`chunks/`, `manifest.jsonl`, `iphone/<rec>/rgb/`, `check/report.json`, `check/overlays/`, `run.log`).
Teacher: `Depth-Teacher-HKM26.1.2-504.pt` (D2 release candidate), the D2 forward at 504 px with the canonical focal. Label = geometric mean of the plain and the flipped pass; uncertainty = |ln d - ln d_flip|.

## Counts and disk

| Source | Split | Samples | Rule | Of which with D0 label | Blob disk |
|---|---|---|---|---|---|
| iPhone 0014 | train | 9,073 | every 3rd video frame (10 fps) | 4,229 | 1.09 GB |
| iPhone 0018 | train | 4,040 | same | 1,892 | 0.44 GB |
| iPhone 0019 | val | 1,387 | same | 571 | 0.11 GB |
| SANPO real chest | train sessions | 58,891 | every 5th indexed frame | - | |
| SANPO real head | train sessions | 29,559 | every 10th | - | 17.35 GB (all SANPO) |
| SANPO synthetic | train sessions | 21,505 | every 5th | - | |
| Vistas | train 18,000 + val 2,000 | 20,000 | 640 px wide, relative only | - | 3.40 GB |
| **Total** | | **144,455** | | 6,692 | **22.5 GB** |

- Total on disk 25.9 GB: 22.5 GB blobs + 3.3 GB JPEGs of the 7.8k iPhone frames without a D0 jpg (they are needed to train on non-LiDAR frames; the others reuse D0's `rgb/`) + the 126 MB manifest. Free space went from 133 GB to 110 GB. The projection was 15-25 GB; the 40 GB limit was never near.
- 0021 was not read (the config asserts it; test in `test_pseudo.py`). SANPO: the 5 % D2 held-out sessions (`teacher_data.split_sanpo`, md5 salt `sanpo-val`) are excluded; test with a synthetic index.
- Encoding: depth u16 cm (PNG, 0 invalid), uncertainty u8 = |ln ratio| x 500 (saturates at 0.51; 0.1 % of pixels), PNG compressed (level 3), 500 samples per chunk with byte offsets. About 81 KB per iPhone sample, 150 KB per SANPO real, 170 KB per Vistas sample.
- The SANPO GT depth is not copied: each row has `gt_root = sanpo`, `gt_path`; pseudo-label and GT are both at 640x360, same K (`k`, at 1280x720).
- iPhone rows carry `t`, `k` (per frame, 1280x720), `up_cam`, `pitch_deg`, `roll_deg` (IMU), `seq` (consecutive rows are 0.1 s apart = the temporal pairs), `d0_rec` + `d0_id` (-1 = no LiDAR record; D0 poses exist only for those). SANPO `pitch_deg` is the floor-plane pitch fitted into its GT depth (+ = looking down), `pitch_src` says which.

## Throughput

| Source | Samples/s (median chunk) | Wall |
|---|---|---|
| iPhone | 13.7-14.2 (11.3 on 0019, GPU shared with another job) | 19 min for 14.5k |
| SANPO | 17.8 | 103 min for 110k |
| Vistas | 13.4 | 24 min for 20k |

Whole run 142.7 min (one restart after fixing a main-thread PNG stall, a second after the Vistas focal fix; finished chunks were skipped, so the run is resumable). Each sample = 2 forward passes (TTA) on a batch of 8 at 504 px. iPhone is bound by the 4K HEVC decode, SANPO by the GPU, Vistas by JPEG decode of large images. VRAM 8 GB; Lab untouched.

## TTA uncertainty

Per sample mean of |ln ratio| (`unc_mean`) and pixel quantiles (60 samples per kind), in ln units:

| Kind | Samples | Frame mean (median / p90) | Pixel p50 / p90 / p99 | Saturated |
|---|---|---|---|---|
| iPhone chest | 14,500 | 0.023 / 0.038 | 0.018 / 0.058 / 0.132 | 0.1 % |
| SANPO real chest | 58,891 | 0.029 / 0.059 | 0.020 / 0.070 / 0.192 | 0.1 % |
| SANPO real head | 29,559 | 0.038 / 0.073 | 0.022 / 0.096 / 0.358 | 0.6 % |
| SANPO synthetic | 21,505 | 0.028 / 0.042 | 0.018 / 0.062 / 0.192 | 0.2 % |
| Vistas | 20,000 | 0.024 / 0.046 | 0.010 / 0.066 / 0.224 | 0.3 % |

The head camera is the most uncertain, in line with the D2 head diagnosis. The disagreement is informative about error: on 0019 tier-1 pixels (209 frames) AbsRel rises with it, 4.7 % at u < 0.01, 5.1 % at 0.02-0.03, 7.1 % at 0.045-0.07, 10 % at 0.07-0.11, 18 % at 0.11-0.2 (bins in `check/report.json`). It flags edges, thin objects and sky borders; it does not see a shared scale error (both passes share it), so a SANPO head frame with a wrong scale can still have a low value.

## Sanity check: pseudo-label vs D0 on 0019

209 frames of 0019 that are both in the corpus (with a D0 label) and in the D2 evaluation frames (every 3rd D0 row). Pooled AbsRel per band, tiers 1 + 2 as in D2:

| Band | Stored pseudo-label (TTA) | Fresh plain pass | D2 per-frame stats, same frames | D2 whole 0019 (583 frames) |
|---|---|---|---|---|
| 0-3 m | 0.048 | 0.048 | 0.048 | 0.053 |
| 3-6 m | 0.071 | 0.071 | 0.071 | 0.070 |
| 6-10 m | 0.117 | 0.118 | 0.118 | 0.112 |
| 10-20 m | 0.193 | 0.195 | 0.195 | 0.178 |
| 20-30 m | 0.303 | 0.305 | 0.305 | 0.255 |

- Tier 1 only (direct LiDAR, up to 8 m): 0.041 / 0.064 / 0.088 at 0-3 / 3-6 / 6-10 m (plain 0.041 / 0.064 / 0.089). Scale-failure rate 0 %.
- The plain pass reproduces the D2 per-frame stats of the same frames to the third decimal: the loading, focal and resize path equals D2's. The difference to the D2 whole-0019 column is the frame subset (the frames with a LiDAR record at 10 fps), not the model. The TTA label is within 0.002 of the plain pass at every band (6-10 m and beyond marginally better: 0.117 vs 0.118, 0.193 vs 0.195, 0.303 vs 0.305).

## Pseudo-label vs SANPO GT (for D4)

150 random labelled frames per kind, pixels 0.3-30 m: median ln(pseudo / GT) per frame and its p10-p90, mean AbsRel.

| Kind | Median ln ratio | p10 .. p90 | AbsRel |
|---|---|---|---|
| real chest | +0.003 | -0.073 .. +0.080 | 0.120 |
| real head | +0.032 | -0.076 .. +0.451 | 0.482 |
| synthetic | -0.017 | -0.077 .. +0.035 | 0.104 |

So the teacher agrees with SANPO chest and synthetic depth on average (it was trained on them: arm B), and on the head camera the p90 frame is 57 % too far (scale error, as in D2), so head frames are where GT and pseudo-label disagree most; D4 should not take either as truth there.

## Surprises and notes

- Both the plain pass and the TTA pass run at 504 px (not larger); the TTA gain is tiny (<= 0.002 AbsRel), its value is the uncertainty map.
- Only 6,692 of 14,500 iPhone samples (46 %) coincide with a LiDAR record (LiDAR is 15 Hz, the samples 10 fps on the 30 fps video: every second sample). The rest are pseudo-label only; D4 can pair them in time with the nearest LiDAR sample (`seq` +-1).
- The D2 label cache (`teacher/cache`, needed by the check) had been removed; it was rebuilt for 0019 only (4 s) and deleted again.
- Vistas focal: the assumed K scales the iPhone's focal with the image's long side (portrait included). The metric scale is not meaningful; use scale-shift-invariant losses.
- `run.sh` gained one mount (`/vistas`, read-only).
- 12 overlays (RGB, teacher depth, TTA uncertainty, D0 / SANPO GT where present): `~/media/hackeye-models/learned/depth/pseudo/check/overlays/` (4 iPhone, 2 SANPO chest, 1 head, 1 synthetic, 4 Vistas).
- Tests: `learned/test.sh depth` all pass (9 new in `test_pseudo.py`: encoding round trip, saturation, chunk blobs and manifest, unfinished chunk ignored, network size, config never touches 0021, SANPO val exclusion, chunking).
