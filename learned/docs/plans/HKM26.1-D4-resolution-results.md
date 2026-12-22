# HKM26.1.5 results: FastViT resolution study and ANE-clean export (2026-12-21)

Plan: [`HKM26.1-D4-resolution.md`](HKM26.1-D4-resolution.md). Code: [`../../depth/`](../../depth/) (`train_student.py` flags, `run_d45.sh`, `yolo_classes.py`, `compare_resolution.py`, `compare_tables.py`, `export_student.py --trained`; README "HKM26.1.5").
Data: `~/media/hackeye-models/learned/depth/student/` (`Depth-HKM26.1.5-fastvit-<W>x<H>.pt` = best EMA of each run, `fastvit-<W>x<H>-ft/{log.jsonl,config.json}`, `*.log`, `d45/compare/{compare.json,tables.md,frame_stats.npz}`, `d45/compare-vs-pilot/` = the same with the pilot as reference, `d45/zeroshot-*.json`), packages in `a14/`.
Validation 0019 (583 frames, tiers 1 + 2). **0021 was not touched.** Accuracy numbers: AbsRel, lower is better; every model is scored at its own input size.

## Result in short

- **Zero-shot (the pilot, no training at the new size) gets worse with size**, mostly at 0-3 m (0.072 -> 0.127 -> 0.270): the convolutional receptive field, trained at 640 wide, covers less of the scene at 960 / 1280. Fine-tuning at the size is needed.
- **Fine-tuned, a higher resolution helps the mid range and hurts the near range.** Against the 640x352 control (same recipe, same extra training): 960x544 is better at 3-6 / 6-10 / 10-20 m (CI excludes 0) and 6-30 m pooled by 0.021 (0.151 -> 0.130); 1280x736 is better at 3-6 / 6-10 m, worse at 0-3 m (+0.020) and 20-30 m. Neither is better at 20-30 m.
- **Thin objects and edges do not gain from resolution.** Thin classes (mostly poles): 960 is better at 6-10 / 10-20 m (-0.015 / -0.011) but worse at 0-3 m (+0.064) and 20-30 m; 1280 is not better anywhere (10-20 m worse by 0.014). Edge band: no gain; 0-3 m worse at 960.
- **Caveat that matters for the pick: the 640x352 control is weaker than the pilot it started from.** The pilot best (step 14000 of the pilot run, chosen among noisy evals) scores 0.1121; the control's best EMA is 0.1187. Against the pilot, 960x544 is better at 0-3 / 3-6 m, tied at 6-20 m and worse at 20-30 m (+0.020); 1280x736 is better than the pilot only at 3-6 m (-0.006) and worse at 0-3, 10-20 and 20-30 m. So "better than the control" is partly "the control lost far-range accuracy during its extra training", not only a resolution gain.
- **Selection scores (0019, mean of 0-3 / 3-6 / 6-10 / 10-20 m AbsRel):** pilot 0.1121 (640), control EMA 0.1187 (640, step 3000), 960 EMA 0.1091 (step 1000), 1280 EMA 0.1163 (step 6000).
- **Export: ANE-clean graph done** (no `sub`, no `linear`, no image `mul`; parity 3e-6 against the training form). Timing on the A14 is run 2 (the Mac prompt in HackEye `Apple/docs/plans/HKA26.1-d4-timing.md`). The pick rule (plan step 6) is applied by Opus after it.

## Zero-shot check (plan step 1): pilot `Depth-HKM26.1.4-fastvit-640x352.pt`, 0019

| size | 0-3 | 3-6 | 6-10 | 10-20 | 20-30 | 0-30 | fail % | SANPO chest / head / synth |
|---|---|---|---|---|---|---|---|---|
| 640x352 (trained) | 0.072 | 0.078 | 0.119 | 0.179 | 0.254 | 0.080 | 1.7 | 0.294 / 0.633 / 0.274 |
| 960x544 | 0.127 | 0.088 | 0.114 | 0.184 | 0.269 | 0.114 | 1.4 | 0.393 / 0.663 / 0.275 |
| 1280x736 | 0.270 | 0.090 | 0.122 | 0.185 | 0.291 | 0.193 | 2.4 | 0.470 / 0.691 / 0.317 |

## Training runs (plan step 2): `--init` pilot best, LR x0.3, 6000 steps, 300 warm-up, cosine, EMA 0.999, eval every 1000, batch 24

| run | micro-batch | s/step | steps run | evals (score at step: 0 / 1000 / ...) | stop | kept |
|---|---|---|---|---|---|---|
| 640x352 control | 24 | 0.40 | 5000 | 0.1121 (start) / 0.1210 / 0.1220 / **0.1187** / 0.1187 / 0.1207 | **early stop at 5000**: best 2000 steps old (>= 25 % of 6000) | EMA step 3000 |
| 960x544 | 8 x 3 | 0.92 | 3000 | 0.1284 (start) / **0.1091** / 0.1113 / 0.1105 | **early stop at 3000**: best 2000 steps old | EMA step 1000 |
| 1280x736 | 6 x 4 | 1.75 | 6000 | 0.1664 (start) / 0.1192 / 0.1194 / 0.1176 / 0.1192 / 0.1168 / **0.1163** | none (still improving slowly at the end) | EMA step 6000 |

The step-0 eval (the starting weights at the new size) is logged only: it counts neither for the best checkpoint nor for the stop rule (see "Decisions"). The 1280x736 run was still improving by 0.0005 per 1000 steps at its end; the other two stopped on the 25 % / 1500-step age rule (two evals without a new best), with the near-flat scores within the checkpoint noise (+-0.003 in the EMA evals, the old +-0.02 swings of the raw pilot evals are gone).

## Comparison on 0019 (plan step 3)

Rows: `control` = the 640x352 fine-tune (best EMA), `r960`, `r1280` = the fine-tunes at their size, `pilot` = `Depth-HKM26.1.4` (640x352), `zs960` / `zs1280` = the pilot zero-shot at that size.

### AbsRel per band, all labelled pixels (n = 117 M label pixels over the 583 frames; fail = frames with delta1 < 0.5)

| model | 0-3 | 3-6 | 6-10 | 10-20 | 20-30 | 0-30 | 6-30 | fail % |
|---|---|---|---|---|---|---|---|---|
| control 640x352 | 0.057 | 0.082 | 0.136 | 0.199 | 0.267 | 0.076 | 0.151 | 1.9 |
| **r960** | 0.065 | 0.074 | 0.114 | 0.182 | 0.274 | 0.075 | 0.130 | 1.5 |
| **r1280** | 0.077 | 0.072 | 0.119 | 0.197 | 0.278 | 0.082 | 0.137 | 1.5 |
| pilot 640x352 | 0.072 | 0.078 | 0.119 | 0.179 | 0.254 | 0.080 | 0.133 | 1.7 |

Pixel counts per band (all subsets use the same frames): 64.1 M / 40.9 M / 9.5 M / 2.4 M / 0.16 M for 0-3 / 3-6 / 6-10 / 10-20 / 20-30 m. The far bands rest on few pixels (LiDAR labels stop at about 8 m for direct records; 10-30 m come from accumulation).

### Paired difference vs the control (model - control; 95 % CI of a paired block bootstrap, blocks of 10 consecutive evaluated frames, 2000 resamples; * = CI excludes 0; negative = better than the control)

| subset | model | 0-3 | 3-6 | 6-10 | 10-20 | 20-30 | 6-30 |
|---|---|---|---|---|---|---|---|
| all | r960 | +0.008 [-0.009, +0.012] | -0.008 [-0.014, -0.005]* | -0.022 [-0.028, -0.016]* | -0.017 [-0.021, -0.012]* | +0.006 [-0.000, +0.014] | -0.021 [-0.026, -0.015]* |
| all | r1280 | +0.020 [+0.006, +0.024]* | -0.010 [-0.019, -0.007]* | -0.017 [-0.022, -0.012]* | -0.002 [-0.006, +0.002] | +0.011 [+0.002, +0.021]* | -0.014 [-0.018, -0.009]* |
| all | pilot | +0.015 [-0.000, +0.019] | -0.004 [-0.009, +0.001] | -0.017 [-0.024, -0.011]* | -0.020 [-0.025, -0.014]* | -0.013 [-0.020, -0.007]* | -0.018 [-0.023, -0.012]* |
| edge | r960 | +0.060 [+0.014, +0.089]* | +0.025 [-0.005, +0.066] | -0.002 [-0.014, +0.018] | -0.011 [-0.019, -0.003]* | +0.009 [-0.011, +0.031] | -0.003 [-0.012, +0.007] |
| edge | r1280 | +0.077 [-0.011, +0.107] | +0.009 [-0.013, +0.026] | -0.018 [-0.034, +0.005] | -0.002 [-0.010, +0.007] | +0.006 [-0.022, +0.039] | -0.010 [-0.023, +0.006] |
| thin | r960 | +0.064 [+0.030, +0.100]* | -0.012 [-0.036, +0.009] | -0.015 [-0.026, -0.001]* | -0.011 [-0.017, -0.005]* | +0.016 [+0.004, +0.028]* | -0.011 [-0.017, -0.003]* |
| thin | r1280 | +0.017 [-0.015, +0.049] | -0.008 [-0.035, +0.028] | -0.006 [-0.019, +0.009] | +0.014 [+0.003, +0.023]* | +0.011 [-0.006, +0.026] | +0.004 [-0.006, +0.013] |

Frame-failure rate (delta1 < 0.5): control 1.89 %, r960 1.55 % (diff -0.34 pp [-1.03, +0.35]), r1280 1.55 % (-0.34 pp [-0.86, 0.00]), pilot 1.72 %. The full 0-30 / 6-30 columns of every subset, the zero-shot rows and the pilot-as-reference table are in `d45/compare/tables.md` and `d45/compare-vs-pilot/tables.md` (in the latter the row called `control` is the 640 fine-tune).

Against the pilot as the reference (`compare-vs-pilot`, all pixels): r960 -0.007 [-0.012, -0.003]* at 0-3 m, -0.004* at 3-6 m, -0.005 / +0.003 (CI includes 0) at 6-10 / 10-20 m, +0.020* at 20-30 m; thin: +0.064* at 0-3 m, +0.015* at 10-20 m, +0.025* at 20-30 m. r1280: +0.005* / -0.006* / 0.000 / +0.018* / +0.024* at the five bands.

### Edge band (label pixels within 2 px of the 640x360 label grid = 4 px at 1280 width of a > 10 % depth jump between labelled neighbours; 233 k pixels, 0.2 % of the labels)

| model | 0-3 | 3-6 | 6-10 | 10-20 | 20-30 | 0-30 |
|---|---|---|---|---|---|---|
| control | 0.562 | 0.210 | 0.167 | 0.215 | 0.276 | 0.360 |
| r960 | 0.622 | 0.235 | 0.166 | 0.203 | 0.285 | 0.393 |
| r1280 | 0.639 | 0.218 | 0.149 | 0.213 | 0.282 | 0.394 |
| pilot | 0.606 | 0.227 | 0.166 | 0.195 | 0.260 | 0.382 |

Pixels (control): 102 k / 71 k / 34 k / 19 k / 7 k per band. Edge pixels are an order of magnitude worse than the rest (0.36 vs 0.075 pooled) and a higher resolution does not narrow it (0-3 m: worse, 6-10 m: r1280 -0.018, CI includes 0). Caveat: the labels at these pixels are the least reliable ones (LiDAR sparse and pose-accumulated, the 640x360 grid is coarser than the 1280 input), so part of the edge error is label error.

### Thin objects (Lab YOLO `Yolo26m-sem-HackEye26.1-48-1280.pt` class map of the 0019 frames, `yolo_classes.py`: D0 stored only mover / sky masks, so YOLO was run once on the 583 frames)

The taxonomy has no bollard class. Thin = `pole` (37) + `traffic-light` (39) + `traffic-light pedestrians` (40) + `traffic-sign` (41); `sidewalk-obstacle` (35) and `sign` (34) are extra rows, not part of the slice.

| class | label pixels (0-30 m) | control | r960 | r1280 | pilot |
|---|---|---|---|---|---|
| **thin (all four)** | 256,380 | 0.315 | 0.340 | 0.322 | 0.312 |
| pole | 244,028 | 0.298 | 0.326 | 0.306 | 0.295 |
| traffic-sign | 12,349 | 0.664 | 0.615 | 0.645 | 0.642 |
| traffic-light | 3 | - | - | - | - |
| traffic-light pedestrians | 0 | - | - | - | - |
| sidewalk-obstacle (extra) | 88,406 | 0.083 | 0.085 | 0.084 | 0.092 |
| sign (extra) | 54,456 | 0.194 | 0.221 | 0.197 | 0.201 |

Thin per band (control / r960 / r1280 / pilot): 0-3 m 0.331 / 0.395 / 0.348 / 0.331 (123 k px), 3-6 m 0.318 / 0.306 / 0.310 / 0.328 (59 k), 6-10 m 0.307 / 0.292 / 0.301 / 0.290 (37 k), 10-20 m 0.266 / 0.255 / 0.280 / 0.241 (30 k), 20-30 m 0.264 / 0.280 / 0.275 / 0.255 (6 k). **The slice is poles (95 % of the pixels).** The traffic-light classes are absent from the LiDAR labels (3 and 0 pixels): traffic lights are too small / too high for the sparse labels, so the thin-slice gain a higher resolution should give for them cannot be measured on 0019. Thin pixels are 2-3 times worse than the average at every resolution (0.31-0.34 vs 0.076); a higher resolution does not change that.

### SANPO val (side column, zero conditioning, all-band AbsRel; 120 frames per kind)

| model | chest | head | synthetic |
|---|---|---|---|
| control 640x352 | 0.232 | 0.582 | 0.234 |
| r960 | 0.296 | 0.580 | 0.252 |
| r1280 | 0.277 | 0.584 | 0.248 |
| pilot | 0.294 | 0.633 | 0.274 |

The control is the best on SANPO chest / synthetic (its extra 640-wide training moved it towards the SANPO labels while it moved away from the iPhone far range); the head camera is unchanged. SANPO frames come at their own geometry and are only a side check.

## Export (plan step 4): `a14/`

| package | size | shapes (W,H) | out_wh | params M | GMACs |
|---|---|---|---|---|---|
| `Depth-HKM26.1.5-fastvit-640x352-fp16.mlpackage` | 17.4 MB | 640x352, 352x640 | 160x88, 88x160 | 8.68 | 8.45 |
| `Depth-HKM26.1.5-fastvit-640x352-int8.mlpackage` | 8.9 MB | same | same | 8.68 | 8.45 |
| `Depth-HKM26.1.5-fastvit-960x544-fp16.mlpackage` | 17.4 MB | 960x544, 544x960 | 240x136, 136x240 | 8.68 | 19.58 |
| `Depth-HKM26.1.5-fastvit-960x544-int8.mlpackage` | 8.9 MB | same | same | 8.68 | 19.58 |
| `Depth-HKM26.1.5-fastvit-1280x736-fp16.mlpackage` | 17.4 MB | 1280x736, 736x1280 | 320x184, 184x320 | 8.68 | 35.31 |
| `Depth-HKM26.1.5-fastvit-1280x736-int8.mlpackage` | 8.9 MB | same | same | 8.68 | 35.31 |

Plus `manifest.json` (same fields as the D4 prep: package, cand, label, precision, shapes [W,H], out_wh, params_M, gmacs, size_mb, ref, license), `export_report.json` and `ref/Depth-HKM26.1.5-fastvit-<W>x<H>.npz` (a real 0019 frame, cond0 / cond1, fp32 reference outputs). The 25 untrained `DepthCand-HKM26.1.4-*` packages, their refs, the old manifest / report and `MAC_PROMPT.txt` were deleted first (timings are in HackEye `Apple/memory/a14_depth_candidates.md`).

Input / output signature **unchanged**: `image` (RGB ImageType, enumerated landscape + portrait), `cond` (MultiArray float32 [1, 4]), output `depth`. **Changed inside:** the ImageType has scale 1 and the per-channel bias -255 x mean (the pixel range of `image` is still 0..255), so a Swift caller needs no change.

Op histogram of the FastViT package (640x352 fp16; the other sizes are identical):

| | const | conv | add | gelu | relu | mul | sub | linear | cast | split | reshape | upsample | exp | total |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| before (HKM26.1.4 untrained) | 511 | 66 | 21 | 18 | 5 | 5 | 1 | 4 | 1 | 3 | 0 (6 expand_dims) | 3 | 1 | 645 |
| after (HKM26.1.5) | 526 | 70 | 22 | 18 | 5 | 3 | 0 | 0 | 1 | 3 | 1 | 3 | 1 | 653 |

- Image path: `sub` + `mul` of the normalisation gone; what is left is one `add` (the per-channel mean bias of the ImageType). The 1 / (255 std_c) factor is folded into the first conv (exact, zero padding included). The mean cannot be folded into the conv bias without changing the border pixels, and an ImageType scale would be a `mul`, so scale is 1.
- `cond` path: the 4 `linear` are 1x1 convs on (1, C, 1, 1) tensors (`conv` 66 -> 70, 6 `expand_dims` -> 1 `reshape` of `cond`). The 3 `mul` left are the FiLM scalings (x * (1 + gamma)), which are on the large feature maps and meant to be on the ANE.
- The one `cast` is the fp32 -> fp16 of the `cond` input. It stays because the Swift `bench()` feeds a float32 MLMultiArray; an fp16 `cond` input (iOS 16) would remove it but changes the input type (decision for Opus after run 2 shows whether those two small ops still matter).
- Parity of the rewritten graph (PyTorch, CPU): ANE form vs training form, cond zeros and a real cond, relative error max 2.7e-6 / 2.9e-6 (640), 5.7e-6 (960), 2.7e-6 (1280); median ~1e-7 to 8e-7 (limit 1e-3). fp16-simulated vs fp32: median 3.7e-4 / 1.3e-3 / 3.5e-4 at 640 / 960 / 1280; INT8-weight round trip vs fp32: median 0.49 % / 0.80 % / 0.87 % (the Mac measures the real Core ML numbers).
- Both INT8 and fp16 packages are 653 ops; INT8 has 62 `constexpr_affine_dequantize`.

## Decisions and rules

- **Early-stop with `--init`:** the step-0 eval of the starting weights is logged but is neither the baseline of the stop rule nor a candidate for `best.pt`. A pilot best that was picked among noisy evals (and a different input size) would otherwise never be beaten and the runs would stop at 2000 steps with no fine-tuned checkpoint. The rule (patience 4 evals / 25 % of the steps) itself is unchanged.
- **Comparison reference:** the plan's control is the 640x352 fine-tune. Because it lost far-range accuracy against the pilot, the pilot is reported as a second reference (`compare-vs-pilot`). The pick rule of plan step 6 refers to the control.
- **Pick rule, accuracy half (for Opus after the A14 timing):** 960x544 beats the control with CIs excluding 0 at 6-10 and 10-20 m and in the thin slice at 6-10 / 10-20 m, but it is worse (CI excludes 0) at 0-3 m on the thin slice and the edge band and at 20-30 m on the thin slice, so the "without being worse elsewhere" clause is open; 1280x736 beats the control only at 3-6 / 6-10 m, is worse at 0-3 m and 20-30 m, and beats the pilot only at 3-6 m, so on accuracy it does not justify its 4x cost. The accuracy gain of 960 is 0.02 AbsRel at 6-20 m against a control that is itself 0.02 worse than the pilot there.
- **Not decided here:** the resolution pick and the full release run (plan step 6).

## Pipeline bugs found and fixed

| Bug | Fix |
|---|---|
| **Host RAM OOM** (kernel `global_oom`, exit 137, no `[train] done`, wrapper `rc=0`) killed the 960x544 run at step 1000 and the 1280x736 run at step 0 on the 30 GiB host: the DataLoader's 10 workers x prefetch 4 batches of 24 samples sit in shared memory, 0.33 GB (960) / 0.58 GB (1280) per batch = 13-23 GB shm plus the eval sets and the main process (about 5.9 GB anon + 13.9 GB shm at the kill, right after an eval) | `train_student.py --workers / --prefetch`; `run_d45.sh` uses 10 x 4 / 6 x 2 / 6 x 1 at 640 / 960 / 1280 wide: shared memory about 6 GB, >= 12 GiB RAM available through the evals (sampled at 3 s: minimum 12.2 GiB available over the 960 run). Both runs were restarted from scratch (nothing was lost: they had no checkpoint worth keeping). Rule of thumb: loader batches in flight (workers x prefetch x batch x pixels x ~26 B) must stay under about 8 GB |
| `evaluate_student` kept the predictions loop inline | split into `predict_frames` (a generator), reused by `compare_resolution.py` (the numbers of `evaluate_student` are unchanged: control at 640x352 reproduces the pilot's 0.072 / 0.078 / 0.119 / 0.179 / 0.254) |
| An exited-container wait loop would have matched itself | none used; waits are on the log file |

## Known issues / possible follow-ups

- The 640x352 control is worse than the pilot at 6-30 m (0.151 vs 0.133). The fine-tune recipe (fresh AdamW, LR x0.3, EMA) does not recover the pilot's far-range quality in 3000-5000 steps; the pilot's 0.1121 may have been a lucky eval (the pilot evals swung +-0.02). A release run with the full 40 000-step schedule (plan step 6) will show whether the far-range loss is real.
- 960x544 and 1280x736 lose at 0-3 m (0.065 / 0.077 vs 0.057 for the control). Possible causes: receptive field and the near-ground texture; LiDAR near labels at 4 px edge scale; the first 1000 steps at a new size dominate the 960 run (its best is step 1000, the run drifts afterwards, within noise).
- The thin-object slice is poles only; traffic lights are unmeasurable on 0019 (3 pixels), and signs are 5 % of the pixels. A real thin-object test needs labels the LiDAR does not give (a high-resolution annotated set); this study does not settle whether a higher resolution helps thin objects.
- Edge-band numbers include label error; 640x360 labels cannot show a resolution gain at 4 px at 1280.
- One walk (0019, 583 frames, 1-in-3 of one recording): CIs are over frames of one scene (blocks of 10 frames), not over scenes.
- A14 timing, the remaining ANE placement of the single `add` / `cast`, and Core ML parity: pending run 2.
