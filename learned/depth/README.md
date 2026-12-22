# depth (HKM26.1): phone depth labels from accumulated iPhone LiDAR

Plan: [`../docs/plans/HKM26.1-depth.md`](../docs/plans/HKM26.1-depth.md). D0 results and gate tables: [`../docs/plans/HKM26.1-D0-results.md`](../docs/plans/HKM26.1-D0-results.md).
D0 turns the four iPhone chest walks (`~/media/hackeye/Chest-{left-0014,right-0018,right-0019,right-0021}`) into per-frame metric depth
labels at 640x360. 0014 + 0018 train, 0019 validation, 0021 test (labels exist for 0021, but no threshold is tuned on it).

## What

| File | Role |
|---|---|
| `build_labels.py` | stage driver: `frames`, `pose`, `accumulate` (labels or `--heldout`), `gate`, `all` |
| `geom.py` | camera frame, q -> camera rotation, LiDAR cleaning (flying pixels), normals, back-projection, z-buffer |
| `pose.py` | 6-DoF metric pose per LiDAR frame (scan-to-map ICP + LiDAR-scaled visual rays + smoothing + drift report) |
| `accumulate.py` | 5 cm voxel map of the static points of [t-5 s, t+25 s], rendering with hidden-point rejection, tiers, held-out test, gate, overlays |
| `config.json` | every threshold of D0 (one file, no constants in the code) |
| `bench.py`, `bench_metrics.py`, `da3metric.py` | D1 benchmark: score depth models against the labels (per band / tier, oracle alignments, runtime plane anchor); metric code (CPU-tested); DA3METRIC-LARGE wrapper |
| `run.sh` | `hackeye-rnd` container: `/media` ro, `/depth` rw (`~/media/hackeye-models/learned/depth`), `/base-models` ro, `/hackeye-models` ro, RnD `/rnd` ro; GPU only for the YOLO stage (`DEPTH_GPU=0` otherwise) |
| `train_teacher.py`, `teacher_data.py`, `teacher_geom.py`, `teacher_losses.py`, `teacher.json`, `diag_sanpo.py` | D2 teacher fine-tune (iPhone labels + SANPO), the early-stop rule, evaluation, the SANPO head / chest diagnosis |
| `train_student.py`, `student_losses.py`, `student.json`, `student_report.py`, `run_pilots.sh`, `student.py`, `export_student.py` | D4 student: candidates, training / evaluation, curves, the resumable pilot chain, the A14 export |
| `pseudo_label.py`, `pseudo_io.py`, `pseudo_check.py`, `pseudo.json` | D3 pseudo-label corpus: teacher depth + flip-TTA uncertainty for iPhone 0014 / 0018 / 0019, SANPO, Vistas; encoding, manifest, verification |
| `tests/` | CPU tests, run by `learned/test.sh depth` |

## How

```
learned/depth/run.sh build_labels.py frames     [--rec NAME ...]   # ~25 fps (GPU, YOLO) : 1280x720 JPEG q95, raw LiDAR, mover + sky masks
DEPTH_GPU=0 learned/depth/run.sh build_labels.py pose       --rec NAME --force   # 15-25 fps
DEPTH_GPU=0 learned/depth/run.sh build_labels.py accumulate --rec NAME --heldout # the gate test (every 15th frame)
DEPTH_GPU=0 learned/depth/run.sh build_labels.py accumulate --rec NAME           # labels for every frame, ~20 fps on 11 cores
DEPTH_GPU=0 learned/depth/run.sh build_labels.py gate                            # tables -> /depth/gate_icp.json, overlays
learned/test.sh depth                                                            # unit tests
```

Data layout (`/depth/<rec>/`): `meta.npz` (per kept frame: LiDAR record, video frame, t, K at 1280x720, LiDAR K, q-based rotation,
up in the camera), `lidar_raw.npy` (n, 180, 320) float16 metres, `masks.npy` (packed mover + sky bits at 640x360), `rgb/NNNNNN.jpg`,
`pose.npz` (T, R, per-pass chains), `pose_icp.npz` (raw chain of both passes, the cache of `pose`), `pose_vo.npz` (pass A), `pose_report.json`, `heldout_icp.npz`, `labels/blk_*.npz`, `overlays/*.png`. Loading the labels: `accumulate.iter_label_blocks(dir)` (one block at a time; a recording does not fit in memory) or `load_label_frames(dir, ids)` give
`depth_cm` u16 (0 = none), `tier` u8 (0 none / 1 direct / 2 accumulated), `views` (observation count), `meas` (nearest measuring distance,
0.1 m units), `sig` (random-walk pose sigma between the frame and the voxel's views, cm), all (n, 360, 640), plus `ids`.

D1 (benchmark, results in [`../docs/plans/HKM26.1-D1-results.md`](../docs/plans/HKM26.1-D1-results.md)):

```
learned/depth/run.sh bench.py prepare                  # sample frames (0014 every 12th, 0018 every 6th, 0019 + 0021 every 3rd), cache labels + the Lab's class grids
learned/depth/run.sh bench.py run da2 da3s da3b da3m uni zip   # per-frame sums -> /depth/bench/results/<rec>__<model>-<input>.npz
learned/depth/run.sh bench.py time                     # GPU ms per frame, alone on the GPU
DEPTH_GPU=0 learned/depth/run.sh bench.py report       # /depth/bench/report.md, summary.md, report.json
# SANPO baseline (tflite, CPU only, no GPU context, no plane anchor; ai-edge-litert is pip-installed per run, the image is unchanged):
DEPTH_GPU=0 DEPTH_PIP="--no-deps ai-edge-litert" learned/depth/run.sh bench.py prepare --no-grids
BENCH_CPU=1 DEPTH_GPU=0 DEPTH_PIP="--no-deps ai-edge-litert" learned/depth/run.sh bench.py run sanpo
learned/depth/run.sh bench.py clean                    # remove the label caches (results stay)
```

### Pipeline

1. **Frames.** LiDAR records are matched to the nearest video frame by `frame_t` (all within 0.0 ms: the records carry the synchronised
   video time). ffmpeg decodes the 4K HEVC and scales to 1280x720 (area); the Lab's segmentation model
   (`Yolo26m-sem-HackEye26.1-48-1280.pt`, letterboxed 1280x736, INTER_AREA) gives mover classes (`resolve_class_ids(collision.json).items["moving"]`:
   animal, person, rider, vehicle; dilated 6 px) and sky (`nature sky`, 2 px). LiDAR `K` x 12 equals the video `K` per frame
   (checked on all four), so depth pixels map to video pixels by scale alone.
2. **LiDAR cleaning.** A pixel is removed when it differs from an 8-neighbour by more than max(10 cm, 6 % of its depth) (the
   interpolated depth map bridges a step by flying pixels), dilated by 1 px; isolated pixels, depth under 0.3 m or over 8 m go too.
3. **Pose.** Attitude: CoreMotion's `q` disagrees with its own gyro by degrees over seconds, so the camera attitude is a complementary
   filter (`geom.fused_attitude`: gyro integrated, pulled to `q` with tau 20 s), read 35 ms before the frame time (fitted on 0014 + 0018 by
   the ICP residual; depth records are stamped one video frame, 33.3 ms, before their paired frame). Two passes (`pose.run_icp_chain`):
   - pass A ("vo"): attitude fixed; translation from the visual rays: Harris corners on valid static LiDAR pixels (3D from the LiDAR)
     tracked by LK into the next frame, each a ray constraint on the camera position (the geometry has nothing along the walk on a bare
     floor, the texture does); geometry weak. Noisy per frame, but its travel matches the GPS (60 s displacement ratio 1.01-1.02).
   - pass B ("joint"): the same rays plus a stronger point-to-plane term against the last 12 frames and a per-frame attitude correction
     (prior 0.5 deg, box +-12 deg); the step along the walk is held to pass A's speed (window 2 s, sigma 1 mm: `along_from_visual`).
     **B is the pose the labels use.** Its attitude corrections are large (median 4-13 deg) and tilt the map frame against gravity
     (harmless for camera-frame depth).
   Weak constant-velocity prior, ZUPT, then a sparse least squares smoothing (anisotropic step weights, 60 s GPS displacement anchors, weak by design).
   `pose --force` reuses `pose_vo.npz` unless `--redo-vo`.
4. **Accumulation.** For each frame the static points of [t-5 s, t+25 s] are reduced to one entry per frame and 5 cm voxel, then merged.
   A voxel keeps views, mean position, summed normal, nearest range and mean pose variance; it is kept when at least 2 views agree within
   max(3 cm, 1.5 % of range).
5. **Projection.** Voxels are drawn as square patches of their projected size (the voxel normal gives the depth across the patch) into a
   640x360 min-depth z-buffer. Tier 1 = the frame's own cleaned LiDAR; tier 2 = accumulated, only where there is no direct label,
   outside the mover / sky masks, and not rejected as hidden: (a) the frame's own raw LiDAR has a nearer surface within 3 label pixels
   (margin 10 cm + 3 %), (b) the rendered map itself has a pixel at 1 px distance nearer by more than 30 cm + 10 %. DA3METRIC-LARGE
   as a second occluder was **not used**.
6. **Curation** (`build_labels.py curate`): every 3rd frame is scored (map of the sources >= 3 s away vs its own LiDAR at 2-8 m, non-floor and floor pixels), scores are pooled over +-1 s, and tier-2 labels are kept only on frames whose non-floor median |AbsRel| <= 3 % and p90 <= 10 % (floor pixels decide when the window has under 300 non-floor pixels). Invalid frames keep only tier 1. Per-frame `valid` and `score_*` arrays are in every label block. Kept: 51 / 75 / 95 / 60 % of the frames of 0014 / 0018 / 0019 / 0021.
7. **Gate** (`accumulate --heldout`): for every 15th frame the same map is rendered without the sources within +-0.5 s (and a second
   time without +-3 s) and compared with the frame's own direct LiDAR at 2-6 m (cleaned, no movers / sky, same hidden-point rejection).
   Far agreement: two maps from disjoint 2-s time bins compared pixel by pixel.

## Results and notes

See [`../docs/plans/HKM26.1-D0-results.md`](../docs/plans/HKM26.1-D0-results.md) for the tables.

Known limits (read before using the labels; numbers in the results document):

- **Curated labels:** tier-2 labels only on valid frames (see 6); the curated gate numbers are partly circular (the same test selects and judges). Residual travel bias (upper bound): 0.06-0.54 m at 10 m, 0.12-1.09 m at 20 m. Unexplained 4-13 deg attitude corrections, the first 300 frames of 0018 and the 3 s baseline of gate (b) are known issues (results document).
- **Before curation, gates (a) and (b) do not pass everywhere.** Travel vs GPS: 0019 pass; 0014, 0018, 0021 miss narrowly (0.946-1.041 median). Non-floor long-baseline
  held-out: 0019 pass; 0014, 0018, 0021 fail on a few episodes (0018's first 20 s in a glass doorway; 0014 six short episodes, one at the end).
  The ordered fallback (pycolmap) fragmented and its LiDAR-fitted scale disagreed with the GPS by 25 %; DA3 poses were not run.
- Gate (b) at the specified 5 s baseline has no pixels (LiDAR range 8 m), it is run at 3 s.
- The map is in LiDAR metres. The DA3 reference of 0014 assumes a 1.28 m camera height, the LiDAR measures 1.35 m (5.5 %).
- `tier 2` at 10-20 m covers 1.9-2.4 % of the pixels, at 20-30 m 0.02-0.26 %: geometry-bound.
- The z-buffer returns the mean of the nearest cluster (3 % gap); the old single-minimum rendering was 1.2 % too near.
- The attitude time offset (-35 ms) and tau (20 s) are fitted constants; another phone or iOS version needs a refit.
- Not used: DA3METRIC-LARGE as a second occluder.

## D2: teacher fine-tune (HKM26.1.2)

Results, ablation, gate and the SANPO head diagnosis: [`../docs/plans/HKM26.1-D2-results.md`](../docs/plans/HKM26.1-D2-results.md). Release candidate `Depth-Teacher-HKM26.1.2-504.pt` in `~/media/hackeye-models/learned/depth/teacher/`.

```
learned/depth/run.sh train_teacher.py cache                        # label cache of 0014 / 0018 (train, every 2nd frame) + the D1 frames of 0019 / 0021 + the SANPO index (CPU work, minutes)
learned/depth/run.sh train_teacher.py eval --ckpt raw --sets 0019 sanpo train --tag raw    # raw teacher; must print the D1 numbers
DEPTH_NAME=d2-B nohup learned/depth/run.sh train_teacher.py train --arm B > teacher/B.log 2>&1 &    # A = iPhone only, B = iPhone + SANPO
learned/depth/run.sh train_teacher.py report                       # curves of both arms -> teacher/report.md, curves.png
learned/depth/run.sh train_teacher.py test --arm B                 # 0021 (test, once) + 0019 with the arm's best.pt
learned/depth/run.sh diag_sanpo.py run && DEPTH_GPU=0 learned/depth/run.sh diag_sanpo.py report    # head vs chest diagnosis -> teacher/diag/report.md
```

- Everything is in `teacher.json` (recipe, label rules, mixing per arm under `arms`, augmentation, loss weights, selection rule, stop rule). SANPO is mounted read-only at `/sanpo` by `run.sh` and never copied; `DEPTH_NAME` names the container for detached runs.
- Training predicts log canonical depth; labels are `ln(depth_m * 300 / f)` with the f of the augmented sample (`teacher_geom.py`: crop / flip / roll / pitch homographies with K and the per-pixel z' of a rotation). The identity geometry is the exact DA3 resize path, and the evaluation uses the package forward, so step 0 reproduces D1.
- Labels: tier 1 everywhere; tier 2 only on valid frames at >= 3 m, weighted by observations and pose sigma. SANPO real depth >= 79.5 m is invalid. SANPO val = ~5 % of the sessions by md5 of the session id.
- Selection (`teacher.json` `select`): 0019 AbsRel pooled over 6-20 m, with a penalty for each near band (0-3, 3-6 m) above the raw teacher. 0021 is only touched by `test`.
- Early stop (learned/README.md training rule): `train_teacher.stop_reason` (3 evals without a new best, or the best older than 20 % of the planned steps, or 3 consecutive worse evals; the raw weights at step 0 count), reason in `log.jsonl`. D4 reuses it.
- Checkpoints: `teacher/<arm>/{best,last}.pt` (fp32 state dicts; `best` = lowest selection score, `last` has the optimizer while the run lives and is stripped at the end), the release candidate is B's best renamed. LoRA (`model.lora_rank`) is implemented and tested but was not needed.
- Known limits: far range (6-20 m) gate missed; the selection set is one walk (checkpoint noise 0.01-0.03); portrait input untrained; SANPO real depth has its own scale bias per camera. Details in the results document.

## D4 prep: student candidates and the A14 timing kit (HKM26.1.4)

Details, tables and the Mac prompt: [`../docs/plans/HKM26.1-D4-prep.md`](../docs/plans/HKM26.1-D4-prep.md).

```
DEPTH_GPU=0 DEPTH_PIP=coremltools learned/depth/run.sh export_student.py [--cands zip10 zip15 zip20 fastvit da3s] [--sizes 512x288] [--out /depth/a14]   # 25 packages -> ~/media/hackeye-models/learned/depth/a14/
learned/depth/run.sh train_student.py selftest --cand zip15                    # one synthetic step of every loss (CPU); also: plan, train, eval
# training: see "D4: student training" below
```

- `student.py`: ZipDepth-NPU x1.0 / 1.5 / 2.0 (architecture only, MIT; its weights are not used), DA3-SMALL ViT-S + DPT depth branch (fixed size per package, loads DA3-SMALL), FastViT-S12 + FPN. Output log canonical depth, optional FiLM conditioning on camera height / pitch (`cond_features`).
- `export_student.py`: fp16 and INT8-weights mlprograms (enumerated landscape + portrait for the CNNs), PyTorch-side checks, spec checks, `ref/*.npz` for the on-device parity. **Core ML does not predict on Linux**: the parity check runs on the Mac (prompt step 5).
- `train_student.py` + `student_losses.py` + `student.json`: Laplacian NLL to the D3 pseudo-labels (TTA uncertainty), LiDAR / SANPO labels, gradient, temporal (D0 poses) and SSI losses, +-20 deg pitch and FOV augmentation, `train_teacher.stop_reason` as the early stop, `--no-teacher` control run. Reads the D3 manifest (`pseudo_io.py`).

## D4: student training (HKM26.1.4)

Results (pilot tables vs the teacher and vs today's Lab DA2 + plane, control run, curves, known issues): [`../docs/plans/HKM26.1-D4-results.md`](../docs/plans/HKM26.1-D4-results.md). Checkpoints: `~/media/hackeye-models/learned/depth/student/Depth-HKM26.1.4-<arch>-<res>[-noteacher].pt` (only the best per run), run directories (`log.jsonl`, `config.json`, `eval_*.json`), logs and `report.md` / `curves.png` next to them.

```
learned/depth/run_pilots.sh [<cand>:<WxH>[+nt] ...]        # resumable chain, default fastvit:640x352 da3s:448x252; +nt = the --no-teacher control run; relaunch after a pause
DEPTH_NAME=d4-x nohup learned/depth/run.sh train_student.py train --cand da3s --size 448x252 [--no-teacher] [--resume] > student/x.log 2>&1 &
learned/depth/run.sh train_student.py eval --ckpt /depth/student/Depth-HKM26.1.4-da3s-448x252.pt --sets 0019 sanpo [--no-cond] [--sanpo-height] --out x.json   # 0021 only for the final pick
learned/depth/run.sh student_report.py [run ...]            # student/report.md + curves.png
```

- Data rules decided in D4 (`student.json`, `train_student.batch_loss`): LiDAR tier 1 / 2 at weight 3 (+ teacher pseudo-label with the Laplacian NLL on the pixels without LiDAR); SANPO chest and synthetic: the GT is the truth (teacher agrees to ~0 in ln), the teacher fills only where the GT is invalid; **SANPO head**: GT at weight 0.3 and only on pixels where |ln teacher/GT| <= 0.3 (71 % of the pixels), the teacher is not used where a head GT exists; Vistas: SSI only. `--no-teacher`: no pseudo-labels, no Vistas, no unlabeled iPhone frames, LiDAR : SANPO ratio as in the main run, head GT at low weight without the agreement filter.
- The temporal-pair frames go through the same forward as the batch (the global-context BatchNorm of the ZipDepth blocks fails on a lone sample). The loader sets one BLAS / OpenMP / OpenCV thread per process (without it 10 workers spin ~12 threads each: load average 60, GPU half idle, 0.7 s/step; now 0.37 s/step for FastViT at batch 24, 0.2-0.3 s/step for DA3-S at batch 16).
- Stop rule: patience 4 evals / 25 % of the planned steps (the README rule; `student.json` was 3 / 20 % until the pilots).
- Evaluation: `evaluate_student` = the D1 / D2 metric code on the 583 frames of 0019 (tiers 1 + 2) at the student's input size, IMU pitch + chest height as conditioning; SANPO val (5 % held-out sessions, 120 frames per kind) with zero conditioning (`--sanpo-height`: kind height, pitch 0). The people / vehicle pixel breakdown of the plan is not implemented.
- Canonical depth is defined at the student's own input width (f of the network input / 300): the runtime must de-canonicalise with the focal at the model's input size.

## D4 resolution study and ANE-clean export (HKM26.1.5)

Plan: [`../docs/plans/HKM26.1-D4-resolution.md`](../docs/plans/HKM26.1-D4-resolution.md); results, tables, CIs, decisions, known issues: [`../docs/plans/HKM26.1-D4-resolution-results.md`](../docs/plans/HKM26.1-D4-resolution-results.md). Checkpoints (best EMA of each run): `~/media/hackeye-models/learned/depth/student/Depth-HKM26.1.5-fastvit-<W>x<H>.pt`; run directories `student/fastvit-<W>x<H>-ft/`; comparison `student/d45/compare/`; Core ML packages `a14/`.

```
learned/depth/run.sh train_student.py eval --ckpt /depth/student/Depth-HKM26.1.4-fastvit-640x352.pt --size 960x544 --sets 0019 sanpo    # zero-shot at another size (conv nets)
nohup learned/depth/run_d45.sh [640x352 960x544 1280x736] > ~/media/hackeye-models/learned/depth/student/d45.log 2>&1 &              # the three fine-tunes, resumable, waits for VRAM
learned/depth/run.sh yolo_classes.py                                                                                               # Lab YOLO class map of the 0019 eval frames (once; /depth/yolo_classes_0019.npz)
learned/depth/run.sh compare_resolution.py --models control=<ckpt> r960=<ckpt> r1280=<ckpt> --out /depth/student/d45/compare        # per-band / edge / thin tables + paired block bootstrap vs the first model
DEPTH_GPU=0 DEPTH_PIP=coremltools learned/depth/run.sh export_student.py --trained --sizes 640x352 960x544 1280x736 --out /depth/a14   # Depth-HKM26.1.5-fastvit-<W>x<H>-{fp16,int8}.mlpackage
```

- New `train_student.py train` flags: `--init <ckpt>` (weights only, fresh optimiser and schedule, any input size for the conv nets), `--lr-scale` (0.3 for the fine-tunes), `--ema <decay>` (default `train.ema` in `student.json`, 0 = off; the EMA is what is evaluated and saved, `last.pt` also keeps the raw weights and the optimiser to resume), `--micro <n>` (micro-batch: gradient accumulation keeps the effective batch at `batch_size`), `--eval-every`, `--tag <suffix>` of the run directory. With `--init` the step-0 eval of the starting weights is logged but counts neither for `best.pt` nor for the stop rule.
- Recipe of the three runs (`run_d45.sh`): `--init` the pilot best, LR x0.3, 6000 steps, 300 warm-up, cosine, EMA 0.999, eval every 1000, patience 4 evals / 25 % steps, micro-batch 24 / 8 / 6 at 640 / 960 / 1280 wide.
- `compare_resolution.py`: every model scored at its own input size on 0019 (tiers 1 + 2); subsets `all`, `edge` (label pixels within 2 px of the 640x360 label grid = 4 px at 1280 width of a >10 % depth jump between labelled neighbours), `flat`, `thin` (Lab YOLO classes pole, traffic-light, traffic-light pedestrians, traffic-sign; the taxonomy has no bollard class), plus `sidewalk-obstacle` and `sign` as extra rows; paired block bootstrap (blocks of 10 evaluated frames, 2000 resamples, 95 % CI) of every model against the first.
- ANE-clean export (`student.FastViTFPN.fold_input_norm / cond_to_conv`, `export_student.py --trained`): the ImageType has scale 1 and the per-channel bias -255 * mean_c (one `add`), 1 / (255 std_c) is folded into the first conv (exact, zero padding included); the conditioning path is 1x1 convs on (1, C, 1, 1) tensors (no `linear`); the `cond` input is unchanged ((1, 4) float32, reshaped inside). No `sub` / `linear`, `mul` only as the 3 FiLM scalings, one `cast` (the fp32 `cond` input). PyTorch parity of the rewritten graph against the training form is asserted < 1e-3 (measured ~1e-5). The reference `ref/*.npz` holds a 0019 frame.

## D3: pseudo-label corpus (HKM26.1.2 teacher)

Results, counts, disk, throughput, TTA statistics, the 0019 sanity check: [`../docs/plans/HKM26.1-D3-results.md`](../docs/plans/HKM26.1-D3-results.md). Output: `~/media/hackeye-models/learned/depth/pseudo/`.

```
learned/depth/run.sh pseudo_label.py plan                                          # sample counts per source (CPU)
DEPTH_NAME=d3-pseudo nohup learned/depth/run.sh pseudo_label.py run > ~/media/hackeye-models/learned/depth/pseudo/run.log 2>&1 &   # resumable (finished chunks are skipped); --only iphone-0019 sanpo vistas
DEPTH_GPU=0 learned/depth/run.sh pseudo_label.py manifest                          # chunks -> pseudo/manifest.jsonl
DEPTH_GPU=0 learned/depth/run.sh train_teacher.py cache --rec 0019                 # the D2 label cache of 0019 the check compares to (delete teacher/cache afterwards)
learned/depth/run.sh pseudo_label.py check                                         # sanity, stats, overlays -> pseudo/check/{report.json, overlays/}
```

- **Sources** (`pseudo.json`): iPhone 0014 / 0018 (train) and 0019 (val), every 3rd video frame (10 fps) decoded from the .mov at 1280x720 (ffmpeg area scale, as D0), with and without a LiDAR record (`has_lidar_label`, `d0_id` = row in the D0 `meta.npz` / label blocks, -1 if none); frames without a D0 jpg are written to `pseudo/iphone/<rec>/rgb/<video frame>.jpg`. **0021 is never read.** SANPO: train sessions only (the D2 held-out sessions, `teacher_data.split_sanpo`, are excluded), real chest every 5th, real head every 10th, synthetic every 5th frame of the index, K from SANPO; the SANPO depth is indexed (`gt_root`/`gt_path`), never copied. Vistas train + val: 640 px wide, `relative_only`.
- **Teacher**: `Depth-Teacher-HKM26.1.2-504.pt`, the D2 forward (504 px network input, bf16 backbone, canonical depth x f / 300 with the f of the network input). Label = geometric mean of the plain and the horizontally flipped pass; uncertainty = |ln d - ln d_flip|. Vistas has no K: f is the iPhone's focal per pixel of the long side (903.5 / 1280) scaled to the image, so its metres are only meaningful up to scale (`relative_only`, `k_assumed`).
- **Encoding** (`pseudo_io.py`): depth u16 cm (0 invalid, clipped 1..65535), uncertainty u8 = round(|ln ratio| x 500) (saturates at 0.51); both lossless PNG inside `chunks/<source>-<NNNNN>.bin` (500 samples per chunk, byte offsets in the chunk `.json`, the "done" marker). Read with `pseudo_io.read_sample(root, manifest_row)` -> `(depth_cm, unc_u8)`; `decode_depth`, `decode_unc`.
- **Manifest** (`pseudo/manifest.jsonl`, one row per sample): `id, source (iphone|sanpo|vistas), split (train|val), session, frame, seq (order in the source: neighbours are the temporal pairs), t, camera, kind (iphone_chest|real_chest|real_head|synthetic|vistas), k [fx, fy, cx, cy] at k_wh (null for Vistas, `k_assumed` instead), pitch_deg (+ = looking down; iPhone from the IMU gravity, SANPO from the floor plane fitted into its GT depth, Vistas null), roll_deg, pitch_src, up_cam, relative_only, has_lidar_label, d0_rec, d0_id, rgb_root (depth|sanpo|vistas), rgb_path, gt_root, gt_path, bin, d_off, d_len, u_off, u_len, w, h, depth_med_m, unc_mean, unc_p90`. Roots: `depth` = `~/media/hackeye-models/learned/depth`, `sanpo`, `vistas` = the dataset directories. D0 poses exist for the LiDAR frames only (`d0_id >= 0`).
- Known limits: the labels are the teacher's, whose far range (6-20 m) missed the D2 gate; SANPO real depth has its own scale bias per camera (D2), so D4 compares the stored pseudo-label with the SANPO GT instead of trusting either; Vistas depth is relative.

## D4 release run and gate (HKM26.1.6)

Plan: [`../docs/plans/HKM26.1-D4-release.md`](../docs/plans/HKM26.1-D4-release.md); results (curves, 0021 gate, known issues): [`../docs/plans/HKM26.1-D4-release-results.md`](../docs/plans/HKM26.1-D4-release-results.md). Checkpoints `student/Depth-HKM26.1.6-fastvit-640x352-{combined,phone}.pt`; packages `release/{combined,phone}/`.

```
nohup learned/depth/run_release.sh > ~/media/hackeye-models/learned/depth/student/release.log 2>&1 &   # 640x352 from ImageNet, 40k cosine, EMA, selection = combined score
nohup learned/depth/run_phone.sh > ~/media/hackeye-models/learned/depth/student/phone.log 2>&1 &       # same, --stop-at 18000, band-only selection, per-eval EMA kept
learned/depth/run.sh train_teacher.py cache --rec 0021        # the 0021 label cache (CPU; removed after D2, needed for student eval on 0021)
learned/depth/run.sh train_student.py eval --ckpt /depth/student/Depth-HKM26.1.6-fastvit-640x352-<v>.pt --sets 0021 0019 sanpo --out /depth/release/eval-<v>.json
DEPTH_GPU=0 DEPTH_PIP=coremltools learned/depth/run.sh export_student.py --trained --sizes 640x352 --prefix Depth-HKM26.1.6 --ckpt-template /depth/student/Depth-HKM26.1.6-fastvit-{w}x{h}-<v>.pt --out /depth/release/<v>
```

- Selection score (`student.json` `select`): `(1 - w) * band + w * SANPO real-chest AbsRel`, `w = sanpo_weight = 0.5`, band = mean 0019 AbsRel at 0-3 / 3-6 / 6-10 / 10-20 m; `select.sanpo: null` or `--select-band-only` = the band score alone. Both parts are logged (`[eval N] score parts ...`, `log.jsonl` `parts`).
- New `train` flags: `--stop-at N` (ends the run after the eval at N, the cosine schedule stays that of `--steps`), `--no-early-stop`, `--fine-eval-every K --fine-eval-from S` (eval every K steps after S), `--keep-from S` (the EMA of every eval from S on as `ev_<step>.pt`), `--select-band-only`. `export_student.py --prefix` names the packages.
- Default mix now lidar 0.30, iphone_pseudo 0.15, sanpo_real_chest 0.20, sanpo_real_head 0.12, sanpo_synthetic 0.08, vistas 0.15.
- Result: both checkpoints fail the D4 gate at 0-3 m on 0021 (+26 % / +28 % against the teacher) and pass every other band and the DA2-S comparison.
