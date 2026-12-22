# HKM26.1 — phone depth model from iPhone LiDAR + GPS + IMU (plan, approved 2026-12-19)

> Renamed from HKM26.6 to HKM26.1 on 2026-12-20 (user: first version of the depth model); commits before this date say HKM26.6.

## Context
- Phones without LiDAR get distances from the monocular depth model (DA2-Metric-Outdoor-Small, ViT-S). It is the main cause of the bad no-LiDAR distances.
- The v26.5.15-18 sensor-loss series closed with nothing shipped: no ratio, rule or blend fixes a noisy depth model.
- Measured on the 4 phone walks with geometric pairing:

  | Case | Mean | Median |
  |---|---|---|
  | No LiDAR | 0.70 m | 0.40 m |
  | No LiDAR + no IMU | 2.00 m | 0.68 m |

- The error grows with distance: MAE 0.35-0.49 m at 0-3 m, up to 1.45 m at 10-20 m.

**Goal:** a phone depth model that is more accurate than DA2-small at every distance band and fits the frame budget.
- Production target is 10 fps, i.e. 100 ms per frame for everything; the proof of concept ran 6-7 fps.
- Depth may take at most ~25 ms median (30 ms p90) on the A14 (iPhone 12 Pro Max).

**Method:**
1. Turn the phone's own sensors into metric labels.
2. Fine-tune a large teacher on those labels.
3. Distil the teacher into a small phone model.

**Test recording:** Chest-right-iphone-0021, the walk with the most errors when LiDAR + GPS + IMU are off (LGI).
- Distance error: 2.92 m mean / 1.23 m median.
- Warnings: 28 of 49 missed; the ones given are 0.67 s late.
- 0021 is never used for training, label tuning or model selection.

## Media inventory (measured 2026-12-19)

| Source | Content | Use |
|---|---|---|
| 0014 (907 s), 0018 (405 s), 0019 (139 s), 0021 (294 s), all chest, iPhone 12 Pro Max | 4K 30 fps video, 52,314 frames; LiDAR 15 Hz 320x180 (26,314 frames), metres, own K per frame, **no confidence map**, 42-77 % pixel coverage, range median ~3 m, p99 6-7 m, max 9.5 m; IMU 100 Hz with attitude `q`; GPS 1 Hz, hAcc 4.4-5.7 m | 0014 + 0018 train, 0019 validation, 0021 test |
| `~/media/hackeye/reference/Chest-left-iphone-0014` | DA3-BASE multi-view reference: 900 keyframes, poses, depth, hindsight map | pose cross-check for 0014 |
| Lab runs (4 x c1) | YOLO seg grids at 6 fps; collision truth with all sensors (LiDAR + GPS + IMU) | mover masks, the event-level test |
| `~/media/hackeye-models/datasets/vistas-raw` | 18k train + 2k val street images, no depth | structure-only distillation for scene variety |
| `~/models` | DA2-S, DA3-S/B, **DA3METRIC-LARGE** (Apache-2.0, 0.35B), UniDepth-v2-S (CC BY-NC) | bar and teacher candidates |

- The GoPro library and the old student datasets are gone; no longer available.

## Research that shapes the design

| Finding | Source | How it applies here |
|---|---|---|
| Accumulated LiDAR becomes depth ground truth once motion is compensated, movers removed, and occlusion filtered (min-depth z-buffer, hidden-point removal, consistency checks) | Radar-camera completion arXiv 2106.02778; CARD arXiv 2605.05014; OctoSense arXiv 2606.27317 | D0 labels |
| The iPhone LiDAR prompt fails at long range; real-scene pseudo-GT plus an **edge/gradient loss** taught edges | Prompt Depth Anything arXiv 2412.14015 | gradient loss in D2/D4 |
| 78.8 % of metric-depth failures are **scale only**, with structure intact; known intrinsics help | "What the Averages Hide" arXiv 2611.20518 | per-frame scale-failure rate; canonical focal |
| Canonical camera space: depth × f/1000 makes metric depth independent of the camera | Metric3D v2 arXiv 2404.15506 | student output in canonical focal space (Android too) |
| DA3-Metric was itself trained by aligning a teacher to noisy sensors with RANSAC scale-shift; loss is depth + gradient + sky | DA3 arXiv 2511.10647 | teacher = DA3METRIC-LARGE |
| Small students distilled from foundation teachers can beat their teachers; global normalisation amplifies pseudo-label noise, so use local or no normalisation | Distill Any Depth arXiv 2502.19204 | D4 loss design |
| **ZipDepth**: 6.1M parameters, re-parameterisable encoder-decoder distilled from DA2-L, NPU variant, >240 FPS on the iPhone 12 ANE | arXiv 2607.08771 (ECCV 2026), github fabiotosi92/ZipDepth | student architecture candidate (license to check) |
| DA2-S Core ML takes 31.1 ms on the iPhone 12 Pro Max | apple/coreml-depth-anything-v2-small | today's cost bar |
| Low-rank or low-LR adaptation limits forgetting on small target sets; full fine-tuning overfits | WeSTAR arXiv 2511.14238 | D2 fine-tune regime |
| Heteroscedastic (Laplacian NLL) loss on noisy pseudo-labels | FSNet arXiv 2304.10719; SUB-Depth arXiv 2111.09692 | D4 uncertainty weighting |
| Temporal gradient-matching loss gives stable video depth without extra priors | Video Depth Anything arXiv 2501.12375 | D4 temporal loss (fights step-count flipping) |
| Ground-plane constraint from camera height, with rotation augmentation over pitch / roll | GroCo arXiv 2409.14850 | augmentation; runtime plane anchor kept |
| Velocity / IMU supervision gives metric scale to self-supervised depth | PackNet arXiv 1905.02693; DynaDepth arXiv 2207.04680 | fallback if far labels are thin |
| ViT INT8 post-training quantisation hurts depth; keep attention in fp16 or use quantisation-aware training | 2025 mobile depth reports | D4 export |
| Fine-tune recipe: encoder LR ~5e-6, decoder ~10x higher, SILog | DA2 paper and fine-tune reports | D2 hyperparameters |

## Phases

Code lives in HackEye-Models `learned/depth/`, on branch `HKM26.1`; models `Depth-HKM26.1.<minor>-<res>` (README naming); phases D0-D5 = minors 26.1.0-26.1.5 (D1 = 26.1.1, and so on). The Lab side lives in HackEye HKL26.5. Data goes to `~/media/hackeye-models/learned/depth/`. Tools run in the `hackeye-rnd` image via a `run.sh` copied from `learned/student/run.sh`. Each phase is done by a Sonnet worker; Opus reviews each gate.

### D0: metric labels from accumulated LiDAR (CPU + YOLO masks on GPU)
1. **Frames.**
   - Pick video frames (from `frame_t`) that have a LiDAR record within 35 ms (`LidarReader.at_video_t`), about 26k frames.
   - Decode at 1280x720 with K scaled; store gravity and `q`.
   - Template: the decode + LiDAR loops in `RnD/tools/domain_gap.py` / `input_ab.py`.
2. **Mover masks.**
   - Run the Lab's YOLO (`Yolo26m-sem-HackEye26.1-48-1280.pt`, engine segmentation) on each kept frame.
   - Use the classes from `resolve_class_ids(...).items["moving"]`, plus sky.
3. **LiDAR cleaning (there is no confidence map).**
   - Drop flying pixels: local depth discontinuity above a threshold, and the outline of each discontinuity.
   - Keep pixels below 8 m.
   - Keep points that are re-observed consistently: at least 2 views agree within max(3 cm, 1.5 %).
4. **Pose (6-DoF, metric).**
   - Rotation: CoreMotion `q` (100 Hz).
   - Translation: point-to-plane ICP between LiDAR frames on static points, with the `q` rotation as prior.
   - Windowed pose-graph smoothing with weak GPS anchors (`gps_xy`, hAcc ~5 m, so drift over 30 s+ only) and ZUPT from `position/fuse.py` stationary detection.
   - Cross-check on 0014 against the DA3 reference track (`engine/reference/chain.py` conventions).
   - Libraries: scipy cKDTree, or add `open3d` / `kiss-icp` to a tools image; pycolmap is already available.
5. **Accumulated static map per frame.**
   - Points from frames t..t+25 s (future frames see the path ahead up close) and t-5 s..t, voxelised at 5 cm.
   - Each voxel keeps its observation count and its nearest observed distance.
6. **Projection with occlusion.**
   - Splat into frame t with a min-depth z-buffer.
   - Reject a label where the frame's own LiDAR, or DA3METRIC-LARGE aligned to that LiDAR, shows a nearer surface (hidden-point check).
   - Label tiers: direct (own LiDAR), accumulated, none. Store a quality score: observation count, pose sigma, measuring distance.
7. **Gate D0** (per recording and pooled):

   | Check | Target |
   |---|---|
   | Accumulated vs held-out direct LiDAR in the 2-6 m overlap | median AbsRel ≤ 3 %, p90 ≤ 8 % |
   | Coverage of labelled pixels and frames at 5-10 / 10-20 / 20-30 m | reported |
   | Far points seen from several frames | agreement reported |

   If pose drift breaks the gate, fall back to DA3 any-view poses scaled by LiDAR (`ReferenceModel`) or to pycolmap bundle adjustment with LiDAR depth priors.

### D1: benchmark, the bar to beat (GPU, ~3 h)
1. **Models scored on the D0 labels of 0019 (val) and 0021 (test):**
   - DA2-S (today's model);
   - DA3-S/B, relative, with oracle scale-shift alignment as an upper bound;
   - DA3METRIC-LARGE;
   - UniDepth-v2-S;
   - ZipDepth, relative, oracle-aligned, if its license allows.

   Loaders: `engine/infer/depth/model.py` `DepthModel`. A DA3METRIC-LARGE wrapper is to be added.
2. **Metrics per band** (0-3 / 3-6 / 6-10 / 10-20 / 20-30 m):
   - AbsRel, δ1, signed bias;
   - per-frame scale-failure rate (δ1 < 0.5);
   - structure vs scale split: error after the per-frame oracle scale;
   - boundary F1, using the Depth Pro metric on depth edges.
3. **Runtime-scale variants:** the existing plane anchor (`depthscale/anchors.py` `PlaneAnchor`, gravity + height prior) applied to the relative models, because no-LiDAR phones still have the IMU.
4. **Gate D1:** pick the teacher (best metric model) and the student target form (metric canonical, or relative + plane anchor), using the structure-vs-scale numbers.

### D2: teacher fine-tune (training-scale GPU, ~6-10 h)
- **Model:** DA3METRIC-LARGE, or the D1 winner. Train on 0014 + 0018; validate on 0019.
- **Regime:** low LR (encoder 5e-6, decoder 5e-5, cosine), or LoRA on the encoder if validation shows forgetting. bf16, gradient checkpointing, about 504 px. Fits 16 GB at batch 4.
- **Losses:**
  - L1 on log depth plus SILog against direct + accumulated labels, weighted by tier and quality;
  - gradient-matching against the frozen original teacher, to keep structure (Prompt DA / DA3 practice);
  - sky term.
- **Inputs:** known K in canonical focal space (f = 1000).
- **Augmentation:** pitch / roll rotation (GroCo), colour, crops with K updated.
- **Gate D2** (0021, test only once at the end; 0019 for choices):
  - AbsRel at 5-20 m at least 25 % better than the best D1 model;
  - no regression at 0-5 m;
  - scale-failure rate down.

### D3: pseudo-label corpus (GPU, ~3 h)
- **Phone frames:** run the D2 teacher on every frame of 0014 / 0018 / 0019 at 10 fps (~17.5k frames), with flip TTA disagreement as a per-pixel uncertainty.
- **Vistas:** run the teacher on Vistas 20k for relative depth only (unknown K), used with a scale-shift-invariant loss.
- **Storage:** u16 cm at 640x360, about 8 GB.

### D4: student (phone model) (training-scale GPU, ~8-12 h)
1. **Architecture selection first (cheap).** Export untrained or pretrained candidates and time them on the A14 at the input sizes the engine needs. The engine only samples a 120x68 depth grid, so 448x256 to 640x352 inputs are enough. Candidates:
   - (a) ZipDepth-NPU, widened ×1.5 / ×2;
   - (b) DA2-S / DA3-S ViT-S at reduced resolution;
   - (c) FastViT encoder + light DPT.

   Choose the most accurate candidate within **≤ 25 ms median / ≤ 30 ms p90**.
2. **Output:** metric depth in canonical focal space, de-canonicalised at runtime with the frame's real K.
3. **Losses:**
   - Laplacian NLL (heteroscedastic) to the teacher pseudo-labels with the TTA uncertainty;
   - direct + accumulated LiDAR labels at higher weight;
   - gradient / edge loss;
   - **temporal gradient-matching** between consecutive frames, warped with the D0 poses (steadier distances, fewer step-count flips);
   - Vistas: scale-shift-invariant loss to the teacher's relative depth.
4. **Export:** Core ML with `export_coreml.py` patterns (fp16, `scale_factor=2` upsamples, enumerated landscape / portrait shapes), INT8 weights only, attention kept fp16. Quantisation-aware training if the INT8 accuracy loss is above 1 % AbsRel.
5. **A14 timing:** HackEyeBenchmarks harness (`bench()`, `computeSplit()`), with a ready Claude Code prompt for Xcode mailed to the user.
6. **Control run (user-approved 2026-12-20):** the same student architecture and recipe, trained without teacher pseudo-labels (iPhone LiDAR tier-1/2 + SANPO depth only), compared on 0019 per band and on people/vehicle pixels.
   - **Goal:** measure what the teacher adds on our data.
   - **If the gain is small:** future retrains for new recordings skip D2/D3 and save ~15-20 GPU h per round.
   - **If the gain is by band:** weight the teacher labels per band.
   - **Cost:** one extra student run, ~8-12 GPU h.
7. **Gate D4** (0021):
   - student AbsRel within 15 % of the teacher at every band;
   - better than DA2-S at every band;
   - timing gate met.

### D5: Lab integration and the real test (HackEye HKL, version bump)
**Status (2026-12-22, HackEye v26.5.21): `hkm` is the HackEye Lab default; DA2 is removed.** One Lab variant `hkm` (this network, `Depth-HKM26.1.6-fastvit-640x352.pt`; the old `hkm-depth` / `hkm-depth-plane` are merged): LiDAR present = the plane anchor + LiDAR fusion + a fitted far curve beyond 6 m, no LiDAR = the metric map + the calibrated `noLidar.curve`, no plane tracking. Against the LiDAR hindsight truth (8 sensor cases x 4 recordings) it is the closest in N / G, equal to `hkm-depth` without LiDAR, tied on warnings and the 0014 review; the one case a peer is better is IMU dropped with LiDAR (`hkm-depth` 0.04-0.05 m closer). Details: HackEye `RnD/docs/plans/v26.5.21-results.md`, DECISIONS v26.5.21. HKM in the app is a separate later step.
Earlier status (2026-12-21, v26.5.19): done in HackEye v26.5.19 (HKL26.5), no ship. Lab variants `hkm-depth` / `hkm-depth-plane` work (raw map vs LiDAR 0.04-0.06 median relative error, 10 ms per frame). On 0021 without LiDAR no variant passed the ship rule against the DA2 c1 truth: L mean dev 2.10 m (hkm-depth), 1.50 m (hkm-depth-plane with `planeTrack` gamma 1 / gain 1; as is it is mis-scaled x4, 11 m) vs 0.70 m for DA2; LGI cost CIs > 0 or including 0; N differs from the DA2 c1 by 1.1-1.9 m (a difference, the truth is DA2). Best hkm result: hkm-depth-plane + planeTrack 1 / 1, L misses 18 -> 14 of 49, wrong beeps 4 -> 0, not significant. Lab default stays DA2. Details: HackEye `RnD/docs/plans/v26.5.19-results.md`, DECISIONS v26.5.19.

1. **Lab code changes:**
   - Add the variant to `DepthModel.VARIANTS`, `lab/store/constants.py` `DEPTH_MODELS` / `DEPTH_ANCHOR`, and the model under `/hackeye-models`.
   - Output: planar z.
2. **Runs:** new analysis runs of all 4 recordings with the new depth.
3. **Harness:** `sensor_ab.py` gets a `--runs` mapping, because `offline_pass` cannot switch depth models.
4. **Test on 0021:**
   - Cases L, LG, LI, LGI and N vs today's DA2 runs, against truth c1 (all sensors).
   - Measures: geometric-pairing distance dev with CI, clock, speech / beep match, audit wrong, warning timing (`warn_timing.py`, `compare.py`).
   - Also N on all 4, to show nothing gets worse when the LiDAR is present.
5. **Ship rule** (same discipline as v26.5.16):
   - 0021 L and LGI: paired distance diff CI < 0;
   - missed warnings down, warning cost CI < 0;
   - guard: speech / beep match not lower, audit wrong not higher.

   Switching the Lab / app default for no-LiDAR phones is the user's decision.

## Rules applied
- 0021 is the untouched test set. 0019 is the only model-selection set.
- Every gate result goes into the docs:
  - HackEye-Models: `learned/depth/README.md`, `learned/docs/plans/`, DECISIONS;
  - HackEye: DECISIONS + CONTRACTS on integration.
- One mail per finished phase, with file paths.
- Results outside expectations are still committed, with known issues logged.
- Training jobs run alongside gaming; check that VRAM fits. **Approving this plan is the go for the training-scale jobs (D2, D4).**
- Licenses go into HackEye-Models `THIRD_PARTY_LICENSES.md`:
  - DA3: Apache-2.0;
  - ZipDepth: to be confirmed;
  - Vistas: CC BY-NC-SA;
  - UniDepth: benchmark only.
- Clean up after each phase: scratch, containers and leftovers.

## Critical files
- **New:** `HackEye-Models/learned/depth/{build_labels.py, pose.py, accumulate.py, bench.py, train_teacher.py, pseudo_label.py, train_student.py, evaluate.py, export_coreml.py, run.sh, README.md}`, and `learned/docs/plans/HKM-depth.md`.
- **Reuse:**
  - `RnD/src/engine/egosignals/{lidar.py, iphone.py, imu.py, mobile.py}`
  - `RnD/src/engine/position/fuse.py`
  - `RnD/src/engine/core/{lens.py, groundgeom.py}`
  - `RnD/src/engine/depthscale/{lidar.py, anchors.py}`
  - `RnD/src/engine/infer/{depth/model.py, reference_da3.py}`
  - `RnD/src/engine/student/{losses.py, labels.py, data.py}` (loss and range-map helpers)
  - `RnD/tools/lidar_flat.py` (`_backproject`)
  - `RnD/lab/stages/lidar.py` (`score`)
  - `HackEye-Models/learned/student/{export_coreml.py, evaluate.py, run.sh}`
  - `Apple/HackEyeBenchmarks/`
- **Modified at D5:** `RnD/src/engine/infer/depth/model.py`, `RnD/lab/store/constants.py`, `RnD/tools/ab/sensor_ab.py`.

## Verification
- **D0:** label-vs-held-out-LiDAR table per recording; pose drift report; overlay PNGs of labels on frames (spot check).
- **D1-D4:** per-band tables on 0019 (val) and 0021 (test), with bootstrap CIs; A14 `BENCH|` lines.
- **D5:** `sensor_ab` / `compare` / `warn_timing` tables on 0021 for L, LG, LI, LGI and N; E2E on an idle Lab; unit tests for new code in `learned/test.sh`.
- **End to end:** a Lab run of 0021 with the new depth, LiDAR dropped, played back for review: the 4 earlier A4 lines and the 0021 3:37 building phrase.

## Out of scope / options for later
- **SANPO** (Google, CC BY 4.0): 701 real outdoor egocentric sessions, chest + head stereo, dense depth + odometry, 11.4 h. It would add the variety our 4 walks lack. Not "media we have", so only with the user's OK.
- **More LiDAR walks by the user:** the biggest single lever for generalisation.
- Step-count hysteresis in speech, independent of depth accuracy.

## Hardware, mount and user generalisation (user requirement, 2026-12-20)
HackEye must work across devices, mounts and users. The first warning sign is D2 interim: SANPO head camera AbsRel 0.39 with 28 % of frames failing, against chest 0.11.
- **D2:** diagnose it. Is it label quality, scale or structure, camera height/pitch, or intrinsics? Does adding SANPO change it?
- **D4:** depending on the diagnosis:
  - condition the student on camera height and pitch from the IMU and body settings (user height, mount);
  - augment mount height and pitch;
  - keep canonical focal for intrinsics.
- **Evaluation axes from D4 on, reported separately:**
  - chest vs head (SANPO);
  - camera model (ZED 2i vs ZED Mini vs iPhone);
  - field of view;
  - user height, via the body-calibration settings.
- **Data:** recordings from other phones (non-Pro iPhones, Android), lenses (ultra-wide) and users of different heights. Added to the recording guidance.

## Recording guidance for new data (sent to the user 2026-12-20)
More iPhone walks are the biggest single lever: the 4 walks (29 min) are the only data from the real setup. New walks go through D0 as they arrive, followed by a student retrain.
- **Types:** different places (streets, parks, shops, stations, indoor to outdoor); the same route twice or there and back (path overlap gives far labels); wide spaces such as squares, long streets and parking lots; people and traffic; varied light (dusk, night, rain, low sun); head mount once available; normal walking with no long spins on the spot (0018 doorway).
- **Amount:** useful is 5-10 walks of 5-15 min; very good is 2-3 h over 15+ places, which also allows several held-out test walks.
- **Other hardware and users:** other phones (non-Pro iPhones, Android), the ultra-wide lens, and other walkers of different heights. These test device, mount and user generalisation.
- **Setup:** iPhone 12 Pro Max, HackEye recorder with LiDAR on, chest mount (head as a separate set), GPS and motion permissions on, a few seconds standing still at the start, files to `~/media/hackeye/<name>/`.
