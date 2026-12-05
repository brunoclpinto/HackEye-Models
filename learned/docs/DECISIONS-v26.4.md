# DECISIONS entries of the v26.4 learned models (v26.4.2, .4, .5, .6, .8, .9)

> Copied from HackEye `RnD/docs/DECISIONS.md` on 2026-12-01. HackEye keeps the originals (and the entries of the other v26.4 versions: v26.4.0, .1, .3, .7, .10). Paths in the text are the pre-move ones (`tools/<model>/`, `models/`, `~/media/hackeye/<model>/`, `/models/...`); the current locations are in `learned/README.md`.

## v26.4.2 — perception student: one network for seg + metric depth (milestone [`plans/v26.4.md`](plans/v26.4.md) stage 1; plan [`plans/v26.4.2.md`](plans/v26.4.2.md); user 2026-11-28 "keep advancing through the phases while you don't need me ... go go for it", 2026-11-29 "go with INT8, one package for both orientations"; no Lab change, no reviews or notes to save before the bump; collision v26.2.14 / worldmap v26.2.11 unchanged, so 0 drift)

**Goal.** Replace the phone's seg model + DA2-small with one network: the app's `Yolo26m-sem-HackEye26.1-48-1280` backbone and seg head, plus a light FPN depth head that outputs metric ray range. The depth teacher is the v26.4 reference (stage 0), not DA2.

**What was built:**
- `engine.student` (model, losses, label mapping, dataset) and `tools/student/` (`build_dataset.py`, `train.py`, `evaluate.py`, `export_coreml.py`, `run.sh`: a one-off `docker run` of the `hackeye-rnd` image).
- **Dataset `ds-v1`** (`~/media/hackeye/student/ds-v1`, 12 GB): 36,418 items. 29,805 train from 16 recordings; 6,613 test from Chest-0002, Chest-0004 and Head-0001, which are never trained on. Reference keyframes, with the range mapped from the rectified view onto the fisheye input, plus the curated HackEye26.1-124 masks merged to 48 classes.
- **Training run `s1`:**
  - 8 epochs, 29,800 steps at batch 8 (2.9 h at 0.35 s/step, peak 8.5 GiB), 30% portrait windows.
  - Seg loss = distillation from the frozen teacher + curated GT, at LR 1e-5. Depth loss = SILog + L1 on log range with 5 m band weights, at LR 1e-3.
  - Checkpoints in `~/media/hackeye/student/runs/s1/`.
- **Core ML:** `HackEye/models/Student-HackEye26.4-48-736-int8.mlpackage`, 13 MB, committed (plan E1).
  - One mlprogram with an enumerated input: 1280x736 (default) and 736x1280.
  - INT8 weights (linear symmetric, per channel), fp16 activations, iOS 16.
  - Input `image` RGB 0..255. Outputs `seg` (1, 48, H/8, W/8) logits and `depth` (1, 1, H/4, W/4) metres.
  - The `.pt` (`models/Student-HackEye26.4-48-736.pt`, 58 MB, sha256 `51b010fb…`) stays local.

**Results** (held-out recordings, landscape 1280x736; "INT8" = the checkpoint whose 79 conv weights went through the same per-channel INT8 round trip as the package):

| Gate | Student fp | Student INT8 | Baseline |
|---|---|---|---|
| 1. seg mIoU, 48 classes (2,517 curated val frames: Chest-0002 1,817 + Chest-0004 700) | **0.460** | **0.459** | teacher M-1280 0.422 (pixel agreement with teacher 0.94) |
| 2. depth abs-rel median 10–15 / 15–20 m (4,096 reference keyframes) | **0.150 / 0.116** | **0.152 / 0.116** | Lab DA2 (production: DA2 × the collision pass's per-frame ground-plane `depthScale`, from the v26.4.0/v26.4.1 references) Chest-0002 0.218 / 0.360, Chest-0004 0.260 / 0.300, Head-0001 0.234 / 0.212 |
| 3. proxy, 1280x736 on the 5060 Ti (AMP, batch 1) | 14.5 M params, 147 GFLOPs, 9.0 ms | same | teacher 14.3 M / 137 GFLOPs / 8.1 ms; teacher + DA2-small 39.1 M / 380 GFLOPs / 20.4 ms |

Depth per band, all bands (student fp; INT8 within 0.002):

| Band m | Student median (p90) | Student mean | Lab DA2 median (p90), three recordings | DA2 aligned to the reference per frame (oracle) median (p90) |
|---|---|---|---|---|
| 0–5 | 0.174 (0.648) | 0.305 | 0.18–0.22 (0.28–0.48) | 0.082 (0.398) |
| 5–10 | 0.140 (0.424) | 0.196 | 0.20–0.22 (0.33–0.36) | 0.074 (0.232) |
| 10–15 | 0.150 (0.434) | 0.197 | 0.22–0.26 (0.39–0.43) | 0.108 (0.322) |
| 15–20 | 0.116 (0.298) | 0.144 | 0.21–0.36 (0.46–0.50) | 0.146 (0.392) |

- **Portrait** (centre 9:16 window of the same frames, 736x1280; student only): median 0.168 / 0.274 / 0.294 / 0.276 per band, p90 0.32–0.45. There is no portrait DA2 baseline (no portrait footage exists), so it is reported, not gated. See issue 2.
- **Gates 1 and 2 pass; gate 3 passes on the proxy** (147 vs 380 GFLOPs, 9.0 vs 20.4 ms). A14 timing is with the user, so the package was mailed with a Claude Code prompt for Xcode. So `Student-HackEye26.4-48-736` is the release.

**Decisions:**
- **Gate 2 is judged against the Lab's DA2, not raw DA2.** `evaluate.py` runs DA2-small on the same frames, but without the collision pass's ground-plane scale it reads 2.6–3.4× too far (mean abs-rel 1.7–2.4). Production never uses it unscaled. So the baseline is the Lab's own DA2 score in each test recording's reference (same reference, same statistic). `evaluate.py` now reports the median and p90 per band (histogram, 0.002 resolution) next to the mean (plan E2).
- **"DA2 aligned" is an oracle** (per-frame median scale taken from the reference itself). It shows that DA2's shape is better close up than the student's, and that the student wins only beyond 15 m. The student's advantage is its metric scale without a ground-plane fit.
- **The INT8 package is committed** (13 MB, `git add -f`; `models/` stays ignored for `.pt` files). `models/README.md`, `manifest.json` and `export.py` were never actually tracked; they are now.

**Tests.** Unit suite 1965 passed, 6 skipped, 2 xfailed (student tests 32). `check.sh --full` passes on the v26.4.2 files (ruff, mypy --strict). E2E 109/109.

### Known / possible issues
1. **Near band tail:** at 0–5 m the student's median beats the Lab's DA2, but its p90 (0.65) and mean (0.31) are worse. That suggests a few large misses close up: ground at the frame bottom, or near objects the reference keeps but whose range is noisy. It matters, because 0–5 m is where collision warnings live, so stage 2 / v26.4.3 checks it in the collision A/B before the student's depth drives anything.
2. **Portrait depth is weaker** (median 0.27–0.29 at 5–20 m vs 0.12–0.15 in landscape), and the training portrait is a 9:16 crop of a landscape frame, upscaled. Real portrait footage (rotated camera, full sensor) is different and does not exist yet. Possible fixes: a higher portrait share, conditioning on the window's field of view, or real portrait clips.
3. **The depth labels are the reference itself.** Its known errors (v26.4.0 issues 2–4: flat-ground anchoring, DA3 pose, hindsight rules) are learned and also used to score. Chest-0004, one of the three test recordings, carries the `gps` and `anchor` flags. No user review has come in yet. A review that marks recordings or ranges bad goes into the next dataset build.
4. **Gate 3 is a proxy.** GFLOPs and 5060 Ti ms are not A14 ms. The enumerated-shape package might run slower on the Neural Engine than a fixed-shape one. If it does, export one package per orientation (`--shapes 1280x736`).
5. **One user and two mounts.** All training footage is the same 1.78 m user, with the camera at chest or head, HERO5. Metric depth learned from the image alone may not transfer to another height or lens without the body calibration.
6. **The seg val frames come only from Chest-0002 and Chest-0004** (no curated masks for Head-0001); the +0.038 mIoU over the teacher is on those two walks.

### Gate 3 on the A14 (user 2026-11-29, branch `26.4.mltest` → `e3e5fc9`, merged into `v26.4`)
- **Setup:** iPhone 12 Pro Max (A14), iOS 27.2.1, `computeUnits = .all`, 10 warm-up + 50 timed predictions. This is the benchmark-only XCTest target `Apple/HackEyeBenchmarks`. The full report and how to resume are in `Apple/memory/a14_student_benchmark.md`.

| Model | Shape | Median ms (p90) | Compute plan |
|---|---|---|---|
| Student INT8 (seg + depth) | 1280x736 | **33.6** (34.0) | ANE 96% / GPU 4% |
| Student INT8 (seg + depth) | 736x1280 | **35.7** (36.1) | ANE 96% / GPU 4% |
| App seg `yolo26s-sem` INT8 | 512x896 | 4.7 (5.0) | ANE 88% / CPU 12% |
| DA2 Small F16 (Apple's Core ML) | 518x392 | 29.6 (29.8) | ANE 98% |

- **Gate 3 passes, narrowly:** 33.6 ms against 4.7 + 29.6 = 34.2 ms for what it replaces. The student also gives the seg at 1280x736, where the app's seg runs at 512x896 with the small `s` model and 19 classes. So the like-for-like saving is larger than the 0.6 ms shown.
- The 5060 Ti proxy (9.0 vs 20.4 ms) over-stated the gain. On the ANE, DA2-small at 518x392 is cheap and the student's cost is its 1280x736 input.
- **No load or compile errors.** The first load takes 2.5 s (on-device ANE compile). The first prediction after a shape switch takes 64–170 ms.
- **Fps:** 33.6 ms per frame leaves room for the 6 fps the Lab logic is tuned at, and is far above the 2 fps floor.
- **Still pending:** the real-frame sanity check. The first live capture was black (camera covered). It will be rerun on recorded street footage (portrait + landscape), on the user's go.
- **Issue 4 is now answered:** the enumerated-shape package runs fine on the ANE, so one package per orientation is not needed.

## v26.4.4 — position: a fused pose filter, a learned walking speed, and the map's self-alignment as today's largest pose error (milestone [`plans/v26.4.md`](plans/v26.4.md) stage 2; plan [`plans/v26.4.4.md`](plans/v26.4.4.md); user 2026-11-29 "go ahead with stage 2"; runs in parallel with the user's iOS work, `RnD/` + `common/config/` only; no Lab reviews or notes to save before the bump; collision v26.2.14 / worldmap v26.2.11 unchanged, 0 drift)

**Why.** Stage 2's gate is a pose error against the stage 0 reference below today's pose, with the head mount in the test set. Today's pose has three parts:
- the gyro heading with a slow GPS course pull;
- cadence × step length for the speed;
- the online map's own correction (`poseAlign`, v26.2.10), which with `ego.onePose` also drives the collision pass's world memory and tracks.

**Probe (Opus, before the plan).** A collision re-run with only `worldmap.poseAlign = false` dropped Head-0001's heading error from 5.44° to 1.98° per 10 s, which is the gyro's own agreement with the reference (`refVsGyro`). The map's accumulated correction reached −209° over that 531 s clip: it fights the gyro instead of fixing drift.

**What was built:**
- **`engine.position.fuse`** (W1): a causal EKF over `[x, y, heading, speed, gyro bias]`.
  - It steps at frame times, with the gyro integrated in between, using its own causal yaw rate.
  - Measurements: walking speed, standstill (zero velocity plus a bias look), GPS position and course, and an offline-only map-alignment input.
  - Config `ego.position` in `collision.json`.
- **`engine.position.steps`** (W2): a ridge model of the step length from 2 s IMU windows (cadence, bob, sway, accel std, gyro RMS, height, mount).
  - It has 7 coefficients plus an intercept, in `common/config/steps.json`, trained on the stage 0 reference speed of 14 library recordings.
- **In the pass:**
  - `ego.poseSource` `legacy` (default) or `fused`; `ego.speedModel` `rule` (default) or `learned`;
  - `ego.onePoseAlign` (default true; false skips the map's self-alignment);
  - in `fused` mode the frame's ego block gains `poseX`, `poseY`, `poseSigmaM` and `poseSource`, and `hazards.json` `settings.ego` reports what was effective.
  - All of these are switchable per collision re-run through the overrides.
- **Tools** (Lab container, CPU, about 15 s): `tools/position/{build_steps_dataset,train_steps,pose_eval}.py`.

**The learned walking speed** (leave-one-recording-out over the 14 training recordings):
- **Mean |log speed ratio|:** 0.029, against 0.059 for today's rule. Today's rule is GPS step length over the whole clip, else the 0.70 m prior.
- **Without GPS** it wins clearly: Chest-0001 0.92 vs 0.80, Chest-0007 1.01 vs 0.79, Head-0002 1.01 vs 0.82.
- **With GPS** it is about equal: medians 0.026 vs 0.022. The rule's GPS step is a non-causal, per-clip calibration.
- It reads up to 0.06 long on the 1080p clips, which were not in training.

**Sensor-only pose over all 19 library recordings** (pooled median per 10 s segment; translation m / heading ° / speed ratio):

| Variant | All 19 | Chest-0004 | Head-0001 |
|---|---|---|---|
| base (today's heading × today's speed) | 2.06 / 2.35 / 0.98 | 1.20 / 3.96 / 1.00 | 1.06 / 2.00 / 0.99 |
| today's heading × learned speed | 1.73 / 2.35 / 1.02 | 1.35 / 3.96 / 1.04 | 0.96 / 2.00 / 0.97 |
| fused (GPS on) × learned speed | 1.71 / 2.12 / 1.01 | 1.69 / 4.54 / 1.11 | 1.10 / 1.82 / 0.98 |
| **fused (GPS off) × learned speed** | **1.66 / 2.03 / 1.02** | **1.12 / 2.89 / 1.06** | **0.93 / 1.71 / 0.97** |

**GPS off by default in the filter (E3).** A sweep of the GPS settings (sigma 3 / 8 / 15 m, position off, course off, course sigma 30°, the walk-bias option) never beat GPS off:
- The course updates raise the 10 s heading error, Chest-0004 2.9° → 4.5°.
- The position updates work only through the course origin.
- So `ego.position.gps.enabled` is false; it stays switchable. GPS still feeds the legacy pose as before.

**The Lab A/B** (collision re-runs of fresh v26.4.4 runs, M-1280 + DA2, Chest-center-0004 0-454 s and Head-center-0001 0-532 s, 736p, 6 fps). Columns: `labVsRef` translation m / heading ° / speed ratio; map object IoU 0-5 / 5-10 m; speech, beeps and other events; events that differ from A.

| Clip | Arm | Pose | Map object IoU | Speech / other | Events ≠ A |
|---|---|---|---|---|---|
| Chest-0004 | A today | 2.70 / 4.01 / 0.81 | 0.435 / 0.233 | 83 / 578 | — |
| Chest-0004 | A0 `poseAlign` off | 2.18 / 3.85 / 0.86 | 0.435 / 0.232 | 95 / 617 | 909 |
| Chest-0004 | F fused, rule speed | 1.35 / 4.07 / 0.98 | 0.439 / 0.222 | 87 / 544 | 848 |
| Chest-0004 | FL fused, learned | 1.37 / 4.09 / 0.96 | 0.449 / 0.215 | 84 / 643 | 1000 |
| Chest-0004 | **FL0** FL + `onePoseAlign` off | **1.10 / 3.66** / 1.04 | 0.440 / **0.209** | 91 / 587 | 973 |
| Head-0001 | A today | 1.31 / 5.44 / 1.05 | 0.342 / 0.171 | 67 / 119 | — |
| Head-0001 | A0 | 1.05 / 1.98 / 0.99 | 0.345 / 0.164 | 71 / 122 | 81 |
| Head-0001 | F | 1.27 / 5.38 / 1.04 | 0.342 / 0.171 | 68 / 118 | 80 |
| Head-0001 | FL | 1.19 / 5.60 / 1.03 | 0.344 / 0.172 | 70 / 123 | 73 |
| Head-0001 | **FL0** | **0.93 / 1.62** / 0.97 | 0.348 / 0.165 | 72 / 132 | 114 |

("Events ≠ A" is the symmetric difference of (time, type, text) against A; "other" counts beeps and the other non-speech events.)

**What it says:**
- **The stage 2 gate passes with FL0** (filter + learned speed + no map self-alignment). Its pose error is below today's on both clips, the head mount included: translation −59% / −29%, heading −9% / −70%.
- **The filter alone (F, FL) does not fix the heading** while the map's self-alignment stays on: the map then re-bends the pose (Head-0001 5.4-5.6°). The self-alignment is the part to remove.

**Decision.** The default stays A, following the rule set before the A/B (pose below A on both clips; map object IoU at 0-5 / 5-10 m no more than 0.01 below A; sensor-only median translation below base over all 19):
- **FL0** passes everything except Chest-0004's map object IoU at 5-10 m: 0.209 against 0.233, −0.024.
- **A0** passes both clips, but its sensor-only pose is today's (the map is not part of it), so it is not below base.

Both are a collision override away:
- FL0 = `ego.poseSource fused`, `ego.speedModel learned`, `ego.onePoseAlign false`;
- A0 = `worldmap.poseAlign false`.

A default change would rewrite the speech and beeps of every new run (73-1000 events differ per clip), so it waits for the user's reviews of these arms, or for a map stage (stage 3) that is scored on the corrected pose.

**Drift.** The A arm (c2, v26.4.4 code) gives `events.json` and `hazards.json` byte-identical to c1, which was made by the v26.4.3 code before the restart.

**Tests:**
- New: `tests/engine/position/test_fuse.py` (11), `test_steps.py` (11), `tests/tools/test_pose_eval.py` (7), `tests/lab/test_position_pass.py` (7, including legacy output byte-identical to the pre-v26.4.4 config).
- Full gate (`check.sh --full`, after E3): 2026 passed, 6 skipped, 2 xfailed; ruff and mypy --strict clean. E2E 109/109.

### Known / possible issues
1. **Map object IoU at 5-10 m falls when the pose gets better** (Chest-0004 −0.024 for FL0; Head-0001 −0.006). One reading: the self-alignment made the map consistent with itself, which the hindsight map partly rewards. It was not checked whether the reference or the online map is right at those cells.
2. **The 10 s segment score cannot see slow drift.** GPS may still help over minutes (absolute position), and that is not measured. A minutes-scale score (absolute error after a 60 s window) is future work.
3. **Gyro bias without a standing span:** with GPS off and the walk-bias option off, a clip that never stands still keeps bias 0. Chest-center-0001 drifts −74° in `fused` against +73.5° in legacy (whose fallback uses the clip's quietest samples, non-causal). The walk-bias option (`ego.position.walk`) was neutral on heading but doubled the translation error without GPS, so it stays off.
4. **Chest-0004's scale doubt** (v26.4.3 issue 3) makes its speed ratios unreliable: A reads 0.81, the learned speed 0.96-1.04.
5. **The user-height weight is 0** because all 19 recordings use the 1.78 m default. A second user's recordings are needed before it is meaningful.
6. **The equivalence snapshot** `tests/fixtures/equivalence/labapi.json.xz` was patched in place (the new `ego` keys in the config body, then `ego.position.gps.enabled` false) rather than re-captured. The 9 case comparisons show 0 drift.
7. **The map-alignment input** of the filter (`ego.position.align`) is offline only: the pass runs the filter before the map exists.

## v26.4.5 — the bird's-eye refiner: a small top-down network over the online map, trained on the hindsight map; selectable, gate fails on Chest-0004 (milestone [`plans/v26.4.md`](plans/v26.4.md) stage 3; plan [`plans/v26.4.5.md`](plans/v26.4.5.md); user 2026-11-29 "go ahead with stage 3"; `RnD/` only; collision v26.2.14 / worldmap v26.2.11 unchanged, 0 drift)

**Why.** Stage 3 asks whether a learned top-down head can fill the online world map's gaps: far objects it has not voted on yet and cells it never saw. The online map has no learned part. The stage 0 hindsight map is a free label for every cell the user later walked past.

**What was built:**
- **Data (Opus, S0):** a v26.4.5 Lab run per library recording (19/19 done, M-1280 + DA2, 736p, 6 fps, `tools/birdseye/runs_batch.sh`).
- **`engine.birdseye`** (W1): the 20-channel input of a world-map frame: 3 frames (t, t − 1 s, t − 2 s, warped into frame t by the Lab pose) × 6 channels (kind one-hot, conf, surface / object layer present) + forward / right coordinates. Labels: the hindsight map at the reference pose (255 unknown / 1 surface / 2 object). The kind LUT moved here from `lab.stages.reference` (same output).
- **Dataset ds-v1** (`~/media/hackeye/birdseye/ds-v1/`, 1.5 GB, `tools/birdseye/dataset.sh`): train 15,326 keyframes (14 recordings), val 1,626 (Chest-0003, Head-0005), test 1,972 (Chest-0004, Head-0001); Head-0002 excluded (suspect scale).
- **Model** (W2, `tools/birdseye/{model,train,evaluate}.py`): a 4-level U-Net (24-48-96-192), 1.02 M parameters, 6.6 GFLOPs per map; two heads, kind (surface vs object) and known. 20 epochs, about 23 min on the RTX 5060 Ti, best val loss at epoch 10. Weights `models/BirdsEye-HackEye26.4-736.pt` (local, sha256 `9b7b4154…2a76`). Cost: 1 ms per map on the GPU, 8.6 ms on 6 CPU threads; the A14 timing is with the user.
- **Lab layer:** `lab/stages/birdseye.py` runs after the world-map pass when the weights exist (CPU, about 21 ms per frame, 1 min per test clip) and writes `collisions/<cid>/birdseye.npz`. Routes `GET /api/runs/{id}/birdseye`, `GET /api/runs/{id}/worldmap/birdseye/{i}.png`, `POST /api/runs/{id}/birdseye?cid=`. The World map panel has a **"Refined"** toggle (off by default). `score_against_library` adds `metrics.mapRefined`. The collision pass does not read the layer.
- **Thresholds** `tau_known` / `tau_obj` per band, chosen on val only (E2: per val recording, the online map's surface agreement and reference-known object IoU are floors): 0.75/0.75, 0.70/0.80, 0.65/0.80, 0.65/0.75 for 0-5 / 5-10 / 10-15 / 15-20 m.

**The A/B** (online map → refined layer, test clips, `evaluate.py`; object IoU / surface agreement / reference-known object IoU):

| Clip | Band | Object IoU | Surface agreement | Ref-known IoU |
|---|---|---|---|---|
| Head-0001 | 0-5 m | 0.342 → **0.431** | 0.987 → 0.994 | 0.33 → 0.34 |
| Head-0001 | 5-10 m | 0.171 → **0.345** | 0.987 → 0.995 | 0.16 → 0.26 |
| Head-0001 | 10-15 m | 0.085 → **0.284** | 0.985 → 0.992 | 0.07 → 0.20 |
| Head-0001 | 15-20 m | 0.044 → **0.243** | 0.980 → 0.986 | 0.03 → 0.16 |
| Chest-0004 | 0-5 m | 0.435 → 0.093 | 0.935 → 0.998 | 0.31 → 0.06 |
| Chest-0004 | 5-10 m | 0.233 → 0.074 | 0.872 → 0.995 | 0.16 → 0.05 |
| Chest-0004 | 10-15 m | 0.121 → 0.070 | 0.787 → 0.987 | 0.06 → 0.05 |
| Chest-0004 | 15-20 m | 0.085 → 0.054 | 0.622 → 0.975 | 0.03 → 0.03 |

Val (Chest-0003 + Head-0005) improves in every band: object IoU 0.315 → 0.503, 0.205 → 0.447, 0.128 → 0.367, 0.084 → 0.292, with surface agreement within 0.003.

**Gate (set before training): fails.** Head-0001 passes every rule (+0.20 object IoU at 10-15 and 15-20 m). Chest-0004 fails the object IoU and the reference-known rules at every band: the refiner's object recall collapses to 0.06-0.09 (online 0.47-0.65). By the pre-set rule the layer ships **selectable** (toggle off by default, still built and scored); collision use waits.

**0 drift.** A no-override collision re-run (c2) under the new code equals c1 on both test runs: events byte-identical, hazards identical (Head-0001 67 speech / 44 beeps, Chest-0004 83 / 174).

**Known issues:**
1. **Chest-0004 collapse.** The clip carries the "scale doubt" flag (its mount height is still open with the user). Its online map has low object precision (0.09-0.63) and high far-unknown share (0.78 at 15-20 m); the refiner treats it as surface. Likely a distribution shift from a wrong depth scale; the mount-height answer is the first thing to check.
2. **Overfitting.** Train loss 0.53 → 0.35, val loss noisy 0.51-0.57 (best epoch 10): 14 recordings are few. More recordings (the iPhone footage) and stronger augmentation are the levers.
3. **Unknown share rises near the user** (Head-0001 0-5 m 0.01 → 0.10): the known head is conservative at the chosen `tau_known`. At looser thresholds (0.5 / 0.5) object IoU is higher on both clips (Head-0001 0.572 / 0.510 / 0.449 / 0.378) but Head-0001's surface agreement falls 0.015-0.06 below online, so the surface rule would fail instead.
4. The layer runs on every collision pass when the weights exist (about 1 min of CPU per test clip), even with the toggle off.
5. **E2E flake:** `test_queued_phrase_does_not_trigger_watchdog_or_cancel` (speech stub timing) failed once in the full E2E run while the machine was loaded (check suite + training); it passes alone (110/110). The speech code is untouched by this version.

**Verification.** `tools/check.sh --full` on the commit (clean worktree): 2060 passed, 6 skipped, 2 xfailed. E2E 110/110 (one rerun, item 5).

## v26.4.6 — tracking + prediction head: world tracks scored against smoothed offline tracks, a learned association and path predictor; selectable, gate fails (milestone [`plans/v26.4.md`](plans/v26.4.md) stage 4; plan [`plans/v26.4.6.md`](plans/v26.4.6.md); started 2026-11-30 under the user's standing rule "continue automatically"; `RnD/` + `common/config/` only; collision v26.2.14 unchanged, `rule` 0 drift)

**Why.** Stage 4's gate is identity and path error of the world tracks against smoothed offline tracks. Until now they had only self-consistency scores (`innovM`, static speed). Stage 0's non-causal pose lets every observation of a clip be placed in one frame and linked with hindsight.

**What was built:**
- **Observations** (W1, `tools/tracking/extract_obs.py`): the hazards and world tracks of the 19 v26.4.5 Lab runs, saved before the bump (`~/media/hackeye/tracking/obs-v1/`, 59 k frames, 52 MB). The VERSION bump was done last for this reason.
- **Offline labels** (W1, `engine.tracking.offline`): image observations placed with the reference pose; static segments linked by average-linkage clustering (1.0 m), movers by constant-velocity bridges over gaps of up to 3 s (1.5 m); an RTS smoother per object. `labels-v1/` (11 MB): train 13,493 objects (14 recordings), val 1,318, test 2,130.
- **Evaluation** (W1, `tools/tracking/track_eval.py`): re-id error at re-acquisition, `correctShare`, fragmentation, merges, ID switches, static speed, prediction ADE / FDE at 1 / 2 / 3 s (movers and statics), per distance band. S3 added reading a learned run's `predPath` (`wPred`; rows without one keep constant velocity).
- **Learned head** (W2, `engine.worldtracks.learned`, `worldTracks.model` `rule` | `learned`): an association MLP (4,353 parameters) scoring re-identification pairs instead of the χ² gate + class cost, and a predictor MLP (29,577 parameters) adding a residual to constant velocity at 1 / 2 / 3 s from 2 s of history, ego motion and a map-kind patch; `predPath` per world track; `cpaM` / `ttcS` / `onCourse` on the predicted path. Weights `models/Tracks-HackEye26.4.pt` (143 KB numpy archive, local). Trained in 16 s on the GPU from a replay of the rule tracker over `obs-v1`; operating point (`assocMinP` 0.5, pre-gate χ² 16) on val only. Cost 1.93 ms per frame against 0.84 (CPU, 34 tracks).

**The A/B** (fresh v26.4.6 runs, M-1280 + DA2, 736p, 6 fps, Chest-center-0004 0-454 s and Head-center-0001 0-532 s; c1 `rule` vs c2 `learned`; `track_eval.py` against `labels-v1`; medians unless marked):

| Metric | Chest-0004 rule → learned | Head-0001 rule → learned |
|---|---|---|
| re-id error (m) | 0.90 → **0.75** | 1.46 → 2.15 |
| correct re-id share | 0.60 → 0.68 | 0.63 → 0.81 |
| world tracks per object (mean) | 1.90 → **1.58** | 1.58 → **1.44** |
| merged share | 0.29 → 0.16 | 0.36 → 0.07 |
| ID switches per min | 137 → 23 | 144 → 7 |
| static speed (m/s) | 0.06 → 0.06 | 0.06 → 0.07 |
| mover FDE 2 s (m) | 1.82 → **1.49** | 2.31 → **1.40** |
| static FDE 2 s (m) | 0.13 → 0.18 | 0.19 → **0.08** |
| speech / beeps | 83 / 174 → 82 / 173 | 67 / 44 → 67 / 44 |

**Gate (set before training): fails.** Met on both clips: mover FDE at 2 s at least 10 % lower, fragmentation not worse. Missed: re-id error on Head-0001 (+47 %), static speed on Head-0001 (0.06 → 0.07), static FDE on Chest-0004 (0.13 → 0.18), and events byte-identical (see the correction below). By the pre-set rule `learned` ships **selectable**; the default stays `rule`.

**Correction to the plan.** The world tracks are not shadow mode for speech: predictive speech (`speech.predictive`, on by default, `glue.predict_velocities`, v26.2.x) reads the velocity of trusted moving world tracks. The learned association and velocity resets therefore shift a few events: Chest-0004 3 of 661 events (e.g. "parked car at 11:45 in 7" → "in 6"), Head-0001 one phrase of 186, plus image-track id shifts. `CONTRACTS` and the worldtracks README now say so. `rule` stays byte-identical.

**0 drift.** `rule` writes exactly what it wrote before (the new keys are left out of `worldTracksSettings`); the equivalence snapshot gained only the four config keys.

**Known issues:**
1. **Re-id error on Head-0001.** The learned head accepts more re-acquisitions (correct share 0.63 → 0.81, ID switches 144 → 7) but the median error of the accepted ones rises: it links further, harder gaps. The error and the correct share pull apart; the metric pair, not one number, should drive the next operating point.
2. **Label noise.** Only 21 % of the world tracks match a label object (most are short flickers); constant velocity already has 2.7 m mean mover error at 2 s, so part of the mover gain is over a weak baseline. Use the numbers as relative between arms.
3. **Static FDE on Chest-0004** gets worse (0.13 → 0.18): the predictor's residual for statics is not zero. A static-gated residual (or zero for `staticLike` without promotion) is the obvious next try.
4. The weights were trained on v26.4.5 runs (M-1280 + DA2, 736p); retrain (`tools/tracking/{kinds,dataset,train}.py`) after any detector or depth change.

**Verification.** `tools/check.sh --full`: 2095 passed, 6 skipped, 2 xfailed. E2E 110/110.

## v26.4.8 — decision head: a learned beep / speak decision distilled from the rules and fine-tuned on the reviews, plus a Lab Retrain step; selectable, gate fails (milestone [`plans/v26.4.md`](plans/v26.4.md) stage 6; plan [`plans/v26.4.8.md`](plans/v26.4.8.md); started 2026-11-30 under the user's standing rule "continue automatically"; `RnD/` + `common/config/` + `models/`; collision v26.2.14, `rule` 0 drift)

**Why.** v26.4.7 showed that the beep is decided in `roles.assign_role` (distance, steps, group and course together), so swapping one signal does not reach it. A learned head can weigh all of them, the world-track course included, and learn from the reviews.

**What was built:**
- **Rows** (W1, `tools/decision/extract_rows.py`): per danger item and frame, 72 features (image course, world `onCourse` / `cpaM` / `ttcS` / trusted from the previous frame, distance, steps, class group, motion, age) plus the rules' beep / speak and the course label (`labels-v2`); the 19-recording S0 batch gives 12,234 train / 1,620 val danger rows. Review rows come from the 11 fixtures replayed under `rule`, with the user's verdicts mapped onto items (337 rows, 92 % positive).
- **`engine.decision`** (W2, numpy only): an MLP of 72 → 64 → 32 → 3 (beep, speak, course as auxiliary output). Under `learned` it overrides `Item.collision` / `Item.speak` of the rules' dangers after `assign_role`. Role and urgency are unchanged, so it can silence a danger but never create one. `rule` is byte-identical; missing weights → fallback to `rule`, logged in the hazards' `decisionSettings`.
- **Training** (`tools/decision/{train,tuning,fold_eval}.py`, `run.sh`): distillation (torch, GPU), then leave-one-fixture-out numpy fine-tunes with a rehearsal sample + L2-SP; thresholds from val + the training folds only. Release `models/Decision-HackEye26.4.pt`, its distilled base beside it.
- **Lab:** `GET /api/decision` and `POST /api/decision/retrain` (CPU job: rebuild the review rows from the fixtures + the Lab's current verdicts, fine-tune, write `LAB_DIR/decision/Decision-<stamp>.pt`; nothing is activated). **Retrain** button in the review panel.
- **Config:** `collision.json` `decision` group: `model` `rule` (default) | `learned`, `weights`, `thresholds` (0 = the weights' own). `HACKEYE_DECISION_WEIGHTS` overrides the path.

**The A/B.** Distillation on val: beep F1 against the rules 0.915, speak 0.998. Final thresholds: beep 0.35, speak 0.40.

| Where | Arm | Correct ticks kept | Wrong still said | Episodes hit | False beep runs per min |
|---|---|---|---|---|---|
| 11 review fixtures (held-out folds, pooled) | rule | 170 / 308 | 3 / 67 | — | — |
| 11 review fixtures (held-out folds, pooled) | learned | 159 / 308 | 3 / 67 | — | — |
| Chest-center-0004 0-454 s (1.20 m) | rule | — | — | 6 / 24 | 0.79 |
| Chest-center-0004 0-454 s (1.20 m) | learned | — | — | 6 / 24 | 1.45 |
| Head-center-0001 0-532 s | rule | — | — | 0 / 0 | 0.34 |
| Head-center-0001 0-532 s | learned | — | — | 0 / 0 | 0.56 |

**Gate (set before training): fails on all three parts.** Fixtures: 159 < 170 kept (mostly chest0004_review11, 96 → 88), wrong said equal. Chest-0004: false runs +0.66/min against the +0.2 allowed. Head-0001: +0.22/min against +0.2. `decision.model` stays `rule`; `learned` ships selectable; no rule is retired.

**Known / possible issues:**
1. **The reviews are too one-sided to teach a silence.** 92 % of the review rows are "correct". The 3 wrong-said items (chest0004_review10) do not move, and the fine-tune mainly costs ✓. More ✗ reviews, or reviews of the learned arm, are what Retrain needs.
2. **Distillation is close but not exact** (beep rate 0.312 vs the rules' 0.285): the difference shows up as short extra beep runs off the true course.
3. **Only danger items are decided.** The head cannot add a beep for an item the rules gave a context role, so it cannot raise the episode recall (6 / 24); the world `onCourse` signal of v26.4.7 (11 / 21) is only usable to silence.
4. **Two fixtures (4929_review1 / _review2) have no review rows** and are scored with the final model (never trained on them).
5. **Lab gotcha:** the engine is imported once when the Lab starts. Re-runs made after an engine change and before a Lab restart silently use the old pipeline: the first c2 A/B was identical to c1 and was redone as c3 after a restart.

**Verification.** `tools/check.sh --files <v26.4.8 files> --full`: passes. E2E 110/110. `rule` 0 drift (quick equivalence test).

## v26.4.9 — cost pass: keyframe perception (`perception.keyframeEvery`) and cheaper student candidates; selectable, gate fails (milestone [`plans/v26.4.md`](plans/v26.4.md) stage 7; plan [`plans/v26.4.9.md`](plans/v26.4.9.md); started 2026-11-30 under the user's standing rule "continue automatically"; `RnD/` + `common/config/`; collision v26.2.14, 0 drift at `keyframeEvery` 1)

**Why.** The student costs 33.6 ms per frame on the A14 (v26.4.2 gate 3), and the user accepts down to 2 fps. The pose already runs at frame rate from the IMU, and the world tracks already predict.

**What was built:**
- **`perception.keyframeEvery`** (W1, `engine.pipeline.keyframe`):
  - perception runs on keyframes only;
  - in between, items move by ego motion plus the velocity of trusted world tracks, the map dead-reckons (`advance`), and the world tracks predict without counting a miss (`predict_only`);
  - the confirm / miss / closing-speed counters advance on keyframes only;
  - Lab: the run request carries `keyframeEvery` (inference skipped, the grid / depth / mask held between keyframes), and a collision re-run can override it.
- **Fixture stride** (W1): `--stride` and arms `K2` / `K3` in `tools/collision_score.py` and `tools/tracking/course_fixtures.py`.
- **Cheaper students** (W2): candidates c1 (1024x576), c2 (width 0.75) and c3 (width 0.625 at 1024x576), INT8 weights, Core ML exports in `~/media/hackeye/student/export-s2/`, plus an A14 prompt in `plans/v26.4.9-a14-prompt.md` (information only).

**Results** (full tables in the plan, E0 / E2 / E3):

| Arm | Fixture ✓ kept / 308 | Wrong said / 67 | Chest-0004 episodes / 24 | Chest-0004 FB / min | Head-0001 FB / min | Chest-0004 Lab wall |
|---|---|---|---|---|---|---|
| A6 (today) | 170 | 3 | 6 | 0.79 | 0.34 | 811 s |
| plain 3 fps | 61 | 0 | 0 | 0.26 | 0.00 | 570 s |
| plain 2 fps | 61 | 0 | 0 | 0.13 | 0.00 | 451 s |
| K2 | 72 | 0 | 0 | 0.13 | 0.00 | 631 s |
| K3 | 56 | 0 | 0 | 0.13 | 0.00 | 510 s |

| Student | Seg mIoU (≥ 0.449) | Depth per band | GFLOPs |
|---|---|---|---|
| release | 0.459 | reference | 146.9 |
| c1 | 0.425 | fail | 91.8 |
| c2 | 0.333 | pass | 86.8 |
| c3 | 0.293 | fail | 37.0 |

**Gate: fails.** Both keyframe arms lose most of the reviewed ✓ (72 / 56 against the 162 needed) and every true course episode on Chest-0004. None of the student candidates passes seg. `keyframeEvery` stays 1, and the student release is unchanged.

**Known / possible issues:**
1. **The danger rules are rate-bound.** Closing speed and confirmation need fresh frames, and a 0.33-0.5 s gap misses short true-course episodes. A lower rate needs rules retuned per rate or a decision head trained on keyframe rows; propagation alone is not enough.
2. **Map / pose scores and the per-frame perception cost were not measured** for the keyframe arms. The gate had already failed, and the Lab wall time (0.78× / 0.63×) is the proxy.
3. **Short student retraining.** The candidates got 2 epochs from a channel slice, against the release's 4, and lose the curated-mask gain in seg. A fair width test needs importance pruning or the full schedule (about 1-1.5 h each).
4. **INT8 activations were not tried.** Core ML calibration runs on macOS only, so it is an optional step in the A14 prompt.
5. **The Lab timeline does not mark keyframes.** The hazards frames carry `keyframe`.
6. **Items move by their own heading / speed dead reckoning**, not by the map's aligned pose.

**Verification.** `tools/check.sh --files <v26.4.9 files> --full`: 2183 passed, with 2 failures in `test_tools_imports` (`tools/student/evaluate.py` imported `parse_size` from a bare `train`, which resolves to `tools/decision/train.py`). Fixed by keeping the helper local; those tests then passed (145). E2E 110/110. 0 drift at `keyframeEvery` 1 (quick equivalence test).
