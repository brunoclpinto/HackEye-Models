# HKM26.1 D2 results: DA3METRIC-LARGE fine-tuned on the iPhone LiDAR labels (+ SANPO) (2026-12-20)

Code: [`../../depth/`](../../depth/) (`train_teacher.py`, `teacher_data.py`, `teacher_geom.py`, `teacher_losses.py`, `teacher.json`, `diag_sanpo.py`; how to run: README, D2 section). Nothing is committed.
Data and checkpoints: `~/media/hackeye-models/learned/depth/teacher/` (`Depth-Teacher-HKM26.1.2-504.pt`, `A/`, `B/`, `report.md`, `curves.png`, `diag/report.md`, `eval/`).
0014 + 0018 are train, **0019 is the only selection set, 0021 was scored once at the end with the chosen model**. The Opus review of D1 decided the teacher (DA3METRIC-LARGE at 504 px) and the label use; both are followed here.

## Decisions and results in short

| | |
|---|---|
| **Release candidate** | **`Depth-Teacher-HKM26.1.2-504.pt`** = arm B (iPhone + SANPO), the checkpoint of step 4500 of 8000 (best 0019 selection score). fp32 state dict of `DepthAnything3Net`, loads with `train_teacher.load_net(cfg, device, path)`. |
| **Gate D2 (0019)** | Passed: no near-range regression (0-3 m 0.053, 3-6 m 0.070, both better than the raw teacher), the 3-6 m target (<= 0.083) met, failure rate 1.5 % (< 9 %). **Missed: 6-10 m (0.112 vs <= 0.095) and 10-20 m (0.178 vs <= 0.149).** Far-range improvement is 27 % / 18 % over the raw teacher but not the 25 % better than the best D1 model that the gate asks for. |
| **Student target form** | The 3-6 m target is met, so the metric-in-canonical-focal form stays; the relative + plane fallback is not needed. |
| **A vs B** | B is preferred and the numbers confirm it (table below): equal to A on 0019, far better on SANPO chest (0.125 vs 0.218) and synthetic (0.110 vs 0.364), a little better on SANPO head (0.406 vs 0.474). |
| **0021 (test, once)** | AbsRel 0.062 / 0.056 / 0.098 / 0.184 / 0.271 (0-3 / 3-6 / 6-10 / 10-20 / 20-30 m), 0.7 % frame failures; 29 % better than the raw teacher overall (0.065 vs 0.092), 18 % better than DA3-BASE + per-frame plane, half of today's Lab DA2 + plane (0.131). |

## What was trained

Recipe exactly as in `teacher.json` (nothing was adjusted after the first run; the choices below are the plan's):

- **Model.** DA3METRIC-LARGE (DINOv2-L + DPT, 334 M trainable parameters), network input 504 x 280, metres = canonical depth x f / 300 with f = mean(fx, fy) of the network input (`da3metric.py`). Training predicts log canonical depth (the head's exp output); labels become `ln(depth_m * 300 / f)` with the f of the augmented sample, so crops / zoom change K consistently. The package's own forward (bf16 backbone, fp32 head, sky set to the 99th percentile) is used for every evaluation, and the step-0 evaluation reproduces the D1 numbers of the raw teacher exactly (0.104 / 0.119 / 0.153 / 0.217 / 0.287, 8.6 % failures).
- **Optimiser.** AdamW weight decay 0.01, encoder lr 5e-6, head 5e-5, 200 warmup steps, cosine to 2 %, grad clip 1, batch 8, 8000 steps planned, bf16 autocast, gradient checkpointing of the 24 DINOv2 blocks (monkeypatched, state-dict keys unchanged). 10.0 GiB peak allocated, 1.11 s / step median (GPU shared with other jobs: max 3 s), a 5-set evaluation every 500 steps takes 45-60 s.
- **Labels.** Tier 1 (direct LiDAR) on all frames with weight 1. Tier 2 only where the D0 `valid` flag is set **and the label is >= 3 m** (below 3 m it disagrees with every model: D1), weight `0.8 * clip(views / 10, 0.3, 1) * clip(1 - (sig_cm - 2) / 10, 0.4, 1)` (observation count and pose sigma). Every 2nd frame of 0014 + 0018 (6384 + 2861 frames), cached as u16 cm + u8 weight at 640 x 360.
- **SANPO** (read in place): real chest / real head / synthetic, depth u16 cm; real depth >= 79.5 m invalid (CREStereo clamp), everything < 0.3 m or > 100 m invalid. Sessions are sampled uniformly, ~5 % of the sessions (md5 of the id) are held out as SANPO val (35 real, 98 synthetic sessions; 120 evenly spread frames per kind). Mixing (B): per sample iid, iPhone 0.50, real chest 0.25, real head 0.15, synthetic 0.10 (= 50 / 50 with 0.5 / 0.3 / 0.2 within SANPO).
- **Losses.** Weighted L1 on log depth + 0.5 x SILog (lambda 0.5), per image; multi-scale (1, 2, 4, 8) gradient matching of `ln(student) - ln(frozen original teacher)` over non-sky pixels (the level may move, the structure may not); L1 of the sky head to the frozen teacher's (weight 0.1). Weights 1 / 1 / 0.1.
- **Augmentation.** Crop 0.6-1 of the frame (p 0.6, K updated), roll / pitch of the camera with sd 2.5 deg, limit 6 deg (p 0.5; the homography `K R K^-1` warps the image, the depth is warped with the per-pixel z' = z * r3 . K^-1 p so the labels stay metric), horizontal flip, colour jitter + noise. Identity geometry = the exact DA3 resize path. CPU tests check the K, crop, flip and rotation maths against projected 3D points.
- **Not used:** LoRA (implemented and unit-tested, `model.lora_rank`; the forgetting trigger did not occur: SANPO-val and 0019 never got worse together with a better iPhone train probe, see below).

Timings: arm B 8000 steps 09:22-12:01 (2 h 40 min including 17 evaluations); arm A 12:02-14:15, stopped by hand after 6500 of 8000 steps (see "Early stop").

## Ablation A vs B (selection set 0019, all tiers, AbsRel per band)

A = iPhone only, B = iPhone + SANPO. "best" = the checkpoint chosen by the 0019 selection score (0-20 m far bands, with a penalty for any near-band regression), "last" = the end of the run.

| model | 0-3 | 3-6 | 6-10 | 10-20 | 20-30 | fail % | SANPO chest | SANPO head | SANPO synthetic | iPhone train probe |
|---|---|---|---|---|---|---|---|---|---|---|
| raw teacher | 0.104 | 0.119 | 0.153 | 0.217 | 0.287 | 8.6 | 0.352 | 0.456 | 0.192 | 0.154 |
| A best (step 1500) | 0.053 | 0.070 | 0.111 | 0.185 | 0.287 | 1.4 | 0.218 | 0.474 | 0.364 | 0.065 |
| A at step 6500 | 0.067 | 0.084 | 0.139 | 0.212 | 0.294 | 1.5 | 0.244 | 0.485 | 0.343 | 0.047 |
| **B best (step 4500)** | **0.053** | **0.070** | **0.112** | **0.178** | **0.255** | **1.5** | **0.125** | **0.406** | **0.110** | 0.063 |
| B last (step 8000) | 0.070 | 0.088 | 0.132 | 0.195 | 0.283 | 2.2 | 0.119 | 0.389 | 0.098 | 0.054 |

SANPO columns are all-band AbsRel on held-out sessions. Full curves of both arms (every 500 steps): `teacher/report.md`, `teacher/curves.png` (generated by `train_teacher.py report`).

**Opus's read confirmed.** On 0019 the two arms are the same at their best checkpoints (identical near range, 6-10 m 0.111 vs 0.112, 10-20 m 0.185 vs 0.178, 20-30 m 0.287 vs 0.255; a difference inside the checkpoint-to-checkpoint noise below). On SANPO B is far better where it matters for other devices: chest 0.125 vs 0.218 (raw 0.352), synthetic 0.110 vs 0.364 (A is **worse than the raw teacher**, 0.192: fine-tuning on one phone forgets what the model knew about other scenes and cameras), head 0.406 vs 0.474 (A also worse than raw 0.456). So SANPO costs nothing on the iPhone walk and prevents the forgetting.

Observations behind the curves:
- **Overfitting of A.** The iPhone train probe keeps improving (0.077 -> 0.047) while 0019 gets worse after step 1500 (6-10 m 0.111 -> 0.139-0.181, a collapse at step 4000: 0.220 / 0.286, 7.6 % failures) and SANPO synthetic / head get worse than the raw model. A is two recordings: it memorises them.
- **B early on pulled the far range the wrong way**: at steps 500-1000 the 0019 far bands were worse than raw (10-20 m 0.239 at 1000) with a negative far bias (-0.18 .. -0.34 at 10-30 m) because the SANPO real labels disagree with the iPhone-calibrated scale in opposite directions (raw teacher vs SANPO real chest: median ln ratio +0.13 .. +0.35 too far; head -0.10 .. -0.54 too near, growing with depth; synthetic ~0). B then settled: late 0019 bias -0.09 / -0.11 / -0.18 at 6-10 / 10-20 / 20-30 m.
- **Checkpoint noise is large.** 0019 is one 40-second walk: neighbouring evals differ by 0.01-0.03 AbsRel at 6-20 m (B: 0.112 at step 4500, 0.137 at 5000, 0.131 at 5500, then 0.124-0.132). The chosen step 4500 is the best of 17 evaluations on the selection set, so its 0019 numbers are optimistic; the smooth late level of B is 0.13 / 0.19 at 6-10 / 10-20 m. 0021 below is the honest number.
- **No LoRA trigger.** SANPO-val did not worsen while iPhone train improved in B (both improve); only A shows that pattern, and A is not the chosen arm.

## Gate D2

| criterion (0019, all tiers) | threshold | B best (RC) | A best | raw teacher | D1 best (DA3-BASE + per-frame plane) |
|---|---|---|---|---|---|
| 0-3 m | <= 0.104 (no regression) | **0.053 pass** | 0.053 pass | 0.104 | 0.071 |
| 3-6 m | <= 0.119 (no regression) | **0.070 pass** | 0.070 pass | 0.119 | 0.083 |
| 3-6 m target | <= 0.083 | **0.070 pass** | 0.070 pass | 0.119 | 0.083 |
| 6-10 m | <= 0.095 (25 % better than D1 best) | 0.112 **fail** | 0.111 fail | 0.153 | 0.127 |
| 10-20 m | <= 0.149 | 0.178 **fail** | 0.185 fail | 0.217 | 0.199 |
| frame failures (delta1 < 0.5) | < 9 % | **1.5 % pass** | 1.4 % pass | 8.6 % | 0.8 % (plane frames only) |

Far-range gate: **not met** (12 % / 11 % better than D1's best at 6-10 / 10-20 m, 27 % / 18 % better than the raw teacher). The 3-6 m target is met, so the relative + plane form is not needed as the student fallback.

## Test: 0021, scored once (B best, 1360 frames, tiers 1 + 2)

| model | 0-3 | 3-6 | 6-10 | 10-20 | 20-30 | all | frame failures |
|---|---|---|---|---|---|---|---|
| **Depth-Teacher-HKM26.1.2-504 (B best)** | **0.062** | **0.056** | **0.098** | **0.184** | **0.271** | **0.065** | **0.7 %** |
| raw DA3METRIC-LARGE @ 504 | 0.088 | 0.087 | 0.125 | 0.213 | 0.287 | 0.092 | 2.9 % |
| DA3-BASE @ 504 + per-frame plane (D1 best) | 0.073 | 0.074 | 0.115 | 0.213 | 0.287 | 0.079 | 0.1 % (1230 frames with a plane) |
| today's Lab: DA2 + plane track | 0.141 | 0.104 | 0.146 | 0.301 | 0.490 | 0.131 | 7.8 % |

Against the raw teacher: -30 % / -36 % / -22 % / -14 % / -6 % per band (0-3 ... 20-30 m). Against D1's best: 0-3 m -15 %, 3-6 m -24 %, 6-10 m -15 %, 10-20 m -14 %. On 0021 the near range clearly generalises (these are different walks of the same phone); the far range improves less (as on 0019). The same model on 0019 is in `teacher/eval/test-B.json`. 0021 was not used for any choice (checkpoint, step, recipe).

## Early stop (new rule, learned/README.md "Training rule")

- Implemented in `train_teacher.stop_reason` (unit-tested): stop after 3 evals without a new best, when the best is older than 20 % of the planned steps, or after 3 consecutive worse evals; the step-0 raw weights count as the baseline; the reason is logged (`log.jsonl` line with `stop`, `[train] EARLY STOP`). Keys `stop_patience` / `stop_frac` in `teacher.json`. The same function is to be reused in D4.
- **Both D2 runs started before the rule.** A was stopped by hand at about step 6400 (its last logged evaluation is step 6500; best step 1500; by the rule it would have stopped at step 3000, three evals after 1500). B ran to 8000. Under the rule B would have stopped at step 4000 (best of that time: step 2500, 0.139; steps 3000, 3500, 4000 brought no new best), i.e. **before the step-4500 checkpoint that became the release candidate**, which is the best of the whole run (0.1256). Reported so the rule's cost is visible: with noisy 0.5-step evals on one validation walk, the patience of 3 would have stopped B 500 steps before its best checkpoint. A longer eval list or a smoothed score would be worth considering for D4.
- The best checkpoint of each arm is kept (`A/best.pt` step 1500, release candidate = B step 4500), plus `last.pt` (weights only; A: step 6500, B: step 8000).

## SANPO head camera: diagnosis (raw teacher, A, B; `diag_sanpo.py`, full tables `teacher/diag/report.md`)

960 frames: 6 evenly spread frames of each camera of 80 real sessions that have both (train and held-out sessions together; B and A saw the train ones). Per frame AbsRel over labels 0.3-30 m; the oracle scale is per frame.

| | chest (ZED 2i) | head (ZED Mini) |
|---|---|---|
| fx (1280 px) / horizontal FOV | 1144 / 58.4 deg | 798 / 77.5 deg (iPhone: 903 / 70.5 deg) |
| label valid fraction | 1.00 | 0.93 |
| ground plane fitted in the labels | 100 % | 94 % |
| camera height (plane fit): median, p10-p90 | 1.34 m, 1.17-1.54 | 1.67 m, 1.26-2.46 |
| camera pitch below horizon: median, p10-p90 | +10.4 deg, 3-19 | -0.7 deg, -13 to +13 |
| floor residual (label noise on a flat floor), RMS | 0.5 % | 0.7 % |
| raw teacher: mean AbsRel / after per-frame oracle scale | 0.321 / 0.167 | 0.449 / 0.346 |
| raw: frames with delta1 < 0.5 | 40 % | 63 % |
| raw: median ln oracle scale / sd | -0.26 / 0.25 | -0.04 / 0.62 |
| A (iPhone only): AbsRel / after scale / bad frames | 0.200 / 0.133 / 16 % | 0.472 / 0.300 / 99 % |
| B (iPhone + SANPO): AbsRel / after scale / bad frames | 0.123 / 0.111 / 3 % | 0.389 / 0.318 / 21 % |
| B: median ln oracle scale / sd | -0.04 / 0.19 | -0.31 / 0.50 |

Held-out sessions of the earlier table (B best, step 4500): chest 0.125, head 0.406 all-band AbsRel; head per band 0.32 / 0.31 / 0.48 / 0.47 / 0.39 (0-3 ... 20-30 m) against chest 0.09 / 0.08 / 0.14 / 0.18 / 0.18.

1. **Label quality is not the cause.** The head labels are slightly less complete (valid 0.93 vs 1.00) and the noise on a flat floor is about the same (0.7 % vs 0.5 % relative RMS). The error is **not concentrated**: 46 of 80 head sessions have a mean AbsRel above 0.3 (chest 37 of 80 with the raw model), the worst 10 % of the sessions carry 28 % of the head error (chest 21 %). It is also not a far-range label problem: the head error is as large at 0-3 m (0.30-0.32) as at 10-20 m.
2. **Mostly structure, not scale.** The per-frame oracle scale removes 23 % of the head error (0.449 -> 0.346) against 48 % of the chest error (0.321 -> 0.167); B on head: 0.389 -> 0.318. A scale / height prior would therefore not fix the head; what remains after scale is perception: a camera that looks level or upward (pitch median -0.7 deg, up to 13 deg upward) sees buildings, sky and people, with no floor in the lower image.
3. **Pitch matters, height much less.** Within the head camera the raw scale does not depend on height (Spearman -0.02) and AbsRel hardly does (+0.11); AbsRel falls with looking down (-0.26). Pooled over both cameras, by the pitch of the labelled floor: AbsRel 0.427 (looking level / up, 274 head + 36 chest frames), 0.356, 0.291 (looking down >= 10 deg, mostly chest). By height tercile: 0.416 (< 1.36 m), 0.243 (1.36-1.63 m), 0.414 (> 1.63 m): the middle band, where both cameras overlap, is the best. On the chest alone the scale does follow the height (rho +0.47: the higher the camera, the less too-far the raw metres), i.e. the model has an implicit camera-height prior and it is the iPhone-chest one.
4. **Intrinsics differ a lot, and the canonical focal is applied correctly to both** (each camera's own fx from `meta.json`, scaled to the network input; the implied focal f x (oracle scale) = 349 vs 450 used for chest, 301 vs 314 for head, so the head follows the f / 300 rule within 4 %). The chest lens (58 deg) is narrower than the iPhone's (70.5 deg); the raw teacher is 30 % too far on it (oracle scale 0.77), i.e. an unusual FOV costs scale accuracy even with the right f; the head lens (77.5 deg) is close to the training range and its median scale is right (-0.04), but its per-frame scale spreads (sd 0.62).
5. **A vs B on the head.** Mean AbsRel raw 0.449, A 0.472, **B 0.389**; bad frames (delta1 < 0.5) raw 63 %, A **99 %**, B **21 %**; median ln oracle scale raw -0.04, A +0.34 (predicts 40 % too near), B -0.31 (too far). Training on the iPhone chest alone (A) moves the head scale the wrong way (the model learns "camera at the chest, tilted down 7-24 deg"); B repairs most of the failures but overshoots the median by -0.31 on this sample (pixel-median bias on held-out head sessions is +0.02: the per-frame oracle scale is dominated by far, noisy pixels) and keeps a 0.39-0.41 AbsRel. SANPO head is weighted 0.15 of the B batches.

**Conclusion.** The head-camera error is mostly structural and tied to viewing geometry, not to label noise or a few bad sessions: a level or upward-looking camera at 1.3-2.5 m with a different FOV puts the model outside the regime that the iPhone chest data and its implicit "camera at 1.3 m looking down 7-24 deg" prior cover, and fine-tuning on one phone at one mount makes that worse (A: 99 % bad head frames). For other phones the same applies in proportion to how far their FOV, height and pitch are from the training set: expect scale errors of 25-40 % and a higher failure rate on any mount unlike the iPhone chest walk (head, bag, handheld) unless the data covers the mount. For D4 (student): (1) keep SANPO real chest / head / synthetic in the mix (B, not A); (2) make the geometry an input: condition the student on camera height above ground (user height x mount ratio, already in the Lab config) and the IMU pitch (gravity is always available on phones), via a small FiLM or token on the canonical depth, and use the plane anchor as a check / fallback where a floor is visible; (3) augment geometry: stronger pitch (the +-6 deg of D2 does not reach the head's +-13 deg, use +-20 deg with correct z' of the labels, as built in `teacher_geom.warp_depth`), vertical-FOV / zoom crops for lens differences, and more head-like sessions (the iPhone data has none; a user head-mount walk of a few minutes would be the most valuable single capture); (4) report per mount, not pooled.

## Known issues and notes

- **Far-range gate missed** (6-20 m). Far labels of the iPhone walks are tier 2 only (2 % of the pixels at 10-20 m, geometry-bound, residual travel bias 0.06-0.54 m at 10 m, D0), and SANPO real far depth is stereo with its own bias; both are noisy supervision. The far error is also the larger share of structure (D1: only 13-28 % of it is scale). More LiDAR walks (D0 "biggest single lever") are the way; the A-B comparison shows SANPO does not hurt far and helps it a little.
- **Selection noise:** one validation walk, evaluations 0.01-0.03 apart; the release candidate is the best of 17 and its 0019 numbers are optimistic (0021 confirms the near range, and the far range at a smaller gain).
- **SANPO real labels are not clean metric ground truth** (opposite raw biases for chest / head, depth-dependent): SANPO val AbsRel measures agreement with CREStereo depth. Its chest 0.125 / head 0.406 should be read as a relative measure between runs.
- **Portrait footage is not covered**: SANPO and the iPhone walks are landscape 16:9, the network input is 504 x 280 only; the DPT head and RoPE-free ViT accept other shapes (the benchmark did 924 x 518) but none was trained.
- **A was stopped by hand** and B ran past the rule (see Early stop). A's `last.pt` is the step-6500 weights.
- The lr 5e-5 of the head is probably high for A (collapse at step 4000, 0019 failures 7.6 %); not tuned, since B is the chosen arm.
- The 0021 benchmark rows other than B are from D1 (`bench/report.json`), same frames and metric code. The D1 plane rows cover only the frames with a plane fit.
- Cleanup: the label cache (`teacher/cache/`, 7.3 GB, minutes to rebuild with `train_teacher.py cache`) was deleted, no container or waiter is left; `teacher/sanpo_index.json` (4 MB, 1 min to rebuild) is kept.
