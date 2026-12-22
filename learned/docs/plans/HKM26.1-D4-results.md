# HKM26.1 D4 results: student pilots and the control run (2026-12-20)

Code: [`../../depth/`](../../depth/) (`train_student.py`, `student.py`, `student_losses.py`, `student.json`, `student_report.py`, `run_pilots.sh`; how to run: README, "D4: student training"). Nothing is committed.
Data: `~/media/hackeye-models/learned/depth/student/` (`Depth-HKM26.1.4-<arch>-<res>[-noteacher].pt` = the best checkpoint of each run, `<run>/{log.jsonl,config.json,eval_*.json}`, `<run>.log`, `report.md` (every eval of every run), `curves.png`, `shakedown/` logs).
Teacher / labels: D2 `Depth-Teacher-HKM26.1.2-504.pt`, D3 corpus (144k samples). Validation 0019 (583 frames, tiers 1 + 2, the D1 / D2 metric code); **0021 was not touched**.

## Result in short

- **Both pilots beat today's Lab (DA2-S + plane) at every band by a wide margin** and are close to the teacher on 0019 (table below): 0.061-0.072 / 0.072-0.078 / 0.112-0.119 / 0.179-0.192 / 0.254-0.302 AbsRel at 0-3 / 3-6 / 6-10 / 10-20 / 20-30 m against DA2 + plane 0.185 / 0.213 / 0.324 / 0.451 / 0.605, frame-failure rate 1.5-1.7 % against 46 %.
- **FastViT-S12+FPN @ 640x352** (8.7 M) is the better far-range model (10-30 m equals the teacher), **DA3-S @ 448x252** (25 M, DA3-SMALL init) the better near-range model (0-3 m 0.061, within 15 % of the teacher). Their 0019 selection scores are a tie (0.1121 vs 0.1092) inside the checkpoint noise (0.01-0.03).
- **A14 timing has not arrived** (no `BENCH|` lines, no `a14_depth_candidates.md` in `~/repos/HackEye/Apple/memory/`, no new branch on `origin`, checked at the end of the session). **No final architecture can be recommended yet**; see "Recommendation".
- **Teacher contribution (control runs):** large at 10-30 m for FastViT (10-20 m 0.179 with the teacher, 0.346 without; 20-30 m 0.254 vs 0.536), none visible for DA3-S on 0019 (its prior already carries the far range; the control's best checkpoint is step 2000, see caveats), and **negative on SANPO val** in both architectures (the control trains with a larger SANPO GT share and is better there). Details below.
- **Pilots stopped by the rule while still improving on the training loss, at 55 % (FastViT) and 70 % (DA3-S) of the schedule with the cosine learning rate at 0.4 (FastViT) and 0.2 (DA3-S) of its peak**, so neither has seen the end of the annealing. The selection score of one walk (0019) is too noisy for a patience of 4 evals; see "Known issues". Whether the pilots are good enough to be the release run is for Opus / the user; my recommendation is a full-schedule re-run of the chosen architecture with weight averaging.

## Shakedown (before the pilots; `student/shakedown/`)

`train_student.py` had never run on data. 200-step smoke runs of fastvit, zip15, zip10 (diverging learning rate on purpose, for the stop rule) and da3s, a resume test and an `eval` of a saved checkpoint. Checked: finite losses, the domain mix (`doms` in the log matches the config), temporal pairs (`temporal_used` 0.6-0.8 of the label pixels), conditioning fed (iPhone / SANPO chest / head carry height + pitch, Vistas / synthetic zeros, 15 % dropout), early-stop bookkeeping (stops at the expected evals, reason in `log.jsonl`), best / last save and load, resume, eval of a saved checkpoint reproduces the in-run number exactly. A 300-sample alignment check of the pseudo-label against the LiDAR / SANPO label **inside the augmented sample** (median ln ratio: LiDAR -0.002, chest +0.008, synthetic -0.033, head +0.051) confirms the warps, flips and crops keep image and labels aligned.

Bugs found and fixed:

| Bug | Fix |
|---|---|
| The D2 label cache (`teacher/cache`) had been deleted after D3 | rebuilt for 0014, 0018, 0019 (`train_teacher.py cache --rec 0014 0018 0019`; 0021 deliberately not built, 1 min on CPU) |
| ZipDepth: `ValueError: Expected more than 1 value per channel` when one sample of a batch had a temporal pair (global-context BatchNorm sees a (1, C, 1, 1) tensor) | the pair frames now go through the same forward as the batch (also faster); unit test with a lone pair |
| 10 loader workers each spun up one BLAS / OpenMP thread per core: 0.35 CPU-s per sample instead of 0.03, load average 60, GPU 50 % idle, 0.71 s/step | `OMP/MKL/OPENBLAS_NUM_THREADS=1` before numpy loads + `cv2.setNumThreads(1)`: 0.37 s/step (FastViT), 0.2-0.3 s/step (DA3-S). (A `worker_init_fn` doing it deadlocked the forked workers, removed.) |
| `student.json` had stop 3 evals / 20 %, the README rule is 4 / 25 % | set to 4 / 0.25 (FastViT was resumed from step 6000 with the corrected rule; no other effect) |
| `--no-teacher` still drew 15 % unlabeled iPhone frames | removed from the control mix; the LiDAR : SANPO ratio stays 35 : 30 as in the main run (LiDAR 0.54, SANPO 0.46) |

## Data decisions (D3 findings turned into rules; `batch_loss`, `student.json`)

| Source | Rule |
|---|---|
| iPhone LiDAR (tier 1 / 2) | weight 3, L1 + SILog on log canonical depth; the teacher pseudo-label of the same frame fills the pixels without LiDAR (Laplacian NLL, scale = 0.05 + flip-TTA disagreement, clamp 0.6); iPhone frames without a LiDAR record: pseudo-label only |
| SANPO real chest, synthetic | **GT is the truth** (teacher agrees: median ln ratio +0.003 / -0.017), teacher only where the GT is invalid |
| SANPO real head | teacher and GT disagree (D3: AbsRel 0.48, p90 frame 57 % too far). **GT at weight 0.3 and only where |ln teacher/GT| <= 0.3** (71 % of the head GT pixels agree); no teacher term on pixels that have a head GT (the teacher is not trusted where it contradicts the GT, nor the GT where it contradicts the teacher). Reason: neither label is verified on that camera, the agreeing pixels are the shared information, a pure down-weighting would keep the 57 %-too-far scale bias |
| Vistas | scale-and-shift-invariant loss to the teacher's relative depth only (weight 0.5) |
| Gradient / edge loss | dense target = pseudo-label where the TTA disagreement < 0.15, else the SANPO GT |
| Temporal | D0-pose-warped LiDAR points between two frames 1-3 rows apart (35 % of the LiDAR samples, gap <= 0.6 s) |
| Mix | LiDAR 0.35, iPhone pseudo 0.15, SANPO chest 0.12, head 0.12, synthetic 0.06, Vistas 0.20 (first guess, not tuned) |

Recipe: batch 24 (FastViT, lr 2e-4 / 1e-3), 16 (DA3-S, 5e-5 / 5e-4), AdamW, cosine over 40 000 steps with 300 warm-up, bf16, FOV crops, +-20 deg pitch, roll, flip, colour; eval every 2000 steps; selection = mean 0019 AbsRel over 0-3 / 3-6 / 6-10 / 10-20 m.

## Pilot tables (best checkpoint by the selection score; `eval_best.json`)

0019 (583 frames) AbsRel per band, frame-failure rate (delta1 < 0.5), SANPO val (120 frames per kind, all-band AbsRel, zero conditioning):

| model | 0-3 | 3-6 | 6-10 | 10-20 | 20-30 | all | fail % | SANPO chest | SANPO head | SANPO synth |
|---|---|---|---|---|---|---|---|---|---|---|
| DA2-Metric-S + plane track (Lab today, D1) | 0.185 | 0.213 | 0.324 | 0.451 | 0.605 | 0.212 | 46 | - | - | - |
| Teacher `Depth-Teacher-HKM26.1.2-504` (D2, 504 px) | 0.053 | 0.070 | 0.112 | 0.178 | 0.255 | - | 1.5 | 0.125 | 0.406 | 0.110 |
| **FastViT-S12+FPN 640x352** (step 14000 of 22000 run, 8.7 M) | 0.072 | 0.078 | 0.119 | 0.179 | 0.254 | 0.080 | 1.7 | 0.294 | 0.633 | 0.274 |
| **DA3-S 448x252** (step 20000 of 28000 run, 25 M) | 0.061 | 0.072 | 0.112 | 0.192 | 0.302 | 0.072 | 1.5 | 0.347 | 0.613 | 0.288 |
| FastViT control, no teacher (step 2000 of 10000) | 0.071 | 0.090 | 0.163 | 0.346 | 0.536 | 0.091 | 2.4 | 0.217 | 0.398 | 0.225 |
| DA3-S control, no teacher (step 2000 of 10000) | 0.064 | 0.092 | 0.138 | 0.181 | 0.277 | 0.083 | 2.1 | 0.460 | 0.368 | 0.267 |

Against the teacher (relative, D4 gate "within 15 % at every band", reference only, the gate itself is on 0021): FastViT +36 % / +11 % / +6 % / +1 % / -0 % (fails at 0-3 m), DA3-S +15 % / +3 % / 0 % / +8 % / +18 % (fails at 20-30 m, 0-3 m borderline). Better than DA2 + plane at every band, both. Median bias per band (pred - gt, relative): FastViT +0.035 / +0.005 / -0.045 / -0.085 / -0.215; DA3-S +0.025 / +0.005 / -0.045 / -0.135 / -0.305: both predict too near at long range (underestimate), DA3-S more.

- Conditioning: with `--no-cond` (zeros) 0019 is the same or better (FastViT 0.083 vs 0.080 all-band, DA3-S 0.069 vs 0.072): on a single mount (chest 1.35 m) the conditioning does nothing, as expected; it can only matter on other mounts, which are not in the validation data. SANPO with the kind's mount height and pitch 0 (`--sanpo-height`): chest 0.266 / 0.307 (FastViT / DA3-S), head 0.732 / 0.671 (worse), synthetic unchanged. SANPO val frames carry no pitch, so this is a weak test.
- Eval wall: 20-40 s per set per checkpoint.

## Control run: what the teacher adds (same architecture and recipe, `--no-teacher`)

Both control runs were stopped by the rule at step 10 000 (best = step 2000, the first eval). Matched steps, `0019 score / 0019 10-20 m AbsRel / SANPO chest AbsRel`:

| step | FastViT | FastViT no teacher | DA3-S | DA3-S no teacher |
|---|---|---|---|---|
| 2000 | 0.134 / 0.229 / 0.41 | 0.168 / 0.346 / 0.22 | 0.279 / 0.489 / 0.29 | 0.119 / 0.181 / 0.46 |
| 4000 | 0.225 / 0.355 / 0.31 | 0.214 / 0.381 / 0.20 | 0.142 / 0.259 / 0.50 | 0.174 / 0.299 / 0.20 |
| 6000 | 0.133 / 0.197 / 0.34 | 0.182 / 0.365 / 0.19 | 0.234 / 0.400 / 0.38 | 0.174 / 0.307 / 0.22 |
| 8000 | 0.132 / 0.183 / 0.35 | 0.201 / 0.379 / 0.18 | 0.140 / 0.242 / 0.49 | 0.138 / 0.229 / 0.24 |
| 10000 | 0.113 / 0.170 / 0.24 | 0.179 / 0.298 / 0.20 | 0.190 / 0.346 / 0.32 | 0.243 / 0.431 / 0.16 |

Reading (to be treated with care, one run per cell, per-eval noise 0.02-0.05):

1. **FastViT: the teacher is what gives the far range.** From step 6000 on the teacher run is better at every eval (score 0.113-0.133 vs 0.179-0.201), and at the best checkpoints 10-20 m is 0.179 vs 0.346 and 20-30 m 0.254 vs 0.536. LiDAR labels are almost absent beyond 10 m (tier 2 only, 2 % of the pixels at 10-20 m, D3), SANPO GT does not transfer far to the iPhone; the dense pseudo-label is the only far supervision. Near range (0-3 / 3-6 m) is the same with and without teacher at their best checkpoints (0.072 vs 0.071, 0.078 vs 0.090).
2. **DA3-S: no clear teacher gain on 0019.** The no-teacher run reaches 0.119 at step 2000 (10-20 m 0.181, as good as the best teacher run) and then wanders between 0.14 and 0.24 like the teacher run does; the pretrained DA3-SMALL already holds a far-range prior. The control's "best" is a first-eval lucky checkpoint, so the 0019 table row above overstates it and the matched-step table is the fair comparison: at equal steps the two DA3-S runs are indistinguishable on 0019.
3. **SANPO val: the control is better**: chest 0.16-0.24 (DA3-S control, steps 4k-10k) and 0.18-0.22 (FastViT control) against 0.29-0.50 and 0.24-0.41 with the teacher; the head 0.37-0.40 vs 0.53-0.66 (FastViT). It sees a SANPO GT share of 0.46 against 0.30 and no competing teacher or Vistas samples. The teacher's labels do not help SANPO because the GT is already supervised there; the dilution costs it. Mix tuning (more SANPO share in the main run) is the cheap lever.
4. **People / vehicle pixels were not evaluated** (needs the class grids of `bench.py prepare`, not implemented in `train_student.py eval`).

Consequence for the plan: skipping D2 / D3 for a retrain of a FastViT-class student on new recordings **costs the far range** (10-30 m AbsRel doubles); with a pretrained DA3-S the teacher stage is not visibly needed on 0019 in this experiment, but the 0019 evidence for DA3-S is weak (no run converged). The per-band weighting option of the plan (teacher weight per band) is supported for FastViT: the teacher matters beyond 6 m.

## Curves

`student/curves.png` (0019 AbsRel per band, SANPO chest, failure rate, training loss, LiDAR label loss, all four runs), every eval of every run in `student/report.md`. Selection scores of the two pilots over the evals:

| run | scores at steps 0, 2k, 4k, ... |
|---|---|
| FastViT | 0.547, 0.134, 0.225, 0.133, 0.132, **0.113**, 0.122, **0.112** (14k), 0.135, 0.149, 0.119, 0.123 (stop at 22k) |
| DA3-S | 0.760, 0.279, 0.142, 0.234, 0.140, 0.190, 0.128, 0.137, 0.114, 0.127, **0.109** (20k), 0.126, 0.118, 0.121, 0.117 (stop at 28k) |

Wall time: FastViT 2 h 20 min (22 000 steps, 0.37 s/step, restarted once from step 6000), DA3-S 1 h 46 min (28 000 steps), controls 40 min and 67 min. VRAM 7-9 GiB, Lab untouched, GPU shared only with the final evaluations.

## Known issues and surprises

1. **The student is far worse than the teacher on SANPO** (chest 0.29-0.35 vs 0.125, synthetic 0.27-0.29 vs 0.11, head 0.61-0.63 vs 0.41) **also on SANPO training frames** (100 random frames per kind, FastViT: chest 0.23-0.27, synthetic 0.25, head 0.70-0.78; the teacher's pseudo-label vs GT on the same frames 0.12 / 0.10 / 0.57). So this is under-fitting of the diverse SANPO domain, not a generalisation gap, and it is largest where capacity and training time matter. The iPhone domain (the product's domain) is fine.
2. **Early stop on one noisy walk.** 0019 selection scores jump by 0.02-0.09 between consecutive evals at a high learning rate (FastViT: 0.134, 0.225, 0.133), while the training loss falls monotonically (`curves.png`) and SANPO val keeps improving. The 4-evals / 25 % rule stopped both pilots before the learning rate had annealed, so the checkpoints are "best of a noisy high-LR phase". Not changed here (user rule); suggestion for the release run: weight averaging (EMA) of the weights for evaluation and checkpoints (standard, removes most of the noise), and/or the rule applied to a score that also includes the SANPO val sets (or a moving average of the last 2-3 evals).
3. **The control runs stop at step 2000 / 10000 by the same noise**, so the "no teacher" rows are early checkpoints; the matched-step table is the fair view.
4. **Canonical depth is defined at the model's own input width** (f of the network input / 300): FastViT 640x352 and DA3-S 448x252 are not interchangeable; the runtime must de-canonicalise with the focal at the model input size (as the D4-prep note says for the export).
5. Far-range under-prediction (bias -0.09 to -0.31 at 10-30 m): inherited from the teacher's own far-range error (D2) plus the missing labels beyond 10 m.
6. The head camera: AbsRel 0.4 for the control and 0.6 for the pilots, with 52-96 % of the head frames failing delta1 < 0.5 (the same structural problem the teacher has, D2 diagnosis). The head is down-weighted and filtered in training; the mount-height conditioning cannot help without recordings at other heights.
7. Not done: people / vehicle pixel breakdown, 0021 (reserved for the final pick), portrait, Core ML export of the trained weights (the A14 packages are the untrained candidates), INT8 evaluation.
8. `student.json` weights and the mix are first guesses; no hyper-parameter search was done (one run per cell).

## Recommendation (architecture status)

- **Timing is the missing input.** Rule from the plan: the most accurate candidate within <= 25 ms median / <= 30 ms p90 on the A14.
- **If both pass the budget:** DA3-S @ 448x252 on near-range accuracy and the foundation prior (generalisation to other mounts and users is the user's requirement; it needs fp16 / `int8` conv-only, attention in fp16, one fixed shape per package), FastViT otherwise on far range, INT8 safety (0.012 round-trip error), 3x fewer parameters and the larger input. The two are within noise on the 0019 score; with the teacher FastViT is better beyond 10 m, DA3-S below 6 m. For a navigation aid for a walking user the 0-10 m range matters most, which favours DA3-S, but its 20-30 m error (0.30) and long-range under-prediction are the worst of the two.
- **If DA3-S fails the timing** (the D4-prep guess: the ANE is slow for attention): FastViT-S12+FPN at 640x352 (or 512x288, retrained) is the candidate with a ready pilot. If neither passes, the D4-prep fallback list applies (smaller input, pruned ViT).
- **If ZipDepth wins on timing:** a zip run is needed (nothing trained yet); expect a from-scratch CNN to behave like FastViT-without-ImageNet and to depend on the teacher; INT8 needs QAT.
- The pilots are the starting point of the release run, not the release: re-run the chosen architecture for the full schedule with EMA weights and a less noisy stop score before D5, and raise the SANPO share (finding 3 of the control).
