# HKM26.1.6 results: release run, two checkpoints, D4 gate on 0021 (2026-12-21)

Plan: [`HKM26.1-D4-release.md`](HKM26.1-D4-release.md). Code: `depth/train_student.py` (`combined_score`, `--stop-at`, `--select-band-only`, `--no-early-stop`, `--fine-eval-every/--fine-eval-from`, `--keep-from`), `depth/run_release.sh`, `depth/run_phone.sh`, `depth/export_student.py --prefix`.
Data: `~/media/hackeye-models/learned/depth/student/` (`Depth-HKM26.1.6-fastvit-640x352-{combined,phone}.pt`, run dirs `fastvit-640x352-rel/` and `fastvit-640x352-phone/` with `log.jsonl` + `config.json`, logs `*.log`), `release/{combined,phone}/` (Core ML packages, `ref/`, `manifest.json`, `export_report.json`), `release/eval-{combined,phone}.json` (0021, 0019, SANPO).

## What was run

Both runs: FastViT-S12 + FPN, 640x352, ImageNet start (not the pilot), the 40 000-step cosine schedule (300 warm-up), EMA 0.999, batch 24, seed 0, loader 10 workers x prefetch 4 (free RAM 27 GiB before launch, VRAM 8 GiB used; no OOM, no crash). New mix: lidar 0.30, iphone_pseudo 0.15, sanpo_real_chest 0.20, sanpo_real_head 0.12, sanpo_synthetic 0.08, vistas 0.15 (now the default in `student.json`).

1. **Release run `rel` (combined score).** Selection score = mean of the 0019 band score (0-3 / 3-6 / 6-10 / 10-20 m) and the SANPO real-chest val AbsRel (`select.sanpo`, `sanpo_weight 0.5`; both parts logged). Eval every 2000, early stop on (patience 4 evals / 25 % steps). **Stopped by the coordinator at step 22 300 (not by the early-stop rule, not a crash)** after the eval at 22 000, because the 0019 bands drifted worse from step 14 000 while SANPO kept improving. Best = **step 22 000**, combined 0.1776 (band 0.1175, SANPO chest 0.2378) = `Depth-HKM26.1.6-fastvit-640x352-combined.pt`. 0.37-0.38 s/step.
2. **Rerun `phone`.** Same config, seed, mix and loader, same 40 000-step schedule, ended at step 18 000 with `--stop-at`. Eval every 2000 to 10 000, then every 1000; the EMA of every eval from 10 000 kept; selection = lowest 0019 band score; no early stop. Best = **step 15 000**, band 0.1141 = `Depth-HKM26.1.6-fastvit-640x352-phone.pt`; the other per-eval copies were deleted.

**Reproducibility check (asked for):** the rerun did not retrace run 1. Step 2000 band 0.1331 vs 0.1266 and step 4000 0.1392 vs 0.1291 (differences +0.0065 / +0.010, outside the +-0.003 asked). GPU non-determinism and the loader's worker timing differ between runs; the trajectories then converge (step 10 000 0.1186 vs 0.1167). The step-14 000 value of run 1 (0.1118) was not recovered: the best of the rerun is 0.1141. This is the same +-0.003 checkpoint noise already seen in HKM26.1.5.

## Curves (EMA evals; 0019 AbsRel per band, band = mean of the first four; SANPO = real-chest all-band AbsRel)

Run `rel` (combined): step 0 is the untrained model.

| step | 0-3 | 3-6 | 6-10 | 10-20 | 20-30 | band | SANPO chest | combined |
|---|---|---|---|---|---|---|---|---|
| 2000 | 0.063 | 0.084 | 0.142 | 0.217 | 0.304 | 0.1266 | 0.458 | 0.2923 |
| 4000 | 0.062 | 0.090 | 0.147 | 0.217 | 0.305 | 0.1291 | 0.384 | 0.2564 |
| 6000 | 0.058 | 0.081 | 0.135 | 0.204 | 0.294 | 0.1195 | 0.319 | 0.2191 |
| 8000 | 0.056 | 0.083 | 0.137 | 0.196 | 0.265 | 0.1179 | 0.315 | 0.2163 |
| 10000 | 0.056 | 0.079 | 0.133 | 0.199 | 0.271 | 0.1167 | 0.296 | 0.2064 |
| 12000 | 0.055 | 0.077 | 0.128 | 0.193 | 0.267 | 0.1135 | 0.277 | 0.1954 |
| 14000 | 0.054 | 0.076 | 0.126 | 0.191 | 0.264 | **0.1118** | 0.280 | 0.1958 |
| 16000 | 0.055 | 0.078 | 0.131 | 0.196 | 0.268 | 0.1149 | 0.272 | 0.1937 |
| 18000 | 0.057 | 0.081 | 0.133 | 0.197 | 0.273 | 0.1169 | 0.257 | 0.1870 |
| 20000 | 0.059 | 0.085 | 0.140 | 0.205 | 0.283 | 0.1220 | 0.250 | 0.1859 |
| 22000 | 0.057 | 0.080 | 0.134 | 0.198 | 0.272 | 0.1175 | 0.238 | **0.1776** |

Run `phone` (band-only selection):

| step | 0-3 | 3-6 | 6-10 | 10-20 | 20-30 | band | SANPO chest |
|---|---|---|---|---|---|---|---|
| 2000 | 0.069 | 0.089 | 0.149 | 0.225 | 0.312 | 0.1331 | 0.510 |
| 4000 | 0.064 | 0.100 | 0.159 | 0.234 | 0.311 | 0.1392 | 0.369 |
| 6000 | 0.058 | 0.083 | 0.141 | 0.210 | 0.286 | 0.1229 | 0.318 |
| 8000 | 0.065 | 0.079 | 0.139 | 0.206 | 0.274 | 0.1225 | 0.326 |
| 10000 | 0.056 | 0.079 | 0.135 | 0.204 | 0.273 | 0.1186 | 0.301 |
| 11000 | 0.054 | 0.080 | 0.141 | 0.212 | 0.284 | 0.1216 | 0.295 |
| 12000 | 0.054 | 0.078 | 0.135 | 0.200 | 0.274 | 0.1167 | 0.282 |
| 13000 | 0.054 | 0.078 | 0.136 | 0.205 | 0.271 | 0.1183 | 0.282 |
| 14000 | 0.058 | 0.075 | 0.135 | 0.203 | 0.268 | 0.1180 | 0.273 |
| 15000 | 0.054 | 0.074 | 0.131 | 0.197 | 0.263 | **0.1141** | 0.269 |
| 16000 | 0.053 | 0.077 | 0.135 | 0.203 | 0.277 | 0.1171 | 0.266 |
| 17000 | 0.054 | 0.077 | 0.135 | 0.201 | 0.275 | 0.1167 | 0.265 |
| 18000 | 0.056 | 0.082 | 0.140 | 0.204 | 0.277 | 0.1202 | 0.253 |

Observation: the two selection signals pull apart after about step 14 000. The 0019 bands (one 40 s phone walk) get slightly worse while SANPO (other cameras and walkers) keeps improving; the combined score follows SANPO, the band score follows the phone. Checkpoint noise on 0019 is about +-0.003. Against the HKM26.1.4 pilot (band 0.1121, SANPO chest 0.294) the new runs match it on 0019 and are much better on SANPO chest (0.238 / 0.269).

## D4 gate on 0021 (run once per checkpoint, after both were frozen; nothing retuned afterwards)

0021: 1360 frames, tiers 1 + 2, every 3rd frame, same metric code as D1 / D2 (the 0021 label cache was rebuilt with `train_teacher.py cache --rec 0021`, 1360 frames, identical to D2). AbsRel. Teacher and DA2-S rows are the recorded numbers of D2 / D1 (same frames, same code; D2 results "Test: 0021").

| model | 0-3 | 3-6 | 6-10 | 10-20 | 20-30 | all | frame failures |
|---|---|---|---|---|---|---|---|
| D2 teacher (DA3METRIC-LARGE fine-tune) | 0.062 | 0.056 | 0.098 | 0.184 | 0.271 | 0.065 | 0.7 % |
| today's Lab DA2-S + plane | 0.141 | 0.104 | 0.146 | 0.301 | 0.490 | 0.131 | 7.8 % |
| **student `combined` (step 22 000)** | 0.0781 | 0.0609 | 0.1029 | 0.2020 | 0.2922 | 0.0758 | 4.0 % |
| **student `phone` (step 15 000)** | 0.0794 | 0.0614 | 0.1006 | 0.1952 | 0.2875 | 0.0764 | 3.3 % |

Gate per band (student within 15 % of the teacher, i.e. <= 0.0713 / 0.0644 / 0.1127 / 0.2116 / 0.3117; better than DA2-S):

| band | limit (teacher +15 %) | combined | vs teacher | within 15 % | phone | vs teacher | within 15 % | better than DA2-S (both) |
|---|---|---|---|---|---|---|---|---|
| 0-3 m | 0.0713 | 0.0781 | +26 % | **FAIL** | 0.0794 | +28 % | **FAIL** | pass (-45 % / -44 %) |
| 3-6 m | 0.0644 | 0.0609 | +9 % | pass | 0.0614 | +10 % | pass | pass (-41 %) |
| 6-10 m | 0.1127 | 0.1029 | +5 % | pass | 0.1006 | +3 % | pass | pass (-30 % / -31 %) |
| 10-20 m | 0.2116 | 0.2020 | +10 % | pass | 0.1952 | +6 % | pass | pass (-33 % / -35 %) |
| 20-30 m | 0.3117 | 0.2922 | +8 % | pass | 0.2875 | +6 % | pass | pass (-40 % / -41 %) |
| timing | | 5.0-5.5 ms `.cpuAndNeuralEngine` on the A14 (run 2, same architecture and shape) | | pass | | | pass | |

**Verdict: the gate FAILS for both checkpoints, at 0-3 m only** (+26 % / +28 % against the teacher, limit +15 %). Every other band is within 15 % of the teacher, and both are better than DA2-S in every band by 30-45 %. The near band is the one that matters most for collision warnings; the gap is the near-range scale / structure error the teacher does not have. The frame-failure rate (delta1 < 0.5 per frame) is 4.0 % / 3.3 % against the teacher's 0.7 % and DA2-S 7.8 %.

phone vs combined on 0021: practically tied (all-band 0.0764 vs 0.0758); phone is better at 6-30 m (-0.002 .. -0.007) and has fewer failed frames (3.3 vs 4.0 %), combined is better at 0-3 m by 0.001. On the other sets: 0019 combined 0.057 / 0.080 / 0.134 / 0.198 vs phone 0.054 / 0.074 / 0.131 / 0.198; SANPO real-chest 0.238 vs 0.269 (combined better), real-head 0.601 vs 0.630, synthetic 0.252 vs 0.302. So `combined` generalises better to other cameras, `phone` is a little better on the phone's own far range. Both differences on 0021 are within the checkpoint noise.

**Procedure notes (for the record).** The first release run was meant to be selected by the combined score alone with 0021 touched once. The coordinator then ordered the phone rerun (the user prefers phone gains over SANPO) and the evaluation of both checkpoints on 0021. **By that choice the 0021 comparison informs the production pick, so 0021 is no longer a pure held-out test for this choice.** No training choice (steps, recipe, mix, thresholds) was made after seeing 0021.

## Export (ANE-clean, enumerated landscape + portrait, trained weights)

`~/media/hackeye-models/learned/depth/release/{combined,phone}/Depth-HKM26.1.6-fastvit-640x352-{fp16,int8}.mlpackage` (fp16 17.4 MB, int8 8.9 MB; `ref/` = a 0019 frame, `manifest.json`, `export_report.json` in the same format as `a14/`). Checks (CPU): ANE form vs training form rel max 3e-6; fp16 vs fp32 rel median 2.6e-4 (combined) / 2.1e-3 (phone); INT8 vs fp32 6.5e-3 / 4.5e-3; spec ok, no forbidden ops (`mul` = the 3 FiLM scalings, 1 `cast`). Core ML cannot run on Linux, the on-device parity is in the Mac prompt. Nothing was copied to repo `models/` yet (pick pending); `.gitignore` now lets `models/Depth-HKM*` in.

## Known issues

- **Gate fails at 0-3 m** (both checkpoints); 0-3 m of the students is 0.078-0.079 against the teacher's 0.062. Candidate levers (not tried, not tuned on 0021): more near-range LiDAR weight, a near-band term in the selection score, longer schedule.
- The runs are not reproducible to better than about +-0.01 at early steps (see above); a rerun does not recover a lucky checkpoint.
- Release run 1 was stopped at step 22 300 of 40 000 by the coordinator while the combined score was still improving (22 000 was the best); the cosine LR was still high (x0.6). A full schedule was not completed in either run.
- 0021 is no longer a clean held-out set for the production pick (see above).
- SANPO real-head is poor for every student (AbsRel 0.60-0.63, 70-78 % failed frames): the head-mounted views are far from the chest training views; not part of the gate.

## Pick (user, 2026-12-21): "phone"
- **Released:** `Depth-HKM26.1.6-fastvit-640x352-phone.pt` (best 0019 band score, step 15000) as `models/Depth-HKM26.1.6-fastvit-640x352.pt` + `models/Depth-HKM26.1.6-fastvit-640x352-int8.mlpackage`.
- **Why "phone":** the user prefers phone gains to SANPO gains. On 0021, "phone" is slightly better at 6-30 m and has fewer failed frames (3.3 % vs 4.0 %); "combined" is better at 0-3 m by 0.001 and on SANPO chest.
- **The D4 gate fails at 0-3 m** (+28 % vs teacher, limit 15 %). Accepted as a known issue: the next step is D5, which measures warnings (missed / late) on real Lab runs; near-range levers are for a later version.
- `-combined` stays in `~/media/hackeye-models/learned/depth/` as the alternative.
- In the app the model runs with `.cpuAndNeuralEngine`.
