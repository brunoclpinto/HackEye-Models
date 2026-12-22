# HKM26.1.6: resolution pick, release run, D4 gate

Status: DONE 2026-12-21 (gate FAILS at 0-3 m for both checkpoints; results: [`HKM26.1-D4-release-results.md`](HKM26.1-D4-release-results.md)). Approved 2026-12-21 (user "go for it" on the HKM26.1.5 phase, which included the release run; autonomous phases). Planner / reviewer: Opus. Worker: Sonnet.

## Resolution pick (Opus, 2026-12-21)
**A14 run 2** (HackEye `Apple/memory/a14_depth_candidates.md` "Run 2", commit 941245e), trained FastViT, ANE-clean export:

| Input | `.all` median / p90 ms | `.cpuAndNeuralEngine` median / p90 ms |
|---|---|---|
| 640x352 | 8.0-9.0 / ≤12.5 | 5.0-5.5 / ≤5.7 |
| 960x544 | 17.5-18.3 / ≤20.5 | 12.3-12.8 / ≤13.2 |
| 1280x736 | 23.6-24.6 / ≤27.2 | 23.4-23.8 / ≤24.7 |

All three fit the budget (≤25 / ≤30 ms). 1280x736 fits only just.

**Accuracy on 0019** (`HKM26.1-D4-resolution-results.md`):
- 960x544 beats the 640 control at 3-20 m, with CIs excluding 0. It is worse at 0-3 m on the edge band and the thin slice (CI excludes 0), and worse at 20-30 m on thin objects.
- Against the pilot, 960 only ties at 6-20 m.
- 1280x736 is not better than 960.

**Pick: 640x352.** The plan's rule requires "better in 6-30 m or thin, without being worse elsewhere". 960 is worse at 0-3 m on edges and thin objects. That is the collision range, and a warning there is the one that matters most. The 960 mid-range gain (0.02 AbsRel) is the same size as the control's own loss against the pilot.

960x544 stays a measured fallback (12.3 ms under `.cpuAndNeuralEngine`). It can be revisited after the release recipe, with more walks.

**Compute units:** the app runs depth with **`.cpuAndNeuralEngine`**. Four tiny ops (the image mean `add`, the `cond` cast / reshape and a 1x1 conv on the cond) still plan on the GPU under `.all`. Under `.cpuAndNeuralEngine` they run on the CPU at no measured cost, and the median is 36 % lower at 640x352. An export-side fix (mean folded with border-exact padding, cond broadcast inside the graph) is optional and not needed for the budget.

## Release run
- **Model:** FastViT-S12 + FPN, 640x352. Start from the ImageNet weights like the pilot, **not** from the pilot (the fine-tune from the pilot lost far range).
- **Schedule:** full `student.json` schedule (40 000 steps, warm-up, cosine). EMA 0.999, with eval and save of the EMA every 2000 steps. The early-stop rule stays on (patience 4 evals / 25 % of steps).
- **Steadier selection signal:** score = mean of the 0019 band score (0-3 / 3-6 / 6-10 / 10-20 m) and the SANPO real-chest val AbsRel. 0019 is a 40-second walk, and selecting on it alone chased noise in the pilots. SANPO chest also tests other cameras and walkers (hardware generalisation requirement). Log both parts separately.
- **Mix:** more SANPO, less Vistas. Starting point: `lidar 0.30, iphone_pseudo 0.15, sanpo_real_chest 0.20, sanpo_real_head 0.12, sanpo_synthetic 0.08, vistas 0.15`. Document the final values.
- **Memory:** the host-RAM-safe loader settings from HKM26.1.5 (`--workers` / `--prefetch`). Check free RAM and VRAM before launch; the user may be gaming.
- **Control:** none (the D4 no-teacher control is done).

## D4 gate (0021, run once, after the checkpoint is frozen)
1. Freeze the selected EMA checkpoint as `Depth-HKM26.1.6-fastvit-640x352.pt`.
2. Evaluate it **once** on 0021, next to the D2 teacher's 0021 numbers and today's Lab depth (DA2-S + plane anchor, as in D1).
3. **Gate:**
   - student AbsRel within 15 % of the teacher in every band;
   - better than DA2-S in every band;
   - timing met (640x352, already measured).
4. Report pass / fail per band. **Results outside expectations: record, commit, push; no retuning on 0021.**

## Export
- `Depth-HKM26.1.6-fastvit-640x352-{fp16,int8}.mlpackage`, ANE-clean, enumerated landscape + portrait, trained weights.
- Include `ref/` (a real street frame) and a manifest in the same format.
- Output to `~/media/hackeye-models/learned/depth/release/` (not `a14/`, so the timing kit stays separate).
- Copy the int8 package to the repo `models/` (8.9 MB), consistent with the other shipped models.
- No new A14 run is needed: same architecture and shape as the run 2 package.

## Then
D5: Lab integration and the 0021 A/B (L / LG / LI / LGI / N) with the ship rule, as a new HackEye HKL version.
