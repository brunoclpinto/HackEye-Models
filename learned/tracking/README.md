# Tracking + prediction head (v26.4.6, stage 4)

The Lab's world tracks (a world-frame track per item, kept across frames) were only scored by self-consistency (`innovM`, static speed). Stage 0's non-causal pose lets every observation of
a clip be placed in one frame and linked with hindsight, giving **smoothed offline tracks** as labels. This dir builds those labels, scores the world tracks against them, and trains the learned head.

- **Release:** `../../models/Tracks-HackEye26.4.6.pt` (143 KB), shipped in HackEye **v26.4.6** (renamed from `Tracks-HackEye26.4.pt` in v26.4.10).
- **What it is:** two small MLPs in a pickle-free **numpy archive under the `.pt` name** (the engine may not import torch): an **association MLP** (4,353 parameters) scoring re-identification pairs instead of
  the chi-square gate + class cost, and a **path predictor MLP** (29,577 parameters) adding a residual to constant velocity at 1 / 2 / 3 s from 2 s of history, ego motion and a map-kind patch (8x8x2 pooled from a
  32x32 window of the 0.25 m kind grid). Plus the operating point (`assocMinP` 0.5, pre-gate chi-square 16, chosen on val only).
- **In HackEye:** `engine.worldtracks.learned` (weights file, MLP inference, `pair_features`, `compete_features`, `track_features`, `kind_grid`, `path_metrics`) and `engine.worldtracks.tracks`. Selected by the collision config
  `worldTracks.model` = `learned` (default `rule`), keys `learnedWeights` (default `/hackeye-models/Tracks-HackEye26.4.6.pt`, env `HACKEYE_TRACKS_WEIGHTS`), `assocMinP`, `assocPreGateChi2` (0 = the weights' values). It emits a `predPath` per world track and
  `cpaM` / `ttcS` / `onCourse` on the predicted path. In `rule` mode the new keys are left out of the dumps (0 drift). Missing weights fall back to `rule`.
  **Not shadow mode:** predictive speech (`speech.predictive`) reads the velocity of trusted moving world tracks, so `learned` shifts a few events (Chest-0004 3 of 661, Head-0001 one phrase of 186).
- **Offline labels and the scorer** (`build_labels.py`, `track_eval.py`) are model-independent data tools; the label construction itself is HackEye's `engine.tracking.offline`. (The v26.4.7 course labels and `course_eval` stay in HackEye as `tools/course/`.)

## Steps taken
1. **S0 data (Opus).** The 19 v26.4.5 Lab runs (M-1280 + DA2, 736p, 6 fps). The `VERSION` bump wipes the Lab, so the extractor ran first; the bump was done last. Split as v26.4.5: test Chest-center-0004 + Head-center-0001, val Chest-center-0003 + Head-center-0005, Head-center-0002 excluded, train 14.
2. **S1 observations, labels, evaluation (W1).** `extract_obs.py` -> `obs-v1` (59 k frames, 52 MB; hazard rows with `source == image`, no coasting / ghost rows, range <= 30 m); `engine.tracking.offline` + `build_labels.py` -> `labels-v1` (11 MB, format `tracks-ref-v1`): image observations placed
   with the reference pose, static segments linked by average-linkage clustering (1.0 m), movers by constant-velocity bridges over gaps <= 3 s (1.5 m), an RTS smoother per object; train 13,493 objects (14 recordings), val 1,318, test 2,130. `track_eval.py` scores re-id error at re-acquisition, correct re-id share, fragmentation, merges, ID switches per minute, static speed,
   and prediction ADE / FDE at 1 / 2 / 3 s (movers and statics), per distance band. The range scale of the reference is not applied (the reference is used for the pose only). Baseline `rule` in `baseline-rule-v1.json`.
3. **S2 the learned head (W2).** `kinds.py` stores each frame's map kinds (kinds-v1, 11 MB: the Lab runs are wiped by the bump); `replay.py` replays the rule tracker over `obs-v1` (hazard rows as measurements) to make the training data and to score `rule` / `learned` through the same replay
   (replay val: re-id 1.33 vs the Lab's 1.65 m, fragmentation 1.54 vs 1.53, static speed 0.06 vs 0.06, mover FDE 2 s 2.67 vs 2.69 m); `dataset.py` builds ds-v1 (16 train + val recordings); `train.py` trains both nets (GPU, 16 s: association 102,715 pairs, 30 epochs, val AUC 0.67 -> 0.83; predictor 55,089 samples, 60 epochs,
   val mean displacement error 1.35 m vs 1.92 m constant velocity) and picks the operating point on val; `tune.py` sweeps it; `bench.py` times it.
   Findings during S2: the association had to be more than a classifier (competition features and the offset from the last measurement; first 19-feature net val AUC 0.82); learned re-identification lets big innovations poison a static track, so a static-like track re-identified by the learned head restarts with velocity 0;
   the predictor target is a residual over constant velocity and needed statics weighted 8x (`predict.STATIC_WEIGHT`, Huber 0.1 m); the first dataset rounded `t + 1 s` to the next frame (float jitter), found by a test, fixed (`Labels.frame_at` = nearest frame), dataset and weights rebuilt.
   Operating point rule (val only): static speed <= rule's, re-id median <= 1.1 x rule's, then the lowest `(world tracks per object - 1) + merged share` (fragmentation alone rewards merging different items).
4. **S3 A/B and gate (Opus).** Fresh v26.4.6 runs, c1 `rule` vs c2 `learned`; two corrections: the world tracks feed predictive speech (so events cannot be byte-identical), and `track_eval.py --hazards` had ignored `predPath` (`extract_obs` now writes `wPred`).
5. **v26.4.10:** moved here; the course tools stayed in HackEye.

## Results
Baseline `rule` world tracks, test (Chest-0004 + Head-0001): re-id error 1.14 m median (p90 3.96), correct re-id share 0.61, 1.72 world tracks per object, 0.32 merged, 141 ID switches per minute, static speed 0.060 m/s, mover ADE / FDE 2 s 1.31 / 2.09 m (full table in the plan).
Only 21 % of the world tracks match a label object (most are short flickers); constant velocity already has 2.7 m mean mover error at 2 s, so use the numbers as relative between arms.

A/B on fresh Lab runs (`track_eval.py` against `labels-v1`; medians unless marked):

| Metric | Chest-0004 rule -> learned | Head-0001 rule -> learned |
|---|---|---|
| re-id error (m) | 0.90 -> **0.75** | 1.46 -> 2.15 |
| correct re-id share | 0.60 -> 0.68 | 0.63 -> 0.81 |
| world tracks per object (mean) | 1.90 -> **1.58** | 1.58 -> **1.44** |
| merged share | 0.29 -> 0.16 | 0.36 -> 0.07 |
| ID switches per min | 137 -> 23 | 144 -> 7 |
| static speed (m/s) | 0.06 -> 0.06 | 0.06 -> 0.07 |
| mover FDE 2 s (m) | 1.82 -> **1.49** | 2.31 -> **1.40** |
| static FDE 2 s (m) | 0.13 -> 0.18 | 0.19 -> **0.08** |
| speech / beeps | 83 / 174 -> 82 / 173 | 67 / 44 -> 67 / 44 |

Cost (Chest-center-0003, 34 tracks on average): `rule` 0.84 ms per frame mean, `learned` 1.93 ms (p95 2.83, max 4.29).

**Gate (set before training): fails.** Met on both clips: mover FDE at 2 s at least 10 % lower, fragmentation not worse. Missed: re-id error on Head-0001 (+47 %), static speed on Head-0001 (0.06 -> 0.07), static FDE on Chest-0004 (0.13 -> 0.18), and events byte-identical (premise corrected, see above).
By the pre-set rule `learned` ships **selectable**; the default stays `rule`. `rule` writes exactly what it wrote before (0 drift).

## How to rebuild, train, evaluate
Order and containers (data in `~/media/hackeye-models/learned/tracking`; the Lab runs and `runs.tsv` of the bird's-eye batch must still exist, otherwise rebuild them with `learned/birdseye/runs_batch.sh`):
```bash
learned/tracking/extract.sh [--rec Chest-center-0004 ...] [--force]     # obs-v1 from the Lab runs in birdseye/runs.tsv (CPU)
learned/tracking/labels.sh  [--rec ...] [--force]                       # labels-v1 from obs-v1 + the reference library (CPU)
learned/tracking/eval.sh --split test val --json /tracking/baseline-rule.json   # score a causal run against the labels (also --hazards <collision dir> --labels FILE.npz)
learned/tracking/run.sh kinds.py [--rec ...] [--force]                  # kinds-v1 from the Lab runs' world maps (CPU)
learned/tracking/run.sh replay.py --model rule --split val test --out /tracking/replay/rule
learned/tracking/run.sh dataset.py [--rec ...] [--force]                # ds-v1 (CPU, once)
learned/tracking/run.sh --gpu train.py --run t1 [--release /hackeye-models/Tracks-HackEye<version>.pt]   # ~16 s; writes runs/t1/{report.json,train.log,Tracks.pt}
learned/tracking/run.sh replay.py --model learned --weights /hackeye-models/Tracks-HackEye26.4.6.pt --split val test --out /tracking/replay/learned
learned/tracking/run.sh tune.py [--pre-gates 9.21 16 25 40] [--p 0.35 0.5 0.65 0.8]   # operating-point sweep
learned/tracking/run.sh bench.py [--rec Chest-center-0003]              # cost per frame
```
A plain run writes `/tracking/runs/<run>/Tracks.pt` and never touches `models/`. **Releasing a retrain:** pick the HackEye version it ships in and pass `--release /hackeye-models/Tracks-HackEye<version>.pt` (e.g. `Tracks-HackEye26.4.11.pt`; refuses if it exists), commit it in `models/`, and update HackEye's `worldTracks.learnedWeights` default. Retrain after any detector or
depth change (the weights were trained on v26.4.5 runs: M-1280 + DA2, 736p, collision v26.2.14). Then do the A/B on fresh Lab runs (c1 `rule` vs c2 `learned`) and `eval.sh --hazards`. Tests: `learned/test.sh tracking` (11).

## Known issues (v26.4.6)
1. **Re-id error on Head-0001** rises (1.46 -> 2.15) though the correct share improves (0.63 -> 0.81, ID switches 144 -> 7): the learned head links further, harder gaps. The error and the share pull apart; the metric pair should drive the next operating point.
2. **Label noise:** only 21 % of world tracks match a label object; part of the mover gain is over a weak baseline.
3. **Static FDE on Chest-0004** gets worse (0.13 -> 0.18): the predictor's residual for statics is not zero. A static-gated residual (zero for `staticLike` without promotion) is the obvious next try.
4. The weights were trained on v26.4.5 runs; retrain after any detector or depth change.
5. The Lab does not show `predPath`; no speech / beep rule reads it (the v26.4.7 course source `world` does, selectable, gate failed).

## Where the outputs are
`~/media/hackeye-models/learned/tracking/`: `obs-v1/`, `labels-v1/`, `kinds-v1/`, `ds-v1/`, `replay/{rule,learned}/`, `runs/t1/` (report.json, train.log, stdout.log, eval-*.json, bench.json), `baseline-*.json`, `ds-build.log`.

## Note: copies in HackEye
The course tools (`course_eval`, `course_fixtures`) live in HackEye `tools/course/`, which also keeps helper copies of `track_eval.py` and `extract_obs.py`: the copies must be kept in step if those two tools change here.
