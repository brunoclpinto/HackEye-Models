# Position: learned walking speed (v26.4.4, stage 2)

Stage 2 of the milestone is "position": a fused pose filter plus a small learned step / walking-speed model, judged by pose error against the stage 0
reference (head mount included). This dir holds the **trained part**, the walking speed; the filter itself (`engine.position.fuse`, a causal EKF over
`[x, y, heading, speed, gyro bias]`) has no learned weights and stays in HackEye.

- **Release:** `../../models/Steps-HackEye26.4.4.json` (7 KB), shipped in HackEye **v26.4.4**; before v26.4.10 it was `common/config/steps.json`.
- **What it is:** a **ridge regression of the step length** (metres per step) from 2 s IMU windows. Features: `cadenceHz`, `bobRms`, `swayRms`, `accelStd`, `gyroRms`,
  `userHeightM`, `mountHead` (7 coefficients plus an intercept, standardised with `mean` / `scale`; step range clipped to 0.3-1.4 m). Speed = cadence x predicted step length.
  The file also carries `lambda` (0.1), `trainingRecordings`, `excludedRecordings` (Chest-center-0002, -0004, -0006, -0008, Head-center-0002), `trainingWindows` (11,759) and the `loro` report.
- **In HackEye:** `engine.position.steps` reads it; `engine.pipeline.stages` takes the path from `HACKEYE_STEPS_MODEL` (default `/hackeye-models/Steps-HackEye26.4.4.json`; a missing
  file means `rule`). Selected by the collision override `ego.speedModel` = `learned` (default `rule` = today's GPS step length over the clip, else the 0.70 m prior).
  Related, not trained: `ego.poseSource` `legacy` | `fused`, `ego.onePoseAlign`.

## Steps taken
1. **Probe (Opus, before the plan).** A collision re-run with `worldmap.poseAlign = false` dropped Head-0001's heading error from 5.44 to 1.98 deg per 10 s (the gyro's own agreement with
   the reference). The map's accumulated correction reached -209 deg over that 531 s clip: the map's self-alignment fights the gyro instead of fixing drift.
2. **Dataset (`build_steps_dataset.py`).** Per library recording: walking windows (cadence known, not stationary, reference speed >= 0.3 m/s, anchored reference) with the stage 0
   reference speed as the target (step length = reference speed / cadence). Excluded by `is_excluded` (named recordings + 1080p source height).
3. **Training (`train_steps.py`).** Ridge, strength picked from a small grid by the leave-one-recording-out (LORO) score; the fit on all training recordings is the release.
4. **Evaluation (`pose_eval.py`).** Sensor-only pose over all 19 library recordings (translation m / heading deg / speed ratio per 10 s segment, pooled median), variants: base, today's
   heading x learned speed, fused (GPS on / off) x learned speed.
5. **GPS in the filter.** A sweep of the GPS settings (sigma 3 / 8 / 15 m, position off, course off, course sigma 30 deg, walk-bias option) never beat GPS off, so
   `ego.position.gps.enabled` is false by default (switchable).
6. **Lab A/B** on Chest-0004 0-454 s and Head-0001 0-532 s (arms A today, A0 `poseAlign` off, F fused + rule speed, FL fused + learned speed, FL0 = FL + `onePoseAlign` off).
7. **Decision:** the default stays A by the pre-set rule (see below). **v26.4.10:** tools and the weights moved here; the weights file got its versioned name.

## Results
**Learned walking speed** (LORO over the 14 training recordings): mean |log speed ratio| **0.029** vs **0.059** for today's rule. Without GPS it wins clearly (Chest-0001 0.92 vs 0.80,
Chest-0007 1.01 vs 0.79, Head-0002 1.01 vs 0.82); with GPS it is about equal (medians 0.026 vs 0.022; the rule's GPS step is a non-causal per-clip calibration). It reads up to 0.06 long on the 1080p clips, which were not in training.

**Sensor-only pose, all 19 recordings** (translation m / heading deg / speed ratio):

| Variant | All 19 | Chest-0004 | Head-0001 |
|---|---|---|---|
| base (today's heading x today's speed) | 2.06 / 2.35 / 0.98 | 1.20 / 3.96 / 1.00 | 1.06 / 2.00 / 0.99 |
| today's heading x learned speed | 1.73 / 2.35 / 1.02 | 1.35 / 3.96 / 1.04 | 0.96 / 2.00 / 0.97 |
| fused (GPS on) x learned speed | 1.71 / 2.12 / 1.01 | 1.69 / 4.54 / 1.11 | 1.10 / 1.82 / 0.98 |
| **fused (GPS off) x learned speed** | **1.66 / 2.03 / 1.02** | **1.12 / 2.89 / 1.06** | **0.93 / 1.71 / 0.97** |

**Lab A/B** (`labVsRef` translation m / heading deg / speed ratio; map object IoU 0-5 / 5-10 m; events that differ from A):

| Clip | Arm | Pose | Map object IoU | Events != A |
|---|---|---|---|---|
| Chest-0004 | A today | 2.70 / 4.01 / 0.81 | 0.435 / 0.233 | - |
| Chest-0004 | A0 `poseAlign` off | 2.18 / 3.85 / 0.86 | 0.435 / 0.232 | 909 |
| Chest-0004 | F | 1.35 / 4.07 / 0.98 | 0.439 / 0.222 | 848 |
| Chest-0004 | FL | 1.37 / 4.09 / 0.96 | 0.449 / 0.215 | 1000 |
| Chest-0004 | **FL0** | **1.10 / 3.66** / 1.04 | 0.440 / **0.209** | 973 |
| Head-0001 | A today | 1.31 / 5.44 / 1.05 | 0.342 / 0.171 | - |
| Head-0001 | A0 | 1.05 / 1.98 / 0.99 | 0.345 / 0.164 | 81 |
| Head-0001 | F | 1.27 / 5.38 / 1.04 | 0.342 / 0.171 | 80 |
| Head-0001 | FL | 1.19 / 5.60 / 1.03 | 0.344 / 0.172 | 73 |
| Head-0001 | **FL0** | **0.93 / 1.62** / 0.97 | 0.348 / 0.165 | 114 |

**Gate: passes with FL0** (filter + learned speed + no map self-alignment): pose error below today's on both clips, head mount included (translation -59 % / -29 %, heading -9 % / -70 %).
The filter alone (F, FL) does not fix the heading while the map's self-alignment stays on. **Default stays A** by the pre-set rule (map object IoU at 0-5 / 5-10 m no more than 0.01 below A):
FL0 misses only Chest-0004's 5-10 m (0.209 vs 0.233, -0.024); A0 passes both clips but its sensor-only pose is today's. FL0 = `ego.poseSource fused`, `ego.speedModel learned`,
`ego.onePoseAlign false`; A0 = `worldmap.poseAlign false`. A default change would rewrite the speech and beeps of every run (73-1000 events differ per clip), so it waits for the user's reviews or a map stage scored on the corrected pose.

## How to rebuild, train, evaluate
CPU only (about 15 s). `learned/position/run.sh` mounts HackEye `debug/` (the Lab's sensors and recordings: `/debug/lab/sensors`, `/debug/lab/recordings`) and the reference library
(`/media/reference`) read-only, and `~/media/hackeye-models/learned/position` at `/position` (rw).
```bash
learned/position/run.sh build_steps_dataset.py [--out /position/steps_dataset.npz]
learned/position/run.sh train_steps.py [--lam 10] [--no-write] [--out /position/Steps.json] [--release /hackeye-models/Steps-HackEye<version>.json] [--report /position/steps_loro.json]
learned/position/run.sh pose_eval.py [--model /hackeye-models/Steps-HackEye26.4.4.json] [--only Head-center-0001 ...] [--variants ...]
```
The Lab must have run the recordings (sensor cache, recordings settings) for these to find their inputs. **Releasing a retrain:** a plain run writes `/position/Steps.json` only. Pick the HackEye version it ships in and pass `--release /hackeye-models/Steps-HackEye<version>.json` (e.g. `Steps-HackEye26.4.11.json`; refuses if it exists), commit it in `models/`, and tell HackEye's `HACKEYE_STEPS_MODEL` default. Tests: `learned/test.sh position` (7).

## Known issues (v26.4.4)
1. Map object IoU at 5-10 m falls when the pose gets better (Chest-0004 -0.024 for FL0; Head-0001 -0.006); one reading is that the self-alignment made the map consistent with itself, which the hindsight map partly rewards. Not checked.
2. The 10 s segment score cannot see slow drift; a minutes-scale score (absolute error after 60 s) is future work, and GPS may help there.
3. Gyro bias without a standing span: with GPS off and walk-bias off, a clip that never stands still keeps bias 0 (Chest-center-0001 drifts -74 deg in `fused` vs +73.5 deg legacy). The walk-bias option was neutral on heading but doubled the translation error without GPS, so it stays off.
4. Chest-0004's scale doubt makes its speed ratios unreliable (A 0.81, learned 0.96-1.04).
5. The user-height feature has weight 0 because all 19 recordings use the 1.78 m default; a second user is needed.
6. The map-alignment input of the filter (`ego.position.align`) is offline only: the pass runs the filter before the map exists.

## Where the outputs are
`~/media/hackeye-models/learned/position/` (`steps_dataset.npz`, `steps_loro.json`, pose-eval output); the v26.4.4 run wrote them to the Lab's `debug/position`, which a Lab wipe removes.
