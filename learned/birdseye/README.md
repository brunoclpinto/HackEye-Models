# Bird's-eye refiner (v26.4.5, stage 3)

A small top-down network over the Lab's online world map. The online map has no learned part: it misses far objects it has not voted on yet and cells it never saw.
The stage 0 **hindsight map** (what the reference saw later, at the reference pose) is a free label for every cell the user later walked past, so a network can learn to fill those gaps.

- **Release:** `../../models/BirdsEye-HackEye26.4.5-736.pt` (4.1 MB, sha256 `9b7b4154...2a76`), shipped in HackEye **v26.4.5** (renamed from `BirdsEye-HackEye26.4-736.pt` in v26.4.10).
- **In HackEye:** the net and its threshold rules are the engine module `engine.birdseye.net` (`RnD/src/engine/birdseye/net.py`, torch; before v26.4.10 `tools/birdseye/model.py`); the input code is
  `engine.birdseye.inputs` (pure numpy, shared with the phone). `lab/stages/birdseye.py` runs the refiner after the world-map pass when the weights exist (env `HACKEYE_BIRDSEYE_WEIGHTS`, default
  `/hackeye-models/BirdsEye-HackEye26.4.5-736.pt`; CPU, about 21 ms per frame, 1 min per test clip) and writes `collisions/<cid>/birdseye.npz`
  (`kind`, `pObject`, `pKnown`, `t`, `weights`). Lab: the World map panel's **"Refined"** toggle (**off by default**), routes `GET /api/runs/{id}/birdseye`,
  `GET /api/runs/{id}/worldmap/birdseye/{i}.png`, `POST /api/runs/{id}/birdseye?cid=`, and `metrics.mapRefined` in the reference score. The collision pass does not read the layer.
- **Input:** `(B, 20, 200, 200)`: 3 frames (t, t-1 s, t-2 s, warped into frame t by the Lab pose) x 6 channels (kind one-hot unknown / surface / object, `conf`, surface-layer present,
  object-layer present) + 2 coordinate channels (forward m / 20, right m / 10). The dataset stores the 18 non-coordinate channels as `uint8 = round(255 * value)`.
- **Output:** logits `(B, 3, 200, 200)`: kind (surface vs object) and "the reference will know this cell". Decision rule per distance band: unknown when `p(known) < tau_known`, else object when
  `p(object) >= tau_obj`, else surface. Kinds are coded 255 unknown / 1 surface / 2 object. **Release file:** a torch checkpoint `{state, config, thresholds, extra}` written by `net.save_checkpoint`;
  thresholds `tau_known` / `tau_obj` per band 0-5 / 5-10 / 10-15 / 15-20 m: 0.75/0.75, 0.70/0.80, 0.65/0.80, 0.65/0.75, chosen on val only.
- **Model:** a 4-level U-Net (24-48-96-192), 1.02 M parameters, 6.6 GFLOPs per map; padded to 208; flip augmentation; class weight 1 / sqrt(frequency) per band.

## Steps taken
1. **S0 data runs (Opus).** `RnD/VERSION` bump wipes the Lab runs, so one Lab analysis run per library recording was made over the reference range (0 -> durationS + 0.5 s) at 736p / 6 fps with M-1280 + DA2
   (the Lab default), each also producing its c1 collision run + world map: 19/19 done, about 4 h of GPU, `runs_batch.sh`, log `runs.log`, ids in `runs.tsv`.
2. **S1 input, labels, dataset (W1).** `engine.birdseye` (`kind_lut`, `frame_channels`, `warp_to`, `stack_inputs`; causal, frames <= t). Labels = `engine.reference.hindsight_in_snapshot` at the **reference** pose of each keyframe (2 fps). Dataset
   `ds-v1` via `dataset.sh` (the Lab container sees `/media` read-only, so a one-off CPU container builds it). Split by recording: test Chest-center-0004 + Head-center-0001, val Chest-center-0003 + Head-center-0005,
   train 14 recordings (Head-center-0002, suspect scale, excluded). Sizes: train 15,326 keyframes, val 1,626, test 1,972; 1.5 GB. Deviations (E1): the world-map `surface` / `object` arrays hold winning class ids, so channels 4 / 5 are binary presence.
3. **S2 model, training, Lab layer (W2).** 20 epochs, AdamW lr 2e-3, bf16, batch 32, about 23 min on the RTX 5060 Ti, best val loss at epoch 10 (0.509). Threshold rule (E2): per band maximise the band's object IoU subject to surface agreement >= the online map's on val
   **and** reference-known object IoU >= the online map's; final choice per val recording (each must keep the online surface agreement within 0.01), `train.py --thresholds-only` on the same weights, tuned on val only (the test clips were never used for selection).
   Cost: 1 ms per map on the GPU, 8.6 ms on 6 CPU threads; A14 timing is with the user (not measured).
4. **S3 A/B and gate (Opus).** Online map vs the refined layer on the two test clips, `evaluate.py`; the gate was fixed before training. **Fails.** Ships selectable.
5. **v26.4.10:** moved here; the net became `engine.birdseye.net` in HackEye.

## Results
Test clips, online map -> refined layer (object IoU / surface agreement / reference-known object IoU):

| Clip | Band | Object IoU | Surface agreement | Ref-known IoU |
|---|---|---|---|---|
| Head-0001 | 0-5 m | 0.342 -> **0.431** | 0.987 -> 0.994 | 0.33 -> 0.34 |
| Head-0001 | 5-10 m | 0.171 -> **0.345** | 0.987 -> 0.995 | 0.16 -> 0.26 |
| Head-0001 | 10-15 m | 0.085 -> **0.284** | 0.985 -> 0.992 | 0.07 -> 0.20 |
| Head-0001 | 15-20 m | 0.044 -> **0.243** | 0.980 -> 0.986 | 0.03 -> 0.16 |
| Chest-0004 | 0-5 m | 0.435 -> 0.093 | 0.935 -> 0.998 | 0.31 -> 0.06 |
| Chest-0004 | 5-10 m | 0.233 -> 0.074 | 0.872 -> 0.995 | 0.16 -> 0.05 |
| Chest-0004 | 10-15 m | 0.121 -> 0.070 | 0.787 -> 0.987 | 0.06 -> 0.05 |
| Chest-0004 | 15-20 m | 0.085 -> 0.054 | 0.622 -> 0.975 | 0.03 -> 0.03 |

Val (Chest-0003 + Head-0005) improves in every band: object IoU 0.315 -> 0.503, 0.205 -> 0.447, 0.128 -> 0.367, 0.084 -> 0.292, surface agreement within 0.003.

**Gate (set before training), fails.** Rules: on both clips refined object IoU >= online at every band and >= +0.05 at 10-15 / 15-20 m; surface agreement no more than 0.01 below; reference-known object IoU >= online at every band.
Head-0001 passes every rule (+0.20 at 10-15 / 15-20 m); Chest-0004 fails object IoU and reference-known at every band (object recall collapses to 0.06-0.09 vs 0.47-0.65 online). By the pre-set rule the layer ships **selectable** (toggle off by default,
still built and scored); collision use waits. **0 drift:** a no-override collision re-run equals c1 (events byte-identical).

## How to rebuild, train, evaluate
Needs the Lab runs of the library recordings (HackEye `debug/lab/runs`, listed in `~/media/hackeye-models/learned/birdseye/runs.tsv`) and the reference library.
```bash
# 0. (Lab, GPU, ~4 h) one Lab analysis run per library recording, M-1280 + DA2, 736p, 6 fps; waits on HTTP 409; LAB_URL (default http://127.0.0.1:8765)
learned/birdseye/runs_batch.sh [recording ...]                       # writes birdseye/runs.log, runs.tsv
# 1. dataset ds-v1 (CPU)
learned/birdseye/dataset.sh [--rec Chest-center-0004 ...] [--force]
# 2. train (GPU; do not run while the Lab is using it)  -> /birdseye/runs/<name>/{log.jsonl,last.pt,best.pt,weights.pt,report.json}
learned/birdseye/run.sh train.py --data /birdseye/ds-v1 --name b1 [--epochs 20] [--batch 32] [--resume]
learned/birdseye/run.sh train.py --data /birdseye/ds-v1 --name b1 --thresholds-only /birdseye/runs/b1/weights.pt     # re-choose thresholds on val
# 3. evaluate (online vs refined per band, reference-known score, cost)
learned/birdseye/run.sh evaluate.py --data /birdseye/ds-v1 --weights /birdseye/runs/b1/weights.pt [--splits val test] --out /birdseye/runs/b1/eval.json
```
**Releasing a retrain:** the training output is `runs/<name>/weights.pt` (local). Copy it to `models/BirdsEye-HackEye<the HackEye version it ships in>-736.pt` and commit it, and point HackEye's `HACKEYE_BIRDSEYE_WEIGHTS` default at it.
(`evaluate.py`'s docstring still names the shipped file as an example.) A different detector, depth model or world-map change shifts the input statistics: rebuild the runs and the dataset before retraining.
Tests: `learned/test.sh birdseye` (16; the net tests import `engine.birdseye.net`).

## Known issues (v26.4.5)
1. **Chest-0004 collapse.** The clip carries the scale-doubt flag (its mount height was still open, later set to 1.20 m); its online map has low object precision (0.09-0.63) and a high far-unknown share (0.78 at 15-20 m); the refiner treats it as surface. Likely a distribution shift from a wrong depth scale.
2. **Overfitting.** Train loss 0.53 -> 0.35, val loss noisy 0.51-0.57; 14 recordings are few. More recordings (iPhone footage) and stronger augmentation are the levers.
3. **Unknown share rises near the user** (Head-0001 0-5 m 0.01 -> 0.10): the known head is conservative at the chosen `tau_known`. At looser thresholds (0.5 / 0.5) object IoU is higher on both clips but Head-0001's surface agreement falls 0.015-0.06 below online, so the surface rule fails instead.
4. The layer runs on every collision pass when the weights exist (about 1 min of CPU per test clip), even with the toggle off.

## Where the outputs are
`~/media/hackeye-models/learned/birdseye/`: `ds-v1/`, `runs/b1/`, `runs.tsv`, `runs.log`, `ds-build.log`.
