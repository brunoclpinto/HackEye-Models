# learned/: the HackEye v26.4 learned models

The models of the HackEye **v26.4 learned pipeline** ("models feeding models") are trained, evaluated and documented here. HackEye
(the app, the Lab, the engine) *runs* them; this repo *trains* them and holds the released weights (`../models/`).

Moved here from HackEye in **v26.4.10** (2026-12-01); no behaviour change (0 drift on every Lab output). The plans and DECISIONS entries
that produced them are copied in [`docs/`](docs/) as the record (HackEye keeps the originals).

## The v26.4 pipeline (milestone [`docs/plans/v26.4.md`](docs/plans/v26.4.md))
Decided 2026-11-28. Goal: better positioning, tracking, collision detection and notification decision, and a lower running cost on the
phone; the learned model should eventually own all output, with hard rules only as an overlay. Labels come from an offline reference
pipeline (stage 0), from later-frame labels and smoothed offline tracks, and from the user's reviews, not from manual labelling.

| Stage | HackEye version | What | Model dir here | Result |
|---|---|---|---|---|
| 0 | v26.4.0 / .1 | offline reference (metric camera path, reference depth, hindsight map, library of 19 recordings) | none: DA3 base model, nothing trained here; stays in HackEye | the teacher of every stage below |
| 1 | v26.4.2 | perception student: one network, seg + metric depth | [`student/`](student/) | gates 1-2 pass, gate 3 on the A14 passes narrowly (33.6 ms); released; Lab default unchanged |
| 2 | v26.4.4 | position: fused pose filter + learned walking speed | [`position/`](position/) | gate passes with FL0; default unchanged by the pre-set rule |
| 3 | v26.4.5 | bird's-eye refiner over the online map | [`birdseye/`](birdseye/) | gate fails on Chest-0004; selectable ("Refined" toggle) |
| 4 | v26.4.6 | tracking head: association + path predictor | [`tracking/`](tracking/) | gate fails; `worldTracks.model: learned` selectable |
| 5 | v26.4.7 | collision on predicted paths (course labels, `roles.courseSource`) | none: stays in HackEye (`tools/course/`), it scores a rule, not a model | gate fails; `image` stays |
| 6 | v26.4.8 | decision head (beep / speak) + Lab Retrain | [`decision/`](decision/) | gate fails; `decision.model: learned` selectable |
| 7 | v26.4.9 | cost pass: keyframe perception + cheaper students | `student/` (candidates c1-c3, not released) | gate fails; `keyframeEvery` 1, release unchanged |

All seven stages have been tried (as of 2026-11-30); next per the milestone: more review verdicts (especially wrong ones) for Retrain,
and the iPhone recordings for real portrait footage.

## The repo split (v26.4.10)
- **HackEye owns what runs:** the engine (model architectures and inference included, because the pass and later the phone run them: `engine.student`,
  `engine.position`, `engine.birdseye` (`net.py` is the refiner), `engine.worldtracks.learned`, `engine.decision` (`tuning.py` is the fine-tune
  recipe the Lab's Retrain also uses)), the Lab, the offline reference, fixtures, and the rule scorers (`tools/collision_score.py`, `tools/course/`).
- **HackEye-Models owns what trains:** dataset builders, training / evaluation / export tools, the training data and runs, the released weights
  (`models/`), and the model documentation (this tree).
- **Dependency direction:** the training code here imports the HackEye engine as a library (HackEye `RnD/` mounted read-only at `/rnd` in the
  `hackeye-rnd` image). HackEye reads this repo through two read-only mounts: the released weights (`/hackeye-models`) and the repo's code
  (`/hackeye-models-repo`), used by the Lab's decision **Retrain** button, which imports `learned/decision/extract_rows.py` and the modules it needs
  from `learned/tracking/` by putting those two dirs on `sys.path`.

## Models
Files are in [`../models/`](../models/README.md) (tracked in git). A model's file name carries the HackEye version it **shipped in**.

| Model | File | Shipped in | In HackEye | Status | Gate |
|---|---|---|---|---|---|
| Perception student (seg 48 classes + metric ray depth) | `Student-HackEye26.4.2-48-736.pt` (58 MB, sha256 `51b010fb...`) + `Student-HackEye26.4.2-48-736-int8.mlpackage` (13 MB, Core ML) | v26.4.2 | Lab run options: seg model = the student file, depth `student` / `student-plane` | selectable; Lab default stays M-1280 + DA2 | seg mIoU 0.460 vs teacher 0.422 (pass), depth abs-rel median 0.150 / 0.116 at 10-15 / 15-20 m vs Lab DA2 0.21-0.36 (pass), A14 33.6 / 35.7 ms vs 34.2 ms for seg + DA2 (pass, narrow) |
| Learned walking speed (ridge step length) | `Steps-HackEye26.4.4.json` (7 coefficients + intercept) | v26.4.4 | `ego.speedModel: learned` (read through `HACKEYE_STEPS_MODEL`) | selectable; default `rule` | mean abs log speed ratio 0.029 vs 0.059 (LORO); pose gate passes with FL0, default kept by the pre-set map rule |
| Bird's-eye refiner | `BirdsEye-HackEye26.4.5-736.pt` (4.1 MB) | v26.4.5 | Lab World map panel "Refined" toggle, `mapRefined` score | selectable, off by default | fails: Chest-0004 object recall collapses; Head-0001 passes |
| Tracking head (association MLP + path predictor) | `Tracks-HackEye26.4.6.pt` (143 KB numpy archive) | v26.4.6 | `worldTracks.model: learned` | selectable; default `rule` | fails: re-id and static speed worse on Head-0001, static FDE worse on Chest-0004 |
| Decision head (beep / speak MLP) | `Decision-HackEye26.4.8.pt` (33 KB numpy archive) + `-distilled.pt`, `-replay.npz`, `-report.json` | v26.4.8 | `decision.model: learned`, Lab Retrain | selectable; default `rule` | fails: 159 vs 170 kept ticks, false beep runs up on both clips |

The v26.4.9 student candidates c1-c3 were never released; they exist only as run outputs (see [`student/README.md`](student/README.md)).
`Yolo26m-sem-HackEye26.1-48-1280.pt` (the student's teacher and the Lab's default seg model) is a v26.1.0 model, not part of this tree.

## Training rule: stop runs that stop improving (2026-12-20)
Every training run stops as soon as validation shows one of these:
- **Sustained overfitting:** 3 consecutive evals worse than the previous one, beyond noise.
- **Stalled improvement:** no new best selection score for 4 evals, or for 25 % of the planned steps, whichever comes first. Tuned on HKM26.1 D2: patience 3 / 20 % would have stopped run B one eval before its best checkpoint (a single noisy eval spike), while 4 / 25 % keeps B's best and still stops A at step 3000.

Rules that go with it:
- The best checkpoint is always kept, and the log records the stop reason.
- Every training script implements this as early stopping. Runs monitored by hand are stopped by the same rule without asking.
- Why: GPU time on a run that won't improve is wasted. First applied to HKM26.1 D2 run A, which peaked at step 1500 of 8000 and was stopped at about step 6400.

## Naming and versioning
`<Model>-HackEye<app version 26.x.x>[-<classes>][-<train res>]`. The app version is written in full: the HackEye version the model shipped in.
The minor is dropped only when it is 0, so `Yolo26m-sem-HackEye26.1-48-1280.pt` (= 26.1.0) keeps its name. **A retrained release takes the
HackEye version it ships in**: train with the default names, then rename the files to `<Model>-HackEye<that version>...` when releasing (the
`--help` of the tools that write a release says so).

## Where the data is
`~/media/hackeye-models/learned/<model>/` (env `HACKEYE_LEARNED_HOST_DIR` overrides the root), mounted at `/<model>` in the containers. Moved from
`~/media/hackeye/<model>/` on 2026-12-01.

| Dir | Content |
|---|---|
| `student/` | `ds-v1` (12 GB, 36,418 items), `runs/{s1,c1-m-1024,c2-w075-1280,c3-w0625-1024}`, `export-s1/` (ONNX + the released package under its old name), `export-s2/` (the v26.4.9 candidates' Core ML packages) |
| `position/` | `steps_dataset.npz`, `steps_loro.json`, pose-eval output (created by `position/run.sh`; the v26.4.4 run wrote into the Lab's `debug/position`) |
| `birdseye/` | `ds-v1/` (1.5 GB), `runs/`, `runs.tsv`, `runs.log`, `ds-build.log` |
| `tracking/` | `obs-v1`, `labels-v1`, `kinds-v1`, `ds-v1`, `replay/`, `runs/t1`, baseline jsons |
| `decision/` | `obs-v2`, `labels-v2`, `rows-v1`, `runs/d1`, `runs.tsv`, logs |
| `depth/` | HKM26.1 D0: per recording `<rec>/{meta.npz, lidar_raw.npy, masks.npy, rgb/, pose.npz, labels/, overlays/, heldout_icp.npz}` for the 4 iPhone walks, `gate_icp.{json,md}` (see [`depth/README.md`](depth/README.md)) |

Not moved (stay HackEye's): `~/media/hackeye/reference` (the Lab's reference library, the teacher), `~/media/hackeye/cost` (v26.4.9 keyframe runs of the rule logic).

## How the run scripts work
Every `learned/<model>/run.sh` (and the `.sh` helpers) is a one-off `docker run --rm` of the `hackeye-rnd` image (`IMAGE` overrides), as before the move:
- **HackEye** (`HACKEYE_REPO`, default `~/repos/HackEye`): `RnD` -> `/rnd` **read-only**, `common` -> `/common` ro, `debug` -> `/debug` ro where the Lab runs are read.
  `PYTHONPATH=/rnd/src:/rnd:/rnd/tools:/work` (plus `/learned/tracking` for decision), `HACKEYE_RND=/rnd`.
- **This repo:** `learned/<model>` -> `/work` ro (tools run as `python /work/<tool>.py`), `models/` -> `/hackeye-models` (rw only for the tools that
  write a release: tracking, decision, position; ro for student and birdseye), `taxonomies/` -> `/taxonomies` ro (student).
- **Data:** `~/media/hackeye-models/learned/<model>` -> `/<model>` rw; the reference library `~/media/hackeye/reference` -> `/media/reference` or
  `/reference` ro; student also `~/media/hackeye` -> `/media` ro, `~/media/hackeye-models/datasets` -> `/datasets` ro, `~/models` -> `/base-models` ro.
- Shared variables live in [`common.sh`](common.sh): `HACKEYE_REPO`, `HACKEYE_LEARNED_HOST_DIR`, `HACKEYE_MEDIA_HOST_DIR`, `IMAGE`.
- GPU runs need `--gpu` (decision, tracking) or are always GPU (student, birdseye); the GPU is shared (check `nvidia-smi`; the Lab and Steam
  headless use it). Container paths in the docs (`/student`, `/birdseye`, `/tracking`, `/decision`, `/position`, `/hackeye-models`) are the same as in the v26.4 plans.
- **Releases are explicit:** a plain training run writes only into its own data dir (`/decision/runs/<name>/Decision.pt`, `/tracking/runs/<name>/Tracks.pt`, `/position/Steps.json`). A release goes into `/hackeye-models` only with `--release /hackeye-models/<Model>-HackEye<version it ships in>.<ext>`, and the tool refuses if that file already exists.

## Tests
`learned/test.sh [model ...] [-- pytest args]` runs the moved tests (CPU) in the `hackeye-rnd` image with HackEye mounted, one pytest process
per model (the tools share module names such as `train.py`). It needs a HackEye checkout with `engine.birdseye.net` and `engine.decision.tuning`
(v26.4.10). Student has `test_pipeline.py` (dataset builder + 2 train steps on a fixture library); its pure parts (labels, losses, model) are tested in HackEye (`tests/engine/student/`).

## Docs
- [`docs/plans/`](docs/plans/): v26.4.md (milestone), v26.4.2, .4, .5, .6, .8, .9, and the A14 prompt of v26.4.9.
- [`docs/DECISIONS-v26.4.md`](docs/DECISIONS-v26.4.md): the DECISIONS entries of v26.4.2, .4, .5, .6, .8, .9 (results, gates, known issues).
- Per model: [`student/`](student/README.md), [`position/`](position/README.md), [`birdseye/`](birdseye/README.md), [`tracking/`](tracking/README.md), [`decision/`](decision/README.md).
