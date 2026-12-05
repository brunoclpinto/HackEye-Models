# Perception student (v26.4.2, stage 1)

One network that replaces the phone's seg model plus DA2-small: the `Yolo26m-sem-HackEye26.1-48-1280` backbone and seg head, plus a light
FPN depth head that outputs **metric ray range**. The depth teacher is the v26.4 offline reference (stage 0), not DA2.

- **Release:** `../../models/Student-HackEye26.4.2-48-736.pt` (58 MB, sha256 `51b010fb...`) and the Core ML package
  `../../models/Student-HackEye26.4.2-48-736-int8.mlpackage` (13 MB). Shipped in HackEye **v26.4.2** (renamed from `Student-HackEye26.4-48-736...` in v26.4.10).
- **In HackEye:** `engine.student` (model, losses, label mapping, dataset) and `engine.infer.student.StudentRunner`. In the Lab (v26.4.3) it is
  selectable in a run: seg model = the student file, depth `student` (its metres as they are, anchor none) or `student-plane` (rescaled on the ground
  plane like DA2). One forward per frame gives both. **Not the default**: the Lab default stays M-1280 + DA2.
- **Input / output:**
  - Input `image`, RGB 0..255, the production frame at 1280x736 (landscape) or 736x1280 (portrait), fisheye as recorded.
  - Output `seg`: `(1, 48, H/8, W/8)` logits of the 48-class HackEye taxonomy (`taxonomies/HackEye26.1-48.yaml`); `depth`: `(1, 1, H/4, W/4)` ray range in metres (softplus).
  - Core ML: one mlprogram, enumerated input (1280x736 default, 736x1280), INT8 weights (linear symmetric, per channel), fp16 activations, iOS 16.
  - `.pt`: the torch checkpoint loaded by `engine.student.model.load_student` (also reads `baseWidth` for the narrow candidates).

## Steps taken (chronological)
1. **Design (plan [`v26.4.2`](../docs/plans/v26.4.2.md)).** Backbone and seg head are the app model's modules; the depth head decodes the same neck features. Seg
   supervision = distillation from the frozen teacher (KL at T=1 + CE on the teacher argmax) plus the curated HackEye26.1-124 train masks merged to 48 classes;
   low LR so seg stays "no worse". Depth supervision = the reference library's `depth.npz` range, mapped from the rectified view onto the fisheye input;
   scale-invariant log loss (lambda 0.5) + L1 on log range with 5 m band weights so 10-20 m counts. Portrait samples are a 9:16 window of the landscape frame
   (30 % of windows). Splits by recording: test = Chest-center-0002, Chest-center-0004, Head-center-0001 (never trained on), train = the other 16.
2. **Dataset `ds-v1`** (`build_dataset.py`): 36,418 items, 29,805 train (16 recordings) + 6,613 test, 12 GB. Reference keyframes (decoded at the run's 736p input,
   range invalid beyond 25 m / on movers / outside the rectified crop) plus curated masks.
3. **Training run `s1`** (`train.py`): 29,800 steps at batch 8 (epoch counter 0-7 in `log.jsonl`, i.e. 8 epochs; the v26.4.9 plan calls it 4 epochs), 2.9 h at 0.35 s/step,
   peak 8.5 GiB, seg LR 1e-5, depth LR 1e-3, SILog + L1 depth loss.
4. **Export (E1, user 2026-11-29 "go with INT8, one package for both orientations").** INT8 weights; one package with an enumerated input; the depth head's two
   pyramid upsamples use `scale_factor=2` (Core ML cannot map a nearest upsample with a traced fixed size under flexible shapes; identical for inputs divisible by 32).
   `--int8-sim-out` writes a checkpoint whose 79 conv weights went through the same INT8 round trip, so the gates are judged on what the phone runs.
5. **Evaluation (E2).** Gate 2 is judged against the **Lab's DA2** (DA2 times the collision pass's ground-plane `depthScale`), not raw DA2, which reads 2.6-3.4 times too
   far. `evaluate.py` reports median and p90 per band next to the mean, and a portrait view (`--view portrait-center`).
6. **Gate 3 on the A14 (user 2026-11-29, E3).** iPhone 12 Pro Max, iOS 27.2.1, `computeUnits = .all`, 10 warm-up + 50 timed predictions
   (`Apple/HackEyeBenchmarks`, branch `26.4.mltest`).
7. **v26.4.3: the student inside Lab runs, A/B against M-1280 + DA2** (see the table below).
8. **v26.4.9 cost pass (stage 7): cheaper candidates c1-c3**, all failing seg (see below). Release unchanged.
9. **v26.4.10:** tools, data and weights moved here from HackEye.

## Results
Gates (held-out recordings, landscape 1280x736; "INT8" = the round-tripped checkpoint):

| Gate | Student fp | Student INT8 | Baseline |
|---|---|---|---|
| 1. seg mIoU, 48 classes (2,517 curated val frames: Chest-0002 1,817 + Chest-0004 700) | **0.460** | **0.459** | teacher M-1280 0.422 (pixel agreement with teacher 0.94) |
| 2. depth abs-rel median 10-15 / 15-20 m (4,096 reference keyframes) | **0.150 / 0.116** | **0.152 / 0.116** | Lab DA2: Chest-0002 0.218 / 0.360, Chest-0004 0.260 / 0.300, Head-0001 0.234 / 0.212 |
| 3. proxy, 1280x736 on the 5060 Ti (AMP, batch 1) | 14.5 M params, 147 GFLOPs, 9.0 ms | same | teacher 14.3 M / 137 GFLOPs / 8.1 ms; teacher + DA2-small 39.1 M / 380 GFLOPs / 20.4 ms |

Depth per band (student fp; INT8 within 0.002):

| Band m | Student median (p90) | Student mean | Lab DA2 median (p90), three recordings | DA2 aligned per frame (oracle) median (p90) |
|---|---|---|---|---|
| 0-5 | 0.174 (0.648) | 0.305 | 0.18-0.22 (0.28-0.48) | 0.082 (0.398) |
| 5-10 | 0.140 (0.424) | 0.196 | 0.20-0.22 (0.33-0.36) | 0.074 (0.232) |
| 10-15 | 0.150 (0.434) | 0.197 | 0.22-0.26 (0.39-0.43) | 0.108 (0.322) |
| 15-20 | 0.116 (0.298) | 0.144 | 0.21-0.36 (0.46-0.50) | 0.146 (0.392) |

Portrait (centre 9:16 window, student only): median 0.168 / 0.274 / 0.294 / 0.276 per band, p90 0.32-0.45; no portrait DA2 baseline exists, so reported not gated.

**Gate 3 on the A14** (median ms, p90):

| Model | Shape | Median ms (p90) | Compute plan |
|---|---|---|---|
| Student INT8 (seg + depth) | 1280x736 | **33.6** (34.0) | ANE 96 % / GPU 4 % |
| Student INT8 (seg + depth) | 736x1280 | **35.7** (36.1) | ANE 96 % / GPU 4 % |
| App seg `yolo26s-sem` INT8 | 512x896 | 4.7 (5.0) | ANE 88 % / CPU 12 % |
| DA2 Small F16 (Apple's Core ML) | 518x392 | 29.6 (29.8) | ANE 98 % |

Passes narrowly: 33.6 ms against 4.7 + 29.6 = 34.2 ms for what it replaces, and the student gives seg at 1280x736 where the app's seg runs at 512x896 with the small
model and 19 classes. First load 2.5 s (on-device ANE compile); first prediction after a shape switch 64-170 ms. The enumerated-shape package runs fine on the ANE, so
one package per orientation is not needed. The 5060 Ti proxy over-stated the gain. A real-frame sanity check on recorded footage was still pending at v26.4.2.

**Lab A/B (v26.4.3)**, 736p, 6 fps, scored against the library references. A = M-1280 + DA2, B = student + `student`, C = student + `student-plane`. Depth = median abs-rel
per band 0-5 / 5-10 / 10-15 / 15-20 m; map = hindsight object IoU:

| Clip | Arm | Depth | Map object IoU | Lab ms/frame |
|---|---|---|---|---|
| Head-0001 | A | 0.100 / 0.130 / 0.167 / 0.187 | 0.342 / 0.171 / 0.085 / 0.044 | 177 |
| Head-0001 | B | 0.078 / 0.072 / 0.075 / 0.115 | 0.324 / 0.163 / 0.079 / 0.053 | 97 |
| Head-0001 | C | 0.072 / 0.068 / 0.084 / 0.132 | 0.329 / 0.165 / 0.084 / 0.056 | 93 |
| Chest-0004 | A | 0.180 / 0.139 / 0.175 / 0.210 | 0.435 / 0.233 / 0.121 / 0.085 | 183 |
| Chest-0004 | B | 0.366 / 0.384 / 0.344 / 0.172 | 0.325 / 0.199 / 0.150 / 0.132 | 113 |
| Chest-0004 | C | 0.166 / 0.133 / 0.125 / 0.155 | 0.417 / 0.269 / 0.180 / 0.071 | 93 |
| Head-0001 portrait | A | 0.094 / 0.175 / 0.233 / 0.245 | 0.118 / 0.109 / 0.074 / 0.037 | 178 |
| Head-0001 portrait | B | 0.197 / 0.313 / 0.358 / 0.415 | 0.109 / 0.096 / 0.068 / 0.037 | 92 |

The plan's pre-set rule (default only if no worse on map object IoU at 0-5 / 5-10 m and on depth at every band) kept the default at A: object IoU at 0-5 m is lower in every student
arm (C -0.018 Chest-0004, -0.013 Head-0001). The best student setup is C. On Head-0001 (good GPS) the student's depth is the best in the Lab.

**v26.4.9 candidates (not released)** (INT8-sim weights, `evaluate.py --no-da2 --size <WxH>`, the release's own frames; seg gate >= 0.4493, depth gate = the release's mean abs-rel
bands, GFLOPs gate <= 102.8):

| Candidate | Width / input | Init and schedule | GFLOPs | % | Seg mIoU | Depth mean per band | Verdict |
|---|---|---|---|---|---|---|---|
| release `s1` | 1.0 / 1280x736 | 8 epochs | 146.9 | 100 | 0.459 | reference | - |
| c1 `c1-m-1024` | 1.0 / 1024x576 | release weights, 1 epoch, LR 3e-5 / 3e-5 / 3e-4 | 91.8 | 62.5 | 0.425 | 0.385 / 0.276 / 0.272 / 0.191 (fail) | fail (seg, depth) |
| c2 `c2-w075-1280` | 0.75 / 1280x736 | slice of release, 2 epochs, LR 3e-4 / 3e-4 / 1e-3 | 86.8 | 59.1 | 0.333 | 0.294 / 0.188 / 0.200 / 0.143 (pass) | fail (seg only) |
| c3 `c3-w0625-1024` | 0.625 (depth 48) / 1024x576 | slice of release, 2 epochs, same LRs | 37.0 | 25.2 | 0.293 | 0.321 / 0.221 / 0.235 / 0.154 (fail 5-15) | fail (seg, depth) |

Training EMA at the end (release 0.705): c1 0.87, c2 1.08, c3 1.19. The curated-mask gain (release 0.459 vs teacher 0.422) is what 1-2 epochs from a slice or resize lose. Their Core ML
packages (INT8 weights, enumerated landscape + portrait: 13 MB, 7.5 MB, 5.2 MB) are in `~/media/hackeye-models/learned/student/export-s2/`, runs in `.../student/runs/`, and an A14 timing
prompt for c1 / c2 is in [`../docs/plans/v26.4.9-a14-prompt.md`](../docs/plans/v26.4.9-a14-prompt.md) (information only; not run). INT8 activations were not tried (Core ML calibration needs macOS).

## How to rebuild, train, evaluate, export
All from the repo root; GPU runs, check `nvidia-smi` first. Paths are container paths (data in `~/media/hackeye-models/learned/student`).
```bash
# 1. dataset from the reference library (+ curated masks, 124 -> 48 merge); the teacher runs here for the seg targets
learned/student/run.sh build_dataset.py --out /student/ds-v1 [--recs Chest-center-0001 ...] [--max-frames N] [--every K] [--skip-flags gait,gps]
# 2. train (the release s1: batch 8; defaults LR 1e-5 / 1e-5 / 1e-3, freeze-epochs 1, p-portrait 0.3, AMP); resumable with --resume
learned/student/run.sh train.py --data /student/ds-v1 --name s1 --epochs 8 --batch 8
#    narrow / low-res candidates (v26.4.9): --base-width 0.75 --init /student/runs/s1/weights.pt  and/or  --size 1024x576
# 3. evaluate on the test recordings (seg mIoU vs the teacher, depth per band vs the reference and Lab DA2, cost); add --size for a low-res student
learned/student/run.sh evaluate.py --data /student/ds-v1 --weights /student/runs/s1/weights.pt --out /student/runs/s1/eval.json
#    portrait depth: --view portrait-center ;  INT8-sim checkpoint (score this one for the gates): see export below
# 4. export: Core ML (needs coremltools, installed per run) + ONNX + the INT8-sim checkpoint
STUDENT_PIP=coremltools learned/student/run.sh export_coreml.py --weights /student/runs/s1/weights.pt --out /student/export \
    --name Student-HackEye<version it ships in>-48-736 --int8-sim-out /student/runs/s1/weights-int8sim.pt
#    --format none = only the INT8-sim checkpoint; --shapes 1024x576 576x1024 for low-res packages
```
**Releasing a retrain:** the `--name` default is the shipped release (`Student-HackEye26.4.2-48-736`). A new release takes the HackEye version it ships in
(`Student-HackEye<version>-48-736`); copy the `.pt` and the `.mlpackage` into `models/` and commit them (the `.gitignore` allows `models/*HackEye*`). The `evaluate.py`
`--teacher` and the training `--teacher` default to `/hackeye-models/Yolo26m-sem-HackEye26.1-48-1280.pt`. Note `export-s1/` still holds the package under its old file name.
The pure parts (labels, losses, model shapes) are unit-tested in HackEye (`tests/engine/student/`); the dataset builder needs the Lab's reference library.

## Known issues (from v26.4.2 / .3 / .9)
1. **Near-band tail:** at 0-5 m the median beats the Lab's DA2 but p90 (0.65) and mean (0.31) are worse; 0-5 m is where collision warnings live.
2. **Portrait depth is weak** (median 0.27-0.29 at 5-20 m vs 0.12-0.15 landscape; 20-41 % short on real Lab windows). Training portrait is a 9:16 crop of landscape, upscaled; real portrait footage does not exist yet (iPhone recordings).
3. **The depth labels are the reference itself:** its errors (flat-ground anchoring, DA3 pose, hindsight rules) are learned and also used to score. Chest-0004 carries the `gps` and `anchor` flags and a scale doubt (mount height open; student B reads 1.33x there).
4. **Gate 3 was a proxy first;** the A14 run confirmed it narrowly.
5. **One user, two mounts:** all footage is the same 1.78 m user with a HERO5 at chest or head; metric depth may not transfer to another height or lens without the body calibration.
6. **Seg val frames come only from Chest-0002 and Chest-0004** (+0.038 mIoU over the teacher is on those two walks).
7. The map object IoU at 0-5 m is lower with the student (0.013-0.018 gap, one run each, within possible noise); more clips would settle it.
8. Narrow / low-res students need importance pruning or the full schedule (about 1-1.5 h each); only 2 epochs were tried.

## Where the outputs are
`~/media/hackeye-models/learned/student/`: `ds-v1/`, `runs/s1/` (weights.pt, weights-int8sim.pt, last.pt, log.jsonl, eval*.json, logs/), `runs/c{1,2,3}-*`, `export-s1/`, `export-s2/`.
