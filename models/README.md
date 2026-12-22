# models/

Our trained models. Only `*HackEye*` and `Depth-HKM*` files are tracked in git (`.gitignore`: `models/*` is ignored except `!models/*HackEye*` and `!models/Depth-HKM*`); base models live in `~/models`.
Naming rule (from 2026-12-08): `<Model>-<prefix><version>[-<classes>][-<train res>]`, with the prefix and version of the project that trained it: **HKM** this repo's training, **HKML** the Models Lab (`lab/`). Example: `Student-HKM26.1.0-48-736.pt`. The other HackEye prefixes: **HKA** Apple app, **HKD** Android app, **HKL** the HackEye Lab. Branches use the same prefixes: `<prefix><YY>.<major>` (`HKM26.1`, `HKML26.2`).
Files released before 2026-12-08 keep their old names, `<Model>-HackEye<app version 26.x.x>[-<classes>][-<train res>]` (the HackEye version the model shipped in).
HackEye mounts this dir read-only as `/hackeye-models`.

| File | Role | Source / docs |
|---|---|---|
| `Yolo26m-sem-HackEye26.1-48-1280.pt` | App release v26.1.0: m, 48-class merged taxonomy, 1280; the Lab's default seg model and the student's teacher | `training/`, PROGRESS.md |
| `Yolo26x-sem-Vistas124-HackEye-1280.pt` | Dataset creation (x, 124-class Vistas, 1280), not shipped in the app | `training/`, PROGRESS.md "X-1280 run" |
| `Student-HackEye26.4.2-48-736.pt` | Perception student (seg 48 classes + metric ray depth), torch checkpoint, 58 MB, sha256 `51b010fb...` | `learned/student/` |
| `Student-HackEye26.4.2-48-736-int8.mlpackage/` | The student as one Core ML package (INT8 weights, enumerated 1280x736 / 736x1280), 13 MB | `learned/student/` (`export_coreml.py`) |
| `Steps-HackEye26.4.4.json` | Learned walking speed: ridge step length (7 coefficients + intercept, LORO report) | `learned/position/` |
| `BirdsEye-HackEye26.4.5-736.pt` | Bird's-eye refiner (U-Net, torch checkpoint with thresholds), 4.1 MB, sha256 `9b7b4154...` | `learned/birdseye/` |
| `Tracks-HackEye26.4.6.pt` | Tracking head: association MLP + path predictor, numpy archive under the `.pt` name, 143 KB | `learned/tracking/` |
| `Decision-HackEye26.4.8.pt` | Decision head (beep / speak MLP), numpy archive under the `.pt` name, 33 KB | `learned/decision/` |
| `Decision-HackEye26.4.8-distilled.pt` | its distilled base (what the Lab's Retrain fine-tunes from) | `learned/decision/` |
| `Decision-HackEye26.4.8-replay.npz` | the rehearsal sample used by the fine-tune | `learned/decision/` |
| `Decision-HackEye26.4.8-report.json` | the training report (distillation, thresholds, fold scores) | `learned/decision/` |
| `Depth-HKM26.1.6-fastvit-640x352.pt` | Phone depth model (FastViT-S12 + FPN, metric canonical depth, cond height/pitch), the "phone" pick (best 0019 band score, step 15000), torch checkpoint, 35 MB, sha256 `f1398dbd...` | `learned/depth/`, `learned/docs/plans/HKM26.1-D4-release-results.md` |
| `Depth-HKM26.1.6-fastvit-640x352-int8.mlpackage/` | The same as Core ML (INT8 weights, ANE-clean, enumerated 640x352 / 352x640), 8.9 MB; A14 5.0-5.5 ms with `.cpuAndNeuralEngine` | `learned/depth/export_student.py` |
| `Seg-Yolo26m-sem-HackEye26.1-48-<W>x<H>-<fp16\|int8>.mlpackage/` | The app seg model `Yolo26m-sem-HackEye26.1-48-1280.pt` as Core ML (4 packages: 1280x736 / 736x1280, fp16 26 MB / INT8 13 MB; RGB 0..255 in, logits `(1,48,H/8,W/8)` out), ANE-clean; references in `ref-seg/`, report `export_report_seg.json` | `learned/seg/` |

The v26.4.9 student candidates (c1-c3, not released) are not here; they are run outputs in `~/media/hackeye-models/learned/student/`.
Moved here from HackEye `models/` and `common/config/steps.json` in v26.4.10 (renamed to the full version of the release they shipped in).
