# HKM26.1 D4 prep: student candidates and the A14 timing kit (2026-12-20)

Code: [`../../depth/`](../../depth/) (`student.py`, `export_student.py`, `student_losses.py`, `train_student.py`, `student.json`, tests `test_student.py`, `test_student_train.py`). Nothing is committed.
Packages: `~/media/hackeye-models/learned/depth/a14/` (25 `.mlpackage`, `manifest.json`, `export_report.json`, `ref/`, `MAC_PROMPT.txt`, 673 MB).
Plan reference: [`HKM26.1-depth.md`](HKM26.1-depth.md) D4 step 1 (architecture selection first, by real A14 latency) and the generalisation section (conditioning on height and pitch).

## Result in short

- Five candidate families, 11 candidate-and-size combinations, **25 Core ML packages** exported (fp16, INT8 weights, plus INT8-everything for the ViT). All load as specs, no flagged ops (no unfold, gather, dynamic reshape), every package has the inputs `image` + `cond` and the output `depth`.
- **Core ML cannot predict on Linux**, so "coremltools prediction matches PyTorch" is **not checked here**. What is checked on CPU: reparameterised vs training form, fp16-simulated vs fp32, INT8 round trip vs fp32, the package spec. The Core ML-vs-PyTorch parity is step 5 of the Mac prompt (it ships a reference image and the fp32 outputs per package).
- **Nothing is trained in the packages** (training: [`HKM26.1-D4-results.md`](HKM26.1-D4-results.md)). The timing packages carry random weights (DA3-SMALL init for `da3s`, ImageNet init for `fastvit`). Latency does not depend on the weights.
- `train_student.py` is written and unit-tested on CPU (synthetic batch through every loss, one optimiser step, a fit test), not run: the D3 corpus is still being produced and the architecture is not chosen.

## Candidates

All output **log canonical depth** `ln(depth_m * 300 / f)` in the network (exp on export = canonical depth, metres = canonical * f / 300 at runtime, f = mean focal of the network input in pixels), the same form as the D2 teacher. Every model takes `cond` (1, 4) = `student.cond_features(height_m, pitch_deg)`; FiLM (scale and shift per channel, zero-initialised so the starting model equals the unconditioned one) at the decoder fusion points (CNNs: 3-4 sites, ViT: 5 sites of the DPT head).

| id | architecture | params M (inference form) | GMACs per size | input sizes (W x H), orientations | output | init | licence |
|---|---|---|---|---|---|---|---|
| `zip10` | ZipDepth-NPU, dims 48/96/192/384, decoder 96 | 6.17 | 4.41 @ 640x352, 2.89 @ 512x288 | 640x352, 512x288; enumerated landscape + portrait | 1/2 | random (trained by us) | code MIT; published weights not used |
| `zip15` | ZipDepth-NPU x1.5 (all channels x1.5, rounded to 8) | 13.86 | 9.87 @ 640x352, 6.46 @ 512x288 | 640x352, 512x288; enumerated | 1/2 | random | as above |
| `zip20` | ZipDepth-NPU x2.0 | 24.61 | 11.46 @ 512x288, 8.92 @ 448x256 | 512x288, 448x256; enumerated | 1/2 | random | as above |
| `fastvit` | timm FastViT-S12 (attention-free, RepMixer) + FPN decoder (96 ch) | 8.66 | 8.45 @ 640x352, 5.53 @ 512x288 | 640x352, 512x288; enumerated | 1/4 | ImageNet (`apple_in1k`) | Apple Sample Code License (code + weights) |
| `da3s` | DINOv2 ViT-S (DA3-SMALL layout: camera token, 2D RoPE, qk-norm, 12 layers) + the depth branch of the DA3 DualDPT head (features 64) | 25.01 | 18.62 @ 448x252, 26.57 @ 518x294 | 448x252, 518x294 landscape, 252x448 portrait; **one fixed shape per package** | 1/3.5 | DA3-SMALL (Apache-2.0), all weights load, parity with the package checked | Apache-2.0 |

MACs are counted in the reparameterised inference form with `torch.utils.flop_counter` (conv, matmul, linear; half the FLOPs). For scale: the DA2-S package that takes 29.57 ms on the A14 is ~40 GMACs at 518x392 (estimate, 1036 tokens); the perception student 33.6 ms.

Architecture notes:
- **zip\***: the encoder of ZipDepth (RepVGG-style blocks fused at export, strip pooling, channel attention, global context, SPPF, cross-scale) and its fusion decoder at 1/2 resolution. Changes: width multiplier; the spatial softmax of the global-context block written as `amax / exp / sum` (shape agnostic, the original `view(B, 1, H*W)` is baked at trace time); every resize `scale_factor=2`; the learned x2 to full resolution off by default (`upsample_out`; the engine samples a 120x68 grid), so the output is 1/2 resolution; no ReLU on the output (log depth).
- **fastvit**: attention-free variant (`s12`); the `sa*` variants reshape tokens with run-time shapes. Reparameterised with `timm.utils.reparameterize_model` on export.
- **da3s**: one plain-ViT forward with DA3's single-view behaviour: camera token replaces the cls token at layer 4, RoPE from layer 4 (the odd "global" layers use constant patch positions, as DA3 does with one view), qk-norm from layer 4, the four feature layers 5/7/9/11 with local and global halves concatenated. The head keeps `refinenet1` at the 4x patch grid (the package's last x2 resize is dropped: 4x less work in the output convs); the second head channel (confidence) and the ray branch are dropped. Position embedding interpolation and RoPE are constants (frozen at export), attention is explicit matmul + softmax. The 518x294 grid (21 x 37 patches) is odd, so two resizes of the head are not x2 (fixed `size=`, bilinear align_corners): the timing shows whether the ANE minds.
- **Conditioning**: `cond_features(h, pitch) = ((h - 1.4) / 0.5, pitch / 30 deg, sin(pitch), cos(pitch) - 1)`, zeros = reference mount (chest 1.4 m, level) = "no information". Training sets it to zeros for unknown height / pitch and at random (15 %), so the model also works without it.

### Licence decision (ZipDepth and the others)

- **ZipDepth code is MIT.** Its published checkpoints (`~/models/zipdepth/checkpoints`) were distilled from DA2-L pseudo-labels (DA2-L is CC-BY-NC) and the repository ships no ImageNet encoder weights. Decision: **architecture only**: our `zip*` start from random weights and are trained by us on the D3 pseudo-labels (the DA3 teacher, Apache-2.0 base), LiDAR and SANPO. No ZipDepth weight is loaded anywhere (`student.py` has no loader for them). A warm start from `zipdepth_base_npu.pth` is not implemented (our module names and blocks differ: FiLM, shape-agnostic global context, no learned x2) and would carry the non-commercial status of those weights; the user's apps are open source and non-commercial, so it would be acceptable if a probe run showed a need, but it is not needed to choose the architecture.
- **DA3-SMALL**: Apache-2.0 (code and weights).
- **FastViT / timm**: the `ml-fastvit` licence is the Apple Sample Code License (personal, non-exclusive licence; redistribution keeps the notices); timm tags the weights `fastvit-license` and the model card says "observe the original license". Not OSI, so `THIRD_PARTY_LICENSES.md` gets an entry when a FastViT student is released.
- To add to `THIRD_PARTY_LICENSES.md` at release: ZipDepth (MIT, architecture), DA3-SMALL (Apache-2.0), FastViT (Apple Sample Code License), whichever survives the choice.

## Export checks (`export_student.py`, CPU, results in `a14/export_report.json`)

| candidate @ size | fused vs training form (max abs, rel median) | fp16-sim vs fp32 (rel median) | INT8 round trip vs fp32 (rel median, random weights) | cond effect (rel median, random FiLM) | ops | MB fp16 / int8 / int8all |
|---|---|---|---|---|---|---|
| zip10 640x352 | 1.3e-4, 9e-7 | 3.0e-3 | 0.43 | 0.037 | 505 | 12.4 / 6.3 |
| zip10 512x288 | 7e-5, 1e-6 | 2.7e-3 | 0.10 | 0.028 | 505 | 12.4 / 6.3 |
| zip15 640x352 | 5e-5, 1e-6 | 6.7e-3 | 0.21 | 0.017 | 505 | 27.8 / 14.0 |
| zip15 512x288 | 3e-5, 9e-7 | 1.6e-3 | 0.29 | 0.021 | 505 | 27.8 / 14.0 |
| zip20 512x288 | 9.5e-5, 5e-6 | 6.6e-3 | 0.21 | 0.055 | 505 | 49.3 / 24.8 |
| zip20 448x256 | 2e-5, 7e-7 | 1.9e-3 | 0.13 | 0.048 | 505 | 49.3 / 24.8 |
| fastvit 640x352 | 1.5e-5, 5e-7 | 1.3e-3 | 0.012 | 0.034 | 645 | 17.4 / 8.9 |
| fastvit 512x288 | 1.1e-5, 4e-7 | 8.8e-4 | 0.012 | 0.032 | 645 | 17.4 / 8.9 |
| da3s 448x252 | no reparameterisation | 5.3e-4 | 0.003 (conv only) | 0.008 | 1899 | 51.4 / 47.2 / 26.1 |
| da3s 518x294 | | 6.3e-4 | 0.003 | 0.007 | 1899 | 52.1 / 47.6 / 26.4 |
| da3s 252x448 | | 5.7e-4 | 0.006 | 0.005 | 1899 | 51.4 / 47.2 / 26.1 |

- All 25 package specs: outputs `['depth']`, inputs `image` (ImageType, enumerated landscape + portrait for the CNNs, one shape for the ViT) and `cond` (1, 4), **no flagged ops** (unfold, gather, scatter, topk, cumsum, dynamic resize), op histograms in the report. The ViT has 1899 ops (against 505-645 for the CNNs).
- Reparameterisation is exact (1e-4 relative at worst); the fp16 error (CPU half-precision simulation) is below 0.7 % relative; the conditioning has an effect only after FiLM is non-zero (zero at init is unit-tested: `test_conditioning_is_identity_at_init_and_acts_after_training`).
- **INT8 on the ZipDepth candidates is a risk:** the round trip of random weights moves the output by 10-43 % (median). The cause is the known RepVGG post-training-quantisation problem: after fusion the identity and 1x1 branches sit in the 3x3 kernel as outliers, so one per-channel INT8 scale is coarse. FastViT (0.012) and the ViT (0.003, conv only) quantise well. For the zip family expect fp16, or quantisation-aware training. The random-weight numbers are not an accuracy prediction (trained kernels differ), but the direction is the known one. The INT8 timing is still worth having (does INT8 weights help the A14 at all?).
- DA3-SMALL parity (unit test `test_da3_small_parity_with_the_package`): the four backbone feature layers equal the package's to 7e-5 (max abs, fp32), the shared part of the DPT head (up to `refinenet2`) to 5e-6, all pretrained keys load; only the FiLM / trunk keys are new.

## The A14 timing prompt (for the Mac / Xcode session)

SFTP transfer (the user does this first, the Mac repo path is `/Users/brunopinto/Repos/HackEye/Apple`):

1. In the SFTP client connect to the Linux box and open `/home/megabeast/media/hackeye-models/learned/depth/a14/`.
2. Download the **whole folder** (673 MB: 25 `*.mlpackage` directories, `manifest.json`, `export_report.json`, `ref/`, `MAC_PROMPT.txt`) to `/Users/brunopinto/Repos/HackEye/Apple/HackEyeBenchmarks/DepthCandidates/` (create it; keep the `.mlpackage` directory structure; if the client has trouble with directories, on the Linux box run `tar -C ~/media/hackeye-models/learned/depth -cf /tmp/a14.tar a14` and download that single file, then `tar -xf` it on the Mac and delete `/tmp/a14.tar` on the Linux box afterwards).
3. Open Claude Code in `/Users/brunopinto/Repos/HackEye/Apple` and paste the block below (the same text is in `a14/MAC_PROMPT.txt` and in the mail).

```
Task: time the HackEye depth-student CANDIDATES (HKM26.1 D4) on the iPhone 12 Pro Max (A14) and report, the same way as the v26.4.2 gate 3 run (Apple/memory/a14_student_benchmark.md). Benchmark-only: do not wire anything into the app pipeline, do not change the app's behaviour.

Context
- The packages are UNTRAINED architecture candidates (random weights; DA3-SMALL / ImageNet start for two of them). Only latency, compute-unit placement and Core ML parity matter; do not judge depth quality.
- Budget for the depth model alone: median <= 25 ms and p90 <= 30 ms (computeUnits = .all, 10 warm-up + 50 timed predictions). References: today's DA2-S F16 29.57 ms median (518x392, ANE 98 %), the app seg model 4.67 ms, the perception student 33.59 ms.
- The packages are in Apple/HackEyeBenchmarks/DepthCandidates/ (copied there by the user over SFTP, NOT part of git; make sure they are git-ignored and never committed): 25 *.mlpackage folders named DepthCand-HKM26.1.4-<cand>-<W>x<H>-<fp16|int8|int8all>.mlpackage, manifest.json (per package: shapes as [W,H], output size, params, GMACs, licence), export_report.json, ref/*.npz (a uint8 test image, the cond vectors cond0/cond1 and the fp32 reference outputs depth0/depth1 of the same model).
- Candidates (cand id): zip10 / zip15 / zip20 = ZipDepth-NPU width x1.0 / x1.5 / x2.0 (CNN, enumerated landscape + portrait shapes in ONE package), fastvit = FastViT-S12 + FPN (CNN, enumerated), da3s = DA3-SMALL ViT-S + DPT (fixed shape per package: 448x252 and 518x294 landscape, 252x448 portrait; precisions fp16, int8 = conv weights INT8, int8all = every linear INT8 too).
- Inputs of every package: `image` (RGB ImageType, scale 1/255, the model normalises inside) and `cond` (MultiArray float32 shape [1,4], the camera height / pitch conditioning; feed ZEROS for timing). Output `depth` (canonical depth, (1,1,h,w), see manifest out_wh).

Steps
1. Work on a new branch from the current default line (name it HKA26.1-d4-timing). Check that Apple/HackEyeBenchmarks/DepthCandidates/ exists with manifest.json and the packages; if not, stop and tell me.
2. Extend the benchmark target (Apple/HackEyeBenchmarks/HackEyeBenchmarks.swift):
   a. `bench()` must feed a zeros MLMultiArray [1,4] float32 named `cond` when the model has that input (keep every existing test working and unchanged in behaviour).
   b. New test `testDepthCandidateTimings`: read DepthCandidates/manifest.json (from the Documents folder on the device, see 3). For every entry (in manifest order; an optional only.txt next to it lists package stems to run, if present): compile the package on the device (MLModel.compileModel, as testDA2Timings does; record compileMs), take MLComputePlan (computeSplit as the existing tests, PLUS the list of ops whose preferred device is not the Neural Engine: op type, preferred device, share of the estimated cost, top 12), then bench() at EACH shape of the entry (the manifest `shapes` are [W,H]; the enumerated CNN packages have 2: landscape and portrait). Use the existing noiseBuffer(width:height:) at exactly that shape. Wait for thermalState nominal (max 90 s, log the wait) before each package; delete the compiled model afterwards.
   c. Print one BENCH| line per package and shape in the existing format (model name = the package stem) and write timings_depth_candidates.json through report().
3. Get the packages onto the phone: xcrun devicectl list devices (the iPhone 12 Pro Max, wired, Low Power Mode off, screen on, nothing else running), then
   xcrun devicectl device copy to --device <id> --domain-type appDataContainer --domain-identifier pt.brulai.HackEye --source Apple/HackEyeBenchmarks/DepthCandidates --destination Documents/DepthCandidates
   (if the directory copy fails, copy each *.mlpackage and manifest.json one by one). The package set is about 680 MB.
4. Run testDepthCandidateTimings on the device. Then run it a second time (whole set again, to see the spread). Finally, for every package whose .all split shows GPU or CPU above 5 % of the cost, repeat it with computeUnits = .cpuAndNeuralEngine (so we see the ANE-only latency) and report that as an extra row. Also run the existing DA2 test (if DepthAnythingV2SmallF16.mlpackage is still in Documents) and the app seg test in the same session as the reference rows, so that the references share the conditions of the candidates.
5. Core ML parity on the Mac (CPU only, no phone): in a venv (python3 -m venv ~/.venvs/ct && pip install coremltools numpy pillow) run, for every package and its ref/*.npz:
   import coremltools as ct, numpy as np; from PIL import Image
   z = np.load(ref); m = ct.models.MLModel(pkg, compute_units=ct.ComputeUnit.CPU_ONLY)
   for c, d in (("cond0","depth0"),("cond1","depth1")): y = m.predict({"image": Image.fromarray(z["image"]), "cond": z[c]})["depth"]; err = np.abs(y - z[d]) / np.abs(z[d]); print(pkg, c, float(np.median(err)), float(err.max()))
   (the image in ref/ is at the FIRST shape of the package; for enumerated packages run it as is). Expectation: fp16 packages median relative error < 1 %, int8 packages larger (untrained random weights: report only). Flag any package with fp16 median error > 3 % or an output shape different from manifest out_wh (note: Core ML returns (1,1,h,w)).
6. Write Apple/memory/a14_depth_candidates.md (same layout as a14_student_benchmark.md): device and OS, thermal state, the BENCH| lines of the run, a table with one row per package and shape: candidate, precision, shape, params M, GMACs, compute units / planned split (ANE %, GPU %, CPU %, op counts), median ms, p90 ms, min / max, load ms, first prediction ms, compile ms, peak footprint / delta, thermal start / end, the budget verdict (median <= 25 and p90 <= 30: PASS / FAIL), the ratio to DA2-S (29.57 ms); the second-run spread; the .cpuAndNeuralEngine rows; the list of ops that fall back from the ANE per package; the parity table of step 5; any compile / load error verbatim.
7. Commit the Swift changes and the memory file on the branch (not the packages, do not push). Reply with the table and, in three lines, which candidates pass the budget at their largest input size and which fall back from the ANE and why (ops).
```

## How the result picks the architecture

1. **Latency gate (this phase).** From the timing: a candidate/size is **in** when median <= 25 ms and p90 <= 30 ms with computeUnits `.all` at its portrait **and** landscape shapes (the CNN packages carry both; the ViT's portrait package has the same token count) and no large ANE fallback (ANE share of the cost >= 90 %; a fallback of a few ops to the GPU/CPU is acceptable only if the time is within budget). Also note the load / compile time (the A14 compiles on first load: student 2.5 s) and the memory footprint.
2. **Probe training (next phase, ~2 h GPU per candidate).** The in-budget candidates, at their largest in-budget size, are trained with the same recipe for a short schedule (about 8k steps of the 40k, same corpus, same seed) and scored on 0019 per band; the early-stop rule applies. The best of the in-budget set by the mean band AbsRel (and not worse than DA2-S at any band) is **the** architecture and gets the full run (+ the `--no-teacher` control with the same architecture).
3. **Tie-breakers:** INT8 viability (zip family needs QAT; FastViT and the ViT quantise well), headroom under the budget (a candidate at 15 ms leaves room for a larger input or the app's other models on the shared ANE), the foundation prior of the DA3-SMALL init (generalisation to other mounts and cameras is the user's requirement; a randomly initialised CNN has to learn it from the D3 corpus alone).
4. **If nothing is in budget** at 448-512 wide: the fallback is a smaller input (the engine samples 120x68), then DA2-S-style pruning of the ViT (6-8 layers), not a slower model.

Expected from the MACs alone (a guess, not a measurement; the A14 ANE favours plain convolutions and is much slower for transformer attention and LayerNorm): the CNNs well under the budget, `da3s` at 448x252 (18.6 GMACs, ~45 % of DA2-S) the one that may not be.

## train_student.py (prepared, not run)

`learned/depth/run.sh train_student.py {selftest,plan,train,eval}`; recipe and weights in `student.json`.

- **Losses** (`student_losses.py`, `train_student.batch_loss`): LiDAR tier 1 / 2 labels (L1 + SILog on log canonical depth, weight 3, the D2 tier-2 weights); Laplacian NLL to the teacher pseudo-labels with the flip-TTA disagreement as the scale `b = clamp(0.05 + unc, 0.6)` on pixels without a real label; SANPO real depth (`--sanpo-labels gt|teacher|both`); multi-scale gradient / edge matching to the dense target (pseudo-label where confident, else SANPO depth); **temporal gradient matching** (a label pixel of frame t moved into frame t+gap with the D0 relative pose `R2^T R1`, `R2^T (T1 - T2)`; the change of predicted log depth must follow the geometry, so a level error costs nothing and a step-count flip does; pairs 1-3 rows apart, within 0.6 s, crop only (no rotation / flip) so the pose stays valid); scale-and-shift-invariant loss in inverse depth to the teacher's relative depth on Vistas.
- **Augmentation:** FOV crops (0.5-1 of the frame), camera pitch +-20 deg (the label depth is re-projected, `z' = z r3.K^-1 p`, and the conditioning pitch moves with it: unit-tested sign), roll, flip, colour. Mount height cannot be simulated from one image: the conditioning height is a per-kind constant (`data.cam_height_m`; iPhone chest 1.35 m LiDAR-measured, SANPO chest 1.34, head 1.67 from the D2 diagnosis; synthetic and Vistas unknown = zeros). A manifest field `cam_height_m` overrides it per row, if D3 ever writes one.
- **Stopping:** `train_teacher.stop_reason` imported as is (3 evals without a new best, best older than 20 % of the planned steps, or 3 consecutive worse; the step-0 evaluation counts), logged to `log.jsonl`. Selection score = mean 0019 AbsRel over the bands 0-3 / 3-6 / 6-10 / 10-20 m. Checkpoints `/depth/student/<cand>-<W>x<H>[-noteacher]/{best,last}.pt`.
- **`--no-teacher` (user-approved control run):** no pseudo-label term, no gradient target from the teacher, no Vistas; LiDAR + SANPO real depth only; the SANPO frames are the same manifest list, so the images match the main run. `--sanpo-labels teacher` is refused in that mode.
- **Loader interface to D3** (`pseudo_io.read_manifest` / `read_sample`, written by `pseudo_label.py`): rows of `/depth/pseudo/manifest.jsonl` with `source` (iphone / sanpo / vistas), `split` (only `train` is used), `kind`, `k` + `k_wh`, `pitch_deg`, `has_lidar_label` + `d0_rec` + `d0_id` (the LiDAR frames get their pseudo-label by that key), `rgb_root` + `rgb_path`, `gt_path`, `relative_only`, `bin` + offsets. Unknown extra fields are ignored. Manifest pseudo depth is metric (u16 cm at 640 wide) of the source camera; the loader re-projects it with the sample's geometry like any label. Tested with a synthetic corpus written by `pio.write_chunk`.
- **Evaluation:** `eval --ckpt ... --sets 0019 0021 sanpo [--no-cond]` (per band AbsRel and failure rate with the D1 / D2 metric code, student-size inputs, IMU pitch as the conditioning for the iPhone sets, zeros for SANPO). **Not yet there:** the people / vehicle pixel breakdown the control run asks for (needs the class grids of `bench.py prepare`, deleted by `bench.py clean`, and a moving-class mask export), and the evaluation axes of the generalisation section (camera model, FOV, user height) beyond the SANPO kinds.
- The D4 gate (0021: within 15 % of the teacher at every band, better than DA2-S at every band, timing gate) is evaluated by `eval` + the A14 timing; nothing in this phase touches 0021.

## Tests

`learned/test.sh depth` (132 passed): `test_student.py` (output shapes of every candidate, portrait and other multiples of 32, params / MACs counted, conditioning identity at init and effect after training, per-sample conditioning, reparameterisation, shape-agnostic global context, RoPE tables, DA3-SMALL parity with the package, no unfold / dynamic resizes in the CNN code) and `test_student_train.py` (Laplacian NLL, SSI invariance, temporal loss: level offset free, step flip penalised, points leaving the frame skipped; geometry: pitch sign, FOV crop raises the focal, still geometry for pairs; conditioning of a sample; manifest grouping and a dataset item from a synthetic corpus; early-stop rule reuse; one optimiser step of every loss with and without the teacher; a fit test). `learned/test.sh` now mounts `~/models` read-only at `/base-models` for the DA3-SMALL parity test.

## Open issues

- **Core ML parity is unchecked on Linux** (no prediction runtime); it is step 5 of the Mac prompt.
- **A14 latency is unmeasured**: all selection logic above waits for the numbers.
- INT8 for the ZipDepth family (see above); the ViT's attention stays fp16 in `int8` (conv-only quantisation), `int8all` quantises every linear for timing only (accuracy of attention INT8 is not evaluated).
- The ViT is one fixed shape per package; a shipped student with portrait + landscape needs two packages or a multi-function package (iOS 18); the CNNs use enumerated shapes in one package, as the perception student.
- The 518x294 ViT has odd patch grids (21 x 37) and non-x2 resizes in the head.
- No training has been run: LR and weights in `student.json` are the plan's defaults (encoder 5e-5 / decoder 5e-4 for the ViT, 1e-3 for the from-scratch CNNs), unvalidated. The mix (LiDAR 0.35, pseudo iPhone 0.15, SANPO 0.30, Vistas 0.20) is a first guess.
- Mount height augmentation is not possible from a single image; the height cue is per source, so the model can learn "source" rather than "height" (SANPO chest 1.34 m vs iPhone 1.35 m are almost the same). More recordings at other heights (the D0 recording guidance) are the real fix.
- Portrait is not trained (as D2); the CNN candidates accept it at test time, the ViT needs its own package.
- D3 manifest format: read from `pseudo_io.py` / `pseudo_label.py` as they were while D3 was still running (chunks 0-4 of iPhone 0014 existed); if D3 changes a field name, `train_student.Corpus` / `StudentDataset.__getitem__` are the only places that read it.
