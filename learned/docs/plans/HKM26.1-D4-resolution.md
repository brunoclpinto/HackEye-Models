# HKM26.1.5: FastViT pick, resolution study and ANE-clean export

Status: approved 2026-12-21 ("go for it"). Planner / reviewer: Opus. Worker: Sonnet. Steps 1-5 done 2026-12-21 (results: [HKM26.1-D4-resolution-results.md](HKM26.1-D4-resolution-results.md)); the A14 run 2 (step 5) and the pick (step 6) are pending.

## Why
The A14 timing of the untrained D4 candidates (HackEye `Apple/memory/a14_depth_candidates.md`, branch `HKA26.1-d4-timing`, commits 24f244d and 10c5d63) found:

| Candidate | Largest input | `.all` median / p90 ms | `.cpuAndNeuralEngine` ms | Notes |
|---|---|---|---|---|
| FastViT-S12 + FPN | 640x352 | 7.0-8.7 / ≤12 | 3.5 (512x288) | INT8 parity 1.2-1.4 % |
| ZipDepth x1.0-x2.0 | 640x352 | 4.6-13 | 4.7 (zip10) | INT8 parity 6-19 % (random weights) |
| DA3-S | 448x252 | 18.4-21.2 (run 2 up to 23.7 / 25.0) | n/a | 518x294 fails (29-34 ms); portrait export off (fp16 parity 5.9 %); 14x14 patch-embed conv on the CPU |

**Decision (Opus, 2026-12-21): FastViT, not DA3-S.** This is an exception to the rule mailed before the timing ("DA3-S if both fit"), for four reasons:
- DA3-S fits with a thin margin and swings by about 4 ms between runs.
- Its portrait export needs fixing.
- In the pilots it lost to FastViT at 10-30 m (0.192 / 0.302 vs 0.179 / 0.254).
- FastViT's speed headroom (5-10x) allows a higher input resolution.

**Open questions raised by the user** (the Apple report, "Open concerns"):
1. The candidates were timed at half resolution, not at the production 1280x736.
2. The accuracy lost by running depth at half resolution is unknown. Accuracy at 640x352 *is* measured (D4 pilots on 0019); the gain from a higher resolution is not.

**Export issue:** on the CNNs, 5 tiny ops sit on the GPU under `.all`: the `cond` linear and the image-normalisation `sub` / `mul` / `cast`. Each prediction then makes an ANE↔GPU round trip, which costs 35-40 % of the latency.

## Steps
1. **Zero-shot resolution check.** Evaluate the pilot `Depth-HKM26.1.4-fastvit-640x352.pt` on 0019 at 640x352, 960x544 and 1280x736. Canonical focal space keeps the metric scale right.
2. **Resolution fine-tunes.** Start each from the pilot best checkpoint (step 14000), with the same recipe and data mix:
   - one run each at 640x352 (the control: same extra training, no resolution change), 960x544 and 1280x736;
   - 6000 steps each; LR peak at 0.3x the pilot's, 300 warm-up steps, cosine;
   - **EMA of the weights (decay 0.999)**, evaluated on 0019 every 1000 steps. The pilot evals swung ±0.02 in score between checkpoints, more than a resolution effect would be.
   - Keep the effective batch at 24 (gradient accumulation where VRAM does not fit). The early-stop rule (4 evals / 25 %) applies.
3. **Comparison on 0019.** Use the final EMA (or best EMA) of each run, and score every model at its own resolution:
   - per-band AbsRel (0-3 / 3-6 / 6-10 / 10-20 / 20-30 m) and failure rate;
   - paired bootstrap CI of the difference vs the 640x352 control (same frames);
   - **edge band**: AbsRel on label pixels within 4 px (at 1280x736 label scale) of a depth discontinuity (>10 % jump);
   - **thin objects**: AbsRel on label pixels of the thin classes (poles, sign / light posts, bollards, other vertical thin structure that the Lab YOLO taxonomy has), using the Lab YOLO on the 0019 frames. Also report the pixel counts, because LiDAR labels stop at about 8 m and thin-object pixels are few.
   - SANPO val numbers as a side column.
4. **Export (HKM26.1.5), ANE-clean.**
   - Image normalisation: per-channel bias in the `ImageType`, with one shared scale (1 / (255 · mean std)). Fold the remaining per-channel std ratio into the first conv's input-channel weights. This is exact including zero padding, because zero still maps to zero. Net result: no `sub` / `mul` on the image in the graph.
   - `cond`: no standalone `linear` on a (1, 4) tensor. Use a 1x1 conv on (1, 4, 1, 1), or another ANE-friendly form, and avoid the fp32→fp16 `cast` where coremltools allows it (fp16 multi-array input, iOS 16+).
   - Verify the PyTorch parity of the rewritten graph (<1e-3 relative error vs the training form). Report the op histogram, with no `sub` / `mul` / `linear` / `cast` on the input paths.
   - Packages: `Depth-HKM26.1.5-fastvit-<W>x<H>-{fp16,int8}.mlpackage` per trained resolution, each enumerating landscape + portrait, with trained weights, `ref/*.npz` and `manifest.json` in the same format as the D4 prep. They go to `~/media/hackeye-models/learned/depth/a14/`, after removing the 25 untrained candidate packages there (their timings are recorded in HackEye `Apple/memory/a14_depth_candidates.md`).
5. **Mac prompt.** Append a short "Run 2" section to HackEye `Apple/docs/plans/HKA26.1-d4-timing.md` on branch `HKA26.1-d4-timing`:
   - copy the new `a14/` contents (replacing the old);
   - run `testDepthCandidateTimings` and `testDepthCandidateTimingsCPUAndANE` (no code change);
   - run the Mac parity;
   - append the results as a "Run 2 (HKM26.1.5, trained FastViT)" section to `a14_depth_candidates.md`.
6. **Pick rule** (applied by Opus after run 2): the highest resolution that both fits ≤25 ms median / ≤30 ms p90 under the chosen compute units *and* is better than the 640x352 control with a CI excluding 0 in at least one of 6-10 / 10-20 / 20-30 m or the thin-object slice, without being worse elsewhere. Otherwise 640x352. Then the full release run at that resolution.

## Not in scope
- 0021 (test set): untouched.
- DA3-S / ZipDepth training.
- Shadow mode in the app: after the resolution pick.
