# seg (HKA26.2): Core ML export of the app segmentation model

`Yolo26m-sem-HackEye26.1-48-1280.pt` (YOLO26m semantic, 48 classes, the Lab default) as Core ML packages for the iPhone 12 Pro Max (A14), so the app runs the same model as the Lab.

| File | Role |
|---|---|
| `export_seg_coreml.py` | exports the four packages + the reference `.npz` + `export_report_seg.json` (below) |
| `run.sh` | `hackeye-rnd` container: `/media` ro, `/hackeye-models` ro, `/out` = `models/` rw, RnD `/rnd` ro; `SEG_PIP=coremltools` installs it for the run only, `SEG_GPU=0` for CPU |

```
SEG_PIP=coremltools learned/seg/run.sh export_seg_coreml.py          # ~30 s, GPU for the parity proxies
```

## Packages (in `models/`, next to the depth packages)

`Seg-Yolo26m-sem-HackEye26.1-48-<W>x<H>-<fp16|int8>.mlpackage`, one fixed shape per package: landscape `1280x736`, portrait `736x1280`. mlprogram, iOS 17 target, fp16 activations.
`fp16` = fp16 weights (26.4 MB); `int8` = weight-only linear symmetric INT8, per output channel (like the depth export; 13.3 MB, 67 of 70 convs; the three tiny ones stay fp16).

| | |
|---|---|
| Input `image` | ImageType RGB 0..255, **scale 1, no bias**. The 1 / 255 is folded into the first conv (BN fused first; exact), so there is no `mul` / `sub` on the image. |
| Output `seg` | raw logits `(1, 48, H/8, W/8)` fp16: `(1, 48, 92, 160)` landscape, `(1, 48, 160, 92)` portrait. Class order = `taxonomies/HackEye26.1-48.yaml` = the ids of the safety mapping. |
| App side | what Ultralytics + the Lab do after the head: bilinear 8x upsample (`align_corners=False`) to the input size, argmax over classes, blank the letterbox padding (`grid.py`: `_mask_padding_and_finish`, padding = sky). The upsample + argmax stay out of the package (a full-res logit map is 64x larger, argmax is off the ANE). |
| Input prep | exactly the Lab: letterbox the camera frame (centred, black padding, `scale = min(W/w, H/h)`) with `cv2.INTER_AREA` for phone frames (`lab.stages.inference`, `MOBILE_RESAMPLE`). |

ANE form: only `conv`, `silu`, `add`, `concat`, `split`, `max_pool`, `upsample_nearest_neighbor` (the neck), `reshape`, `matmul` + `softmax` (the one C2PSA attention block at stride 32, 23x40 = 920 tokens), plus the single fp32 -> fp16 `cast` of the input. No `mul`, `sub`,
`linear`, `gather`, `layer_norm`, `gelu`, no tensor of rank > 4. Two changes were needed for that: the attention was rewritten with literal shapes (tracing the Ultralytics `Attention`
gives shape tensors that coremltools cannot `int()`; same math) and its q scale (`key_dim ** -0.5`) is folded into the q rows of the `qkv` conv. Both are asserted against the original network in the exporter (max abs logit diff < 1e-3).
Core ML cannot give a compute plan on Linux: whether the attention block (matmul 920 x 920) runs on the ANE is for the A14 timing run.

## Parity (Linux proxies; the on-device check is against `models/ref-seg/*.npz`)

`models/ref-seg/Seg-...-<W>x<H>.npz`: 3 frames (the middle frame of Chest-right-0018, Chest-right-0019, Chest-left-0014; 4K phone frames, Lab letterbox, INTER_AREA): `image` uint8 canvas `(3, H, W, 3)`,
`logits` fp32 `(3, 48, H/8, W/8)` of the fp32 network, `class_grid` uint8 `(3, H, W)` (upsample + argmax), `valid` (False on the padding), `source`, `names`. **The portrait references are the same landscape frames rotated 90 degrees clockwise**
(no portrait phone recording exists yet). Check on the Mac: feed `image[i]`, compare `seg` with `logits[i]` (fp16 noise) and, above all, the argmax grid on `valid` pixels.

Agreement of argmax over the non-padding pixels at input resolution (mean of the 3 frames, details in `models/export_report_seg.json`):

| | 1280x736 | 736x1280 |
|---|---|---|
| folded fp32 network vs Ultralytics `predict` (the Lab path) | 99.99 % | 99.99 % |
| fp16 (whole net in half) vs fp32 | 99.94 % | 99.92 % |
| INT8 weight round trip vs fp32 | 98.0 % (95.7 - 99.4) | 99.0 % (98.2 - 99.7) |

INT8 loses up to 4 % of the pixels on a hard frame (0018), fp16 almost nothing; judge INT8 with mIoU on the val set (`training/evaluate.py` with the int8-sim checkpoint idea of `learned/student`) before shipping it as the default; fp16 is 26 MB and A14 timing decides.
