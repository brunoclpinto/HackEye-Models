# Third-party licences and acknowledgements

HackEye-Models trains the segmentation models of [HackEye](https://github.com/brunoclpinto/HackEye), a
free, open-source, **non-commercial** project. This repository's own code (training and conversion
scripts) is under the [Apache License 2.0](LICENSE).

**The trained models in `models/` are not Apache-2.0.** They inherit the terms below. That is what this
file is about.

> This is a good-faith summary, not legal advice. The linked licence texts are what bind.

Last reviewed: 2026-10-17. The app and RnD side is covered in HackEye's
[THIRD_PARTY_LICENSES.md](https://github.com/brunoclpinto/HackEye/blob/main/THIRD_PARTY_LICENSES.md).

---

## 1. Requires legal handling

| Component | Used for | Licence / terms | What it means |
|---|---|---|---|
| **Ultralytics** (library and YOLO26 weights: `yolo26*-sem-ade20k.pt`, `yolo26s-sem.pt`) | The whole training rig, and the warm-start checkpoints of every model in `models/` | [AGPL-3.0](https://github.com/ultralytics/ultralytics/blob/main/LICENSE) | Ultralytics treats models trained or fine-tuned with its library as covered by AGPL-3.0 unless an Enterprise licence is bought. **`models/*HackEye*.pt` are therefore distributed under AGPL-3.0**: whoever receives or serves them must be able to get the complete corresponding source, which is this repository at the matching commit. |
| **Mapillary Vistas v2.0** | Training data of every `*HackEye*` model | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) plus Mapillary's research licence ([mapillary.com/dataset/vistas](https://www.mapillary.com/dataset/vistas)); see `vistas-raw/LICENSE` in the datasets dir (`~/media/hackeye-models/datasets`) | **Don't redistribute the data.** It is gitignored; each user registers and downloads it themselves. The models are for **non-commercial use, with attribution to Mapillary**. Whether ShareAlike extends to trained weights is unsettled; this project takes the cautious reading and releases them only under non-commercial, attribution-preserving terms that are compatible with it. |
| **ADE20K** | The data behind Ultralytics' `yolo26*-sem-ade20k.pt` warm-start | [ADE20K terms](https://groups.csail.mit.edu/vision/datasets/ADE20K/): research and non-commercial use | Non-commercial use, with citation (Zhou et al., CVPR 2017). |
| **Cityscapes** | The data behind Ultralytics' `yolo26s-sem.pt`. It was tried as a warm-start in the A/B grid and rejected, so it isn't in the released models | [Cityscapes terms](https://www.cityscapes-dataset.com/license/) | Only relevant if a future model starts from that checkpoint. |
| **UniDepth v2 ViT-S** (`lpiccinelli/unidepth-v2-vits14`, package `unidepth`) | HKM26.1 depth benchmark (`learned/depth/bench.py`), a candidate only | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) | Non-commercial use with attribution. Fine for this project; it cannot become part of anything commercial, so it is a benchmark reference unless the licence of a shipped model is checked again. |
| **ZipDepth** ([fabiotosi92/ZipDepth](https://github.com/fabiotosi92/ZipDepth), checkpoints in the repo) | HKM26.1 depth benchmark, a candidate only (cloned to `~/models/zipdepth`, commit `91f3fd2`) | Code and checkpoints: [MIT](https://github.com/fabiotosi92/ZipDepth/blob/main/LICENSE). **Training data is not clean:** it was distilled from Depth Anything V2 **Large** pseudo labels (that model is CC BY-NC 4.0) on 17 datasets including Cityscapes, ADE20K, Mapillary and SA-1B | MIT lets us run it for research. Whether the NC terms of the teacher and datasets pass on to the weights is unsettled: treat the checkpoint as **non-commercial** here, like the Vistas models. |
| **SANPO depth model** (`depth.tflite` of [google-research/project-guideline](https://github.com/google-research/project-guideline), the SANPO-trained mobile model; dataset [google-research-datasets/sanpo_dataset](https://github.com/google-research-datasets/sanpo_dataset)) | HKM26.1 depth benchmark baseline only (copied to `~/models/sanpo`) | Model card: **Apache-2.0** (repository LICENSE: Apache-2.0); the SANPO dataset and paper (arXiv 2309.12172) say CC BY 4.0. Pre-trained on OpenImages with DPT pseudo labels (DPT: MIT) and fine-tuned on SANPO | Usable commercially with attribution (Google). Not shipped with the app, benchmark reference only. |

**Released models, in short:** `models/*HackEye*.pt` are free for non-commercial use under AGPL-3.0, with
attribution to Ultralytics, Mapillary Vistas and ADE20K.

---

## 2. Thanks

These permissively licensed projects only ask for attribution:
- **Depth Anything 3** (DA3-SMALL / BASE / DA3METRIC-LARGE) and **Depth Anything V2 Metric Outdoor Small**: Apache-2.0 (ByteDance / HKU), used by the HKM26.1 depth work.
- **PyTorch**: BSD-3-Clause.
- **OpenCV** (`opencv-python-headless`): Apache-2.0.
- **NumPy**: BSD-3-Clause.
- **Pillow**: MIT-CMU.
- **PyYAML**: MIT.
- **polars**: MIT.
- The `pytorch/pytorch` base image.

Thank you to their authors and maintainers, and to Mapillary, MIT CSAIL (ADE20K) and Ultralytics for
making their data and models available to non-commercial projects like this one.
