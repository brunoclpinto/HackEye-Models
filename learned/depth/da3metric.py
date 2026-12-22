"""DA3METRIC-LARGE wrapper (HKM26.1 D1): metric planar depth from one RGB frame and its intrinsics.

Depth Anything 3 metric model (Apache-2.0, ``depth-anything/DA3METRIC-LARGE``): a plain ``DepthAnything3Net`` (DINOv2-L + DPT, no
camera decoder) whose output is *canonical* depth. The package turns it into metres in ``apply_metric_scaling`` (used inside
the nested model, not in ``DepthAnything3.inference`` for this model):

    metric_depth = canonical_depth * f / 300,     f = (fx + fy) / 2 in pixels of the image the network SAW (its processed size)

so the focal must be rescaled from the source frame to the network's input (``process_res`` = longest side, rounded to a
multiple of the patch size 14; the two axes can scale slightly differently, hence the mean). Depth is planar z.
Same loading and call conventions as ``engine.infer.depth.model.DepthModel`` (fp32 weights, DA3's own autocast).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

CANONICAL_FOCAL = 300.0  # depth_anything_3.utils.alignment.apply_metric_scaling default scale_factor
DEFAULT_DIR = "depth-anything/DA3METRIC-LARGE"


def metric_from_canonical(depth: np.ndarray, k_src: np.ndarray, src_wh: tuple[int, int]) -> np.ndarray:
    """Canonical depth (h, w) of a network input derived from a ``src_wh`` frame with ``k_src`` = (fx, fy, cx, cy) -> metres."""
    h, w = depth.shape
    f = 0.5 * (float(k_src[0]) * w / src_wh[0] + float(k_src[1]) * h / src_wh[1])
    return depth * (f / CANONICAL_FOCAL)


class Da3Metric:
    def __init__(self, device: Any, root: str | None = None) -> None:
        os.environ.setdefault("DA3_LOG_LEVEL", "WARN")
        from depth_anything_3.api import DepthAnything3

        root = root or os.environ.get("HACKEYE_DEPTH_MODEL_ROOT", "/base-models")
        path = Path(root) / DEFAULT_DIR
        if not (path / "model.safetensors").is_file():
            raise FileNotFoundError(f"DA3METRIC-LARGE weights not found in {path}")
        self.device = device
        self.model = DepthAnything3.from_pretrained(str(path)).to(device=device).eval()

    @torch.inference_mode()
    def predict(self, rgb: np.ndarray, k: np.ndarray, process_res: int = 504) -> np.ndarray:
        """Metric planar depth (h', w') of the processed size for an RGB uint8 frame and ``k`` = (fx, fy, cx, cy) of that frame."""
        pred = self.model.inference([np.ascontiguousarray(rgb)], process_res=process_res)
        d = pred.depth[0].astype(np.float32)
        return metric_from_canonical(d, k, (rgb.shape[1], rgb.shape[0])).astype(np.float32)
