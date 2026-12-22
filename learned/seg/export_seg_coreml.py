"""HKA26.2: Core ML export of the app segmentation model (``Yolo26m-sem-HackEye26.1-48-1280.pt``) for the iPhone (A14), parity with the Lab.

    SEG_PIP=coremltools learned/seg/run.sh export_seg_coreml.py [--weights /hackeye-models/Yolo26m-sem-HackEye26.1-48-1280.pt] [--out /out]
        [--sizes 1280x736 736x1280] [--precisions fp16 int8] [--frames 3]

Four packages (landscape 1280x736 and portrait 736x1280, each fp16 and int8), ``Seg-Yolo26m-sem-HackEye26.1-48-<W>x<H>-<fp16|int8>.mlpackage``, next to the
depth packages in ``models/`` (the repo convention). mlprogram, iOS 17 target, fp16 activations; int8 = weight-only linear symmetric, per output channel
(like ``learned/depth/export_student.py``).

What the Lab does with this model (``engine.infer.segmentation.model`` + Ultralytics' semantic predictor): the frame is letterboxed onto a black canvas of the
input size (cv2.INTER_AREA for phone frames), fed as RGB / 255, the head returns logits ``(1, 48, H/8, W/8)``, Ultralytics upsamples them 8x bilinear
(``align_corners=False``) and takes the argmax; the letterbox padding is then blanked (``grid.py``). The package does the part up to the logits:

* Input ``image``: RGB 0..255 ImageType, **scale 1, no bias**: the 1 / 255 is folded into the weights of the first conv (exact, zero padding included; BN
  is fused into that conv first), so no ``mul`` / ``sub`` on the image remains in the graph (a scale in the ImageType would be a ``mul``).
  The app letterboxes (black padding, INTER_AREA from the camera frame to the 1280x736 / 736x1280 canvas) exactly as the Lab.
* Output ``seg``: raw logits ``(1, 48, H/8, W/8)``, 48 = ``taxonomies/HackEye26.1-48.yaml`` order = the class ids of the safety mapping. The 8x bilinear
  upsample + argmax + padding blanking are done by the app (the same op order as Ultralytics; this keeps the output 64x smaller than a full-res logit map and
  the argmax off the ANE).

Checks (CPU/GPU, Linux; **Core ML cannot predict on Linux**, the on-device parity is on the Mac against ``ref-seg/*.npz``):
1. the folded fp32 PyTorch form vs Ultralytics' own ``predict`` (the Lab path) on the reference frames (class grid agreement, expected 100 %);
2. fp16 PyTorch (whole model in half) vs fp32 and INT8-weight round trip vs fp32: argmax agreement at full input resolution;
3. the Core ML spec (inputs, output, op histogram, flagged ops, rank > 4 tensors) and sizes, written to ``<out>/export_report_seg.json``.
``ref-seg/Seg-...-<W>x<H>.npz``: ``image`` (uint8 RGB letterboxed canvas, H x W x 3), ``logits`` (1, 48, H/8, W/8) fp32 of the fp32 network, ``class_grid``
(H x W uint8 = bilinear 8x + argmax, before padding blanking), ``valid`` (H x W bool, False on the letterbox padding), ``source`` (which recording / frame).
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(os.environ.get("HACKEYE_RND", "/rnd")) / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

PREFIX = "Seg-Yolo26m-sem-HackEye26.1-48"
FLAG_OPS = {"unfold", "gather", "gather_nd", "scatter", "non_maximum_suppression", "topk", "cumsum", "resize_nearest_neighbor_dynamic", "argmax", "reduce_argmax",
            "layer_norm", "gelu", "einsum", "scaled_dot_product_attention", "linear"}
ANE_FORBIDDEN_OPS = ("sub", "mul", "linear", "gather", "gather_nd")  # on the image path / anywhere in a conv + SiLU network these do not belong
RECORDINGS = ["Chest-right-iphone-0018", "Chest-right-iphone-0019", "Chest-left-iphone-0014"]  # reference frames (phone recordings, not the 0021 test)
LICENSE = "Ultralytics AGPL-3.0 (code + YOLO26 architecture); weights trained by us (Mapillary Vistas CC-BY-NC 4.0 + HackEye frames), non-commercial"


class Export(torch.nn.Module):
    """RGB 0..255 (what Core ML hands over) -> logits (1, nc, H/8, W/8)."""

    def __init__(self, net: torch.nn.Module) -> None:
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def load_net(weights: str):
    """(ultralytics YOLO, fused eval network with the 1/255 folded into the first conv, names)."""
    from ultralytics import YOLO

    y = YOLO(weights)
    net = copy.deepcopy(y.model).float().eval().fuse()
    first = None
    for m in net.modules():
        if isinstance(m, torch.nn.Conv2d):
            first = m
            break
    assert first is not None and first.in_channels == 3, "first conv is not the RGB stem"
    with torch.no_grad():
        first.weight.mul_(1.0 / 255.0)  # bias (the fused BN shift) is unchanged: exact
    for p in net.parameters():
        p.requires_grad_(False)
    return y, net, y.names


def static_attention(net: torch.nn.Module, w: int, h: int) -> int:
    """Rewrite every ultralytics ``Attention`` forward with literal (python int) shapes: tracing ``B, C, H, W = x.shape`` yields tensors, and coremltools
    fails on the ``int()`` of them. Same math (explicit q^T k softmax, no SDPA op: ANE-friendly matmul + softmax); the attention runs at stride 32."""
    from ultralytics.nn.modules.block import Attention

    n = 0
    for m in net.modules():
        if isinstance(m, Attention):
            hh, ww = h // 32, w // 32
            with torch.no_grad():  # fold the q scale (key_dim ** -0.5) into the q rows of the qkv conv (weight + bias): no ``mul`` in the graph
                conv = m.qkv.conv
                wt = conv.weight.view(m.num_heads, m.key_dim * 2 + m.head_dim, *conv.weight.shape[1:])
                wt[:, : m.key_dim].mul_(m.scale)
                bs = conv.bias.view(m.num_heads, m.key_dim * 2 + m.head_dim)
                bs[:, : m.key_dim].mul_(m.scale)

            def fwd(x: torch.Tensor, m: Attention = m, hh: int = hh, ww: int = ww) -> torch.Tensor:
                c = m.num_heads * m.head_dim
                qkv = m.qkv(x).view(1, m.num_heads, m.key_dim * 2 + m.head_dim, hh * ww)
                q, k, v = qkv.split([m.key_dim, m.key_dim, m.head_dim], dim=2)
                attn = (q.transpose(-2, -1) @ k).softmax(dim=-1)
                y = (v @ attn.transpose(-2, -1)).view(1, c, hh, ww) + m.pe(v.reshape(1, c, hh, ww))
                return m.proj(y)

            m.forward = fwd
            n += 1
    return n


def letterbox_frame(rgb: np.ndarray, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    """The Lab letterbox of a phone frame (INTER_AREA) + the valid (non padding) mask at input resolution."""
    from engine.infer.segmentation.letterbox import letterbox_with_meta

    canvas, meta = letterbox_with_meta(rgb, w, h, cv2.INTER_AREA)
    valid = np.zeros((h, w), bool)
    ox, oy = round(meta.pad_x), round(meta.pad_y)
    rw, rh = max(1, round(meta.src_w * meta.scale)), max(1, round(meta.src_h * meta.scale))
    valid[oy:oy + rh, ox:ox + rw] = True
    return canvas, valid


def read_frames(n: int) -> list[tuple[str, np.ndarray]]:
    """One mid-recording RGB frame from each of the first ``n`` reference recordings (landscape 4K phone frames)."""
    out = []
    for rec in RECORDINGS[:n]:
        cap = cv2.VideoCapture(f"/media/{rec}/{rec}.mov")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        idx = total // 2
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, bgr = cap.read()
        cap.release()
        assert ok, f"cannot read {rec}"
        out.append((f"{rec} frame {idx}/{total} ({bgr.shape[1]}x{bgr.shape[0]})", np.ascontiguousarray(bgr[..., ::-1])))
    return out


def class_grid(logits: torch.Tensor, w: int, h: int) -> np.ndarray:
    """Ultralytics' semantic postprocess: bilinear upsample to the input size, argmax (uint8)."""
    up = F.interpolate(logits.float(), (h, w), mode="bilinear", align_corners=False)
    return up[0].argmax(0).to(torch.uint8).cpu().numpy()


def int8_roundtrip(m: torch.nn.Module) -> int:
    """Per-output-channel symmetric INT8 quantise + dequantise of every conv / linear weight with >= 2048 elements (what linear_quantize_weights touches)."""
    n = 0
    with torch.no_grad():
        for mod in m.modules():
            if isinstance(mod, (torch.nn.Conv2d, torch.nn.ConvTranspose2d, torch.nn.Linear)) and mod.weight.numel() >= 2048:
                wt = mod.weight
                ax = 1 if isinstance(mod, torch.nn.ConvTranspose2d) else 0
                flat = wt.transpose(0, ax).reshape(wt.shape[ax], -1)
                scale = flat.abs().amax(dim=1).clamp(min=1e-12) / 127.0
                q = torch.clamp(torch.round(flat / scale[:, None]), -127, 127) * scale[:, None]
                wt.copy_(q.reshape(wt.transpose(0, ax).shape).transpose(0, ax))
                n += 1
    return n


def to_coreml(base: torch.nn.Module, w: int, h: int, int8: bool):
    import coremltools as ct

    net = copy.deepcopy(base).cpu()
    report_n = static_attention(net, w, h)
    assert report_n >= 1
    with torch.no_grad():  # the static-shape rewrite is the same function
        x = torch.rand(1, 3, h, w) * 255.0
        assert float((net(x) - base(x)).abs().max()) < 1e-3, "static attention differs"
    traced = torch.jit.trace(Export(net).eval(), torch.rand(1, 3, h, w) * 255.0, check_trace=False)
    ml = ct.convert(
        traced,
        inputs=[ct.ImageType(name="image", shape=(1, 3, h, w), scale=1.0, bias=[0.0, 0.0, 0.0], color_layout=ct.colorlayout.RGB)],
        outputs=[ct.TensorType(name="seg")],
        convert_to="mlprogram", compute_precision=ct.precision.FLOAT16, minimum_deployment_target=ct.target.iOS17,
    )
    if int8:
        cfg = ct.optimize.coreml.OptimizationConfig(global_config=ct.optimize.coreml.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8"))
        ml = ct.optimize.coreml.linear_quantize_weights(ml, config=cfg)
    return ml


def inspect_package(path: Path) -> dict:
    """Spec checks without running the model: inputs / outputs, op histogram, flagged ops, tensors of rank > 4, image-path ops."""
    import coremltools as ct

    ml = ct.models.MLModel(str(path), skip_model_load=True)
    spec = ml.get_spec()
    ins = {}
    for i in spec.description.input:
        t = i.type.imageType
        ins[i.name] = {"width": t.width, "height": t.height, "colorspace": t.ColorSpace.Name(t.colorSpace)}
    outs = [{"name": o.name, "shape": list(o.type.multiArrayType.shape), "dtype": o.type.multiArrayType.ArrayDataType.Name(o.type.multiArrayType.dataType)} for o in spec.description.output]
    hist: dict[str, int] = {}
    high_rank = 0
    first: list[str] = []
    for fn in spec.mlProgram.functions.values():
        for blk in fn.block_specializations.values():
            for op in blk.operations:
                hist[op.type] = hist.get(op.type, 0) + 1
                if op.type != "const" and len(first) < 6:
                    first.append(op.type)
                for o in op.outputs:
                    if o.type.HasField("tensorType") and o.type.tensorType.rank > 4:
                        high_rank += 1
    nbytes = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return {"inputs": ins, "outputs": outs, "ops": dict(sorted(hist.items(), key=lambda kv: -kv[1])), "n_ops": sum(hist.values()), "first_ops": first,
            "flagged_ops": {k: v for k, v in hist.items() if k in FLAG_OPS}, "forbidden_ops": {k: v for k, v in hist.items() if k in ANE_FORBIDDEN_OPS},
            "tensors_rank_gt4": high_rank, "size_mb": round(nbytes / 1e6, 2)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default="/hackeye-models/Yolo26m-sem-HackEye26.1-48-1280.pt")
    ap.add_argument("--out", default="/out")
    ap.add_argument("--sizes", nargs="*", default=["1280x736", "736x1280"], help="WxH, multiples of 32")
    ap.add_argument("--precisions", nargs="*", default=["fp16", "int8"])
    ap.add_argument("--frames", type=int, default=3)
    args = ap.parse_args()
    out = Path(args.out)
    (out / "ref-seg").mkdir(parents=True, exist_ok=True)
    rep_path = out / "export_report_seg.json"
    report = {"weights": args.weights, "license": LICENSE, "coremltools": __import__("coremltools").__version__, "torch": torch.__version__,
              "target": "iOS17 mlprogram, fp16 activations", "sizes": {}}
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    yolo, net, names = load_net(args.weights)
    report["classes"] = len(names)
    report["params_M"] = round(sum(p.numel() for p in net.parameters()) / 1e6, 3)
    frames = read_frames(args.frames)
    for sz in args.sizes:
        w, h = (int(v) for v in sz.split("x"))
        t0 = time.time()
        rep: dict = {"input_wh": [w, h], "logits_shape": [1, len(names), h // 8, w // 8], "frames": []}
        npz: dict[str, list] = {"image": [], "logits": [], "class_grid": [], "valid": [], "source": []}
        agg = {"fold_vs_ultralytics": [], "fp16_vs_fp32": [], "int8_vs_fp32": []}
        netd = net.to(dev)
        half = copy.deepcopy(net).half()
        q = copy.deepcopy(net)
        rep["int8_tensors"] = int8_roundtrip(q)
        for src, rgb in frames:
            if h > w:  # portrait spec: the phone recordings are landscape, rotate the frame 90 degrees clockwise (a portrait capture of the same scene)
                rgb = np.ascontiguousarray(np.rot90(rgb, k=-1))
                src += " rotated 90 cw"
            canvas, valid = letterbox_frame(rgb, w, h)
            x = torch.from_numpy(canvas).permute(2, 0, 1)[None].float().to(dev)  # 0..255
            with torch.no_grad():
                lg = netd(x)
                g32 = class_grid(lg, w, h)
                g16 = class_grid(half(x.half()).float(), w, h)
                g8 = class_grid(q.to(dev)(x), w, h)
                # the Lab path: Ultralytics predict on the BGR canvas
                ul = yolo.predict(source=np.ascontiguousarray(canvas[..., ::-1]), imgsz=(h, w), device=dev, verbose=False)[0].semantic_mask.data.cpu().numpy()
            agree = lambda a, b: float((a[valid] == b[valid]).mean())  # noqa: E731  (over the non padding pixels)
            fr = {"source": src, "fold_vs_ultralytics": agree(g32, ul), "fp16_vs_fp32": agree(g16, g32), "int8_vs_fp32": agree(g8, g32),
                  "logits_abs_max": float(lg.abs().max()), "classes_present": int(len(np.unique(g32[valid])))}
            for k in agg:
                agg[k].append(fr[k])
            rep["frames"].append(fr)
            print(f"[{sz}] {src}: {json.dumps({k: round(v, 5) if isinstance(v, float) else v for k, v in fr.items() if k != 'source'})}", flush=True)
            npz["image"].append(canvas)
            npz["logits"].append(lg.cpu().numpy())
            npz["class_grid"].append(g32)
            npz["valid"].append(valid)
            npz["source"].append(src)
        rep["parity_proxy_mean"] = {k: round(float(np.mean(v)), 5) for k, v in agg.items()}
        assert rep["parity_proxy_mean"]["fold_vs_ultralytics"] > 0.999, "the folded export form does not match the Lab path"
        net.cpu()
        ref_name = f"ref-seg/{PREFIX}-{w}x{h}.npz"
        np.savez_compressed(out / ref_name, image=np.stack(npz["image"]), logits=np.concatenate(npz["logits"]), class_grid=np.stack(npz["class_grid"]),
                            valid=np.stack(npz["valid"]), source=np.array(npz["source"]), names=np.array([names[i] for i in range(len(names))]))
        rep["ref"] = ref_name
        for prec in args.precisions:
            stem = f"{PREFIX}-{w}x{h}-{prec}"
            path = out / f"{stem}.mlpackage"
            ml = to_coreml(net, w, h, int8=prec == "int8")
            ml.short_description = f"HackEye 48-class semantic segmentation (YOLO26m), {w}x{h} ({prec}); RGB 0..255, output seg = logits (1, 48, H/8, W/8)"
            ml.license = LICENSE
            ml.save(str(path))
            ins = inspect_package(path)
            rep.setdefault("packages", {})[prec] = {"name": stem, **ins}
            print(f"[{sz}] {prec}: {ins['n_ops']} ops, {ins['size_mb']} MB, flagged {ins['flagged_ops']}, forbidden {ins['forbidden_ops']}, rank>4 {ins['tensors_rank_gt4']}, "
                  f"out {ins['outputs']}, ops {ins['ops']}", flush=True)
        report["sizes"][sz] = rep
        rep_path.write_text(json.dumps(report, indent=1, default=str))
        print(f"[{sz}] done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
