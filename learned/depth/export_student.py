"""HKM26.1 D4 prep: export the depth student candidates (``student.py``) as Core ML mlprograms for the A14 timing run.

    DEPTH_GPU=0 DEPTH_PIP=coremltools learned/depth/run.sh export_student.py [--cands zip10 da3s ...] [--out /depth/a14]

Per candidate and input size, two packages: ``fp16`` (fp16 weights + activations) and ``int8`` (INT8 weights, per-channel symmetric,
fp16 activations; for the ViT only the convolutions are quantised: the attention / MLP linears stay fp16, plan D4 "attention kept fp16").
The CNN candidates carry enumerated landscape + portrait shapes in one package; the ViT is one fixed shape per package (position
embedding and RoPE are constants), portrait = the transposed size = the same token count, so landscape timing is the portrait timing.

Inputs: ``image`` RGB 0..255 (ImageType, scale 1/255; ImageNet normalisation is inside), ``cond`` (1, 4) float = ``student.cond_features``
(zeros = unconditioned). Output ``depth`` = canonical depth (metres * 300 / f), (1, 1, h, w) with h, w = input / out_stride.
Weights: the timing packages carry the *untrained* candidates (random weights; DA3-SMALL initialisation for ``da3s``, ImageNet for
``fastvit``): latency does not depend on the weights, the parity with PyTorch (below) does not either.

HKM26.1.5 (``--trained``): the same packages with *trained* weights (``--ckpt-template``), named ``Depth-HKM26.1.5-<cand>-<W>x<H>-<prec>`` and
**ANE-clean**: (1) the ImageNet normalisation is split: the ImageType has scale 1 and the per-channel bias -255 * mean_c (one ``add``), the
factor 1 / (255 std_c) is folded into the input-channel weights of the first conv (exact, zero padding included), so no ``sub`` / ``mul`` on the
image remains in the graph (a scale in the ImageType would be a ``mul``); (2) the conditioning path is 1x1 convs on (1, C, 1, 1) tensors, no ``linear``; ``cond`` stays a (1, 4)
float32 input (name, shape and type unchanged for the Swift bench: it is reshaped inside). ``ref/*.npz`` holds a real 0019 frame.

Checks written to ``<out>/export_report.json`` (all on CPU; **Core ML cannot predict on Linux**, the on-device parity is in the Mac prompt):
reparameterised vs training-form PyTorch, fp16-simulated PyTorch vs fp32, INT8 round trip vs fp32, the Core ML spec (inputs, enumerated
shapes, output names, op histogram, flagged ops), and ``ref/<stem>.npz`` (a uint8 image, both cond vectors, the fp32 outputs) for the Mac.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

import student as S

PREFIX = "DepthCand-HKM26.1.4"
TRAINED_PREFIX = "Depth-HKM26.1.5"  # trained, ANE-clean packages: Depth-HKM26.1.5-<cand>-<W>x<H>-<prec>.mlpackage
ANE_FORBIDDEN_OPS = ("sub", "linear")  # may not appear in the ANE-clean graph; ``mul`` only as the 3 FiLM scalings, ``cast`` only the fp32 -> fp16 of the ``cond`` input
FLAG_OPS = {"unfold", "gather", "gather_nd", "scatter", "non_maximum_suppression", "topk", "cumsum", "resize_nearest_neighbor_dynamic"}
LICENSES = {
    "zip": "code MIT (ZipDepth); published weights NOT used (non-commercial DA2-L pseudo-labels); random init, trained by us",
    "fastvit": "Apple Sample Code License (code + ImageNet weights), personal non-exclusive, notices retained; trained by us from the ImageNet start",
    "da3s": "Apache-2.0 (DA3-SMALL weights + code)",
}


class Export(torch.nn.Module):
    """(image 0..1, cond) -> canonical depth, the form of the Core ML package."""

    def __init__(self, m: S.Base) -> None:
        super().__init__()
        self.m = m

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        return torch.exp(self.m(x, cond))  # ANE-clean form: ``x`` is already scale * pix + bias (the ImageType)


def _randomise(m: torch.nn.Module, seed: int = 0) -> None:
    """Non-trivial BN statistics and FiLM weights, so reparameterisation / conditioning checks mean something."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for mod in m.modules():
            if isinstance(mod, torch.nn.BatchNorm2d):
                mod.running_mean.copy_(torch.randn(mod.running_mean.shape, generator=g) * 0.1)
                mod.running_var.copy_(torch.rand(mod.running_var.shape, generator=g) * 0.5 + 0.75)
                mod.weight.copy_(torch.rand(mod.weight.shape, generator=g) * 0.4 + 0.8)
                mod.bias.copy_(torch.randn(mod.bias.shape, generator=g) * 0.05)
            elif isinstance(mod, S.FiLM):
                mod.proj.weight.copy_(torch.randn(mod.proj.weight.shape, generator=g) * 0.02)


def _final_conv(m: S.Base) -> torch.nn.Conv2d:
    return {"zipdepth": lambda: m.head, "fastvit": lambda: m.head[1], "da3s": lambda: m.head.scratch.output_conv2[2]}[m.name]()


def _calibrate(m: S.Base, w: int, h: int) -> None:
    """Random weights give absurd log depths (exp -> 0 / inf), which would make every parity check 0 = 0: scale the final conv so
    the output is ln(depth) ~ N(1, 0.3)."""
    conv = _final_conv(m)
    with torch.no_grad():
        conv.bias.zero_()
        y = m(torch.rand(1, 3, h, w, generator=torch.Generator().manual_seed(3)), None)
        conv.weight.mul_(0.3 / y.std().clamp(min=1e-6))
        conv.weight.mul_(1.0)
        y = m(torch.rand(1, 3, h, w, generator=torch.Generator().manual_seed(3)), None)
        conv.bias.fill_(1.0 - float(y.mean()))


def make(cid: str, w: int, h: int, seed: int = 0) -> S.Base:
    torch.manual_seed(seed)
    kw = {"pretrained": True} if cid == "fastvit" else {}
    m = S.build(cid, w, h, **kw)
    if cid == "da3s":
        info = S.load_da3_small(m)
        miss = [k for k in info["missing"] if not k.startswith(("head.trunk", "head.film"))]
        assert not miss, f"DA3-SMALL did not fill {miss}"
    _randomise(m, seed)
    m.eval()
    _calibrate(m, w, h)
    return m


def load_trained(cid: str, w: int, h: int, ckpt: str) -> S.Base:
    """The trained student of a checkpoint (``train_student.save`` blob; the EMA weights for HKM26.1.5), eval mode."""
    blob = torch.load(ckpt, map_location="cpu", weights_only=False)
    assert blob["cand"] == cid, f"{ckpt} holds {blob['cand']}, not {cid}"
    m = S.build(cid, w, h, **({"pretrained": False} if cid == "fastvit" else {}), use_cond=blob.get("use_cond", True))
    m.load_state_dict(blob["model"])
    return m.eval()


def ane_form(m: S.Base) -> S.Base:
    """Reparameterised, input normalisation folded into the first conv, conditioning as 1x1 convs (FastViT only)."""
    f = copy.deepcopy(m).fuse_for_export()
    assert isinstance(f, S.FastViTFPN), "the ANE-clean form is written for the FastViT student"
    return f.fold_input_norm().cond_to_conv().eval()


def ane_input(f: S.FastViTFPN, x01: torch.Tensor) -> torch.Tensor:
    """What Core ML hands to the network for the pixels ``x01`` (0..1): scale * pix + bias per channel."""
    scale, bias = f.input_norm()
    return x01 * 255.0 * scale + torch.tensor(bias).view(1, 3, 1, 1)


def torch_checks_trained(m: S.Base, f: S.Base, w: int, h: int, x01: torch.Tensor) -> dict:
    """Parity of the ANE-clean form with the training form on one real frame (cond zeros and a real vector) + fp16 and INT8 simulations."""
    rel = lambda a, b: ((a - b).abs() / b.abs().clamp(min=1e-6))  # noqa: E731
    out: dict = {}
    y = ane_input(f, x01)
    with torch.no_grad():
        for name, cond in (("cond0", torch.zeros(1, S.COND_DIM)), ("cond1", S.cond_features(1.35, 12.0)[None])):
            ref = torch.exp(m(x01, cond))
            got = torch.exp(f(y, cond))
            r = rel(got, ref)
            out[f"ane_vs_train_{name}"] = {"rel_max": float(r.max()), "rel_median": float(r.median())}
        out["cond_effect_rel_median"] = float(rel(torch.exp(m(x01, torch.zeros(1, S.COND_DIM))), torch.exp(m(x01, S.cond_features(1.35, 12.0)[None]))).median())
        c = S.cond_features(1.35, 12.0)[None]
        ref = torch.exp(f(y, c))
        try:
            hm = copy.deepcopy(f).half()
            fh = torch.exp(hm(y.half(), c.half())).float()
            out["fp16_vs_fp32_rel_median"] = float(rel(fh, ref).median())
            out["fp16_finite"] = bool(torch.isfinite(fh).all())
        except Exception as exc:  # noqa: BLE001
            out["fp16_vs_fp32_rel_median"] = f"skipped: {type(exc).__name__}: {exc}"
        q = copy.deepcopy(f)
        out["int8_tensors"] = int8_roundtrip(q, conv_only=False)
        out["int8_vs_fp32_rel_median"] = float(rel(torch.exp(q(y, c)), ref).median())
    return out


def int8_roundtrip(m: torch.nn.Module, conv_only: bool) -> int:
    """Per-output-channel symmetric INT8 quantise + dequantise of the conv (and linear) weights in place; the count."""
    n = 0
    kinds = (torch.nn.Conv2d, torch.nn.ConvTranspose2d) if conv_only else (torch.nn.Conv2d, torch.nn.ConvTranspose2d, torch.nn.Linear)
    with torch.no_grad():
        for mod in m.modules():
            if isinstance(mod, kinds) and mod.weight.numel() >= 2048:
                wt = mod.weight
                ax = 1 if isinstance(mod, torch.nn.ConvTranspose2d) else 0
                flat = wt.transpose(0, ax).reshape(wt.shape[ax], -1)
                scale = flat.abs().amax(dim=1).clamp(min=1e-12) / 127.0
                q = torch.clamp(torch.round(flat / scale[:, None]), -127, 127) * scale[:, None]
                wt.copy_(q.reshape(wt.transpose(0, ax).shape).transpose(0, ax))
                n += 1
    return n


def torch_checks(cid: str, m_train: S.Base, shapes: list[tuple[int, int]]) -> dict:
    """Parity numbers on CPU for the first shape: fused vs training form, fp16 sim, INT8 sim (relative error of canonical depth)."""
    w, h = shapes[0]
    g = torch.Generator().manual_seed(1)
    x = torch.rand(1, 3, h, w, generator=g)
    cond = S.cond_features(1.6, 12.0)[None]
    rel = lambda a, b: float(((a - b).abs() / b.abs().clamp(min=1e-6)).median())  # noqa: E731
    out: dict = {}
    with torch.no_grad():
        ref = torch.exp(m_train(x, cond))
        z = torch.exp(m_train(x, None))
        out["cond_effect_rel_median"] = rel(ref, z)
        fused = copy.deepcopy(m_train).fuse_for_export()
        f = torch.exp(fused(x, cond))
        out["fused_vs_train_max_abs"] = float((f - ref).abs().max())
        out["fused_vs_train_rel_median"] = rel(f, ref)
        try:
            hm = copy.deepcopy(fused).half()
            fh = torch.exp(hm(x.half(), cond.half())).float()
            out["fp16_vs_fp32_rel_median"] = rel(fh, f)
            out["fp16_finite"] = bool(torch.isfinite(fh).all())
        except Exception as exc:  # noqa: BLE001
            out["fp16_vs_fp32_rel_median"] = f"skipped: {type(exc).__name__}: {exc}"
        q = copy.deepcopy(fused)
        out["int8_tensors"] = int8_roundtrip(q, conv_only=(cid == "da3s"))
        out["int8_vs_fp32_rel_median"] = rel(torch.exp(q(x, cond)), f)
    return out


def to_coreml(net: Export, shapes: list[tuple[int, int]], int8: bool, conv_only: bool, norm: tuple[float, list[float]] | None = None):
    """``norm`` = (scale, bias per channel) of the ANE-clean form (the network takes scale * pix + bias); None = scale 1/255, no bias."""
    import coremltools as ct

    w0, h0 = shapes[0]
    ex = (torch.rand(1, 3, h0, w0), torch.zeros(1, S.COND_DIM))
    traced = torch.jit.trace(net, ex, check_trace=False)
    shp = ct.EnumeratedShapes(shapes=[(1, 3, h, w) for w, h in shapes], default=(1, 3, h0, w0)) if len(shapes) > 1 else (1, 3, h0, w0)
    ml = ct.convert(
        traced,
        inputs=[ct.ImageType(name="image", shape=shp, scale=norm[0] if norm else 1 / 255.0, bias=norm[1] if norm else [0.0, 0.0, 0.0], color_layout=ct.colorlayout.RGB),
                ct.TensorType(name="cond", shape=(1, S.COND_DIM))],
        outputs=[ct.TensorType(name="depth")],
        convert_to="mlprogram", compute_precision=ct.precision.FLOAT16, minimum_deployment_target=ct.target.iOS16,
    )
    if int8:
        cfg = ct.optimize.coreml.OptimizationConfig(
            global_config=ct.optimize.coreml.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8"),
            op_type_configs={"linear": None} if conv_only else None)
        ml = ct.optimize.coreml.linear_quantize_weights(ml, config=cfg)
    return ml


def inspect_package(path: Path) -> dict:
    """Spec checks without running the model (Linux): input / output descriptions, enumerated shapes, op histogram, flagged ops."""
    import coremltools as ct

    ml = ct.models.MLModel(str(path), skip_model_load=True)
    spec = ml.get_spec()
    ins = {}
    for i in spec.description.input:
        if i.type.WhichOneof("Type") == "imageType":
            t = i.type.imageType
            enum = [(s.height, s.width) for s in t.enumeratedSizes.sizes] if t.HasField("enumeratedSizes") else []
            ins[i.name] = {"image": True, "default_hw": (t.height, t.width), "enumerated_hw": enum}
        else:
            ins[i.name] = {"shape": list(i.type.multiArrayType.shape)}
    outs = [o.name for o in spec.description.output]
    hist: dict[str, int] = {}
    head: list[str] = []
    for fn in spec.mlProgram.functions.values():
        for blk in fn.block_specializations.values():
            for op in blk.operations:
                hist[op.type] = hist.get(op.type, 0) + 1
                if op.type != "const" and len(head) < 8:
                    head.append(op.type)
    nbytes = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return {"inputs": ins, "outputs": outs, "ops": dict(sorted(hist.items(), key=lambda kv: -kv[1])),
            "flagged_ops": {k: v for k, v in hist.items() if k in FLAG_OPS}, "n_ops": sum(hist.values()), "first_ops": head, "size_mb": round(nbytes / 1e6, 2)}


def real_frame(w: int, h: int) -> np.ndarray:
    """A 0019 frame (validation recording, never the test set) at w x h, uint8 RGB: the reference image of the trained packages."""
    import cv2

    import teacher_geom as tg

    d = Path("/depth/Chest-right-iphone-0019/rgb")
    f = sorted(d.glob("*.jpg"))[len(list(d.glob("*.jpg"))) // 3]
    bgr = cv2.imread(str(f))
    return tg.da3_resize(np.ascontiguousarray(bgr[..., ::-1]), (w, h))


def export_trained(args: argparse.Namespace) -> None:
    """HKM26.1.5: the trained FastViT students as ANE-clean packages (see the module docstring)."""
    out = Path(args.out)
    (out / "ref").mkdir(parents=True, exist_ok=True)
    man_path, rep_path = out / "manifest.json", out / "export_report.json"
    manifest = json.loads(man_path.read_text()) if man_path.exists() else {}
    report = json.loads(rep_path.read_text()) if rep_path.exists() else {}
    prefix = args.prefix
    spec = S.CANDIDATES["fastvit"]
    for sz in args.sizes:
        w, h = (int(v) for v in sz.split("x"))
        shapes = [(w, h), (h, w)]
        tag = f"fastvit-{w}x{h}"
        t0 = time.time()
        m = load_trained("fastvit", w, h, args.ckpt_template.format(w=w, h=h))
        f = ane_form(m)
        img = real_frame(w, h)
        x01 = torch.from_numpy(img).permute(2, 0, 1)[None].float() / 255.0
        rep = {"cand": "fastvit", "label": spec["label"], "ckpt": args.ckpt_template.format(w=w, h=h), "params_M": round(S.count_params(f), 3),
               "gmacs": round(S.count_macs(f, w, h), 3), "shapes": shapes, "out_stride": m.out_stride, "input_norm": {"scale": f.input_norm()[0], "bias": f.input_norm()[1]},
               **torch_checks_trained(m, f, w, h, x01)}
        print(f"[{tag}] params {rep['params_M']:.2f}M GMACs {rep['gmacs']:.2f}; ANE vs train {json.dumps(rep['ane_vs_train_cond0'])} {json.dumps(rep['ane_vs_train_cond1'])}; "
              f"fp16 {rep['fp16_vs_fp32_rel_median']} int8 {rep['int8_vs_fp32_rel_median']}", flush=True)
        assert rep["ane_vs_train_cond0"]["rel_max"] < 1e-3 and rep["ane_vs_train_cond1"]["rel_max"] < 1e-3, "ANE-clean form does not match the training form"
        c1 = S.cond_features(1.35, 12.0)[None]
        with torch.no_grad():
            d0 = torch.exp(f(ane_input(f, x01), torch.zeros(1, S.COND_DIM))).numpy()
            d1 = torch.exp(f(ane_input(f, x01), c1)).numpy()
        ref_name = f"ref/{prefix}-{tag}.npz"
        np.savez_compressed(out / ref_name, image=img, cond0=np.zeros((1, S.COND_DIM), np.float32), cond1=c1.numpy(), depth0=d0, depth1=d1)
        rep["ref"] = ref_name
        for prec in args.precisions or ["fp16", "int8"]:
            stem = f"{prefix}-{tag}-{prec}"
            path = out / f"{stem}.mlpackage"
            ml = to_coreml(Export(f).eval(), shapes, int8=prec.startswith("int8"), conv_only=False, norm=f.input_norm())
            ml.short_description = f"{spec['label']} depth, {prefix.split('-')[1]} trained, {w}x{h} ({prec}); output canonical depth ln-free (exp applied)"
            ml.save(str(path))
            ins = inspect_package(path)
            bad = {k: v for k, v in ins["ops"].items() if k in ANE_FORBIDDEN_OPS}
            if ins["ops"].get("mul", 0) != 3:
                bad["mul"] = ins["ops"].get("mul", 0)
            if ins["ops"].get("cast", 0) > 1:
                bad["cast"] = ins["ops"]["cast"]
            ok = ins["outputs"] == ["depth"] and not ins["flagged_ops"] and not bad
            manifest[stem] = {"package": f"{stem}.mlpackage", "cand": "fastvit", "label": spec["label"], "precision": prec,
                              "shapes": [list(s) for s in shapes], "out_wh": [[int(round(s[0] / m.out_stride)), int(round(s[1] / m.out_stride))] for s in shapes],
                              "params_M": rep["params_M"], "gmacs": rep["gmacs"], "size_mb": ins["size_mb"], "ref": ref_name, "license": LICENSES["fastvit"]}
            rep.setdefault("packages", {})[prec] = {"name": stem, **ins, "ane_bad_ops": bad, "spec_ok": ok}
            print(f"[{tag}] {prec}: {ins['n_ops']} ops, {ins['size_mb']} MB, ops {ins['ops']}, bad {bad}, inputs {ins['inputs']}", flush=True)
        report[tag] = rep
        man_path.write_text(json.dumps(manifest, indent=1))
        rep_path.write_text(json.dumps(report, indent=1, default=str))
        print(f"[{tag}] done in {time.time() - t0:.0f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cands", nargs="*", default=list(S.CANDIDATES))
    ap.add_argument("--out", default="/depth/a14")
    ap.add_argument("--sizes", nargs="*", default=None, help="override the sizes, WxH (CNNs: multiples of 32; ViT: 14)")
    ap.add_argument("--precisions", nargs="*", default=None, help="fp16 int8 [int8all]; default fp16 + int8 (+ int8all for the ViT: every linear incl. attention INT8, timing only)")
    ap.add_argument("--trained", action="store_true", help="HKM26.1.5: trained FastViT students (--sizes, --ckpt-template), ANE-clean, Depth-HKM26.1.5-* names")
    ap.add_argument("--ckpt-template", default="/depth/student/Depth-HKM26.1.5-fastvit-{w}x{h}.pt", help="--trained: checkpoint path per size ({w}, {h})")
    ap.add_argument("--prefix", default=TRAINED_PREFIX, help="--trained: package name prefix (HKM26.1.6 release: Depth-HKM26.1.6)")
    ap.add_argument("--check-only", action="store_true", help="only the PyTorch checks, no Core ML conversion")
    args = ap.parse_args()
    if args.trained:
        return export_trained(args)
    out = Path(args.out)
    (out / "ref").mkdir(parents=True, exist_ok=True)
    man_path, rep_path = out / "manifest.json", out / "export_report.json"
    manifest = json.loads(man_path.read_text()) if man_path.exists() else {}
    report = json.loads(rep_path.read_text()) if rep_path.exists() else {}
    for cid in args.cands:
        spec = S.CANDIDATES[cid]
        sizes = [tuple(int(v) for v in s.split("x")) for s in args.sizes] if args.sizes else spec["sizes"]
        for (w, h) in sizes:
            shapes = [(w, h), (h, w)] if spec["both"] else [(w, h)]
            t0 = time.time()
            m = make(cid, w, h)
            tag = f"{cid}-{w}x{h}"
            fused = copy.deepcopy(m).fuse_for_export()
            params_train, params_inf = S.count_params(m), S.count_params(fused)
            gmacs = S.count_macs(fused, w, h)
            rep = {"cand": cid, "label": spec["label"], "params_M_train_form": round(params_train, 3), "params_M": round(params_inf, 3),
                   "gmacs": round(gmacs, 3), "shapes": shapes, "out_stride": m.out_stride, **torch_checks(cid, m, shapes)}
            print(f"[{tag}] params {params_inf:.2f}M ({params_train:.2f}M train form) GMACs {gmacs:.2f}; checks {json.dumps({k: v for k, v in rep.items() if k.endswith(('max_abs', 'median', 'finite'))})}", flush=True)
            # reference for the Mac: image uint8 at the first shape, cond zeros + a real one, fp32 outputs of the reparameterised model
            rng = np.random.default_rng(7)
            img = (np.clip(np.linspace(0, 255, w)[None, :, None] * 0.5 + rng.normal(0, 25, (h, w, 3)) + 60, 0, 255)).astype(np.uint8)
            xi = torch.from_numpy(img).permute(2, 0, 1)[None].float() / 255.0
            c1 = S.cond_features(1.6, 12.0)[None]
            with torch.no_grad():
                d0 = torch.exp(fused(xi, torch.zeros(1, S.COND_DIM))).numpy()
                d1 = torch.exp(fused(xi, c1)).numpy()
            np.savez_compressed(out / "ref" / f"{PREFIX}-{tag}.npz", image=img, cond0=np.zeros((1, S.COND_DIM), np.float32),
                                cond1=c1.numpy(), depth0=d0, depth1=d1)
            rep["ref"] = f"ref/{PREFIX}-{tag}.npz"
            if not args.check_only:
                for prec in (args.precisions or (["fp16", "int8", "int8all"] if cid == "da3s" else ["fp16", "int8"])):
                    stem = f"{PREFIX}-{tag}-{prec}"
                    path = out / f"{stem}.mlpackage"
                    ml = to_coreml(Export(fused).eval(), shapes, int8=prec.startswith("int8"), conv_only=(cid == "da3s" and prec == "int8"))
                    ml.short_description = f"{spec['label']} depth candidate {w}x{h} ({prec}); untrained timing package; output canonical depth"
                    ml.save(str(path))
                    ins = inspect_package(path)
                    ok = ins["outputs"] == ["depth"] and not ins["flagged_ops"]
                    manifest[stem] = {"package": f"{stem}.mlpackage", "cand": cid, "label": spec["label"], "precision": prec,
                                      "shapes": [list(s) for s in shapes], "out_wh": [[int(round(s[0] / m.out_stride)), int(round(s[1] / m.out_stride))] for s in shapes],
                                      "params_M": rep["params_M"], "gmacs": rep["gmacs"], "size_mb": ins["size_mb"], "ref": rep["ref"],
                                      "license": LICENSES["zip" if cid.startswith("zip") else cid]}
                    rep.setdefault("packages", {})[prec] = {"name": stem, **ins, "spec_ok": ok}
                    print(f"[{tag}] {prec}: {ins['n_ops']} ops, {ins['size_mb']} MB, outputs {ins['outputs']}, flagged {ins['flagged_ops']}, enumerated {ins['inputs'].get('image', {}).get('enumerated_hw')}", flush=True)
            report[tag] = rep
            man_path.write_text(json.dumps(manifest, indent=1))
            rep_path.write_text(json.dumps(report, indent=1, default=str))
            print(f"[{tag}] done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
