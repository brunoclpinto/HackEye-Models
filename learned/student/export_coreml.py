"""Export the perception student for the phone (v26.4.2): one Core ML package for both orientations, INT8 weights.

    learned/student/run.sh export_coreml.py --weights /student/runs/s1/weights.pt --out /student/export [--format auto|coreml|onnx|both]
        [--precision int8|fp16] [--int8-sim-out /student/runs/s1/weights-int8sim.pt]

User 2026-11-29: "go with INT8, one package for both orientations". The Core ML package has an enumerated input shape: landscape
1280x736 (default) and portrait 736x1280 (``--shapes``). Input ``image``: RGB, 0..255 (ImageType, scale 1/255). Outputs: ``seg``
logits ``(1, 48, H/8, W/8)`` (upsample 8x bilinear + argmax on the device) and ``depth`` ray range in metres ``(1, 1, H/4, W/4)``.
Weights are INT8 (linear symmetric, per output channel; activations fp16, mlprogram, iOS 16), like the app's other models.
ONNX (fp32, one file per shape) stays available for parity checks; ``auto`` writes ONNX only when Core ML conversion fails.
``--int8-sim-out`` writes a training-format checkpoint whose conv / linear weights went through the same per-channel INT8 round
trip, so ``evaluate.py`` can score what the phone runs (Core ML itself does not run on Linux).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(os.environ.get("HACKEYE_RND", "/rnd")) / "src"))

import torch  # noqa: E402

from engine.student import model  # noqa: E402


class Export(torch.nn.Module):
    """``(seg, depth)`` of a student for export (eval mode, plain tensors)."""

    def __init__(self, student: model.Student) -> None:
        super().__init__()
        self.student = student

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        seg, depth = self.student(x)
        return seg, depth


def to_coreml(net: Export, shapes: list[tuple[int, int]], path: Path, precision: str) -> None:
    """One mlprogram with an enumerated input shape (the first of ``shapes`` is the default); INT8 weights unless fp16."""
    import coremltools as ct

    w0, h0 = shapes[0]
    traced = torch.jit.trace(net, torch.rand(1, 3, h0, w0), check_trace=False)
    shape = ct.EnumeratedShapes(shapes=[(1, 3, h, w) for w, h in shapes], default=(1, 3, h0, w0))
    ml = ct.convert(
        traced,
        inputs=[ct.ImageType(name="image", shape=shape, scale=1 / 255.0, color_layout=ct.colorlayout.RGB)],
        outputs=[ct.TensorType(name="seg"), ct.TensorType(name="depth")],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.iOS16,
    )
    if precision == "int8":
        cfg = ct.optimize.coreml.OptimizationConfig(
            global_config=ct.optimize.coreml.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8")
        )
        ml = ct.optimize.coreml.linear_quantize_weights(ml, config=cfg)
    sizes = ", ".join(f"{w}x{h}" for w, h in shapes)
    ml.short_description = (
        f"HackEye perception student ({precision} weights; input {sizes}): 48-class seg logits (1/8) + ray range in metres (1/4)"
    )
    ml.save(str(path))


def int8_roundtrip(student: model.Student) -> int:
    """Per-output-channel symmetric INT8 quantise + dequantise of every conv / linear weight in place; the count changed."""
    n = 0
    with torch.no_grad():
        for mod in student.modules():
            if isinstance(mod, torch.nn.Conv2d | torch.nn.Linear | torch.nn.ConvTranspose2d):
                wt = mod.weight
                flat = wt.reshape(wt.shape[0], -1)
                scale = flat.abs().amax(dim=1).clamp(min=1e-12) / 127.0
                q = torch.clamp(torch.round(flat / scale[:, None]), -127, 127)
                wt.copy_((q * scale[:, None]).reshape(wt.shape))
                n += 1
    return n


def to_onnx(net: Export, w: int, h: int, path: Path) -> None:
    ex = torch.rand(1, 3, h, w)
    torch.onnx.export(net, ex, str(path), input_names=["image"], output_names=["seg", "depth"], opset_version=17, dynamo=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--teacher", default="/hackeye-models/Yolo26m-sem-HackEye26.1-48-1280.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="Student-HackEye26.4.2-48-736",
                    help="file stem; the released one is Student-HackEye26.4.2-48-736. A retrained release takes the HackEye version it ships in: rename to Student-HackEye<version>-48-736 when releasing")
    ap.add_argument("--format", default="auto", choices=("auto", "coreml", "onnx", "both", "none"))
    ap.add_argument("--shapes", nargs="*", default=["1280x736", "736x1280"])
    ap.add_argument("--precision", default="int8", choices=("int8", "fp16"))
    ap.add_argument("--int8-sim-out", default=None, help="also write an INT8 round-trip checkpoint for evaluate.py")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    student = model.load_student(args.weights, model.load_base(args.teacher)).eval()
    net = Export(student).eval()
    written: list[str] = []
    shapes = [(int(a), int(b)) for a, b in (sh.split("x") for sh in args.shapes)]
    done_coreml = False
    if args.format in ("auto", "coreml", "both"):  # "none": only the --int8-sim-out checkpoint
        path = out / f"{args.name}-{args.precision}.mlpackage"
        try:
            to_coreml(net, shapes, path, args.precision)
            written.append(str(path))
            done_coreml = True
        except Exception as exc:  # noqa: BLE001  # coremltools raises many kinds
            print(f"Core ML conversion failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            if args.format == "coreml":
                raise
    if args.format in ("onnx", "both") or (args.format == "auto" and not done_coreml):
        for w, h in shapes:
            path = out / f"{args.name}-{w}x{h}.onnx"
            to_onnx(net, w, h, path)
            written.append(str(path))
    if args.int8_sim_out:
        ck = torch.load(args.weights, map_location="cpu", weights_only=False)
        sim = model.load_student(args.weights, model.load_base(args.teacher)).eval()
        n = int8_roundtrip(sim)
        torch.save({**{k: v for k, v in ck.items() if k != "opt"}, "state": sim.state_dict(), "int8Sim": n}, args.int8_sim_out)
        written.append(f"{args.int8_sim_out} ({n} weights INT8 round-tripped)")
    print("written:", *written, sep="\n  ")


if __name__ == "__main__":
    main()
