"""``learned/student`` end to end on CPU with a fixture library: build_dataset (fake reader / teacher), the dataset, 2
train steps (v26.4.2). The GPU run of the same tools is the plan's smoke, not a test."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
import pytest
import torch
import yaml  # type: ignore[import-untyped]
from PIL import Image

from engine.reference import rect_geometry
from engine.student import data, labels, model

if TYPE_CHECKING:
    from types import ModuleType

TOOLS = Path(__file__).resolve().parents[1]
SRC_W, SRC_H, HFOV = 640, 360, 118.0
IN_W, IN_H = 320, 192
NAMES = {0: "flat road", 1: "person", 2: "nature sky", 3: "building", 4: "void unlabeled"}
N_KF = 4


def _tool(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"_student_tool_{name}", TOOLS / f"{name}.py")
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class _Reader:
    def __init__(self, rec: dict[str, Any]) -> None:
        self.rec = rec
        self.times: list[float] = []

    def read(self, t: float) -> tuple[float, Any] | None:
        self.times.append(t)
        y, x = np.mgrid[0:SRC_H, 0:SRC_W]
        bgr = np.stack([x * 255 // SRC_W, y * 255 // SRC_H, (x + y) % 256], -1).astype(np.uint8)
        return t, bgr

    def close(self) -> None:
        return None


def _teacher(bgrs: list[Any]) -> list[Any]:
    out = []
    for _ in bgrs:
        m = np.zeros((IN_H, IN_W), np.uint8)
        m[60:100, 100:160] = 1  # a person: its cells must lose their reference range
        m[:20] = 2  # sky
        out.append(m)
    return out


def _library(root: Path, recs: tuple[str, ...]) -> Path:
    lib = root / "reference"
    geom = rect_geometry(SRC_W, SRC_H, HFOV, None, IN_W, IN_H, 100.0, 1.0).scaled(0.5)
    for rec in recs:
        d = lib / rec / "reference"
        d.mkdir(parents=True)
        v, u = np.mgrid[0 : geom.out_h, 0 : geom.out_w]
        rng = (
            np.broadcast_to((3.0 + 0.05 * u + 0.01 * v)[None], (N_KF, geom.out_h, geom.out_w)).astype(np.float16).copy()
        )
        rng[:, :3, :3] = np.nan
        np.savez_compressed(d / "depth.npz", t=np.arange(N_KF) * 0.5, range=rng)
        (d / "reference.json").write_text(
            json.dumps(
                {
                    "status": "done",
                    "settings": {
                        "srcW": SRC_W,
                        "srcH": SRC_H,
                        "hfovDeg": HFOV,
                        "work": geom.as_dict() | {"longFovDeg": geom.long_fov_deg},
                    },
                    "metrics": {},
                }
            )
        )
    return lib


def _gt_dataset(root: Path) -> tuple[Path, Path]:
    ds = root / "gt124"
    for sub in ("images/train", "images/val", "masks/train", "masks/val"):
        (ds / sub).mkdir(parents=True)
    classes = [
        {"id": 0, "name": "flat road", "raw_name": "flat--road"},
        {"id": 1, "name": "flat sidewalk", "raw_name": "flat--sidewalk"},
        {"id": 2, "name": "human person", "raw_name": "human--person"},
        {"id": 3, "name": "void unlabeled", "raw_name": "void--unlabeled"},
    ]
    (ds / "taxonomy.json").write_text(json.dumps({"name": "t", "source": "x", "classes": classes}))
    (ds / "gt.yaml").write_text(
        yaml.safe_dump({"names": {c["id"]: c["name"] for c in classes}, "label_mapping": {3: "ignore_label"}})
    )
    rows = ["stem,split,clip,k,t_sec"]
    for split, clip in (("train", "Rec-train"), ("val", "Chest-center-0004"), ("train", "Head-center-0001")):
        stem = f"{clip}_{split}"
        rows.append(f"{stem},{split},{clip},0,0.0")
        cv2.imwrite(str(ds / "images" / split / f"{stem}.jpg"), np.full((360, 640, 3), 90, np.uint8))
        m = np.zeros((360, 640), np.uint8)
        m[:, 320:] = 2
        m[:50] = 3
        Image.fromarray(m, mode="L").save(ds / "masks" / split / f"{stem}.png")
    (ds / "frames.csv").write_text("\n".join(rows) + "\n")
    tax = root / "tax.yaml"
    tax.write_text(yaml.safe_dump({"pavement": ["flat--*"]}))
    return ds, tax


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    root = tmp_path_factory.mktemp("student")
    lib = _library(root, ("Rec-train", "Chest-center-0004"))
    gt, tax = _gt_dataset(root)
    out = root / "ds"
    tool = _tool("build_dataset")
    args = tool.parser().parse_args(
        [
            "--out",
            str(out),
            "--reference",
            str(lib),
            "--gt-dataset",
            str(gt),
            "--taxonomy",
            str(tax),
            "--in-w",
            str(IN_W),
            "--in-h",
            str(IN_H),
            "--device",
            "cpu",
            "--max-frames",
            "3",
        ]
    )
    names48 = {0: "flat road", 1: "person", 2: "nature sky", 3: "building"}
    # the merge of the fixture dataset gives pavement / person-ish classes; build_gt compares with the names given
    names_gt = {0: "pavement", 1: "human person", 2: "void unlabeled"}
    scan = [{"id": r, "width": SRC_W, "height": SRC_H} for r in ("Rec-train", "Chest-center-0004")]
    # two-step: the reference part with the model's names, then the curated part with the merged names
    args.no_gt = True
    meta = tool.build(args, teacher=_teacher, reader_factory=_Reader, names48=names48, scan=scan)
    items = tool.build_gt(gt, tax, out, names_gt, IN_W, IN_H, None, None, tool.TEST_RECS)
    index = [json.loads(ln) for ln in (out / "index.jsonl").read_text().splitlines()]
    (out / "index.jsonl").write_text("".join(json.dumps(i) + "\n" for i in [*index, *items]))
    return out, meta


def test_build_dataset_items_and_meta(built: tuple[Path, dict[str, Any]]) -> None:
    out, meta = built
    _, items = data.read_index(out)
    ref = [i for i in items if i["kind"] == "ref"]
    gt = [i for i in items if i["kind"] == "gt"]
    assert len(ref) == 6  # 2 recordings x 3 evenly spread keyframes of 4
    assert {i["split"] for i in ref if i["rec"] == "Chest-center-0004"} == {"test"}
    assert {i["split"] for i in ref if i["rec"] == "Rec-train"} == {"train"}
    assert sorted(i["split"] for i in gt) == [
        "test",
        "train",
    ]  # the Head-center-0001 frame is a test recording: skipped
    assert meta["inW"] == IN_W
    assert meta["padY"] == 6.0
    assert meta["labelStride"] == 2
    assert len(meta["bandWeights"]) == 5
    assert sum(meta["bandCounts"]) > 0
    for it in ref[:1]:
        img = cv2.imread(str(out / it["image"]))
        assert img is not None
        assert img.shape == (IN_H, IN_W, 3)
        assert int(img[:3].max()) < 24  # letterbox padding rows (JPEG ringing tolerated)


def test_reference_labels_mask_movers_and_sky(built: tuple[Path, dict[str, Any]]) -> None:
    out, _ = built
    _, items = data.read_index(out)
    it = next(i for i in items if i["kind"] == "ref")
    with np.load(out / it["label"]) as z:
        rng = labels.cm_to_range(z["rng"])
        teacher = z["teacher"]
    assert rng.shape == (IN_H // 2, IN_W // 2)
    cell_cls = teacher[1::2, 1::2]
    assert (rng[cell_cls == 1] == 0).all()
    assert (rng[cell_cls == 2] == 0).all()
    ok = rng > 0
    assert ok.sum() > 1000
    assert rng[ok].max() <= 25.0
    assert not ok[:3].any()  # padding rows


def test_dataset_views(built: tuple[Path, dict[str, Any]]) -> None:
    out, _ = built
    ds = data.StudentDataset(out, "train")
    assert set(ds.views) == {"landscape", "portrait-left", "portrait-center", "portrait-right"}
    kinds = {i["kind"] for i in ds.items}
    assert kinds == {"ref", "gt"}
    ref_i = next(i for i, it in enumerate(ds.items) if it["kind"] == "ref")
    gt_i = next(i for i, it in enumerate(ds.items) if it["kind"] == "gt")
    land = ds[(ref_i, "landscape")]
    assert land["image"].shape == (3, IN_H, IN_W)
    assert land["range"].shape == (1, IN_H // 4, IN_W // 4)
    assert float(land["range"].max()) > 0
    assert int((land["seg"] != 255).sum()) == 0
    port = ds[(ref_i, "portrait-center")]
    assert port["image"].shape == (3, IN_W, IN_H)
    assert port["range"].shape == (1, IN_W // 4, IN_H // 4)
    assert float(port["range"].max()) > 0
    seg = ds[(gt_i, "landscape")]["seg"]
    assert set(np.unique(seg.numpy()).tolist()) <= {0, 1, 255}  # pavement, the unlabeled half stays ignored
    assert float(ds[(gt_i, "landscape")]["range"].max()) == 0.0


def test_oriented_batch_sampler_keeps_batches_homogeneous() -> None:
    s = data.OrientedBatchSampler(10, 3, 0.5, seed=1)
    batches = list(s)
    assert len(batches) == len(s) == 3
    for b in batches:
        assert len({v for _, v in b}) == 1
        assert len({i for i, _ in b}) == 3
    assert {v for b in batches for _, v in b} <= {"landscape", "portrait-left", "portrait-center", "portrait-right"}
    assert list(data.OrientedBatchSampler(10, 3, 0.5, seed=1)) == batches


def test_train_two_steps_cpu(built: tuple[Path, dict[str, Any]], tmp_path: Path) -> None:
    out, _ = built
    tool = _tool("train")
    args = argparse.Namespace(
        **vars(tool.parser().parse_args(["--data", str(out), "--name", "t", "--out", str(tmp_path)]))
    )
    args.device, args.workers, args.batch, args.max_steps, args.amp = "cpu", 0, 2, 2, False
    args.freeze_epochs, args.p_portrait, args.warmup, args.log_every, args.depth_width = 0, 0.0, 1, 1, 16
    summary = tool.train(args, base_factory=lambda: model.make_tiny_base(5))
    assert summary["steps"] == 2
    run = tmp_path / "t"
    lines = [json.loads(ln) for ln in (run / "log.jsonl").read_text().splitlines()]
    assert [r["step"] for r in lines] == [1, 2]
    assert all(np.isfinite(r["loss"]) for r in lines)
    assert {"depth", "distill", "gt"} <= set(lines[0])
    assert (run / "weights.pt").exists()
    assert (run / "last.pt").exists()
    # the weights load back into a student
    s = model.load_student(str(run / "weights.pt"), model.make_tiny_base(5))
    assert s.nc == 5
    # resume continues from step 2 and stops at once
    args.resume, args.max_steps = True, 3
    again = tool.train(args, base_factory=lambda: model.make_tiny_base(5))
    assert again["steps"] == 3
    # portrait + frozen first epoch
    args2 = argparse.Namespace(**vars(args))
    args2.name, args2.resume, args2.max_steps, args2.freeze_epochs, args2.p_portrait = "t2", False, 2, 1, 1.0
    summary2 = tool.train(args2, base_factory=lambda: model.make_tiny_base(5))
    assert summary2["steps"] == 2
    frozen_lines = [json.loads(ln) for ln in (tmp_path / "t2" / "log.jsonl").read_text().splitlines()]
    assert all("distill" not in r for r in frozen_lines)
    assert all(r["orient"] for r in frozen_lines)


def test_train_narrow_lower_resolution_cpu(built: tuple[Path, dict[str, Any]], tmp_path: Path) -> None:
    """v26.4.9: a narrowed student at a lower input size, slice-initialised from a wider checkpoint."""
    out, _ = built
    tool = _tool("train")
    wide = model.Student(model.make_tiny_base(5), 16)
    model.save_weights(wide, str(tmp_path / "wide.pt"))
    args = tool.parser().parse_args(
        [
            "--data",
            str(out),
            "--name",
            "n",
            "--out",
            str(tmp_path),
            "--base-width",
            "0.125",
            "--init",
            str(tmp_path / "wide.pt"),
            "--size",
            "64x32",
        ]
    )
    args.device, args.workers, args.batch, args.max_steps, args.amp = "cpu", 0, 2, 2, False
    args.freeze_epochs, args.p_portrait, args.warmup, args.log_every, args.depth_width = 0, 0.0, 1, 1, 16
    assert tool.train(args, base_factory=lambda: model.make_tiny_base(5))["steps"] == 2
    ck = torch.load(tmp_path / "n" / "weights.pt", weights_only=False)
    assert ck["baseWidth"] == 0.125
    assert ck["inputSize"] == [64, 32]
    s = model.load_student(str(tmp_path / "n" / "weights.pt"), model.make_tiny_base(5))
    assert sum(p.numel() for p in s.parameters()) < sum(p.numel() for p in wide.parameters())


def test_to_student_size_resamples_image_and_targets() -> None:
    tool = _tool("train")
    img, rng, gt = torch.rand(2, 3, 64, 128), torch.rand(2, 1, 16, 32), torch.randint(0, 5, (2, 16, 32))
    i2, r2, g2 = tool.to_student_size(img, rng, gt, (96, 48))
    assert (i2.shape, r2.shape, g2.shape) == ((2, 3, 48, 96), (2, 1, 12, 24), (2, 12, 24))
    ip, rp, gp = tool.to_student_size(img.transpose(2, 3), rng.transpose(2, 3), gt.transpose(1, 2), (96, 48))
    assert (ip.shape[-2:], rp.shape[-2:], gp.shape[-2:]) == ((96, 48), (24, 12), (24, 12))
    assert tool.to_student_size(img, rng, gt, None)[0] is img
    assert tool.parse_size("1024x576") == (1024, 576)
    assert tool.parse_size("") is None


def test_lr_schedule() -> None:
    tool = _tool("train")
    assert tool.lr_scale(0, 100, 10) == pytest.approx(0.1)
    assert tool.lr_scale(9, 100, 10) == pytest.approx(1.0)
    assert tool.lr_scale(100, 100, 10) == pytest.approx(0.0, abs=1e-9)
    w = tool.band_weight_map(torch.tensor([[1.0, 6.0, 12.0, 18.0, 24.0, 0.0]]), torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0]))
    assert w.tolist() == [[1.0, 2.0, 3.0, 4.0, 5.0, 1.0]]
