"""Build the perception student's dataset cache (v26.4.2, plan docs/plans/v26.4.2.md).

    learned/student/run.sh build_dataset.py --out /student/ds1 [--recs Chest-center-0001 ...] [--max-frames N] [--every K]

Inputs (read-only): the reference library (``--reference``, default ``/media/reference``: ``<rec>/run.json``,
``reference/reference.json`` + ``depth.npz``, optional ``review.json``), the recordings (``/media``), the M-1280 teacher
checkpoint and the HackEye26.1-124 curated dataset + the 124 -> 48 merge map. Output (``--out``): see
``engine.student.data``. Per reference keyframe: the frame read and letterboxed like the Lab run (``lab.stages.frames``
+ ``letterbox``), the reference ray range mapped onto the landscape label grid (``engine.student.labels``), the
teacher's class map; cells on movers, sky and the ego vehicle are invalid. Curated 124 frames become ``kind: gt`` items.

Test recordings (never trained on): Chest-center-0004, Head-center-0001, Chest-center-0002. Recordings whose review
verdict is ``bad`` are skipped, frames in ``badRanges`` too; with ``--skip-flags gait,gps`` (default: none) recordings
carrying those self-check flags are skipped.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

sys.path.insert(0, str(Path(os.environ.get("HACKEYE_RND", "/rnd")) / "src"))
sys.path.insert(0, str(Path(os.environ.get("HACKEYE_RND", "/rnd"))))

from engine import reference as ref  # noqa: E402
from engine.student import labels  # noqa: E402
from lab import recordings  # noqa: E402
from lab.stages import frames as lab_frames  # noqa: E402
from letterbox import letterbox_with_meta  # noqa: E402

TEST_RECS = ("Chest-center-0004", "Head-center-0001", "Chest-center-0002")
INVALID_CLASSES = ("person", "rider", "vehicle", "animal", "ego-vehicle", "nature sky")
VERSION = "v26.4.2"

Teacher = Callable[[list[Any]], list[Any]]  # BGR letterboxed images -> class maps (uint8 H x W)


def _read_json(p: Path) -> dict[str, Any] | None:
    try:
        d = json.loads(p.read_text())
    except (OSError, ValueError):
        return None
    return d if isinstance(d, dict) else None


def default_teacher(path: str, in_w: int, in_h: int, device: str) -> Teacher:
    from ultralytics import YOLO  # type: ignore[attr-defined]

    model = YOLO(path)
    model.to(device)

    def run(bgrs: list[Any]) -> list[Any]:
        res = model.predict(source=bgrs, imgsz=(in_h, in_w), device=device, verbose=False)
        return [r.semantic_mask.data.cpu().numpy().astype(np.uint8) for r in res]

    return run


def class_names(path: str) -> dict[int, str]:
    from ultralytics import YOLO  # type: ignore[attr-defined]

    return {int(k): str(v) for k, v in YOLO(path).names.items()}


def select_recordings(lib: Path, wanted: list[str] | None, skip_flags: set[str]) -> tuple[list[str], dict[str, str]]:
    """``(recordings to build, {skipped: reason})`` from the library folders."""
    chosen: list[str] = []
    skipped: dict[str, str] = {}
    for d in sorted(p for p in lib.iterdir() if p.is_dir()):
        rec = d.name
        if wanted and rec not in wanted:
            continue
        doc = _read_json(d / "reference" / "reference.json")
        if doc is None or doc.get("status") != "done" or not (d / "reference" / "depth.npz").exists():
            skipped[rec] = "no finished reference"
            continue
        review = _read_json(d / "review.json") or {}
        if review.get("verdict") == "bad":
            skipped[rec] = "review verdict bad"
            continue
        m = doc.get("metrics") or {}
        pose = m.get("pose") or {}
        gps = pose.get("gpsRatio")
        flags = []
        if gps is not None and not 0.9 <= gps <= 1.1:
            flags.append("gps")
        if (pose.get("gait") or {}).get("ok") is False:
            flags.append("gait")
        hit = sorted(set(flags) & skip_flags)
        if hit:
            skipped[rec] = "flags " + ",".join(hit)
            continue
        chosen.append(rec)
    return chosen, skipped


def keyframe_indices(t: Any, bad_ranges: list[Any], every: int, cap: int | None) -> list[int]:
    idx = [
        i
        for i in range(0, len(t), max(1, every))
        if not any(float(a) <= float(t[i]) <= float(b) for a, b in bad_ranges)
    ]
    if cap is not None and len(idx) > cap:
        idx = [idx[int(j * len(idx) / cap)] for j in range(cap)]  # evenly spread
    return idx


def build_recording(
    rec: str,
    lib: Path,
    out: Path,
    rec_doc: dict[str, Any],
    in_w: int,
    in_h: int,
    stride: int,
    teacher: Teacher,
    invalid_ids: list[int],
    every: int,
    cap: int | None,
    reader_factory: Callable[[dict[str, Any]], Any],
    batch: int = 8,
) -> tuple[list[dict[str, Any]], np.ndarray, dict[str, float]]:
    """Cache one recording; returns ``(index items, band counts of its valid cells, timings)``."""
    d = lib / rec
    doc = json.loads((d / "reference" / "reference.json").read_text())
    st = doc["settings"]
    work = st["work"]
    geom = ref.RectGeom(
        int(work["outW"]), int(work["outH"]), float(work["f"]), float(work["cx"]), float(work["cy"]), float(work["longFovDeg"])
    )
    src_w, src_h, hfov = int(st["srcW"]), int(st["srcH"]), float(st["hfovDeg"])
    rmap = labels.build_range_map(geom, src_w, src_h, hfov, in_w, in_h, stride)
    review = _read_json(d / "review.json") or {}
    with np.load(d / "reference" / "depth.npz") as z:
        t_all, rng_all = np.asarray(z["t"], dtype=np.float64), z["range"]
    keep = keyframe_indices(t_all, review.get("badRanges") or [], every, cap)
    reader = reader_factory(rec_doc)
    items: list[dict[str, Any]] = []
    counts = np.zeros(len(labels.BAND_EDGES_M) - 1, np.int64)
    tm = {"readS": 0.0, "teacherS": 0.0, "writeS": 0.0}
    gh, gw = in_h // stride, in_w // stride
    cyx = np.arange(gh) * stride + stride // 2, np.arange(gw) * stride + stride // 2
    pend: list[tuple[int, Any]] = []

    def flush() -> None:
        if not pend:
            return
        t0 = time.perf_counter()
        masks = teacher([bgr for _, bgr in pend])
        tm["teacherS"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        for (k, bgr), mask in zip(pend, masks, strict=True):
            iid = f"{rec}_{k:06d}"
            cv2.imwrite(str(out / "images" / f"{iid}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
            rng = labels.apply_range_map(np.asarray(rng_all[k]), rmap)
            on_invalid = np.isin(mask[cyx[0][:, None], cyx[1][None, :]], invalid_ids)
            rng[on_invalid] = 0.0
            band = labels.band_index(rng)
            counts[:] += np.bincount(band[band >= 0], minlength=len(counts))
            np.savez_compressed(out / "labels" / f"{iid}.npz", rng=labels.range_to_cm(rng), teacher=mask)
            items.append(
                {
                    "id": iid,
                    "rec": rec,
                    "split": "test" if rec in TEST_RECS else "train",
                    "kind": "ref",
                    "t": round(float(t_all[k]), 3),
                    "image": f"images/{iid}.jpg",
                    "label": f"labels/{iid}.npz",
                    "gt": None,
                    "lens": [src_w, src_h, hfov],
                }
            )
        tm["writeS"] += time.perf_counter() - t0
        pend.clear()

    try:
        for k in keep:
            t0 = time.perf_counter()
            got = reader.read(float(t_all[k]))
            if got is None:
                break
            rgb = cv2.cvtColor(got[1], cv2.COLOR_BGR2RGB)
            lb, _ = letterbox_with_meta(rgb, in_w, in_h)
            tm["readS"] += time.perf_counter() - t0
            pend.append((k, np.ascontiguousarray(lb[..., ::-1])))
            if len(pend) >= batch:
                flush()
        flush()
    finally:
        reader.close()
    return items, counts, tm


def build_gt(
    dataset: Path,
    tax_yaml: Path,
    out: Path,
    names48: dict[int, str],
    in_w: int,
    in_h: int,
    max_train: int | None,
    max_val: int | None,
    test_recs: tuple[str, ...],
) -> list[dict[str, Any]]:
    """Curated HackEye26.1-124 frames (merged to 48 classes, letterboxed) as ``kind: gt`` items."""
    import yaml
    from PIL import Image

    tax = json.loads((dataset / "taxonomy.json").read_text())["classes"]
    raw = {int(c["id"]): str(c["raw_name"]) for c in tax}
    disp = {int(c["id"]): str(c["name"]) for c in tax}
    dsyaml = yaml.safe_load(next(dataset.glob("*.yaml")).read_text())
    void = {int(k) for k, v in (dsyaml.get("label_mapping") or {}).items() if v == "ignore_label"}
    groups = {str(k): [str(m) for m in v] for k, v in yaml.safe_load(tax_yaml.read_text()).items()}
    lut, names = labels.merge_lut(raw, disp, groups, void)
    if [names[i] for i in sorted(names)] != [names48[i] for i in sorted(names48)]:
        raise RuntimeError("the merge map's class list differs from the teacher's class names")
    rows = list(csv.DictReader((dataset / "frames.csv").open()))

    def pick(split: str, cap: int | None, in_test: bool) -> list[dict[str, str]]:
        sel = [r for r in rows if r["split"] == split and (r["clip"] in test_recs) == in_test]
        if cap is not None and len(sel) > cap:
            sel = [sel[int(j * len(sel) / cap)] for j in range(cap)]
        return sel

    items: list[dict[str, Any]] = []
    for sel, split in ((pick("train", max_train, False), "train"), (pick("val", max_val, True), "test")):
        for r in sel:
            iid = f"gt_{r['stem']}"
            img = cv2.imread(str(dataset / "images" / r["split"] / f"{r['stem']}.jpg"))
            mask = lut[np.array(Image.open(dataset / "masks" / r["split"] / f"{r['stem']}.png"))]
            lb, meta = letterbox_with_meta(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), in_w, in_h)
            canvas = np.full((in_h, in_w), labels.IGNORE, np.uint8)
            oy, ox = round(meta.pad_y), round(meta.pad_x)
            rw, rh = round(mask.shape[1] * meta.scale), round(mask.shape[0] * meta.scale)  # the image's letterbox resize
            canvas[oy : oy + rh, ox : ox + rw] = cv2.resize(mask, (rw, rh), interpolation=cv2.INTER_NEAREST)
            cv2.imwrite(str(out / "images" / f"{iid}.jpg"), cv2.cvtColor(lb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
            cv2.imwrite(str(out / "gt" / f"{iid}.png"), canvas)
            items.append(
                {
                    "id": iid,
                    "rec": r["clip"],
                    "split": split,
                    "kind": "gt",
                    "t": float(r["t_sec"]),
                    "image": f"images/{iid}.jpg",
                    "label": None,
                    "gt": f"gt/{iid}.png",
                }
            )
    return items


def build(args: argparse.Namespace, teacher: Teacher | None = None, reader_factory: Callable[..., Any] | None = None,
          names48: dict[int, str] | None = None, scan: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    out = Path(args.out)
    for sub in ("images", "labels", "gt"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    names = names48 if names48 is not None else class_names(args.teacher)
    tch = teacher or default_teacher(args.teacher, args.in_w, args.in_h, args.device)
    invalid_ids = [i for i, n in names.items() if n in INVALID_CLASSES]
    lib = Path(args.reference)
    recs, skipped = select_recordings(lib, args.recs or None, set(filter(None, args.skip_flags.split(","))))
    by_id = {r["id"]: r for r in (scan if scan is not None else recordings.scan_recordings())}
    items: list[dict[str, Any]] = []
    counts = {"train": np.zeros(len(labels.BAND_EDGES_M) - 1, np.int64), "test": np.zeros(len(labels.BAND_EDGES_M) - 1, np.int64)}
    t_start, n_frames = time.perf_counter(), 0
    pads: set[tuple[float, float]] = set()
    for rec in recs:
        if rec not in by_id:
            skipped[rec] = "recording not found"
            continue
        r = by_id[rec]
        pads.add(labels.letterbox_geometry(r["width"], r["height"], args.in_w, args.in_h)[2:4])
        got, cnt, tm = build_recording(
            rec, lib, out, r, args.in_w, args.in_h, args.stride, tch, invalid_ids, args.every, args.max_frames,
            reader_factory or lab_frames._FrameReader,
        )
        items += got
        counts["test" if rec in TEST_RECS else "train"] += cnt
        n_frames += len(got)
        print(f"{rec}: {len(got)} frames  read {tm['readS']:.1f}s teacher {tm['teacherS']:.1f}s write {tm['writeS']:.1f}s", flush=True)
    if len(pads) > 1:
        raise RuntimeError(f"recordings letterbox differently: {sorted(pads)}")
    pad_x, pad_y = next(iter(pads)) if pads else (0.0, (args.in_h - args.in_w * 9 // 16) / 2.0)
    secs = time.perf_counter() - t_start
    if not args.no_gt and Path(args.gt_dataset).is_dir():
        items += build_gt(
            Path(args.gt_dataset), Path(args.taxonomy), out, names, args.in_w, args.in_h, args.max_gt, args.max_gt_val, TEST_RECS
        )
    weights = labels.band_weights(counts["train"])
    meta = {
        "version": VERSION,
        "inW": args.in_w,
        "inH": args.in_h,
        "padX": pad_x,
        "padY": pad_y,
        "labelStride": args.stride,
        "names": {str(k): v for k, v in names.items()},
        "invalidClasses": list(INVALID_CLASSES),
        "bandEdgesM": list(labels.BAND_EDGES_M),
        "bandCounts": counts["train"].tolist(),
        "bandCountsTest": counts["test"].tolist(),
        "bandWeights": [round(float(w), 4) for w in weights],
        "teacher": args.teacher,
        "testRecs": list(TEST_RECS),
        "skipped": skipped,
        "items": {s: sum(1 for i in items if i["split"] == s) for s in ("train", "test")},
        "refFrames": n_frames,
        "refSecondsPerFrame": round(secs / max(n_frames, 1), 3),
    }
    (out / "index.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items))
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"done: {len(items)} items, {secs / max(n_frames, 1):.2f} s per reference frame; band weights {meta['bandWeights']}")
    return meta


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reference", default=os.environ.get("HACKEYE_REFERENCE_DIR", "/media/reference"))
    ap.add_argument("--teacher", default="/hackeye-models/Yolo26m-sem-HackEye26.1-48-1280.pt")
    ap.add_argument("--gt-dataset", default="/datasets/HackEye26.1-124")
    ap.add_argument("--taxonomy", default="/taxonomies/HackEye26.1-48.yaml")
    ap.add_argument("--recs", nargs="*", default=None, help="recordings to build (default: the whole library)")
    ap.add_argument("--max-frames", type=int, default=None, help="cap of keyframes per recording (evenly spread)")
    ap.add_argument("--every", type=int, default=1, help="take every K-th keyframe")
    ap.add_argument("--skip-flags", default="", help="comma list of self-check flags (gait, gps) that skip a recording")
    ap.add_argument("--no-gt", action="store_true")
    ap.add_argument("--max-gt", type=int, default=None, help="cap of curated train frames")
    ap.add_argument("--max-gt-val", type=int, default=None, help="cap of curated val frames (test recordings)")
    ap.add_argument("--in-w", type=int, default=1280)
    ap.add_argument("--in-h", type=int, default=736)
    ap.add_argument("--stride", type=int, default=2, help="label grid cell = this many input pixels")
    ap.add_argument("--device", default="cuda")
    return ap


def main() -> None:
    build(parser().parse_args())


if __name__ == "__main__":
    main()
