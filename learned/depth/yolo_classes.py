"""HKM26.1.5: the Lab YOLO class map of the 0019 evaluation frames (for the thin-object slice of ``compare_resolution.py``).

    learned/depth/run.sh yolo_classes.py [--rec 0019] [--out /depth/yolo_classes_0019.npz]

D0 stored only the mover and sky masks, not the class maps, so the Lab model (``config.json`` frames.yolo_model, 1280 input) is run once on the
frames of the D1 eval set (``teacher/cache/<rec>/index.npz`` ids, the same frames as ``train_student.student_eval_set``), exactly as ``build_labels.py frames``
does (area-resized 1280x720 rgb letterboxed to 1280x736, semantic mask cropped back, nearest to the 640x360 label grid). Output: ``cls`` (n, 360, 640) uint8 and ``names``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import teacher_data as td

HERE = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rec", default="0019")
    ap.add_argument("--out")
    ap.add_argument("--names", action="store_true", help="only print the class names of the model")
    a = ap.parse_args()
    from ultralytics import YOLO  # type: ignore[attr-defined]

    from letterbox import letterbox_with_meta  # the helper of build_labels (/rnd/tools)
    fc = json.loads((HERE / "config.json").read_text())["frames"]
    model = YOLO(fc["yolo_model"])
    names = [str(model.names[i]) for i in sorted(model.names)]
    if a.names:
        print(json.dumps(dict(enumerate(names)), indent=0))
        return
    model.to("cuda")
    ids = np.load(td.TEACHER_DIR / "cache" / a.rec / "index.npz")["ids"]
    d = td.DEPTH_DIR / td.RECS[a.rec] / "rgb"
    out = np.zeros((len(ids), 360, 640), np.uint8)
    pad = (fc["yolo_in_h"] - fc["rgb_h"]) // 2
    for s in range(0, len(ids), fc["yolo_batch"]):
        sel = list(range(s, min(len(ids), s + fc["yolo_batch"])))
        lbs = [letterbox_with_meta(np.ascontiguousarray(cv2.imread(str(d / f"{int(ids[j]):06d}.jpg"))[..., ::-1]), fc["yolo_in_w"], fc["yolo_in_h"], cv2.INTER_AREA)[0] for j in sel]
        res = model.predict(source=[np.ascontiguousarray(x[..., ::-1]) for x in lbs], imgsz=(fc["yolo_in_h"], fc["yolo_in_w"]), device="cuda", verbose=False)
        for j, r in zip(sel, res, strict=True):
            out[j] = r.semantic_mask.data.cpu().numpy().astype(np.uint8)[pad: pad + fc["rgb_h"]][::2, ::2]
    p = Path(a.out or f"/depth/yolo_classes_{a.rec}.npz")
    np.savez_compressed(p, cls=out, names=np.array(names), ids=ids)
    print(f"[yolo] {len(ids)} frames -> {p}; classes present: {sorted(set(np.unique(out).tolist()))}")


if __name__ == "__main__":
    main()
