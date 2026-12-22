"""HKM26.1 D0: metric depth labels from accumulated iPhone LiDAR. Driver of the stages (run through ``run.sh``).

    run.sh build_labels.py frames     --rec Chest-left-iphone-0014 [--limit N]   # decode 1280x720, LiDAR raw, YOLO mover / sky masks
    run.sh build_labels.py pose       --rec ...                                   # 6-DoF metric pose per LiDAR frame (pose.py)
    run.sh build_labels.py accumulate --rec ... [--heldout]                       # labels (accumulate.py) or the held-out test
    run.sh build_labels.py gate       --rec ... [--rec ...]                       # gate tables + overlays -> /depth/gate.json
    run.sh build_labels.py all        --rec ...

Layout of ``/depth/<rec>/``: ``meta.npz`` (per kept frame: record, video frame, t, K at 1280x720, LiDAR K, q, up in camera,
...), ``lidar_raw.npy`` (n, 180, 320) float16 metres, NaN = none, ``masks.npy`` (n, 2, 360 x 80) packed bits (mover, sky) at
640x360, ``rgb/<i>.jpg`` (1280x720, q95), ``pose.npz``, ``labels/`` and ``heldout.json``. Everything is deterministic.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.ndimage import binary_dilation

sys.path.insert(0, str(Path(os.environ.get("HACKEYE_RND", "/rnd")) / "src"))
sys.path.insert(0, str(Path(os.environ.get("HACKEYE_RND", "/rnd"))))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import geom  # noqa: E402

MEDIA = Path(os.environ.get("DEPTH_MEDIA", "/media"))
OUT = Path(os.environ.get("DEPTH_OUT", "/depth"))
RECS = ("Chest-left-iphone-0014", "Chest-right-iphone-0018", "Chest-right-iphone-0019", "Chest-right-iphone-0021")
TEST_REC = "Chest-right-iphone-0021"
LABEL_W, LABEL_H = 640, 360


def rec_paths(rec: str) -> dict[str, Path]:
    b = MEDIA / rec / rec
    return {"mov": b.with_suffix(".mov"), "lidar": Path(str(b) + ".lidar.bin"), "tel": Path(str(b) + ".telemetry.jsonl")}


def rec_dir(rec: str) -> Path:
    return OUT / rec


# --------------------------------------------------------------------------------------------------------------- selection
def select_frames(frame_t: np.ndarray, lidar_vt: np.ndarray, max_gap_s: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each LiDAR record the nearest video frame; keep records within ``max_gap_s`` and one record per frame.
    Returns (record indices, video frame indices, |dt| seconds), ordered by video time."""
    j = np.clip(np.searchsorted(frame_t, lidar_vt), 1, len(frame_t) - 1)
    j = np.where(np.abs(frame_t[j - 1] - lidar_vt) < np.abs(frame_t[j] - lidar_vt), j - 1, j)
    dt = np.abs(frame_t[j] - lidar_vt)
    ok = dt <= max_gap_s
    rec_idx = np.flatnonzero(ok)
    # one record per video frame: the closest
    best: dict[int, int] = {}
    for r in rec_idx:
        f = int(j[r])
        if f not in best or dt[r] < dt[best[f]]:
            best[f] = int(r)
    recs = np.array(sorted(best.values(), key=lambda r: j[r]), dtype=np.int64)
    return recs, j[recs].astype(np.int64), dt[recs]


def pack_mask(m: np.ndarray) -> np.ndarray:
    return np.packbits(m.reshape(-1))


def unpack_mask(p: np.ndarray, h: int = LABEL_H, w: int = LABEL_W) -> np.ndarray:
    return np.unpackbits(p)[: h * w].reshape(h, w).astype(bool)


# ------------------------------------------------------------------------------------------------------------------ frames
def stage_frames(rec: str, cfg: dict[str, Any], limit: int | None = None, force: bool = False) -> None:
    from engine.core.classes import resolve_class_ids
    from engine.egosignals import mobile
    from letterbox import letterbox_with_meta

    fc = cfg["frames"]
    d = rec_dir(rec)
    done = d / "frames.done"
    if done.exists() and not force:
        print(f"[frames] {rec}: done already")
        return
    (d / "rgb").mkdir(parents=True, exist_ok=True)
    p = rec_paths(rec)
    sens = mobile.extract(str(p["tel"]))
    assert sens is not None
    header = mobile.read_header(str(p["tel"]))
    orient = (header.get("video") or {}).get("orientation")
    rd = mobile.open_depth(str(p["lidar"]), str(p["tel"]))
    ft = np.asarray(sens["frame_t"], float)
    recs, vids, gaps = select_frames(ft, rd.video_t, fc["max_video_gap_s"])
    if limit:
        recs, vids, gaps = recs[:limit], vids[:limit], gaps[:limit]
    n = len(recs)
    t = ft[vids]
    kv = np.asarray(sens["frame_K"], float)[vids]
    k_rgb = kv * (fc["rgb_w"] / float((header.get("video") or {})["w"]))
    k_lidar = rd.k4[recs]
    r_wc = geom.camera_rotations(sens["gyro_t"], sens["q"], orient, t)
    up_cam = geom.up_in_camera(r_wc)
    # the telemetry gravity channel (unit g, reaction convention: +1 on the 'up' channel at rest) in the same camera frame
    gi = np.stack([np.interp(t, sens["grav_t"], sens["grav"][:, c]) for c in range(3)], 1)  # (up, right, back)
    grav_up_cam = np.stack([gi[:, 1], -gi[:, 0], -gi[:, 2]], 1)
    gerr = np.degrees(np.arccos(np.clip((up_cam * grav_up_cam).sum(1) / np.linalg.norm(grav_up_cam, axis=1), -1, 1)))
    print(f"[frames] {rec}: {n} frames (records {len(rd)}, video {len(ft)}), orientation {orient}, "
          f"gap max {gaps.max() * 1e3:.2f} ms, q-vs-gravity median {np.median(gerr):.4f} deg max {gerr.max():.4f}")
    np.savez(d / "meta.npz", rec_idx=recs, vid_idx=vids, t=t, gap=gaps, k_rgb=k_rgb, k_lidar=k_lidar, up_cam=up_cam,
             grav_up_cam=grav_up_cam, r_wc=r_wc, q=np.stack([np.interp(t, sens["gyro_t"], sens["q"][:, c]) for c in range(4)], 1),
             orientation=np.array(orient), rgb_wh=np.array([fc["rgb_w"], fc["rgb_h"]]))

    raw = np.lib.format.open_memmap(d / "lidar_raw.npy", mode="w+", dtype=np.float16, shape=(n, 180, 320))
    for i, r in enumerate(recs):
        dep = rd.read(int(r))[0]
        raw[i] = dep.astype(np.float16)
    raw.flush()
    del raw

    from ultralytics import YOLO  # type: ignore[attr-defined]

    import torch

    model = YOLO(fc["yolo_model"])
    model.to("cuda")
    names = [str(model.names[i]) for i in sorted(model.names)]
    common = json.loads(Path(os.environ.get("HACKEYE_COMMON", "/common"), "config", "collision.json").read_text())
    cid = resolve_class_ids(common, names)
    movers = np.array(sorted(cid.items["moving"]), dtype=np.int64)
    sky = np.array([names.index(s) for s in fc["sky_names"] if s in names], dtype=np.int64)
    print(f"[frames] mover class ids {movers.tolist()} ({[names[i] for i in movers]}), sky {sky.tolist()}")
    masks = np.lib.format.open_memmap(d / "masks.npy", mode="w+", dtype=np.uint8, shape=(n, 2, LABEL_W * LABEL_H // 8))

    # decode: ffmpeg scales with area averaging like the Lab (INTER_AREA); frames are read in order, the others skipped
    want = np.full(int(vids.max()) + 1, -1, np.int64)
    want[vids] = np.arange(n)
    vf = f"scale={fc['rgb_w']}:{fc['rgb_h']}:flags=area"
    if (vids % 2 == 0).all():
        vf = "select='not(mod(n\\,2))'," + vf
        stride = 2
    elif (vids % 2 == 1).all():
        vf = "select='mod(n\\,2)'," + vf
        stride = 2
    else:
        stride = 1
    cmd = ["ffmpeg", "-v", "error", "-threads", "8", "-i", str(p["mov"]), "-vf", vf, "-vsync", "0",
           "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=1 << 26)
    fb = fc["rgb_w"] * fc["rgb_h"] * 3
    pool = ThreadPoolExecutor(4)
    pend: list[tuple[int, np.ndarray]] = []
    t0 = time.time()
    seen = 0

    def flush() -> None:
        if not pend:
            return
        lbs = [letterbox_with_meta(f, fc["yolo_in_w"], fc["yolo_in_h"], cv2.INTER_AREA)[0] for _, f in pend]
        res = model.predict(source=[np.ascontiguousarray(x[..., ::-1]) for x in lbs], imgsz=(fc["yolo_in_h"], fc["yolo_in_w"]),
                            device="cuda", verbose=False)
        pad = (fc["yolo_in_h"] - fc["rgb_h"]) // 2
        for (i, f), r in zip(pend, res, strict=True):
            cls = r.semantic_mask.data.cpu().numpy().astype(np.uint8)[pad : pad + fc["rgb_h"]]
            cls = cls[::2, ::2]  # nearest to 640x360
            mv = np.isin(cls, movers)
            sk = np.isin(cls, sky)
            if fc["mover_dilate_px"]:
                mv = binary_dilation(mv, iterations=fc["mover_dilate_px"])
            if fc["sky_dilate_px"]:
                sk = binary_dilation(sk, iterations=fc["sky_dilate_px"])
            masks[i, 0] = pack_mask(mv)
            masks[i, 1] = pack_mask(sk)
            pool.submit(cv2.imwrite, str(d / "rgb" / f"{i:06d}.jpg"), np.ascontiguousarray(f[..., ::-1]),
                        [cv2.IMWRITE_JPEG_QUALITY, fc["jpeg_quality"]])
        pend.clear()

    k = 0  # index in the decoded (possibly selected) stream
    assert proc.stdout is not None
    while True:
        buf = proc.stdout.read(fb)
        if len(buf) < fb:
            break
        vidx = k * stride + (1 if stride == 2 and (vids % 2 == 1).all() else 0)
        k += 1
        if vidx < len(want) and want[vidx] >= 0:
            i = int(want[vidx])
            pend.append((i, np.frombuffer(buf, np.uint8).reshape(fc["rgb_h"], fc["rgb_w"], 3).copy()))
            seen += 1
            if len(pend) >= fc["yolo_batch"]:
                flush()
                if seen % 800 < fc["yolo_batch"]:
                    print(f"[frames] {rec}: {seen}/{n} ({seen / (time.time() - t0):.1f} fps)", flush=True)
        if vidx >= vids.max():
            break
    flush()
    proc.kill()
    proc.wait()
    pool.shutdown(wait=True)
    masks.flush()
    if seen != n:
        raise RuntimeError(f"{rec}: decoded {seen} of {n} frames")
    del torch
    done.write_text(json.dumps({"frames": n, "seconds": round(time.time() - t0, 1)}))
    print(f"[frames] {rec}: done in {time.time() - t0:.0f} s")


# ---------------------------------------------------------------------------------------------------------------------- CLI
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["frames", "pose", "accumulate", "curate", "gate", "all"])
    ap.add_argument("--rec", action="append", help="recording name (repeat); default: all four")
    ap.add_argument("--config", default=None)
    ap.add_argument("--limit", type=int, default=None, help="frames: only the first N frames (smoke test)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--redo-vo", action="store_true", help="pose: recompute pass A (default: reuse pose_vo.npz)")
    ap.add_argument("--heldout", action="store_true", help="accumulate: the held-out test instead of the labels")
    ap.add_argument("--pose-source", default="icp", help="pose file to use: icp | da3")
    a = ap.parse_args()
    cfg = geom.load_config(a.config)
    recs = a.rec or list(RECS)
    np.random.seed(cfg["seed"])
    for rec in recs:
        if a.stage in ("frames", "all"):
            stage_frames(rec, cfg, a.limit, a.force)
        if a.stage in ("pose", "all"):
            import pose

            pose.stage_pose(rec_dir(rec), rec_paths(rec), cfg, force=a.force, redo_vo=a.redo_vo)
        if a.stage in ("accumulate", "all"):
            import accumulate

            accumulate.stage_accumulate(rec_dir(rec), cfg, heldout=a.heldout, pose_source=a.pose_source, limit=a.limit)
        if a.stage in ("curate", "all"):
            import accumulate

            accumulate.stage_curate(rec_dir(rec), cfg, a.pose_source)
    if a.stage in ("gate", "all"):
        import accumulate

        accumulate.stage_gate([rec_dir(r) for r in recs], cfg, pose_source=a.pose_source)


if __name__ == "__main__":
    main()
