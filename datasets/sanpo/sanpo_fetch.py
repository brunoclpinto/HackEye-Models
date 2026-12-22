#!/usr/bin/env python3
"""Fetch + resample a subset of Google's SANPO dataset (CC BY 4.0) for the HackEye depth model.

Source : public GCS bucket gresearch/sanpo_dataset/v0 over plain HTTPS (JSON listing API, no gsutil).
Output : <out>/<split>/<session>/<camera>/{rgb,depth,seg}/NNNNNN.{jpg,png,png} + pose CSVs,
         <out>/<split>/<session>/meta.json, <out>/manifest.jsonl, <out>/README.md, <out>/fetch.log
Order  : real chest, real head, synthetic chest, synthetic head (left camera only; ZED depth + right skipped).
Resumable: a finished (session, camera) unit has a .done file; unfinished units skip frames already on disk.
Needs numpy + opencv (run in the hackeye-rnd image: docker run --entrypoint python ...).
See README text in README_TEXT below for the exact resampling rules.
"""
import argparse
import concurrent.futures as cf
import gzip
import http.client
import json
import multiprocessing as mp
import os
import random
import shutil
import signal
import sys
import threading
import time
import urllib.parse

import numpy as np
import cv2

HOST = "storage.googleapis.com"
BUCKET = "gresearch"
ROOT = "sanpo_dataset/v0"
RGB_W, RGB_H = 1280, 720
D_W, D_H = 640, 360
MAX_DEPTH_M = 200.0
GB = 1e9

DEFAULT_OUT = os.path.expanduser("~/media/hackeye-models/datasets/sanpo")
DEFAULT_PHASES = "real:camera_chest,real:camera_head,synthetic:camera_chest,synthetic:camera_head"

README_TEXT = """# SANPO subset (resampled)

Source: Google SANPO, `gs://gresearch/sanpo_dataset/v0` (public bucket, fetched over HTTPS).
License: CC BY 4.0. Attribution required.
Citation: Waghmare et al., "SANPO: A Scene Understanding, Accessibility and Human Navigation
Dataset", WACV 2025, arXiv 2309.12172. Dataset: https://github.com/google-research-datasets/sanpo_dataset

## Selection
Left camera only, from `sanpo-real` (camera_chest, then camera_head) and `sanpo-synthetic`
(camera_chest/camera_head where present). Fetched in that order; the job stops at a size/free-space
budget, so the dataset may be a prefix of this order (see `manifest.jsonl` for what is present).
Per session: `video_frames`, `depth_maps` (dense CREStereo depth for real, rendered for synthetic),
`segmentation_masks` (real: only a labelled subset of frames), `description.json`, pose CSVs.
Skipped: `zed_depth_maps` (raw sparse ZED depth, noisier), all `right/` data, synthetic `temp/`.
A frame is kept only if both its RGB and depth exist. Session ids are the original bucket ids
(some start with `-`; use `./` or `--` when passing them to CLI tools).

## Layout
`<split>/<session>/<camera>/{rgb,depth,seg}/NNNNNN.*` (frame index = source frame index),
`<split>/<session>/<camera>/camera_poses.csv` + `fixed_camera_poses.csv` (copied unchanged),
`<split>/<session>/meta.json`, `manifest.jsonl` (one line per session+camera), `fetch.log`.
`<camera>/.done` marks a finished unit.

## Resampling (originals never stored)
- RGB: source 2208x1242 (16:9, 1.7778) -> 1280x720 (16:9), so no cropping/letterbox; INTER_AREA,
  JPEG quality 95 (`rgb/NNNNNN.jpg`).
- Depth: source float16 gzip (2-value header [height, width] then H*W values, metres; real is
  1280x720, synthetic 2208x1242) -> 640x360 uint16 PNG in centimetres, 0 = invalid.
  Invalid = non-finite, <= 0, or > 200 m (the source uses huge values such as 1280 for sky/invalid;
  the paper/README give no valid range beyond "metres"). Downsampling is min-pooling over the valid
  pixels of each cell (never a blend, nearest foreground wins); a cell is invalid only if every
  source pixel in it is invalid. Metres = png / 100. Valid values are clipped to 1..20000 cm.
- Segmentation: source 2208x1242 RGB PNG (R = semantic class id per `labelmap.json`, B = instance id,
  G = 0) -> 640x360 by nearest-neighbour (cell-centre sampling), RGB PNG with the same encoding.
- Intrinsics (`meta.json`): the rectified `left_camera_params` of the camera, scaled to the new
  sizes with the pixel-centre convention x' = (x + 0.5) * s - 0.5 (fx, fy scale by s):
  `intrinsics_rgb_1280x720` and `intrinsics_depth_640x360`. The source description and the raw
  (distorted) parameters are included under `source_camera`. Camera i of `session_camera_details`
  is mapped to `session_camera_location[i]` (assumption: same order).
"""

STOP = threading.Event()
STOP_REASON = [""]
LOCK = threading.Lock()
STATS = {"frames": 0, "skipped": 0, "missing": 0, "errors": 0, "dl_bytes": 0, "out_bytes": 0}
FREE = [1e18]
LOGF = [None]


def log(msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    with LOCK:
        print(line, flush=True)
        if LOGF[0]:
            LOGF[0].write(line + "\n")
            LOGF[0].flush()


# ----------------------------------------------------------------------------- HTTP
_tl = threading.local()


def _conn(reset=False):
    c = getattr(_tl, "c", None)
    if reset and c is not None:
        try:
            c.close()
        except Exception:
            pass
        c = None
    if c is None:
        c = _tl.c = http.client.HTTPSConnection(HOST, timeout=60)
    return c


def http_get(path, retries=7):
    """GET with backoff. Returns bytes, or None on 404. Raises after retries or on stop."""
    err = ""
    for a in range(retries):
        if STOP.is_set():
            raise InterruptedError("stop")
        try:
            c = _conn(reset=a > 0)
            c.request("GET", path, headers={"Accept-Encoding": "identity"})
            r = c.getresponse()
            data = r.read()
            if r.status == 200:
                with LOCK:
                    STATS["dl_bytes"] += len(data)
                return data
            if r.status == 404:
                return None
            err = f"HTTP {r.status}"
        except Exception as e:  # noqa: BLE001
            err = repr(e)
        time.sleep(min(60, 2 ** a) * (0.5 + random.random()))
    raise RuntimeError(f"GET {path}: {err}")


def obj_path(name):
    return f"/{BUCKET}/" + urllib.parse.quote(name)


def list_objects(prefix, delimiter=None):
    items, prefixes, tok = [], [], None
    while True:
        q = {"prefix": prefix, "fields": "prefixes,items(name,size),nextPageToken", "maxResults": "1000"}
        if delimiter:
            q["delimiter"] = delimiter
        if tok:
            q["pageToken"] = tok
        d = json.loads(http_get(f"/storage/v1/b/{BUCKET}/o?" + urllib.parse.urlencode(q)))
        items += d.get("items", [])
        prefixes += d.get("prefixes", [])
        tok = d.get("nextPageToken")
        if not tok:
            return items, prefixes


# ----------------------------------------------------------------------------- image work (in worker processes)
def _init_worker():
    cv2.setNumThreads(1)


def atomic_write(path, data):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)
    return os.stat(path).st_blocks * 512


def decode_depth_cm(gz_bytes):
    """float16 gzip -> uint16 cm (D_H x D_W), 0 invalid, min-pooled over valid pixels."""
    a = np.frombuffer(gzip.decompress(gz_bytes), np.float16)
    h, w = int(a[0]), int(a[1])
    if a.size != 2 + h * w:
        raise ValueError(f"depth layout mismatch {a.size} vs {h}x{w}")
    d = a[2:].astype(np.float32).reshape(h, w)
    bad = ~np.isfinite(d) | (d <= 0) | (d > MAX_DEPTH_M)
    d = np.where(bad, np.float32(np.inf), d)
    if h % D_H == 0 and w % D_W == 0 and h // D_H == w // D_W:
        k = h // D_H
        m = d.reshape(D_H, k, D_W, k).min(axis=(1, 3))
    else:  # non-integer factor: min filter then sample at cell centres
        k = int(np.ceil(max(h / D_H, w / D_W)))
        er = cv2.erode(d, np.ones((k, k), np.uint8))
        ys = ((np.arange(D_H) + 0.5) * h / D_H).astype(int)
        xs = ((np.arange(D_W) + 0.5) * w / D_W).astype(int)
        m = er[np.ix_(ys, xs)]
    ok = np.isfinite(m) & (m <= MAX_DEPTH_M)  # erode border value can be FLT_MAX, not inf
    cm = np.zeros(m.shape, np.uint16)
    cm[ok] = np.clip(np.rint(m[ok] * 100.0), 1, MAX_DEPTH_M * 100).astype(np.uint16)
    return cm


def decode_seg_small(png_bytes):
    s = cv2.imdecode(np.frombuffer(png_bytes, np.uint8), cv2.IMREAD_COLOR)
    h, w = s.shape[:2]
    ys = ((np.arange(D_H) + 0.5) * h / D_H).astype(int)
    xs = ((np.arange(D_W) + 0.5) * w / D_W).astype(int)
    return s[np.ix_(ys, xs)]


def work(rgb_b, depth_b, seg_b, p_rgb, p_depth, p_seg):
    total = 0
    img = cv2.imdecode(np.frombuffer(rgb_b, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("rgb decode failed")
    small = cv2.resize(img, (RGB_W, RGB_H), interpolation=cv2.INTER_AREA)
    ok, enc = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise ValueError("jpeg encode failed")
    ok, denc = cv2.imencode(".png", decode_depth_cm(depth_b), [cv2.IMWRITE_PNG_COMPRESSION, 4])
    if not ok:
        raise ValueError("depth png encode failed")
    sub = None
    if seg_b is not None:
        ok, senc = cv2.imencode(".png", decode_seg_small(seg_b), [cv2.IMWRITE_PNG_COMPRESSION, 4])
        if not ok:
            raise ValueError("seg png encode failed")
        sub = senc
    # depth first, jpg last: the jpg's existence marks the frame complete
    total += atomic_write(p_depth, denc.tobytes())
    if sub is not None:
        total += atomic_write(p_seg, sub.tobytes())
    total += atomic_write(p_rgb, enc.tobytes())
    return total


# ----------------------------------------------------------------------------- metadata
def scale_intr(p, w, h):
    sx, sy = w / p["image_width"], h / p["image_height"]
    return {"fx": p["fx"] * sx, "fy": p["fy"] * sy,
            "cx": (p["cx"] + 0.5) * sx - 0.5, "cy": (p["cy"] + 0.5) * sy - 0.5,
            "width": w, "height": h}


def build_meta(desc):
    locs = desc.get("session_camera_location", [])
    cams = {}
    for i, det in enumerate(desc.get("session_camera_details", [])):
        loc = locs[i] if i < len(locs) else f"camera_{i}"
        p = det["left_camera_params"]
        cams[loc] = {
            "model": det.get("model"), "fps": det.get("fps"),
            "intrinsics_rgb_1280x720": scale_intr(p, RGB_W, RGB_H),
            "intrinsics_depth_640x360": scale_intr(p, D_W, D_H),
            "source_camera": det,
        }
    return {"session_type": desc.get("session_type"),
            "session_video_metadata": desc.get("session_video_metadata", {}),
            "session_camera_location": locs, "cameras": cams}


# ----------------------------------------------------------------------------- driver
def dir_bytes(path):
    tot = 0
    stack = [path]
    while stack:
        try:
            with os.scandir(stack.pop()) as it:
                for e in it:
                    if e.is_dir(follow_symlinks=False):
                        stack.append(e.path)
                    else:
                        tot += e.stat(follow_symlinks=False).st_blocks * 512
        except FileNotFoundError:
            pass
    return tot


def stem_of(name):
    return os.path.basename(name).split(".")[0]


def frame_task(procpool, base, rgb_dir, depth_dir, seg_dir, stem, has_seg):
    if STOP.is_set():
        return ("stop", 0)
    p_rgb = os.path.join(rgb_dir, stem + ".jpg")
    p_depth = os.path.join(depth_dir, stem + ".png")
    p_seg = os.path.join(seg_dir, stem + ".png")
    if os.path.exists(p_rgb) and (not has_seg or os.path.exists(p_seg)):
        return ("skip", 0)
    try:
        rgb_b = http_get(obj_path(f"{base}/left/video_frames/{stem}.png"))
        depth_b = http_get(obj_path(f"{base}/left/depth_maps/{stem}.float16.gz"))
        seg_b = http_get(obj_path(f"{base}/left/segmentation_masks/{stem}.png")) if has_seg else None
        if rgb_b is None or depth_b is None:
            return ("missing", 0)
        n = procpool.submit(work, rgb_b, depth_b, seg_b, p_rgb, p_depth, p_seg).result()
        with LOCK:
            STATS["out_bytes"] += n
        return ("ok", n)
    except InterruptedError:
        return ("stop", 0)
    except Exception as e:  # noqa: BLE001
        log(f"ERROR {base}/{stem}: {e!r}")
        return ("error", 0)


def process_unit(args, procpool, ex, split, sess_prefix, cam, out_unit):
    """Submit all frames of one unit. Returns a finalizer callable."""
    sid = sess_prefix.rstrip("/").split("/")[-1]
    base = f"{sess_prefix}{cam}".rstrip("/")
    items, _ = list_objects(f"{sess_prefix}{cam}/")
    rgbs, depths, segs, poses = set(), set(), set(), []
    for it in items:
        rel = it["name"][len(f"{sess_prefix}{cam}/"):]
        if rel.startswith("left/video_frames/") and rel.endswith(".png"):
            rgbs.add(stem_of(rel))
        elif rel.startswith("left/depth_maps/") and rel.endswith(".float16.gz"):
            depths.add(stem_of(rel))
        elif rel.startswith("left/segmentation_masks/") and rel.endswith(".png"):
            segs.add(stem_of(rel))
        elif rel in ("camera_poses.csv", "fixed_camera_poses.csv"):
            poses.append(rel)
    stems = sorted(rgbs & depths)
    if args.limit_frames and len(stems) > args.limit_frames:
        step = len(stems) / args.limit_frames
        stems = [stems[int(i * step)] for i in range(args.limit_frames)]
    unit_dir = out_unit
    os.makedirs(unit_dir, exist_ok=True)
    dirs = [os.path.join(unit_dir, d) for d in ("rgb", "depth", "seg")]
    for d in dirs:
        if stems:
            os.makedirs(d, exist_ok=True)
    # session meta + pose csvs
    sdir = os.path.dirname(unit_dir)
    if not os.path.exists(os.path.join(sdir, "meta.json")):
        dj = http_get(obj_path(f"{sess_prefix}description.json"))
        desc = json.loads(dj) if dj else {}
        atomic_write(os.path.join(sdir, "meta.json"), json.dumps(build_meta(desc), indent=1).encode())
    for rel in poses:
        pth = os.path.join(unit_dir, rel)
        if not os.path.exists(pth):
            b = http_get(obj_path(f"{base}/{rel}"))
            if b is not None:
                atomic_write(pth, b)
    futs = [ex.submit(frame_task, procpool, base, dirs[0], dirs[1], dirs[2], s, s in segs) for s in stems]

    def finalize():
        res = [f.result() for f in futs]
        c = {k: sum(1 for r in res if r[0] == k) for k in ("ok", "skip", "missing", "error", "stop")}
        with LOCK:
            STATS["frames"] += c["ok"]
            STATS["skipped"] += c["skip"]
            STATS["missing"] += c["missing"]
            STATS["errors"] += c["error"]
        if c["stop"]:
            return None
        meta = json.load(open(os.path.join(sdir, "meta.json")))
        cm = meta["cameras"].get(cam, {})
        ls = lambda d: len(os.listdir(d)) if os.path.isdir(d) else 0  # noqa: E731
        nframes = ls(dirs[0])
        ent = {"session": sid, "split": split, "camera": cam, "frames": nframes,
               "depth": ls(dirs[1]), "seg": ls(dirs[2]),
               "bytes": dir_bytes(unit_dir), "camera_model": cm.get("model"), "fps": cm.get("fps"),
               "session_type": meta.get("session_type"), "metadata": meta.get("session_video_metadata"),
               "failed": c["error"], "missing": c["missing"]}
        atomic_write(os.path.join(unit_dir, ".done"), json.dumps(ent).encode())
        log(f"UNIT {split}/{sid}/{cam} frames={nframes} new={c['ok']} skip={c['skip']} "
            f"miss={c['missing']} err={c['error']} {ent['bytes'] / 1e6:.0f} MB")
        return ent

    return finalize


def write_manifest(out):
    ents = []
    for split in sorted(os.listdir(out)):
        sp = os.path.join(out, split)
        if not os.path.isdir(sp):
            continue
        for sid in sorted(os.listdir(sp)):
            for cam in ("camera_chest", "camera_head"):
                dp = os.path.join(sp, sid, cam, ".done")
                if os.path.exists(dp):
                    ents.append(json.load(open(dp)))
    atomic_write(os.path.join(out, "manifest.jsonl"), ("\n".join(json.dumps(e) for e in ents) + "\n").encode())
    return ents


def budget_hit(args, base_bytes):
    ds = base_bytes + STATS["out_bytes"]
    if ds >= args.max_gb * GB:
        return f"dataset {ds / GB:.1f} GB >= {args.max_gb} GB"
    if FREE[0] < args.min_free_gb * GB:
        return f"free space {FREE[0] / GB:.1f} GB < {args.min_free_gb} GB"
    return ""


def monitor(args, base_bytes, t0, totals):
    last = time.time()
    last_dl = 0
    last_fr = 0
    while not STOP.wait(10):
        FREE[0] = shutil.disk_usage(args.out).free
        why = budget_hit(args, base_bytes)
        if why:
            STOP_REASON[0] = why
            log(f"BUDGET STOP: {why}")
            STOP.set()
            return
        if time.time() - last >= 60:
            dt = time.time() - last
            with LOCK:
                dl, fr = STATS["dl_bytes"], STATS["frames"]
            log(f"PROGRESS units {totals['done']}/{totals['all']} new_frames={fr} "
                f"({(fr - last_fr) / dt:.1f}/s) dl={(dl - last_dl) / dt / 1e6:.1f} MB/s "
                f"dataset={(base_bytes + STATS['out_bytes']) / GB:.1f} GB free={FREE[0] / GB:.1f} GB "
                f"errors={STATS['errors']} elapsed={(time.time() - t0) / 3600:.2f} h")
            last, last_dl, last_fr = time.time(), dl, fr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--phases", default=DEFAULT_PHASES, help="split:camera,... in order")
    ap.add_argument("--max-gb", type=float, default=400.0)
    ap.add_argument("--min-free-gb", type=float, default=60.0)
    ap.add_argument("--fetch-threads", type=int, default=32)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--units-in-flight", type=int, default=2)
    ap.add_argument("--limit-sessions", type=int, default=0, help="test: only first N sessions per phase")
    ap.add_argument("--limit-frames", type=int, default=0, help="test: only N frames/unit (strided)")
    ap.add_argument("--redo-failed", action="store_true", help="re-run units whose .done lists failures")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    LOGF[0] = open(os.path.join(args.out, "fetch.log"), "a")
    atomic_write(os.path.join(args.out, "README.md"), README_TEXT.encode())
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: (STOP_REASON.__setitem__(0, STOP_REASON[0] or "signal"), STOP.set()))

    log(f"START out={args.out} phases={args.phases} max={args.max_gb} GB min_free={args.min_free_gb} GB "
        f"threads={args.fetch_threads} workers={args.workers}")
    base_bytes = dir_bytes(args.out)
    FREE[0] = shutil.disk_usage(args.out).free
    log(f"existing dataset {base_bytes / GB:.1f} GB, free {FREE[0] / GB:.1f} GB")
    for lbl in ("labelmap.json", "labeltype.json"):
        p = os.path.join(args.out, lbl)
        if not os.path.exists(p):
            b = http_get(obj_path(f"{ROOT}/{lbl}"))
            if b:
                atomic_write(p, b)

    # work list
    units = []
    for ph in args.phases.split(","):
        split, cam = ph.split(":")
        _, pref = list_objects(f"{ROOT}/sanpo-{split}/", "/")
        pref = sorted(pref)
        if args.limit_sessions:
            pref = pref[: args.limit_sessions]
        units += [(split, p, cam) for p in pref]
    totals = {"done": 0, "all": len(units)}
    log(f"{len(units)} (session,camera) units")

    ctx = mp.get_context("spawn")
    t0 = time.time()
    with cf.ProcessPoolExecutor(args.workers, mp_context=ctx, initializer=_init_worker) as procpool, \
            cf.ThreadPoolExecutor(args.fetch_threads) as ex, cf.ThreadPoolExecutor(4) as fin_ex:
        threading.Thread(target=monitor, args=(args, base_bytes, t0, totals), daemon=True).start()
        sem = threading.Semaphore(args.units_in_flight)
        pending = []

        def run_fin(fn):
            try:
                return fn()
            finally:
                sem.release()
                totals["done"] += 1

        try:
            for split, sess_prefix, cam in units:
                if STOP.is_set():
                    break
                sid = sess_prefix.rstrip("/").split("/")[-1]
                unit_dir = os.path.join(args.out, split, sid, cam)
                dp = os.path.join(unit_dir, ".done")
                if os.path.exists(dp):
                    if args.redo_failed and json.load(open(dp)).get("failed"):
                        os.remove(dp)
                    else:
                        totals["done"] += 1
                        continue
                while not sem.acquire(timeout=1):
                    if STOP.is_set():
                        break
                if STOP.is_set():
                    sem.release()
                    break
                try:
                    fn = process_unit(args, procpool, ex, split, sess_prefix, cam, unit_dir)
                except Exception as e:  # noqa: BLE001
                    log(f"ERROR listing {sess_prefix}{cam}: {e!r}")
                    sem.release()
                    continue
                pending.append(fin_ex.submit(run_fin, fn))
                if len(pending) % 25 == 0:
                    write_manifest(args.out)
        finally:
            for f in pending:
                f.result()
            STOP.set()  # also stops the monitor thread

    ents = write_manifest(args.out)
    log(f"END reason={STOP_REASON[0] or 'complete'} units_done={len(ents)}/{len(units)} "
        f"new_frames={STATS['frames']} dataset={(dir_bytes(args.out)) / GB:.1f} GB elapsed={(time.time() - t0) / 3600:.2f} h")


if __name__ == "__main__":
    main()
