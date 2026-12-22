"""HKM26.1 D3: pseudo-label corpus of the D2 teacher (Depth-Teacher-HKM26.1.2-504) with flip-TTA uncertainty.

    DEPTH_NAME=d3 nohup learned/depth/run.sh pseudo_label.py run > pseudo/run.log 2>&1 &   # resumable: finished chunks are skipped
    learned/depth/run.sh pseudo_label.py plan                      # sample counts + disk projection (CPU, no model)
    DEPTH_GPU=0 learned/depth/run.sh pseudo_label.py manifest      # merge the chunks -> pseudo/manifest.jsonl
    learned/depth/run.sh pseudo_label.py check                     # sanity vs D0 tier-1 on 0019, TTA stats, 12 overlays -> pseudo/check/

Sources (``pseudo.json``): iPhone 0014 / 0018 / 0019 (every 3rd video frame = 10 fps, decoded from the .mov, with and without a LiDAR
record; 0021 is the test recording and is never touched), SANPO (train sessions only: the D2 held-out sessions are excluded with
``teacher_data.split_sanpo``; real chest every 5th, real head every 10th, synthetic every 5th frame; the SANPO depth is indexed, not
copied), Vistas train + val (640 px wide, relative only). Per sample: teacher metric depth (u16 cm at 640x360, or 640 x round(640 h / w)
for Vistas) and the flip-TTA disagreement |ln d - ln d_flip| (u8, ``pseudo_io``). Metric depth = canonical depth * f / 300 with f of the
504 px network input (as D2 evaluated it); Vistas has no K, so f is the iPhone's horizontal FOV scaled to the image (``relative_only``).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np

sys.path.insert(0, str(Path(os.environ.get("HACKEYE_RND", "/rnd")) / "src"))
sys.path.insert(0, str(Path(os.environ.get("HACKEYE_RND", "/rnd"))))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pseudo_io as pio  # noqa: E402
import teacher_data as td  # noqa: E402
import teacher_geom as tg  # noqa: E402

DEPTH_DIR = td.DEPTH_DIR
ROOT = DEPTH_DIR / "pseudo"
MEDIA = Path(os.environ.get("DEPTH_MEDIA", "/media"))
CANON = tg.CANONICAL_FOCAL
CFG_PATH = Path(__file__).resolve().parent / "pseudo.json"


def log(*a: Any) -> None:
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


def load_cfg() -> dict[str, Any]:
    return json.loads(CFG_PATH.read_text())


# ------------------------------------------------------------------------------------------------------------------ samples
# A sample list is a list of dicts (manifest fields). A loader turns the needed ones into (index, rgb uint8, extras) in order.
def chunks_of(n: int, size: int) -> list[range]:
    return [range(i, min(n, i + size)) for i in range(0, n, size)]


def iphone_samples(rec: str, cfg: dict) -> tuple[list[dict], dict]:
    """Every ``video_stride``-th video frame of a recording (K, gravity, pitch, t; D0 id when the frame has a LiDAR record)."""
    from engine.egosignals import mobile
    import geom

    name = td.RECS[rec]
    p = MEDIA / name / name
    tel = str(p) + ".telemetry.jsonl"
    sens = mobile.extract(tel)
    header = mobile.read_header(tel)
    video = header.get("video") or {}
    orient = video.get("orientation")
    ft = np.asarray(sens["frame_t"], float)
    vids = np.arange(0, len(ft), cfg["iphone"]["video_stride"])
    t = ft[vids]
    k = np.asarray(sens["frame_K"], float)[vids] * (1280.0 / float(video["w"]))
    r_wc = geom.camera_rotations(sens["gyro_t"], sens["q"], orient, t)
    up = geom.up_in_camera(r_wc)
    d0 = np.load(DEPTH_DIR / name / "meta.npz")
    row_of = {int(v): i for i, v in enumerate(d0["vid_idx"])}
    out = []
    for j, v in enumerate(vids):
        d0id = row_of.get(int(v), -1)
        rgb = f"{name}/rgb/{d0id:06d}.jpg" if d0id >= 0 else f"pseudo/iphone/{rec}/rgb/{int(v):06d}.jpg"
        out.append({
            "id": f"iphone-{rec}-{int(v):06d}", "source": "iphone", "split": cfg["iphone"]["split"][rec], "session": rec, "frame": int(v),
            "seq": j, "t": float(t[j]), "camera": "iphone12promax-chest", "kind": "iphone_chest", "k": [float(x) for x in k[j]], "k_wh": [1280, 720],
            "pitch_deg": float(-np.degrees(np.arcsin(np.clip(up[j, 2], -1, 1)))), "roll_deg": float(np.degrees(np.arctan2(up[j, 0], -up[j, 1]))),
            "pitch_src": "imu", "up_cam": [float(x) for x in up[j]], "relative_only": False,
            "has_lidar_label": d0id >= 0, "d0_rec": name, "d0_id": d0id, "rgb_root": "depth", "rgb_path": rgb, "gt_root": "depth" if d0id >= 0 else None,
            "gt_path": f"{name}/labels" if d0id >= 0 else None,
        })
    return out, {"mov": str(p) + ".mov", "stride": cfg["iphone"]["video_stride"], "n_video": len(ft)}


def iphone_loader(samples: list[dict], need: set[int], info: dict) -> Iterator[tuple[int, np.ndarray, dict]]:
    """ffmpeg decode (area scale to 1280x720, as D0) of the needed frames in order; frames without a D0 jpg are written."""
    if not need:
        return
    stride = info["stride"]
    vf = f"select='not(mod(n\\,{stride}))',scale=1280:720:flags=area"
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-threads", "8", "-i", info["mov"], "-vf", vf, "-vsync", "0", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"],
                            stdout=subprocess.PIPE, bufsize=1 << 26)
    assert proc.stdout is not None
    fb = 1280 * 720 * 3
    last = max(need)
    pool = ThreadPoolExecutor(2)
    try:
        for i, s in enumerate(samples):
            buf = proc.stdout.read(fb)
            if len(buf) < fb:
                raise RuntimeError(f"{info['mov']}: decoder ended at sample {i} of {len(samples)}")
            if i in need:
                rgb = np.frombuffer(buf, np.uint8).reshape(720, 1280, 3).copy()
                if s["d0_id"] < 0:
                    p = DEPTH_DIR / s["rgb_path"]
                    p.parent.mkdir(parents=True, exist_ok=True)
                    pool.submit(cv2.imwrite, str(p), np.ascontiguousarray(rgb[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 95])
                yield i, rgb, {}
            if i >= last:
                break
    finally:
        proc.kill()
        proc.wait()
        pool.shutdown(wait=True)


def sanpo_samples(cfg: dict, tcfg: dict) -> list[dict]:
    idx = td.build_sanpo_index()
    tr, va = td.split_sanpo(idx, tcfg["sanpo"]["val_frac"])
    man = {}
    for line in (td.SANPO_DIR / "manifest.jsonl").read_text().splitlines():
        r = json.loads(line)
        man[(r["split"], r["session"], r["camera"])] = r.get("camera_model", "")
    out = []
    for kind in ("real_chest", "real_head", "synthetic"):
        st = cfg["sanpo"]["stride"][kind]
        for key in sorted(tr[kind]):
            u = idx[key]
            split, sess, cam = key.split("/")
            for j, fr in enumerate(u["frames"][::st]):
                out.append({
                    "id": f"sanpo-{sess}-{cam}-{fr:06d}", "source": "sanpo", "split": "train", "session": sess, "frame": int(fr), "seq": j,
                    "t": None, "camera": man.get((split, sess, cam), ""), "kind": kind, "k": [float(x) for x in u["k"]], "k_wh": [1280, 720],
                    "pitch_deg": None, "roll_deg": None, "pitch_src": "gt_floor_plane", "up_cam": None, "relative_only": False,
                    "has_lidar_label": False, "d0_rec": None, "d0_id": -1, "rgb_root": "sanpo", "rgb_path": f"{split}/{sess}/{cam}/rgb/{fr:06d}.jpg",
                    "gt_root": "sanpo", "gt_path": f"{split}/{sess}/{cam}/depth/{fr:06d}.png", "_key": key,
                })
    return out


def floor_pitch(gt_m: np.ndarray, k: list[float], min_px: int) -> float | None:
    """Pitch (deg, + = looking down) of the floor plane fitted into the SANPO depth (diag_sanpo.ground_plane on a half-size copy)."""
    import diag_sanpo

    small = gt_m[::2, ::2]
    k2 = np.array(k, np.float64) / 2.0  # 1280 px -> 320 px
    # ground_plane wants the K of the depth map it is given (640 -> here 320 wide)
    r = diag_sanpo.ground_plane(small, np.array([k2[0], k2[1], k2[2], k2[3]]), np.random.default_rng(0))
    return None if r is None else float(r["pitch"])


def sanpo_loader(samples: list[dict], need: set[int], cfg: dict, tcfg: dict, threads: int) -> Iterator[tuple[int, np.ndarray, dict]]:
    def load(i: int) -> tuple[int, np.ndarray, dict]:
        s = samples[i]
        bgr = cv2.imread(str(td.SANPO_DIR / s["rgb_path"]))
        if bgr is None:
            raise RuntimeError(f"cannot read {s['rgb_path']}")
        gt = td.sanpo_depth(td.SANPO_DIR / s["gt_path"], tcfg)
        pitch = floor_pitch(gt, s["k"], cfg["sanpo"]["gp_min_px"]) if (gt > 0).any() else None
        return i, np.ascontiguousarray(bgr[..., ::-1]), {"pitch_deg": pitch}

    yield from prefetch([lambda i=i: load(i) for i in sorted(need)], threads)


def prefetch(jobs: list, threads: int, ahead: int = 24) -> Iterator[Any]:
    """Run the callables on a thread pool, yield the results in order with a bounded lookahead."""
    pool = ThreadPoolExecutor(threads)
    q: deque = deque()
    it = iter(jobs)
    try:
        for _ in range(ahead):
            j = next(it, None)
            if j is None:
                break
            q.append(pool.submit(j))
        while q:
            r = q.popleft().result()
            j = next(it, None)
            if j is not None:
                q.append(pool.submit(j))
            yield r
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def vistas_samples(cfg: dict) -> list[dict]:
    """Train + val images ordered by network input shape (so that batches share a shape), then name."""
    from PIL import Image

    root = Path(cfg["vistas"]["root"])
    cache = ROOT / "vistas_sizes.json"
    sizes = json.loads(cache.read_text()) if cache.exists() else {}
    out = []
    for d, split in cfg["vistas"]["dirs"].items():
        for p in sorted((root / d / "images").glob("*.jpg")):
            rel = f"{d}/images/{p.name}"
            if rel not in sizes:
                with Image.open(p) as im:
                    sizes[rel] = list(im.size)
            w, h = sizes[rel]
            out.append((pio.net_size(w, h), rel, split, w, h))
    if not cache.exists():
        ROOT.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(sizes))
    out.sort(key=lambda x: (x[0], x[1]))
    ref = cfg["vistas"]["hfov_ref_fx"] / cfg["vistas"]["hfov_ref_w"]  # the iPhone's focal per pixel of the long side (portrait: the long side)
    res = []
    for j, (ns, rel, split, w, h) in enumerate(out):
        f = ref * max(w, h)
        res.append({
            "id": f"vistas-{rel.split('/')[0]}-{Path(rel).stem}", "source": "vistas", "split": split, "session": rel.split("/")[0], "frame": 0, "seq": j,
            "t": None, "camera": "unknown", "kind": "vistas", "k": None, "k_assumed": [f, f, w / 2.0, h / 2.0], "k_wh": [w, h], "pitch_deg": None, "roll_deg": None,
            "pitch_src": None, "up_cam": None, "relative_only": True, "has_lidar_label": False, "d0_rec": None, "d0_id": -1, "rgb_root": "vistas",
            "rgb_path": rel, "gt_root": None, "gt_path": None, "net_wh": list(ns),
        })
    return res


def vistas_loader(samples: list[dict], need: set[int], cfg: dict, threads: int) -> Iterator[tuple[int, np.ndarray, dict]]:
    root = Path(cfg["vistas"]["root"])

    def load(i: int) -> tuple[int, np.ndarray, dict]:
        s = samples[i]
        w, h = s["k_wh"]
        red = cv2.IMREAD_COLOR
        for n, fl in ((8, cv2.IMREAD_REDUCED_COLOR_8), (4, cv2.IMREAD_REDUCED_COLOR_4), (2, cv2.IMREAD_REDUCED_COLOR_2)):
            if max(w, h) // n >= 1280:  # keep the decode at least twice the largest target (640 depth, 504 net)
                red = fl
                break
        bgr = cv2.imread(str(root / s["rgb_path"]), red)
        if bgr is None:
            raise RuntimeError(f"cannot read {s['rgb_path']}")
        return i, np.ascontiguousarray(bgr[..., ::-1]), {}

    yield from prefetch([lambda i=i: load(i) for i in sorted(need)], threads)


# -------------------------------------------------------------------------------------------------------------------- model
def resize_net(rgb: np.ndarray, wh: tuple[int, int]) -> np.ndarray:
    """INTER_AREA two-step resize to the network shape (identical to ``tg.da3_resize`` for 16:9)."""
    if wh == (504, 280) and rgb.shape[:2] == (720, 1280):
        return tg.da3_resize(rgb)
    h, w = rgb.shape[:2]
    mid = (wh[0], max(1, int(round(h * wh[0] / float(w))))) if w >= h else (max(1, int(round(w * wh[1] / float(h)))), wh[1])
    img = cv2.resize(rgb, mid, interpolation=cv2.INTER_AREA)
    return img if mid == tuple(wh) else cv2.resize(img, tuple(wh), interpolation=cv2.INTER_AREA)


class Teacher:
    def __init__(self, cfg: dict, device: Any) -> None:
        import train_teacher as tt

        tcfg = td.load_config(Path(__file__).resolve().parent / "teacher.json")
        self.tt, self.device = tt, device
        self.net = tt.load_net(tcfg, device, str(DEPTH_DIR / cfg["teacher"]))

    def predict(self, imgs: list[np.ndarray], fs: list[float], both: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """imgs: n arrays of one network shape (h, w, 3) uint8 -> (depth m (n, h, w) float32 (TTA geometric mean), |ln ratio| (n, h, w)).
        both=False: the plain pass only (the D2 evaluation path), unc = 0."""
        import torch

        x = np.stack(imgs).transpose(0, 3, 1, 2)
        xt = self.tt.normalize(torch.from_numpy(np.ascontiguousarray(x)), self.device)
        if both:
            xt = torch.cat([xt, xt.flip(-1)], 0)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            out = self.net(xt[:, None])
        d = out["depth"][:, 0].float().clamp_min(1e-4)
        f = torch.tensor(fs, device=d.device, dtype=torch.float32).view(-1, 1, 1) / CANON
        n = len(imgs)
        if not both:
            return (d * f).cpu().numpy(), np.zeros(d.shape, np.float32)
        a, b = torch.log(d[:n]), torch.log(d[n:].flip(-1))
        return (torch.exp(0.5 * (a + b)) * f).cpu().numpy(), (a - b).abs().cpu().numpy()


def out_size(s: dict, cfg: dict) -> tuple[int, int]:
    if s["source"] != "vistas":
        return tg.LABEL_W, tg.LABEL_H
    w, h = s["k_wh"]
    return cfg["vistas"]["width"], int(round(cfg["vistas"]["width"] * h / w))


def sample_f(s: dict, nwh: tuple[int, int]) -> float:
    """f of the network input as da3metric.metric_from_canonical: mean of fx w_net / w_src and fy h_net / h_src."""
    k = s["k"] if s["k"] is not None else s["k_assumed"]
    w, h = s["k_wh"]
    return 0.5 * (k[0] * nwh[0] / w + k[1] * nwh[1] / h)


# ----------------------------------------------------------------------------------------------------------------------- run
def all_sources(cfg: dict, tcfg: dict) -> dict[str, tuple[list[dict], Any]]:
    src: dict[str, tuple[list[dict], Any]] = {}
    for rec in cfg["iphone"]["recs"]:
        assert rec != "0021"
        s, info = iphone_samples(rec, cfg)
        src[f"iphone-{rec}"] = (s, info)
    src["sanpo"] = (sanpo_samples(cfg, tcfg), None)
    src["vistas"] = (vistas_samples(cfg), None)
    return src


def stage_plan(cfg: dict) -> None:
    tcfg = td.load_config(CFG_PATH.parent / "teacher.json")
    tot = 0
    for name, (s, _) in all_sources(cfg, tcfg).items():
        n = len(s)
        tot += n
        extra = ""
        if name.startswith("iphone"):
            extra = f", with LiDAR label {sum(1 for x in s if x['has_lidar_label'])}"
        if name == "sanpo":
            import collections

            extra = ", " + str(dict(collections.Counter(x["kind"] for x in s)))
        print(f"{name}: {n} samples, {len(chunks_of(n, cfg['chunk']))} chunks{extra}")
    print(f"total {tot} samples")


def stage_run(cfg: dict, only: list[str] | None, limit_chunks: int | None) -> None:
    import torch

    tcfg = td.load_config(CFG_PATH.parent / "teacher.json")
    dev = torch.device("cuda")
    free = torch.cuda.mem_get_info()[0] / 2**30
    log(f"free VRAM {free:.1f} GiB")
    teacher = Teacher(cfg, dev)
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "chunks").mkdir(exist_ok=True)
    threads = int(os.environ.get("SANPO_THREADS", "4")) + 4
    pool = ThreadPoolExecutor(6)
    t_all = time.time()
    for name, (samples, info) in all_sources(cfg, tcfg).items():
        if only and not any(name.startswith(o) for o in only):
            continue
        todo = [c for c in chunks_of(len(samples), cfg["chunk"]) if not (ROOT / "chunks" / f"{name}-{c.start // cfg['chunk']:05d}.json").exists()]
        if limit_chunks:
            todo = todo[:limit_chunks]
        log(f"[{name}] {len(samples)} samples, {len(todo)} chunks to do")
        if not todo:
            continue
        need = {i for c in todo for i in c}
        if name.startswith("iphone"):
            gen = iphone_loader(samples, need, info)
        elif name == "sanpo":
            gen = sanpo_loader(samples, need, cfg, tcfg, threads)
        else:
            gen = vistas_loader(samples, need, cfg, threads)
        res: dict[int, tuple] = {}
        ready = {c.start: c for c in todo}
        t_chunk = time.time()
        pend: list[tuple[int, np.ndarray, dict]] = []

        def post(dd: np.ndarray, uu: np.ndarray, ow: int, oh: int) -> tuple:
            """Worker thread: resize, quantise, PNG-encode, per-sample stats."""
            dm = pio.encode_depth(cv2.resize(dd, (ow, oh), interpolation=cv2.INTER_LINEAR))
            um = pio.encode_unc(cv2.resize(uu, (ow, oh), interpolation=cv2.INTER_LINEAR))
            valid = dm > 0
            st_ = {"depth_med_m": float(np.median(dm[valid])) / 100.0 if valid.any() else None, "unc_mean": float(um.mean()) / pio.UNC_PER_UNIT,
                   "unc_p90": float(np.percentile(um, 90)) / pio.UNC_PER_UNIT}
            return pio.png(dm, cfg["png_level"]), pio.png(um, cfg["png_level"]), ow, oh, st_

        def flush() -> None:
            if not pend:
                return
            nwh = tuple(pio.net_size(*samples[pend[0][0]]["k_wh"]))
            imgs = [resize_net(r, nwh) for _, r, _ in pend]
            fs = [sample_f(samples[i], nwh) for i, _, _ in pend]
            d, u = teacher.predict(imgs, fs)
            for (i, _, ex), dd, uu in zip(pend, d, u, strict=True):
                ow, oh = out_size(samples[i], cfg)
                res[i] = (pool.submit(post, dd, uu, ow, oh), ex)
            pend.clear()

        def finish_ready(final: bool = False) -> None:
            nonlocal t_chunk
            for st in sorted(ready):
                c = ready[st]
                if not all(i in res for i in c):
                    break
                bl, recs = [], []
                for i in c:
                    fut, ex = res.pop(i)
                    bd, bu, w, h, st_ = fut.result()
                    bl.append((bd, bu, w, h))
                    s = {k: v for k, v in samples[i].items() if not k.startswith("_")}
                    s.update(ex)
                    s.update(st_)
                    recs.append(s)
                sec = time.time() - t_chunk
                t_chunk = time.time()
                pio.write_chunk_blobs(ROOT / "chunks" / f"{name}-{st // cfg['chunk']:05d}", recs, bl,
                                {"seconds": round(sec, 1), "samples": len(c), "fps": round(len(c) / max(sec, 1e-6), 2)})
                del ready[st]
                log(f"[{name}] chunk {st // cfg['chunk']} ({len(c)} samples) {sec:.0f} s = {len(c) / sec:.1f} /s")

        for i, rgb, ex in gen:
            if pend and pio.net_size(*samples[i]["k_wh"]) != pio.net_size(*samples[pend[0][0]]["k_wh"]):
                flush()
            pend.append((i, rgb, ex))
            if len(pend) >= cfg["batch"]:
                flush()
                finish_ready()
        flush()
        finish_ready(True)
        if ready:
            raise RuntimeError(f"{name}: chunks not finished: {sorted(ready)}")
    log(f"done in {(time.time() - t_all) / 60:.1f} min")


# ----------------------------------------------------------------------------------------------------------------------- CLI
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["plan", "run", "manifest", "check"])
    ap.add_argument("--only", nargs="*", help="source name prefixes: iphone-0019 sanpo vistas")
    ap.add_argument("--limit-chunks", type=int)
    a = ap.parse_args()
    cfg = load_cfg()
    if a.stage == "plan":
        stage_plan(cfg)
    elif a.stage == "run":
        stage_run(cfg, a.only, a.limit_chunks)
    elif a.stage == "manifest":
        rows = pio.build_manifest(ROOT)
        log(f"manifest: {len(rows)} rows")
    else:
        import pseudo_check

        pseudo_check.main(cfg)


if __name__ == "__main__":
    main()
