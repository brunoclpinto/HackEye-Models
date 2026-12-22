"""HKM26.1 D3: encoding and reading of the pseudo-label corpus (pure numpy + cv2, CPU tests in tests/test_pseudo.py).

Layout (``/depth/pseudo/``, host ``~/media/hackeye-models/learned/depth/pseudo/``):
  chunks/<source>-<NNNNN>.bin   concatenated PNG blobs (depth u16, uncertainty u8) of up to ``chunk`` samples
  chunks/<source>-<NNNNN>.json  one record per sample (manifest fields + byte offsets); written last, so it is the "done" marker
  manifest.jsonl                every sample of every chunk, in corpus order (the chunk records plus ``bin`` = the blob file)
  iphone/<rec>/rgb/<video frame>.jpg   1280x720 frames that have no D0 frame (no LiDAR record), the others are D0's ``rgb/<d0_id>.jpg``

Depth: u16 centimetres (``depth_cm``), 0 = invalid, clipped to [1, 65535] cm (655 m). Uncertainty: u8 = round(|ln d_orig - ln d_flip| * unc_per_unit),
saturated at 255 (= 0.51 in log ratio); decoded ``unc_log``. The depth is the geometric mean of the original and the flipped pass.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

DEPTH_MIN_CM, DEPTH_MAX_CM, UNC_PER_UNIT = 1, 65535, 500.0


def encode_depth(depth_m: np.ndarray, lo: int = DEPTH_MIN_CM, hi: int = DEPTH_MAX_CM) -> np.ndarray:
    """Metres (h, w) float -> u16 cm; non-finite or <= 0 -> 0 (invalid)."""
    d = np.asarray(depth_m, np.float32)
    ok = np.isfinite(d) & (d > 0)
    cm = np.clip(np.rint(np.where(ok, d, 0.0) * 100.0), lo, hi)
    return np.where(ok, cm, 0).astype(np.uint16)


def decode_depth(depth_cm: np.ndarray) -> np.ndarray:
    return depth_cm.astype(np.float32) / 100.0


def encode_unc(log_ratio: np.ndarray, per_unit: float = UNC_PER_UNIT) -> np.ndarray:
    """|ln ratio| of the two TTA passes (h, w) -> u8 (saturating)."""
    u = np.nan_to_num(np.abs(np.asarray(log_ratio, np.float32)), nan=255.0 / per_unit, posinf=255.0 / per_unit)
    return np.clip(np.rint(u * per_unit), 0, 255).astype(np.uint8)


def decode_unc(unc_u8: np.ndarray, per_unit: float = UNC_PER_UNIT) -> np.ndarray:
    return unc_u8.astype(np.float32) / per_unit


def png(a: np.ndarray, level: int = 3) -> bytes:
    ok, buf = cv2.imencode(".png", a, [cv2.IMWRITE_PNG_COMPRESSION, level])
    if not ok:
        raise RuntimeError("png encode failed")
    return buf.tobytes()


def unpng(b: bytes | np.ndarray) -> np.ndarray:
    a = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_UNCHANGED)
    if a is None:
        raise RuntimeError("png decode failed")
    return a


def write_chunk(base: Path, records: list[dict[str, Any]], depths: list[np.ndarray], uncs: list[np.ndarray], level: int = 3, meta: dict | None = None) -> None:
    """Encode and write a chunk (see ``write_chunk_blobs``)."""
    write_chunk_blobs(base, records, [(png(d, level), png(u, level), d.shape[1], d.shape[0]) for d, u in zip(depths, uncs, strict=True)], meta)


def write_chunk_blobs(base: Path, records: list[dict[str, Any]], blobs: list[tuple[bytes, bytes, int, int]], meta: dict | None = None) -> None:
    """Blob + records from pre-encoded PNGs (depth, unc, w, h). Atomic: .bin is renamed first, the .json marks the chunk done.
    Adds d_off, d_len, u_off, u_len, w, h to each record."""
    base.parent.mkdir(parents=True, exist_ok=True)
    tmp = base.with_suffix(".bin.tmp")
    out: list[dict[str, Any]] = []
    pos = 0
    with open(tmp, "wb") as f:
        for r, (bd, bu, w, h) in zip(records, blobs, strict=True):
            f.write(bd)
            f.write(bu)
            out.append({**r, "d_off": pos, "d_len": len(bd), "u_off": pos + len(bd), "u_len": len(bu), "w": int(w), "h": int(h)})
            pos += len(bd) + len(bu)
    tmp.rename(base.with_suffix(".bin"))
    jt = base.with_suffix(".json.tmp")
    jt.write_text(json.dumps({"meta": meta or {}, "records": out}))
    jt.rename(base.with_suffix(".json"))


def read_sample(root: Path, rec: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """(depth_cm u16 (h, w), unc u8 (h, w)) of a manifest row (``rec['bin']`` is relative to ``root``)."""
    with open(root / rec["bin"], "rb") as f:
        f.seek(rec["d_off"])
        d = unpng(f.read(rec["d_len"]))
        u = unpng(f.read(rec["u_len"]))
    return d, u


def read_manifest(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def build_manifest(root: Path) -> list[dict[str, Any]]:
    """Merge the chunk records (sorted by chunk name) into ``manifest.jsonl``; each row gets ``bin`` (path relative to root)."""
    rows: list[dict[str, Any]] = []
    for js in sorted((root / "chunks").glob("*.json")):
        c = json.loads(js.read_text())
        rel = str(js.with_suffix(".bin").relative_to(root))
        rows += [{**r, "bin": rel} for r in c["records"]]
    tmp = root / "manifest.jsonl.tmp"
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    tmp.rename(root / "manifest.jsonl")
    return rows


def net_size(w: int, h: int, long_side: int = 504, patch: int = 14) -> tuple[int, int]:
    """Network input (w, h) of a w x h frame: long side ``long_side``, the other rounded to a multiple of the patch size (at least one patch)."""
    s = long_side / float(max(w, h))
    r = lambda v: max(patch, int(round(v * s / patch)) * patch)  # noqa: E731
    return (long_side, r(h)) if w >= h else (r(w), long_side)
