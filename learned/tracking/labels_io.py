"""Reader of ``labels-v1/<rec>.npz`` (``tracks-ref-v1``, ``engine.tracking.offline``) for the learned-head tools (v26.4.6 S2)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


class Labels:
    """Object of an image track at a frame, and an object's displacement ``h`` seconds later in the reference ego frame."""

    def __init__(self, path: Path) -> None:
        with np.load(path) as z:
            self.z = {k: z[k] for k in z.files}
        z = self.z
        self.t: Any = z["frameT"]
        self.pose: Any = z["refPose"]
        self.seg: dict[int, list[tuple[int, int, int]]] = {}
        for tr, o, f0, f1 in zip(z["segTrack"], z["segObj"], z["segFrame0"], z["segFrame1"], strict=True):
            self.seg.setdefault(int(tr), []).append((int(f0), int(f1), int(o)))
        so = z["sObj"]
        self.rows: dict[int, tuple[int, int]] = {}
        if len(so):
            starts = np.flatnonzero(np.r_[True, np.diff(so) != 0])
            ends = np.r_[starts[1:], len(so)]
            for s, e in zip(starts, ends, strict=True):
                self.rows[int(so[s])] = (int(s), int(e))
        self.static: Any = z["objStatic"]

    def obj_of(self, track: int, frame: int) -> int:
        for f0, f1, o in self.seg.get(int(track), ()):
            if f0 <= frame <= f1:
                return o
        return -1

    def frame_at(self, t: float) -> int:
        return int(np.argmin(np.abs(self.t - t)))  # the nearest frame (float jitter must not push t + 1 s to the next one)

    def displacement(self, obj: int, frame: int, horizons: tuple[float, ...]) -> tuple[Any, Any]:
        """``(disp (H, 2) fwd / right in the reference ego frame of ``frame``, ok (H,) bool)`` of the object over each horizon."""
        s, e = self.rows[obj]
        z = self.z
        f_first = int(z["sFrame"][s])
        out = np.zeros((len(horizons), 2))
        ok = np.zeros(len(horizons), dtype=bool)
        k0 = s + frame - f_first
        if not s <= k0 < e:
            return out, ok
        a = np.radians(float(self.pose[frame, 2]))
        for j, h in enumerate(horizons):
            f1 = self.frame_at(float(self.t[frame]) + h)
            k1 = s + f1 - f_first
            if abs(float(self.t[f1]) - float(self.t[frame]) - h) > 0.3 or not s <= k1 < e:
                continue
            dx, dy = float(z["sX"][k1] - z["sX"][k0]), float(z["sY"][k1] - z["sY"][k0])
            out[j] = (np.cos(a) * dx + np.sin(a) * dy, np.sin(a) * dx - np.cos(a) * dy)
            ok[j] = True
        return out, ok
