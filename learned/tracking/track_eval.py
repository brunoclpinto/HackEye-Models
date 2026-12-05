"""Score causal world tracks against the offline track labels (v26.4.6 S1).

    learned/tracking/eval.sh [--split test val train] [--rec ...] [--json out.json] [--obs-dir D] [--labels-dir D]
    python learned/tracking/track_eval.py --obs-dir ~/media/hackeye/tracking/obs-v1 --labels-dir .../labels-v1 --split test
    python learned/tracking/track_eval.py --hazards <collision dir with hazards.json + worldmap.npz> --labels FILE.npz

The causal run is an ``obs-v1`` file (``learned/tracking/extract_obs.py``) or a collision directory (``hazards.json``). The
labels are ``labels-v1/<rec>.npz`` (``engine.tracking.offline``). Recordings of one split are pooled.

* A world track is matched to the label object that holds most of its *seen* frames (the image track of the frame -> its
  segment -> its object). Tracks seen in fewer than ``--min-seen`` labelled frames are ignored (``ignored``).
* **Re-id error:** at a re-acquisition (the world track gets a new image track, ``innovM`` set) the track's state at the
  gap's end (its last output row, constant velocity to now) against the matched label object, both in the ego frame of the
  frame (Lab pose for the track, reference pose for the label), metres. ``correctShare``: the new image track belongs to the
  object the track was matched to.
* **Identity:** world tracks per label object (``fragmentation``), label objects per world track holding >= 20 % of its
  seen frames (merges), identity switches (the labelled object of the seen frame changes) per minute.
* **Static speed:** median over world tracks matched to static objects (seen >= 2 s, after the first second) of their
  world speed.
* **Prediction:** per seen frame (every 3rd) of a matched track, the predicted displacement after 0.5 .. 3 s (constant
  velocity from ``vx, vy``, or the ``wPred`` points at 1 / 2 / 3 s when the obs file has them, linear from 0) against the
  label object's displacement over the same span, both in the ego frame at t. ADE(h) = mean error over the 0.5 s steps up to
  h, FDE(h) = error at h. Movers and statics (label object) apart; ``trusted`` = only frames the track is trusted.
* Distance bands (half-open, m, of the item's range at the frame) as ``reference_score.py``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import extract_obs  # noqa: E402

BANDS_M = (0.0, 5.0, 10.0, 15.0, 20.0)
HORIZONS_S = (1.0, 2.0, 3.0)
STEP_S = 0.5
MERGE_SHARE = 0.2
SPLITS = ("test", "val", "train")


def q(v: Any, p: float) -> float | None:
    a = np.asarray(v, dtype=np.float64)
    return round(float(np.percentile(a, p)), 3) if a.size else None


def mean(v: Any) -> float | None:
    a = np.asarray(v, dtype=np.float64)
    return round(float(a.mean()), 3) if a.size else None


def band_name(i: int) -> str:
    return f"{BANDS_M[i]:g}-{BANDS_M[i + 1]:g}" if i + 1 < len(BANDS_M) else f"{BANDS_M[i]:g}+"


def band_stats(values: list[float], ranges: list[float]) -> list[dict[str, Any]]:
    v, r = np.asarray(values, dtype=np.float64), np.asarray(ranges, dtype=np.float64)
    out = []
    for i in range(len(BANDS_M)):
        hi = BANDS_M[i + 1] if i + 1 < len(BANDS_M) else np.inf
        m = (r >= BANDS_M[i]) & (r < hi)
        out.append({"band": band_name(i), "n": int(m.sum()), "median": q(v[m], 50), "p90": q(v[m], 90)})
    return out


class Labels:
    """One recording's ``tracks-ref`` arrays with the lookups the scorer needs."""

    def __init__(self, z: Any) -> None:
        self.z = {k: np.asarray(z[k]) for k in z.files}
        d = self.z
        self.frame_t = d["frameT"]
        self.ref_pose = d["refPose"]
        self.static = d["objStatic"]
        n_obj = len(d["objClass"])
        s_obj = d["sObj"]
        self.first_row = np.full(n_obj, -1, dtype=np.int64)
        self.first_frame = np.zeros(n_obj, dtype=np.int64)
        self.count = np.zeros(n_obj, dtype=np.int64)
        for o in range(n_obj):
            rows = np.flatnonzero(s_obj == o)
            if len(rows):
                self.first_row[o], self.first_frame[o], self.count[o] = rows[0], d["sFrame"][rows[0]], len(rows)
        seg: dict[int, list[tuple[int, int, int]]] = {}
        for tr, f0, f1, ob in zip(d["segTrack"], d["segFrame0"], d["segFrame1"], d["segObj"], strict=True):
            seg.setdefault(int(tr), []).append((int(f0), int(f1), int(ob)))
        self.seg = seg

    def obj_of(self, track: int, frame: int) -> int:
        for f0, f1, ob in self.seg.get(track, ()):
            if f0 <= frame <= f1:
                return ob
        return -1

    def rows_at(self, obj: np.ndarray, frame: np.ndarray) -> np.ndarray:
        """State row of ``(obj, frame)`` or -1."""
        k = frame - self.first_frame[obj]
        ok = (k >= 0) & (k < self.count[obj]) & (self.first_row[obj] >= 0)
        return np.where(ok, self.first_row[obj] + k, -1)


def lab_ego(dx: np.ndarray, dy: np.ndarray, theta_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """World displacement (x east, y north) -> Lab ego (fwd, right); heading 0 = +y, + = a right turn."""
    s, c = np.sin(np.radians(theta_deg)), np.cos(np.radians(theta_deg))
    return s * dx + c * dy, c * dx - s * dy


def ref_ego(dx: np.ndarray, dy: np.ndarray, heading_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.radians(heading_deg)
    return np.cos(a) * dx + np.sin(a) * dy, np.sin(a) * dx - np.cos(a) * dy


class Acc:
    def __init__(self, min_seen: int = 3) -> None:
        self.min_seen = min_seen
        self.minutes = 0.0
        self.n_wt = self.n_matched = self.n_ignored = 0
        self.reid_err: list[float] = []
        self.reid_rng: list[float] = []
        self.reid_ok: list[bool] = []
        self.wt_per_obj: list[int] = []
        self.obj_per_wt: list[int] = []
        self.merged = 0
        self.switches = 0
        self.static_speed: list[float] = []
        self.static_rng: list[float] = []
        self.pred: dict[str, dict[str, list[Any]]] = {}
        self.model = "constant-velocity"

    # ------------------------------------------------------------------------------------------------ one recording
    def add(self, obs: dict[str, Any], lab: Labels) -> None:
        frame_t = np.asarray(obs["t"], dtype=np.float64)
        pose = np.asarray(obs["pose"], dtype=np.float64)
        self.minutes += float(frame_t[-1] - frame_t[0]) / 60.0 if len(frame_t) > 1 else 0.0
        wf = np.asarray(obs["wFrame"]).astype(np.int64)
        if not len(wf):
            return
        w_id = np.asarray(obs["wId"]).astype(str)
        _, inv = np.unique(w_id, return_inverse=True)
        order = np.argsort(inv, kind="stable")
        bounds = np.flatnonzero(np.diff(inv[order])) + 1
        has_pred = "wPred" in obs
        if has_pred:
            self.model = "predPath"
        by_obj: dict[int, set[int]] = {}
        for k, rows in enumerate(np.split(order, bounds)):
            rows = rows[np.argsort(wf[rows], kind="stable")]
            self.n_wt += 1
            seen = [
                i for i in rows if obs["wState"][i] == "seen" and obs["wTrack"][i] >= 0
            ]
            objs = np.array([lab.obj_of(int(obs["wTrack"][i]), int(wf[i])) for i in seen], dtype=np.int64)
            labelled = objs >= 0
            if labelled.sum() < self.min_seen:
                self.n_ignored += 1
                continue
            cnt = Counter(objs[labelled].tolist())
            match, _ = cnt.most_common(1)[0]
            self.n_matched += 1
            by_obj.setdefault(match, set()).add(k)
            big = [o for o, c in cnt.items() if c >= MERGE_SHARE * labelled.sum()]
            self.obj_per_wt.append(len(big))
            self.merged += len(big) > 1
            seq = objs[labelled]
            self.switches += int((seq[1:] != seq[:-1]).sum())
            self._reid(obs, lab, pose, rows, match)
            self._static_speed(obs, lab, rows, match)
            self._predict(obs, lab, pose, frame_t, rows, match, has_pred)
        self.wt_per_obj.extend(len(v) for v in by_obj.values())

    def _reid(self, obs: dict[str, Any], lab: Labels, pose: np.ndarray, rows: np.ndarray, match: int) -> None:
        prev_n = 1
        prev = None
        for i in rows:
            n_img = len([v for v in str(obs["wImageTracks"][i]).split(",") if v])
            if prev is not None and obs["wState"][i] == "seen" and n_img > prev_n and np.isfinite(obs["wInnov"][i]):
                f = int(obs["wFrame"][i])
                frame_t = lab.frame_t
                dt = float(frame_t[f] - frame_t[int(obs["wFrame"][prev])])
                px = float(obs["wX"][prev]) + float(obs["wVx"][prev]) * dt
                py = float(obs["wY"][prev]) + float(obs["wVy"][prev]) * dt
                fw, rt = lab_ego(np.array([px - pose[f, 0]]), np.array([py - pose[f, 1]]), pose[f, 2:3])
                r = lab.rows_at(np.array([match]), np.array([f]))[0]
                if r >= 0:
                    d = float(np.hypot(fw[0] - lab.z["sFwd"][r], rt[0] - lab.z["sRight"][r]))
                    self.reid_err.append(d)
                    self.reid_rng.append(float(np.hypot(lab.z["sFwd"][r], lab.z["sRight"][r])))
                    new_obj = lab.obj_of(int(obs["wTrack"][i]), f)
                    self.reid_ok.append(new_obj == match)
            prev_n = max(prev_n, n_img)
            prev = i

    def _static_speed(self, obs: dict[str, Any], lab: Labels, rows: np.ndarray, match: int) -> None:
        if not lab.static[match]:
            return
        t = lab.frame_t[np.asarray(obs["wFrame"])[rows]]
        seen = np.asarray(obs["wState"])[rows] == "seen"
        if not seen.any() or t[seen][-1] - t[seen][0] < 2.0:
            return
        late = seen & (t - t[seen][0] >= 1.0)
        if late.any():
            self.static_speed.append(float(np.median(np.asarray(obs["wSpeed"])[rows][late])))
            self.static_rng.append(float(np.median(np.hypot(np.asarray(obs["wFwd"])[rows][late], np.asarray(obs["wRight"])[rows][late]))))

    def _predict(
        self,
        obs: dict[str, Any],
        lab: Labels,
        pose: np.ndarray,
        frame_t: np.ndarray,
        rows: np.ndarray,
        match: int,
        has_pred: bool,
    ) -> None:
        kind = "statics" if lab.static[match] else "movers"
        sel = np.array([i for i in rows if obs["wState"][i] == "seen" and obs["wFrame"][i] % 3 == 0], dtype=np.int64)
        if not len(sel):
            return
        f = np.asarray(obs["wFrame"])[sel].astype(np.int64)
        steps = np.arange(STEP_S, HORIZONS_S[-1] + 1e-9, STEP_S)
        err = np.full((len(sel), len(steps)), np.nan)
        r0 = lab.rows_at(np.full(len(sel), match), f)
        trusted = (np.asarray(obs["wFlags"])[sel] & 2) > 0
        for j, s in enumerate(steps):
            f1 = np.clip(np.searchsorted(frame_t, frame_t[f] + s), 0, len(frame_t) - 1)
            ok_t = np.abs(frame_t[f1] - (frame_t[f] + s)) < 0.5 / 6.0 + 1e-6
            r1 = lab.rows_at(np.full(len(sel), match), f1)
            ok = ok_t & (r0 >= 0) & (r1 >= 0)
            if not ok.any():
                continue
            ldx = lab.z["sX"][np.maximum(r1, 0)] - lab.z["sX"][np.maximum(r0, 0)]
            ldy = lab.z["sY"][np.maximum(r1, 0)] - lab.z["sY"][np.maximum(r0, 0)]
            lf, lr = ref_ego(ldx, ldy, lab.ref_pose[f, 2])
            pf, pr = lab_ego(np.asarray(obs["wVx"])[sel] * s, np.asarray(obs["wVy"])[sel] * s, pose[f, 2])
            if has_pred:  # the predicted path where the row has one (NaN rows keep constant velocity)
                pts = np.asarray(obs["wPred"], dtype=np.float64)[sel]  # (n, 3, 2) ego displacement at 1 / 2 / 3 s
                px = np.concatenate([np.zeros((len(sel), 1, 2)), pts], axis=1)
                lo = min(int(s), 2)
                a = s - lo
                pe = px[:, lo] * (1 - a) + px[:, lo + 1] * a
                have = ~np.isnan(pe).any(axis=1)
                pf, pr = np.where(have, pe[:, 0], pf), np.where(have, pe[:, 1], pr)
            err[:, j] = np.where(ok, np.hypot(pf - lf, pr - lr), np.nan)
        rng = np.hypot(np.asarray(obs["wFwd"])[sel], np.asarray(obs["wRight"])[sel])
        for tag, mask in (("all", np.ones(len(sel), bool)), ("trusted", trusted)):
            d = self.pred.setdefault(f"{kind}/{tag}", {"fde": {h: [] for h in HORIZONS_S}, "ade": {h: [] for h in HORIZONS_S}, "rng": []})
            for h in HORIZONS_S:
                k = int(round(h / STEP_S))
                good = mask & ~np.isnan(err[:, k - 1])
                d["fde"][h].extend(err[good, k - 1].tolist())
                d["ade"][h].extend(np.nanmean(err[good, :k], axis=1).tolist())
                if h == 2.0:
                    d["rng"].extend(rng[good].tolist())

    # ------------------------------------------------------------------------------------------------ summary
    def summary(self) -> dict[str, Any]:
        pred: dict[str, Any] = {"model": self.model}
        for key, d in sorted(self.pred.items()):
            pred[key] = {
                f"{h:g}s": {
                    "n": len(d["fde"][h]),
                    "fdeMedianM": q(d["fde"][h], 50),
                    "fdeMeanM": mean(d["fde"][h]),
                    "fdeP90M": q(d["fde"][h], 90),
                    "adeMedianM": q(d["ade"][h], 50),
                    "adeMeanM": mean(d["ade"][h]),
                }
                for h in HORIZONS_S
            }
            pred[key]["fde2sBands"] = band_stats(d["fde"][2.0], d["rng"])
        return {
            "worldTracks": {"total": self.n_wt, "matched": self.n_matched, "ignored": self.n_ignored},
            "reid": {
                "n": len(self.reid_err),
                "errMedianM": q(self.reid_err, 50),
                "errP90M": q(self.reid_err, 90),
                "correctShare": round(float(np.mean(self.reid_ok)), 3) if self.reid_ok else None,
                "bands": band_stats(self.reid_err, self.reid_rng),
            },
            "identity": {
                "worldTracksPerObject": {
                    "objects": len(self.wt_per_obj),
                    "mean": mean(self.wt_per_obj),
                    "median": q(self.wt_per_obj, 50),
                    "fragmentedShare": round(float(np.mean(np.asarray(self.wt_per_obj) > 1)), 3) if self.wt_per_obj else None,
                },
                "objectsPerWorldTrack": {
                    "mean": mean(self.obj_per_wt),
                    "mergedShare": round(self.merged / max(1, len(self.obj_per_wt)), 3),
                },
                "idSwitches": {"n": self.switches, "perMin": round(self.switches / self.minutes, 3) if self.minutes else None},
            },
            "staticSpeed": {
                "tracks": len(self.static_speed),
                "medianMps": q(self.static_speed, 50),
                "p90Mps": q(self.static_speed, 90),
                "bands": band_stats(self.static_speed, self.static_rng),
            },
            "prediction": pred,
            "minutes": round(self.minutes, 2),
        }


def load_obs(path: Path) -> dict[str, Any]:
    """An ``obs-v1`` npz, or a collision directory / ``hazards.json`` (+ its ``worldmap.npz``)."""
    if path.suffix == ".npz":
        with np.load(path) as z:
            return {k: z[k] for k in z.files}
    d = path.parent if path.name == "hazards.json" else path
    doc = json.loads((d / "hazards.json").read_text())
    with np.load(d / "worldmap.npz") as z:
        pose, pose_t = np.asarray(z["pose"]), np.asarray(z["t"])
    return extract_obs.extract_doc(doc, pose, pose_t)


def load_labels(path: Path) -> Labels:
    with np.load(path) as z:
        return Labels(z)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--obs-dir", type=Path, default=Path("/tracking/obs-v1"))
    ap.add_argument("--labels-dir", type=Path, default=Path("/tracking/labels-v1"))
    ap.add_argument("--split", nargs="*", default=None, help="pool the recordings of each split (test val train)")
    ap.add_argument("--rec", nargs="*", help="score these recordings, pooled")
    ap.add_argument("--hazards", type=Path, help="a collision dir (hazards.json + worldmap.npz) instead of obs-dir")
    ap.add_argument("--labels", type=Path, help="the labels file for --hazards")
    ap.add_argument("--min-seen", type=int, default=3)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--per-rec", action="store_true", help="also score every recording alone")
    a = ap.parse_args(argv)
    result: dict[str, Any] = {}
    if a.hazards:
        if not a.labels:
            ap.error("--hazards needs --labels")
        acc = Acc(a.min_seen)
        acc.add(load_obs(a.hazards), load_labels(a.labels))
        result["run"] = acc.summary()
    else:
        man = json.loads((a.labels_dir / "manifest.json").read_text())
        groups: dict[str, list[str]] = {}
        if a.rec:
            groups["rec"] = list(a.rec)
        for s in a.split or ([] if a.rec else list(SPLITS)):
            groups[s] = list(man["split"][s])
        for name, recs in groups.items():
            acc = Acc(a.min_seen)
            for rec in recs:
                acc.add(load_obs(a.obs_dir / f"{rec}.npz"), load_labels(a.labels_dir / f"{rec}.npz"))
                if a.per_rec:
                    one = Acc(a.min_seen)
                    one.add(load_obs(a.obs_dir / f"{rec}.npz"), load_labels(a.labels_dir / f"{rec}.npz"))
                    result.setdefault("perRecording", {})[rec] = one.summary()
            result[name] = {"recordings": recs, **acc.summary()}
    text = json.dumps(result, indent=1)
    print(text)
    if a.json:
        a.json.write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
