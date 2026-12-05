"""Decision rows (v26.4.8 S1): one row per (frame, item) of a collision run, features + targets, and the review rows.

    learned/decision/extract_rows.sh [prep | rows | reviews | all] [args ...]
    python learned/decision/extract_rows.py lab     --runs-dir DIR --runs-tsv FILE --labels-dir DIR --reference-dir DIR --out DIR [--rec ...]
    python learned/decision/extract_rows.py reviews --out DIR                      (replays the review fixtures under ``rule``)

The row format is documented in ``src/engine/decision/README.md`` (W2 trains from it). In short: ``FEATURES`` (the column names of ``X``)
and the target columns below are written per recording to ``<out>/lab/<rec>.npz`` and for all review fixtures to ``<out>/reviews.npz``
(same schema; a target that does not apply is -1), with ``<out>/manifest.json``.
"""

from __future__ import annotations

import argparse
import json
import re
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(os.environ.get("HACKEYE_RND", "/rnd"))
sys.path.insert(0, str(ROOT / "src"))
# track_eval lives in the sibling learned/tracking (the Lab puts both dirs on sys.path; run.sh mounts it at /learned/tracking)
for _d in (Path(__file__).resolve().parents[1] / "tracking", Path("/learned/tracking")):
    if _d.is_dir() and str(_d) not in sys.path:
        sys.path.append(str(_d))

ROWS_VERSION = "rows-v1"
VERSION = "v26.4.8"

# roles / classes defaults (common/config/collision.json), used when no config is passed
ROLES_DEFAULTS: dict[str, float] = {
    "courseMinClosingMps": 0.2,
    "lateralVelDeadbandMps": 2.0,
    "lateralVelMaxMps": 8.0,
    "peopleSpeakMinSteps": 4.5,
}
PEOPLE = frozenset({"person", "rider", "animal"})
FAST = frozenset({"rider", "vehicle"})
SOFT_BEEP_KINDS = "collision"

FEATURES: tuple[str, ...] = (
    "distanceM",
    "steps",
    "lateralM",
    "absLateralM",
    "bearingDeg",
    "closingMps",
    "latVelMps",
    "crossMps",
    "areaFrac",
    "bboxW",
    "bboxH",
    "contactY",
    "depthM",
    "isStatic",
    "isMoving",
    "isFeature",
    "movingState",
    "sourceMap",
    "coasting",
    "ghost",
    "lanePart",
    "nearPass",
    "clipped",
    "icTtcS",
    "icLateralM",
    "wHave",
    "wTrusted",
    "wCourseOk",
    "wTtcS",
    "wCpaM",
    "wOnCourse",
    "wSigmaM",
    "wSpeedMps",
    "egoSpeedMps",
    "egoStationary",
    "ageFrames",
)
FIDX = {n: i for i, n in enumerate(FEATURES)}
NAN = float("nan")

# string columns (U) and their order; every row file has all of them
STR_COLS = ("fold", "split", "className", "label", "group", "source", "role", "urgency", "rMatch", "rVerdict", "rText")
# int8 target columns; -1 = not available (no label / no review)
TARGETS = ("yCollision", "yDanger", "ySpeak", "ySpoken", "cCourse", "cStraight", "rBeep", "rSpeak")


def _f(v: Any) -> float:
    return NAN if v is None else float(v)


# ----------------------------------------------------------------------------------------------------- features


def world_index(frame: dict[str, Any] | None) -> dict[int, dict[str, Any]]:
    """A frame's world tracks by image track id (``imageTracks`` and ``trackId``)."""
    out: dict[int, dict[str, Any]] = {}
    for w in (frame or {}).get("worldTracks") or []:
        ids = list(w.get("imageTracks") or [])
        if w.get("trackId") is not None:
            ids.append(w["trackId"])
        for tid in ids:
            out[int(tid)] = w
    return out


def world_fields(w: dict[str, Any] | None) -> list[float]:
    """(wHave, wTrusted, wCourseOk, wTtcS, wCpaM signed, wOnCourse, wSigmaM, wSpeedMps) of the previous frame's world track of the item
    (``pipeline.glue.world_courses`` reads exactly these: trusted, cpaM and cpaS present; time = ttcS else cpaS; cpaM signed by the side)."""
    if w is None:
        return [0.0, 0.0, 0.0, NAN, NAN, 0.0, NAN, NAN]
    ok = bool(w.get("trusted")) and w.get("cpaM") is not None and w.get("cpaS") is not None
    t = w["ttcS"] if w.get("ttcS") is not None else w.get("cpaS")
    side = w.get("right") or w.get("relHeadingDeg") or 0.0
    cpa = w.get("cpaM")
    signed = NAN if cpa is None else (-float(cpa) if side < 0 else float(cpa))
    return [
        1.0,
        float(bool(w.get("trusted"))),
        float(ok),
        _f(t),
        signed,
        float(bool(w.get("onCourse"))),
        _f(w.get("sigmaM")),
        _f(w.get("speedMps")),
    ]


def image_course(h: dict[str, Any], roles: dict[str, float]) -> tuple[float, float]:
    """``roles.image_course`` on a hazard dict: (time to meet, lateral at the meeting), NaN NaN without a closing mover."""
    c = h.get("closingMps")
    if c is None or c < roles["courseMinClosingMps"] or h.get("distanceM") is None:
        return NAN, NAN
    t = h["distanceM"] / c
    v = h.get("latVelMps")
    side = 0.0
    if v is not None and abs(v) >= roles["lateralVelDeadbandMps"]:
        side = max(-roles["lateralVelMaxMps"], min(roles["lateralVelMaxMps"], v))
    return float(t), float((h.get("lateralM") or 0.0) + side * t)


def rule_speak(h: dict[str, Any], roles: dict[str, float], people: frozenset[str] = PEOPLE, fast: frozenset[str] = FAST) -> bool:
    """``Item.speak`` is not in hazards.json; its only False case is the silent danger of a person closer than
    ``peopleSpeakMinSteps`` on a collision course that does not pass by its own motion (``roles.assign_role``). A rider (fast and people)
    is taken as speaking: its fast-warning branch has no silent form and the two branches cannot be told apart from the output."""
    name = h.get("className") or ""
    silent = (
        h.get("role") == "danger"
        and bool(h.get("collision"))
        and name in people
        and name not in fast
        and (h.get("stepsTo") or 0.0) < roles["peopleSpeakMinSteps"]
        and not h.get("nearPass")
    )
    return not silent


def item_features(h: dict[str, Any], ego: dict[str, Any], w: dict[str, Any] | None, age: int, roles: dict[str, float]) -> list[float]:
    bb = h.get("bbox") or [NAN] * 4
    lat = _f(h.get("lateralM"))
    m = h.get("moving")
    ic = image_course(h, roles)
    grp = h.get("group")
    row = [
        _f(h.get("distanceM")),
        _f(h.get("stepsTo")),
        lat,
        abs(lat),
        _f(h.get("bearingDeg")),
        _f(h.get("closingMps")),
        _f(h.get("latVelMps")),
        _f(h.get("crossMps")),
        _f(h.get("areaFrac")),
        bb[2] - bb[0],
        bb[3] - bb[1],
        _f(h.get("contactY")),
        _f(h.get("depthM")),
        float(grp == "static"),
        float(grp == "moving"),
        float(grp == "feature"),
        -1.0 if m is None else float(bool(m)),
        float(h.get("source") == "map"),
        float(bool(h.get("coasting"))),
        float(bool(h.get("ghost"))),
        float(bool(h.get("lanePart"))),
        float(bool(h.get("nearPass"))),
        float(bb[3] >= 0.999),
        ic[0],
        ic[1],
        *world_fields(w),
        _f(ego.get("speedMps")),
        float(bool(ego.get("stationary"))),
        float(age),
    ]
    assert len(row) == len(FEATURES)
    return row


def spoken_tracks(events: list[dict[str, Any]] | None) -> list[tuple[float, int]]:
    """(t, trackId) of every speech event that has a track."""
    return sorted((float(e["t"]), int(e["trackId"])) for e in events or [] if e.get("type") == "speech" and e.get("trackId") is not None)


def empty_columns() -> dict[str, list[Any]]:
    cols: dict[str, list[Any]] = {"frame": [], "t": [], "track": [], "X": []}
    cols.update({k: [] for k in STR_COLS})
    cols.update({k: [] for k in TARGETS})
    return cols


def doc_rows(
    doc: dict[str, Any],
    events: list[dict[str, Any]] | None,
    fold: str,
    split: str,
    roles: dict[str, float] | None = None,
    course: Any = None,
    cols: dict[str, list[Any]] | None = None,
) -> dict[str, list[Any]]:
    """Append one row per (frame, item) of ``doc`` (``hazards.json``) to ``cols``.

    ``course(track, frame)`` returns ``(cCourse, cStraight)`` in {-1, 0, 1} or None (no label object): see ``course_lookup``.
    ``events``: the run's ``events.json`` list (for ``ySpoken``), or None (then -1)."""
    r = {**ROLES_DEFAULTS, **(roles or {})}
    c = cols if cols is not None else empty_columns()
    frames = doc["frames"]
    spoken = spoken_tracks(events)
    times = [fr["t"] for fr in frames]
    seen: dict[int, int] = {}
    s0 = 0
    for i, fr in enumerate(frames):
        wmap = world_index(frames[i - 1] if i else None)
        lo = fr["t"]
        hi = times[i + 1] if i + 1 < len(times) else lo + 1.0
        while s0 < len(spoken) and spoken[s0][0] < lo - 1e-6:
            s0 += 1
        said = {tid for t, tid in spoken[s0:] if t < hi - 1e-6}
        ego = fr.get("ego") or {}
        for h in fr.get("hazards") or []:
            tid = -1 if h.get("trackId") is None else int(h["trackId"])
            cc = course(tid, i) if course is not None and tid >= 0 else None
            c["frame"].append(i)
            c["t"].append(lo)
            c["track"].append(tid)
            c["X"].append(item_features(h, ego, wmap.get(tid), seen.get(tid, 0), r))
            for k, v in (
                ("fold", fold),
                ("split", split),
                ("className", h.get("className") or ""),
                ("label", h.get("label") or ""),
                ("group", h.get("group") or ""),
                ("source", h.get("source") or ""),
                ("role", h.get("role") or ""),
                ("urgency", h.get("urgency") or ""),
                ("rMatch", ""),
                ("rVerdict", ""),
                ("rText", ""),
            ):
                c[k].append(v)
            c["yCollision"].append(int(bool(h.get("collision"))))
            c["yDanger"].append(int(h.get("role") == "danger"))
            c["ySpeak"].append(int(rule_speak(h, r)))
            c["ySpoken"].append(-1 if events is None else int(tid in said))
            c["cCourse"].append(-1 if cc is None else cc[0])
            c["cStraight"].append(-1 if cc is None else cc[1])
            c["rBeep"].append(-1)
            c["rSpeak"].append(-1)
            if tid >= 0:
                seen[tid] = seen.get(tid, 0) + 1
    return c


def to_arrays(cols: dict[str, list[Any]]) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {
        "frame": np.array(cols["frame"], dtype=np.int32),
        "t": np.array(cols["t"], dtype=np.float64),
        "track": np.array(cols["track"], dtype=np.int32),
        "X": np.array(cols["X"], dtype=np.float32).reshape(-1, len(FEATURES)),
    }
    for k in STR_COLS:
        out[k] = np.array(cols[k], dtype="U64")
    for k in TARGETS:
        out[k] = np.array(cols[k], dtype=np.int8)
    return out


# ----------------------------------------------------------------------------------------------------- course labels


def course_lookup(lab: Any, ref_t: np.ndarray, ref_xy: np.ndarray, cfg: Any = None) -> Any:
    """``(track, frame) -> (course, straight)`` from a ``labels`` file (``track_eval.Labels``) and the reference path.

    -1 where the item maps to no label object, the object is static, or the answer is censored (its 8 s horizon is not covered and no
    course was found); else 0 / 1 (``engine.tracking.course``: ``cValid`` / ``cStraightValid`` mask the censored rows)."""
    from engine.tracking import course as course_mod

    cs = course_mod.build_course(lab.z, ref_t, ref_xy, cfg)
    mover = np.asarray(cs["isMover"], dtype=bool)

    def look(track: int, frame: int) -> tuple[int, int] | None:
        o = lab.obj_of(track, frame)
        if o < 0 or bool(lab.static[o]):
            return None
        r = int(lab.rows_at(np.array([o]), np.array([frame]))[0])
        if r < 0 or not mover[r]:
            return None
        a = int(cs["cCourse"][r]) if bool(cs["cValid"][r]) else -1
        b = int(cs["cStraightCourse"][r]) if bool(cs["cStraightValid"][r]) else -1
        return a, b

    return look


# ----------------------------------------------------------------------------------------------------- reviews


def norm(t: str | None) -> str:
    return re.sub(r"[\d:]+", "#", t or "").replace("step", "").strip()


def _is_beep(e: dict[str, Any]) -> bool:
    return e.get("type") == "beeps" and str(e.get("kind", "")).startswith(SOFT_BEEP_KINDS)


def review_items(meta: dict[str, Any], ticks: list[dict[str, Any]], bads: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The review annotations of a fixture as ``{t, type, text, positive, verdict, trackId}`` (``added`` events are positive)."""
    out: list[dict[str, Any]] = []
    for a, pos in [(x, True) for x in ticks] + [(x, False) for x in bads]:
        e = a.get("event") or {}
        out.append(
            {
                "t": float(a["t"]),
                "type": e.get("type", "speech"),
                "text": e.get("text", ""),
                "positive": pos,
                "verdict": str(a.get("verdict") or "correct"),
                "trackId": e.get("trackId"),
            }
        )
    for a in meta.get("annotations", []):
        if a.get("kind") == "added" and a.get("type", "speech") in ("speech", "beeps"):
            out.append(
                {
                    "t": float(a["t"]),
                    "type": a.get("type", "speech"),
                    "text": a.get("text", ""),
                    "positive": True,
                    "verdict": "added",
                    "trackId": None,
                }
            )
    return out


def _frame_at(times: list[float], t: float, tol: float = 0.5) -> int | None:
    if not times:
        return None
    i = int(np.argmin(np.abs(np.asarray(times) - t)))
    return i if abs(times[i] - t) <= tol else None


def _find_track(frames: list[dict[str, Any]], times: list[float], t: float, track: int, tol: float = 0.5) -> tuple[int, int] | None:
    """(frame, hazard index) of the frame nearest to ``t`` (within ``tol`` s) that has an item of image track ``track``."""
    order = sorted(range(len(times)), key=lambda i: abs(times[i] - t))
    for i in order:
        if abs(times[i] - t) > tol:
            break
        for k, h in enumerate(frames[i].get("hazards") or []):
            if h.get("trackId") == track:
                return i, k
    return None


def _class_item(frame: dict[str, Any], text: str) -> int | None:
    """The hazard whose label / class is named in ``text``, nearest in steps to the number after " in " (or " at N") if any."""
    low = (text or "").lower()
    m = re.search(r"\b(?:in|at)\s+(\d+)\s*(?:steps?)?\s*$", low)
    want = float(m.group(1)) if m else None
    best: tuple[float, int] | None = None
    for k, h in enumerate(frame.get("hazards") or []):
        names = {str(h.get("label") or "").lower(), str(h.get("className") or "").lower()} - {""}
        if not any(n in low for n in names):
            continue
        key = abs((h.get("stepsTo") or 0.0) - want) if want is not None else float(h.get("distanceM") or 0.0)
        if best is None or key < best[0]:
            best = (key, k)
    return None if best is None else best[1]


def map_reviews(
    doc: dict[str, Any], events: list[dict[str, Any]], items: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Map review items to (frame, hazard) rows of a replayed ``doc``.

    Order of matching: (1) ``event``: a replayed event of the same type within 0.7 s with the same words (exact text first) gives the
    track, found in the frame nearest to that event; (2) ``track``: the annotation's own ``trackId`` is an item of the nearest frame that has it (+- 0.5 s);
    (3) ``class`` (positives only): the item whose label / class is named in the text, nearest in steps. An unmatched negative is dropped
    (the rules do not say it, there is nothing to unlearn). Returns the matches and counters."""
    frames = doc["frames"]
    times = [fr["t"] for fr in frames]
    lo, hi = (times[0], times[-1]) if times else (0.0, -1.0)
    stat = {"in": 0, "matched": 0, "event": 0, "track": 0, "class": 0, "dropped": 0}
    out: list[dict[str, Any]] = []
    for it in items:
        if not lo <= it["t"] <= hi:
            continue
        stat["in"] += 1
        ty = it["type"]
        fi = hz = None
        kind = ""
        cands = [e for e in events if (_is_beep(e) if ty == "beeps" else e.get("type") == "speech") and abs(e["t"] - it["t"]) <= 0.7]
        for same in (lambda e: e.get("text") == it["text"], lambda e: norm(e.get("text")) == norm(it["text"])):
            for e in sorted(cands, key=lambda e: abs(e["t"] - it["t"])):
                if not same(e) or e.get("trackId") is None:
                    continue
                found = _find_track(frames, times, e["t"], int(e["trackId"]))
                if found is not None:
                    (fi, hz), kind = found, "event"
                    break
            if kind:
                break
        if not kind and it["trackId"] is not None:
            found = _find_track(frames, times, it["t"], int(it["trackId"]))
            if found is not None:
                (fi, hz), kind = found, "track"
        if not kind and it["positive"]:
            f = _frame_at(times, it["t"])
            k = None if f is None else _class_item(frames[f], it["text"])
            if k is not None:
                fi, hz, kind = f, k, "class"
        if not kind:
            stat["dropped"] += 1
            continue
        stat["matched"] += 1
        stat[kind] += 1
        out.append({"frame": fi, "hazard": hz, "type": ty, "positive": it["positive"], "kind": kind, "verdict": it["verdict"], "text": it["text"]})
    return out, stat


def review_rows(
    doc: dict[str, Any],
    events: list[dict[str, Any]],
    items: list[dict[str, Any]],
    fold: str,
    split: str = "review",
    roles: dict[str, float] | None = None,
) -> tuple[dict[str, list[Any]], dict[str, int]]:
    """The labelled rows of one replayed window: the rows of ``doc_rows`` for the matched (frame, item) pairs only, with ``rBeep`` /
    ``rSpeak`` (+1 / 0), ``rMatch``, ``rVerdict`` and ``rText`` filled. A later annotation of the same slot wins (counted in ``conflicts``)."""
    full = doc_rows(doc, events, fold, split, roles)
    index: dict[tuple[int, int], int] = {}
    n = 0
    for i, fr in enumerate(doc["frames"]):
        for k in range(len(fr.get("hazards") or [])):
            index[(i, k)] = n
            n += 1
    matches, stat = map_reviews(doc, events, items)
    stat["conflicts"] = 0
    chosen: dict[int, dict[str, Any]] = {}
    for m in matches:
        row = index[(m["frame"], m["hazard"])]
        slot = chosen.setdefault(row, {"rBeep": -1, "rSpeak": -1, "kind": m["kind"], "verdict": m["verdict"], "text": m["text"]})
        col = "rBeep" if m["type"] == "beeps" else "rSpeak"
        if slot[col] != -1 and slot[col] != int(m["positive"]):
            stat["conflicts"] += 1
        slot[col] = int(m["positive"])
        slot["kind"], slot["verdict"], slot["text"] = m["kind"], m["verdict"], m["text"]
    out = empty_columns()
    for row in sorted(chosen):
        for k in out:
            out[k].append(full[k][row])
        s = chosen[row]
        out["rBeep"][-1], out["rSpeak"][-1] = s["rBeep"], s["rSpeak"]
        out["rMatch"][-1], out["rVerdict"][-1], out["rText"][-1] = s["kind"], s["verdict"], s["text"][:60]
    return out, stat


def extend(dst: dict[str, list[Any]], src: dict[str, list[Any]]) -> None:
    for k, v in src.items():
        dst[k].extend(v)


# ----------------------------------------------------------------------------------------------------- summaries


def counts(arr: dict[str, np.ndarray]) -> dict[str, Any]:
    """Row counts and, per target, the positives and negatives (-1 = not available is not counted)."""
    out: dict[str, Any] = {"rows": int(len(arr["frame"]))}
    for k in TARGETS:
        v = arr[k]
        pos, neg = int((v == 1).sum()), int((v == 0).sum())
        out[k] = {"pos": pos, "neg": neg, "rate": round(pos / (pos + neg), 4) if pos + neg else None}
    return out


def write_npz(path: Path, arr: dict[str, np.ndarray], meta: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arr, meta=np.array(json.dumps(meta)))
    tmp.replace(path)


def pooled(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]} if parts else {}


# ----------------------------------------------------------------------------------------------------- lab runs


def read_runs(tsv: Path) -> dict[str, str]:
    done: dict[str, str] = {}
    if tsv.exists():
        for line in tsv.read_text().splitlines():
            p = line.split("\t")
            if len(p) >= 3 and p[2].strip() == "done":
                done[p[0]] = p[1]
    return done


def load_events(path: Path) -> list[dict[str, Any]] | None:
    if not path.exists():
        return None
    d = json.loads(path.read_text())
    return list(d["events"] if isinstance(d, dict) else d)


def run_lab(a: argparse.Namespace) -> int:
    import extract_obs
    import track_eval

    runs = read_runs(a.runs_tsv)
    meta_files: dict[str, Any] = {}
    parts: dict[str, list[dict[str, np.ndarray]]] = {}
    for rec in a.rec or sorted(runs):
        if rec not in runs:
            print(f"{rec}: no finished run", file=sys.stderr)
            continue
        dst = a.out / "lab" / f"{rec}.npz"
        cdir = a.runs_dir / runs[rec] / "collisions" / "c1"
        doc = json.loads((cdir / "hazards.json").read_text())
        events = load_events(cdir / "events.json")
        split = extract_obs.split_of(rec)
        lab_path = a.labels_dir / f"{rec}.npz"
        look = None
        if lab_path.exists():
            lab = track_eval.load_labels(lab_path)
            with np.load(a.reference_dir / rec / "reference" / "track.npz") as z:
                ref_t, ref_xy = np.asarray(z["t"], dtype=np.float64), np.asarray(z["xy"], dtype=np.float64)
            look = course_lookup(lab, ref_t, ref_xy)
        arr = to_arrays(doc_rows(doc, events, rec, split, course=look))
        info = {"recording": rec, "runId": runs[rec], "split": split, "labels": look is not None, "events": events is not None,
                "collisionVersion": doc.get("version"), **counts(arr)}
        write_npz(dst, arr, {**info, "rowsVersion": ROWS_VERSION, "features": list(FEATURES)})
        meta_files[rec] = info
        parts.setdefault(split, []).append(arr)
        print(f"{rec}: {info['rows']} rows ({split}), labels {look is not None}", flush=True)
    summary = {s: {"recordings": [r for r, i in meta_files.items() if i["split"] == s], **counts(pooled(p))} for s, p in parts.items()}
    update_manifest(a.out, {"lab": {"files": meta_files, "splits": summary}})
    return 0


# ----------------------------------------------------------------------------------------------------- review fixtures


def run_reviews(a: argparse.Namespace) -> int:
    sys.path.insert(0, str(ROOT / "tools"))
    sys.path.insert(0, str(ROOT))
    import engine.core.paths  # noqa: F401  (load src/engine before tests/ shadows it)

    sys.path.insert(0, str(ROOT / "tests"))
    import collision_score as cs

    names = a.fixture or [n for n in cs.ALL_NAMES if json.loads((cs.FIXTURES / f"{n}.json").read_text()).get("annotations")]
    parts: list[dict[str, np.ndarray]] = []
    per: dict[str, Any] = {}
    for name in names:
        meta = json.loads((cs.FIXTURES / f"{name}.json").read_text())
        npz = np.load(cs.FIXTURES / f"{name}.npz")
        ticks, bads = cs.verdict_events(meta)
        items = review_items(meta, ticks, bads)
        total: dict[str, Any] = {}
        cols = empty_columns()
        for i, _w in enumerate(meta["windows"]):
            doc, evs, _ms = cs.replay_window(meta, npz, i, {})
            c, stat = review_rows(doc, evs, items, name)
            extend(cols, c)
            for k, v in stat.items():
                total[k] = total.get(k, 0) + v
        arr = to_arrays(cols)
        parts.append(arr)
        per[name] = {"annotations": len(items), **total, **counts(arr)}
        print(f"{name}: {per[name]['rows']} rows, {total}", flush=True)
    allrows = pooled(parts)
    write_npz(a.out / "reviews.npz", allrows, {"rowsVersion": ROWS_VERSION, "features": list(FEATURES), "folds": names})
    update_manifest(a.out, {"reviews": {"folds": per, **counts(allrows)}})
    return 0


def update_manifest(out: Path, part: dict[str, Any]) -> None:
    path = out / "manifest.json"
    man: dict[str, Any] = json.loads(path.read_text()) if path.exists() else {}
    man.update({"version": VERSION, "rowsVersion": ROWS_VERSION, "features": list(FEATURES), "targets": list(TARGETS), "stringColumns": list(STR_COLS)})
    man.update(part)
    out.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(man, indent=1) + "\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    lab = sub.add_parser("lab")
    lab.add_argument("--runs-dir", type=Path, default=Path("/debug/lab/runs"))
    lab.add_argument("--runs-tsv", type=Path, default=Path("/decision/runs.tsv"))
    lab.add_argument("--labels-dir", type=Path, default=Path("/decision/labels-v2"))
    lab.add_argument("--reference-dir", type=Path, default=Path("/reference"))
    lab.add_argument("--out", type=Path, default=Path("/decision/rows-v1"))
    lab.add_argument("--rec", nargs="*")
    rv = sub.add_parser("reviews")
    rv.add_argument("--out", type=Path, default=Path("/decision/rows-v1"))
    rv.add_argument("--fixture", nargs="*")
    a = ap.parse_args(argv)
    return run_lab(a) if a.cmd == "lab" else run_reviews(a)


if __name__ == "__main__":
    raise SystemExit(main())
