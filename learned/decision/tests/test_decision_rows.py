"""learned/decision/extract_rows.py on a hand-made hazards doc (v26.4.8 S1): features, the previous frame's world track, targets, review mapping."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import extract_rows as er  # noqa: E402

NAN = float("nan")


def hz(track: int, cls: str = "person", **kw: Any) -> dict[str, Any]:
    d: dict[str, Any] = {
        "trackId": track,
        "className": cls,
        "label": cls,
        "group": "moving" if cls in ("person", "vehicle", "rider") else "static",
        "role": "none",
        "moving": True,
        "bbox": [0.4, 0.3, 0.5, 0.9],
        "contactY": 0.9,
        "bearingDeg": 5.0,
        "distanceM": 6.0,
        "lateralM": 0.5,
        "stepsTo": 8.6,
        "closingMps": 1.5,
        "urgency": "none",
        "areaFrac": 0.02,
        "collision": False,
        "latVelMps": 0.0,
        "crossMps": 0.1,
        "source": "image",
    }
    d.update(kw)
    return d


def wt(tracks: list[int], **kw: Any) -> dict[str, Any]:
    d: dict[str, Any] = {
        "id": "W1",
        "imageTracks": tracks,
        "trackId": tracks[0],
        "trusted": True,
        "cpaM": 0.4,
        "cpaS": 3.0,
        "ttcS": None,
        "right": -0.5,
        "onCourse": True,
        "sigmaM": 0.2,
        "speedMps": 1.3,
    }
    d.update(kw)
    return d


def frame(t: float, hazards: list[dict[str, Any]], wts: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {"t": t, "hazards": hazards, "worldTracks": wts or [], "ego": {"speedMps": 1.1, "stationary": False}}


def doc() -> dict[str, Any]:
    return {
        "frames": [
            frame(0.0, [hz(1, collision=True, role="danger", stepsTo=3.0), hz(2, "pole")], [wt([1])]),
            frame(0.2, [hz(1, collision=True, role="danger", stepsTo=3.0, nearPass=True), hz(2, "pole")], [wt([1], trusted=False)]),
            frame(0.4, [hz(1, "vehicle", distanceM=10.0, closingMps=2.0, latVelMps=-3.0, lateralM=3.0)], []),
        ]
    }


def col(arr: dict[str, np.ndarray], name: str) -> np.ndarray:
    return arr["X"][:, er.FIDX[name]]


def test_one_row_per_frame_item_and_columns() -> None:
    arr = er.to_arrays(er.doc_rows(doc(), None, "recA", "train"))
    assert len(arr["frame"]) == 5
    assert arr["X"].shape == (5, len(er.FEATURES))
    assert arr["X"].dtype == np.float32
    assert list(arr["frame"]) == [0, 0, 1, 1, 2]
    assert set(arr["fold"]) == {"recA"} and set(arr["split"]) == {"train"}
    assert len(er.FIDX) == len(er.FEATURES)
    assert all(arr[k].dtype == np.int8 for k in er.TARGETS)


def test_features_of_an_item() -> None:
    arr = er.to_arrays(er.doc_rows(doc(), None, "r", "train"))
    assert col(arr, "distanceM")[0] == 6.0 and col(arr, "steps")[0] == np.float32(3.0)
    assert col(arr, "isMoving")[0] == 1 and col(arr, "isStatic")[0] == 0 and col(arr, "isStatic")[1] == 1
    assert np.isclose(col(arr, "bboxW")[0], 0.1) and np.isclose(col(arr, "bboxH")[0], 0.6)
    assert col(arr, "egoSpeedMps")[0] == np.float32(1.1)
    assert np.isnan(col(arr, "depthM")[0])
    # image course: 6 m at 1.5 m/s closing -> 4 s, no sideways speed -> lateral stays 0.5
    assert np.isclose(col(arr, "icTtcS")[0], 4.0) and np.isclose(col(arr, "icLateralM")[0], 0.5)
    # the pole has a closing speed too (a static item still gets the number); a vehicle's sideways speed counts above the dead band
    assert np.isclose(col(arr, "icLateralM")[4], 3.0 + -3.0 * 5.0)
    assert list(col(arr, "ageFrames")[[0, 2, 4]]) == [0, 1, 2]  # track 1 seen 0, 1, 2 frames before


def test_world_fields_come_from_the_previous_frame() -> None:
    arr = er.to_arrays(er.doc_rows(doc(), None, "r", "train"))
    assert col(arr, "wHave")[0] == 0  # frame 0 has no previous frame
    assert col(arr, "wHave")[1] == 0  # the pole has no world track
    assert col(arr, "wHave")[2] == 1 and col(arr, "wTrusted")[2] == 1 and col(arr, "wCourseOk")[2] == 1
    assert col(arr, "wTtcS")[2] == 3.0  # ttcS is None -> cpaS
    assert col(arr, "wCpaM")[2] == np.float32(-0.4)  # the item is on the left (right < 0): signed
    assert col(arr, "wOnCourse")[2] == 1 and np.isclose(col(arr, "wSigmaM")[2], 0.2)
    # frame 2 reads frame 1's world track, which is not trusted: present but not usable as a course
    assert col(arr, "wHave")[4] == 1 and col(arr, "wTrusted")[4] == 0 and col(arr, "wCourseOk")[4] == 0


def test_world_fields_match_the_glue() -> None:
    from engine.pipeline import glue

    rows = [wt([7], right=-0.2, ttcS=2.5), wt([8], trusted=False), wt([9], cpaM=None)]
    ref = glue.world_courses(rows)
    for tid, row in ((7, rows[0]), (8, rows[1]), (9, rows[2])):
        f = er.world_fields(row)
        if tid in ref:
            assert f[2] == 1 and f[3] == ref[tid][0] and f[4] == ref[tid][1] and f[5] == float(ref[tid][2])
        else:
            assert f[2] == 0


def test_rule_targets() -> None:
    d = doc()
    ev = [{"type": "speech", "t": 0.25, "trackId": 2, "text": "pole at 12 in 6"}, {"type": "beeps", "t": 0.0, "trackId": 1}]
    arr = er.to_arrays(er.doc_rows(d, ev, "r", "train"))
    assert list(arr["yCollision"]) == [1, 0, 1, 0, 0]
    assert list(arr["yDanger"]) == [1, 0, 1, 0, 0]
    # a person closer than 4.5 steps on course is a silent danger (speak False), unless it passes by its own motion (frame 1) ...
    assert list(arr["ySpeak"]) == [0, 1, 1, 1, 1]
    # ... speech events: track 2 spoke inside [0.2, 0.4); beeps are not speech
    assert list(arr["ySpoken"]) == [0, 0, 0, 1, 0]
    assert list(er.to_arrays(er.doc_rows(d, None, "r", "train"))["ySpoken"]) == [-1] * 5
    assert list(arr["rBeep"]) == [-1] * 5


def test_rider_is_never_silent() -> None:
    h = hz(3, "rider", role="danger", collision=True, stepsTo=2.0)
    assert er.rule_speak(h, er.ROLES_DEFAULTS) is True
    assert er.rule_speak(hz(3, "person", role="danger", collision=True, stepsTo=2.0), er.ROLES_DEFAULTS) is False
    assert er.rule_speak(hz(3, "person", role="danger", collision=True, stepsTo=6.0), er.ROLES_DEFAULTS) is True


class FakeLabels:
    """Two label objects: 0 a mover with a course at frame 0 (censored at frame 1), 1 a static."""

    static = np.array([False, True])
    z: dict[str, Any] = {}

    def obj_of(self, track: int, frame: int) -> int:
        return {1: 0, 2: 1}.get(track, -1)

    def rows_at(self, obj: np.ndarray, frame: np.ndarray) -> np.ndarray:
        return np.array([int(frame[0])]) if int(obj[0]) == 0 and int(frame[0]) < 2 else np.array([-1])


def test_course_columns_and_censoring(monkeypatch: Any) -> None:
    from engine.tracking import course as course_mod

    cs = {
        "isMover": np.array([True, True]),
        "cCourse": np.array([True, False]),
        "cValid": np.array([True, False]),
        "cStraightCourse": np.array([False, False]),
        "cStraightValid": np.array([True, True]),
    }
    monkeypatch.setattr(course_mod, "build_course", lambda *a, **k: cs)
    look = er.course_lookup(FakeLabels(), np.zeros(2), np.zeros((2, 2)))
    assert look(1, 0) == (1, 0)
    assert look(1, 1) == (-1, 0)  # censored real truth, valid straight truth
    assert look(2, 0) is None  # static object
    assert look(9, 0) is None  # no label object
    arr = er.to_arrays(er.doc_rows(doc(), None, "r", "train", course=look))
    assert list(arr["cCourse"]) == [1, -1, -1, -1, -1]
    assert list(arr["cStraight"]) == [0, -1, 0, -1, -1]


# ---------------------------------------------------------------------------------------------------- reviews


def review_doc() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    frames = [
        frame(1.0, [hz(10, "person", stepsTo=8.0), hz(11, "pole", stepsTo=5.0)]),
        frame(1.2, [hz(10, "person", stepsTo=7.5), hz(11, "pole", stepsTo=4.8)]),
        frame(1.4, [hz(12, "vehicle", stepsTo=9.0), hz(10, "person", stepsTo=7.0)]),
    ]
    events = [
        {"type": "speech", "t": 1.2, "trackId": 10, "text": "person at 12 in 8"},
        {"type": "speech", "t": 1.4, "trackId": 12, "text": "vehicle approaching in 9"},
        {"type": "beeps", "t": 1.2, "kind": "collision-left", "trackId": 11, "text": "beeps · left · pole at 12 · 5 steps"},
    ]
    return {"frames": frames}, events


def test_review_mapping_kinds_and_labels() -> None:
    d, ev = review_doc()
    items = [
        {"t": 1.2, "type": "speech", "text": "person at 12 in 8", "positive": True, "verdict": "correct", "trackId": 99},  # event match (old track id)
        {"t": 1.4, "type": "speech", "text": "vehicle approaching in 4", "positive": False, "verdict": "remove", "trackId": 12},  # same words, steps differ
        {"t": 1.0, "type": "speech", "text": "pole at 12 in 5", "positive": False, "verdict": "incorrect", "trackId": 11},  # track match
        {"t": 1.21, "type": "speech", "text": "Person static at 12 in 7", "positive": True, "verdict": "added", "trackId": None},  # class match
        {"t": 1.2, "type": "beeps", "text": "beeps · left · pole at 12 · 5 steps", "positive": True, "verdict": "correct", "trackId": 55},
        {"t": 1.0, "type": "speech", "text": "bench at 1 in 3", "positive": False, "verdict": "remove", "trackId": 77},  # unmatched negative: dropped
        {"t": 50.0, "type": "speech", "text": "other window", "positive": True, "verdict": "correct", "trackId": 10},  # outside the window
    ]
    cols, stat = er.review_rows(d, ev, items, "fx_review1")
    arr = er.to_arrays(cols)
    assert stat["in"] == 6 and stat["matched"] == 5 and stat["dropped"] == 1
    assert (stat["event"], stat["track"], stat["class"]) == (3, 1, 1)
    assert set(arr["fold"]) == {"fx_review1"}
    by = {(int(f), int(t)): (int(s), int(b), str(m), str(v)) for f, t, s, b, m, v in zip(arr["frame"], arr["track"], arr["rSpeak"], arr["rBeep"], arr["rMatch"], arr["rVerdict"], strict=True)}
    # the added person at 1.21 s maps to the nearest frame (1.2 s), item 10 (7.5 steps is closest to 7) and shares the row with the event-matched tick
    assert by[(1, 10)][0] == 1
    assert by[(2, 12)][0] == 0 and by[(2, 12)][2] == "event"  # remove -> negative, matched on the replayed event's words
    assert by[(0, 11)][0] == 0 and by[(0, 11)][2] == "track"
    assert by[(1, 11)][1] == 1  # beep tick -> positive beep, speak untouched
    assert by[(1, 11)][0] == -1
    assert len(arr["frame"]) == 4
    assert stat["conflicts"] == 0


def test_review_conflict_counted() -> None:
    d, ev = review_doc()
    items = [
        {"t": 1.2, "type": "speech", "text": "person at 12 in 8", "positive": True, "verdict": "correct", "trackId": 10},
        {"t": 1.2, "type": "speech", "text": "person at 12 in 8", "positive": False, "verdict": "remove", "trackId": 10},
    ]
    cols, stat = er.review_rows(d, ev, items, "f")
    assert stat["conflicts"] == 1
    assert list(er.to_arrays(cols)["rSpeak"]) == [0]


def test_review_items_from_a_fixture_meta() -> None:
    meta = {
        "annotations": [
            {"kind": "verdict", "verdict": "correct", "t": 1.0, "event": {"type": "speech", "text": "a", "trackId": 3}},
            {"kind": "added", "t": 2.0, "text": "Person static at 12 in 9", "type": "speech"},
            {"kind": "note", "t": 3.0},
        ]
    }
    ticks = [meta["annotations"][0]]
    bads = [{"t": 4.0, "verdict": "remove", "event": {"type": "beeps", "text": "b"}}]
    items = er.review_items(meta, ticks, bads)
    assert [(i["verdict"], i["positive"], i["type"]) for i in items] == [("correct", True, "speech"), ("remove", False, "beeps"), ("added", True, "speech")]


def test_counts_and_rates() -> None:
    arr = er.to_arrays(er.doc_rows(doc(), None, "r", "train"))
    c = er.counts(arr)
    assert c["rows"] == 5 and c["yCollision"] == {"pos": 2, "neg": 3, "rate": 0.4}
    assert c["rBeep"]["pos"] == 0 and c["rBeep"]["rate"] is None
