"""learned/birdseye/build_dataset.py on a tiny synthetic run + reference (v26.4.5, S1)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))

import build_dataset as bd  # noqa: E402

from engine import birdseye  # noqa: E402
from engine.worldmap import load_config  # noqa: E402

N, DT, SIZE = 12, 1 / 6, 200


def make_run(root: Path, rec: str, run_id: str = "r1") -> tuple[Path, Path, Path]:
    cfg = load_config()
    names = [cfg["classes"]["surface"][0], cfg["classes"]["object"][0]]
    run_dir = root / "runs" / run_id
    cdir = run_dir / "collisions" / "c1"
    cdir.mkdir(parents=True)
    (run_dir / "run.json").write_text(
        json.dumps(
            {
                "id": run_id,
                "request": {"recording": rec, "start": 0.0, "end": 2.0},
                "classNames": names,
                "side": "center",
                "orientation": "landscape",
                "srcW": 2704,
                "srcH": 1520,
            }
        )
    )
    (cdir / "collision.json").write_text(json.dumps({"overrides": {}}))
    rng = np.random.default_rng(1)
    classes = rng.integers(0, 2, (N, SIZE, SIZE)).astype(np.uint8)
    pose = np.zeros((N, 3))
    pose[:, 1] = np.arange(N) * DT * 1.4
    np.savez_compressed(
        cdir / "worldmap.npz",
        classes=classes,
        conf=rng.integers(0, 256, (N, SIZE, SIZE)).astype(np.uint8),
        surface=np.where(classes == 0, 0, 255).astype(np.uint8),
        object=np.where(classes == 1, 1, 255).astype(np.uint8),
        t=np.arange(N) * DT,
        pose=pose,
        cellM=0.1,
        origin=np.array([100, 200]),
    )
    lib = root / "lib"
    rdir = lib / rec / "reference"
    rdir.mkdir(parents=True)
    # reference keyframes at 2 fps over 0-2.5 s (the last two lie past the world map's last frame at 1.83 s + 0.5 s)
    t = np.arange(6) * 0.5
    np.savez_compressed(
        rdir / "track.npz", t=t, xy=np.stack([t * 1.4, np.zeros_like(t)], 1), headingDeg=np.zeros_like(t)
    )
    kind = np.full((400, 600), 255, np.uint8)
    kind[:, :300] = 1
    kind[190:210, 100:120] = 2
    np.savez_compressed(
        rdir / "hindsight.npz", kind=kind, rangeM=np.zeros_like(kind, np.float16), x0=-5.0, y0=-20.0, cellM=0.1
    )
    return run_dir, lib / rec, lib


def test_build_shard_shapes(tmp_path: Path) -> None:
    run_dir, lib_rec, _ = make_run(tmp_path, "Chest-center-0001")
    a = bd.build_shard(run_dir, lib_rec, "Chest-center-0001")
    assert a is not None
    n = a["x"].shape[0]
    assert n == 5  # keyframes 0 .. 2.0 s inside the range with a frame within 0.5 s: t = 0, .5, 1, 1.5, 2.0
    assert a["x"].shape == (n, birdseye.N_STORED, SIZE, SIZE) and a["x"].dtype == np.uint8
    assert a["y"].shape == (n, SIZE, SIZE) and a["y"].dtype == np.uint8
    assert set(np.unique(a["y"])) <= {1, 2, 255} and (a["y"] == 2).any() and (a["y"] == 1).any()
    assert a["t"].shape == (n,) and np.all(np.abs(a["wmT"] - a["t"]) <= bd.MATCH_S)
    meta = json.loads(str(a["meta"]))
    assert meta["recording"] == "Chest-center-0001" and meta["runId"] == "r1" and meta["cid"] == "c1"
    assert meta["mount"] == "center" and meta["srcW"] == 2704 and meta["split"] == "train"
    # the stored current-frame channels are the quantised stack
    cfg = load_config()
    lut = birdseye.kind_lut(json.loads((run_dir / "run.json").read_text())["classNames"], cfg)
    with np.load(run_dir / "collisions" / "c1" / "worldmap.npz") as z:
        wm = {k: z[k] for k in z.files}
    i = int(np.argmin(np.abs(wm["t"] - a["wmT"][2])))
    want = birdseye.quantize(birdseye.stack_frames(wm, i, lut=lut))
    assert np.array_equal(a["x"][2], want)


def test_build_all_manifest_and_split(tmp_path: Path) -> None:
    _, _, lib = make_run(tmp_path, "Head-center-0002")
    tsv = tmp_path / "runs.tsv"
    tsv.write_text("Head-center-0002\tr1\tdone\nHead-center-0009\tr9\tfailed\n")
    out = tmp_path / "ds"
    runs = bd.read_runs(tsv)
    assert runs == {"Head-center-0002": "r1"}
    built = bd.build_all(out, tmp_path / "runs", lib, runs, log=lambda *_: None)
    assert built == ["Head-center-0002"]
    assert bd.build_all(out, tmp_path / "runs", lib, runs, log=lambda *_: None) == []  # kept
    man = bd.write_manifest(out, lib)
    assert man["split"]["excluded"] == ["Head-center-0002"] and man["split"]["train"] == []
    assert man["shards"][0]["flag"] == "suspect scale" and man["keyframes"]["excluded"] == 5
    assert man["inputChannels"] == 20 and (out / "manifest.json").exists()
    share = man["shards"][0]["labelShare"]
    assert abs(sum(share.values()) - 1.0) < 1e-3


def test_split_rule() -> None:
    assert bd.split_of("Chest-center-0004") == "test" and bd.split_of("Head-center-0001") == "test"
    assert bd.split_of("Chest-center-0003") == "val" and bd.split_of("Head-center-0005") == "val"
    assert bd.split_of("Head-center-0002") == "excluded" and bd.split_of("Head-center-0007") == "train"


def test_main_cli(tmp_path: Path) -> None:
    _, _, lib = make_run(tmp_path, "Chest-center-0001")
    (tmp_path / "runs.tsv").write_text("Chest-center-0001\tr1\tdone\n")
    args: Any = [
        "--out",
        str(tmp_path / "o"),
        "--runs-dir",
        str(tmp_path / "runs"),
        "--library",
        str(lib),
        "--runs-tsv",
        str(tmp_path / "runs.tsv"),
    ]
    assert bd.main(args) == 0
    z = np.load(tmp_path / "o" / "Chest-center-0001.npz")
    assert z["x"].shape[1:] == (18, SIZE, SIZE)
