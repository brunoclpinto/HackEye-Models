"""learned/decision/fold_eval.py (v26.4.8): the per-fold weights path override replays a fixture under ``learned`` and ``rule`` and
the totals add up; a missing weights file is an error, not a silent rule fallback."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(os.environ.get("HACKEYE_RND", "/rnd"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))  # tests.engine.decision.test_head (HackEye test helpers)

import fold_eval as fe  # noqa: E402

from tests.engine.decision.test_head import weights  # noqa: E402


def test_fold_eval_one_fixture(tmp_path: Path) -> None:
    name = "chest0004_review7"
    wdir = tmp_path / "w"
    wdir.mkdir()
    weights(wdir / f"fold-{name}.pt", beep=-10.0, speak=10.0)  # never beeps
    out = tmp_path / "o.json"
    assert fe.main(["--weights-dir", str(wdir), "--fixture", name, "--json", str(out)]) == 0
    res = json.loads(out.read_text())
    rule, learned = res[name]["rule"], res[name]["learned"]
    assert rule["n"] == learned["n"] > 0 and rule["bp"] > 0 and learned["bp"] == 0
    assert res["pooled"]["rule"] == rule and res["gate"]["saidNotHigher"] in (True, False)


def test_missing_weights_raise(tmp_path: Path) -> None:
    with pytest.raises((OSError, FileNotFoundError)):
        fe.run_fold("chest0004_review7", tmp_path / "nope.pt")
