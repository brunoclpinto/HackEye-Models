# Decision head (v26.4.8, stage 6)

v26.4.7 showed that the beep is decided in `roles.assign_role` (distance, steps, group and course together), so swapping one signal does not reach it. A learned head can weigh all of them, the
world-track course included, and learn from the user's reviews. It starts as a distillation of today's rules and is fine-tuned on the reviewed fixtures; the Lab has a **Retrain** step.

- **Release:** `../../models/Decision-HackEye26.4.8.pt` (33 KB) with `-distilled.pt` (the distilled base the Retrain fine-tunes from), `-replay.npz` (the rehearsal sample) and `-report.json`. Shipped in HackEye **v26.4.8**
  (renamed from `Decision-HackEye26.4*` in v26.4.10).
- **What it is:** an MLP `72 -> 64 -> 32 -> 3` (6,851 parameters): outputs beep, speak and course (auxiliary). Input = 36 raw feature columns of `rows-v1` (each standardised with the training mean / std, NaN = the mean, clipped to +-6) plus 36 missing flags.
  Release thresholds: beep 0.35, speak 0.40. The file is a pickle-free **numpy archive under the `.pt` name** (the engine uses numpy only).
- **In HackEye:** `engine.decision` (`features.py`, `head.py`, `fit.py`, `runtime.py`; and, since v26.4.10, `tuning.py`, the fine-tune recipe shared with the Lab's Retrain). Config `collision.json` `decision` group: `model` `rule` (default) | `learned`,
  `weights` (default `/hackeye-models/Decision-HackEye26.4.8.pt`), `thresholds` (0 = the weights' own); env `HACKEYE_DECISION_WEIGHTS`. Under `learned` it overrides `Item.collision` and `Item.speak` of the items whose rule role is `danger`,
  after `assign_role`; role and urgency stay, so it can silence a danger but never create one. Missing weights fall back to `rule` (reason in `hazards.json` `decisionSettings.fallback`). `rule` is byte-identical.
  Lab: `GET /api/decision`, `POST /api/decision/retrain` (CPU job: rebuilds the review rows from the fixtures plus the Lab's current verdicts, fine-tunes from the distilled weights, writes `LAB_DIR/decision/Decision-<stamp>.pt`, activates nothing),
  and the **Retrain** button in the review panel. **The Lab's Retrain imports `learned/decision/extract_rows.py` and the modules it needs from `learned/tracking/` from this repo** (mounted read-only at `/hackeye-models-repo`, both dirs put on `sys.path`) and
  `tuning` from the engine; keep `extract_rows` importable that way (same module names, `track_eval` found in the sibling `tracking/`).

## Steps taken
1. **S0 data runs (Opus, 2026-11-30).** One Lab run per library recording (19, as v26.4.5; `birdseye/runs_batch.sh` with the output dir pointed at `decision/`), about 4 h GPU. Chest-center-0004 at the user's 1.20 m camera height (its reference was rebuilt first); its track labels rebuilt from the new obs (`labels-v2`).
2. **S1 rows and labels (W1).** `extract_rows.py` writes one row per (frame, item) of a collision run's `hazards.json` plus the item's world-track fields from the previous frame, with the rules' targets (`yCollision`, `yDanger`, `ySpeak`; `ySpoken` = an actual speech event) and the course label (v26.4.6 labels). `lab` = per-recording rows from the S0 runs; `reviews` = the 11 reviewed fixtures replayed under `rule`
   (`tools/collision_score.py` in HackEye), their verdicts mapped onto items (matching by `event`, `track` or `class`; a negative that finds no item is dropped). `prep` rebuilds `obs-v2` and `labels-v2` through `learned/tracking/{extract,labels}.sh`.
   Deviations: `Item.speak` is not in `hazards.json` (`ySpeak` is derived: 0 only for the silent danger, person / animal, `steps < 4.5`, no `nearPass`); course labels exist only for movers with a label object (1,462 of 44,976 Chest-0004 rows).
3. **S2 the head, training, the pass (W2).** `train.py` (GPU container): distillation (torch) on the train recordings' danger rows (rules' beep + speak targets, the course label as an auxiliary loss at half weight, best epoch on val), then leave-one-fixture-out numpy fine-tunes (`tuning.py`: masked weighted BCE, Adam, L2-SP, rehearsal sample),
   a final model on all folds, thresholds from val + the training folds only. `fold_eval.py` replays each reviewed fixture under `rule` and `learned` with that fixture's own fold weights (path override via `HACKEYE_DECISION_WEIGHTS`), counts like `course_fixtures.py` and prints the gate's three conditions.
   Only danger items are decided (so the training rows are danger rows only); an item the head silences keeps `urgency: final`; the pass reads one frame of world-track lag.
4. **E3 training on the real rows.** `run.sh --gpu train.py --out /decision/runs/d1`: distillation on 12,234 train / 1,620 val danger rows, 30 epochs, best epoch 30 (val loss 0.0542); val beep F1 vs the rules 0.915, speak F1 0.998; 9 folds + final (4929_review1 / _review2 have no review rows, so `final.pt` scores them, never trained on them).
5. **E4 test-clip A/B and gate (Opus).** Gotcha: the first c2 re-runs were byte-identical to c1 because the Lab had started before the decision code landed (the engine is imported once at Lab start): the A/B was redone as c3 after a restart.
6. **v26.4.10:** moved here; `tuning.py` became `engine.decision.tuning`.

## Results
Distillation on val: beep F1 vs the rules 0.915 (rule rate 0.285, learned 0.312), speak F1 0.998 (rule rate 0.990, learned 0.994). Review-row level, pooled held-out: beep kept 116 of 122 (rule 121), wrong still said 9 (rule 9).

Review fixtures (11, held-out folds, `fold_eval.py`, pooled): **rule** 283 speech / 290 beeps, 170 of 308 correct ticks kept, 136 exact, 67 wrong, 3 still said; **learned** 293 / 296, **159** kept, 124 exact, 67 wrong, 3 still said (the loss is mostly chest0004_review11: 96 -> 88).

Test clips (the S0 runs, 736p, 6 fps; c1 `rule` vs c3 `learned`; the pass's beep decision against `labels-v2`, real truth):

| Clip | Arm | Speech / beeps | P / R / F1 per frame | Episodes hit | False beep runs per min |
|---|---|---|---|---|---|
| Chest-center-0004 0-454 s (1.20 m, 24 true episodes) | rule | 92 / 202 | 0.31 / 0.05 / 0.09 | 6 / 24 | 0.79 |
| Chest-center-0004 0-454 s | learned | 98 / 187 | 0.28 / 0.06 / 0.10 | 6 / 24 | **1.45** |
| Head-center-0001 0-532 s | rule | 67 / 44 | no true episode | 0 / 0 | 0.34 |
| Head-center-0001 0-532 s | learned | 68 / 46 | no true episode | 0 / 0 | **0.56** |

**Gate (set before training): fails on all three parts.** Rules: fixtures: correct ticks kept >= 170, wrong still said <= 3, one strictly better; Chest-0004: episodes hit >= rule's and false beep runs per min <= rule's + 0.2; Head-0001: false runs <= rule's + 0.2.
Result: 159 < 170 kept, wrong equal (nothing strictly better); Chest-0004 false runs +0.66; Head-0001 +0.22. `decision.model` stays `rule`; `learned` ships selectable; no rule is retired.

## How to rebuild, train, evaluate
Data in `~/media/hackeye-models/learned/decision` (`/decision`); the Lab runs listed in `decision/runs.tsv` must exist under HackEye `debug/lab/runs` (else redo S0 with `birdseye/runs_batch.sh`).
```bash
learned/decision/extract_rows.sh prep                 # obs-v2 + labels-v2 for the runs in decision/runs.tsv (uses learned/tracking/{extract,labels}.sh)
learned/decision/extract_rows.sh lab                  # rows-v1/lab/<rec>.npz
learned/decision/extract_rows.sh reviews              # rows-v1/reviews.npz from the review fixtures (replayed under rule)
learned/decision/extract_rows.sh all                  # prep + lab + reviews
learned/decision/run.sh --gpu train.py --out /decision/runs/d1 [--rows /decision/rows-v1] [--epochs 30] [--release /hackeye-models/Decision-HackEye<version>.pt]   # default outputs: /decision/runs/d1/Decision.pt (+ -distilled, -replay, -report)
learned/decision/run.sh fold_eval.py --weights-dir /decision/runs/d1 --json /decision/runs/d1/fold_eval.json      # ~10 min, CPU
```
A/B on the test clips: Lab collision re-run of the S0 runs, c1 default (`rule`), c2 with overrides `{"collision": {"decision.model": "learned", "decision.weights": "/hackeye-models/Decision-HackEye26.4.8.pt"}}`, scored with HackEye's `tools/course/course_eval.sh` (`--hazards <c1 dir> / <c2 dir> --labels <labels-v2 file>`).
Restart the Lab after any engine change before the A/B. Outside the Lab: `HACKEYE_DECISION_WEIGHTS=<path>` + override `decision.model=learned`.
A plain run never touches `models/`: it writes `<out>/Decision.pt` (+ `-distilled.pt`, `-replay.npz`, `-report.json`) next to the run's other outputs. **Releasing a retrain:** pick the HackEye version it ships in and pass `--release /hackeye-models/Decision-HackEye<version>.pt` (e.g. `Decision-HackEye26.4.11.pt`); it refuses if that file already exists. Then: `Decision-HackEye<the HackEye version it ships in>.pt` (+ the same `-distilled.pt`, `-replay.npz`, `-report.json` suffixes), committed in `models/`, and HackEye's `decision.weights` default updated.
Tests: `learned/test.sh decision` (21; `test_decision_fold_eval` uses HackEye's `tests/engine/decision/test_head.py` helper from `/rnd/tests`).

## Known issues (v26.4.8)
1. **The reviews are too one-sided to teach a silence:** 92 % of the review rows are "correct" (337 rows from 391 in-window annotations; only 27 of the 67 wrong verdicts still map to an item the rules say today). The 3 wrong-said items (chest0004_review10) do not move and the fine-tune mainly costs correct ticks. More wrong (x) reviews, or reviews of the learned arm, are what Retrain needs.
2. **Distillation is close but not exact** (beep rate 0.312 vs 0.285): the difference shows up as short extra beep runs off the true course.
3. **Only danger items are decided:** the head cannot add a beep for an item the rules gave a context role, so it cannot raise the episode recall (6 / 24); the world `onCourse` signal of v26.4.7 (11 / 21) is only usable to silence.
4. Two fixtures (4929_review1 / _review2) have no review rows and are scored with the final model (never trained on them).
5. A review row's matching is partly a guess (113 of 344 matches are `class` guesses); the reviewed events come from v26.1.x runs, so track ids rarely carry over.
6. A row feature added later needs a retrain (a layout mismatch fails the load and the pass falls back to `rule`).

## Where the outputs are
`~/media/hackeye-models/learned/decision/`: `obs-v2/`, `labels-v2/`, `rows-v1/` (+ manifest), `runs/d1/` (`distilled.pt`, `final.pt`, `fold-<fixture>.pt`, `report.json`, `fold_eval.json`), `runs.tsv`, `runs.log`, `rows.log`, `train-d1.log`.
