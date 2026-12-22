# HKM26.1 D0 results, second pass (2026-12-20): attitude fix, travel gate, long-baseline gate

Code: [`../../depth/`](../../depth/) (README: what / how). Config: `learned/depth/config.json`. Data: `~/media/hackeye-models/learned/depth/`. Nothing is committed.
This replaces the first-pass verdict. 0021 is reported and was not used for any choice.

## Final step: per-frame curation of the tier-2 labels (2026-12-20)

Instead of fixing the pose further, every frame gets a validity score and tier-2 (accumulated) labels are kept only on valid frames; frames that fail keep their direct (tier 1) labels.
`build_labels.py curate`, `accumulate.stage_curate`, thresholds in `config.json` `curate`, identical for all four recordings.

- **Score.** Every 3rd frame: the map of the sources at least 3 s away is rendered into it and compared with its own LiDAR at 2-8 m, split into non-floor pixels (more than 0.3 m above the frame's ground)
  and floor pixels. A frame's score pools the scored frames within +-1 s (a frame with few non-floor pixels borrows its neighbours', an episode is removed whole).
- **Rule.** Valid when the pooled non-floor median |AbsRel| <= 3 % and p90 <= 10 %. Where the +-1 s window holds fewer than 300 non-floor pixels the floor pixels decide with the same limits
  (54-88 % of the frames: non-floor pixels at a 3 s baseline are scarce). A frame with neither (36 % of 0014: standing, no 2-8 m pixels from 3 s sources) counts as invalid.
- **Written** into every label block: `valid` (bool per frame), `score_nf_median`, `score_nf_p90`, `score_fl_median`, `score_fl_p90`, `score_n_struct_px`; the tier-2 pixels of invalid frames are zeroed
  (depth, tier, views, meas, sig). Also `labels/validity.npz` / `validity.json`. The un-curated labels are regenerated with `accumulate` (then `curate`).
- **The thresholds are the coordinator's** (3 % / 10 %); nothing was tuned on 0021.

### After per-frame curation (tier-2 labels kept only on valid frames; direct labels always kept)

| Recording | Frames kept | Tier-2 kept (all / 10-20 m / 20-30 m) | Floor-decided frames | Original gate median / p90 (%) | Gate (b) median / p90 (%) [pixels] | Gate (a) median [95 % CI] (travel gate) |
|---|---|---|---|---|---|---|
| 0014 | 50.66 % | 48.48 / 52.87 / 55.90 % | 54.37 % | 0.92 / 3.26 (pass) | 0.81 / 3.01 [29625] (pass) | 1.041 [1.022, 1.061] (pass); residual bias 0.41 m at 10 m, 0.82 m at 20 m |
| 0018 | 75.00 % | 72.40 / 77.97 / 78.07 % | 88.11 % | 0.98 / 3.02 (pass) | 2.49 / 4.94 [5092] (pass) | 0.946 [0.933, 1.019] (pass); residual bias 0.54 m at 10 m, 1.09 m at 20 m |
| 0019 | 95.31 % | 95.14 / 98.18 / 99.71 % | 88.15 % | 0.70 / 2.08 (pass) | 2.18 / 5.56 [6329] (pass) | 1.020 [1.020, 1.020] (pass); residual bias 0.20 m at 10 m, 0.40 m at 20 m |
| 0021 | 59.82 % | 56.15 / 63.29 / 65.09 % | 77.91 % | 0.75 / 2.66 (pass) | 1.07 / 2.99 [45189] (pass) | 1.006 [0.937, 1.009] (pass); residual bias 0.06 m at 10 m, 0.12 m at 20 m |

Caveats of the curated numbers:

- **They are partly circular.** The validity score and gates "original" and (b) compare the same kind of render with the same LiDAR; keeping the frames that score well improves those gates by construction.
  What they establish is the label quality *on the kept frames*, not an independent test. The independent checks are gate (a) (GPS), which is not frame based, and 0021 only if its kept frames are judged against its pose-free GPS.
- **Gate (a)** passes on the relaxed rule (95 % bootstrap CI over windows contains 1.0, or |median - 1| <= 5 %): 0014 1.041 [1.022, 1.061] passes only by the 5 % clause (the CI excludes 1);
  0018 0.946 [0.933, 1.019]; 0019 1.020 (2 windows); 0021 1.006 [0.937, 1.009]. Under the strict rule (median 0.97-1.03, p10-p90 0.92-1.08) 0014, 0018 and 0021 still fail narrowly.
- **Residual travel bias** (upper bound: |median - 1| x depth, i.e. a label whose source is as far along the walk as the label is deep): 0014 0.41 m at 10 m / 0.82 m at 20 m; 0018 0.54 / 1.09 m; 0019 0.20 / 0.40 m; 0021 0.06 / 0.12 m.
  Known issue, not corrected.
- **Retention is low on two recordings:** tier-2 labels kept 48 % (0014), 72 % (0018), 95 % (0019), 56 % (0021); of the 10-20 m labels 53 / 78 / 98 / 63 %, of the 20-30 m labels 56 / 78 / 100 / 65 %. Frames kept: 51 / 75 / 95 / 60 %.

### Known issues (D0)

1. **Unexplained attitude corrections of 4-13 deg** (median; 0018 saturates the 12 deg box) in pass B, which tilt the map frame against gravity. Not a fixed camera offset, not a time offset, not the depth-video registration, and not CoreMotion's q error alone (the complementary filter did not remove them).
2. **First 300 frames of 0018** (glass-fronted doorway, turning on the spot, motion blur): every pose variant fails there (near-floor p90 57-68 %); the curation drops them.
3. **Gate (b) uses a 3 s baseline** because the specified 5 s one has no pixels: the LiDAR reaches 8 m, a source 5 s (7 m) away cannot see a 2-8 m non-floor point of a forward-looking frame (0 pixels on 0019). The 3 s baseline sees few non-floor pixels per frame, which is why the floor decides most frames.
4. **Residual travel bias** above; gate (a) strict rule fails narrowly on 0014 / 0018 / 0021.
5. 0014 has six short (b) episodes and 0021 one (frames 3840 and the last 3 s of 0014): the curation removes them where the score sees them; the cause is unknown.

## Verdict before the curation

| Gate | Result |
|---|---|
| Original (2-6 m, +-0.5 s held out, median <= 3, p90 <= 8) | **pass on all four**, pooled 1.03 / 4.39; 0021 1.16 / 7.93 (the first pass missed it at 8.41) |
| (a) travel vs GPS, 60 s windows, median 0.97-1.03, p10-p90 0.92-1.08 | **fail narrowly on 0014 (1.041, p90 1.084), 0018 (0.946), 0021 (p10 0.915); pass on 0019**. Before: 0.75-0.93 |
| (b) non-floor 2-8 m, long baseline, median <= 3, p90 <= 8 | **fail on 0014 (5.1 / 51.8), 0018 (20.1 / 85.3; 2.5 / 6.1 after the first 20 s), 0021 (1.4 / 12.5); pass on 0019 (2.2 / 5.6)** |

So the labels are better (travel error 25 % -> 0-5 %, floor error halved, z-buffer bias gone), and they still do not pass (a) and (b) everywhere. Do not accept them as complete.

Diagnosis of the (b) failures: they are episodes, not drift. 0018 fails in its first 20 s (user leaves a glass-fronted doorway, turns on the spot, motion blur; LiDAR on glass is view dependent);
0014 in six short episodes (t = 447, 568-571, 629 s and the last 3 s of the recording, 35 % of its 83k pixels are off by more than 15 %); 0021 in one (frame 3840, t = 278 s). I did not find their cause.
**Gate (b) as specified (sources at least 5 s away) is physically empty**: the LiDAR reaches 8 m, a source 5 s (7 m) behind or ahead cannot see a 2-8 m non-floor point of a forward-looking frame. It gave 0 pixels on 0019.
The gate was run with sources at least 3 s away (the largest baseline that has pixels: 6k-83k per recording, in 8-54 frames of the tested ones).

## What changed since the first pass

1. **Attitude (the root cause).** CoreMotion's `q` disagrees with its own gyro by median 0.1-1.3 deg, p90 5-10 deg and up to 22 deg over 3 s windows (0018 worst; 0019 median 0.1). The camera
   attitude is now a complementary filter: gyro integrated, pulled to `q` with tau = 20 s (`geom.fused_attitude`; tau 5 / 20 / 60 s gave the same result). The held-out floor error of 0018 (frames 300-1500) went from 1.0 / 6.2 to 0.9 / 3.7.
2. **Travel.** Pass B now gets the visual pass's speed as a hard constraint on its along-walk step (`along_from_visual`, window 2 s, sigma 1 mm per step), with the attitude correction solved around it (the first-pass repairs modified the chain after the fact and broke the floor fit; this one re-solves the attitude). Result: GPS ratio 0.96-1.03.
   Without it, B with the fused attitude still travels 0.79 of the visual pass; a 1 cm sigma gives 0.92, 0.1 mm 1.01 with worse structure (3.8 / 8.0 vs 2.4 / 6.4 on 0018 frames 300-1500).
3. **Gate (a), gate (b)** added (`pose.travel_gate`, `accumulate._compare(..., only_structure)`), plus the structure table and a "without the first 20 s" row next to (b).
4. **z-buffer bias fixed**: the nearest cluster's mean (writes within 3 % of the minimum) replaces the single minimum (`cluster_gap_rel` 0.03). Self-render bias -1.2 % -> -0.1 %; held-out signed bias now -0.4 to -1.1 % (was -1.6 to -2.2).
5. **pycolmap (plan fallback i) was tried and not used.** SIFT on every 5th frame of 0019 (350 images, 34 s) + sequential matching + incremental mapping with the known K: 3 fragments (260 / 48 / 29 images). The largest, scaled by the median LiDAR/SfM depth ratio at its tracks, travelled 1.25 times the GPS-validated visual pass: features sit on depth edges where the filled-in LiDAR is biased far, so the scale fit is unreliable. DA3 any-view poses (fallback ii) were not run: the attitude fix made them unnecessary for the gates that moved.

### Held-out accumulated vs direct LiDAR, 2.0-6.0 m (AbsRel %, gate: median <= 3, p90 <= 8)

| Recording | Exclusion | Frames | Pixels | Median | p90 | Signed bias | Coverage of direct px | Gate |
|---|---|---|---|---|---|---|---|---|
| 0014 | +-0.5 s | 852 | 3367642 | 1.02 | 4.54 | -0.74 | 95.61 | pass |
| 0014 | +-3 s | 852 | 1159905 | 1.50 | 5.57 | -0.91 | 12.40 | (extra) |
| 0018 | +-0.5 s | 382 | 1499627 | 1.18 | 4.77 | -1.07 | 97.85 | pass |
| 0018 | +-3 s | 382 | 1324408 | 2.10 | 5.46 | -2.01 | 33.78 | (extra) |
| 0019 | +-0.5 s | 117 | 463612 | 0.71 | 2.20 | -0.44 | 97.77 | pass |
| 0019 | +-3 s | 117 | 415937 | 1.18 | 3.03 | -0.65 | 26.99 | (extra) |
| 0021 | +-0.5 s | 272 | 1084000 | 1.16 | 7.93 | -1.05 | 98.80 | pass |
| 0021 | +-3 s | 272 | 1026714 | 1.98 | 8.99 | -1.77 | 41.51 | (extra) |
| pooled 0014+0018+0019 | +-0.5 s | | 5330881 | 1.03 | 4.39 | | | pass |

### Gate (a): pose displacement vs GPS over 60 s windows (hAcc <= 8 m, GPS travel > 30 m); target median [0.97, 1.03], p10-p90 within [0.92, 1.08]

| Recording | Windows | Median | p10 | p90 | DA3 path ratio raw / height-corrected | Gate |
|---|---|---|---|---|---|---|
| 0014 | 28 | 1.041 | 0.965 | 1.084 | 1.069 / 1.013 | FAIL |
| 0018 | 11 | 0.946 | 0.912 | 1.026 |  | FAIL |
| 0019 | 2 | 1.020 | 1.020 | 1.020 |  | pass |
| 0021 | 7 | 1.006 | 0.915 | 1.027 |  | FAIL |

### Gate (b): non-floor pixels, [2.0, 8.0] m, sources at least 3 s away (AbsRel %; target median <= 3, p90 <= 8; needs > 2000 pixels)

| Recording | Pixels | Frames with pixels / tested | Median | p90 | Signed median | Gate |
|---|---|---|---|---|---|---|
| 0014 | 83337 | 54 / 852 | 5.13 | 51.81 | -4.86 | FAIL |
| 0014 after 20 s | 77188 | | 5.28 | 55.96 | -5.05 | FAIL (extra) |
| 0018 | 52794 | 24 / 382 | 20.06 | 85.31 | -20.06 | FAIL |
| 0018 after 20 s | 11999 | | 2.52 | 6.11 | 1.17 | pass (extra) |
| 0019 | 6329 | 8 / 117 | 2.18 | 5.56 | -1.94 | pass |
| 0019 after 20 s | 89 | | 2.16 | 2.69 | 2.16 | FAIL (extra) |
| 0021 | 56565 | 34 / 272 | 1.44 | 12.54 | -0.50 | FAIL |
| 0021 after 20 s | 56522 | | 1.45 | 12.55 | -0.50 | FAIL (extra) |

### Held-out on vertical structure only (pixels more than 0.3 m above the frame's ground; a floor does not move when the pose slips along it, these do)

| Recording | Exclusion | Pixels | Share of compared | Median | p90 | Signed median |
|---|---|---|---|---|---|---|
| 0014 | +-0.5 s | 434061 | 12.89 % | 2.13 | 8.88 | -1.53 |
| 0014 | +-3 s | 26817 | 2.31 % | 3.05 | 41.88 | -1.46 |
| 0018 | +-0.5 s | 33584 | 2.24 % | 3.05 | 52.67 | -2.20 |
| 0018 | +-3 s | 8462 | 0.64 % | 18.93 | 73.03 | -18.93 |
| 0019 | +-0.5 s | 11066 | 2.39 % | 0.68 | 3.66 | -0.32 |
| 0019 | +-3 s | 1185 | 0.28 % | 3.07 | 6.22 | -3.07 |
| 0021 | +-0.5 s | 49125 | 4.53 % | 0.99 | 6.35 | -0.61 |
| 0021 | +-3 s | 8276 | 0.81 % | 1.68 | 13.97 | -0.82 |

### Coverage of labelled pixels (share of all 640x360 pixels, mean over frames) and frames with >= 0.5 % of the pixels in the band

| Recording | Band | Pixels, all tiers | Pixels, tier 2 | Frames, all | Frames, tier 2 |
|---|---|---|---|---|---|
| 0014 | 0-5 m | 41.29 % | 4.90 % | 100.00 % | 85.17 % |
| 0014 | 5-10 m | 11.35 % | 7.76 % | 99.48 % | 98.62 % |
| 0014 | 10-20 m | 2.36 % | 2.36 % | 88.49 % | 88.49 % |
| 0014 | 20-30 m | 0.26 % | 0.26 % | 17.69 % | 17.69 % |
| 0018 | 0-5 m | 50.49 % | 1.89 % | 100.00 % | 52.65 % |
| 0018 | 5-10 m | 12.15 % | 5.27 % | 97.10 % | 96.42 % |
| 0018 | 10-20 m | 1.99 % | 1.99 % | 85.84 % | 85.84 % |
| 0018 | 20-30 m | 0.02 % | 0.02 % | 0.49 % | 0.49 % |
| 0019 | 0-5 m | 72.97 % | 1.90 % | 100.00 % | 48.65 % |
| 0019 | 5-10 m | 12.83 % | 6.51 % | 97.94 % | 97.25 % |
| 0019 | 10-20 m | 1.87 % | 1.87 % | 67.09 % | 67.09 % |
| 0019 | 20-30 m | 0.12 % | 0.12 % | 11.39 % | 11.39 % |
| 0021 | 0-5 m | 67.73 % | 2.38 % | 100.00 % | 66.51 % |
| 0021 | 5-10 m | 11.21 % | 4.79 % | 94.73 % | 94.39 % |
| 0021 | 10-20 m | 1.92 % | 1.92 % | 83.70 % | 83.70 % |
| 0021 | 20-30 m | 0.18 % | 0.18 % | 8.34 % | 8.34 % |

### Far agreement of two maps from disjoint 2-s time bins (relative depth difference, %)

| Recording | Band | Pixels | Median | p90 |
|---|---|---|---|---|
| 0014 | 2-5 m | 10407518 | 0.83 | 4.01 |
| 0014 | 5-10 m | 4410346 | 0.72 | 4.06 |
| 0014 | 10-20 m | 1121664 | 0.63 | 6.55 |
| 0014 | 20-30 m | 129861 | 0.55 | 7.78 |
| 0018 | 2-5 m | 5536215 | 0.83 | 3.46 |
| 0018 | 5-10 m | 1328220 | 0.76 | 3.27 |
| 0018 | 10-20 m | 160964 | 0.91 | 3.40 |
| 0018 | 20-30 m | 1133 | 0.89 | 8.12 |
| 0019 | 2-5 m | 1508625 | 0.44 | 1.95 |
| 0019 | 5-10 m | 303188 | 0.42 | 1.87 |
| 0019 | 10-20 m | 47322 | 0.39 | 1.69 |
| 0019 | 20-30 m | 2950 | 0.35 | 2.14 |
| 0021 | 2-5 m | 3608849 | 0.79 | 4.90 |
| 0021 | 5-10 m | 707527 | 0.71 | 5.22 |
| 0021 | 10-20 m | 142990 | 0.68 | 5.85 |
| 0021 | 20-30 m | 14118 | 0.82 | 7.11 |

### Tiers and tier-2 quality

| Recording | none | direct | accumulated | views median | far (>10 m) views median | far share >= 3 views | pose sigma median / p90 (cm) |
|---|---|---|---|---|---|---|---|
| 0014 | 44.68 % | 39.98 % | 15.33 % | 4.0 | 4.0 | 65.85 % | 3.0 / 7.0 |
| 0018 | 35.35 % | 55.48 % | 9.17 % | 4.0 | 3.0 | 62.43 % | 4.0 / 6.0 |
| 0019 | 12.19 % | 77.39 % | 10.42 % | 5.0 | 4.0 | 65.78 % | 3.0 / 6.0 |
| 0021 | 18.91 % | 71.77 % | 9.32 % | 4.0 | 3.0 | 60.41 % | 3.0 / 6.0 |

## Pose, per recording

| Rec | ICP residual median / p90 (mm) | Attitude correction median / p90 (deg) | Pass A: GPS ratio | Final: GPS ratio (p10-p90) | GPS rigid-fit rms (m, whole track) | DA3 path ratio / local 30 s error |
|---|---|---|---|---|---|---|
| 0014 | 11.4 / 16.9 | 4.5 / 8.0 | 1.022 | 1.034 (0.91-1.08) | 23.9 | 1.069 (1.013 after the height correction) / 3.3 % |
| 0018 | 8.3 / 12.1 | 13.2 / 16.6 | 1.007 | 0.958 (0.91-1.10) | 37.9 | |
| 0019 | 7.3 / 9.5 | 6.4 / 8.0 | 1.021 | 1.020 (0.98-1.02) | 2.8 | |
| 0021 | 7.6 / 13.1 | 10.5 / 12.5 | 1.013 | 1.006 (0.92-1.42) | 5.9 | |

The attitude corrections are still large (0018 saturates the 12 deg box); I do not know what they absorb, and they leave the map frame tilted against gravity (camera-frame depth is unaffected).
The "final" ratios in this table use the report's gate-free windows (hAcc <= 30 m); the gate (a) rows above use hAcc <= 8 m and are the official ones.

## What I tried in the first pass (0019 near-floor held-out; 0021 never used for a choice)

| Variant | 0019 near-floor median / p90 | Travel vs GPS | Verdict |
|---|---|---|---|
| IMU attitude, translation from ICP only | not run through the held-out | stalls on bare floor: 0.39 of the DA3 path on 0014 | rejected |
| IMU attitude, translation from ICP + visual rays (first weights) | 7.2 / 17.9 % (ICP rms 15.8 mm) | 1.02-1.05 | map not usable |
| IMU attitude, translation from LiDAR-scaled visual rays + ICP (= pass A) | 6.8 / 20.8 % | 0.99-1.01 | travel reference, not usable for the map |
| joint, attitude prior 2 deg, ICP sigma 2 cm (rotation freedom large) | 1.7 / 3.7 % | 0.70-0.89 | best map, worst travel |
| joint, prior 0.5 deg, ICP sigma 10 cm | 2.5 / 8.6 % | 0.97-1.00 | travel ok, map not |
| **joint, prior 0.5 deg, ICP sigma 3 cm, visual sigma 2 px (= pass B, used)** | **1.6 / 3.4 %** | 0.75-0.93 | **used** |
| B + attitude box +-2 deg tilt / +-3 deg yaw | 3.5 / 13.3 % | n/a | rejected |
| A pass, then attitude correction around a smoothed A translation (anchor 3 cm) | 1.9 / 38 % (single-frame ICP blow-ups) | ok | rejected |
| B with every step rescaled to A's net displacement over 4 s | 0014 2.7 / 8.7, 0018 2.4 / 7.7, 0021 2.5 / 9.2; structure at 3 s 9-19 % | 0.96-1.02 | worse than B |
| B with the along-walk part replaced by A's (1 s average) | 0018: 6.8 / 35 % | ok | rejected |
| B + 15 s low-frequency along-walk correction toward A | 0018: 7.2 / 35 % | ok | rejected |
| third pass: visual translation with B's attitude | 0019: 10.1 / 38 % | 1.02 | rejected |

The pattern: whatever restores B's travel scale breaks the floor consistency, because B's attitude correction and its forward translation are fitted together and the corrected
world frame is tilted. The fallbacks of the plan (DA3 any-view poses scaled by LiDAR, pycolmap BA with LiDAR priors) were **not run**: the floor gate passes, and the DA3 keyframes (2 fps, 450 s of 0014 only)
cannot fix a per-frame attitude problem. A bundle adjustment over the visual tracks with the LiDAR depth as a prior and gravity as a soft constraint is the real repair for the travel problem.
DA3METRIC-LARGE as an occluder was not needed or used.

## Later variants (0018, frames 300-1500 unless noted; near-floor / structure at 3 s)

| Variant | Near median / p90 (%) | (b) median / p90 (%) | Travel B / A |
|---|---|---|---|
| IMU attitude, no along constraint (first-pass B) | 1.0 / 6.2 | 3.9 / 6.6 | 0.75 |
| fused attitude, no along constraint | 0.9 / 3.7 | 1.5 / 6.8 | 0.79 |
| fused, along sigma 0.1 mm | 1.0 / 5.6 | 3.8 / 8.0 | 1.01 |
| fused, along sigma 1 mm (used) | 1.0 / 5.8 | 2.4 / 6.4 | 1.01 |
| fused, along sigma 1 cm | 0.9 / 3.5 | 2.7 / 24.7 | 0.92 |
| fused, along 0.1 mm, attitude box +-3 deg | 1.5 / 7.9 | 3.2 / 6.4 | 1.01 |
| first 300 frames, any variant | 57-68 p90 | 18-48 median | n/a (glass doorway) |

## Other findings and surprises (first pass, still valid)

- **Time stamps.** Depth records are stamped exactly one video frame (33.3 ms) before their paired frame; the IMU attitude fits best 35 ms before the frame time. The depth map and the
  image are registered (checked on the highest-rotation frames), so the 33 ms is a labelling convention. LiDAR K x 12 equals the video K to 4 digits, per frame, on all four recordings.
- **Orientation.** `iphone.AXIS_MAP` is right for landscapeLeft and landscapeRight: the ground normal from the LiDAR agrees with the q-derived up within 1.3-1.7 degrees median.
  (The in-file gravity check is circular, it uses the same map.)
- **Depth map.** The iPhone depth is a filled-in interpolation: steps are bridged by flying pixels, removed by a 10 cm / 6 % neighbour test plus 1 px; grazing ground (2 % per pixel at 8 m) passes.
- **Bare floor.** Point-to-plane ICP has no information along the walk for most of the frames of 0014 (checked after t = 20 s) (eigenvalues 2-15 against 2000 on the vertical); the visual rays fix that.
- Frames stage: 24 fps on the GPU (YOLO + ffmpeg 4K decode, 12 CPU threads); pose: 20-30 fps per pass; labels: 15-20 fps on 11 cores; held-out test: 0.3-0.5 s per tested frame.
  VRAM use of the YOLO stage was not measured (GPU shared with the Lab and Steam; the run alongside them was uneventful).
- A memory trap: the first gate run died (exit 137) loading all labels of a recording; `accumulate.iter_label_blocks` streams them.

## Overlays (8 per recording; left image, label depth 0-30 m turbo, tier: green direct / orange accumulated)

`~/media/hackeye-models/learned/depth/<rec>/overlays/<rec>_<frame>.png`:
8 PNG per recording, evenly spread over it (for example 0014: 000383 002097 003811 005526 007240 008955 010669 012383); `ls` the directories.

## Reproduce

```
learned/depth/run.sh build_labels.py frames --rec <rec>                       # GPU
DEPTH_GPU=0 learned/depth/run.sh build_labels.py pose --rec <rec> --force
DEPTH_GPU=0 learned/depth/run.sh build_labels.py accumulate --rec <rec> --heldout
DEPTH_GPU=0 learned/depth/run.sh build_labels.py accumulate --rec <rec>
DEPTH_GPU=0 learned/depth/run.sh build_labels.py gate
learned/test.sh depth      # 29 CPU tests
```
Deterministic: fixed seeds in the sampling, no GPU outside YOLO, `config.json` is the only place with thresholds. Disk: 16 GB (rgb 9.9 GB, lidar_raw 2.7 GB, masks 1.3 GB, labels 1.5 GB, rest small).
