# Model Benchmarks

Historical benchmark results across trained models. Stages 3–9 timings were measured
upstream on Windows (RTX 4070S); the [five-point difficulty profiles](#five-point-difficulty-profiles),
[Stage 11](#stage-10--stage-11-24-nn-backgame-aware-phased-model--bundled), and
[Stage 13](#stage-13-dcfn-v63-direct-cubeful-engine--v60-production-default)
production results were measured on Apple Silicon. When a new model stage is trained,
append its results to the tables below.

## Contents

- [Summary Table (1-ply)](#summary-table-1-ply)
- [Per-Plan Benchmark Detail](#per-plan-benchmark-detail)
- [Model Details (Single NN – Stage 6)](#model-details)
- [Benchmark PR (Performance Rating)](#benchmark-pr-performance-rating)
- [Five-point difficulty profiles](#five-point-difficulty-profiles)
- [Multi-Ply & Truncated Rollout Benchmarks (Stages 3–6)](#multi-ply-results-stage-3-weights-24-threads-avx2)
- [Stage 7](#stage-7-17-nn-pair-strategy-100h-purerace--300h-contact)
- [Stage 8](#stage-8-17-nn-pair-strategy-100h-purerace--400h-contact-s5-fallback)
- [Stage 9](#stage-9-19-nn-backgame-aware-pair-strategy-100h-purerace--400h-contact-2-backgame-nns)
- [Stage 10 & Stage 11 (Bundled)](#stage-10--stage-11-24-nn-backgame-aware-phased-model--bundled)
- [Stage 13 (v6.0 Production Default)](#stage-13-dcfn-v63-direct-cubeful-engine--v60-production-default)

## Summary Table (1-ply)

| Model | Contact ER | Race ER | vs PubEval | Self-Play (S/G/B%) |
|-------|-----------|---------|------------|-------------------|
| Single NN 80h (Tesauro 196) | 19.12 | — | — | — |
| Single NN 120h (Tesauro 196) | 17.95 | — | — | — |
| Stage 3 (5-NN, 120h/250h, 244 inputs) | 10.47 | 1.03 | +0.641 | 73.4/25.7/0.9 |
| Stage 4 (5-NN, 120h/250h, 244 inputs, per-NN gpw) | 10.31 | 1.03 | +0.646 | 72.9/26.0/1.1 |
| **Stage 5 (5-NN, 200h/400h, 244 inputs, per-NN gpw)** | **9.87** | **0.95** | **+0.633** | **75.0/24.2/0.8** |
| Stage 6 (5-NN, 100h/300h, 244 inputs, per-NN gpw) | 10.09 | 1.00 | +0.624 | 73.1/26.0/0.9 |
| Stage 7 (17-NN pair, 100h/300h, 244 inputs, per-pair gpw) | 9.76 | 1.00 | — | — |
| Stage 8 (17-NN pair, 100h/400h, S5 fallback, per-pair gpw) | **9.49** | **1.00** | **+0.633** | 72.8/26.1/1.0 |
| Stage 9 (19-NN backgame pair, 100h/400h, S8 + 2 backgame NNs) | 9.57 | 1.00 | +0.642 | — |

**Targets:** Contact < 10.5, Race < 0.643, vs PubEval > +0.63

## Per-Plan Benchmark Detail

| Model | PureRace | Racing | Attacking | Priming | Anchoring | Crashed |
|-------|----------|--------|-----------|---------|-----------|---------|
| Stage 3 | 0.98 | 6.13 | 8.49 | 9.17 | 10.78 | — |
| Stage 4 | 1.03 | 6.14 | 8.51 | 9.34 | 11.43 | 6.63 |
| **Stage 5** | **0.95** | **5.74** | **8.74** | **8.59** | **11.06** | **6.44** |
| Stage 6 | 1.00 | 5.90 | 8.73 | 9.58 | 11.34 | 6.84 |
| Stage 7 (pair) | 1.00 | — | — | — | — | — |
| Stage 8 (pair+S5) | 1.00 | 5.26 | 7.95 | 8.33 | 10.83 | 5.92 |
| Stage 9 (backgame pair) | 1.00 | 5.25 | 7.96 | 8.35 | 11.53 | 6.19 |

**Note:** Stages 7 and 8 use 17-NN pair strategy (player x opponent game plan), so
per-plan ERs are not directly comparable to single-plan models. See pair-filtered
benchmarks below. Stage 8 uses S5 fallback: any pair NN worse than S5 is replaced
with the corresponding S5 plan weights. Stage 9 inherits all S8 standard pair
weights verbatim and adds 2 specialized backgame NNs; the Anchoring and Crashed
regressions vs S8 reflect the new `player_bg` NN underperforming on
GNUbg-benchmark anch_race positions (see Stage 9 section).

## Model Details

### Single NN (Capacity Experiment)

Single neural network with 196 Tesauro inputs. All training data combined
(contact+crashed+race). Trained with TD 50k@0.1 then SL 200ep@1.0.
Benchmarked on contact.bm only (no race.bm or vs PubEval).

| Hidden | Contact ER | Weight Files |
|--------|-----------|-------------|
| 40 | 22.17 | `models/capacity_40h.best` |
| 80 | 19.12 | `models/capacity_80h.best` |
| 120 | 17.95 | `models/capacity_120h.best` |
| 160 | 17.33 | `models/capacity_160h.best` |
| 200 | 17.65 | `models/capacity_200h.best` |
| 250 | 16.93 | `models/capacity_250h.best` |
| 400 | 16.05 | `models/capacity_400h.best` |

Loading: `bgbot_cpp.score_benchmarks_nn(scenarios, weight_path, n_hidden)`

### Stage 3 (5-NN, 120h purerace / 250h contact, 244 inputs)

First 5-NN game plan architecture with extended 244-input encoding.
TD: 200k@0.1 + 1M@0.02. SL: 200ep@20 -> 500ep@6.3 -> 500ep@2.0 (gpw=2.0 uniform).

| Network | Weight File |
|---------|-------------|
| PureRace (120h, 196 inputs) | `models/sl_purerace.weights.best` |
| Racing (250h, 244 inputs) | `models/sl_racing.weights.best` |
| Attacking (250h, 244 inputs) | `models/sl_attacking.weights.best` |
| Priming (250h, 244 inputs) | `models/sl_priming.weights.best` |
| Anchoring (250h, 244 inputs) | `models/sl_anchoring.weights.best` |

Loading:
```python
bgbot_cpp.score_benchmarks_5nn(scenarios,
    purerace_w, racing_w, attacking_w, priming_w, anchoring_w,
    120, 250, 250, 250, 250)
```

### Stage 4 (5-NN, 120h purerace / 250h contact, 244 inputs, per-NN gpw)

Same architecture as Stage 3 but with optimal per-NN game plan weights
(gpw=5.0 for racing/attacking/priming, gpw=1.5 for anchoring).
PureRace reused from Stage 3.

| Network | Weight File |
|---------|-------------|
| PureRace (120h, 196 inputs) | `models/sl_s4_purerace.weights.best` |
| Racing (250h, 244 inputs) | `models/sl_s4_racing.weights.best` |
| Attacking (250h, 244 inputs) | `models/sl_s4_attacking.weights.best` |
| Priming (250h, 244 inputs) | `models/sl_s4_priming.weights.best` |
| Anchoring (250h, 244 inputs) | `models/sl_s4_anchoring.weights.best` |

Loading:
```python
bgbot_cpp.score_benchmarks_5nn(scenarios,
    purerace_w, racing_w, attacking_w, priming_w, anchoring_w,
    120, 250, 250, 250, 250)
```

### Stage 5 (5-NN, 200h purerace / 400h contact, 244 inputs, per-NN gpw) — Historical 5-NN Baseline

Larger hidden layers. TD: 200k@0.1 + ~890k@0.02.
SL: per-NN schedules with gpw=5.0 (racing/attacking/priming), gpw=1.5 (anchoring).

| Network | Weight File |
|---------|-------------|
| PureRace (200h, 196 inputs) | `models/sl_s5_purerace.weights.best` |
| Racing (400h, 244 inputs) | `models/sl_s5_racing.weights.best` |
| Attacking (400h, 244 inputs) | `models/sl_s5_attacking.weights.best` |
| Priming (400h, 244 inputs) | `models/sl_s5_priming.weights.best` |
| Anchoring (400h, 244 inputs) | `models/sl_s5_anchoring.weights.best` |

Loading:
```python
bgbot_cpp.score_benchmarks_5nn(scenarios,
    purerace_w, racing_w, attacking_w, priming_w, anchoring_w,
    200, 400, 400, 400, 400)
```

Historical training script (in git history): `run_stage5_training.py`

### Stage 6 (5-NN, 100h purerace / 300h contact, 244 inputs, per-NN gpw)

Mid-size model between Stage 5 Small (100h/200h) and Stage 5 (200h/400h).
TD: 200k@0.1 + 1M@0.02. SL: same schedule as Stage 5, except Priming uses gpw=2.0
(gpw=5.0 caused divergence at 300h, similar to Racing at 200h in S5S).
Racing also uses gpw=2.0.

| Network | Weight File |
|---------|-------------|
| PureRace (100h, 196 inputs) | `models/sl_s6_purerace.weights.best` |
| Racing (300h, 244 inputs) | `models/sl_s6_racing.weights.best` |
| Attacking (300h, 244 inputs) | `models/sl_s6_attacking.weights.best` |
| Priming (300h, 244 inputs) | `models/sl_s6_priming.weights.best` |
| Anchoring (300h, 244 inputs) | `models/sl_s6_anchoring.weights.best` |

Loading:
```python
bgbot_cpp.score_benchmarks_5nn(scenarios,
    purerace_w, racing_w, attacking_w, priming_w, anchoring_w,
    100, 300, 300, 300, 300)
```

Historical training script (in git history): `run_stage6_training.py`

## Benchmark PR (Performance Rating)

Benchmark PR measures average equity error per decision against 2-ply 1296-trial
VR rollout reference. Lower is better. Analogous to XG's Performance Rating.

Data: 200 games, 8,667 decisions (6,326 scored after excluding single-candidate),
25,074 unique positions rolled out on AWS ECS.
Decisions use TINY filter (top 5 within 0.08). Trivial positions excluded (spread < 0.001).
Formula: PR = mean(error) * 500. Scoring generates all legal moves, strategy picks best,
looks up rollout equity in filtered set (worst equity penalty if not found).

| Model | 1-ply | 2-ply |
|-------|-------|-------|
| Stage 3 | 2.76 | 2.12 |
| Stage 4 | 2.57 | 1.97 |
| **Stage 5** | **2.45** | **1.81** |

Per-plan detail (Stage 5 1-ply):

| PureRace | Racing | Attacking | Priming | Anchoring |
|----------|--------|-----------|---------|-----------|
| 0.55     | 2.01   | 2.43      | 2.71    | 3.37      |

N decisions: 1,145 purerace, 1,247 racing, 1,516 attacking, 848 priming, 1,570 anchoring.

Scripts: `scripts/generate_benchmark_pr.py`, `scripts/score_benchmark_pr.py`

## Five-point difficulty profiles

The [opponent presets](simulation.md#opponent-difficulty) use cubeful Stage 11.
Beginner, Casual, and Intermediate sample from 1-ply decisions. Full Strength
plays the 2-ply recommendation.

| Preset | Checker loss limit | Checker temperature | Cube loss limit | Cube temperature | Expected fit PR |
|--------|-------------------:|--------------------:|----------------:|-----------------:|----------------:|
| Beginner | 0.160 | 0.500 | 0.060 | 0.025 | 20.45 |
| Casual | 0.120 | 0.500 | 0.040 | 0.016 | 15.01 |
| Intermediate | 0.080 | 0.072 | 0.025 | 0.009 | 7.89 |

The fit uses 18,097 decisions from the archived 130-match benchmark and its
stored 3-ply, truncated rollout, and full rollout evaluations. The checker
temperature controls how strongly the selection favors lower estimated losses
inside the preset's limit. The initial targets were 25, 15, and 8 PR. With the
Beginner limits and cube temperature fixed, equal weights for all eligible
checker moves gave 21.79 expected PR on the archive. The fitted preset retains
the limits and gives better moves higher weight.

The validation plays fresh matches, alternates the preset's side, and re-scores
a uniform sample of turns with Stage 11 at 3-ply. It uses the actual match
score and Cube context at each decision. An offered double counts. A forced
or trivial checker play and a Take/Pass tie within 0.001 are excluded. PR pools
equity lost across the counted decisions, multiplies by 500, and divides by
the number of decisions. The 95% intervals bootstrap complete matches. A
blunder means a measured equity loss above 0.08. The limits in the preset
table apply to the bot's own estimate, so the reference can measure a larger
loss.

### Live results against Full Strength

Measured on Apple M4 Pro with 100 matches per preset and 22% turn sampling.

| Preset | PR | 95% interval | Counted decisions | Blunders | Match wins |
|--------|---:|-------------:|------------------:|---------:|-----------:|
| Beginner | 20.95 | 19.34–22.63 | 1,235 | 303 (24.5%) | 10/100 |
| Casual | 14.44 | 13.21–15.75 | 1,303 | 189 (14.5%) | 20/100 |
| Intermediate | 7.43 | 6.62–8.32 | 1,311 | 46 (3.5%) | 32/100 |
| Full Strength | 0.87 | 0.70–1.05 | 1,406 | 2 (0.1%) | 46/100 |

Checker PR was 23.06 for Beginner, 16.07 for Casual, 8.06 for Intermediate,
and 0.79 for Full Strength. Of Beginner's 303 blunders, 302 came from checker
play. Casual and Intermediate met the two-PR tolerance against Full Strength.
Beginner measured roughly 21 PR with its configured loss limits.

### Live results against Casual

The second opponent used 60 matches per preset, new dice seeds, and 25% turn
sampling with the same 3-ply reference.

| Preset | PR | 95% interval | Counted decisions | Blunders | Match wins |
|--------|---:|-------------:|------------------:|---------:|-----------:|
| Beginner | 21.62 | 19.77–23.46 | 942 | 213 (22.6%) | 23/60 |
| Casual | 16.07 | 14.37–17.88 | 960 | 162 (16.9%) | 25/60 |
| Intermediate | 8.45 | 7.27–9.61 | 1,011 | 56 (5.5%) | 42/60 |
| Full Strength | 1.09 | 0.81–1.41 | 980 | 2 (0.2%) | 43/60 |

Both opponents produced the same ordering. Casual and Intermediate were within
two PR of their targets in both comparisons.

To reproduce the fit and validation from the repository root with the built
extension on the Python path, run the following commands.

```sh
export PYTHONPATH=build:python
python scripts/calibrate_difficulty.py fit
python scripts/calibrate_difficulty.py validate --matches 100 --seed 700000 --sample .22
python scripts/calibrate_difficulty.py validate --matches 60 --seed 710000 --sample .25 --opponent casual
```

## Multi-Ply Results (Stage 3 weights, 24 threads, AVX2)

| Metric | 1-ply | 2-ply (TINY) | 3-ply (TINY) |
|--------|-------|--------------|--------------|
| Contact ER | 10.47 | 8.71 | 7.19 |
| Race ER | 1.03 | 0.84 | 0.48 |

## Multi-Ply Contact ER Comparison (Full 107,484 scenarios)

| Model | 1-ply | 2-ply | 3-ply | 4-ply | Time (3/4-ply) |
|-------|-------|-------|-------|-------|----------------|
| **Stage 5** (200h/400h) | **9.87** | **8.42** | **7.65** | — | 1,628s |
| Stage 6 (100h/300h) | 10.09 | 8.80 | 7.97 | — | 341s |
| Stage 7 (17-NN pair, 100h/300h) | 9.76 | 8.60 | 7.93 | 7.82 | 419s / 1,016s |

Stage 6 is significantly faster at 3-ply (~4.8x) due to smaller matrices (300h vs 400h),
while maintaining competitive accuracy (7.97 vs 7.65, a 4% gap).

Stage 7 beats Stage 5 at 1-ply (9.76 vs 9.87) thanks to pair specialization, but S5's
larger 400h hidden layers pull ahead at 2-ply+ where multi-ply search compensates for
the lack of opponent-awareness in the single-plan strategy.

## XG Roller-Style Truncated Rollout Benchmark (Stage 5)

Top-100 worst 1-ply scenarios from 207,484 total (contact + crashed).
Higher ER = harder positions. Lower ER = better strategy.
Historical script (in git history): `run_top100_safe.py`

Settings key: `Nt` = N trials, `trunc=D` = truncation depth (half-moves),
`dp=P` = decision ply for move selection, `late=P@M` = switch to ply P after
half-move M. See [docs/rollout.md](rollout.md#17-configuration-reference) for full parameter docs.

Benchmark run: 2026-03-18, 16 threads (RTX 4070S / Windows), Stage 5 production model.
Rollout levels run in separate subprocesses to avoid OOM from cache accumulation.

| Strategy | Settings | ER | Time |
|----------|----------|------|------|
| 1-ply | - | 541.10 | 0.1s |
| 2-ply | TINY filter | 355.24 | 0.3s |
| 3-ply | TINY filter | 338.78 | 3.7s |
| 4-ply | TINY filter | 333.59 | 23.0s |
| XG Roller | 42t, trunc=5, dp=1 | 346.04 | 18.3s |
| XG Roller+ | 360t, trunc=7, dp=2, late=1@2 | 327.82 | 71.9s |
| XG Roller++ | 360t, trunc=5, dp=3, late=2@2 | 325.14 | 156.4s |

**Key observations:**

- **XG Roller++ (dp=3)** is the strongest level at 325.14, beating 4-ply (333.59)
  by a significant margin.
- **XG Roller+ (dp=2)** at 327.82 is close to Roller++ at 40% of the cost.
- **XG Roller (dp=1)** at 346.04 is weaker than 3-ply (338.78) on these worst-case
  positions — the higher move count of crashed positions makes 1-ply move selection
  insufficient even with Monte Carlo averaging.
- **ER values are fully deterministic** across runs (same positions, same model,
  same algorithms). Only timing varies with system load and thread count.
- Roller/Roller+ ER values differ from prior runs (346.04 vs 336.12 for Roller,
  327.82 vs 316.51 for Roller+) due to VR optimizations: thinned VR at odd
  ultra-late moves and 1-ply move1 selection. These trade slight accuracy for
  ~5x faster cube decision rollouts.

**Crash fixes (2026-03-18):** Previous Roller++ crashes were caused by two
pre-existing issues: (1) PosCache at 2M entries (64MB/thread) caused OOM when
16+ threads accumulated thread-local caches — reduced to 512K entries (16MB).
(2) 4MB thread stacks overflowed on deep 3-ply recursion with crashed positions
generating 90+ legal moves — increased to 8MB.

## XG Roller-Style Truncated Rollout Benchmark (Stage 6)

Top-100 worst 1-ply scenarios from 207,484 total (contact + crashed).
Historical script (in git history): `run_top100_safe.py --model stage6`

Benchmark run: 2026-03-23, 16 threads (RTX 4070S / Windows), Stage 6 model.

| Strategy | Settings | ER | Time |
|----------|----------|------|------|
| 1-ply | - | 558.56 | 0.0s |
| 2-ply | TINY filter | 335.29 | 0.2s |
| 3-ply | TINY filter | 348.46 | 2.8s |
| 4-ply | TINY filter | 353.17 | 13.2s |
| XG Roller | 42t, trunc=5, dp=1 | 325.63 | 34.1s |
| XG Roller+ | 360t, trunc=7, dp=2, late=1@2 | 331.86 | 79.9s |
| XG Roller++ | 360t, trunc=5, dp=3, late=2@2 | 320.03 | 523.7s |

**Note:** XG Roller++ was run separately with 4 threads (vs 16 for other levels)
to avoid thread-local PosCache accumulation crashes at 3-ply decision depth.

## Contact Benchmark by Evaluation Level (Stage 5)

Full contact.bm benchmark (107,484 scenarios) for N-ply evaluators. Truncated
rollout levels use subsampled data (step=100, 1,075 scenarios) due to per-process
memory limits — N-ply calibration on the same subsample shown for comparison.

Benchmark run: 2026-03-19, 16 threads (N-ply) / 8 threads (1T) / 4 threads (2T),
RTX 4070S / Windows, Stage 5 production model.

### Full Dataset (107,484 scenarios)

| Level | Contact ER | Time |
|-------|-----------|------|
| 1-ply | 9.87 | 0.8s |
| 2-ply | 8.42 | 16s |
| 3-ply | 7.65 | 1,628s |

### Subsampled (1,075 scenarios, step=100)

| Level | Contact ER | Time | Notes |
|-------|-----------|------|-------|
| 1-ply | 10.64 | 0.0s | calibration |
| 2-ply | 8.72 | 0.2s | calibration |
| 3-ply | 7.33 | 4.2s | calibration |
| 4-ply | 7.80 | 85s | calibration |
| **1T (XG Roller)** | **9.24** | **160s** | 42t, trunc=5, dp=1 |
| **2T (XG Roller+)** | **6.77** | **1,028s** | 360t, trunc=7, dp=2, late=1@2 |

**Key observations:**

- **2T (XG Roller+)** at ER=6.77 is the strongest evaluator tested, beating 3-ply
  (7.33 on same subsample) by 8% and even beating the 4-ply subsample (7.80).
- **1T (XG Roller)** at ER=9.24 is between 1-ply (10.64) and 2-ply (8.72) on the
  subsample, consistent with its dp=1 move selection.
- **4-ply subsample anomaly:** 4-ply (7.80) is weaker than 3-ply (7.33) on this
  small subsample, likely due to sampling variance (1,075 scenarios). The full
  107k 4-ply benchmark was not run due to time constraints (~24h estimated).
- **Subsample tracking:** N-ply ERs on the step=100 subsample track within ~10% of
  full-dataset values (1-ply: 10.64 vs 9.87, 2-ply: 8.72 vs 8.42, 3-ply: 7.33
  vs 7.65), validating the subsample as representative for rollout comparison.

## Full Rollout Cube Decision Accuracy (Stage 5)

Cubeful rollout of a single reference position comparing different evaluation
strengths for checker play and cube decisions during trial games. All configs use
1296 trials (36² for full stratification), 16 threads, `ultra_late_threshold=9999`
(no ply reductions — configured strategies used for every move throughout the game).

**Reference position:** `[2,2,0,0,0,0,4,1,2,0,1,0,-4,3,0,0,0,-3,0,-4,-2,0,1,0,1,0]`,
centered cube at 1, money game (Jacoby on).

Benchmark run: 2026-03-23, RTX 4070S / Windows, Stage 5 production model.

| Config | Checker | Cube | ND eq | ND SE | DT eq | DT SE | CL eq | CL SE | P(win) | P(gw) | P(gl) | Time |
|--------|---------|------|------:|------:|------:|------:|------:|------:|-------:|------:|------:|-----:|
| Fast, no VR | 1-ply | 1-ply | +0.564 | 0.094 | +0.491 | 0.118 | +0.411 | 0.039 | 0.5850 | 0.3613 | 0.1161 | 0.4s |
| Fast, VR | 1-ply | 1-ply | +0.544 | 0.019 | +0.528 | 0.022 | +0.435 | 0.006 | 0.5943 | 0.3680 | 0.1179 | 6.2s |
| Medium | 2-ply | 3-ply | +0.541 | 0.022 | +0.518 | 0.029 | +0.447 | 0.006 | 0.5987 | 0.3687 | 0.1178 | 76s |
| **3p** | **3-ply** | **3-ply** | **+0.599** | **0.018** | **+0.610** | **0.021** | **+0.461** | **0.006** | **0.6037** | **0.3724** | **0.1162** | **98s** |
| Default | 3-ply | 1T | +0.600 | 0.018 | +0.605 | 0.022 | +0.460 | 0.006 | 0.6041 | 0.3718 | 0.1177 | 858s |
| **XG ref** | **3-ply** | **1T** | **+0.598** | | **+0.606** | | **+0.449** | **0.014** | **0.6007** | **0.3801** | **0.1156** | |

**Key observations:**

- **VR is essential:** No-VR has CL SE=0.039 vs VR CL SE=0.006 (6.5x reduction).
  Cubeful SEs also dramatically improved. VR adds ~15x runtime (0.4s → 6.2s at 1-ply)
  but the SE improvement is worth it for any serious analysis.
- **3-ply checker+cube matches XG:** ND +0.599 vs XG +0.598, DT +0.610 vs XG +0.606.
  This confirms our cubeful rollout produces the same quality as XG's full rollout.
- **3-ply cube ≈ 1T cube, 9x faster:** 3p (98s) and Default/1T (858s) give nearly
  identical cubeful equities, but 3-ply cube is 9x faster. The inner truncated
  rollout for cube decisions adds little accuracy over 3-ply cubeful recursion.
- **`ultra_late_threshold` matters:** Previous runs with the default threshold of 2
  (dropping to 1-ply at move 2+) showed VR appearing to bias results. The real cause
  was that N-ply strategies were only used for the first 2 moves, making "3-ply"
  rollouts essentially 1-ply. Setting `ultra_late_threshold=9999` fixed this entirely.

**Reproducing:** historical benchmark script `rollout_cube_bench.py` (in git history). Each
config specifies `checker` and `cube` `TrialEvalConfig` objects and
`ultra_late_threshold`.

## Stage 7 (17-NN Pair Strategy, 100h purerace / 300h contact)

17 NNs selected by (player, opponent) game plan pair. 14 distinct weight files —
4 rare pairs (prim_prim, prim_anch, anch_prim, anch_anch) share one NN.
PureRace reused from Stage 6 (same 100h architecture).

TD: 300k@0.1 + 1.5M@0.02. SL: 4-phase schedule with per-pair optimal GPW values
determined by pair-filtered benchmark scan.

| Network | GPW | Weight File |
|---------|-----|-------------|
| PureRace (100h, 196 inputs) | — | `models/sl_s7_purerace.weights.best` |
| Racing/Racing (300h, 244 inputs) | 7.0 | `models/sl_s7_race_race.weights.best` |
| Racing/Attacking (300h) | 10.0 | `models/sl_s7_race_att.weights.best` |
| Racing/Priming (300h) | 5.0 | `models/sl_s7_race_prim.weights.best` |
| Racing/Anchoring (300h) | 7.0 | `models/sl_s7_race_anch.weights.best` |
| Attacking/Racing (300h) | 5.0 | `models/sl_s7_att_race.weights.best` |
| Attacking/Attacking (300h) | 7.0 | `models/sl_s7_att_att.weights.best` |
| Attacking/Priming (300h) | 5.0 | `models/sl_s7_att_prim.weights.best` |
| Attacking/Anchoring (300h) | 10.0 | `models/sl_s7_att_anch.weights.best` |
| Priming/Racing (300h) | 7.0 | `models/sl_s7_prim_race.weights.best` |
| Priming/Attacking (300h) | 7.0 | `models/sl_s7_prim_att.weights.best` |
| Priming/Anchoring (shared, 300h) | 5.0 | `models/sl_s7_prim_anch.weights.best` |
| Anchoring/Racing (300h) | 7.0 | `models/sl_s7_anch_race.weights.best` |
| Anchoring/Attacking (300h) | 7.0 | `models/sl_s7_anch_att.weights.best` |

Loading:
```python
bgbot_cpp.score_benchmarks_pair(scenarios, weight_paths, hidden_sizes)
```

Historical training scripts (in git history): `run_stage7_training.py`, `run_s7_sl_training.py`,
`run_s7_sl_phase34.py`

### S7 Pair-Filtered Benchmark Detail

Each NN benchmarked on positions matching its specific (player, opponent) game plan
pair, compared against S6's single-plan NN on the same subset.

| NN | Freq | S7 Pair ER | S6 Plan ER | Δ |
|----|------|-----------|-----------|---|
| race_race | 10.0% | **7.26** | 7.97 | -0.71 |
| race_att | 5.7% | **4.72** | 5.00 | -0.28 |
| race_prim | 9.5% | **4.38** | 4.51 | -0.13 |
| race_anch | 11.3% | **5.26** | 5.82 | -0.56 |
| att_race | 5.7% | **5.39** | 6.99 | -1.60 |
| att_att | 3.9% | **9.90** | 9.96 | -0.06 |
| att_prim | 6.3% | **8.31** | 8.33 | -0.02 |
| att_anch | 6.8% | **9.98** | 10.57 | -0.59 |
| prim_race | 9.5% | **8.50** | 9.40 | -0.90 |
| prim_att | 6.3% | **9.71** | 10.04 | -0.33 |
| prim_anch (shared) | 6.8% | **9.15** | 9.60 | -0.45 |
| anch_race | 11.3% | **11.79** | 11.84 | -0.05 |
| anch_att | 6.8% | **10.36** | 10.72 | -0.36 |
| **Weighted avg** | | **7.85** | **8.53** | **-0.68** |

All 13 NNs beat S6 baseline. Weighted average improvement: -0.68 ER (8.0%).

## XG Roller-Style Truncated Rollout Benchmark (Stage 7)

Top-100 worst 1-ply scenarios from 207,484 total (contact + crashed), selected
using S7 pair strategy at 1-ply.

Benchmark run: 2026-03-24, RTX 4070S / Windows, Stage 7 pair model.
N-ply levels run at 16 threads; rollout levels at 4 threads (16 threads causes
segfault with pair strategy due to thread-local cache accumulation — see [docs/model-history.md](model-history.md)).

| Strategy | Settings | ER | Time |
|----------|----------|------|------|
| 1-ply | — | 408.00 | <1s |
| 2-ply | TINY filter | 250.74 | <1s |
| 3-ply | TINY filter | 243.32 | 2.8s |
| 4-ply | TINY filter | 242.65 | 5.5s |
| XG Roller | 42t, trunc=5, dp=1 | 233.04 | 23.5s |
| XG Roller+ | 360t, trunc=7, dp=2, late=1@2 | 223.51 | 240s |
| XG Roller++ | 360t, trunc=5, dp=3, late=2@2 | 225.17 | 492s |

**Note:** S7 top-100 ERs are not directly comparable to S5/S6 top-100 ERs because
the top-100 worst positions differ between models (selected by each model's own
1-ply errors). S7's lower absolute ERs partly reflect that its worst 1-ply errors
are less severe than S5/S6's worst errors.

## Stage 8 (17-NN Pair Strategy, 100h purerace / 400h contact, S5 fallback)

17 NNs selected by (player, opponent) game plan pair. Same architecture as Stage 7
but with 400h contact NNs (matching Stage 5 hidden size). 14 distinct weight files —
4 rare pairs share one NN (same sharing as S7). PureRace reused from Stage 7.

TD: 300k@0.1 + 1.5M@0.02. GPW scan: [2, 5, 7, 10, 12] with pair-filtered benchmarks.
SL: 4-phase schedule (100ep@20 + 200ep@10 + 200ep@3.1 + 500ep@1.0) with per-pair
optimal GPW values. S5 fallback: any pair NN with worse pair-filtered ER than S5 is
replaced with the corresponding S5 plan weights, guaranteeing no regressions.

Historical training script (in git history): `run_s8_training.py`

### S8 Standard Benchmarks (1-ply)

Benchmark run: 2026-03-25, RTX 4070S / Windows.

| Benchmark | S8 | S5 (400h) | S7 (300h) |
|-----------|------|-----------|-----------|
| PureRace | 1.00 | 0.95 | 1.00 |
| Racing | 5.26 | 5.74 | 5.90 |
| Attacking | 7.95 | 8.74 | 8.73 |
| Priming | 8.33 | 8.59 | 9.58 |
| Anchoring | 10.83 | 11.06 | 11.34 |
| **Contact** | **9.49** | **9.87** | **9.76** |
| Crashed | 5.92 | 6.44 | — |
| Race | 1.00 | 0.95 | 1.00 |
| vs PubEval | +0.633 | +0.633 | — |

### S8 Pair-Filtered Benchmarks vs S5 (1-ply)

Each pair NN is scored only on benchmark positions matching its (player, opponent)
game plan pair. S5 uses the player's plan NN on the same subset. "S5" in the GPW
column means the S5 fallback was applied (S8 pair NN was worse, replaced with S5
plan weights).

| NN | Count | GPW | S8 ER | S5 ER | Delta |
|----|-------|-----|-------|-------|-------|
| race_race | 16901 | 7.0 | 7.10 | 7.57 | -0.48 |
| race_att | 17425 | 12.0 | 4.30 | 4.44 | -0.14 |
| race_prim | 12514 | S5 | 4.49 | 4.49 | 0.00 |
| race_anch | 25648 | 12.0 | 5.09 | 5.20 | -0.11 |
| att_race | 15944 | 10.0 | 5.62 | 7.24 | -1.62 |
| att_att | 10369 | S5 | 9.56 | 9.56 | 0.00 |
| att_prim | 9326 | 12.0 | 7.93 | 8.05 | -0.12 |
| att_anch | 10088 | 12.0 | 9.98 | 10.31 | -0.34 |
| prim_race | 20775 | 12.0 | 7.95 | 8.24 | -0.29 |
| prim_att | 13243 | S5 | 9.10 | 9.10 | 0.00 |
| prim_anch (shared) | 9548 | 5.0 | 8.78 | 8.82 | -0.04 |
| anch_race | 29037 | 5.0 | 11.25 | 11.52 | -0.26 |
| anch_att | 16666 | 5.0 | 10.26 | 10.31 | -0.05 |
| **Weighted avg** | **207484** | | **7.77** | **8.05** | **-0.28** |

10 of 13 pair NNs beat S5; 3 replaced with S5 weights (race_prim, att_att, prim_att).
Biggest win: att_race (-1.62), where pair specialization helps the Attacking NN
recognize Racing opponents.

### S8 Multi-Ply Contact Benchmarks

| Level | S8 Contact ER | S5 Contact ER |
|-------|--------------|--------------|
| 1-ply | 9.49 | 9.87 |
| 2-ply | 8.44 | — |
| 3-ply | 7.76 | — |
| 4-ply | 7.66 | — |

### S8 Top-100 Worst Positions Benchmark

Top-100 worst 1-ply scenarios from 207,484 total (contact + crashed), selected
using S8 pair strategy at 1-ply.

Benchmark run: 2026-03-25, RTX 4070S / Windows, Stage 8 pair model (after S5 fallback).
N-ply and XG Roller/Roller+ at 16 threads; XG Roller++ at 4 threads (segfaults at 8+
threads with pair strategy at 3-ply decision depth).

| Strategy | Settings | ER | Time |
|----------|----------|------|------|
| 1-ply | — | 406.15 | <1s |
| 2-ply | TINY filter | 248.57 | <1s |
| 3-ply | TINY filter | 282.54 | 2.1s |
| 4-ply | TINY filter | 275.99 | 2.7s |
| XG Roller | 42t, trunc=5, dp=1 | 250.95 | 40.9s |
| XG Roller+ | 360t, trunc=7, dp=2, late=1@2 | 234.37 | 172.1s |
| XG Roller++ | 360t, trunc=5, dp=3, late=2@2 | 232.51 | 741.4s |

**Note:** S8 top-100 ERs are not directly comparable to S5/S6/S7 top-100 ERs because
the top-100 worst positions differ between models (selected by each model's own
1-ply errors).

## Stage 9 (19-NN Backgame-Aware Pair Strategy, 100h purerace / 400h contact, 2 backgame NNs)

19 NNs: the 17 standard pair NNs from Stage 8 (selected by player × opponent
game plan), plus 2 specialized backgame NNs (`player_bg`, `opponent_bg`) that
activate when an `(anchoring, racing)` or `(racing, anchoring)` pair also
satisfies the backgame criteria — the player/opponent is behind in pip count
AND holds ≥2 anchors in the opponent's home board. The 17 standard pair weights
(including S8's S5-fallback replacements) are inherited verbatim from Stage 8.
Only the 2 backgame NNs are newly trained.

Backgame NN training: SL against rolled-out cubeless equities for 93,770
player/opponent backgame positions each. Two iterative rounds — Round 1 uses
Stage 8 rollouts as targets (1296 trials, 3-ply cubeless decisions, PubEval
20/15 prefilter, VR), trains 100k steps @ α=3.1 + 250k steps @ α=1.0 from S8
anchoring-pair fallback weights. Round 2 re-rolls out the training+benchmark
positions with the Round-1 model and re-trains with the same schedule. The
re-rollout step reduces the ~22 ER noise in the S8 targets that becomes the
limiting factor once the backgame NN's own ER drops below ~20.

Historical training scripts (in git history): `run_bg_train.py`, `run_bg_train2.py`,
`run_bg_train_round2.py`. Historical backgame benchmark scorer (in git history):
`score_backgame_benchmark.py`.

### S9 Standard Benchmarks (1-ply)

Benchmark run: 2026-05-18, 32 threads, RTX 4070S / Windows.

| Benchmark | S9 | S8 (400h) | S5 (400h) |
|-----------|------|-----------|-----------|
| PureRace | 1.00 | 1.00 | 0.95 |
| Racing | 5.25 | 5.26 | 5.74 |
| Attacking | 7.96 | 7.95 | 8.74 |
| Priming | 8.35 | 8.33 | 8.59 |
| Anchoring | 11.53 | 10.83 | 11.06 |
| **Contact** | **9.57** | **9.49** | **9.87** |
| Crashed | 6.19 | 5.92 | 6.44 |
| Race | 1.00 | 1.00 | 0.95 |
| vs PubEval | +0.642 | +0.633 | +0.633 |

The 17 standard pair weights are identical to S8, so per-plan ERs reflect
exclusively the impact of routing backgame positions to the new `player_bg` /
`opponent_bg` NNs. The Anchoring regression (+0.70 vs S8) and Crashed
regression (+0.27 vs S8) are dragged down by the `player_bg` NN underperforming
the inherited Anchoring fallback weights on GNUbg-benchmark `anch_race`
positions — see pair-filtered table for details. vs PubEval improves slightly
(+0.642 vs +0.633), measured by wrapping the strategy in a 1-ply
MultiPlyStrategy and calling `play_games_multipy_vs_pubeval` (no
play_games_*_vs_self binding exists for the 19-NN strategy yet, so the
self-play S/G/B% column is omitted).

### S9 Pair-Filtered Benchmarks vs S5 / S8 (1-ply)

Each pair NN is scored only on benchmark positions matching its (player,
opponent) game plan pair — including backgame routing where applicable. S5
uses the player's plan NN on the same subset. S8 uses its 17-NN pair strategy
on the same subset.

| NN | Count | S9 ER | S5 ER | S8 ER | S9-S5 | S9-S8 |
|----|-------|-------|-------|-------|-------|-------|
| race_race | 16901 | 7.10 | 7.54 | 7.10 | -0.44 | +0.00 |
| race_att | 17425 | 4.35 | 4.42 | 4.35 | -0.07 | +0.00 |
| race_prim | 12514 | 4.48 | 4.48 | 4.48 | +0.00 | +0.00 |
| race_anch | 25648 | 5.01 | 5.18 | 5.11 | -0.17 | -0.09 |
| att_race | 15944 | 5.64 | 7.24 | 5.64 | -1.61 | +0.00 |
| att_att | 10369 | 9.56 | 9.56 | 9.56 | +0.00 | +0.00 |
| att_prim | 9326 | 7.95 | 7.99 | 7.95 | -0.04 | +0.00 |
| att_anch | 10088 | 9.99 | 10.29 | 9.99 | -0.30 | +0.00 |
| prim_race | 20775 | 7.98 | 8.19 | 7.98 | -0.21 | +0.00 |
| prim_att | 13243 | 9.11 | 9.11 | 9.11 | +0.00 | +0.00 |
| prim_anch (shared) | 9548 | 8.81 | 8.86 | 8.81 | -0.04 | +0.00 |
| anch_race | 29037 | 12.46 | 11.50 | 11.26 | +0.96 | +1.20 |
| anch_att | 16666 | 10.24 | 10.26 | 10.24 | -0.03 | +0.00 |
| **Weighted avg** | **207484** | **7.94** | **8.03** | **7.78** | **-0.09** | **+0.16** |

11 of 13 standard pair NNs match S8 exactly because S9 inherits S8's weights
for those pairs. Only `race_anch` and `anch_race` diverge from S8 because
positions in those pairs can be routed to a backgame NN: `opponent_bg`
improves `race_anch` slightly (-0.09 vs S8), but `player_bg` regresses
`anch_race` materially (+1.20 vs S8) on GNUbg-benchmark player backgame
positions. The weighted average is slightly worse than S8 (+0.16) because the
large `anch_race` subset (29,037 positions) dominates.

### S9 Multi-Ply Contact Benchmarks

Full 107,484-scenario contact.bm at 1/2/3-ply; 4-ply on step=21 subsample
(~5,119 scenarios) due to per-scenario cost. 32-thread multi-ply evaluation.

| Level | S9 Contact ER | S8 Contact ER | S5 Contact ER | S9 Time |
|-------|--------------|---------------|---------------|---------|
| 1-ply | 9.57 | 9.49 | 9.87 | 0.8s |
| 2-ply | **7.99** | 8.44 | 8.42 | 272s |
| 3-ply | **6.92** | 7.76 | 7.65 | 1,824s |
| 4-ply (subsample) | **6.41** | 7.66 | — | 845s |

At 1-ply S9 is slightly worse than S8 (+0.08 ER), but at every higher ply S9
pulls ahead — **−0.45 at 2-ply, −0.84 at 3-ply, −1.25 at 4-ply**. The deeper
search compensates for the `player_bg` 1-ply weakness, while the backgame NN's
better representation of backgame outcomes is amplified by multi-ply
recursion. The 4-ply subsample (step=21) tracks the 3-ply full-dataset ER
within sampling variance.

### S9 Top-100 Worst Positions Benchmark

Top-100 worst 1-ply scenarios from 207,484 total (contact + crashed), selected
using S9 strategy at 1-ply. Benchmark run: 2026-05-18, RTX 4070S / Windows. The
top-100 split was 21 contact / 79 crashed. N-ply and XG Roller levels run at 4
threads per documented pair-strategy constraint (segfaults at 8+ threads with
pair strategy at 3-ply decision depth).

| Strategy | Settings | ER | Time |
|----------|----------|------|------|
| 1-ply | — | 460.07 | <1s |
| 2-ply | TINY filter | 266.40 | <1s |
| 3-ply | TINY filter | 277.84 | 5.8s |
| 4-ply | TINY filter | 277.50 | 25.9s |
| XG Roller | 42t, trunc=5, dp=1 | 272.27 | 67.2s |
| XG Roller+ | 360t, trunc=7, dp=2, late=1@2 | 257.11 | 527.2s |
| XG Roller++ | 360t, trunc=5, dp=3, late=2@2 | 249.67 | 1395.7s |

**Note:** S9 top-100 ERs are not directly comparable to S5/S6/S7/S8 top-100 ERs
because the top-100 worst positions differ between models (selected by each
model's own 1-ply errors). 2-ply happens to beat 3-ply/4-ply on this top-100
because the worst-case 1-ply positions are mostly crashed positions where the
TINY 1-ply prefilter occasionally drops the right move from 3/4-ply rescoring;
XG Roller++ at 249.67 is the strongest evaluator and matches the expected
ordering.

## Stage 10 & Stage 11 (24-NN Backgame-Aware Phased Model — Bundled)

`stage11r` (S11R2) was the production model through `v5.0.0` and remains
registered and bundled in `v6.0.0` wheels (24 NNs: Stage 9's 17 pair NNs with
Stage 5's 200h pure-race net + 7 specialized backgame/containment/snake/massive
NNs). It is `stage11` (S11R1) with the seven specialists retrained upstream on
Stage-11-played rollouts and the snake rule widened; the standard nets are
identical, so ordinary play is unchanged. The Stage 11 figures in this file and
the linked pages were measured with S11R1.

| `snake broad` reference (1,573 decisions), PR 1P / 2P / 3P / 1T / 2T | M4 Pro (this fork) | Upstream |
|---|---|---|
| S11R2 as installed (retrained snake net, new snake rule) | 13.47 / 12.37 / 11.64 / 9.32 / 6.81 | 14.16 / 13.90 / 11.64 / 8.65 / 6.59 |
| S11R1's snake net in S11R2, old snake rule | 29.15 / 28.67 / 18.29 / 21.61 / 17.66 | — |
| S11R1's snake net in S11R2, new snake rule | 30.19 / 28.92 / 21.29 / 19.75 / 15.92 | — |

The M4 Pro figures were measured on 2026-12-02 with `scripts/score_backgame_pr.py`
(see [S11R2](model-history.md#s11r2-stage11r) for the method and upstream's
comparison rows). Against GNUbg 2-ply from the snake seed, S11R2 won 57.9% of
1,000 luck-adjusted one-point matches upstream (48.8% before); that match test
needs upstream's head-to-head framework and has not been re-run here.

- Benchmark PR rollout sample (1-in-20 sample, Stage 5 rollout & XG 4-ply referee):
  see [docs/benchmarking.md](benchmarking.md#benchmark-pr-rollout-sample-this-fork).
- Detailed Stage 10 / Stage 11 / 11p / 11s / 11m development benchmarks and backgame
  folder PRs: see [docs/model-history.md](model-history.md#backgame-stages-s10-s11-s11p-s11s-s11m-and-cube-scoring-investigation).
- Cross-engine money, match, and Paskogammon PR studies against XG: see
  [docs/xg-comparison.md](xg-comparison.md).

## Stage 13 (DCFN v6.3 Direct-Cubeful Engine — v6.0 Production Default)

`stage13` (`models/sl_s13_cubeful.dcfn`, 22.9 MB) is the `PRODUCTION_MODEL`
starting in NeonGammon `v6.0.0`, while `stage11r` remains bundled in wheels.
Native Apple Silicon M2+ (`ARMv8.6-A`, `neon_i8mm_fp16`) kernels execute the
FP16 stems and packed INT8 (`vusmmlaq_s32` / `vusdotq_s32`) linear layers with
exact float32 parity against scalar C++ (`6.4×` faster trunk inference, `5.8×`
faster 1T rollouts).

### M4 Pro Stage 13 Latency (`neon_i8mm_fp16`, 2026-12-19)

| Level | `CONTACT` cold / rollout ms/pos | Notes |
|---|---:|---|
| `1ply` | 0.15 ms | Single-thread cold `cube_action` (`0.01 ms` cached) |
| `2ply` | 0.71 ms | 8 threads cold `cube_action` (`2.4×` vs scalar) |
| `3ply` | 4.82 ms | 8 threads cold `cube_action` (`2.5×` vs scalar) |
| `truncated1` (1T) | 10.17 ms | 72 trials, trunc-5 (`5.8×` vs scalar) |
| `truncated2` (2T) | 76.78 ms | 360 trials, trunc-7 |
| `truncated3` (3T) | 139.48 ms | 360 trials, trunc-7 |

Levels from 3-ply up have become slower since. [CPU time compared](#cpu-time)

### Stage 13 Free Doubles (2026-12-24)

Stage 13 undervalued doubles that risk nothing, at match scores where losing at
the current cube already costs the match. [Rules](multi-ply.md#free-doubles-in-stage-13)

353 checker decisions at 11 such scores, before and after the fix, against
Stage 11R 3-ply. Errors are the mean equity error of the best play. Changes in
play loss are per decision, with 95% bootstrap intervals over positions.

| Level | Free double held by | Equity error before | Equity error after | Change in play loss |
|---|---|---|---|---|
| 1-ply | opponent | -0.011 to +0.098 | -0.003 to +0.007 | -0.0006 [-0.0011, -0.0001] |
| 1-ply | mover | -0.009 to +0.006 | -0.007 to +0.007 | -0.0002 [-0.0005, 0.0000] |
| 2-ply | opponent | -0.022 to -0.011 | -0.020 to -0.010 | 0.0000 [-0.0001, +0.0001] |
| 2-ply | mover | -0.096 to -0.003 | -0.012 to -0.007 | -0.0011 [-0.0023, -0.0004] |
| 3-ply | opponent | -0.016 to +0.001 | -0.005 to 0.000 | -0.0004 [-0.0006, -0.0002] |
| 3-ply | mover | -0.001 to +0.007 | -0.001 to +0.008 | +0.0001 [-0.0001, +0.0002] |

- After the Crawford game, the trailer waited without being too good to double in
  221, 171 and 189 of 400 cube decisions at 1-, 2- and 3-ply. Now that never happens.
- Results are bit-identical in 84 sets of money and match contexts where no free
  double can arise (1- to 3-ply and 1T).
- Money play and equal scores execute at most 0.4% more instructions, scores with a
  free double up to about 10% more.
- The positions are the same at every score, and the referee is a search, not a
  rollout. The effect on match PR has not been measured.

### Stage 13 Five-Point `DifficultyPolicy` Calibration (M4 Pro, 2026-12-19)

Validated with `scripts/calibrate_difficulty.py validate --matches 60 --workers 8 --reference 3ply`
(240 five-point matches total vs. Stage 13 `Full Strength`, 20% turn sample
scored against Stage 13 3-ply):

| Preset | Profile `(checker_limit, checker_temp, cube_limit, cube_temp)` | Live PR | 95% Bootstrap CI | Matches Won (of 60) |
|---|---|---:|---|---:|
| `Beginner` | `(0.240, 0.220, 0.100, 0.045)` | 25.80 | 23.45–28.12 | 3 |
| `Casual` | `(0.150, 0.125, 0.060, 0.025)` | 15.90 | 14.46–17.29 | 10 |
| `Intermediate` | `(0.090, 0.095, 0.030, 0.012)` | 7.57 | 6.66–8.57 | 21 |
| `Full Strength` | 3-ply checker / 2-ply cube | 0.26 | 0.04–0.62 | 30 |

The referee here is the 3-ply search `Full Strength` plays with, so its 0.26 is
not a measure of strength. Rollouts put 3-ply at about
[0.3 PR in money and 0.4 in five-point matches](#stage-13-search-and-rollout-fixes-2026-12-23).
Since 2026-12-23 it also decides the cube at 3-ply.

### Stage 13 Search and Rollout Fixes (2026-12-23)

**Result.** With 2T checker play and 3T cube decisions, Stage 13 scores 0.11 PR in
money games and 0.18 in five-point matches on held-out positions. Money games are
below 0.2 with 95% confidence, five-point matches are not. A
[stronger setting](#more-trials-and-a-second-stop-2026-12-25) should bring matches below
0.2 too, but its test on fresh matches has not been graded.

PR is the mean equity error per decision times 500, on the 500 money games of
`data/money_benchmark` and the 130 five-point matches of
`data/match_benchmark/5pt`. Tuning used money games 1–250 and matches 1–65,
confirmation the rest. A hash splits the positions into quarters. Intervals are
95%, from resampling whole games.

#### Held-out result (2026-12-24)

2T checker play with the 3-ply screen, cubes at 3T, on three quarters of the
confirmation positions (6,436 money and 6,710 match decisions). At that time 3T valued
its trials only after 7 half-moves.

| Referee | Money | Match |
|---|---:|---:|
| Best judge for each play | 0.108 [0.088, 0.129] | 0.177 [0.133, 0.230] |
| First referee | 0.189 [0.143, 0.243] | 0.247 [0.190, 0.308] |
| Stage 11 files of this repository | 0.326 [0.243, 0.438] | 0.344 [0.267, 0.436] |

- **First referee:** upstream's Stage 13 reference files (commit `456d3bf`, not
  shipped here). Unclear cube decisions get two full rollouts of this build,
  because the files predate the fix for the shared board of no double and
  double/take, which favours doubling.
- **Best judge for each play:** the files are rollout-grade only for close plays.
  Those were rolled out to the end at 3-ply, to a standard error of about 0.0022.
  Clear plays were priced by a 3-ply search, middling ones by truncated
  rollouts. There, a pick that is not the file's best move is rolled out together
  with that move: two full rollouts, 1,296 trials each, 2-ply play, same dice. They
  confirmed none of the file's charges on 19 such picks.
- **Stage 11 files:** their best plays score about 0.3 PR by Stage 13's rollouts.
  They can't grade an engine near 0.2.

**Limits.** The best-judge rule was chosen after the results of other referees
were known, so this is an estimate and not a preregistered test. The referee uses
the same network as the engine, so errors they share stay hidden. Only an
independent engine such as XG can show those. Where the engine picks the file's
best move, the loss counts as zero.

#### More trials and a second stop (2026-12-25)

All 130 matches served to choose these settings, so the numbers show which one is better
and are no independent measure of strength. Loss is the mean equity error per decision
times 500, counted only over the close decisions named here.

**Cubes: value each trial after 7 and after 21 half-moves.** On 389 unclear cube decisions,
against two full rollouts each, 3T lost 0.89 with one stop at 7 and loses 0.40 with both
(average of four seeds; 0.32 with the default seed, a difference of −0.57 [−1.12, −0.17]).
More trials don't help: 1,440 instead of 360 change the loss by +0.01 [−0.09, +0.11]. This
pair is now the default of 3T.

**Checker plays: more trials.** On 1,128 close plays of matches 66–130, against upstream's
rollouts:

| Setting | Loss per close play | Against 2T |
|---|---:|---:|
| 2T | 0.451 | |
| 7 and 21, 360 trials | 0.426 | −0.025 [−0.131, +0.066] |
| 7 and 21, 720 trials | 0.294 | −0.157 [−0.287, −0.053] |
| 7 and 21, 1,080 trials | 0.250 | −0.201 [−0.335, −0.093] |
| 7 and 21, 1,440 trials | 0.215 | −0.236 [−0.385, −0.114] |

At 360 trials most of the error is dice noise. Over all decisions, 1,440 trials gain
0.080 PR [0.039, 0.131] over 2T. The recommended setting uses 1,296. 2T itself is
unchanged.

**Check on positions not used for the choice.** On 1,282 positions of matches 29–65 the
recommended setting disagrees with upstream's file in 69 decisions. Taken at face value the
file gives 0.237 PR [0.142, 0.346]. For the 63 checker plays among them it charges a total
equity of 0.436, and two full rollouts of each confirm none of it (−0.019).

**Still open: fresh matches.** 60 new five-point matches were played for a single final
test, confirmed only if the 95% interval ends below 0.2 PR. The run was stopped before any
decision was graded, so there is no result yet.

[How to use this setting](simulation.md#strongest-measured-setting)

#### What changed

First referee, one quarter of the positions:

| Setting | Money, tuning | Match, tuning | Money, confirmation | Match, confirmation |
|---|---:|---:|---:|---:|
| 3-ply | 0.308 | 0.422 | 0.304 [0.228, 0.391] | 0.389 [0.295, 0.497] |
| 2T, 2-ply screen | 0.119 | 0.128 | 0.135 [0.091, 0.189] | 0.235 [0.156, 0.330] |
| 2T, 2-ply screen, cubes at 3T | 0.128 | 0.106 | 0.129 [0.088, 0.180] | 0.197 [0.128, 0.278] |

- **Replies inside the 3-ply and 4-ply search:** 15 plays survive the PubEval
  filter, not 4. On the tuning games, 3-ply gains 0.136 PR [0.079, 0.197] in money
  and 0.128 [0.094, 0.165] in matches (Stage 11 files).
- **Separate boards for no double and double/take** in rollouts.
- **3-ply screen for 2T and 3T checker play:** up to 6 moves within 0.10. The old
  one, 5 within 0.08 at 2-ply, left out better plays worth up to 0.08 PR. The new
  one leaves out less than 0.01. Checker PR changes by −0.021 [−0.048, −0.005] in
  matches and +0.004 [−0.014, +0.026] in money. By the first referee the new screen
  looks worse, 0.181 against 0.147 on average, because it charges moves its files
  never rolled out.

#### CPU time

CPU time per decision against the version before these changes, one thread. Two runs on
different random match positions, 3 to 60 per run and cell. Rough, because other jobs
were running:

| Level | Checker play | Cube |
|---|---:|---:|
| 3-ply | 1.5× | 1.8–2.2× |
| 4-ply | 2.0–2.4× | 2.1× |
| 2T | 1.1–1.4× | 1.0–1.2× |
| 3T | 4.0–4.2× | 3.5–3.6× |

1-ply and 2-ply are unchanged. `DifficultyPolicy` Full Strength also pays for deciding
the cube at 3-ply instead of 2-ply.

Scripts and the exact commands are in
[scripts/experiments/stage13_pr](https://github.com/HendrikReh/neongammon/tree/main/scripts/experiments/stage13_pr).
