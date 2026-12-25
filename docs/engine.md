# Engine behavior

NeonGammon has two entry points for different tasks. Use `simulate_game()` or
`simulate_match()` to play out games with a policy. Use `BgBotAnalyzer` to rank
moves, examine equities, or analyze cube decisions. Starting in v6.0, the
analyzer defaults to **Stage 13** (`stage13`, DCFN v6.3 direct-cubeful engine)
at 1-ply, with **Stage 11R** (`stage11r`, S11R2) also bundled for `cubeful=False`,
legacy Janowski analysis, and NeonGammonSuite comparisons. [Simulation API](simulation.md)
· [Analyzer configuration](https://github.com/HendrikReh/neongammon/blob/main/python/neongammon/facade.py) · [Model registry](https://github.com/HendrikReh/neongammon/blob/main/python/neongammon/weights.py)

## Which engine plays the position?

The table describes default players (`stage13` in v6.0) and the optional PureTD
hybrid. Pass `WeightConfig.from_model("stage11r")` to select the bundled
Stage 11R evaluator instead.

| Situation | Checker play after the roll | Cube decision before the roll |
| --- | --- | --- |
| Filtered PureTD policy, Jacoby money game, cap of 64 or higher, cube below its cap | PureTD searches one opponent reply with a 0.075 equity filter | Default analyzer (`stage13`) at 2-ply |
| Same game once the cube reaches its cap | Default analyzer (`stage13`) at 2-ply for the remaining moves | No further doubles |
| Filtered PureTD policy, Jacoby money game with a cap below 64 | Default analyzer (`stage13`) at 2-ply | Default analyzer (`stage13`) at 2-ply when a double is legal |
| Jacoby or gammonless money game, default players | Stage 13 at 1-ply | Stage 13 at 1-ply |
| Money game without Jacoby | Stage 13 at 1-ply | Stage 13 at 1-ply |
| Match outside the Crawford game | Stage 13 at 1-ply with the match score | Stage 13 at 1-ply with the match score and match equity table |
| Crawford game | Stage 13 at 1-ply with the match score and Crawford state | No doubles |

The simulation calls the Cube policy only when a double is legal. There is no
Cube decision on the opening contest, while the opponent owns the cube, in a
Crawford game, or at the cube cap. After a take, the checker policy receives
the doubled cube value and ownership by the taker. The first roll from a
custom pre-roll position follows ordinary turn rules. [Simulation rules](simulation.md)

Explicit `players=(policy1, policy2)` take precedence. An explicit
`PureTDPolicy` defaults to no lookahead and delegates cube decisions to
its analyzer, which defaults to Stage 11 at 2-ply. It also delegates checker
play for match or Crawford contexts, money games without Jacoby, beaver rules,
and positions at the cube cap or with a configured cap below 64. Simulation
plays without beavers.
For a forced PureTD move or pass, the single legal successor is returned
directly. [PureTD policy](simulation.md#puretd-checker-policy)

`DifficultyPolicy` configures an explicit opponent preset. Beginner, Casual,
and Intermediate sample cubeful Stage 13 1-ply checker alternatives within
a preset equity-loss limit and sometimes vary close Cube decisions. Full
Strength uses 3-ply checker play and cube decisions by default.
[Opponent difficulty](simulation.md#opponent-difficulty) · [Stage 13 calibration](model-benchmarks.md#stage-13-five-point-difficultypolicy-calibration-m4-pro-2026-12-19)

### NeonDojo five-point PR benchmark

All four NeonDojo presets were scored on the same **6,912 decisions** from 130
archived five-point matches against the same **Stage 9 full-rollout reference**.
The sample contains 6,610 checker decisions and 302 cube decisions. NeonDojo's
Full Strength used Stage 11 at **3-ply for checker moves** and **2-ply for cube
decisions**.

| Preset | PR | 95% bootstrap interval |
| --- | ---: | ---: |
| Beginner | 20.26 | 19.77–20.75 |
| Casual | 15.85 | 15.48–16.21 |
| Intermediate | 9.26 | 9.04–9.48 |
| Full Strength | 0.99 | 0.91–1.09 |

The benchmark reused the archived full-rollout equities and ran 1,296 full
games for each of the 47,955 missing checker alternatives that a preset could
select. Close best-move comparisons received 2,309 additional batches. PR
pools checker and cube equity loss. For stochastic presets it uses the
expected loss under each preset's choice probabilities. The intervals use
10,000 bootstrap resamples of whole matches. [Match benchmark](xg-comparison.md#match-play)

## How Stage 13 (`stage13`, v6.0 default) evaluates board positions

Stage 13 (**DCFN v6.3**, `models/sl_s13_cubeful.dcfn`) is a unified
direct-cubeful neural engine. Rather than predicting five cubeless probabilities
and applying a post-hoc Janowski formula, Stage 13 encodes the board through
shared FP16 feature stems into specialist INT8 trunks (covering race, contact,
backgame, containment, and Snake regimes) and conditions a 78-way readout head
on the full cube and match context (cube value, ownership, Jacoby, beaver,
`max_cube_value`, `gammonless`, and match score including `>25-away`).

- **78-way cubeful outcomes:** Directly models settled cube levels
  `1, 2, 4, 8, 16, 32+`, final cube ownership (`centered`, `player`,
  `opponent`), pass vs. bearoff settlement, and single/gammon/backgammon
  multipliers, plus a dedicated cubeless probability head.
- **Chances in races:** After contact ends, the win, gammon and backgammon
  chances come from readouts of their own in the weights file. The engine
  reports no backgammon chance when the last checkers always leave the winner's
  home board in time. Equities, plays and cube decisions use neither.
  [Race chances](model-history.md#race-chances-2026-12-24)
- **No bearoff DB during evaluation:** Stage 13 evaluates bearoffs directly in
  the network without consulting `data/bearoff_1sided.db` (the bundled bearoff
  database remains available on demand for `BgBotAnalyzer.epc()` and Stage 11R).
- **Apple Silicon M2+ SIMD:** Packed INT8 linear layers use ARMv8.6-A `i8mm`
  (`vusmmlaq_s32` / `vusdotq_s32`) and FP16 stems use native NEON FP16
  conversion (`vcvt_f32_f16` / `vcvt_high_f32_f16`), delivering `6.4×` faster
  trunk inference and `5.8×` faster 1T rollouts vs. scalar C++ on M4 Pro.
- **Dropped-beaver invariant:** In unlimited play with beavers enabled, the
  doubler retains the option to drop an opponent's beaver for `-2.0` equity.

## How Stage 11R (`stage11r`, bundled) evaluates board positions

Stage 11 is a 24-network evaluator. It predicts win, gammon and backgammon
probabilities. Cube-aware evaluation also accounts for ownership and
redoubles. At 1-ply it uses Janowski's cube-life model when the cube is live.
Cube analysis compares No Double, Double/Take and Double/Pass. Match play
uses the players' scores and the match equity table, with Jacoby disabled.
[Cubeful equity](multi-ply.md#3-1-ply-cubeful-evaluation-janowski-interpolation)
· [Match play](multi-ply.md#11-match-play)

| Board situation | Stage 11 evaluation |
| --- | --- |
| Both sides are in their home boards or off, with empty bars | The one-sided bearoff database supplies endgame probabilities when enabled and available. Eligible evaluations and rollout branches can finish from the database. |
| Pure race outside the bearoff database | Dedicated race network inherited from Stage 5. |
| Ordinary contact | The combination of both players' plans selects a network. The contact plans are racing, attacking, priming and anchoring. |
| Backgames and containment | Specialized networks cover deep, middle and double-anchor backgames, plus early containment, containment, snake and massive positions. |

For contact positions, the routing tests snake, containment and massive
before the three backgame categories, then checks early containment before
using the ordinary plan pair. A snake at the root can pin its network for
contact nodes in the search. Race and bearoff positions retain their own
evaluators. This routing applies when Stage 11 evaluates the position,
including Cube decisions in the PureTD hybrid. [Network routing](https://github.com/HendrikReh/neongammon/blob/main/cpp/src/neural_net_routing.cpp)
· [Bearoff database](bearoff.md) · [Root routing](multi-ply.md#root-routing-pinned-nn-selection)

## Lookahead and move filters

| Mode | What the engine searches |
| --- | --- |
| `stage13` / `stage11r` `1ply` | Static evaluation with the current dice for checker play. Cube analysis evaluates the pre-roll position. |
| `stage13` / `stage11r` `2ply` | One opponent reply after a candidate move, weighted over the opponent's dice. Stage 13 uses its direct-cubeful search (`DirectCubefulEngine`); Stage 11R starts with up to five candidates within 0.08 equity after 1-ply scoring and can promote moves for deeper evaluation. |
| `stage13` / `stage11r` `3ply` and `4ply` | Two or three further turns. Stage 13 searches through its direct-cubeful tree; Stage 11R sends all legal moves through its cube-aware tree at these levels (cubeless search has its own iterative filters). |
| PureTD `checker_plies=0` | Static cubeful scores for all legal candidates. |
| PureTD `checker_plies=1` | One opponent reply. `root_filter=0.0` searches full width. With `root_filter=0.075`, candidates within 0.075 equity of the best static score survive, together with game-ending moves. With a single survivor, the native filter can select it immediately. |

NeonGammon uses the XG naming convention for ply. PureTD's one-reply depth
corresponds to NeonGammon's `2ply`. The two filters use their own scores and
candidate rules. In `BgBotAnalyzer.checker_play()`, use `force_boards` to give a
specific legal post-move board, such as the move actually played, the full
requested evaluation depth even if a filter would otherwise discard it.
[Cubeful checker-play implementation](https://github.com/HendrikReh/neongammon/blob/main/python/neongammon/cubeful.py) · [Multi-ply search](multi-ply.md)

## Rollouts

Select a rollout level on `BgBotAnalyzer` to compare checker alternatives or
Cube actions through repeated simulations. A truncated rollout stops at a
configured half-move depth and estimates the remaining equity. A full
rollout runs to the end, subject to endgame shortcuts where applicable.
Cubeful trials can end when a double is passed. Rollouts use stratified dice
and variance reduction, and can report standard errors for the estimates.
[Rollout methods](rollout.md)

| Analyzer level | Default trials | Truncation | Checker play during trials |
| --- | ---: | --- | --- |
| `truncated1` (1T) | 72 | 5 half-moves | 1-ply |
| `truncated2` (2T) | 360 | 7 half-moves | 2-ply for the first decision, then 1-ply. Cube and truncation evaluation use 2-ply. |
| `truncated3` (3T) | 360 | 7 half-moves; Stage 13 averages 7 and 21 | 3-ply early, then 2-ply |
| `rollout` (R) | 1,296 | Full by default | 1-ply by default. Depth, trial count and checker/Cube trial policies are configurable. |

Default game simulation uses the policies in the first table. Rollout analysis
is an explicit choice. With default weights, the trial policies use Stage 13
(`stage13`, or whichever model is configured) with the configured depths. Checker rollouts filter the move list before
spending trials. 1T filters at 1-ply. 2T, 3T and full rollouts by default
apply a wider 1-ply prefilter followed by a tighter 2-ply filter. Stage 13 filters
at 3-ply there instead ([limits](rollout.md#stage-13)). When more
than one legal candidate reaches the final filter, the analyzer aims to roll
at least two. Cubeful analysis can also promote promising moves that were
initially filtered out. Cube rollouts evaluate the decision branches from the
pre-roll position. [Rollout candidate selection](rollout.md#16-best-move-selection-via-rollout)
· [Preset and trial configuration](rollout.md#17-configuration-reference)

## Planned model format

The native loader reads `NGWT` v1 weights for a single hidden sigmoid layer. The proposed Stage 12 format would describe layer widths, activations, residual connections and normalization in a v2 header while keeping v1 weights readable.
