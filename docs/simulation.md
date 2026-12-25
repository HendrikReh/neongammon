# Recorded game and match simulation

The public package exports `simulate_game`, `simulate_match`, `GameConfig`,
`SimulationCancelled` and `SimulationLimitExceeded`. The package contains the
implementation; no repository scripts, external host app, account or network
are needed. Python orchestrates rules and records; the native engine generates
legal moves, detects game results, and evaluates decisions.

```python
import json
from neongammon import BgBotAnalyzer, GameConfig, simulate_game, simulate_match

players = (
    BgBotAnalyzer(eval_level="1ply", parallel_threads=1),
    BgBotAnalyzer(eval_level="2ply", parallel_threads=1),
)
game = simulate_game(seed=42, players=players)
match = simulate_match(match_length=5, seed=42, players=players)
with open("match.json", "w", encoding="utf-8") as f:
    json.dump(match, f)
```

For a custom category, pass a validated pre-roll board through
`GameConfig(start_board=tuple(board), player_on_roll=1, cube_value=2,
cube_owner="player", jacoby=False)`. Boards are mover-relative, with positive
points for the mover, negative for the opponent, nonnegative bars at 25 and 0.
The initial mover is player 1 or 2; cube ownership is relative to that mover.
Explicit boards use ordinary dice, including doubles, on their first turn.
Use `first_roll=(6, 2)` with an explicit board to fix those first dice.
`start_board=None` invokes the standard opening contest: reroll ties, winner
plays both dice, and no opening cube offer. It ignores `player_on_roll`.

Unlimited games default to Jacoby and a maximum cube of 1024. Jacoby suppresses
gammons/backgammons only while the cube remains centered. Pass awards the cube
before doubling; taking doubles the cube and gives ownership to the taker.
Pass `gammonless=True` (Stage 13 unlimited only) to score every win as a single
at the current cube (disabling Jacoby), and `beaver=True` (unlimited only) to
allow optional beavers (where the responder immediately redoubles to `4 × cube`
while retaining cube ownership).
Only the owner or either player with a centered cube can offer a double.
Before asking a policy, the simulator checks cube ownership, the cube cap,
Crawford status and whether the roller can already win the match with a single
at the current cube value. An ineligible roller proceeds to checker play.

Matches start at 0-0, use score-aware evaluations, disable Jacoby, apply Crawford
once (including the one-point match), and resume doubling after Crawford.
Scores cap at the match target, while each game retains raw `points` separately
from `points_awarded`. Low-level `GameConfig` can supply a game's match context;
the complete-match driver currently starts at 0-0.

Raccoons, resignations and automatic opening doubles are not supported.
The default complete-match budget is 10,000 recorded turns across all games;
`max_total_turns` can change it within a bounded range. This limits transcript
memory as well as computation. Games also have individual `max_turns` limits.
Policy calls receive `beaver=cfg.beaver` (default `False`) and, when
`cfg.gammonless` is `True`, `gammonless=True`. A turn limit raises
`SimulationLimitExceeded`, without inventing a winner. Caller cancellation raises
`SimulationCancelled`; provide a `cancel` callback to check between decisions. A
native evaluation already in progress must finish before cancellation takes effect.

Results are versioned JSON-compatible dictionaries. Game `turns` retain every
decision's pre-roll board, player, cube and away/Crawford context, cube action,
dice, post-move board and checker-time cube state. Cube context before a double
and checker context after a take are intentionally separate. A pass has no dice
or checker play. Boards remain in that turn's mover perspective; player IDs
remain absolute throughout. Match games contain start and end scores and their
individual replay seeds. Analyze recorded positions separately when reference
analytics, alternative moves, rollout standard errors or PR are needed.

The random generator is isolated per game; a match derives a deterministic
seed for each game. Save seeds, policy settings, model/engine build and rules.
Reproducibility holds within the same engine build and deterministic policies,
not across model upgrades, platforms or floating-point compiler changes. An
external policy is responsible for its own randomness. A seed alone is not
independent validation evidence; split research by complete games or matches.

For bespoke strategies, pass two objects implementing `checker_play` and
`cube_action` with the `BgBotAnalyzer` signatures and result shapes. A policy
can also implement `select_checker_move` with the same position, dice and cube
arguments and return the selected board directly. The simulator checks that
board against the native legal moves. Cube responses are
queried from the responder's policy with the **doubler's perspective**, because
the public cube API's `should_take` describes the opponent's action. Do not flip
that board before returning `should_take`. The API never runs arbitrary code
received over a network. For batches, use processes and independent seeds;
avoid sharing mutable analyzers concurrently. In a host application, run large
batches in paced background worker jobs rather than inside the request/API process.

## Opponent difficulty

Use a `DifficultyPolicy` in either player slot. The four presets in order of
increasing strength are `beginner`, `casual`, `intermediate`, and
`full_strength`. The `Difficulty` enum provides the same values. Use a fresh
policy per player and match to replay its choices with the same seed.
`policy.reseed(seed)` restarts its random stream. Pass `analyzer=` and
`cube_analyzer=` to supply the checker and cube evaluators. Full Strength
defaults to 3-ply checker play and cube decisions with one shared analyzer.
The public `Policy` protocol types the direct move and cube decision methods.

```python
from neongammon import Difficulty, DifficultyPolicy, simulate_match

match = simulate_match(
    match_length=5,
    seed=42,
    players=(
        DifficultyPolicy(Difficulty.BEGINNER, seed=101),
        DifficultyPolicy(Difficulty.FULL_STRENGTH, seed=102),
    ),
)
```

A policy can also make decisions for an interactive opponent through
`select_checker_move` and `cube_decision`. Its cube result's `should_double`
and `should_take` are the policy choices. The equities and optimal action
describe the underlying analyzer's recommendation. Use `BgBotAnalyzer` for
reviewing the player's decisions. Starting in v6.0, the four presets are
re-calibrated for **Stage 13** (`Beginner` 25.80 PR, `Casual` 15.90 PR,
`Intermediate` 7.57 PR in five-point matches, scored by Stage 13 3-ply).
`Full Strength` plays at 3-ply itself, so its 0.26 PR there only shows how it
differs from its own search. Rollouts put 3-ply at
[about 0.3 to 0.4 PR](model-benchmarks.md#stage-13-search-and-rollout-fixes-2026-12-23). See the
[Stage 13 five-point difficulty calibration](model-benchmarks.md#stage-13-five-point-difficultypolicy-calibration-m4-pro-2026-12-19)
and historical [Stage 11 profiles](model-benchmarks.md#five-point-difficulty-profiles)
for measured PR and match conditions.

### Strongest measured setting

Full Strength plays at 3-ply. Rollouts are stronger and take longer. The strongest
setting measured so far rolls out checker plays 1,296 times, values each trial after 7
and after 21 half-moves, and decides the cube with 3T:

```python
from bgbot_cpp import TrialEvalConfig
from neongammon import BatchModels, BgBotAnalyzer, Difficulty, DifficultyPolicy

models = BatchModels()
strongest = DifficultyPolicy(
    Difficulty.FULL_STRENGTH,
    checker_analyzer=BgBotAnalyzer(
        eval_level="rollout", models=models, parallel_threads=10, n_trials=1296,
        truncation_depth=(7, 21), truncation_ply=2,
        decision_ply=2, late_ply=1, late_threshold=1, cube=TrialEvalConfig(ply=2),
        filter_max_moves=10, filter_threshold=0.06,
    ),
    cube_analyzer=BgBotAnalyzer(eval_level="truncated3", models=models, parallel_threads=10),
)
```

It takes about 28 core-seconds per decision on average. On old five-point matches it loses about
half as much on close checker plays as 2T, which suggests a PR near 0.1. A test on fresh
matches has not been graded yet. `eval_level="truncated2"` for checker plays is several
times faster and scored 0.11 PR in money games and 0.18 in five-point matches.
[Results and limits](model-benchmarks.md#more-trials-and-a-second-stop-2026-12-25)

## Luck-adjusted head-to-head (`neongammon.h2h`)

For engine-vs-engine comparisons with variance reduction, use
`run_head_to_head()` (or `python -m neongammon.h2h`). It plays parallel
unlimited games (`match_length=0`) or one-point matches (`match_length=1`)
across `sage` (`stage13` or `stage11r`), `gnubg` (`GnuBgPolicy`), and `puretd`
(`PureTDPolicy`), scoring each roll's luck against a fixed 2-ply No-Double
reference table and reporting raw, luck, and luck-adjusted PPG with paired
standard errors and 95% confidence intervals.

```python
from neongammon import run_head_to_head

report = run_head_to_head(
    player_a="1ply",
    model_a="stage13",
    player_b="1ply",
    model_b="stage11r",
    reference_model="stage13",
    games=100,
    seed=42,
)
print(report["summary"]["adjusted"])
```

Supports custom `start_board`, `start_board_perspective` (`"on_roll"` /
`"off_roll"` with alternating openers), fixed `first_roll`, `beaver=True`,
`gammonless=True`, and per-seat decision overrides (`gammonless_a` /
`gammonless_b`).

## PureTD checker policy

Pass `PureTDPolicy` as a player in `simulate_game()` to use PureTD’s cubeful
model for checker play in Jacoby money games. By default, the policy uses the
production analyzer (`stage13` in v6.0; pass `analysis=BgBotAnalyzer(weights=WeightConfig.from_model("stage11r"), eval_level="2ply")` for Stage 11R) at 2-ply for doubling and take/pass decisions.
The analyzer also handles checker play in matches (including Crawford games),
money games without Jacoby, calls with beavers enabled, and positions where
the cube has reached its cap or the configured cap is below 64. Simulations
with omitted `players` use the production 1-ply analyzer on both sides.
[Engine behavior](engine.md)

### Build and export on Apple Silicon

The NeonGammon v6.0 wheel bundles both Stage 13 (`stage13`) and Stage 11 R2 (`stage11r`). To use PureTD, supply an arm64 C
library with ABI 7 and an exported cubeful money checkpoint. Filtered search
also requires the `bgc_set_search` symbol. The steps below use the tested
upstream ABI 7 revision and its published four-layer cubeful checkpoint.
The `HendrikReh/puretd` v0.1.1 release uses C ABI 6.
[Pinned upstream C API](https://github.com/alexstrehl/puretd/tree/9c9e5138364a24ab7b907c59262c7255e804e948/c_api) · [PureTD fork C header at v0.1.1](https://github.com/HendrikReh/puretd/blob/b0ea05077f9cdf597ecf9b12189c4d0c56e547fa/c_api/puretd.h)

Run this from the directory where you want to keep the PureTD files. The
reference backend needs the Xcode Command Line Tools. The export environment
uses PyTorch and NumPy to convert the published checkpoint into a native
`BGNV` weights file. The policy loads that file directly at runtime.

```sh
git clone https://github.com/alexstrehl/puretd.git build/puretd-src
git -C build/puretd-src checkout --detach 9c9e5138364a24ab7b907c59262c7255e804e948
puretd_native="$PWD/build/puretd-native"
PORTABLE=1 OUT="$puretd_native" bash build/puretd-src/c_api/build.sh ref

python3 -m venv build/puretd-export-venv
build/puretd-export-venv/bin/python -m pip install numpy torch
build/puretd-export-venv/bin/python build/puretd-src/export_weights.py \
  build/puretd-src/best_models/cubeful_money_512_512_256_256.pt \
  "$puretd_native/cubeful.bin"

export NEONGAMMON_PURETD_LIBRARY="$puretd_native/libpuretd_ref.so"
export NEONGAMMON_PURETD_MODEL="$puretd_native/cubeful.bin"
```

### Run a simulation

In the Python environment where NeonGammon is installed, call
`default_money_policy()` to load the filtered policy. It searches one
opponent reply, called 2-ply in NeonGammon. It searches candidates within
0.075 equity (75 mEq) of PureTD’s best static score and includes game-ending
moves. Pass the policy for one side or both.

```python
from neongammon import BgBotAnalyzer, default_money_policy, simulate_game

policy = default_money_policy()
if policy is None:
    raise RuntimeError("Set both PureTD environment variables to compatible files")

with policy:
    opponent = BgBotAnalyzer(eval_level="2ply", parallel_threads=1)
    game = simulate_game(seed=42, players=(policy, opponent))
```

Set both environment variables to use explicit paths. With both unset in a
source checkout, the factory looks for `build/puretd/libpuretd_cblas.so` and
`build/puretd/cubeful.bin`. It returns `None` if the files are missing,
unloadable, or incompatible. Errors during move selection propagate to the
caller.

Construct `PureTDPolicy(library_path, model_path, ...)` directly to see load
errors or customize search and analyzer settings. The constructor defaults
to `checker_plies=0` (static evaluation). Pass `checker_plies=1` for one
opponent reply. At that depth, `root_filter=0.0` searches all legal
candidates. A positive filter uses the native root move filter. Pass
`analysis=BgBotAnalyzer(...)` to configure the analyzer used for cube
decisions and fallback checker play.

Use `policy.select_checker_move(board, die1, die2, ...)` for a single
decision and `policy.analysis.checker_play(...)` to rank all legal moves
with the configured analyzer. For NeonDojo’s embedded Rust engine and
its asset setup, see [NeonDojo PureTD settings](https://hendrikreh.github.io/neondojo/reference/settings/#puretd).
For the standalone engine’s published benchmarks and licensing, see
[PureTD research results](strength-references.md#puretd-and-directly-trained-cubeful-play).
