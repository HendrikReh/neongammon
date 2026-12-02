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
Only the owner or either player with a centered cube can offer a double.
Before asking a policy, the simulator checks cube ownership, the cube cap,
Crawford status and whether the roller can already win the match with a single
at the current cube value. An ineligible roller proceeds to checker play.

Matches start at 0-0, use score-aware evaluations, disable Jacoby, apply Crawford
once (including the one-point match), and resume doubling after Crawford.
Scores cap at the match target, while each game retains raw `points` separately
from `points_awarded`. Low-level `GameConfig` can supply a game's match context;
the complete-match driver currently starts at 0-0.

Beavers/raccoons, resignations and automatic opening doubles are not supported.
The default complete-match budget is 10,000 recorded turns across all games;
`max_total_turns` can change it within a bounded range. This limits transcript
memory as well as computation. Games also have individual `max_turns` limits.
Policy calls explicitly receive `beaver=False`; never interpret records as
simulations with those rules. A turn limit raises `SimulationLimitExceeded`,
without inventing a winner. Caller cancellation raises `SimulationCancelled`;
provide a `cancel` callback to check between decisions. A native evaluation
already in progress must finish before cancellation takes effect.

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
defaults to 3-ply checker play and 2-ply cube play on one shared model.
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
reviewing the player's decisions. See the [five-point difficulty benchmark](model-benchmarks.md#five-point-difficulty-profiles)
for measured PR and match conditions.

## PureTD checker policy

With default players, simulations use the production 1-ply analyzer for both
players. To select the filtered PureTD hybrid for a Jacoby money game, call
`default_money_policy()` explicitly. It reads `NEONGAMMON_PURETD_LIBRARY` and
`NEONGAMMON_PURETD_MODEL`, or checks `build/puretd/` when both are unset.
It returns `None` if the optional library or model is unavailable.

```python
from neongammon import default_money_policy, simulate_game

policy = default_money_policy()
if policy is not None:
    with policy:
        game = simulate_game(seed=42, players=(policy, policy))
```

For explicit `PureTDPolicy` instances, the constructor defaults to choosing
the move without lookahead. Pass `checker_plies=1`
to search one opponent reply, equivalent to NeonGammon's 2-ply depth. With one
reply, `root_filter=0.075` searches moves within 0.075 equity of PureTD's best
static estimate and includes game-ending moves. The default `root_filter=0.0`
uses full-width search. A positive filter requires a native library that
exports `bgc_set_search`.

A cubeful Stage 11 analyzer at 2 ply handles doubling, take/pass, and full
analysis by default. The same analyzer chooses the move in match play, under
non-Jacoby or beaver rules, and when the cube is already at its limit.

Supply a local [PureTD C library with ABI 7](https://github.com/alexstrehl/puretd/tree/9c9e5138364a24ab7b907c59262c7255e804e948/c_api)
and a cubeful model exported with PureTD's `export_weights.py`. The tested
checkpoint at that commit is `best_models/cubeful_money_512_512_256_256.pt`.
The policy loads both files directly and can run without importing PyTorch.
For example, if you built and exported PureTD under
`logs/puretd_comparison/native`:

```python
from neongammon import BgBotAnalyzer, GameConfig, PureTDPolicy, simulate_game

with PureTDPolicy(
    "logs/puretd_comparison/native/libpuretd_cblas.so",
    "logs/puretd_comparison/native/cubeful.bin",
    checker_plies=1,
    root_filter=0.075,
) as hybrid:
    opponent = BgBotAnalyzer(eval_level="2ply", parallel_threads=1)
    game = simulate_game(seed=42, config=GameConfig(max_cube_value=128),
                         players=(hybrid, opponent))
    opening = game["turns"][0]
    analysis = hybrid.analysis.checker_play(opening["board"], *opening["dice"],
                                            beaver=False, max_cube_value=128)
```

Use `select_checker_move(board, die1, die2, ...)` for a single decision. Use
`analysis.checker_play` to score and rank all legal moves with Stage 11.

For the PureTD preprint benchmarks (vs. Open Sage Stage 11 and GNUbg) and license summary, see [docs/strength-references.md](strength-references.md#puretd-and-directly-trained-cubeful-play).
