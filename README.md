<h1 id="neongammon">
  <img src="docs/assets/neongammon-banner.svg" alt="NeonGammon — Neural backgammon engine" width="100%">
</h1>

**[Download NeonGammon 5.0.0](https://github.com/HendrikReh/neongammon/releases/tag/v5.0.0)** ·
[Engine handbook](https://hendrikreh.github.io/neongammon/) ·
[Python API](https://hendrikreh.github.io/neongammon/api/) ·
[Build from source](#installation--building-on-apple-silicon) ·
[License](#license)

**NeonGammon ranks backgammon moves and evaluates doubling decisions.**
Use the command line to check a position, or use Python to run rollouts and
simulate complete matches. This Apple Silicon fork of
[Open Sage](https://github.com/markbgsage/bgsage) pairs a C++17 engine with
[Python bindings](cpp/pybind/).

**Apple Silicon · macOS 14 or later · CPython 3.10–3.14**

Looking for a board to play on? [NeonDojo](https://hendrikreh.github.io/neondojo/)
includes its own Rust port of NeonGammon. You can skip the Python installation.

## Quick start

### Install and check the engine

Choose the wheel that matches your native arm64 Python. For example, `cp312`
means CPython 3.12. These commands use the GitHub CLI signed in to an account
with repository access. If you already have the wheel, put it in `wheelhouse/`
and skip the `gh release download` command.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
wheel=neongammon-5.0.0-cp312-cp312-macosx_14_0_arm64.whl
gh release download v5.0.0 --repo HendrikReh/neongammon \
  --pattern "$wheel" --dir wheelhouse --skip-existing
python -m pip install --only-binary=:all: "./wheelhouse/$wheel"
python -m neongammon probe --level 2ply --threads 2
```

Look for **`PROBE OK`**. The probe checks the SHA-256 digests of the bundled
weights and bearoff database, ranks a checker play and evaluates the cube.
If it fails, run `python -m neongammon info` in the same environment.

### Play the opening 3–1

With no board argument, `eval` uses the starting position.

```sh
python -m neongammon eval --dice 3 1 --level 2ply --top 3
```

| Play | Equity | Difference from best | Win chance |
| --- | ---: | ---: | ---: |
| **`8/5 6/5`** | **+0.2339** | **0.0000** | **55.4%** |
| `24/23 13/10` | −0.0160 | −0.2499 | 49.5% |
| `13/10 6/5` | −0.0186 | −0.2525 | 49.8% |

The best move makes the 5-point. Notice that the third play wins slightly
more often than the second. **Equity** also accounts for the value of the
outcomes, so the two rankings can differ. These figures use the 5.0.0 wheel
at 2-ply with the default money-game rules.

### Should the opponent double?

`checker_play` returns each resulting board from the mover’s perspective.
Use `flip_board` once to put the opponent on roll before asking about the cube.

```python
from neongammon import BgBotAnalyzer, STARTING_BOARD, flip_board
from neongammon.text_export import compute_move_notation

engine = BgBotAnalyzer(eval_level="2ply", parallel_threads=2)
plays = engine.checker_play(STARTING_BOARD, 3, 1)
best = plays.moves[0]
print(compute_move_notation(STARTING_BOARD, best.board, 3, 1))

reply = flip_board(best.board)
cube = engine.cube_action(reply, cube_value=1, cube_owner="centered")
print(cube.optimal_action)
```

Expect `8/5 6/5` followed by `No Double`. To reproduce a match decision,
include the away scores and Crawford state as well as the board, cube
value and owner. [Board, score and cube inputs](docs/api.md#board-score-and-cube-inputs)

### Simulate a game

```python
from neongammon import BgBotAnalyzer, Difficulty, DifficultyPolicy, simulate_game

players = (
    DifficultyPolicy(Difficulty.INTERMEDIATE),
    BgBotAnalyzer(eval_level="2ply", parallel_threads=2),
)
game = simulate_game(players=players, seed=1)
print(len(game["turns"]), "turns")
```

Each turn records the board, dice and cube decision. Keep the seed and player
settings to repeat a game, or use [`simulate_match`](docs/simulation.md)
to play through a match with scoring and the Crawford rule.

## Evaluation levels

NeonGammon uses the **XG convention**. A raw network evaluation counts as
**1-ply**, equivalent to **0-ply** in GNU Backgammon and PureTD.

| `eval_level` | What it does |
| --- | --- |
| `1ply` | Evaluates the board directly and uses the Janowski model for cubeful equity. |
| `2ply`, `3ply`, `4ply` | Searches future rolls and replies. Start with `2ply` for interactive analysis. |
| `truncated1` | Plays 72 trials to a depth of five half-moves using 1-ply play. |
| `truncated2` | Plays 360 trials to seven half-moves with a 2-ply first move. |
| `truncated3` | Plays 360 trials to seven half-moves using 3-ply early, then 2-ply. |
| `rollout` | Plays full games, with 1,296 trials by default and an optional target standard error. |

[Search and move filters](docs/multi-ply.md) · [Rollout settings](docs/rollout.md) · [Python examples](docs/api.md#rollout-python-examples)

## Interfaces

| Task | Entry points |
| --- | --- |
| Check an installation or script an evaluation | [`info`, `probe` and `eval`](docs/api.md) |
| Rank moves or evaluate a resulting board | [`checker_play`](docs/api.md#1-checker-play-analytics), [`post_move_analytics`](docs/api.md#2-post-move-position-analytics) and their batch APIs |
| Inspect double, take and pass equities | [`cube_action` and `cube_decision`](docs/api.md#3-cube-action-analytics) |
| Measure roll luck or evaluate a bearoff | [`roll_luck`](docs/api.md#7-luck-per-roll-dice-fortune), [`epc` and the bearoff database](docs/bearoff.md) |
| Choose an opponent | [Difficulty presets](docs/simulation.md#opponent-difficulty) or the [PureTD checker policy](docs/simulation.md#puretd-checker-policy) |
| Trace a call into C++ | [Python analyzer](python/neongammon/facade.py) · [pybind11 module](cpp/pybind/bindings.cpp) · [C++ analysis session](cpp/include/bgbot/analyzer_session.h) |

## What it contains

The production evaluator, **Stage 11R** (`stage11r`, S11R2), selects among
17 game-plan networks and seven specialists for backgames, containment and
Snake positions. It also uses an exact one-sided bearoff database.
Apple’s Accelerate framework handles batched evaluations.
[Engine behavior](docs/engine.md) · [Model history](docs/model-history.md)

### How does it compare to XG?

In a [study of 290 seven-point matches](docs/xg-comparison.md#match-pr-agreement-on-real-matches),
the mean difference across 580 player ratings was **+0.002 PR** (Sage minus XG).
The standard deviation of the differences was **0.37 PR**. Individual ratings
could differ even when the averages agreed. The study used 3-ply analysis with
a truncated rollout on disagreements and retains the historical Sage name.

The [rollout studies](docs/xg-comparison.md#rollout-pr-analysis) measure the
quality of each engine’s own decisions. The ordering changes with the
reference rollout. See the [benchmark methods](docs/benchmarking.md)
and [strength references](docs/strength-references.md) for the protocols.

## Installation & Building on Apple Silicon

Use the [wheel](#install-and-check-the-engine) for normal Python or CLI use.
To modify the C++ engine, install Xcode Command Line Tools and run the
following from the repository root in a fresh shell.

```sh
python3.12 -m venv build/venv
source build/venv/bin/activate
python -m pip install numpy pybind11 cmake ninja pytest mlx
cmake -S . -B build/cmake_accel -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
ninja -C build/cmake_accel bgbot_cpp
module="$(basename build/cmake_accel/bgbot_cpp*.so)"
rm -f "build/$module"
cp "build/cmake_accel/$module" build/
PYTHONPATH="$PWD/build:$PWD/python" python -m pytest -q tests
```

After C++ edits, repeat the build, replacement and test steps starting at
`ninja`. Remove the old extension before copying the new one. Overwriting it
in place can leave macOS with a stale code signature and kill the next import
(exit 137). Accelerate is on by default. Configure with
`-DBGBOT_USE_ACCELERATE=OFF` to use the NEON delta kernels.

### Local verification and releases

Run `scripts/verify_local.sh` on Apple Silicon to check committed `HEAD` in a
clean worktree with native sanitizer tests and pytest. Add `--package` to
verify the source distribution, installed wheel and CLI.
[Release checklist and wheel builds](docs/releasing.md)

## NeonGammon Stage 12 in NeonDojo

The standalone wheel uses **Stage 11R**. The optional Python
[`PureTDPolicy`](docs/simulation.md#puretd-checker-policy) delegates checker
play in Jacoby money games to PureTD and keeps cube decisions in NeonGammon.

[Experimental Stage 12](https://github.com/HendrikReh/neondojo/blob/main/docs/neongammon-native.md#experimental-stage-12)
runs only in NeonDojo’s Rust engine. It combines PureTD networks and a
two-sided bearoff table with NeonGammon’s Snake specialist, search, cube
rules, rollouts and difficulty presets. In a NeonDojo source build, launch
with `NEONDOJO_NEONGAMMON_MODEL=stage12` and select **NeonGammon**.
Selecting **PureTD** runs its independent engine.

## NeonGammonSuite training

[PureTD](https://hendrikreh.github.io/puretd/) trains the shared Prob5 and
cubeful money networks. NeonGammon provides the Stage 11R reference,
specialists and benchmark data. NeonDojo validates the combined engine.
[Reserve the shared Mac](https://github.com/HendrikReh/puretd/blob/main/experiments/suite/README.md#reserve-the-mac)
before a heavy run. Keep experimental weights outside the release wheel.

## Documentation

- **Use the engine** · [Handbook](https://hendrikreh.github.io/neongammon/) · [API](docs/api.md) · [Simulation](docs/simulation.md) · [GNUbg configuration](docs/api.md#gnubg-path)
- **Study the models** · [Training with MLX](docs/training.md) · [Benchmarks](docs/model-benchmarks.md) · [Model history](docs/model-history.md)
- **Contribute** · [Repository guidance](AGENTS.md) · [Handbook checks](docs/releasing.md#verify-and-publish-the-handbook) · [Changelog](CHANGELOG.md)

## License

The **engine and Python package** remain under the [Mozilla Public License 2.0](LICENSE).
This includes Open Sage code and modifications to it, the trained weights in
`models/` and the bearoff database in `data/`. Commercial use of these components
remains permitted under the MPL. When distributing modified MPL files, make the
corresponding source available to recipients under the MPL.

The [NeonGammon Additions Noncommercial License](docs/LICENSE-NONCOMMERCIAL.md)
covers only the listed independent scripts, tests, documentation and artwork.
Commercial use of those additions requires separate permission. Earlier grants
remain in force. Files outside that list retain their existing terms.

Upstream files retain Mark Higgins’s copyright notices. Copyright © 2026
Hendrik Reh for his original contributions to this fork of Open Sage.
