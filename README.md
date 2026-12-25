<h1 id="neongammon">
  <img src="docs/assets/neongammon-banner.svg" alt="NeonGammon — Neural backgammon engine" width="100%">
</h1>

**[Download NeonGammon 7.0.0](https://github.com/HendrikReh/neongammon/releases/tag/v7.0.0)** ·
[Engine handbook](https://hendrikreh.github.io/neongammon/) ·
[Python API](https://hendrikreh.github.io/neongammon/api/) ·
[Build from source](#installation--building-on-apple-silicon) ·
[License](#license)

**NeonGammon ranks backgammon moves and evaluates doubling decisions.**
Use the command line to check a position, or use Python to run rollouts and
simulate complete matches. This Apple Silicon fork of
[Open Sage](https://github.com/markbgsage/bgsage) pairs a C++17 engine with
[Python bindings](cpp/pybind/).

**Apple Silicon M2 or later (`ARMv8.6-A`) · macOS 14 or later · CPython 3.10–3.14**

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
wheel=neongammon-7.0.0-cp312-cp312-macosx_14_0_arm64.whl
gh release download v7.0.0 --repo HendrikReh/neongammon \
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
| **`8/5 6/5`** | **+0.2366** | **0.0000** | **55.4%** |
| `13/10 6/5` | −0.0185 | −0.2551 | 49.9% |
| `24/23 13/10` | −0.0234 | −0.2601 | 49.6% |

The best move makes the 5-point. **Equity** accounts for the full cubeful value
of the position, including gammons, backgammons, and future cube turns. These
figures use the 6.0.0 wheel (`stage13`) at 2-ply with the default money-game rules.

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
| `1ply` | Evaluates the board directly with Stage 13's 78-way direct cubeful network (`stage11r` uses Janowski at 1-ply). |
| `2ply`, `3ply`, `4ply` | Searches future rolls and replies. Start with `2ply` for interactive analysis. |
| `truncated1` | Plays 72 trials to a depth of five half-moves using 1-ply play. |
| `truncated2` | Plays 360 trials to seven half-moves with a 2-ply first move. |
| `truncated3` | Plays 360 trials using 3-ply early, then 2-ply, and averages their values after 7 and 21 half-moves (`stage11r` stops at 7). |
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

The default production evaluator in v6.0 is **Stage 13** (`stage13`, DCFN v6.3),
a unified direct-cubeful neural engine (`models/sl_s13_cubeful.dcfn`) that
predicts 78 mutually exclusive settled-cube outcome buckets (cubes `1` through
`32+`, final cube ownership, pass vs. bearoff, single/gammon/backgammon) plus
cubeless probabilities without consulting a bearoff database during evaluation.
It supports unlimited play (Jacoby, beavers, capped cubes, and `gammonless=True`),
arbitrary match scores (including `>25-away` via the analytic Probit+Geometric
match equity tail), recorded rollout path inspection (`record_paths()`), and
luck-adjusted head-to-head evaluation (`neongammon.h2h`).

**Stage 11R** (`stage11r`, S11R2 — 17 game-plan networks, seven backgame /
containment / Snake specialists, and the one-sided bearoff database) remains
registered and bundled in v6.0 wheels for `cubeful=False`, standalone EPC
lookups, legacy Janowski comparisons, and NeonGammonSuite benchmarking.
Select it explicitly with `WeightConfig.from_model("stage11r")` or
`--model stage11r`.
[Engine behavior](docs/engine.md) · [Model history](docs/model-history.md)

### Apple Silicon M2+ requirement (why M1 is not supported)

NeonGammon v6.0 compiles Stage 13's quantized INT8 + FP16 inference kernels for
**Apple Silicon M2 and later (`-march=armv8.6-a+fp16+dotprod+i8mm`)**, using:

- **`i8mm` unsigned×signed INT8 matrix multiply (`vusmmlaq_s32`) and mixed-sign dot products (`vusdotq_s32`)** for Stage 13's packed INT8 linear layers (6.4× faster trunk inference and 5.8× faster 1T rollouts vs. scalar C++ on M4 Pro).
- **Native ARMv8.2 FP16 vector conversion (`vcvt_f32_f16` / `vcvt_high_f32_f16`)** for Stage 13's FP16 feature stems and 78-way readout heads.

**Apple M1 (M1 / M1 Pro / M1 Max / M1 Ultra) is not supported.** The M1
microarchitecture implements **ARMv8.5-A** and lacks the **ARMv8.6-A `i8mm`**
extension (`vusmmlaq_s32` / `vusdotq_s32`). Running v6.0 release wheels or
default source builds on an M1 Mac will terminate with `SIGILL` (illegal
instruction). M1 users should stay on NeonGammon `v5.0.0`, or if building from
source for experiments, override `-march` and define `-DBGBOT_DCFN_FORCE_SCALAR`
to fall back to scalar C++ (unsupported and ~6× slower for Stage 13).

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

The standalone v6.0 wheel defaults to **Stage 13** (`stage13`) while keeping
**Stage 11R** (`stage11r`, including its Snake specialist) bundled. The optional
Python [`PureTDPolicy`](docs/simulation.md#puretd-checker-policy) delegates
checker play in Jacoby money games to PureTD and keeps cube decisions in
NeonGammon.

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
