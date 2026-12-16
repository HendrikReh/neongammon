<img src="docs/assets/neondojo-logo.svg" alt="NeonDojo logo: a torii gate whose pillars are backgammon points, in front of a checker as the rising sun" width="128" height="128">

# NeonGammon

[![Release](https://img.shields.io/github/v/release/HendrikReh/neongammon)](https://github.com/HendrikReh/neongammon/releases)
[![NeonDojo manual](https://img.shields.io/badge/NeonDojo%20manual-0969DA)](https://hendrikreh.github.io/neondojo/)
[![NeonGammon manual](https://img.shields.io/badge/NeonGammon%20manual-0969DA)](https://hendrikreh.github.io/neongammon/)
[![Platform](https://img.shields.io/badge/platform-macOS%20Apple%20Silicon%20%28arm64%29-000000?logo=apple&logoColor=white)](#installation--building-on-apple-silicon)
[![Python](https://img.shields.io/badge/python-3.10%20%E2%80%93%203.14-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![License: MPL-2.0](https://img.shields.io/github/license/HendrikReh/neongammon)](LICENSE)

NeonGammon is a neural-network backgammon engine for Apple Silicon Macs, forked from [Open Sage](https://github.com/markbgsage/bgsage). It pairs a C++17 core with a Python package, a command-line interface, and a C ABI facade for ranking checker plays, evaluating cube decisions, running rollouts, measuring roll luck, and simulating games and matches with configurable policies and calibrated opponent presets.

Use NeonGammon from Python or the CLI. The companion desktop app [NeonDojo](https://github.com/HendrikReh/neondojo) runs a Rust port in process. Both default to Stage 11R. NeonDojo also offers [experimental Stage 12](#neongammon-stage-12-in-neondojo).

> **Apple Silicon fork.** NeonGammon ([HendrikReh/neongammon](https://github.com/HendrikReh/neongammon), formerly `HendrikReh/bgsage`) targets **macOS on Apple Silicon (arm64) only**. Mobile platforms are outside the supported scope for both NeonGammon and NeonDojo. Batched neural-network evaluation runs through Apple’s Accelerate framework on the CPU matrix unit (SME on M4, AMX on M1–M3), and supervised training runs on the Apple GPU via [MLX](https://github.com/ml-explore/mlx). Upstream’s Windows, Linux, and NVIDIA/CUDA code has been removed; the sole non-macOS target is the Linux x86-64 container image used by `scripts/modal_rollout.py` for cloud rollouts.

[Quick Start](#quick-start) · [What It Contains](#what-it-contains) · [Installation & Building](#installation--building-on-apple-silicon) · [Evaluation Levels](#evaluation-levels) · [Interfaces](#interfaces) · [Comparison to XG](#how-does-it-compare-to-xg) · [Documentation](#documentation) · [License](#license)

## Quick Start

Install a prebuilt wheel following the [wheel installation and live probe guide](docs/README.md#install-and-check-the-engine), then verify the installation (including SHA-256 digests for the bundled weights and bearoff database) and evaluate a position from the CLI:

```bash
python -m neongammon probe --level 2ply --threads 2
python -m neongammon eval --dice 3 1 --level 2ply --top 3
```

From Python, use `BgBotAnalyzer` for analysis and `simulate_game()` / `simulate_match()` for play:

```python
from neongammon import (
    BgBotAnalyzer, Difficulty, DifficultyPolicy, STARTING_BOARD, flip_board, simulate_game,
)
from neongammon.text_export import compute_move_notation

# Analyze checker play and cube decisions (defaults to S11R2 / stage11r, 24-NN production model)
analyzer = BgBotAnalyzer(eval_level="2ply")
play = analyzer.checker_play(STARTING_BOARD, 3, 1)
for m in play.moves[:3]:
    notation = compute_move_notation(STARTING_BOARD, m.board, 3, 1)
    print(f"{notation}: equity={m.equity:+.3f}  win={m.probs.win:.1%}")

reply_board = flip_board(play.moves[0].board)
cube = analyzer.cube_action(reply_board, cube_value=1, cube_owner="centered")
print(cube.optimal_action, f"ND={cube.equity_nd:+.3f} DT={cube.equity_dt:+.3f}")

# Simulate a complete seeded game (or play against a calibrated difficulty preset)
game = simulate_game(seed=1)
preset_game = simulate_game(players=(DifficultyPolicy(Difficulty.INTERMEDIATE), analyzer), seed=1)
```

## What It Contains

- **24-NN production evaluator (`stage11r` / S11R2):** 17 game-plan pair networks (with Stage 5’s 200h pure-race network) plus 7 retrained backgame, containment, snake, and massive-backgame specialists, paired with an exact one-sided bearoff database (`data/bearoff_1sided.db`) and pinned SHA-256 integrity checks. See [docs/engine.md](docs/engine.md) and [docs/model-history.md](docs/model-history.md).
- **Multi-ply search & rollouts:** Parallelized CPU N-ply cubeful search with tree-based cube probabilities at 2–4 ply ([docs/multi-ply.md](docs/multi-ply.md)) and full/truncated Monte Carlo rollouts with stratified dice and variance reduction ([docs/rollout.md](docs/rollout.md)).
- **Game & match simulation:** Seeded `simulate_game()` and `simulate_match()` record turns, dice, and cube decisions. Choose calibrated opponent presets with `DifficultyPolicy`. See [the simulation guide](docs/simulation.md).
- **Optional PureTD checker play:** Add Alexander Strehl’s self-play model as a Python player for Jacoby money games. `PureTDPolicy` selects checker moves and delegates cube decisions to NeonGammon’s analyzer. Supply a compatible native library and an exported cubeful checkpoint alongside the NeonGammon installation. [PureTD setup and examples](docs/simulation.md#puretd-checker-policy) · [Research results](docs/strength-references.md#puretd-and-directly-trained-cubeful-play)
- **CLI & C ABI facade:** `neongammon` command-line tool (`info`, `probe`, `eval`) for diagnostics and scripted evaluation, plus a minimal stable C ABI in [cpp/include/bgbot/neongammon_c.h](cpp/include/bgbot/neongammon_c.h) for direct C/Rust integration.
- **Training & benchmarking framework:** CPU TD(0) self-play, Apple GPU supervised learning via MLX (`neongammon.sl_train`), Modal cloud rollouts (`scripts/modal_rollout.py`), and benchmark/XG comparison tooling.
- **Test suite & local verification:** Automated `pytest` coverage (encoding golden fixtures, cubeful/match rules, 2-ply parity, simulation, PureTD, difficulty presets, MLX training) plus ASan/UBSan native C++ unit tests.

## NeonGammonSuite training

Use PureTD’s [shared roadmap and experiment register](https://github.com/HendrikReh/puretd/blob/main/experiments/suite/README.md) to choose work and [reserve the shared Mac](https://github.com/HendrikReh/puretd/blob/main/experiments/suite/README.md#reserve-the-mac) before a heavy run. PureTD trains the shared Prob5 and cubeful money networks. NeonGammon supplies the Stage 11R reference, specialists and [benchmark data](docs/benchmarking.md). NeonDojo validates the combined engine, scoring and release readiness.

For Snake, compare the original specialist, v5 and pinned Prob5 on the same fresh positions before fitting another network. Report natural frequency separately from results on deliberately difficult boards. Keep experimental weights outside the wheel.

## NeonGammon Stage 12 in NeonDojo

The standalone wheel ships `stage11r` (S11R2). [Python `PureTDPolicy`](docs/simulation.md#puretd-checker-policy) is a simulation option. The `stage12` model name applies only to NeonDojo.

[Stage 12](https://github.com/HendrikReh/neondojo/blob/main/docs/neongammon-native.md#experimental-stage-12) runs in NeonDojo’s Rust engine. It combines the Stage 11R Snake specialist with [PureTD’s](https://github.com/HendrikReh/puretd) Prob5 network, cubeful money network and two-sided bearoff table. NeonGammon supplies checker search through 4-ply, cube rules, rollouts and difficulty presets. To try it, launch a NeonDojo source build with `NEONDOJO_NEONGAMMON_MODEL=stage12` and select **NeonGammon**. Selecting [**PureTD**](https://github.com/HendrikReh/neondojo/blob/main/docs/reference/settings.md#puretd) runs its own engine.

NeonDojo’s [comparison](https://github.com/HendrikReh/neondojo/blob/main/docs/neongammon-native.md#reproduce-the-stage-12-comparison) tracks the 0.6–0.8 PR target for raw 1-ply checker play (PureTD 0-ply), separately from the rollout studies below.

## Installation & Building on Apple Silicon

Prebuilt macOS arm64 wheels (Python 3.10–3.14) are published on [GitHub Releases](https://github.com/HendrikReh/neongammon/releases). Each wheel bundles the `stage11r` weights and the one-sided bearoff database.

For GPU training, select the `mlx` extra when installing the wheel or running `pip install '.[mlx]'` from a checkout. The `dev` extra adds build and test tools.

To play money games with PureTD, [build the optional library and export the checkpoint](docs/simulation.md#build-and-export-on-apple-silicon).

To build from source, you need Xcode Command Line Tools (`xcode-select --install`) and Python 3.10+. From the repository root:

```bash
python3 -m venv build/venv
build/venv/bin/pip install numpy pybind11 cmake ninja pytest mlx   # mlx: GPU training only
export PATH="$PWD/build/venv/bin:$PATH"

cmake -S . -B build/cmake_accel -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -Dpybind11_DIR="$(python -c 'import pybind11; print(pybind11.get_cmake_dir())')"
ninja -C build/cmake_accel bgbot_cpp
rm -f build/bgbot_cpp*.so && cp build/cmake_accel/bgbot_cpp*.so build/

PYTHONPATH="$PWD/build:$PWD/python" python -m pytest -q tests
```

After a C++ change, rerun the `ninja` and `rm`/`cp` lines. **Always remove the old module before copying:** on macOS, overwriting an `.so` in place leaves a stale cached code signature for that inode, causing subsequent `import bgbot_cpp` calls to terminate with `SIGKILL` (exit 137, no output).

Accelerate is enabled by default; pass `-DBGBOT_USE_ACCELERATE=OFF` to build the NEON delta kernels instead. For measured speedups see [docs/model-history.md](docs/model-history.md); for GNUbg CLI configuration (`NEONGAMMON_GNUBG` or `neongammon.settings.set_gnubg_path`), see [docs/api.md](docs/api.md#gnubg-path).

### Local verification and releases

GitHub Actions test and wheel workflows are disabled; verify and package locally on Apple Silicon:

```bash
scripts/verify_local.sh                # committed HEAD in a clean worktree (ASan/UBSan + pytest)
scripts/verify_local.sh --package      # also verify sdist manifest and installed wheel + CLI
scripts/release_local.sh v5.0.0        # build & test arm64 wheels for Python 3.10–3.14
```

See [docs/releasing.md](docs/releasing.md) for details and `--upload` publishing steps.

## Evaluation Levels

NeonGammon uses the **XG ply convention** (`1ply` = raw neural-network evaluation = GNUbg `0-ply`):

| `eval_level` | Method | Notes |
|---|---|---|
| `1ply` | Direct NN evaluation | Instant; Janowski cubeful conversion |
| `2ply`, `3ply`, `4ply` | N-ply cubeful search | Lookahead over opponent replies; each ply ~20× slower |
| `truncated1` (1T) | 72-trial truncated rollout | 5 half-moves, 1-ply play, variance reduction |
| `truncated2` (2T) | 360-trial truncated rollout | 7 half-moves, 2-ply first move/cube/truncation |
| `truncated3` (3T) | 360-trial truncated rollout | 7 half-moves, 3-ply early then 2-ply |
| `rollout` | Full rollout (1,296 trials default) | Configurable checker/cube trial strengths & `target_se` |

See [docs/engine.md](docs/engine.md) for filter behavior and default simulation policies.

## Interfaces

Prefer the Python public API ([docs/api.md](docs/api.md)) or the `neongammon` CLI unless targeting low-level C/C++ internals:

- **Checker play analytics** (`BgBotAnalyzer.checker_play`, `batch_checker_play`): ranks all legal moves by cubeful or cubeless equity with post-move probabilities.
- **Post-move analytics** (`BgBotAnalyzer.post_move_analytics`, `batch_post_move_evaluate`): cubeful equity, cubeless equity, and probabilities right before the opponent’s turn.
- **Cube action analytics** (`BgBotAnalyzer.cube_action`, `cube_decision`, `batch_cube_action`, `batch_cube_action_nply`, `batch_evaluate`): No Double / Double-Take / Double-Pass equities, `equity_dt_unbeavered` (and `equity_dt_unbeavered_se` on cube rollouts), optimal action, tree-based probabilities at 2–4 ply, and optional 2-ply per-roll details (`incl_2ply_details=True`).
- **Per-roll luck & match info** (`roll_luck`, `luck_from_equities`, `neongammon.matchinfo`): signed dice-fortune equity from cube details, plus MET take points and gammon prices.
- **Bearoff database & EPC** (`BgBotAnalyzer.epc`, `bgbot_cpp.BearoffDB`): exact home-board bearoff probabilities and Effective Pip Count.
- **Game plan classification & board utilities** (`classify_game_plans`, `possible_moves`, `flip_board`, `is_race`, `is_crashed`, `check_game_over`).
- **Simulation & difficulty presets** (`simulate_game`, `simulate_match`, `Difficulty`, `DifficultyPolicy`).
- **PureTD simulation policy** (`PureTDPolicy`, `default_money_policy`). Pass a policy in `simulate_game(players=...)` to use PureTD checker play. [PureTD checker policy](docs/simulation.md#puretd-checker-policy)
- **CLI & runtime diagnostics** (`neongammon info` / `probe` / `eval`, `runtime_info()`, `observe_thread_budgets()`): installation checks, SHA-256 asset verification, thread budgets, and JSON output.
- **C ABI & C++ core** ([cpp/include/bgbot/neongammon_c.h](cpp/include/bgbot/neongammon_c.h), `bgbot` / `bgbot_cpp`): minimal C ABI facade for pre-roll position evaluation and cube decisions alongside the underlying C++17 engine.

## How Does It Compare to XG?

Money games, 5-point matches, backgames, Paskogammon, and real tournament matches were benchmarked against eXtreme Gammon (XG). At matched truncated-rollout strength (`3T` vs XG Roller++), NeonGammon and XG are very close — with NeonGammon slightly ahead in the rollout PR studies and matching XG’s tournament match PR ratings to within `+0.002` PR (`r = 0.98`).

Full results and replication instructions — including running XG under CrossOver on macOS with Batch Analyze and `scripts/xg_h2h.py` — are in [docs/xg-comparison.md](docs/xg-comparison.md) and [docs/benchmarking.md](docs/benchmarking.md).

## Documentation

The guides below are also published as a searchable handbook on GitHub Pages ([published handbook](https://hendrikreh.github.io/neongammon/)). To preview or verify links locally with Zensical (Python 3.11+):

```bash
python3 -m venv build/docs-venv
source build/docs-venv/bin/activate
python -m pip install -r requirements-docs.txt
zensical serve
```

Run `zensical build --clean --strict` to verify page links and section anchors before publishing (writes to `site/`).

| Document | Contents |
|---|---|
| [docs/README.md](docs/README.md) | Standalone wheel installation, `neongammon probe`/`eval` walkthrough, and documentation map |
| [docs/engine.md](docs/engine.md) | Engine behavior by game situation, Stage 11 routing, PureTD hybrid, difficulty presets, filters, rollouts |
| [docs/simulation.md](docs/simulation.md) | `simulate_game` / `simulate_match`, `GameConfig`, `PureTDPolicy`, `DifficultyPolicy` |
| [docs/api.md](docs/api.md) | Full Python & C++ API reference, batch APIs, 2-ply detail schema, luck, matchinfo, GNUbg path, glossary |
| [docs/bearoff.md](docs/bearoff.md) | One-sided bearoff database format, indexing, API, and EPC |
| [docs/multi-ply.md](docs/multi-ply.md) | Technical specification of N-ply cubeful/cubeless search, Janowski, money cube life, match play, and caching |
| [docs/rollout.md](docs/rollout.md) | Technical specification of full/truncated rollouts, stratified dice, variance reduction, and configuration |
| [docs/training.md](docs/training.md) | Input encodings, TD+SL pipeline, Apple MLX GPU trainer, Modal cloud rollouts, and data formats |
| [docs/benchmarking.md](docs/benchmarking.md) | Benchmark scripts, 1-in-20 Benchmark PR rollout sample, XG referee, and regression baselines |
| [docs/xg-comparison.md](docs/xg-comparison.md) | Head-to-head and Batch Analyze PR studies against eXtreme Gammon + `.xg` workflows |
| [docs/model-benchmarks.md](docs/model-benchmarks.md) | Historical benchmark tables across model stages and five-point difficulty profiles |
| [docs/strength-references.md](docs/strength-references.md) | Primary sources on playing strength, PureTD preprint, GNUbg/XG specs & usage rights, and rollout policy dependence |
| [docs/model-history.md](docs/model-history.md) | Model evolution (Stages 5–11R2 / `stage11r`), tuning experiments, Apple Silicon speedups, and resolved investigations |
| [docs/releasing.md](docs/releasing.md) | Local verification in a clean worktree, strict handbook checks, and building/publishing release wheels |
| [CHANGELOG.md](CHANGELOG.md) | Release history |
| [docs/vibing.md](docs/vibing.md) | Notes on AI-assisted development workflow in this codebase |

## License

NeonGammon is released under the **Mozilla Public License 2.0** — see [LICENSE](LICENSE).
Files that came from upstream keep their original copyright notices (Mark Higgins).

Copyright © 2026 Hendrik Reh for his original contributions to NeonGammon, a fork of Open Sage.

The MPL-2.0 license covers everything in this repository, including the **trained model weights** in
`models/` and the bearoff database in `data/`. Those aren't source code, so to be
unambiguous: they are licensed on exactly the same terms as the code, and you are free to
use them in a commercial product.

In plain English:

* **You can use NeonGammon in a commercial, closed-source product.** Import it, link it,
  bundle the weights, ship it. Your own code stays yours, under whatever license you choose.
* **If you modify a file that came from NeonGammon and distribute it, publish that file's
  source** under the MPL, so the improvement comes back to everyone. Files *you* write remain
  entirely yours, even when they sit right alongside ours.
* **Private use carries no obligations at all.** Experiment, retrain, tinker — if you aren't
  distributing it, nothing is asked of you.

The MPL is file-level copyleft, so the obligation is narrow and predictable: it attaches only
to the files you changed, and never to the code you build around them. If you do improve the
engine or train better weights, a pull request is very welcome.
