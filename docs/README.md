# NeonGammon Documentation

NeonGammon analyzes checker plays and cube decisions on Apple Silicon Macs. To use NeonGammon inside NeonDojo, see the [NeonDojo guide](https://hendrikreh.github.io/neondojo/open-sage-local/). For Python or command-line analysis, install the standalone wheel below.

## Install and check the engine

Use native ARM64 CPython 3.10–3.14 on macOS 14.0 or newer. Choose a wheel whose tag matches the interpreter, such as `cp312` for Python 3.12. The wheel includes the production model and the bearoff database. Download it from the release using a GitHub account with repository access. This example uses the authenticated GitHub CLI. If you already have the wheel, place it in `wheelhouse/` and skip the download. [5.0.0 release assets](https://github.com/HendrikReh/neongammon/releases/tag/v5.0.0)

```sh
python3.12 -m venv .venv
source .venv/bin/activate
wheel=neongammon-5.0.0-cp312-cp312-macosx_14_0_arm64.whl
gh release download v5.0.0 --repo HendrikReh/neongammon \
  --pattern "$wheel" --dir wheelhouse --skip-existing
python -m pip install --only-binary=:all: "./wheelhouse/$wheel"
python -m neongammon probe --level 2ply --threads 2
```

Look for `PROBE OK`. The probe verifies the SHA-256 digests of the default model weights and bundled bearoff database, then ranks the legal plays for an opening 3–1 and evaluates a cube decision. If it fails, run `python -m neongammon info` in the same environment to see the loaded extension path or load error, model availability and bearoff database status.

## Analyze a decision

With no board argument, the CLI uses the starting arrangement. The first command ranks checker plays after a 3–1 roll. The second evaluates the opponent’s cube decision after the opening play 8/5 6/5. The player now on roll needs two points and the opponent needs four.

```sh
python -m neongammon eval --dice 3 1 --level 2ply --top 3
python -m neongammon eval --gnubg-id sGfwATDgc/ABMA --away1 2 --away2 4 --level 2ply
```

A GNUbg Position ID supplies the checker arrangement. To reproduce a decision, also supply its cube value and owner, away scores, Crawford state and, for checker play, dice. Use `python -m neongammon eval --help` for the flags.

In Python, each candidate includes the resulting board. Use it with the original board and dice to show the play in backgammon notation.

```python
from neongammon import BgBotAnalyzer, STARTING_BOARD
from neongammon.text_export import compute_move_notation

analyzer = BgBotAnalyzer(eval_level="2ply", parallel_threads=2)
result = analyzer.checker_play(STARTING_BOARD, 3, 1)
for move in result.moves[:3]:
    play = compute_move_notation(STARTING_BOARD, move.board, 3, 1)
    print(play, move.eval_level, f"{move.equity_diff:+.4f}", f"{move.probs.win:.1%}")
```

The first row should be **8/5 6/5**. Its equity difference is zero. A negative difference measures how much equity another play gives up. The last column estimates the mover’s chance of winning the game. The depth beside each candidate is the depth it actually reached. [Checker play reference](api.md#1-checker-play-analytics)

## Usage & API

| Document | Description |
|---|---|
| [engine.md](engine.md) | Engine behavior by game situation, Stage 11 (24-NN) routing, PureTD hybrid, difficulty presets, move filters, and rollout presets |
| [simulation.md](simulation.md) | Seeded `simulate_game()` and `simulate_match()`, `GameConfig`, `PureTDPolicy`, and `DifficultyPolicy` |
| [PureTD setup](simulation.md#puretd-checker-policy) | Install the optional native library and checkpoint, then use PureTD for checker play in Jacoby money simulations |
| [api.md](api.md) | Full Python and C++ API reference (`BgBotAnalyzer`, `BatchModels`, 2-ply details, `roll_luck`, `matchinfo`, GNUbg path, rollout snippets, glossary) |
| [bearoff.md](bearoff.md) | One-sided bearoff database format (`data/bearoff_1sided.db`), combinatorial indexing, `BearoffStrategy`, and EPC |

## Algorithms & Architecture

| Document | Description |
|---|---|
| [multi-ply.md](multi-ply.md) | Technical specification for N-ply cubeful/cubeless search, Janowski interpolation, money contact cube life, match play & MET, caching, and 2-ply detail extraction |
| [rollout.md](rollout.md) | Technical specification for full and truncated rollouts (`1T`/`2T`/`3T`), stratified dice, variance reduction, move caches, and `RolloutConfig` / `TrialEvalConfig` |

## Training & Benchmarking

| Document | Description |
|---|---|
| [training.md](training.md) | Input encodings, TD(0) + Apple MLX GPU supervised learning (`neongammon.sl_train`), Modal cloud rollouts, pair/backgame recipes, and data formats |
| [benchmarking.md](benchmarking.md) | Benchmark scripts, 1-in-20 Benchmark PR rollout sample, XG referee runs, and `bench_3t*.py` regression baselines |
| [xg-comparison.md](xg-comparison.md) | Rollout PR, disputed positions, backgames, Paskogammon, and tournament match studies against eXtreme Gammon + `.xg` Batch Analyze & `xg_h2h.py` workflows |
| [model-benchmarks.md](model-benchmarks.md) | Historical benchmark tables across model stages and five-point difficulty profiles |
| [strength-references.md](strength-references.md) | Primary sources on playing strength and evaluation methodology: PureTD preprint, GNUbg/XG specs & usage rights, Modal rollouts, and rollout policy dependence |

## History, Development & Archives

| Document | Description |
|---|---|
| [model-history.md](model-history.md) | Model evolution (Stages 5–11R2 / `stage11r`), cube-life and distillation experiments, Apple Silicon / Accelerate speedups, and resolved investigations |
| [vibing.md](vibing.md) | Notes on AI-assisted development workflow in this codebase |
| [releasing.md](releasing.md) | Local verification in a clean worktree, strict handbook checks, and building, testing, and publishing release wheels |
| [performance-handoff.md](performance-handoff.md) | Archived performance review handoff 1 (PRs #27–#36, completed) |
| [performance-handoff-2.md](performance-handoff-2.md) | Archived performance review handoff 2 (PRs #41–#45, completed) |

## Repository Root Docs

- [README.md](https://github.com/HendrikReh/neongammon/blob/main/README.md) — Overview, Quick Start, Apple Silicon build instructions, and engine licensing
- [Noncommercial additions](LICENSE-NONCOMMERCIAL.md) — File list and terms for selected scripts, tests, documentation and artwork
- [CHANGELOG.md](https://github.com/HendrikReh/neongammon/blob/main/CHANGELOG.md) — Release history
- [CLAUDE.md](https://github.com/HendrikReh/neongammon/blob/main/CLAUDE.md) (mirrored by [AGENTS.md](https://github.com/HendrikReh/neongammon/blob/main/AGENTS.md)) — Coding agent rules, build/test commands, invariants, and gotchas
