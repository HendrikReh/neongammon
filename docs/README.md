---
hide:
  - navigation
  - toc
---

<div class="handbook-hero" id="neongammon-documentation" markdown="1">

Engine handbook

# NeonGammon

Rank backgammon moves and evaluate cube decisions from Python or the command line on an Apple Silicon Mac.

[Install the engine](#install-and-check-the-engine) [API reference](api.md)

</div>

<div class="paths" markdown="1">

## Explore the engine

- [Analyze a decision](#analyze-a-decision) Rank the opening 3–1, then check whether the other player should double.
- [Simulate a match](simulation.md) Choose an opponent, set the match length and replay a game with the same seed.
- [Run a rollout](rollout.md) Compare full and truncated rollouts and see how dice sampling affects the estimate.

</div>

<div class="walkthrough" markdown="1">

## Install and check the engine

**Playing in NeonDojo?** The app includes [its own NeonGammon engine](https://hendrikreh.github.io/neondojo/neongammon-native/).
You can skip the Python installation.

For standalone use, choose a [7.0.0 release wheel](https://github.com/HendrikReh/neongammon/releases/tag/v7.0.0)
for Apple Silicon **M2 or later (`ARMv8.6-A`)**, macOS 14 or later, and native ARM64 CPython 3.10–3.14.
Match the wheel tag to your interpreter. The example uses `cp312` for Python 3.12.
Apple M1 (`ARMv8.5-A`, lacking `i8mm`) is not supported in v6.0; M1 users should stay on `v5.0.0`.

The download requires the GitHub CLI signed in to an account with repository access.
If you already have the wheel, put it in `wheelhouse/` and skip the `gh release download` command.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
wheel=neongammon-7.0.0-cp312-cp312-macosx_14_0_arm64.whl
gh release download v7.0.0 --repo HendrikReh/neongammon \
  --pattern "$wheel" --dir wheelhouse --skip-existing
python -m pip install --only-binary=:all: "./wheelhouse/$wheel"
python -m neongammon probe --level 2ply --threads 2
```

**Look for `PROBE OK`.** The probe verifies the SHA-256 digests of the bundled model and bearoff database,
ranks the opening 3–1 and evaluates a cube decision. If it fails, run `python -m neongammon info`
in the same environment to check the extension, weights and database.

## Analyze a decision

### Command line

With no board argument, the CLI uses the starting arrangement. The first command ranks checker plays after a 3–1 roll. The second evaluates the opponent’s cube decision after the opening play 8/5 6/5. The player now on roll needs two points and the opponent needs four.

```sh
python -m neongammon eval --dice 3 1 --level 2ply --top 3
python -m neongammon eval --gnubg-id sGfwATDgc/ABMA --away1 2 --away2 4 --level 2ply
```

A GNUbg Position ID supplies the checker arrangement. To reproduce a decision, also supply its cube value and owner, away scores, Crawford state and, for checker play, dice. Use `python -m neongammon eval --help` for the flags.

### Python

Each candidate includes the resulting board. Use it with the original board and dice to show the play in backgammon notation.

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

</div>

<div class="directory" markdown="1">
<div markdown="1">

## Usage & API

- [Engine behavior](engine.md) explains Stage 13 (DCFN v6.3), bundled Stage 11R routing, and move filters.
- [Python and C++ reference](api.md) covers `BgBotAnalyzer`, Stage 13 78-way outcomes, batch calls, `record_paths`, `gammonless`, `run_head_to_head`, and roll luck.
- [Simulation](simulation.md) covers game/match simulation, difficulty presets, luck-adjusted H2H, and the optional [PureTD checker policy](simulation.md#puretd-checker-policy).
- [Bearoff database](bearoff.md) explains the one-sided tables and effective pip counts.

## Algorithms & Architecture

Follow the [multi-ply search](multi-ply.md) through cube decisions and match equity,
then see how [rollouts](rollout.md) use stratified dice, variance reduction and caching.

## Training & Benchmarking

Start with the [training pipeline](training.md) and [benchmark scripts](benchmarking.md).
Read the [XG studies](xg-comparison.md), [model results](model-benchmarks.md) and
[strength references](strength-references.md) for the methods behind the numbers.

</div>
<div markdown="1">

## History, Development & Archives

- [Model history](model-history.md) traces the evolution through Stage 11R and Stage 13 (DCFN v6.3).
- [Verification and releases](releasing.md) covers local checks, wheels and publication.
- [AI-assisted development](vibing.md) describes the project workflow.
- Performance reviews cover [PRs 27–36](performance-handoff.md) and [PRs 41–45](performance-handoff-2.md).

## Repository Root Docs

[Build from source](https://github.com/HendrikReh/neongammon/blob/main/README.md) ·
[Release history](https://github.com/HendrikReh/neongammon/blob/main/CHANGELOG.md) ·
[Contributor instructions](https://github.com/HendrikReh/neongammon/blob/main/AGENTS.md)

The engine uses MPL-2.0. See the [noncommercial additions](LICENSE-NONCOMMERCIAL.md)
for the terms covering selected scripts, tests, documentation and artwork.

</div>
</div>
