# Verification and releases

NeonGammon supports Apple Silicon macOS. Run source checks, build release packages, and verify the handbook locally on that Mac. GitHub Actions is disabled for this repository.

## Verify a commit

```bash
scripts/verify_local.sh                # committed HEAD in a clean worktree
scripts/verify_local.sh --package      # also the sdist checks
scripts/verify_local.sh --in-place     # this checkout, uncommitted changes included
```

By default the script checks out the commit in `build/verify-local` under the main checkout. It removes every file that is not in the commit except the `build/` and `build-asan/` trees, so a check cannot pass because of an untracked file, and later runs build incrementally. A lock folder next to the worktree keeps two runs from sharing it. A note warns when the current checkout has uncommitted changes to tracked files, because those are not part of the run. `--commit <rev>` checks another commit.

The script needs `uv` and the Xcode Command Line Tools. It stops at the first failure and prints the time of each step:

1. It creates or updates a Python 3.12 venv in `build/verify-venv` with NumPy, pybind11, CMake, Ninja, pytest and Modal.
2. It builds the native C++ unit tests with AddressSanitizer and UndefinedBehaviorSanitizer and runs them against `data/bearoff_1sided.db`.
3. It builds the `bgbot_cpp` extension and copies it to `build/`, where the scripts look for it. It replaces only the module for Python 3.12 and removes it before copying. With `--in-place`, that replaces a 3.12 module you built yourself.
4. It runs the deterministic pytest suite: every test except those marked `external_data`, `gnubg`, `puretd` or `mlx`. The run fails if any selected test is skipped.

`--package` adds two checks. It builds the sdist and checks its manifest and size with `tests/sdist_contents.py`. Then it builds a wheel from that sdist, installs it in a fresh venv, runs the wheel-content, runtime, encoding-golden and native-safety tests, and calls `neongammon info`, `probe` and `eval --level 1ply`.

## Verify the handbook

Run these commands from the repository root with Python 3.11 or newer:

```bash
python3 -m venv build/docs-venv
build/docs-venv/bin/python -m pip install -r requirements-docs.txt
build/docs-venv/bin/zensical build --clean --strict
test -s site/index.html
```

The strict build checks links and section anchors and writes the searchable site to `site/`. GitHub Pages serves the last published build.

## Build and publish a release

Bump `version` in `pyproject.toml`, update `CHANGELOG.md`, commit, and tag the commit. Then build and test the assets:

```bash
git tag v4.1.1
scripts/release_local.sh v4.1.1
```

The script stops unless the tag's `pyproject.toml` has the same version. It runs `scripts/verify_local.sh --commit <tag> --package`, then builds one wheel for each CPython version in `tool.cibuildwheel.build` (3.10 to 3.14). The wheels use `uv`-managed interpreters, which `uv` downloads on first use. They need neither the python.org installers nor `sudo`. `MACOSX_DEPLOYMENT_TARGET=11.0` gives them the `macosx_11_0_arm64` platform tag of earlier releases.

For each wheel the script:

- stops if the extension links a library outside the system, such as one from Homebrew or MacPorts;
- installs it with pytest in a fresh venv of that Python version;
- copies `tests/` and `pyproject.toml` to a temporary folder and runs the `tool.cibuildwheel.test-command` there. It runs the installed-wheel pytest suite and the `neongammon` command line.

The wheels and the sdist end up in `build/release/<tag>/` of the main checkout. To publish them, push the tag and rerun the script with `--upload`. It creates the GitHub release if it does not exist yet, with the notes "See CHANGELOG.md.", and replaces assets of the same name:

```bash
git push origin v4.1.1
scripts/release_local.sh v4.1.1 --upload
```

NeonDojo fetches the `cp312` wheel from the release by its SHA-256 in `tools/open-sage/requirements-macos-arm64.lock` (for its bundled weights and bearoff database). Update that hash in NeonDojo after publishing, because a rebuilt wheel has a different hash.
