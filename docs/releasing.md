# Verification and releases

NeonGammon v6.0 supports Apple Silicon **M2 or later (`ARMv8.6-A`)** on macOS 14+. Apple M1 (`ARMv8.5-A`, lacking `i8mm`) is not supported by v6.0 wheels; M1 users should stay on `v5.0.0`. Run source checks, build release packages, and verify the handbook locally on that Mac. GitHub Actions is disabled for this repository.

## Verify a commit

```bash
scripts/verify_local.sh                # committed HEAD in a clean worktree
scripts/verify_local.sh --package      # also the sdist checks
scripts/verify_local.sh --in-place     # this checkout, uncommitted changes included
```

By default the script checks out the commit in `build/verify-local` under the main checkout. It removes every file that is not in the commit except the `build/` and `build-asan/` trees, so a check cannot pass because of an untracked file, and later runs build incrementally. A lock folder next to the worktree keeps two runs from sharing it. A note warns when the current checkout has uncommitted changes to tracked files, because those are not part of the run. `--commit <rev>` checks another commit.

The script needs `uv` and the Xcode Command Line Tools. It stops at the first failure and prints the time of each step:

1. It creates or updates a Python 3.12 venv in `build/verify-venv` with NumPy, pybind11, CMake, Ninja, pytest and Modal.
2. It runs [Ruff and Pyright](#lint-and-type-checks), and skips them for a commit that has no Ruff configuration.
3. It builds the native C++ unit tests with AddressSanitizer and UndefinedBehaviorSanitizer and runs them against `data/bearoff_1sided.db`.
4. It builds the `bgbot_cpp` extension and copies it to `build/`, where the scripts look for it. It replaces only the module for Python 3.12 and removes it before copying. With `--in-place`, that replaces a 3.12 module you built yourself.
5. It runs the deterministic pytest suite: every test except those marked `external_data`, `gnubg`, `puretd` or `mlx`. The run fails if any selected test is skipped.

`--package` adds two checks. It builds the sdist and checks its manifest and size with `tests/sdist_contents.py`. Then it builds a wheel from that sdist, installs it in a fresh venv, runs the wheel-content, runtime, encoding-golden and native-safety tests, and calls `neongammon info`, `probe` and `eval --level 1ply`.

The installed tests also check the reviewed Stage 13 digest, both race readouts, four public S11R3 positions at 1–3 ply, guaranteed escape, contact and free doubles. A new export needs independent review before updating the test digest. A skipped installed test or a model differing from the checkout fails verification.

For a local Apple Silicon candidate run `MACOSX_DEPLOYMENT_TARGET=14.0 scripts/verify_local.sh --in-place --package`. Keep the tested wheel in `dist/` together with `dist/wheel-receipt.json` and the two JUnit reports in `build/verify-{pytest,wheel}.xml`. The receipt identifies the checkout, local changes, exact source archive, wheel, model and test counts. The release script builds separate wheels from a tag. Verify the SHA-256 of the actual release artifact before changing downstream pins.

To verify the optional PureTD integration, [build the library and export the
checkpoint](simulation.md#build-and-export-on-apple-silicon). Then run the
targeted tests from the source checkout using the paths exported in that
guide and the Python environment for your local NeonGammon build.

```sh
NEONGAMMON_TEST_PURETD_LIBRARY="$NEONGAMMON_PURETD_LIBRARY" \
NEONGAMMON_TEST_PURETD_MODEL="$NEONGAMMON_PURETD_MODEL" \
PYTHONPATH="$PWD/build:$PWD/python" python -m pytest -q -rs tests/test_puretd.py
```

### Lint and type checks

The rules are in `[tool.ruff]` and `[tool.pyright]` in `pyproject.toml`, and the tool versions in its `lint` dependency group. Ruff checks every Python file for likely errors and outdated syntax. Pyright checks the types in `python/neongammon`. To run them from the repository root:

```bash
uvx ruff@0.17.8 check .
uvx pyright@1.1.396
```

`ruff check --fix` repairs many findings. Suppress a finding only where the code is right, with `# noqa: <rule>` or `# pyright: ignore[<rule>]` on that line. The code is not auto-formatted, so do not run `ruff format` on existing files.

Pyright runs on Node.js and downloads itself from npm on its first run.

The C++ rules are in `.clang-tidy`: likely bugs, needless copies and a few outdated constructs. They need Homebrew's LLVM (`brew install llvm`) and a Python environment with `cmake`, `ninja` and `pybind11`:

```bash
scripts/clang_tidy.sh
```

`verify_local.sh` runs the same script, and says so if it skips it because LLVM is not installed. Suppress a finding only where the code is right, with `// NOLINT(<check>)` and the reason. A new LLVM version can bring new checks: fix what they find, or add them to the list of left-out checks in `.clang-tidy`.

## Verify and publish the handbook

Run these commands from the repository root with Python 3.11 or newer:

```bash
python3 -m venv build/docs-venv
build/docs-venv/bin/python -m pip install -r requirements-docs.txt
build/docs-venv/bin/zensical build --clean --strict
test -s site/index.html
```

The strict build checks links and section anchors and writes the searchable site to `site/`. GitHub Pages serves the last published build at [hendrikreh.github.io/neongammon](https://hendrikreh.github.io/neongammon/).

To publish the handbook or package a release snapshot, use `scripts/publish_docs.sh`:

```bash
scripts/publish_docs.sh --dry-run                # strict build from a clean git archive of origin/main
scripts/publish_docs.sh                          # verify locally, dispatch docs.yml, and verify GitHub Pages
scripts/publish_docs.sh --zip v7.0.0             # build build/release/v7.0.0/neongammon-7.0.0-handbook.zip
scripts/publish_docs.sh --zip v7.0.0 --upload    # also attach the ZIP to GitHub Release v7.0.0
```

When GitHub Actions is disabled at the repository level, `scripts/publish_docs.sh` temporarily enables it only for the `docs.yml` run (leaving `Source tests` and `Build wheels` disabled) and restores `actions/permissions.enabled = false` on exit, even if the workflow fails. Set `NEONGAMMON_DOCS_PYTHON` to reuse another Python environment with Zensical installed.

## Build and publish a release

Bump `version` in `pyproject.toml`, update `CHANGELOG.md`, `docs/README.md`, and the release version/wheel links in `docs-theme/landing.html`, commit, and tag the commit. Then build and test the assets:

```bash
git tag v7.0.0
scripts/release_local.sh v7.0.0
```

The script stops unless the tag's `pyproject.toml` has the same version. It runs `scripts/verify_local.sh --commit <tag> --package`, then builds one wheel for each CPython version in `tool.cibuildwheel.build` (3.10 to 3.14). The wheels use `uv`-managed interpreters, which `uv` downloads on first use. They need neither the python.org installers nor `sudo`. `MACOSX_DEPLOYMENT_TARGET=14.0` gives them the `macosx_14_0_arm64` platform tag (satisfying macOS 13.3+ `ACCELERATE_NEW_LAPACK`).

For each wheel the script:

- stops if the extension links a library outside the system, such as one from Homebrew or MacPorts;
- installs it with pytest in a fresh venv of that Python version;
- copies `tests/` and `pyproject.toml` to a temporary folder and runs the `tool.cibuildwheel.test-command` there. It runs the installed-wheel pytest suite and the `neongammon` command line.

The wheels and the sdist end up in `build/release/<tag>/` of the main checkout. To publish them, push the tag and rerun the script with `--upload`. It creates the GitHub release if it does not exist yet, with the notes "See CHANGELOG.md.", and replaces assets of the same name:

```bash
git push origin v7.0.0
scripts/release_local.sh v7.0.0 --upload
```

NeonDojo fetches the `cp312` wheel from the release by its SHA-256 in `tools/neongammon/wheel-macos-arm64.sha256` (for its bundled weights and bearoff database). Update that hash in NeonDojo after publishing, because a rebuilt wheel has a different hash.
