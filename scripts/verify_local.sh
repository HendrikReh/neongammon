#!/usr/bin/env bash
# Runs NeonGammon's default verification on this Mac: the checks the retired
# GitHub Actions workflows ran. See docs/releasing.md.
#
#   scripts/verify_local.sh                 verify the committed HEAD in a clean worktree
#   scripts/verify_local.sh --in-place      verify this checkout, uncommitted changes included
#   scripts/verify_local.sh --package       also build the sdist and test a wheel built from it
#   scripts/verify_local.sh --commit <rev>  verify another commit in the clean worktree
#
# Needs uv, Xcode (Command Line Tools) and network access for the first run.
set -euo pipefail

usage() { sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'; }

in_place=0
package=0
rev=HEAD
while [ $# -gt 0 ]; do
  case "$1" in
    --in-place) in_place=1 ;;
    --package) package=1 ;;
    --commit) rev="${2:?--commit needs a revision}"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) printf 'Unknown option: %s\n\n' "$1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done
if [ "$in_place" = 1 ] && [ "$rev" != HEAD ]; then
  echo "--commit verifies a clean worktree and cannot be combined with --in-place" >&2
  exit 2
fi

checkout="$(git rev-parse --show-toplevel)"
if [ "$in_place" = 1 ]; then
  root="$checkout"
  label="$(git -C "$root" rev-parse --short HEAD) with uncommitted changes"
else
  commit="$(git -C "$checkout" rev-parse --verify "$rev^{commit}")"
  if [ "$rev" = HEAD ] && [ -n "$(git -C "$checkout" status --porcelain --untracked-files=no)" ]; then
    echo "Note: uncommitted changes in $checkout are not part of this run. Commit them, or use --in-place."
  fi
  # One reusable worktree in the main checkout's ignored build/ folder. The
  # build trees and the venv stay between runs; everything else is reset.
  main="$(dirname "$(git -C "$checkout" rev-parse --path-format=absolute --git-common-dir)")"
  root="$main/build/verify-local"
  lock="$main/build/verify-local.lock"
  mkdir -p "$main/build"
  if ! mkdir "$lock" 2>/dev/null; then
    echo "Another verification run holds $lock. Remove it if no run is active." >&2
    exit 1
  fi
  trap 'rmdir "$lock"' EXIT
  if [ ! -e "$root/.git" ]; then
    git -C "$main" worktree add --detach "$root" "$commit" >/dev/null
  fi
  git -C "$root" checkout --quiet --detach --force "$commit"
  git -C "$root" clean --quiet -ffdx -e /build/ -e /build-asan/
  label="$(git -C "$root" rev-parse --short HEAD) in a clean worktree"
fi

cd "$root"
started=$SECONDS
step() {
  local name="$1"; shift
  local t=$SECONDS
  printf '\n==> %s\n' "$name"
  "$@"
  printf '    %s: %ss\n' "$name" "$((SECONDS - t))"
}

venv="$root/build/verify-venv"
python_env() {
  [ -x "$venv/bin/python" ] || uv venv --quiet --seed --python 3.12 "$venv"
  uv pip install --quiet --python "$venv/bin/python" 'numpy>=1.24' 'pybind11>=2.12' cmake ninja pytest modal
  "$venv/bin/python" --version
}
export PATH="$venv/bin:$PATH"

lint() {
  if ! grep -q '^\[tool\.ruff\]' pyproject.toml; then
    echo "This commit has no lint configuration. Skipped."
    return
  fi
  uv pip install --quiet --python "$venv/bin/python" --group lint
  ruff check .
  pyright
}

# Homebrew's LLVM is large and optional, so its absence does not fail the run.
cpp_lint() {
  if [ ! -x scripts/clang_tidy.sh ]; then
    echo "This commit has no clang-tidy configuration. Skipped."
  elif [ ! -x "${CLANG_TIDY_BIN:-/opt/homebrew/opt/llvm/bin}/run-clang-tidy" ]; then
    echo "SKIPPED: clang-tidy is not installed (brew install llvm)."
  else
    scripts/clang_tidy.sh
  fi
}

native_tests() {
  cmake -S cpp -B build-asan -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo \
    -DBGBOT_BUILD_PYTHON=OFF \
    -DBGBOT_BUILD_TESTS=ON -DBGBOT_ENABLE_SANITIZERS=ON >/dev/null
  cmake --build build-asan --target test_native_core --parallel
  ./build-asan/test_native_core data/bearoff_1sided.db
}

extension() {
  cmake -S . -B build/verify-ext -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DPYBIND11_FINDPYTHON=ON -DPython_EXECUTABLE="$venv/bin/python" \
    -Dpybind11_DIR="$(python -m pybind11 --cmakedir)" >/dev/null
  cmake --build build/verify-ext --target bgbot_cpp --parallel
  # Scripts find the module in build/. Replace only the file for this Python
  # version, and remove it first: an in-place overwrite keeps a stale code
  # signature.
  local module
  module="$(basename build/verify-ext/bgbot_cpp*.so)"
  rm -f "build/$module"
  cp "build/verify-ext/$module" "build/$module"
}

deterministic_pytest() {
  local report="build/verify-pytest.xml"
  PYTHONPATH="$root/build:$root/python" python -m pytest -q -rs \
    -m "not external_data and not gnubg and not puretd and not mlx" \
    --junitxml="$report" tests
  # Every selected deterministic test must run.
  local skipped
  skipped="$(xmllint --xpath 'count(//testcase/skipped)' "$report")"
  if [ "$skipped" != 0 ]; then
    echo "$skipped selected tests were skipped" >&2
    return 1
  fi
}

sdist() {
  rm -rf dist
  uv build --quiet --sdist --out-dir dist
  python tests/sdist_contents.py dist/*.tar.gz
}

wheel_from_sdist() {
  local tmp
  local -a race_tests=(
    tests/test_stage13.py::test_stage13_race_export
    tests/test_stage13.py::test_stage13_race_chances
    tests/test_stage13.py::test_stage13_1ply_plays_value_a_free_double_like_the_cube_decision
    tests/test_stage13.py::test_stage13_1ply_breaks_ties_between_passed_free_doubles
    tests/test_stage13.py::test_stage13_searches_value_a_free_double_like_the_cube_decision
    tests/test_stage13.py::test_stage13_shows_no_backgammon_when_the_stragglers_always_escape
    tests/test_stage13.py::test_stage13_invariants_direct_cubeful_readout_probs_no_bearoff_db_and_direct_parity
  )
  # Historical commits have neither the new tests nor a receipt writer.
  # A missing file in an in-place checkout must still fail verification.
  if [ "$in_place" = 0 ] && ! git cat-file -e HEAD:tests/wheel_receipt.py 2>/dev/null; then
    echo "Historical checkout. Running its original wheel checks without a Stage 13 receipt."
    race_tests=()
  fi
  tmp="$(mktemp -d)"
  python -m pip wheel --quiet --no-cache-dir --no-deps dist/*.tar.gz -w "$tmp/wheelhouse"
  python -m venv "$tmp/venv"
  "$tmp/venv/bin/python" -m pip install --quiet --no-deps "$tmp"/wheelhouse/*.whl
  "$tmp/venv/bin/python" -m pip install --quiet 'numpy>=1.24' pytest
  "$tmp/venv/bin/python" -I -m pytest -q --junitxml=build/verify-wheel.xml \
    tests/wheel_contents.py \
    ${race_tests[@]+"${race_tests[@]}"} \
    tests/test_runtime_and_cli.py \
    tests/test_encoding_golden.py \
    tests/test_native_safety.py
  "$tmp/venv/bin/neongammon" info --json >/dev/null
  "$tmp/venv/bin/neongammon" probe --json >/dev/null
  "$tmp/venv/bin/neongammon" eval --level 1ply --json
  if [ "${#race_tests[@]}" -gt 0 ]; then
    # Retain exactly the wheel that passed the installed-package checks.
    python tests/wheel_receipt.py "$tmp"/wheelhouse/*.whl dist/*.tar.gz
    cp "$tmp"/wheelhouse/*.whl dist/
  fi
  rm -rf "$tmp"
}

echo "Verifying $label"
step "Python 3.12 environment" python_env
step "Lint and type checks" lint
step "C++ lint (clang-tidy)" cpp_lint
step "Native C++ unit tests (ASan + UBSan)" native_tests
step "Python extension" extension
step "Deterministic pytest suite" deterministic_pytest
if [ "$package" = 1 ]; then
  step "sdist manifest and size" sdist
  step "Wheel built from the sdist" wheel_from_sdist
fi
printf '\nAll checks passed for %s in %ss.\n' "$label" "$((SECONDS - started))"
