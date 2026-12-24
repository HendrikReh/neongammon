#!/usr/bin/env bash
# Checks all C++ code with the rules in .clang-tidy. Takes a few seconds.
#
# Needs clang-tidy (brew install llvm), and cmake, ninja and pybind11 from the
# active Python environment. CLANG_TIDY_BIN names another LLVM bin/ folder.
set -euo pipefail

cd "$(dirname "$0")/.."
bin="${CLANG_TIDY_BIN:-/opt/homebrew/opt/llvm/bin}"
if [ ! -x "$bin/run-clang-tidy" ]; then
  echo "clang-tidy not found in $bin. Install it with: brew install llvm" >&2
  exit 1
fi

# Configured only, never built: clang-tidy needs the compile commands.
cmake -S cpp -B build/clang-tidy -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
  -DBGBOT_BUILD_TESTS=ON -DBGBOT_BUILD_EXPERIMENTS=ON \
  -DPYBIND11_FINDPYTHON=ON -DPython_EXECUTABLE="$(command -v python)" \
  -Dpybind11_DIR="$(python -m pybind11 --cmakedir)" >/dev/null

if ! output="$("$bin/run-clang-tidy" -clang-tidy-binary "$bin/clang-tidy" -quiet \
    -p build/clang-tidy -extra-arg="-isysroot$(xcrun --show-sdk-path)" 2>&1)"; then
  grep -vE '^(Running clang-tidy|\[ *[0-9]+/[0-9]+\])' <<<"$output" >&2
  exit 1
fi
echo "clang-tidy: no findings"
