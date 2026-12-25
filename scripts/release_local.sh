#!/usr/bin/env bash
# Builds and tests the release assets for a tag on this Mac, replacing the
# retired wheels workflow. See docs/releasing.md.
#
#   scripts/release_local.sh v4.1.0           verify the tag, build and test all assets
#   scripts/release_local.sh v4.1.0 --upload  then attach them to the GitHub release
#
# Builds macosx_14_0_arm64 wheels for every CPython in tool.cibuildwheel.build
# (3.10-3.14) with uv-managed interpreters, plus the sdist. Each wheel is
# installed in a fresh venv and runs the tool.cibuildwheel test-command.
set -euo pipefail

usage() { sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'; }

tag=""
upload=0
while [ $# -gt 0 ]; do
  case "$1" in
    --upload) upload=1 ;;
    -h|--help) usage; exit 0 ;;
    -*) printf 'Unknown option: %s\n\n' "$1" >&2; usage >&2; exit 2 ;;
    *) [ -z "$tag" ] || { usage >&2; exit 2; }; tag="$1" ;;
  esac
  shift
done
[ -n "$tag" ] || { usage >&2; exit 2; }

checkout="$(git rev-parse --show-toplevel)"
main="$(dirname "$(git -C "$checkout" rev-parse --path-format=absolute --git-common-dir)")"
git -C "$checkout" rev-parse --verify --quiet "refs/tags/$tag" >/dev/null \
  || { echo "Tag $tag does not exist in this checkout. Create it first: git tag $tag" >&2; exit 1; }
version="$(git -C "$checkout" show "$tag:pyproject.toml" | sed -n 's/^version = "\(.*\)"$/\1/p' | head -1)"
if [ "v$version" != "$tag" ]; then
  echo "pyproject.toml at $tag has version $version, which does not match the tag." >&2
  exit 1
fi

# Same checks as for any commit, in the clean worktree, plus the sdist checks.
"$checkout/scripts/verify_local.sh" --commit "$tag" --package

root="$main/build/verify-local"
lock="$main/build/verify-local.lock"
mkdir "$lock" 2>/dev/null || { echo "Another verification run holds $lock." >&2; exit 1; }
trap 'rmdir "$lock"' EXIT
[ "$(git -C "$root" rev-parse HEAD)" = "$(git -C "$checkout" rev-parse "$tag^{commit}")" ] \
  || { echo "The verification worktree moved away from $tag during the run." >&2; exit 1; }
cd "$root"

out="$main/build/release/$tag"
rm -rf "$out"
mkdir -p "$out"
cp dist/neongammon-"$version".tar.gz "$out/"

pythons="$(build/verify-venv/bin/python - <<'EOF'
import re, tomllib
build = tomllib.load(open("pyproject.toml", "rb"))["tool"]["cibuildwheel"]["build"]
print(" ".join(f"{m[0]}.{m[1:]}" for m in re.findall(r"cp(\d+)-\*", build)))
EOF
)"
test_command="$(build/verify-venv/bin/python -c 'import tomllib; print(tomllib.load(open("pyproject.toml","rb"))["tool"]["cibuildwheel"]["test-command"])')"
echo "Release $tag: CPython $pythons"

for py in $pythons; do
  printf '\n==> Wheel for Python %s\n' "$py"
  tag_py="cp${py/./}"
  # The deployment target sets the macosx_14_0 platform tag (satisfies macOS 13.3+ ACCELERATE_NEW_LAPACK).
  MACOSX_DEPLOYMENT_TARGET=14.0 uv build --quiet --wheel --python "$py" --out-dir "$out"
  wheel="$out/neongammon-$version-$tag_py-$tag_py-macosx_14_0_arm64.whl"
  [ -f "$wheel" ] || { echo "Expected $wheel" >&2; ls "$out" >&2; exit 1; }

  # The extension may link only system libraries, never Homebrew or MacPorts.
  tmp="$(mktemp -d)"
  unzip -q "$wheel" -d "$tmp/unpacked"
  foreign="$(find "$tmp/unpacked" -name '*.so' -exec otool -L {} + \
    | awk 'NR > 1 && $1 !~ /^(\/usr\/lib\/|\/System\/|@rpath\/|@loader_path\/)/ && $1 !~ /:$/ {print $1}')"
  if [ -n "$foreign" ]; then
    echo "The wheel links libraries outside the system: $foreign" >&2
    exit 1
  fi

  # Like cibuildwheel: a fresh venv, the tests copied outside the checkout.
  uv venv --quiet --seed --python "$py" "$tmp/venv"
  uv pip install --quiet --python "$tmp/venv/bin/python" "$wheel" pytest "tomli; python_version < '3.11'"
  mkdir "$tmp/project"
  cp -R tests scripts pyproject.toml "$tmp/project/"
  (cd "$tmp/project" && PATH="$tmp/venv/bin:$PATH" bash -c "$test_command")
  rm -rf "$tmp"
done

printf '\nAssets for %s in %s:\n' "$tag" "$out"
ls -1 "$out"

if [ "$upload" = 1 ]; then
  repo=HendrikReh/neongammon
  gh release view "$tag" --repo "$repo" >/dev/null 2>&1 \
    || gh release create "$tag" --repo "$repo" --verify-tag --title "$tag" --notes "See CHANGELOG.md."
  gh release upload "$tag" "$out"/* --repo "$repo" --clobber
  echo "Uploaded to https://github.com/$repo/releases/tag/$tag"
fi
