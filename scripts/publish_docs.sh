#!/usr/bin/env bash
# Builds, verifies, and publishes NeonGammon's Zensical handbook. See docs/releasing.md.
#
#   scripts/publish_docs.sh                     verify locally and publish origin/main to GitHub Pages
#   scripts/publish_docs.sh --ref <ref>         verify and publish another ref (default: main)
#   scripts/publish_docs.sh --dry-run           verify the strict build from a clean git archive only
#   scripts/publish_docs.sh --zip <tag>         build build/release/<tag>/neongammon-<ver>-handbook.zip
#   scripts/publish_docs.sh --zip <tag> --upload  also attach the ZIP to GitHub Release <tag>
#
# Needs Python 3.11+ (with Zensical from requirements-docs.txt) and, for
# publishing or --upload, the authenticated GitHub CLI (gh).
set -euo pipefail

usage() { sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'; }

repo="HendrikReh/neongammon"
pages_url="https://hendrikreh.github.io/neongammon/"
ref="main"
dry_run=0
zip_tag=""
upload=0

while [ $# -gt 0 ]; do
  case "$1" in
    --ref) ref="${2:?--ref needs a git ref}"; shift ;;
    --dry-run) dry_run=1 ;;
    --zip) zip_tag="${2:?--zip needs a release tag}"; shift ;;
    --upload) upload=1 ;;
    -h|--help) usage; exit 0 ;;
    *) printf 'Unknown option: %s\n\n' "$1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

if [ "$upload" = 1 ] && [ -z "$zip_tag" ]; then
  echo "--upload requires --zip <tag>" >&2
  exit 2
fi
if [ "$dry_run" = 1 ] && [ -n "$zip_tag" ]; then
  echo "--dry-run cannot be combined with --zip" >&2
  exit 2
fi

checkout="$(git rev-parse --show-toplevel)"
main="$(dirname "$(git -C "$checkout" rev-parse --path-format=absolute --git-common-dir)")"

# Resolve or bootstrap the docs virtualenv in the main checkout's build/ folder.
if [ -n "${NEONGAMMON_DOCS_PYTHON:-}" ]; then
  docs_python="$NEONGAMMON_DOCS_PYTHON"
  zensical_bin="$(dirname "$docs_python")/zensical"
else
  docs_venv="$main/build/docs-venv"
  docs_python="$docs_venv/bin/python"
  zensical_bin="$docs_venv/bin/zensical"
  if [ ! -x "$zensical_bin" ]; then
    python3 -m venv "$docs_venv"
    "$docs_python" -m pip install -q -r "$checkout/requirements-docs.txt"
  fi
fi

tmp="$(mktemp -d)"
actions_were_disabled=0
cleanup() {
  if [ "$actions_were_disabled" = 1 ]; then
    gh api -X PUT "repos/$repo/actions/permissions" -F enabled=false >/dev/null 2>&1 \
      || echo "Warning: could not re-disable GitHub Actions on $repo" >&2
  fi
  rm -rf "$tmp"
}
trap cleanup EXIT

build_archive() {
  local target_ref="$1"
  local dest="$2"
  mkdir -p "$dest"
  git -C "$checkout" archive "$target_ref" | tar -x -C "$dest"
  (
    cd "$dest"
    "$zensical_bin" build --clean --strict
    test -s site/index.html
  )
}

if [ -n "$zip_tag" ]; then
  git -C "$checkout" rev-parse --verify --quiet "refs/tags/$zip_tag" >/dev/null \
    || { echo "Tag $zip_tag does not exist in this checkout." >&2; exit 1; }
  version="$(git -C "$checkout" show "$zip_tag:pyproject.toml" | sed -n 's/^version = "\(.*\)"$/\1/p' | head -1)"
  if [ "v$version" != "$zip_tag" ]; then
    echo "pyproject.toml at $zip_tag has version $version, which does not match $zip_tag." >&2
    exit 1
  fi
  build_archive "$zip_tag" "$tmp/src"
  out_dir="$main/build/release/$zip_tag"
  mkdir -p "$out_dir"
  zip_path="$out_dir/neongammon-$version-handbook.zip"
  rm -f "$zip_path"
  (cd "$tmp/src/site" && zip -rq "$zip_path" .)
  shasum -a 256 "$zip_path"
  if [ "$upload" = 1 ]; then
    gh release upload "$zip_tag" "$zip_path" --repo "$repo" --clobber
    echo "Uploaded $(basename "$zip_path") to https://github.com/$repo/releases/tag/$zip_tag"
  fi
  exit 0
fi

# Verify locally from the exact git ref before touching GitHub.
local_ref="$ref"
if git -C "$checkout" rev-parse --verify --quiet "refs/remotes/origin/$ref" >/dev/null; then
  local_ref="origin/$ref"
fi
commit="$(git -C "$checkout" rev-parse --verify "$local_ref^{commit}")"
printf '==> Building handbook from %s (%s)\n' "$local_ref" "$(git -C "$checkout" rev-parse --short "$commit")"
build_archive "$commit" "$tmp/src"

if [ "$dry_run" = 1 ]; then
  echo "Dry run passed ($local_ref)."
  exit 0
fi

# Temporarily enable GitHub Actions if disabled (Source tests and Build wheels
# remain disabled_manually), dispatch docs.yml, and restore Actions on exit.
was_enabled="$(gh api "repos/$repo/actions/permissions" --jq '.enabled')"
if [ "$was_enabled" = "false" ]; then
  printf '==> Temporarily enabling GitHub Actions on %s\n' "$repo"
  gh api -X PUT "repos/$repo/actions/permissions" -F enabled=true >/dev/null
  actions_were_disabled=1
fi

before_id="$(gh run list --repo "$repo" --workflow docs.yml --limit 1 --json databaseId --jq '.[0].databaseId // 0')"
printf '==> Dispatching docs.yml on %s\n' "$ref"
gh workflow run docs.yml --repo "$repo" --ref "$ref"

run_id=""
for _ in $(seq 1 30); do
  cand="$(gh run list --repo "$repo" --workflow docs.yml --limit 1 --json databaseId --jq '.[0].databaseId // 0')"
  if [ -n "$cand" ] && [ "$cand" != "$before_id" ]; then
    run_id="$cand"
    break
  fi
  sleep 2
done
[ -n "$run_id" ] || { echo "Timed out waiting for docs.yml workflow run to appear." >&2; exit 1; }

printf '==> Watching Documentation run %s\n' "$run_id"
gh run watch "$run_id" --repo "$repo" --exit-status

# Restore Actions before the final HTTP check so any curl error cannot skip cleanup.
if [ "$actions_were_disabled" = 1 ]; then
  gh api -X PUT "repos/$repo/actions/permissions" -F enabled=false >/dev/null
  actions_were_disabled=0
fi

printf '==> Verifying %s\n' "$pages_url"
curl -fsSLI "$pages_url" | grep -iE '^(HTTP/|last-modified:)'
echo "Published NeonGammon handbook to $pages_url"
