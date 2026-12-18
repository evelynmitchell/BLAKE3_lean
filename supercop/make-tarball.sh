#!/bin/sh
# Usage: sh supercop/make-tarball.sh RELEASE_COMMIT
# Verifies that the assembly kernels under c/ match RELEASE_COMMIT (which must
# be present locally), removes any prior supercop/blake3-servil-*.tar.gz, and
# writes the deterministic zero-Rust SUPERCOP tarball
# supercop/blake3-servil-supercop-<7-hex>.tar.gz via tools/supercop_export.py.
set -e
rev=${1:?usage: sh supercop/make-tarball.sh RELEASE_COMMIT}
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
full=$(git rev-parse --verify "${rev}^{commit}")
if ! git diff --quiet "$full" -- c/; then
  echo "error: c/ differs from $full; export from a checkout whose c/ matches $full" >&2
  exit 1
fi
short=$(printf '%s' "$full" | cut -c1-7)
tarball="supercop/blake3-servil-supercop-${short}.tar.gz"
rm -f supercop/blake3-servil-*.tar.gz
tmp=$(mktemp -d "${TMPDIR:-/tmp}/supercop-export.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
python3 tools/supercop_export.py --out "$tmp/out" --rev "$full" --tarball "$tarball"
sha256sum "$tarball" 2>/dev/null || shasum -a 256 "$tarball"
python3 tools/blake3_ref.py "$tarball"
