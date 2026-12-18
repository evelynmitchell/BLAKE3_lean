#!/bin/sh
# Usage: sh supercop/check.sh [SUPERCOP_VERSION]
# Extracts supercop/blake3-servil-supercop-*.tar.gz into a fresh SUPERCOP tree
# and runs ./do-part init, crypto_core blake3subtree{8,16,32}, and
# crypto_hash blake3, verifying checksums, zero servil_* compiler/namespace
# warnings, and reporting SUPERCOP's chosen implementation for each primitive.
set -e
v=${1:-20261018}
here=$(cd "$(dirname "$0")" && pwd)
set -- "$here"/blake3-servil-supercop-*.tar.gz
[ "$#" -eq 1 ] && [ -f "$1" ] || {
  echo "expected exactly one $here/blake3-servil-supercop-*.tar.gz (run supercop/make-tarball.sh)" >&2
  exit 1
}
tarball=$1
mkdir -p "${TMPDIR:-/tmp}"
w=$(mktemp -d "${TMPDIR:-/tmp}/supercop-check.XXXXXX")
cd "$w"
curl -sSfL "https://bench.cr.yp.to/supercop/supercop-$v.tar.xz" | tar -xJ
cd "supercop-$v"
tar -xzf "$tarball"
[ -f crypto_hash/blake3/servil_ref/hash.c ] && [ -f crypto_core/blake3subtree32/servil_ref/core.c ] || {
  echo "$tarball is missing expected crypto_core/ and crypto_hash/ entries" >&2
  exit 1
}
./do-part init > ../init.log 2>&1 || true

check_data() {
  label=$1
  data=$2
  awk -v label="$label" '
    $7 == "try" {
      sums[$8]++
      if ($9 != "ok") bad++
      if ($13 ~ /servil_/) ours++
    }
    $7 == "implementation" { chosen = $8 }
    $7 == "fromcompiler" && $8 ~ /servil_/ { warn++ }
    $7 == "namespace" && $8 ~ /servil_/ { ns++ }
    END {
      n = 0; for (s in sums) n++
      printf "%s: chosen=%s checksums=%d_distinct/%d_fail servil_builds=%d warns=%d ns=%d\n", label, chosen, n, bad+0, ours+0, warn+0, ns+0
      if (!ours || bad || n != 1 || warn || ns) {
        printf "FAIL: %s check failed\n", label
        exit 1
      }
    }' "$data"
}

for prim in blake3subtree8 blake3subtree16 blake3subtree32; do
  ./do-part crypto_core "$prim" > "../core-$prim.log" 2>&1 || true
  cp bench/*/data "../data-$prim"
  check_data "crypto_core/$prim" "../data-$prim"
done
./do-part crypto_hash blake3 > ../blake3.log 2>&1 || true
cp bench/*/data ../data-blake3
check_data "crypto_hash/blake3" "../data-blake3"
echo "tarball: $tarball"
echo "logs & data: $w"
