#!/bin/sh
# Run a Cargo command against the repository's audited lockfile
# (tools/release/Cargo.lock) and the root workspace (Cargo.toml),
# verifying Cargo never modifies the lock and never leaving dirty lock
# state behind in the caller's checkout.
#
#     sh tools/ci-locked.sh check -p blake3-servil-core --lib
#     sh tools/ci-locked.sh nextest run -p blake3-servil-core
#     sh tools/ci-locked.sh test --doc -p blake3-servil
set -eu
if [ "$#" -lt 1 ]; then
  echo "usage: sh tools/ci-locked.sh <cargo-subcommand> [ARGS...]" >&2
  exit 2
fi

CARGO_BIN=${CARGO:-cargo}
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
target_dir=${CARGO_TARGET_DIR:-"$root/target"}
lock="$root/Cargo.lock"
audited="$root/tools/release/Cargo.lock"

# Serialize concurrent invocations touching $root/Cargo.lock when flock exists.
if [ "${_CI_LOCKED_HELD:-0}" != 1 ] && command -v flock >/dev/null 2>&1; then
  mkdir -p "$target_dir"
  export _CI_LOCKED_HELD=1
  exec flock "$target_dir/.ci-locked.lock" "$0" "$@"
fi

backup=""
if [ -f "$lock" ]; then
  backup=$(mktemp "${TMPDIR:-/tmp}/ci-locked-backup.XXXXXX")
  cp "$lock" "$backup"
fi

restore_and_check() {
  rc=$?
  if [ ! -f "$lock" ] || ! cmp -s "$audited" "$lock"; then
    echo "ci-locked: Cargo modified Cargo.lock" >&2
    rc=1
  fi
  if [ -n "$backup" ]; then
    mv -f "$backup" "$lock"
  else
    rm -f "$lock"
  fi
  exit "$rc"
}
trap restore_and_check EXIT

cp "$audited" "$lock"

if [ "$1" = "nextest" ] && [ "$#" -ge 2 ]; then
  sub1=$1
  sub2=$2
  shift 2
  "$CARGO_BIN" "$sub1" "$sub2" --locked --manifest-path "$root/Cargo.toml" --target-dir "$target_dir" "$@"
else
  sub1=$1
  shift 1
  "$CARGO_BIN" "$sub1" --locked --manifest-path "$root/Cargo.toml" --target-dir "$target_dir" "$@"
fi
