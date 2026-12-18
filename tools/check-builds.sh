#!/bin/sh
# The builds the Mac's and the VM's suites leave out, checked in minutes
# on this machine (part of a candidate's gate, CONTRIBUTING.md): the library
# on one CPU without SME2, tested; warnings as errors for the library and
# b3sum; the C API, tested from Rust and from C; compile/codegen checks
# for x86-64 and macOS AArch64 (via rustc's global_asm!, with no external
# C compiler); and the stop for every other target. Each failure stops the
# script.
#
#     sh tools/check-builds.sh
set -eu
cd "$(git rev-parse --show-toplevel)"
[ "${CARGO_TARGET_DIR:-}" != /tmp/target ] || unset CARGO_TARGET_DIR
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-"$PWD/target"}
# Pin every Cargo build in this script to the audited workspace lockfile
# (tools/release/Cargo.lock) and restore/clean up root Cargo.lock on exit.
_lock_backup=""
if [ -f Cargo.lock ]; then
	_lock_backup=$(mktemp "${TMPDIR:-/tmp}/check-builds-lock.XXXXXX")
	cp Cargo.lock "$_lock_backup"
fi
_cleanup_lock() {
	_rc=$?
	if [ ! -f Cargo.lock ] || ! cmp -s tools/release/Cargo.lock Cargo.lock; then
		echo "check-builds: Cargo modified Cargo.lock" >&2
		_rc=1
	fi
	if [ -n "$_lock_backup" ]; then
		mv -f "$_lock_backup" Cargo.lock
	else
		rm -f Cargo.lock
	fi
	exit "$_rc"
}
trap _cleanup_lock EXIT
cp tools/release/Cargo.lock Cargo.lock
rustup target add x86_64-unknown-linux-gnu aarch64-apple-darwin x86_64-pc-windows-msvc x86_64-pc-windows-gnu aarch64-pc-windows-msvc x86_64-unknown-none aarch64-unknown-none 2>/dev/null
rustup component add llvm-tools 2>/dev/null || true
step() { echo "== $*"; "$@"; }
# The version names this commit truly (tools/gen-ver.py: a release's on
# the release commit alone, X.Y.Z+dev after it).
step python3 tools/gen-ver.py --check
step python3 tools/unsafe_reasons.py
step sh -c 'base=$(git rev-parse --verify -q origin/next || git rev-parse --verify -q HEAD~1); [ -n "$base" ] || { echo "counts: cannot resolve base revision" >&2; exit 1; }; python3 tools/counts.py --check "$base"'
# An example that must not compile names the compiler's reason
# (compile_fail,E0308) where the compiler gives one a code. Stable
# rustdoc takes any failure for it; with
# this switch it holds each such example to its reason, across the workspace.
step sh -c 'RUSTC_BOOTSTRAP=1 cargo test -q --locked --workspace --doc'
RUSTFLAGS="-D warnings" step cargo check -q --locked --workspace --lib
RUSTFLAGS="-D warnings" step cargo check -q --locked --workspace --release --all-features --tests --examples
# The crate with the pool (threads/). One CPU, as in a one-CPU container:
# the pool has no worker thread, and the caller hashes everything (the
# suites run on many CPUs and never reach that path). The CPU is the
# first of those this shell may use: CPU 0 need not be one of them.
one_cpu=$(taskset -cp $$ | sed 's/.*: *//; s/[,-].*//')
step sh -c "taskset -c $one_cpu cargo nextest run --locked -p blake3-servil --cargo-quiet --release --lib"
# The pool's handshakes (the finish line, the park, the waker slot) under
# the model checker, every schedule Shuttle explores: seconds. Until
# November 15, 2026 they ran only inside the mutation check, so a change
# that broke one could pass every gate that was not about its own lines.
step sh -c 'RUSTFLAGS="--cfg shuttle" cargo test -q --locked -p blake3-servil --release --test shuttle_finish --test shuttle_park --test shuttle_waker --test shuttle_pipeline --test shuttle_source_ring'
# The Pipeline's model fails for each planted fault (a build of it each,
# in a copy of this tree: no fault is ever planted here).
step python3 tools/pipeline_model_controls.py
step python3 tools/test_check_waker_order.py
# Shuttle's SC model cannot check the RCpc wake-publication barrier.
step python3 tools/check-waker-order.py
# Crate [lints.clippy] enforcement across the entire workspace (no silent narrowing `as`).
step cargo clippy -q --locked --workspace --no-deps -- -D warnings
RUSTFLAGS="-D warnings" step cargo check -q --locked --workspace --tests --examples --target x86_64-unknown-linux-gnu
# A build for any other target stops in build.rs, naming official BLAKE3
# (#160, #180): 32-bit Windows, macOS x86-64, WebAssembly, x86-64 Linux with
# pointers of 32 bits (x32), and freestanding x86-64 Linux without std
# (x86_64-unknown-linux-none). The build script runs even where the
# target's standard library is absent; the builds below are the control.
for target in i686-pc-windows-msvc x86_64-apple-darwin wasm32-unknown-unknown x86_64-unknown-linux-gnux32 x86_64-unknown-linux-none; do
	step sh -c "cargo check -q --locked --keep-going --target $target 2>&1 | grep -q 'for $target, use official BLAKE3'"
done
# Assembly is built directly by rustc via core::arch::global_asm! (#487),
# so building both shipped library crates standalone (core on Linux x86-64,
# macOS AArch64, Windows x86-64 MSVC/GNU, Windows AArch64 MSVC, and bare-metal
# x86_64-unknown-none / aarch64-unknown-none; threads on the OS-backed targets)
# requires no external C compiler. Bare-metal `.rlib`s are also checked with
# `nm -u` to ensure zero libc/std/alloc symbol references (#595).
step sh -c 'no_cc="$CARGO_TARGET_DIR/no-cc"; rm -rf "$no_cc"; llvm_nm="$(rustc --print sysroot)/lib/rustlib/$(rustc -vV | awk "/^host:/{print \$2}")/bin/llvm-nm"; [ -x "$llvm_nm" ] || llvm_nm=$(command -v llvm-nm || command -v nm); run_no_cc() { env CC_FORCE_DISABLE=1 CC=/nonexistent/cc TARGET_CC=/nonexistent/cc HOST_CC=/nonexistent/cc CC_x86_64_unknown_linux_gnu=/nonexistent/cc CC_aarch64_apple_darwin=/nonexistent/cc CC_x86_64_pc_windows_msvc=/nonexistent/cc CC_x86_64_pc_windows_gnu=/nonexistent/cc CC_aarch64_pc_windows_msvc=/nonexistent/cc CC_x86_64_unknown_none=/nonexistent/cc CC_aarch64_unknown_none=/nonexistent/cc "CC_x86_64-unknown-linux-gnu=/nonexistent/cc" "CC_aarch64-apple-darwin=/nonexistent/cc" "CC_x86_64-pc-windows-msvc=/nonexistent/cc" "CC_x86_64-pc-windows-gnu=/nonexistent/cc" "CC_aarch64-pc-windows-msvc=/nonexistent/cc" "CC_x86_64-unknown-none=/nonexistent/cc" "CC_aarch64-unknown-none=/nonexistent/cc" CARGO_TARGET_DIR="$no_cc" "$@"; }; for target in x86_64-unknown-linux-gnu aarch64-apple-darwin x86_64-pc-windows-msvc x86_64-pc-windows-gnu aarch64-pc-windows-msvc; do RUSTFLAGS="-D warnings" run_no_cc cargo build -q --locked --release --lib --target "$target" && RUSTFLAGS="-D warnings" run_no_cc cargo build -q --locked --release --manifest-path threads/Cargo.toml --lib --target "$target" || exit 1; done; for target in x86_64-unknown-none aarch64-unknown-none; do rlib=$(RUSTFLAGS="-D warnings" run_no_cc cargo build -q --locked --release --lib --target "$target" --message-format=json | python3 -c "import json,sys; print([f for line in sys.stdin if (m:=json.loads(line)).get(\"reason\")==\"compiler-artifact\" and m.get(\"target\",{}).get(\"name\")==\"blake3_servil_core\" for f in m.get(\"filenames\",[]) if f.endswith(\".rlib\")][-1])") || exit 1; [ -f "$rlib" ] || { echo "missing $rlib" >&2; exit 1; }; syms=$("$llvm_nm" -u "$rlib" 2>/dev/null | awk "\$1 == \"U\" {print \$2}" | sort -u); [ -n "$syms" ] || { echo "llvm-nm -u returned no symbols for $rlib" >&2; exit 1; }; bad=$(printf "%s\n" "$syms" | grep -Ev "^(_ZN|_R|blake3_servil_|anon\.|memcpy|memmove|memset|memcmp|bcmp|__rust_probestack)" || true); [ -z "$bad" ] || { echo "unexpected undefined bare-metal symbols for $target: $bad" >&2; exit 1; }; done; rm -rf "$no_cc"'
# Every generated kernel file matches its generator's output (checked in parallel,
# and fail-closed against any unregistered tools/gen_*.py).
step python3 -c '
import concurrent.futures, pathlib, subprocess, sys
pairs = [
    ("tools/gen_neon_hybrid.py", "c/blake3_neon_hybrid_aarch64.S"),
    ("tools/gen_sme2_hybrid.py", "c/blake3_sme2_hybrid_aarch64.S"),
    ("tools/gen_x86.py", "c/blake3_partial_x86-64_unix.S"),
    ("tools/gen_x86_chunk_root.py", "c/blake3_chunk_root_x86-64_unix.S"),
    ("tools/gen_avx512_32.py", "c/blake3_avx512_32.S"),
    ("tools/gen_output16.py", "c/blake3_output16.S"),
    ("tools/gen_output8.py", "c/blake3_output8.S"),
    ("tools/gen_packed_x86.py", "c/blake3_packed_x86-64_unix.S"),
    ("tools/gen_packed_sme2.py", "c/blake3_packed_sme2_aarch64.S"),
    ("tools/gen_packed_neon.py", "c/blake3_packed_neon_aarch64.S"),
    ("tools/gen_output_sme2.py", "c/blake3_output_sme2_aarch64.S"),
    ("tools/gen_output_neon.py", "c/blake3_output_neon_aarch64.S"),
    ("tools/gen_riscv_scalar.py", "c/blake3_scalar_riscv64.S"),
    ("tools/gen_riscv_rvv.py", "c/blake3_rvv_riscv64.S"),
    ("tools/gen_thumb_scalar.py", "c/blake3_scalar_thumbv8m.S"),
    ("tools/gen_mve.py", "c/blake3_mve_thumbv8m.S"),
]
discovered = {str(p) for p in pathlib.Path("tools").glob("gen_*.py")}
listed = {gen for gen, _ in pairs}
if discovered != listed:
    sys.exit(f"generator list drift: missing={sorted(discovered - listed)} extra={sorted(listed - discovered)}")
def check(pair):
    gen, asm = pair
    out = subprocess.run([sys.executable, gen], capture_output=True, check=True).stdout
    want = pathlib.Path(asm).read_bytes()
    return None if out == want else f"{asm} differs from {gen}"
with concurrent.futures.ThreadPoolExecutor() as ex:
    bad = [e for e in ex.map(check, pairs) if e]
if bad:
    sys.exit("\n".join(bad))
'
# Both crates document their traits and account for their lifecycle
# operations: with every feature on, so that a trait implementation
# behind a feature (as 0.9's Zeroize was) is one of those accounted for.
step python3 tools/test_api.py
step python3 tools/test_stack_budget.py
step python3 tools/stack_budget.py
for manifest in Cargo.toml threads/Cargo.toml; do
    step sh -c 'RUSTC_BOOTSTRAP=1 cargo rustdoc -q --locked --manifest-path "$0" --lib --all-features -- -Z unstable-options --output-format json' "$manifest"
done
step python3 tools/api.py "$CARGO_TARGET_DIR/doc/blake3_servil_core.json" --check docs/core-api.md
step python3 tools/api.py "$CARGO_TARGET_DIR/doc/blake3_servil.json" --check
echo "check-builds: every build passes"
