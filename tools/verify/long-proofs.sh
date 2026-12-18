#!/bin/sh
# The proofs for one commit, on this VM, their result posted to GitHub as
# the commit's status "long proofs" (beside CI's checks): the Lean
# specification against C2SP's text and the proofs' definition from it;
# the generated files against their generators; the helpers; every
# hybrid kernel; every SME2 kernel at every group count; every kind of
# x86-64 case prove_x86.py declares (compressions, hash_many, xof_many,
# the chunk root, the partial pass), plus hash_many at every input count
# (prove_x86_loop.py); the instruction models checked against the CPU;
# and the proofs' mutants.
# Run under a bounded process-group supervisor; nothing should measure
# meanwhile. The logs stay in tmp/long-proofs/COMMIT-INPUTS/, and
# the status names their SHA-256 and BLAKE3 hashes.
#
#     sh tools/verify/long-proofs.sh [COMMIT]     (default HEAD)
set -eu
root=$(cd "$(dirname "$0")/../.." && pwd)
commit=$(git -C "$root" rev-parse "${1:-HEAD}")
token=$(cat "$root/ghtokenclassic.txt")
tree="$(python3 -c 'import tempfile; print(tempfile.gettempdir())')/long-proofs-$commit"
status() {
	python3 -c 'import json, sys; print(json.dumps({"state": sys.argv[1], "context": "long proofs", "description": sys.argv[2]}))' "$1" "$2" |
		curl -sSf --retry 5 --retry-all-errors --retry-delay 10 -o /dev/null -X POST -H "Authorization: token $token" -d @- \
			"https://api.github.com/repos/servil-software-factory/BLAKE3/statuses/$commit"
}
# A status attaches to a commit GitHub has: an unpushed one fails at the
# first post (HTTP 422), after nothing; say so plainly.
curl -sf -o /dev/null -H "Authorization: token $token" "https://api.github.com/repos/servil-software-factory/BLAKE3/commits/$commit" ||
	{ echo "long-proofs: GitHub has no commit $commit: push it first (the run posts its status there)" >&2; exit 1; }
b64() { printf %s "$1" | tr a-f A-F | basenc --base16 -d | basenc --base64url | tr -d '='; }
# The inputs that can change a proof result: the kernels, the proof
# tools, the specification and the vectors written from it, every checked
# generator, and the executing
# driver, which can come from another commit. A green run with identical
# inputs is reused; its status names the run that already passed.
inputs=$(listing=$(git -C "$root" ls-tree "$commit" -- c c2sp tools/verify test_vectors/lean_vectors.json tools/gen_neon_hybrid.py tools/gen_sme2_hybrid.py tools/gen_x86.py tools/gen_x86_chunk_root.py tools/gen_avx512_32.py tools/gen_output16.py tools/gen_output8.py tools/gen_output_sme2.py tools/gen_output_neon.py tools/gen_packed_x86.py tools/gen_packed_sme2.py tools/gen_packed_neon.py tools/gen_riscv_scalar.py tools/gen_riscv_rvv.py tools/gen_thumb_scalar.py tools/gen_mve.py) && driver=$(sha256sum < "$0") && qver() { q=$1; [ -n "$q" ] || q=$(command -v "$2" 2>/dev/null || true); if [ -z "$q" ]; then echo none; else out=$("$q" --version) && ver=$(printf '%s\n' "$out" | head -n 1) && [ -n "$ver" ] && printf '%s\n' "$ver"; fi; } && ta=$(qver "${THUMB_QEMU:-}" qemu-system-arm) && rv=$(qver "${RISCV_QEMU:-}" qemu-riscv64) && printf '%s\n%s\nqemu-arm=%s\nqemu-riscv=%s\n' "$listing" "$driver" "$ta" "$rv" | sha256sum | cut -d' ' -f1)
logs=$root/tmp/long-proofs/$commit-$inputs
record=$root/tmp/long-proofs/inputs/$inputs.txt
if [ -f "$record" ]; then
	prior=$(sed -n '1p' "$record")
	psha=$(sed -n '2p' "$record")
	pb3=$(sed -n '3p' "$record")
	description="passed; inputs as $(printf %s "$prior" | cut -c1-12); SHA-256 $(b64 $psha) BLAKE3 $(b64 $pb3)"
	[ ${#description} -le 140 ] || { echo "long-proofs: the status description is ${#description} characters, over GitHub's 140: $description" >&2; exit 1; }
	status success "$description"
	echo "long proofs passed for $commit; same proof inputs as $prior, not rerun; logs in $root/tmp/long-proofs/$prior-$inputs, SHA-256 $psha, BLAKE3 $pb3 (hex)"
	exit 0
fi
# The CPU cross-check needs an Arm CPU, and the x86 proofs up to 24 GB a
# case (prove_x86.py's wide cases), which one machine of ours does not
# have together. On a host that is not Arm, LONG_PROOFS_ARM names a
# program that runs `python3 tools/verify/cross_check.py` at COMMIT (its
# one argument) on an Arm CPU and passes on its output and exit status.
arm=yes
case $(uname -m) in aarch64 | arm64) ;; *)
	arm=no
	[ -n "${LONG_PROOFS_ARM:-}" ] || { echo "long-proofs: this host is not Arm: set LONG_PROOFS_ARM to the program that runs cross_check.py on an Arm CPU" >&2; exit 1; }
	;;
esac
mkdir -p "$logs"
rm -rf "$tree"
git -C "$root" worktree prune
git -C "$root" worktree add -q --detach "$tree" "$commit"
status pending "running on $(uname -n)"
# The times outlive the worktree: kept in the checkout's tmp/ (tools/timings.py).
export BLAKE3_TIMINGS=${BLAKE3_TIMINGS:-"$root/tmp/timings.tsv"}
cd "$tree"
export ELAN_HOME=${ELAN_HOME:-"$HOME/.elan"}
export PATH="$ELAN_HOME/bin:$PATH"
verdict=passed state=success
run() {  # name, command...: its log in $logs/name.txt; a failure ends the run
	name=$1; shift
	[ "$state" = success ] || return 0
	# Timed (tools/timings.py): its time and usual time end its log.
	python3 tools/timings.py run "$name" -- "$@" > "$logs/$name.txt" 2>&1 || { verdict="FAILED ($name)" state=failure; }
}
run lean_spec python3 c2sp/BLAKE3/check.py
# What ran the proofs, in the logs the status's hashes cover: the solver's
# version above all (Z3 4.13.3 crashed as it exited, November 15, 2026).
run versions sh -c 'uname -srm && python3 --version && python3 -c "import z3; print(\"z3\", z3.get_version_string())" && (cd c2sp/BLAKE3 && lake --version)'
run lean_emit sh -c 'python3 tools/verify/lean/emit.py && git diff --exit-code tools/verify/lean/compress.json tools/verify/lean/Generic.lean'
run lean_vectors sh -c '(cd tools/verify/lean && lake build vectors && .lake/build/bin/vectors ../../../test_vectors/lean_vectors.json) && git diff --exit-code test_vectors/lean_vectors.json'
run generated sh -c 'python3 tools/gen_neon_hybrid.py | cmp - c/blake3_neon_hybrid_aarch64.S && python3 tools/gen_sme2_hybrid.py | cmp - c/blake3_sme2_hybrid_aarch64.S && python3 tools/gen_x86.py | cmp - c/blake3_partial_x86-64_unix.S && python3 tools/gen_x86_chunk_root.py | cmp - c/blake3_chunk_root_x86-64_unix.S && python3 tools/gen_avx512_32.py | cmp - c/blake3_avx512_32.S && python3 tools/gen_output16.py | cmp - c/blake3_output16.S && python3 tools/gen_output8.py | cmp - c/blake3_output8.S && python3 tools/gen_output_sme2.py | cmp - c/blake3_output_sme2_aarch64.S && python3 tools/gen_output_neon.py | cmp - c/blake3_output_neon_aarch64.S && python3 tools/gen_packed_x86.py | cmp - c/blake3_packed_x86-64_unix.S && python3 tools/gen_packed_sme2.py | cmp - c/blake3_packed_sme2_aarch64.S && python3 tools/gen_packed_neon.py | cmp - c/blake3_packed_neon_aarch64.S && python3 tools/gen_riscv_scalar.py | cmp - c/blake3_scalar_riscv64.S && python3 tools/gen_riscv_rvv.py | cmp - c/blake3_rvv_riscv64.S && python3 tools/gen_thumb_scalar.py | cmp - c/blake3_scalar_thumbv8m.S && python3 tools/gen_mve.py | cmp - c/blake3_mve_thumbv8m.S'
run helpers python3 -m unittest discover -s tools/verify -p 'test_*.py'
run prove_hybrid python3 tools/verify/prove_hybrid.py
run prove_riscv python3 tools/verify/prove_riscv.py
run cross_check_riscv sh -c 'if [ -n "${RISCV_QEMU:-}" ] || command -v qemu-riscv64 >/dev/null 2>&1; then python3 tools/verify/cross_check_riscv.py; else echo "qemu-riscv64 not present on this host; cross-check skipped (run manually with RISCV_QEMU set)"; fi'
run prove_thumb python3 tools/verify/prove_thumb.py
run cross_check_thumb sh -c 'if [ -n "${THUMB_QEMU:-}" ] || command -v qemu-system-arm >/dev/null 2>&1; then python3 tools/verify/cross_check_thumb.py; else echo "qemu-system-arm not present on this host; cross-check skipped (run manually with THUMB_QEMU set)"; fi'
run prove_sme2 python3 tools/verify/prove_sme2.py chunks chunks_at messages parents xof chunks_x2 every chunks_at_every parents_every xof_every messages_every messages1_every x2_every
# Every kind prove_x86.py declares: the commit's own list, so a kernel a
# commit adds is proved by the script that checks it, whichever commit's
# copy of this script runs (October 25: the main line's copy named four kinds and
# skipped a candidate's two new kernels).
run prove_x86 python3 tools/verify/prove_x86.py
run prove_output python3 tools/verify/prove_output.py
run prove_output8 python3 tools/verify/prove_output8.py
run prove_output_aarch64 python3 tools/verify/prove_output_aarch64.py
run prove_packed_x86 python3 tools/verify/prove_packed_x86.py
run prove_packed_aarch64 python3 tools/verify/prove_packed_aarch64.py
run prove_x86_loop sh -c 'ulimit -v 6291456; exec python3 tools/verify/prove_x86_loop.py'
if [ $arm = yes ]; then
	run cross_check python3 tools/verify/cross_check.py
else
	run cross_check "$LONG_PROOFS_ARM" "$commit"
fi
run mutants python3 tools/verify/mutants.py
b3=$(cat "$logs"/*.txt | python3 -c '
import sys
sys.path.insert(0, sys.argv[1])
import blake3_ref
h = blake3_ref.Hasher()
while chunk := sys.stdin.buffer.read(65536):
    h.update(chunk)
print(h.hexdigest())
' "$root/tools")
sha=$(cat "$logs"/*.txt | sha256sum | cut -d' ' -f1)
# The status's description holds 140 characters: the logs' two hashes,
# each whole in base64url (RFC 4648, 43 characters for 256 bits), fit
# beside the verdict.
description="$verdict; base64url SHA-256 $(b64 $sha) BLAKE3 $(b64 $b3)"
[ ${#description} -le 140 ] || { echo "long-proofs: the status description is ${#description} characters, over GitHub's 140: $description" >&2; exit 1; }
# The record first, then the status: a post that fails (a network down)
# loses no green run, and running this again posts it without proving
# again (the record's path above, #197).
if [ "$state" = success ]; then
	mkdir -p "$root/tmp/long-proofs/inputs"
	printf '%s\n%s\n%s\n' "$commit" "$sha" "$b3" > "$record"
fi
status "$state" "$description" ||
	{ echo "long-proofs: the status post failed; the run's record is kept, so running this again posts it without proving again" >&2; exit 1; }
echo "long proofs $verdict for $commit; logs in $logs, SHA-256 $sha, BLAKE3 $b3 (hex)"
[ "$state" = success ]
