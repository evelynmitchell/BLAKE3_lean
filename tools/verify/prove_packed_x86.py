#!/usr/bin/env python3
"""Formally prove c/blake3_packed_x86-64_unix.S (all six direct-load
Packed<16/32/48> kernels: AVX-512 and AVX2) equal to BLAKE3's Lean spec
for ALL inputs, keys, and flags across groups in {0, 1, 2} under the
System V x86-64 ABI.
"""
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)

import lean_spec as spec
import prove_x86
import x86
from aarch64 import Ptr, Region, Unproved
from prove_hybrid import byte_symbols, same
from z3 import BitVec, BitVecVal, ZeroExt, simplify


def assemble_so():
    obj = os.path.join(tempfile.mkdtemp(), "blake3_packed_x86.o")
    src = os.path.join(ROOT, "c", "blake3_packed_x86-64_unix.S")
    clang = x86.tool("clang")
    subprocess.run([clang, "--target=x86_64-linux-gnu", "-c", src, "-o", obj], check=True)
    return x86.link(obj)


def prove_kernel(so, name, lanes_per_group, nbytes, groups):
    n = lanes_per_group * groups
    raw = byte_symbols("in_", max(n * nbytes, 1))
    key = byte_symbols("key", 32)
    regions = {
        "input": Region("input", max(n * nbytes, 1), False, lambda o: raw[o]),
        "key": Region("key", 32, False, lambda o: key[o]),
        "out": Region("out", max(32 * n, 1), True, None),
    }
    flags = BitVec("flags", 8)
    args = [
        Ptr("input", 0),
        BitVecVal(groups, 64),
        Ptr("key", 0),
        ZeroExt(56, flags),
        Ptr("out", 0),
    ]
    s = prove_x86.Setup(so, name, regions, args)
    m = s.run()

    out = m.regions["out"]
    if groups == 0:
        if out.bytes:
            raise Unproved(f"{name}: groups=0 wrote output bytes")
        return m.steps

    if any(i not in out.bytes for i in range(32 * n)):
        raise Unproved(f"{name}: output not wholly written")

    key_words = [simplify(w) for w in spec.words(key)]
    zero = BitVecVal(0, 8)
    ctr0 = BitVecVal(0, 64)
    bl = BitVecVal(nbytes, 32)
    f32 = ZeroExt(24, flags)

    for lane in range(n):
        padded = raw[lane * nbytes:(lane + 1) * nbytes] + [zero] * (64 - nbytes)
        want = spec.compress(key_words, spec.words(padded), ctr0, bl, f32)[:8]
        got = spec.words([out.bytes[32 * lane + j] for j in range(32)])
        for wi in range(8):
            if not same(got[wi], want[wi]):
                raise Unproved(f"{name}: lane {lane} word {wi} differs!")
    return m.steps


def prove_every(so, name, lanes, nbytes):
    """`name` at every group count from 2 to 2^40, by induction over its
    group loop (prove_packed_aarch64.prove_every's statement): group K's
    lane l hashes the `nbytes` input bytes at (lanes K + l) nbytes,
    zero-padded to a block of length nbytes, at out[32 (lanes K + l)..]."""
    import aarch64
    import induction
    from prove_counter_x86 import loop_head
    from z3 import Array, BitVecSort, Select, ULE, UGE, ULT
    g, k = BitVec("len_groups", 64), BitVec("len_k", 64)
    data = Array("input_bytes", BitVecSort(64), BitVecSort(8))
    key = byte_symbols("key", 32)
    regions = {
        "input": Region("input", g * (lanes * nbytes), False, lambda o: Select(data, aarch64.as_bv(o))),
        "key": Region("key", 32, False, lambda o: key[o]),
        "out": Region("out", g * (32 * lanes), True, None),
    }
    regions["input"].symbolic_initial = True
    flags = BitVec("flags", 8)
    s = prove_x86.Setup(so, name, regions, [Ptr("input", 0), g, Ptr("key", 0), ZeroExt(56, flags), Ptr("out", 0)])
    m = s.m
    m.lengths |= {"len_groups", "len_k", "flags"}
    m.assumptions = list(m.assumptions) + [UGE(g, 2), ULE(g, 1 << 40)]
    key_words = [simplify(w) for w in spec.words(key)]
    zero = BitVecVal(0, 8)

    def check_group(mach, kval):
        out = mach.regions["out"]
        kv = aarch64.as_bv(kval) if not isinstance(kval, int) else BitVecVal(kval, 64)
        keys = set()
        for lane in range(lanes):
            at = (kv * lanes + lane) * nbytes
            padded = [Select(data, at + j) for j in range(nbytes)] + [zero] * (64 - nbytes)
            want = spec.compress(key_words, spec.words(padded), BitVecVal(0, 64), BitVecVal(nbytes, 32), ZeroExt(24, flags))[:8]
            offs = [aarch64.key(kv * (32 * lanes) + 32 * lane + j) for j in range(32)]
            keys.update(offs)
            if any(o not in out.bytes for o in offs):
                raise Unproved(f"{name}: group lane {lane} is not wholly written")
            got = spec.words([out.bytes[o] for o in offs])
            for wi in range(8):
                if not same(got[wi], want[wi]):
                    raise Unproved(f"{name}: group lane {lane} word {wi} differs")
        if set(out.bytes) != keys:
            raise Unproved(f"{name}: the group writes output bytes outside its own")

    def concrete():
        # Only to find the group loop's head: its outputs are not this proof's.
        try:
            prove_kernel(so, name, lanes, nbytes, 3)
        except Unproved:
            pass
    head = loop_head(concrete, 2)
    s0 = induction.run_to(induction.snapshot(m), s.entry, head)
    if s0.regions["out"].bytes:
        raise Unproved(f"{name}: output written before the group loop")
    s1 = induction.run_to(induction.snapshot(s0), head, head)
    check_group(s1, 0)
    gen = induction.Generalized(s0, s1, k)
    bad = induction.mismatches(s0, gen, BitVecVal(0, 64))
    if bad:
        raise Unproved(f"{name}: the initial state differs from the group invariant at {bad}")

    def check(endm, how):
        check_group(endm, k)
        if how == "return":
            if not aarch64.holds(endm, g == k + 1):
                raise Unproved(f"{name}: a path leaves the group loop before the last group")
            prove_x86.check_abi(endm)
    return induction.loop_step(gen, s0, k, list(s0.assumptions) + [ULT(k, g)], head, check)


def main():
    t0 = time.monotonic()
    so = assemble_so()
    specs = [
        ("blake3_servil_avx512_packed", 16),
        ("blake3_servil_avx2_packed", 8),
    ]
    cases = 0
    for prefix, lpg in specs:
        for nbytes in (16, 32, 48):
            name = f"{prefix}{nbytes}"
            for groups in (0, 1, 2):
                tk = time.monotonic()
                steps = prove_kernel(so, name, lpg, nbytes, groups)
                cases += 1
                print(
                    f"PROVED {name:30s} groups={groups} ({lpg * groups:2d} symbolic lanes, "
                    f"{steps:4d} steps) in {time.monotonic() - tk:.2f}s"
                )
    # Every group count, by induction over the group loop.
    for prefix, lpg in specs:
        for nbytes in (16, 32, 48):
            tk = time.monotonic()
            prove_every(so, f"{prefix}{nbytes}", lpg, nbytes)
            cases += 1
            print(f"PROVED {prefix}{nbytes} every group count (induction) in {time.monotonic() - tk:.2f}s", flush=True)

    print(f"prove_packed_x86: all {cases} cases proved in {time.monotonic() - t0:.2f}s")


if __name__ == "__main__":
    main()
