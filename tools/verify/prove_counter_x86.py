#!/usr/bin/env python3
"""Formally prove c/blake3_counter_x86-64_unix.S (universal <= 64 B AVX-512
and AVX2 counter-grinding kernels, #511) equal to BLAKE3's Lean spec for ALL
64-byte templates, keys, wrapping u32 bases, 8-bit block lengths, and flags
under the System V x86-64 ABI.
"""
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)

import aarch64
import induction
import lean_spec as spec
import prove_x86
import x86
from aarch64 import Ptr, Region, Unproved
from prove_hybrid import byte_symbols, same
from z3 import BitVec, BitVecVal, ZeroExt, Extract, simplify, ULE, UGE, ULT


def assemble_so():
    obj = os.path.join(tempfile.mkdtemp(), "blake3_counter_x86.o")
    src = os.path.join(ROOT, "c", "blake3_counter_x86-64_unix.S")
    clang = x86.tool("clang")
    subprocess.run([clang, "--target=x86_64-linux-gnu", "-c", src, "-o", obj], check=True)
    return x86.link(obj)


def prove_kernel(so, name, lanes_per_group, counter_word, groups):
    n = lanes_per_group * groups
    raw_tmpl = byte_symbols("t_", 64)
    key = byte_symbols("key", 32)
    regions = {
        "tmpl": Region("tmpl", 64, False, lambda o: raw_tmpl[o]),
        "key": Region("key", 32, False, lambda o: key[o]),
        "out": Region("out", max(32 * n, 1), True, None),
    }
    base = BitVec("base", 32)
    flags = BitVec("flags", 8)
    block_len = BitVec("blen", 8)
    base_and_word = ZeroExt(32, base) | BitVecVal(counter_word << 32, 64)
    flags_and_len = ZeroExt(56, flags) | (ZeroExt(56, block_len) << 8)
    args = [
        Ptr("tmpl", 0),
        BitVecVal(groups, 64),
        Ptr("key", 0),
        base_and_word,
        flags_and_len,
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
    tmpl_words = [simplify(w) for w in spec.words(raw_tmpl)]
    ctr0 = BitVecVal(0, 64)
    bl = ZeroExt(24, block_len)
    f32 = ZeroExt(24, flags)

    for lane in range(n):
        msg = list(tmpl_words)
        msg[counter_word] = base + BitVecVal(lane, 32)
        want = spec.compress(key_words, msg, ctr0, bl, f32)[:8]
        got = spec.words([out.bytes[32 * lane + j] for j in range(32)])
        for wi in range(8):
            if not same(got[wi], want[wi]):
                raise Unproved(f"{name} cw={counter_word} groups={groups}: lane {lane} word {wi} differs!")
    return m.steps


def loop_head(run, taken):
    """The head of the loop whose backward jump a concrete `run` takes
    `taken` times, the only such (prove_sme2.loop_head, on x86)."""
    import collections
    jumps, last, step = collections.Counter(), [None], x86.step
    def trace(m, pc, mnem, ops, nxt):
        if last[0] is not None and pc < last[0]:
            jumps[pc] += 1
        last[0] = pc
        return step(m, pc, mnem, ops, nxt)
    x86.step = trace
    try:
        run()
    finally:
        x86.step = step
    heads = [pc for pc, n in jumps.items() if n == taken]
    if len(heads) != 1:
        raise Unproved(f"expected one loop taken {taken} times, found {sorted(map(hex, heads))}")
    return heads[0]


def prove_every(so, name, lanes, counter_word):
    """`name` at every group count from 2 to 2^40, by induction over its
    group loop (prove_counter_aarch64.prove_every's statement): group K's
    lane l hashes the template with word `counter_word` set to
    base + lanes * K + l (32 bits, wrapping), at out[32 (lanes K + l)..]."""
    g, k = BitVec("len_groups", 64), BitVec("len_k", 64)
    raw_tmpl = byte_symbols("t_", 64)
    key = byte_symbols("key", 32)
    regions = {
        "tmpl": Region("tmpl", 64, False, lambda o: raw_tmpl[o]),
        "key": Region("key", 32, False, lambda o: key[o]),
        "out": Region("out", g * (32 * lanes), True, None),
    }
    base, flags, block_len = BitVec("base", 32), BitVec("flags", 8), BitVec("blen", 8)
    args = [Ptr("tmpl", 0), g, Ptr("key", 0), ZeroExt(32, base) | BitVecVal(counter_word << 32, 64),
            ZeroExt(56, flags) | (ZeroExt(56, block_len) << 8), Ptr("out", 0)]
    s = prove_x86.Setup(so, name, regions, args)
    m = s.m
    # The counter's base, flags and block length are public parameters.
    m.lengths |= {"len_groups", "len_k", "base", "flags", "blen"}
    m.assumptions = list(m.assumptions) + [UGE(g, 2), ULE(g, 1 << 40)]
    key_words = [simplify(w) for w in spec.words(key)]
    tmpl_words = [simplify(w) for w in spec.words(raw_tmpl)]

    def check_group(mach, kval):
        out = mach.regions["out"]
        kv = aarch64.as_bv(kval) if not isinstance(kval, int) else BitVecVal(kval, 64)
        keys = set()
        for lane in range(lanes):
            msg = list(tmpl_words)
            msg[counter_word] = base + Extract(31, 0, kv) * lanes + lane
            want = spec.compress(key_words, msg, BitVecVal(0, 64), ZeroExt(24, block_len), ZeroExt(24, flags))[:8]
            offs = [aarch64.key(kv * (32 * lanes) + 32 * lane + j) for j in range(32)]
            keys.update(offs)
            if any(o not in out.bytes for o in offs):
                raise Unproved(f"{name}: group lane {lane} is not wholly written")
            got = spec.words([out.bytes[o] for o in offs])
            for wi in range(8):
                if not same(got[wi], want[wi]):
                    raise Unproved(f"{name} cw={counter_word}: group lane {lane} word {wi} differs")
        if set(out.bytes) != keys:
            raise Unproved(f"{name}: the group writes output bytes outside its own")

    def concrete():
        # Only to find the group loop's head: its outputs are not this proof's.
        try:
            prove_kernel(so, name, lanes, counter_word, 3)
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
    cases = 0

    # AVX-512 branches on counter_word in both init and loop increment:
    # prove groups=0, and EVERY counter_word 0..15 at groups=1 and groups=2
    # (the induction below starts at two groups, so one group is proved here).
    for cw, groups in [(0, 0)] + [(w, g) for g in (1, 2) for w in range(16)] + [(12, 3)]:
        tk = time.monotonic()
        steps = prove_kernel(so, "blake3_servil_avx512_counter", 16, cw, groups)
        cases += 1
        print(
            f"PROVED blake3_servil_avx512_counter cw={cw:2d} groups={groups} "
            f"({16 * groups:2d} symbolic lanes, {steps:4d} steps) in {time.monotonic() - tk:.2f}s"
        )

    # AVX2 indexes [rsp + counter_word * 32] uniformly without per-word branches:
    # prove groups=0, groups=1 at every counter word (the induction below
    # starts at two groups), and groups=2 and 3 across boundary/interior words.
    for cw, groups in [(0, 0)] + [(w, 1) for w in range(16)] + [(0, 2), (12, 2), (15, 2), (12, 3)]:
        tk = time.monotonic()
        steps = prove_kernel(so, "blake3_servil_avx2_counter", 8, cw, groups)
        cases += 1
        print(
            f"PROVED blake3_servil_avx2_counter   cw={cw:2d} groups={groups} "
            f"({8 * groups:2d} symbolic lanes, {steps:4d} steps) in {time.monotonic() - tk:.2f}s"
        )

    # Every group count, at every counter word the contract allows (0 to 15).
    for name, lanes in (("blake3_servil_avx512_counter", 16), ("blake3_servil_avx2_counter", 8)):
        for cw in range(16):
            tk = time.monotonic()
            prove_every(so, name, lanes, cw)
            cases += 1
            print(f"PROVED {name} cw={cw:2d} every group count (induction) in {time.monotonic() - tk:.2f}s", flush=True)

    print(f"prove_counter_x86: all {cases} cases proved in {time.monotonic() - t0:.2f}s")


if __name__ == "__main__":
    main()
