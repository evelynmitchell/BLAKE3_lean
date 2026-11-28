#!/usr/bin/env python3
"""Formally prove c/blake3_packed_sme2_aarch64.S and c/blake3_packed_neon_aarch64.S
(all six direct-load AArch64 Packed<16/32/48> kernels: SME2 and NEON 8+3)
equal to BLAKE3's Lean spec for ALL inputs, keys, and flags across
groups in {0, 1, 2} under AAPCS64.
"""
import os
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)

import aarch64
import lean_spec as spec
from aarch64 import Ptr, Region, Unproved
from prove_hybrid import Setup, byte_symbols, same
from z3 import BitVec, BitVecVal, ZeroExt, simplify

CLANG = next(c for c in ("clang-19", "clang-18", "clang-17", "clang") if shutil.which(c))


def assemble(src_name, march=None):
    obj = os.path.join(tempfile.mkdtemp(), src_name + ".o")
    src = os.path.join(ROOT, "c", src_name)
    aarch64.OBJDUMP = aarch64.LLVM_OBJDUMP or "llvm-objdump"
    cmd = [CLANG, "-c", "--target=aarch64-linux-gnu"]
    if march:
        cmd.append(f"-march={march}")
    cmd += [src, "-o", obj]
    subprocess.run(cmd, check=True)
    return obj


def prove_sme2_kernel(obj, name, nbytes, groups):
    n = 16 * groups
    raw = byte_symbols("in_", max(n * nbytes, 1))
    key = byte_symbols("key", 32)
    regions = {
        "input": Region("input", max(n * nbytes, 1), False, lambda o: raw[o]),
        "key": Region("key", 32, False, lambda o: key[o]),
        "out": Region("out", max(32 * n, 1), True, None),
    }
    real = aarch64.disassemble
    aarch64.disassemble = lambda o, a, b: real(o, a, b, llvm=True)
    try:
        s = Setup(obj, name, name + "_end", regions)
    finally:
        aarch64.disassemble = real

    flags = BitVec("flags", 8)
    m = s.m
    m.x[0] = Ptr("input", 0)
    m.x[1] = Ptr("key", 0)
    m.x[2] = ZeroExt(56, flags)
    m.x[3] = Ptr("out", 0)
    m.x[4] = BitVecVal(groups, 64)
    s.run_and_check_abi()

    if not same(m.x[0], BitVecVal(16, 64)):
        raise Unproved(f"{name}: expected return 16, got {m.x[0]}")
    if getattr(m, "streaming", False) or getattr(m, "za", None) is not None:
        raise Unproved(f"{name}: SME streaming/ZA left enabled")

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


def prove_neon_kernel(obj, name, nbytes, groups):
    n = 11 * groups
    raw = byte_symbols("in_", max(n * nbytes, 1))
    key = byte_symbols("key", 32)
    regions = {
        "input": Region("input", max(n * nbytes, 1), False, lambda o: raw[o]),
        "key": Region("key", 32, False, lambda o: key[o]),
        "out": Region("out", max(32 * n, 1), True, None),
    }
    real = aarch64.disassemble
    aarch64.disassemble = lambda o, a, b: real(o, a, b, llvm=True)
    try:
        s = Setup(obj, name, name + "_end", regions)
    finally:
        aarch64.disassemble = real

    flags = BitVec("flags", 8)
    m = s.m
    m.x[0] = Ptr("input", 0)
    m.x[1] = BitVecVal(groups, 64)
    m.x[2] = Ptr("key", 0)
    m.x[3] = ZeroExt(56, flags)
    m.x[4] = Ptr("out", 0)
    s.run_and_check_abi()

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


def prove_every(obj, name, nbytes, lanes, order):
    """`name` at every group count from 2 to 2^40, by induction over its
    group loop (0 to 2 have concrete proofs): group K's lane l hashes the
    `nbytes` input bytes at (lanes K + l) nbytes, zero-padded to a block
    of length nbytes, its output at out[32 (lanes K + l)..] and nowhere
    else. The input is an array, so a group that read another group's
    bytes would compute other terms. `order` names the registers x0.. as
    the kernel takes them ("input", "key", "flags", "out", "groups")."""
    import induction
    from prove_hybrid import check_abi
    from prove_sme2 import loop_head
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
    real = aarch64.disassemble
    aarch64.disassemble = lambda o, a, b: real(o, a, b, llvm=True)
    try:
        s = Setup(obj, name, name + "_end", regions)
    finally:
        aarch64.disassemble = real
    flags = BitVec("flags", 8)
    m = s.m
    m.lengths = {"len_groups", "len_k", "flags"}
    m.assumptions = [UGE(g, 2), ULE(g, 1 << 40)]
    value = {"input": Ptr("input", 0), "key": Ptr("key", 0), "flags": ZeroExt(56, flags), "out": Ptr("out", 0), "groups": g}
    for i, what in enumerate(order):
        m.x[i] = value[what]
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
            if lanes == 16:
                prove_sme2_kernel(obj, name, nbytes, 3)
            else:
                prove_neon_kernel(obj, name, nbytes, 3)
        except Unproved:
            pass
    head = loop_head(obj, concrete, 2)
    s0 = induction.snapshot(m) if head == s.entry else induction.run_to(m, s.entry, head)
    if s0.regions["out"].bytes:
        raise Unproved(f"{name}: output written before the group loop")
    s1 = induction.run_to(induction.snapshot(s0), head, head)
    check_group(s1, 0)
    gen = induction.Generalized(s0, s1, k)
    # The SME2 kernels load a group's input into ZA ahead of the group (and
    # the next group's before the loop's back edge): state those cells at
    # group K's addresses, as prove_sme2.prove_parents_every does.
    if getattr(s0, "za", None) is not None:
        from z3 import Lambda, substitute
        index = BitVec("input_index", 64)
        shifted = Lambda([index], Select(data, index + (lanes * nbytes) * k))
        for tile, rows in enumerate(s0.za):
            for row, cells in enumerate(rows):
                for lane, cell in enumerate(cells):
                    if data.decl().name() in aarch64.term_symbols(cell):
                        gen.za[tile][row][lane] = simplify(substitute(cell, (data, shifted)))
    bad = induction.mismatches(s0, gen, BitVecVal(0, 64))
    if bad:
        raise Unproved(f"{name}: the initial state differs from the group invariant at {bad}")

    def check(endm, how):
        check_group(endm, k)
        if how == "return":
            if not aarch64.holds(endm, g == k + 1):
                raise Unproved(f"{name}: a path leaves the group loop before the last group")
            check_abi(endm)
    return induction.loop_step(gen, s0, k, list(s0.assumptions) + [ULT(k, g)], head, check)


SME2_ORDER = ("input", "key", "flags", "out", "groups")
NEON_ORDER = ("input", "groups", "key", "flags", "out")


def main():
    t0 = time.monotonic()
    sme2_obj = assemble("blake3_packed_sme2_aarch64.S", march="armv9-a+sme2")
    neon_obj = assemble("blake3_packed_neon_aarch64.S")
    cases = 0
    for nbytes in (16, 32, 48):
        name = f"blake3_servil_sme2_packed{nbytes}"
        for groups in (0, 1, 2):
            tk = time.monotonic()
            steps = prove_sme2_kernel(sme2_obj, name, nbytes, groups)
            cases += 1
            print(
                f"PROVED {name:34s} groups={groups} ({16 * groups:2d} symbolic lanes, "
                f"{steps:5d} steps) in {time.monotonic() - tk:.2f}s"
            )
    for nbytes in (16, 32, 48):
        name = f"blake3_servil_neon_p11_packed{nbytes}"
        for groups in (0, 1, 2):
            tk = time.monotonic()
            steps = prove_neon_kernel(neon_obj, name, nbytes, groups)
            cases += 1
            print(
                f"PROVED {name:34s} groups={groups} ({11 * groups:2d} symbolic lanes, "
                f"{steps:5d} steps) in {time.monotonic() - tk:.2f}s"
            )
    # Every group count, by induction over the group loop.
    for obj, prefix, lanes, order in ((sme2_obj, "blake3_servil_sme2_packed", 16, SME2_ORDER),
                                      (neon_obj, "blake3_servil_neon_p11_packed", 11, NEON_ORDER)):
        for nbytes in (16, 32, 48):
            tk = time.monotonic()
            prove_every(obj, f"{prefix}{nbytes}", nbytes, lanes, order)
            cases += 1
            print(f"PROVED {prefix}{nbytes} every group count (induction) in {time.monotonic() - tk:.2f}s", flush=True)

    print(f"prove_packed_aarch64: all {cases} cases proved in {time.monotonic() - t0:.2f}s")


if __name__ == "__main__":
    main()
