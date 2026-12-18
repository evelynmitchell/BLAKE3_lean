#!/usr/bin/env python3
"""Formally prove c/blake3_packed_sme2_aarch64.S and c/blake3_packed_neon_aarch64.S
(all six direct-load AArch64 Packed<16/32/64> kernels: three 16-lane SME2
and three 11-lane (8+3) NEON) equal to BLAKE3's Lean spec for ALL inputs, keys,
and flags across groups in {0, 1, 2} under AAPCS64.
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
from z3 import BitVec, BitVecVal, Concat, Extract, If, Or, ZeroExt, simplify, substitute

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


def prove_sme2_kernel(obj, name, nbytes, groups, trunc16=False, tweak=False, lpg=16):
    n = lpg * groups
    out_stride = 16 if trunc16 else 32
    out_words = 4 if trunc16 else 8
    raw = byte_symbols("in_", max(n * nbytes, 1))
    key = byte_symbols("key", 32)
    regions = {
        "input": Region("input", n * nbytes if nbytes == 0 else max(n * nbytes, 1), False, lambda o: raw[o]),
        "key": Region("key", 32, False, lambda o: key[o]),
        "out": Region("out", max(out_stride * n, 1), True, None),
    }
    ctr_raw = byte_symbols("ctr_", max(8 * n, 1)) if tweak else None
    if tweak:
        regions["counters"] = Region("counters", max(8 * n, 1), False, lambda o: ctr_raw[o])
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
    m.x[2] = ZeroExt(56, flags) | BitVecVal(0x100 if trunc16 else 0, 64)
    m.x[3] = Ptr("out", 0)
    m.x[4] = BitVecVal(groups, 64)
    if tweak:
        m.x[5] = Ptr("counters", 0)
    s.run_and_check_abi()

    if not same(m.x[0], BitVecVal(16, 64)):
        raise Unproved(f"{name}: expected return 16, got {m.x[0]}")
    if m.streaming or m.za is not None:
        raise Unproved(f"{name}: SME streaming/ZA left enabled")

    out = m.regions["out"]
    if groups == 0:
        if out.bytes:
            raise Unproved(f"{name}: groups=0 wrote output bytes")
        return m.steps

    if any(i not in out.bytes for i in range(out_stride * n)):
        raise Unproved(f"{name}: output not wholly written")

    key_words = [simplify(w) for w in spec.words(key)]
    zero = BitVecVal(0, 8)
    ctr0 = BitVecVal(0, 64)
    bl = BitVecVal(nbytes, 32)
    f32 = ZeroExt(24, flags)

    for lane in range(n):
        padded = (raw[lane * nbytes:(lane + 1) * nbytes] if nbytes else []) + [zero] * (64 - nbytes)
        ctr = Concat(*reversed(ctr_raw[8 * lane:8 * (lane + 1)])) if tweak else ctr0
        want = spec.compress(key_words, spec.words(padded), ctr, bl, f32)[:out_words]
        got = spec.words([out.bytes[out_stride * lane + j] for j in range(out_stride)])
        for wi in range(out_words):
            if not same(got[wi], want[wi]):
                raise Unproved(f"{name} (trunc16={trunc16}): lane {lane} word {wi} differs!")
    return m.steps


def prove_neon_kernel(obj, name, nbytes, groups, trunc16=False, tweak=False):
    n = 11 * groups
    out_stride = 16 if trunc16 else 32
    out_words = 4 if trunc16 else 8
    raw = byte_symbols("in_", max(n * nbytes, 1))
    key = byte_symbols("key", 32)
    regions = {
        "input": Region("input", n * nbytes if nbytes == 0 else max(n * nbytes, 1), False, lambda o: raw[o]),
        "key": Region("key", 32, False, lambda o: key[o]),
        "out": Region("out", max(out_stride * n, 1), True, None),
    }
    ctr_raw = byte_symbols("ctr_", max(8 * n, 1)) if tweak else None
    if tweak:
        regions["counters"] = Region("counters", max(8 * n, 1), False, lambda o: ctr_raw[o])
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
    m.x[3] = ZeroExt(56, flags) | BitVecVal(0x100 if trunc16 else 0, 64)
    m.x[4] = Ptr("out", 0)
    if tweak:
        m.x[5] = Ptr("counters", 0)
    s.run_and_check_abi()

    out = m.regions["out"]
    if groups == 0:
        if out.bytes:
            raise Unproved(f"{name}: groups=0 wrote output bytes")
        return m.steps

    if any(i not in out.bytes for i in range(out_stride * n)):
        raise Unproved(f"{name}: output not wholly written")

    key_words = [simplify(w) for w in spec.words(key)]
    zero = BitVecVal(0, 8)
    ctr0 = BitVecVal(0, 64)
    bl = BitVecVal(nbytes, 32)
    f32 = ZeroExt(24, flags)

    for lane in range(n):
        padded = (raw[lane * nbytes:(lane + 1) * nbytes] if nbytes else []) + [zero] * (64 - nbytes)
        ctr = Concat(*reversed(ctr_raw[8 * lane:8 * (lane + 1)])) if tweak else ctr0
        want = spec.compress(key_words, spec.words(padded), ctr, bl, f32)[:out_words]
        got = spec.words([out.bytes[out_stride * lane + j] for j in range(out_stride)])
        for wi in range(out_words):
            if not same(got[wi], want[wi]):
                raise Unproved(f"{name} (trunc16={trunc16}): lane {lane} word {wi} differs!")
    return m.steps


def setup_obj(obj, name, regions):
    real = aarch64.disassemble
    aarch64.disassemble = lambda o, a, b: real(o, a, b, llvm=True)
    try:
        return Setup(obj, name, name + "_end", regions)
    finally:
        aarch64.disassemble = real


def prove_tweak_chain16(obj, name, is_sme2, lpg, groups, steps):
    n = lpg * groups
    raw = byte_symbols("in_", max(n * 16, 1))
    key = byte_symbols("key", 32)
    ctr_raw = byte_symbols("ctr_", max(8 * n, 1))
    regions = {
        "input": Region("input", max(n * 16, 1), False, lambda o: raw[o]),
        "key": Region("key", 32, False, lambda o: key[o]),
        "out": Region("out", max(16 * n, 1), True, None),
        "counters": Region("counters", max(8 * n, 1), False, lambda o: ctr_raw[o]),
    }
    s = setup_obj(obj, name, regions)
    flags = BitVec("flags", 8)
    m = s.m
    m.x[0] = Ptr("input", 0)
    m.x[1] = BitVecVal(groups, 64)
    m.x[2] = Ptr("key", 0)
    m.x[3] = ZeroExt(56, flags) | BitVecVal(steps << 32, 64)
    m.x[4] = Ptr("out", 0)
    m.x[5] = Ptr("counters", 0)
    s.run_and_check_abi()

    if is_sme2:
        if not same(m.x[0], BitVecVal(16, 64)):
            raise Unproved(f"{name}: expected return 16, got {m.x[0]}")
        if m.streaming or m.za is not None:
            raise Unproved(f"{name}: SME streaming/ZA left enabled")

    out = m.regions["out"]
    if groups == 0 or steps == 0:
        if out.bytes:
            raise Unproved(f"{name}: g={groups} st={steps} wrote output bytes")
        return m.steps

    if any(i not in out.bytes for i in range(16 * n)):
        raise Unproved(f"{name}: output not wholly written")

    key_words = [simplify(w) for w in spec.words(key)]
    zero32 = BitVecVal(0, 32)
    bl = BitVecVal(16, 32)
    f32 = ZeroExt(24, flags)

    for lane in range(n):
        state = spec.words(raw[16 * lane:16 * (lane + 1)])
        ctr = Concat(*reversed(ctr_raw[8 * lane:8 * (lane + 1)]))
        t_lo = Extract(31, 0, ctr)
        t_hi = Extract(63, 32, ctr)
        slot_in_grp = lane % lpg
        uses_u64_add = (not is_sme2) or (slot_in_grp >= 16)
        for st in range(steps):
            if st > 0:
                if uses_u64_add:
                    ctr_step = ctr + BitVecVal(st, 64)
                else:
                    t_lo = t_lo + BitVecVal(1, 32)
                    t_hi = If(t_lo == BitVecVal(0, 32), t_hi + BitVecVal(1, 32), t_hi)
                    ctr_step = Concat(t_hi, t_lo)
                    if lane == 0 or (is_sme2 and slot_in_grp == 16 and lane < lpg):
                        if not aarch64.unsatisfiable([], ctr_step != ctr + BitVecVal(st, 64)):
                            raise Unproved(f"{name}: carry arithmetic != ctr + {st}")
            else:
                ctr_step = ctr
            msg = list(state) + [zero32] * 12
            state = spec.compress(key_words, msg, ctr_step, bl, f32)[:4]
        got = spec.words([out.bytes[16 * lane + j] for j in range(16)])
        for wi in range(4):
            if not same(got[wi], state[wi]):
                raise Unproved(f"{name} g={groups} st={steps}: lane {lane} word {wi} differs!")
    return m.steps


def prove_xof0(obj, name, is_sme2, lpg, groups, range0=False, trunc16=False):
    n = lpg * groups
    out_stride = (16 if trunc16 else 32) if range0 else 64
    out_words = out_stride // 4
    key = byte_symbols("key", 32)
    regions = {
        "key": Region("key", 32, False, lambda o: key[o]),
        "out": Region("out", max(out_stride * n, 1), True, None),
    }
    s = setup_obj(obj, name, regions)
    base_lo = BitVec("base_lo", 32)
    t_hi = BitVec("t_hi", 32)
    flags = BitVec("flags", 8)
    m = s.m
    m.x[0] = Concat(t_hi, base_lo)
    m.x[1] = BitVecVal(groups, 64)
    m.x[2] = Ptr("key", 0)
    m.x[3] = ZeroExt(56, flags) | BitVecVal(0x100 if (range0 and trunc16) else 0, 64)
    m.x[4] = Ptr("out", 0)
    s.run_and_check_abi()

    if is_sme2:
        if not same(m.x[0], BitVecVal(16, 64)):
            raise Unproved(f"{name}: expected return 16, got {m.x[0]}")
        if m.streaming or m.za is not None:
            raise Unproved(f"{name}: SME streaming/ZA left enabled")

    out = m.regions["out"]
    if groups == 0:
        if out.bytes:
            raise Unproved(f"{name}: groups=0 wrote output bytes")
        return m.steps

    if any(i not in out.bytes for i in range(out_stride * n)):
        raise Unproved(f"{name}: output not wholly written")

    key_words = [simplify(w) for w in spec.words(key)]
    zeros = [BitVecVal(0, 32)] * 16
    bl = BitVecVal(0, 32)
    f32 = ZeroExt(24, flags)

    for lane in range(n):
        ctr = Concat(t_hi, base_lo + BitVecVal(lane, 32))
        want = spec.compress(key_words, zeros, ctr, bl, f32)[:out_words]
        got = spec.words([out.bytes[out_stride * lane + j] for j in range(out_stride)])
        for wi in range(out_words):
            if not same(got[wi], want[wi]):
                raise Unproved(f"{name}: lane {lane} word {wi} differs!")
    return m.steps


def prove_tweak_chain16_strided(obj, name, is_sme2, lpg, groups, steps):
    n = lpg * groups
    raw = byte_symbols("in_", max(n * 16, 1))
    key = byte_symbols("key", 32)
    regions = {
        "input": Region("input", max(n * 16, 1), False, lambda o: raw[o]),
        "key": Region("key", 32, False, lambda o: key[o]),
        "out": Region("out", max(16 * n, 1), True, None),
    }
    s = setup_obj(obj, name, regions)
    flags = BitVec("flags", 8)
    stride = BitVec("stride", 32)
    base_lo = BitVec("base_lo", 32)
    t_hi = BitVec("t_hi", 32)
    m = s.m
    m.x[0] = Ptr("input", 0)
    m.x[1] = BitVecVal(groups, 64)
    m.x[2] = Ptr("key", 0)
    m.x[3] = Concat(stride, BitVecVal(steps, 24), flags)
    m.x[4] = Ptr("out", 0)
    m.x[5] = Concat(t_hi, base_lo)
    s.run_and_check_abi()

    if is_sme2:
        if not same(m.x[0], BitVecVal(16, 64)):
            raise Unproved(f"{name}: expected return 16, got {m.x[0]}")
        if m.streaming or m.za is not None:
            raise Unproved(f"{name}: SME streaming/ZA left enabled")

    out = m.regions["out"]
    if groups == 0 or steps == 0:
        if out.bytes:
            raise Unproved(f"{name}: g={groups} st={steps} wrote output bytes")
        return m.steps

    if any(i not in out.bytes for i in range(16 * n)):
        raise Unproved(f"{name}: output not wholly written")

    key_words = [simplify(w) for w in spec.words(key)]
    zero32 = BitVecVal(0, 32)
    bl = BitVecVal(16, 32)
    f32 = ZeroExt(24, flags)

    for lane in range(n):
        state = spec.words(raw[16 * lane:16 * (lane + 1)])
        g_idx = lane // lpg
        i_idx = lane % lpg
        if is_sme2:
            lane_lo = base_lo + BitVecVal(i_idx, 32) * stride
            for _ in range(g_idx):
                lane_lo = lane_lo + (stride << 4)
        else:
            lane_lo = base_lo
            for _ in range(i_idx):
                lane_lo = lane_lo + stride
            for _ in range(g_idx):
                lane_lo = lane_lo + (stride * BitVecVal(11, 32))
        if not aarch64.unsatisfiable([], lane_lo != base_lo + BitVecVal(lane, 32) * stride):
            raise Unproved(f"{name}: strided lane_lo != base_lo + {lane}*stride")
        for st in range(steps):
            ctr = Concat(t_hi, lane_lo + BitVecVal(st, 32))
            msg = list(state) + [zero32] * 12
            state = spec.compress(key_words, msg, ctr, bl, f32)[:4]
        got = spec.words([out.bytes[16 * lane + j] for j in range(16)])
        for wi in range(4):
            if not same(got[wi], state[wi]):
                raise Unproved(f"{name} g={groups} st={steps}: lane {lane} word {wi} differs!")
    return m.steps


def prove_tweak_range16(obj, name, is_sme2, lpg, groups, trunc16=False):
    n = lpg * groups
    out_stride = 16 if trunc16 else 32
    out_words = 4 if trunc16 else 8
    raw_in = byte_symbols("in_", 16)
    key = byte_symbols("key", 32)
    regions = {
        "in16": Region("in16", 16, False, lambda o: raw_in[o]),
        "key": Region("key", 32, False, lambda o: key[o]),
        "out": Region("out", max(out_stride * n, 1), True, None),
    }
    s = setup_obj(obj, name, regions)
    base_lo = BitVec("base_lo", 32)
    t_hi = BitVec("t_hi", 32)
    flags = BitVec("flags", 8)
    m = s.m
    m.x[0] = Ptr("in16", 0)
    m.x[1] = Concat(t_hi, base_lo)
    m.x[2] = BitVecVal(groups, 64)
    m.x[3] = Ptr("key", 0)
    m.x[4] = ZeroExt(56, flags) | BitVecVal(0x100 if trunc16 else 0, 64)
    m.x[5] = Ptr("out", 0)
    s.run_and_check_abi()

    if is_sme2:
        if not same(m.x[0], BitVecVal(16, 64)):
            raise Unproved(f"{name}: expected return 16, got {m.x[0]}")
        if m.streaming or m.za is not None:
            raise Unproved(f"{name}: SME streaming/ZA left enabled")

    out = m.regions["out"]
    if groups == 0:
        if out.bytes:
            raise Unproved(f"{name}: groups=0 wrote output bytes")
        return m.steps

    if any(i not in out.bytes for i in range(out_stride * n)):
        raise Unproved(f"{name}: output not wholly written")

    key_words = [simplify(w) for w in spec.words(key)]
    msg = [simplify(w) for w in spec.words(raw_in)] + [BitVecVal(0, 32)] * 12
    bl = BitVecVal(16, 32)
    f32 = ZeroExt(24, flags)

    for lane in range(n):
        ctr = Concat(t_hi, base_lo + BitVecVal(lane, 32))
        want = spec.compress(key_words, msg, ctr, bl, f32)[:out_words]
        got = spec.words([out.bytes[out_stride * lane + j] for j in range(out_stride)])
        for wi in range(out_words):
            if not same(got[wi], want[wi]):
                raise Unproved(f"{name} (trunc16={trunc16}): lane {lane} word {wi} differs!")
    return m.steps


def prove_tweak_seq32(obj, name, is_sme2, lpg, groups, trunc16=False):
    n = lpg * groups
    out_stride = 16 if trunc16 else 32
    out_words = 4 if trunc16 else 8
    raw = byte_symbols("in_", max(n * 32, 1))
    key = byte_symbols("key", 32)
    regions = {
        "input": Region("input", max(n * 32, 1), False, lambda o: raw[o]),
        "key": Region("key", 32, False, lambda o: key[o]),
        "out": Region("out", max(out_stride * n, 1), True, None),
    }
    s = setup_obj(obj, name, regions)
    base_lo = BitVec("base_lo", 32)
    t_hi = BitVec("t_hi", 32)
    flags = BitVec("flags", 8)
    m = s.m
    m.x[0] = Ptr("input", 0)
    m.x[1] = Concat(t_hi, base_lo)
    m.x[2] = BitVecVal(groups, 64)
    m.x[3] = Ptr("key", 0)
    m.x[4] = ZeroExt(56, flags) | BitVecVal(0x100 if trunc16 else 0, 64)
    m.x[5] = Ptr("out", 0)
    s.run_and_check_abi()

    if is_sme2:
        if not same(m.x[0], BitVecVal(16, 64)):
            raise Unproved(f"{name}: expected return 16, got {m.x[0]}")
        if m.streaming or m.za is not None:
            raise Unproved(f"{name}: SME streaming/ZA left enabled")

    out = m.regions["out"]
    if groups == 0:
        if out.bytes:
            raise Unproved(f"{name}: groups=0 wrote output bytes")
        return m.steps
    if any(i not in out.bytes for i in range(out_stride * n)):
        raise Unproved(f"{name}: output not wholly written")

    key_words = [simplify(w) for w in spec.words(key)]
    zero = BitVecVal(0, 8)
    bl = BitVecVal(32, 32)
    f32 = ZeroExt(24, flags)

    for lane in range(n):
        padded = raw[32 * lane:32 * (lane + 1)] + [zero] * 32
        ctr = Concat(t_hi, base_lo + BitVecVal(lane, 32))
        want = spec.compress(key_words, spec.words(padded), ctr, bl, f32)[:out_words]
        got = spec.words([out.bytes[out_stride * lane + j] for j in range(out_stride)])
        for wi in range(out_words):
            if not same(got[wi], want[wi]):
                raise Unproved(f"{name} (trunc16={trunc16}): lane {lane} word {wi} differs!")
    return m.steps


def prove_sme2_sep_chain(obj, name, lpg, groups, steps):
    n = lpg * groups
    raw = byte_symbols("in_", max(n * 16, 1))
    key = byte_symbols("key", 32)
    regions = {
        "input": Region("input", max(n * 16, 1), False, lambda o: raw[o]),
        "key": Region("key", 32, False, lambda o: key[o]),
        "out": Region("out", max(16 * n, 1), True, None),
    }
    real = aarch64.disassemble
    aarch64.disassemble = lambda o, a, b: real(o, a, b, llvm=True)
    try:
        s = Setup(obj, name, name + "_end", regions)
    finally:
        aarch64.disassemble = real
    flags, stride, base_lo, t_hi = BitVec("flags", 8), BitVec("stride", 32), BitVec("base_lo", 32), BitVec("t_hi", 32)
    m = s.m
    m.x[0], m.x[1], m.x[2] = Ptr("input", 0), BitVecVal(groups, 64), Ptr("key", 0)
    m.x[3] = Concat(stride, BitVecVal(steps, 24), flags)
    m.x[4], m.x[5] = Ptr("out", 0), Concat(t_hi, base_lo)
    s.run_and_check_abi()
    if not same(m.x[0], BitVecVal(16, 64)) or m.streaming or m.za is not None:
        raise Unproved(f"{name}: bad SME2 exit state")
    out = m.regions["out"]
    if groups == 0 or steps == 0:
        if out.bytes:
            raise Unproved(f"{name}: wrote output on empty input")
        return m.steps
    if any(i not in out.bytes for i in range(16 * n)):
        raise Unproved(f"{name}: output not wholly written")
    key_words = [simplify(w) for w in spec.words(key)]
    zero32, bl, f32 = BitVecVal(0, 32), BitVecVal(16, 32), ZeroExt(24, flags)
    for lane in range(n):
        state = spec.words(raw[16 * lane:16 * (lane + 1)])
        if lane < 16 * groups:
            g_idx, sub = divmod(lane, 16)
            lane_lo = base_lo + BitVecVal(sub, 32) * stride
            for _ in range(g_idx):
                lane_lo = lane_lo + (stride << 4)
        else:
            sc_i = lane - 16 * groups
            lane_lo = base_lo + (BitVecVal(16 * groups, 32) * stride)
            for _ in range(sc_i):
                lane_lo = lane_lo + stride
        if not aarch64.unsatisfiable([], lane_lo != base_lo + BitVecVal(lane, 32) * stride):
            raise Unproved(f"{name}: lane_lo arithmetic mismatch")
        for st in range(steps):
            ctr = Concat(t_hi, lane_lo + BitVecVal(st, 32))
            state = spec.compress(key_words, list(state) + [zero32] * 12, ctr, bl, f32)[:4]
        got = spec.words([out.bytes[16 * lane + j] for j in range(16)])
        for wi in range(4):
            if not same(got[wi], state[wi]):
                raise Unproved(f"{name}: lane {lane} w{wi} differs")
    return m.steps


def prove_sme2_sep_r0(obj, name, lpg, groups, trunc16):
    n = lpg * groups
    os_ = 16 if trunc16 else 32
    ow = 4 if trunc16 else 8
    key = byte_symbols("key", 32)
    regions = {"key": Region("key", 32, False, lambda o: key[o]), "out": Region("out", max(os_ * n, 1), True, None)}
    real = aarch64.disassemble
    aarch64.disassemble = lambda o, a, b: real(o, a, b, llvm=True)
    try:
        s = Setup(obj, name, name + "_end", regions)
    finally:
        aarch64.disassemble = real
    flags, base_lo, t_hi = BitVec("flags", 8), BitVec("base_lo", 32), BitVec("t_hi", 32)
    m = s.m
    m.x[0], m.x[1], m.x[2] = Concat(t_hi, base_lo), BitVecVal(groups, 64), Ptr("key", 0)
    m.x[3] = ZeroExt(56, flags) | BitVecVal(0x100 if trunc16 else 0, 64)
    m.x[4] = Ptr("out", 0)
    s.run_and_check_abi()
    if not same(m.x[0], BitVecVal(16, 64)) or m.streaming or m.za is not None:
        raise Unproved(f"{name}: bad SME2 exit state")
    out = m.regions["out"]
    if groups == 0:
        if out.bytes:
            raise Unproved(f"{name}: wrote output on groups=0")
        return m.steps
    if any(i not in out.bytes for i in range(os_ * n)):
        raise Unproved(f"{name}: output not wholly written")
    key_words = [simplify(w) for w in spec.words(key)]
    zero32, bl, f32 = BitVecVal(0, 32), BitVecVal(0, 32), ZeroExt(24, flags)
    for lane in range(n):
        ctr = Concat(t_hi, base_lo + BitVecVal(lane, 32))
        want = spec.compress(key_words, [zero32] * 16, ctr, bl, f32)[:ow]
        got = spec.words([out.bytes[os_ * lane + j] for j in range(os_)])
        for wi in range(ow):
            if not same(got[wi], want[wi]):
                raise Unproved(f"{name}: lane {lane} w{wi} differs")
    return m.steps


def prove_sme2_sep_seq32(obj, name, lpg, groups, trunc16):
    n = lpg * groups
    os_ = 16 if trunc16 else 32
    ow = 4 if trunc16 else 8
    raw = byte_symbols("in_", max(n * 32, 1))
    key = byte_symbols("key", 32)
    regions = {
        "input": Region("input", max(n * 32, 1), False, lambda o: raw[o]),
        "key": Region("key", 32, False, lambda o: key[o]),
        "out": Region("out", max(os_ * n, 1), True, None),
    }
    real = aarch64.disassemble
    aarch64.disassemble = lambda o, a, b: real(o, a, b, llvm=True)
    try:
        s = Setup(obj, name, name + "_end", regions)
    finally:
        aarch64.disassemble = real
    flags, base_lo, t_hi = BitVec("flags", 8), BitVec("base_lo", 32), BitVec("t_hi", 32)
    m = s.m
    m.x[0], m.x[1], m.x[2], m.x[3] = Ptr("input", 0), Concat(t_hi, base_lo), BitVecVal(groups, 64), Ptr("key", 0)
    m.x[4] = ZeroExt(56, flags) | BitVecVal(0x100 if trunc16 else 0, 64)
    m.x[5] = Ptr("out", 0)
    s.run_and_check_abi()
    if not same(m.x[0], BitVecVal(16, 64)) or m.streaming or m.za is not None:
        raise Unproved(f"{name}: bad SME2 exit state")
    out = m.regions["out"]
    if groups == 0:
        if out.bytes:
            raise Unproved(f"{name}: wrote output on groups=0")
        return m.steps
    if any(i not in out.bytes for i in range(os_ * n)):
        raise Unproved(f"{name}: output not wholly written")
    key_words = [simplify(w) for w in spec.words(key)]
    zero32, bl, f32 = BitVecVal(0, 32), BitVecVal(32, 32), ZeroExt(24, flags)
    for lane in range(n):
        ctr = Concat(t_hi, base_lo + BitVecVal(lane, 32))
        msg = list(spec.words(raw[32 * lane:32 * (lane + 1)])) + [zero32] * 8
        want = spec.compress(key_words, msg, ctr, bl, f32)[:ow]
        got = spec.words([out.bytes[os_ * lane + j] for j in range(os_)])
        for wi in range(ow):
            if not same(got[wi], want[wi]):
                raise Unproved(f"{name}: lane {lane} w{wi} differs")
    return m.steps


def prove_aarch64_merkle_path(obj, height, idx_val):
    leaf = byte_symbols("leaf", 16)
    auth = byte_symbols("auth", max(16 * height, 1))
    key = byte_symbols("key", 32)
    regions = {
        "leaf": Region("leaf", 16, True, lambda o: leaf[o]),
        "auth": Region("auth", max(16 * height, 1), False, lambda o: auth[o]),
        "key": Region("key", 32, False, lambda o: key[o]),
    }
    real = aarch64.disassemble
    aarch64.disassemble = lambda o, a, b: real(o, a, b, llvm=True)
    try:
        s = Setup(obj, "blake3_servil_aarch64_merkle_path", "blake3_servil_aarch64_merkle_path_end", regions)
    finally:
        aarch64.disassemble = real
    base_ctr = (0xB << 54) | (1 << 14)
    level_stride = 1 << 14
    flags = BitVec("flags", 8)
    m = s.m
    m.x[0], m.x[1], m.x[2] = Ptr("leaf", 0), Ptr("auth", 0), BitVecVal(height, 64)
    m.x[3], m.x[4], m.x[5] = BitVecVal(idx_val, 64), BitVecVal(base_ctr, 64), BitVecVal(level_stride, 64)
    m.x[6], m.x[7] = Ptr("key", 0), ZeroExt(56, flags)
    s.run_and_check_abi()
    key_words = [simplify(w) for w in spec.words(key)]
    zero32, f32 = BitVecVal(0, 32), ZeroExt(24, flags)
    cur = list(spec.words(leaf))
    idx = idx_val
    for h in range(height):
        sib = list(spec.words(auth[16 * h:16 * (h + 1)]))
        pair = (cur + sib) if (idx & 1) == 0 else (sib + cur)
        idx >>= 1
        ctr = BitVecVal(base_ctr + h * level_stride + idx, 64)
        cur = spec.compress(key_words, pair + [zero32] * 8, ctr, BitVecVal(32, 32), f32)[:4]
    got = spec.words([m.regions["leaf"].bytes.get(j, leaf[j]) for j in range(16)])
    for wi in range(4):
        if not same(got[wi], cur[wi]):
            raise Unproved(f"blake3_servil_aarch64_merkle_path: h={height} idx={idx_val} w{wi} differs")
    return m.steps


def prove_neon_tweak_merkle8(obj, groups, height, with_leaf):
    n = 8 * groups
    stride_slots = max(1 + height, 3)
    stride_bytes = stride_slots * 16
    rec_bytes = max(n * stride_bytes, 1)
    recs = byte_symbols("rec_", rec_bytes)
    key = byte_symbols("key", 32)
    idx_vals = [(i * 5 + 3) & 0x7FF for i in range(max(n, 1))]
    idx_bytes = [BitVecVal((v >> (8 * k)) & 0xFF, 8) for v in idx_vals for k in range(4)]
    lctr_raw = byte_symbols("lc_", max(8 * n, 1)) if with_leaf else None
    nctr_vals = [(0x6 << 54) | (i << 15) | (1 << 11) for i in range(max(n, 1))]
    nctr_bytes = [BitVecVal((v >> (8 * k)) & 0xFF, 8) for v in nctr_vals for k in range(8)]
    level_stride = 1 << 11
    flags = BitVec("flags", 8)
    args_words = [
        Ptr("records", 0), Ptr("indices", 0),
        Ptr("lctrs", 0) if with_leaf else BitVecVal(0, 64),
        Ptr("nctrs", 0), Ptr("key", 0), Ptr("out", 0),
        BitVecVal(stride_bytes, 64), BitVecVal(height, 64), BitVecVal(level_stride, 64), ZeroExt(56, flags),
    ]
    regions = {
        "args": Region("args", 80, True, None),
        "records": Region("records", rec_bytes, False, lambda o: recs[o]),
        "indices": Region("indices", max(4 * n, 1), False, lambda o: idx_bytes[o]),
        "nctrs": Region("nctrs", max(8 * n, 1), False, lambda o: nctr_bytes[o]),
        "key": Region("key", 32, False, lambda o: key[o]),
        "out": Region("out", max(16 * n, 1), True, None),
    }
    if with_leaf:
        regions["lctrs"] = Region("lctrs", max(8 * n, 1), False, lambda o: lctr_raw[o])
    real = aarch64.disassemble
    aarch64.disassemble = lambda o, a, b: real(o, a, b, llvm=True)
    try:
        s = Setup(obj, "blake3_servil_neon_tweak_merkle8", "blake3_servil_neon_tweak_merkle8_end", regions)
    finally:
        aarch64.disassemble = real
    m = s.m
    for wi, w in enumerate(args_words):
        m.store(Ptr("args", 8 * wi), w, 8)
    m.regions["args"].writable = False
    m.x[0], m.x[1] = Ptr("args", 0), BitVecVal(groups, 64)
    s.run_and_check_abi()
    out = m.regions["out"]
    if groups == 0:
        if out.bytes:
            raise Unproved("blake3_servil_neon_tweak_merkle8: wrote output on groups=0")
        return m.steps
    if any(i not in out.bytes for i in range(16 * n)):
        raise Unproved("blake3_servil_neon_tweak_merkle8: output not wholly written")
    key_words = [simplify(w) for w in spec.words(key)]
    zero32, f32 = BitVecVal(0, 32), ZeroExt(24, flags)
    for lane in range(n):
        base = lane * stride_bytes
        cur = spec.words(recs[base:base + 16])
        if with_leaf:
            lctr = Concat(*reversed(lctr_raw[8 * lane:8 * (lane + 1)]))
            cur = spec.compress(key_words, list(cur) + [zero32] * 12, lctr, BitVecVal(16, 32), f32)[:4]
        idx = idx_vals[lane]
        for h in range(height):
            sib = spec.words(recs[base + (1 + h) * 16:base + (2 + h) * 16])
            mask = BitVecVal(0xFFFFFFFF if (idx & 1) else 0, 32)
            left = [c ^ ((c ^ sb) & mask) for c, sb in zip(cur, sib)]
            right = [sb ^ ((c ^ sb) & mask) for c, sb in zip(cur, sib)]
            idx >>= 1
            ctr = BitVecVal(nctr_vals[lane] + h * level_stride + idx, 64)
            cur = spec.compress(key_words, left + right + [zero32] * 8, ctr, BitVecVal(32, 32), f32)[:4]
        got = spec.words([out.bytes[16 * lane + j] for j in range(16)])
        for wi in range(4):
            if not same(got[wi], cur[wi]):
                raise Unproved(f"blake3_servil_neon_tweak_merkle8: lane {lane} w{wi} differs")
    return m.steps


def prove_sme2_sep_tweak64(obj, name, lpg, groups, trunc16):
    """Prove separate-buffer hybrid (16 SME2 + k scalar) packed 64-byte per-lane tweak kernel."""
    n = lpg * groups
    in_bytes = max(64 * n, 1)
    out_w = 16 if trunc16 else 32
    out_bytes = max(out_w * n, 1)
    inp = byte_symbols("in_", in_bytes)
    ctrs = byte_symbols("ct_", max(8 * n, 1))
    key = byte_symbols("key", 32)
    flags = BitVec("flags", 8)
    regions = {
        "in": Region("in", in_bytes, False, lambda o: inp[o]),
        "key": Region("key", 32, False, lambda o: key[o]),
        "out": Region("out", out_bytes, True, None),
        "ctrs": Region("ctrs", max(8 * n, 1), False, lambda o: ctrs[o]),
    }
    real = aarch64.disassemble
    aarch64.disassemble = lambda o, a, b: real(o, a, b, llvm=True)
    try:
        s = Setup(obj, name, f"{name}_end", regions)
    finally:
        aarch64.disassemble = real
    m = s.m
    m.x[0], m.x[1] = Ptr("in", 0), Ptr("key", 0)
    m.x[2] = ZeroExt(56, flags) | (BitVecVal(0x100, 64) if trunc16 else BitVecVal(0, 64))
    m.x[3], m.x[4], m.x[5] = Ptr("out", 0), BitVecVal(groups, 64), Ptr("ctrs", 0)
    m.tpidr2 = BitVecVal(0, 64)
    s.run_and_check_abi()
    if aarch64.concrete(m.x[0]) != 16:
        raise Unproved(f"{name}: expected return 16, got {m.x[0]}")
    out = m.regions["out"]
    if groups == 0:
        if out.bytes:
            raise Unproved(f"{name}: wrote output on groups=0")
        return m.steps
    if any(i not in out.bytes for i in range(out_w * n)):
        raise Unproved(f"{name}: output not wholly written")
    key_words = [simplify(w) for w in spec.words(key)]
    f32 = ZeroExt(24, flags)
    for lane in range(n):
        mw = list(spec.words(inp[64 * lane:64 * (lane + 1)]))
        ctr = Concat(*reversed(ctrs[8 * lane:8 * (lane + 1)]))
        exp = spec.compress(key_words, mw, ctr, BitVecVal(64, 32), f32)
        got = spec.words([out.bytes[out_w * lane + j] for j in range(out_w)])
        for wi in range(out_w // 4):
            if not same(got[wi], exp[wi]):
                raise Unproved(f"{name}: lane {lane} w{wi} differs")
    return m.steps


def prove_sme2_tweak_merkle16(obj, groups, height, with_leaf):
    n = 16 * groups
    stride_slots = max(1 + height, 3)
    stride_bytes = stride_slots * 16
    rec_bytes = max(n * stride_bytes, 1)
    recs = byte_symbols("rec_", rec_bytes)
    key = byte_symbols("key", 32)
    idx_vals = [(i * 5 + 3) & 0x7FF for i in range(max(n, 1))]
    idx_bytes = [BitVecVal((v >> (8 * k)) & 0xFF, 8) for v in idx_vals for k in range(4)]
    lctr_raw = byte_symbols("lc_", max(8 * n, 1)) if with_leaf else None
    nctr_vals = [(0x6 << 54) | (i << 15) | (1 << 11) for i in range(max(n, 1))]
    nctr_bytes = [BitVecVal((v >> (8 * k)) & 0xFF, 8) for v in nctr_vals for k in range(8)]
    level_stride = 1 << 11
    flags = BitVec("flags", 8)
    args_words = [
        Ptr("records", 0), Ptr("indices", 0),
        Ptr("lctrs", 0) if with_leaf else BitVecVal(0, 64),
        Ptr("nctrs", 0), Ptr("key", 0), Ptr("out", 0),
        BitVecVal(stride_bytes, 64), BitVecVal(height, 64), BitVecVal(level_stride, 64), ZeroExt(56, flags),
    ]
    regions = {
        "args": Region("args", 80, True, None),
        "records": Region("records", rec_bytes, False, lambda o: recs[o]),
        "indices": Region("indices", max(4 * n, 1), False, lambda o: idx_bytes[o]),
        "nctrs": Region("nctrs", max(8 * n, 1), False, lambda o: nctr_bytes[o]),
        "key": Region("key", 32, False, lambda o: key[o]),
        "out": Region("out", max(16 * n, 1), True, None),
    }
    if with_leaf:
        regions["lctrs"] = Region("lctrs", max(8 * n, 1), False, lambda o: lctr_raw[o])
    real = aarch64.disassemble
    aarch64.disassemble = lambda o, a, b: real(o, a, b, llvm=True)
    try:
        s = Setup(obj, "blake3_servil_sme2_tweak_merkle16", "blake3_servil_sme2_tweak_merkle16_end", regions)
    finally:
        aarch64.disassemble = real
    m = s.m
    for wi, w in enumerate(args_words):
        m.store(Ptr("args", 8 * wi), w, 8)
    m.regions["args"].writable = False
    m.x[0], m.x[1] = Ptr("args", 0), BitVecVal(groups, 64)
    m.tpidr2 = BitVecVal(0, 64)
    s.run_and_check_abi()
    if aarch64.concrete(m.x[0]) != 16:
        raise Unproved(f"blake3_servil_sme2_tweak_merkle16: expected return 16, got {m.x[0]}")
    out = m.regions["out"]
    if groups == 0:
        if out.bytes:
            raise Unproved("blake3_servil_sme2_tweak_merkle16: wrote output on groups=0")
        return m.steps
    if any(i not in out.bytes for i in range(16 * n)):
        raise Unproved("blake3_servil_sme2_tweak_merkle16: output not wholly written")
    key_words = [simplify(w) for w in spec.words(key)]
    zero32, f32 = BitVecVal(0, 32), ZeroExt(24, flags)
    for lane in range(n):
        base = lane * stride_bytes
        cur = list(spec.words(recs[base:base + 16]))
        if with_leaf:
            lctr = Concat(*reversed(lctr_raw[8 * lane:8 * (lane + 1)]))
            cur = spec.compress(key_words, cur + [zero32] * 12, lctr, BitVecVal(16, 32), f32)[:4]
        idx = idx_vals[lane]
        for h in range(height):
            sib = list(spec.words(recs[base + (1 + h) * 16:base + (2 + h) * 16]))
            pair = (cur + sib) if (idx & 1) == 0 else (sib + cur)
            idx >>= 1
            ctr = BitVecVal(nctr_vals[lane] + h * level_stride + idx, 64)
            cur = spec.compress(key_words, pair + [zero32] * 8, ctr, BitVecVal(32, 32), f32)[:4]
        got = spec.words([out.bytes[16 * lane + j] for j in range(16)])
        for wi in range(4):
            if not same(got[wi], cur[wi]):
                raise Unproved(f"blake3_servil_sme2_tweak_merkle16: lane {lane} w{wi} differs")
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
    new_only = "--new-only" in sys.argv[1:]
    r3_only = "--r3-only" in sys.argv[1:]
    sme2_obj = assemble("blake3_packed_sme2_aarch64.S", march="armv9-a+sme2")
    neon_obj = assemble("blake3_packed_neon_aarch64.S")
    cases = 0
    if not new_only and not r3_only:
        for widths, prefix, tweak in (
            ((16, 32, 64), "blake3_servil_sme2_packed", False),
            ((16, 32, 64), "blake3_servil_sme2_packed_tweak", True),
        ):
            for nbytes in widths:
                name = f"{prefix}{nbytes}"
                lpg = 16
                for trunc16 in (False, True):
                    for groups in (0, 1, 2):
                        tk = time.monotonic()
                        steps = prove_sme2_kernel(sme2_obj, name, nbytes, groups, trunc16=trunc16, tweak=tweak, lpg=lpg)
                        cases += 1
                        mode = "t16" if trunc16 else "f32"
                        print(
                            f"PROVED {name:38s} {mode} groups={groups} ({lpg * groups:2d} symbolic lanes, "
                            f"{steps:5d} steps) in {time.monotonic() - tk:.2f}s"
                        )
        for widths, prefix, tweak in (
            ((16, 32, 64), "blake3_servil_neon_p11_packed", False),
            ((16, 32, 64), "blake3_servil_neon_p11_packed_tweak", True),
        ):
            for nbytes in widths:
                name = f"{prefix}{nbytes}"
                for trunc16 in (False, True):
                    for groups in (0, 1, 2):
                        tk = time.monotonic()
                        steps = prove_neon_kernel(neon_obj, name, nbytes, groups, trunc16=trunc16, tweak=tweak)
                        cases += 1
                        mode = "t16" if trunc16 else "f32"
                        print(
                            f"PROVED {name:38s} {mode} groups={groups} ({11 * groups:2d} symbolic lanes, "
                            f"{steps:5d} steps) in {time.monotonic() - tk:.2f}s"
                        )

        # Every group count of the plain kernels, by induction over the group loop.
        for obj, prefix, lanes, order in ((sme2_obj, "blake3_servil_sme2_packed", 16, SME2_ORDER),
                                          (neon_obj, "blake3_servil_neon_p11_packed", 11, NEON_ORDER)):
            for nbytes in (16, 32, 64):
                tk = time.monotonic()
                prove_every(obj, f"{prefix}{nbytes}", nbytes, lanes, order)
                cases += 1
                print(f"PROVED {prefix}{nbytes} every group count (induction) in {time.monotonic() - tk:.2f}s", flush=True)

    if r3_only:
        for trunc16 in (False, True):
            for groups in (0, 1, 2):
                tk = time.monotonic()
                steps = prove_sme2_kernel(sme2_obj, "blake3_servil_sme2_packed_tweak64", 64, groups, trunc16=trunc16, tweak=True, lpg=16)
                cases += 1
                mode = "t16" if trunc16 else "f32"
                print(f"PROVED {'blake3_servil_sme2_packed_tweak64':42s} {mode} g={groups} ({steps:5d} steps) in {time.monotonic() - tk:.2f}s")

    if not r3_only:
        for obj, name, is_sme2, lpg in (
            (sme2_obj, "blake3_servil_sme2_tweak_chain16", True, 16),
            (neon_obj, "blake3_servil_neon_p11_tweak_chain16", False, 11),
        ):
            for groups, st in ((0, 3), (1, 0), (1, 1), (1, 3), (2, 2)):
                tk = time.monotonic()
                steps = prove_tweak_chain16(obj, name, is_sme2, lpg, groups, st)
                cases += 1
                print(f"PROVED {name:42s} g={groups} st={st} ({steps:5d} steps) in {time.monotonic() - tk:.2f}s")

    for obj, name, is_sme2, lpg in (
        (sme2_obj, "blake3_servil_sme2_tweak_chain16_strided", True, 16),
        (neon_obj, "blake3_servil_neon_p11_tweak_chain16_strided", False, 11),
    ):
        if r3_only and not is_sme2:
            continue
        for groups, st in ((0, 3), (1, 0), (1, 1), (1, 3), (2, 2)):
            tk = time.monotonic()
            steps = prove_tweak_chain16_strided(obj, name, is_sme2, lpg, groups, st)
            cases += 1
            print(f"PROVED {name:42s} g={groups} st={st} ({steps:5d} steps) in {time.monotonic() - tk:.2f}s")

    for obj, name, is_sme2, lpg in (
        (sme2_obj, "blake3_servil_sme2_xof0", True, 16),
        (neon_obj, "blake3_servil_neon_p11_xof0", False, 11),
    ):
        if r3_only and not is_sme2:
            continue
        for groups in (0, 1, 2):
            tk = time.monotonic()
            steps = prove_xof0(obj, name, is_sme2, lpg, groups)
            cases += 1
            print(f"PROVED {name:42s} x64 g={groups} ({steps:5d} steps) in {time.monotonic() - tk:.2f}s")

    for obj, name, is_sme2, lpg in (
        (sme2_obj, "blake3_servil_sme2_tweak_range0", True, 16),
        (neon_obj, "blake3_servil_neon_p11_tweak_range0", False, 11),
    ):
        if r3_only and not is_sme2:
            continue
        for trunc16 in (False, True):
            for groups in (0, 1, 2):
                tk = time.monotonic()
                steps = prove_xof0(obj, name, is_sme2, lpg, groups, range0=True, trunc16=trunc16)
                cases += 1
                mode = "t16" if trunc16 else "f32"
                print(f"PROVED {name:42s} {mode} g={groups} ({steps:5d} steps) in {time.monotonic() - tk:.2f}s")

    for obj, name, is_sme2, lpg in (
        (sme2_obj, "blake3_servil_sme2_tweak_range16", True, 16),
        (neon_obj, "blake3_servil_neon_p11_tweak_range16", False, 11),
    ):
        if r3_only and not is_sme2:
            continue
        for trunc16 in (False, True):
            for groups in (0, 1, 2):
                tk = time.monotonic()
                steps = prove_tweak_range16(obj, name, is_sme2, lpg, groups, trunc16=trunc16)
                cases += 1
                mode = "t16" if trunc16 else "f32"
                print(f"PROVED {name:42s} {mode} g={groups} ({steps:5d} steps) in {time.monotonic() - tk:.2f}s")

    for obj, name, is_sme2, lpg in (
        (sme2_obj, "blake3_servil_sme2_tweak_seq32", True, 16),
        (neon_obj, "blake3_servil_neon_p11_tweak_seq32", False, 11),
    ):
        for trunc16 in (False, True):
            for groups in (0, 1, 2):
                tk = time.monotonic()
                steps = prove_tweak_seq32(obj, name, is_sme2, lpg, groups, trunc16=trunc16)
                cases += 1
                mode = "t16" if trunc16 else "f32"
                print(f"PROVED {name:42s} {mode} g={groups} ({steps:5d} steps) in {time.monotonic() - tk:.2f}s")

    for groups, st in ((0, 3), (1, 0), (1, 1), (1, 2), (2, 2)):
        tk = time.monotonic()
        steps = prove_sme2_sep_chain(sme2_obj, "blake3_servil_sme2_tweak_chain16_strided_h18", 18, groups, st)
        cases += 1
        print(f"PROVED {'blake3_servil_sme2_tweak_chain16_strided_h18':46s} g={groups} st={st} ({steps:5d} steps) in {time.monotonic() - tk:.2f}s")
    for trunc16 in (False, True):
        for groups in (0, 1, 2):
            tk = time.monotonic()
            steps = prove_sme2_sep_r0(sme2_obj, "blake3_servil_sme2_tweak_range0_h18", 18, groups, trunc16)
            cases += 1
            print(f"PROVED {'blake3_servil_sme2_tweak_range0_h18':46s} {'t16' if trunc16 else 'f32'} g={groups} ({steps:5d} steps) in {time.monotonic() - tk:.2f}s")
        for groups in (0, 1, 2):
            tk = time.monotonic()
            steps = prove_sme2_sep_seq32(sme2_obj, "blake3_servil_sme2_tweak_seq32_h19", 19, groups, trunc16)
            cases += 1
            print(f"PROVED {'blake3_servil_sme2_tweak_seq32_h19':46s} {'t16' if trunc16 else 'f32'} g={groups} ({steps:5d} steps) in {time.monotonic() - tk:.2f}s")
        for groups in (0, 1, 2):
            tk = time.monotonic()
            steps = prove_sme2_sep_tweak64(sme2_obj, "blake3_servil_sme2_packed_tweak64_h19", 19, groups, trunc16)
            cases += 1
            print(f"PROVED {'blake3_servil_sme2_packed_tweak64_h19':46s} {'t16' if trunc16 else 'f32'} g={groups} ({steps:5d} steps) in {time.monotonic() - tk:.2f}s")
    for groups, height, with_leaf in ((0, 2, True), (1, 0, False), (1, 1, True), (1, 2, False), (2, 2, True)):
        tk = time.monotonic()
        steps = prove_sme2_tweak_merkle16(sme2_obj, groups, height, with_leaf)
        cases += 1
        print(f"PROVED {'blake3_servil_sme2_tweak_merkle16':46s} g={groups} h={height} leaf={with_leaf!s:5s} ({steps:5d} steps) in {time.monotonic() - tk:.2f}s")
    if not r3_only:
        _c, _s = BitVec("_swap_c", 32), BitVec("_swap_s", 32)
        for _b in (0, 1):
            _m = BitVecVal(0xFFFFFFFF if _b else 0, 32)
            if not aarch64.unsatisfiable([], (_c ^ ((_c ^ _s) & _m)) != (_s if _b else _c)):
                raise Unproved("swap lemma left failed")
            if not aarch64.unsatisfiable([], (_s ^ ((_c ^ _s) & _m)) != (_c if _b else _s)):
                raise Unproved("swap lemma right failed")
        for height, idx_val in ((0, 0), (1, 0), (1, 1), (2, 2), (2, 5)):
            tk = time.monotonic()
            steps = prove_aarch64_merkle_path(neon_obj, height, idx_val)
            cases += 1
            print(f"PROVED {'blake3_servil_aarch64_merkle_path':46s} h={height} idx={idx_val} ({steps:4d} steps) in {time.monotonic() - tk:.2f}s")
        for groups, height, with_leaf in ((0, 2, True), (1, 0, False), (1, 1, True), (1, 2, False), (2, 2, True)):
            tk = time.monotonic()
            steps = prove_neon_tweak_merkle8(neon_obj, groups, height, with_leaf)
            cases += 1
            print(f"PROVED {'blake3_servil_neon_tweak_merkle8':46s} g={groups} h={height} leaf={with_leaf!s:5s} ({steps:5d} steps) in {time.monotonic() - tk:.2f}s")

    print(f"prove_packed_aarch64: all {cases} cases proved in {time.monotonic() - t0:.2f}s")
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
