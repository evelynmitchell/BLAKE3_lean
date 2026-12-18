#!/usr/bin/env python3
"""Formally prove c/blake3_packed_x86-64_unix.S (all eight direct-load
Packed<16/32/64> kernels: AVX-512 x32/x16 and AVX2) equal to BLAKE3's Lean spec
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

import aarch64
import lean_spec as spec
import prove_x86
import x86
from aarch64 import Ptr, Region, Unproved
from prove_hybrid import byte_symbols, same
from z3 import BitVec, BitVecVal, Concat, Extract, If, ZeroExt, simplify, substitute


def assemble_so():
    obj = os.path.join(tempfile.mkdtemp(), "blake3_packed_x86.o")
    src = os.path.join(ROOT, "c", "blake3_packed_x86-64_unix.S")
    clang = x86.tool("clang")
    subprocess.run([clang, "--target=x86_64-linux-gnu", "-c", src, "-o", obj], check=True)
    return x86.link(obj)


def prove_kernel(so, name, lanes_per_group, nbytes, groups, trunc16=False, tweak=False):
    n = lanes_per_group * groups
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
    flags = BitVec("flags", 8)
    flags_arg = ZeroExt(56, flags) | BitVecVal(0x100 if trunc16 else 0, 64)
    args = [
        Ptr("input", 0),
        BitVecVal(groups, 64),
        Ptr("key", 0),
        flags_arg,
        Ptr("out", 0),
    ]
    if tweak:
        args.append(Ptr("counters", 0))
    s = prove_x86.Setup(so, name, regions, args)
    m = s.run()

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


def prove_tweak_chain16(so, name, lanes_per_group, groups, steps):
    """Prove fused multi-step chain kernel (trunc16) equal to `steps` sequential
    applications of `lean_spec.compress` with exact 64-bit carry across u32::MAX
    for ALL symbolic 64-bit counters/addrs!"""
    n = lanes_per_group * groups
    raw = byte_symbols("in_", max(n * 16, 1))
    key = byte_symbols("key", 32)
    ctr_raw = byte_symbols("ctr_", max(8 * n, 1))
    regions = {
        "input": Region("input", max(n * 16, 1), False, lambda o: raw[o]),
        "key": Region("key", 32, False, lambda o: key[o]),
        "out": Region("out", max(16 * n, 1), True, None),
        "counters": Region("counters", max(8 * n, 1), False, lambda o: ctr_raw[o]),
    }
    flags = BitVec("flags", 8)
    flags_and_steps = ZeroExt(56, flags) | BitVecVal(steps << 32, 64)
    args = [
        Ptr("input", 0),
        BitVecVal(groups, 64),
        Ptr("key", 0),
        flags_and_steps,
        Ptr("out", 0),
        Ptr("counters", 0),
    ]
    s = prove_x86.Setup(so, name, regions, args)
    m = s.run()

    out = m.regions["out"]
    if groups == 0 or steps == 0:
        if out.bytes:
            raise Unproved(f"{name}: groups={groups} steps={steps} wrote output bytes")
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
        is_avx2 = "avx2" in name
        for st in range(steps):
            if st > 0:
                t_lo = t_lo + BitVecVal(1, 32)
                if is_avx2:
                    t_hi = t_hi - If(t_lo == BitVecVal(0, 32), BitVecVal(0xFFFFFFFF, 32), BitVecVal(0, 32))
                else:
                    t_hi = If(simplify(t_lo == BitVecVal(0, 32)), t_hi + BitVecVal(1, 32), t_hi)
                if lane == 0:
                    if not aarch64.unsatisfiable([], Concat(t_hi, t_lo) != ctr + BitVecVal(st, 64)):
                        raise Unproved(f"{name}: carry arithmetic != ctr + {st}")
            msg = list(state) + [zero32] * 12
            state = spec.compress(key_words, msg, Concat(t_hi, t_lo), bl, f32)[:4]
        got = spec.words([out.bytes[16 * lane + j] for j in range(16)])
        for wi in range(4):
            if not same(got[wi], state[wi]):
                raise Unproved(f"{name} g={groups} st={steps}: lane {lane} word {wi} differs!")
    return m.steps


def prove_xof0(so, name, lanes_per_group, groups, range0=False, trunc16=False):
    """Prove sequential 0 B kernel equal to `lean_spec.compress` (64 B XOF when range0=False,
    or 32 B / 16 B folded output when range0=True) at counter `Concat(t_hi, base_lo + lane)`
    for ALL keys, flags, base_lo, t_hi."""
    n = lanes_per_group * groups
    out_stride = (16 if trunc16 else 32) if range0 else 64
    out_words = out_stride // 4
    key = byte_symbols("key", 32)
    regions = {
        "key": Region("key", 32, False, lambda o: key[o]),
        "out": Region("out", max(out_stride * n, 1), True, None),
    }
    base_lo = BitVec("base_lo", 32)
    t_hi = BitVec("t_hi", 32)
    start_ctr = Concat(t_hi, base_lo)
    flags = BitVec("flags", 8)
    flags_arg = ZeroExt(56, flags) | BitVecVal(0x100 if (range0 and trunc16) else 0, 64)
    args = [
        start_ctr,
        BitVecVal(groups, 64),
        Ptr("key", 0),
        flags_arg,
        Ptr("out", 0),
    ]
    s = prove_x86.Setup(so, name, regions, args)
    m = s.run()

    out = m.regions["out"]
    if groups == 0:
        if out.bytes:
            raise Unproved(f"{name}: groups=0 wrote output bytes")
        return m.steps
    if any(i not in out.bytes for i in range(out_stride * n)):
        raise Unproved(f"{name}: output not wholly written")

    key_words = [simplify(w) for w in spec.words(key)]
    zero_msg = [BitVecVal(0, 32)] * 16
    bl = BitVecVal(0, 32)
    f32 = ZeroExt(24, flags)

    for lane in range(n):
        ctr = Concat(t_hi, base_lo + BitVecVal(lane, 32))
        want = spec.compress(key_words, zero_msg, ctr, bl, f32)[:out_words]
        got = spec.words([out.bytes[out_stride * lane + j] for j in range(out_stride)])
        for wi in range(out_words):
            if not same(got[wi], want[wi]):
                raise Unproved(f"{name} g={groups}: lane {lane} word {wi} differs!")
    return m.steps


def prove_tweak_chain16_strided(so, name, lanes, groups, steps):
    n = lanes * groups
    raw = byte_symbols("in_", max(n * 16, 1))
    key = byte_symbols("key", 32)
    regions = {
        "input": Region("input", max(n * 16, 1), False, lambda o: raw[o]),
        "key": Region("key", 32, False, lambda o: key[o]),
        "out": Region("out", max(16 * n, 1), True, None),
    }
    flags = BitVec("flags", 8)
    stride = BitVec("stride", 32)
    base_lo = BitVec("base_lo", 32)
    t_hi = BitVec("t_hi", 32)
    args = [
        Ptr("input", 0),
        BitVecVal(groups, 64),
        Ptr("key", 0),
        Concat(stride, BitVecVal(steps, 24), flags),
        Ptr("out", 0),
        Concat(t_hi, base_lo),
    ]
    s = prove_x86.Setup(so, name, regions, args)
    m = s.run()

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
    if lanes == 9:
        gstep = (stride << 3) + stride
    else:
        sh = 5 if lanes == 32 else (4 if lanes == 16 else 3)
        gstep = stride << sh

    for lane in range(n):
        state = spec.words(raw[16 * lane:16 * (lane + 1)])
        g_idx = lane // lanes
        i_idx = lane % lanes
        lane_lo = base_lo
        if lanes == 9 and i_idx == 8:
            for _ in range(8):
                lane_lo = lane_lo + stride
            for _ in range(g_idx):
                lane_lo = lane_lo + gstep
        else:
            for _ in range(i_idx):
                lane_lo = lane_lo + stride
            for _ in range(g_idx):
                lane_lo = lane_lo + gstep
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


def prove_tweak_range16(so, name, lanes, groups, trunc16=False):
    n = lanes * groups
    out_stride = 16 if trunc16 else 32
    out_words = 4 if trunc16 else 8
    raw_in = byte_symbols("in_", 16)
    key = byte_symbols("key", 32)
    regions = {
        "in16": Region("in16", 16, False, lambda o: raw_in[o]),
        "key": Region("key", 32, False, lambda o: key[o]),
        "out": Region("out", max(out_stride * n, 1), True, None),
    }
    base_lo = BitVec("base_lo", 32)
    t_hi = BitVec("t_hi", 32)
    flags = BitVec("flags", 8)
    args = [
        Ptr("in16", 0),
        Concat(t_hi, base_lo),
        BitVecVal(groups, 64),
        Ptr("key", 0),
        ZeroExt(56, flags) | BitVecVal(0x100 if trunc16 else 0, 64),
        Ptr("out", 0),
    ]
    s = prove_x86.Setup(so, name, regions, args)
    m = s.run()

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


def prove_tweak_seq32(so, name, lanes, groups, trunc16=False):
    n = lanes * groups
    out_stride = 16 if trunc16 else 32
    out_words = 4 if trunc16 else 8
    raw = byte_symbols("in_", max(n * 32, 1))
    key = byte_symbols("key", 32)
    regions = {
        "input": Region("input", max(n * 32, 1), False, lambda o: raw[o]),
        "key": Region("key", 32, False, lambda o: key[o]),
        "out": Region("out", max(out_stride * n, 1), True, None),
    }
    base_lo = BitVec("base_lo", 32)
    t_hi = BitVec("t_hi", 32)
    flags = BitVec("flags", 8)
    args = [
        Ptr("input", 0),
        Concat(t_hi, base_lo),
        BitVecVal(groups, 64),
        Ptr("key", 0),
        ZeroExt(56, flags) | BitVecVal(0x100 if trunc16 else 0, 64),
        Ptr("out", 0),
    ]
    s = prove_x86.Setup(so, name, regions, args)
    m = s.run()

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


def prove_avx2_xof_many(so, groups):
    """Prove `blake3_servil_xof_many_avx2(cv, block, len_flags, counter, groups, out)`
    equal to BLAKE3's Lean spec across all 8*groups symbolic 64-byte XOF blocks
    for all 32-byte CVs, 64-byte blocks, 8-bit block lengths, 8-bit flags, and
    arbitrary 64-bit counters (including 2^32 carry and 2^64 wraparound)."""
    n = 8 * groups
    cv = byte_symbols("xof_cv", 32)
    block = byte_symbols("xof_blk", 64)
    block_len = BitVec("xof_blen", 8)
    flags = BitVec("xof_flags", 8)
    counter = BitVec("counter", 64)
    regions = {
        "cv": Region("cv", 32, False, lambda o: cv[o]),
        "block": Region("block", 64, False, lambda o: block[o]),
        "out": Region("out", max(64 * n, 1), True, None),
    }
    len_flags = ZeroExt(56, block_len) | (ZeroExt(56, flags) << 8)
    args = [
        Ptr("cv", 0),
        Ptr("block", 0),
        len_flags,
        counter,
        BitVecVal(groups, 64),
        Ptr("out", 0),
    ]
    s = prove_x86.Setup(so, "blake3_servil_xof_many_avx2", regions, args)
    if n > 0:
        prove_x86.d_row_facts(s.m, counter, n, [ZeroExt(24, block_len), ZeroExt(24, flags)])
    m = s.run()

    out = m.regions["out"]
    if groups == 0:
        if out.bytes:
            raise Unproved("blake3_servil_xof_many_avx2: groups=0 wrote output bytes")
        return m.steps

    if set(out.bytes) != set(range(64 * n)):
        raise Unproved("blake3_servil_xof_many_avx2: output not wholly written")

    cv_words = [simplify(w) for w in spec.words(cv)]
    blk_words = [simplify(w) for w in spec.words(block)]
    bl = ZeroExt(24, block_len)
    f32 = ZeroExt(24, flags)

    for i in range(n):
        want = spec.compress(cv_words, blk_words, counter + BitVecVal(i, 64) if i else counter, bl, f32)
        got = spec.words([out.bytes[64 * i + j] for j in range(64)])
        for wi in range(16):
            if not same(got[wi], want[wi]):
                raise Unproved(f"blake3_servil_xof_many_avx2 g={groups}: block {i} word {wi} differs!")
    return m.steps


def prove_avx2_xof_many_controls():
    """Planted-fault negative controls proving `prove_avx2_xof_many` rejects:
    (1) broken upper-32B CV XOR, (2) dropped high-32-bit counter word."""
    src_text = open(os.path.join(ROOT, "c", "blake3_packed_x86-64_unix.S")).read()
    clang = x86.tool("clang")
    marker = "blake3_servil_xof_many_avx2:"
    assert marker in src_text
    head, tail = src_text.split(marker, 1)

    faults = [
        ("corrupt_upper_cv_xor", "vpxor ymm0, ymm12, ymmword ptr [rsp + 640]", "vmovdqa ymm0, ymmword ptr [rsp + 640]"),
        ("corrupt_counter_hi", "shr rax, 32", "xor eax, eax"),
    ]
    for fname, old, new in faults:
        assert old in tail, f"control {fname}: pattern {old!r} not found"
        mut_src = head + marker + tail.replace(old, new, 1)
        d = tempfile.mkdtemp()
        s_path = os.path.join(d, f"{fname}.S")
        o_path = os.path.join(d, f"{fname}.o")
        open(s_path, "w").write(mut_src)
        subprocess.run([clang, "--target=x86_64-linux-gnu", "-c", s_path, "-o", o_path], check=True)
        bad_so = x86.link(o_path)
        try:
            prove_avx2_xof_many(bad_so, 1)
        except Unproved:
            continue
        raise AssertionError(f"control {fname} unexpectedly passed prove_avx2_xof_many!")


def prove_tweak_merkle(so, name, lpg, groups, height, with_leaf):
    n = lpg * groups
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

    s = prove_x86.Setup(so, name, regions, [Ptr("args", 0), BitVecVal(groups, 64)])
    for wi, w in enumerate(args_words):
        s.m.store(Ptr("args", 8 * wi), w, 8)
    s.m.regions["args"].writable = False
    m = s.run()

    out = m.regions["out"]
    if groups == 0:
        if out.bytes:
            raise Unproved(f"{name}: groups=0 wrote output bytes")
        return m.steps
    if any(i not in out.bytes for i in range(16 * n)):
        raise Unproved(f"{name}: output not wholly written")
    key_words = [simplify(w) for w in spec.words(key)]
    zero32 = BitVecVal(0, 32)
    f32 = ZeroExt(24, flags)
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
                raise Unproved(f"{name}: lane {lane} word {wi} differs!")
    return m.steps


def prove_sse41_merkle_path(so, height, idx_val):
    leaf = byte_symbols("leaf", 16)
    auth = byte_symbols("auth", max(16 * height, 1))
    key = byte_symbols("key", 32)
    base_ctr = (0xB << 54) | (1 << 14)
    level_stride = 1 << 14
    flags = BitVec("flags", 8)
    args_words = [
        Ptr("leaf", 0), Ptr("auth", 0), Ptr("key", 0),
        BitVecVal(height, 64), BitVecVal(base_ctr, 64), BitVecVal(level_stride, 64),
        BitVecVal(idx_val, 64), ZeroExt(56, flags),
    ]
    regions = {
        "args": Region("args", 64, True, None),
        "leaf": Region("leaf", 16, True, lambda o: leaf[o]),
        "auth": Region("auth", max(16 * height, 1), False, lambda o: auth[o]),
        "key": Region("key", 32, False, lambda o: key[o]),
    }
    s = prove_x86.Setup(so, "blake3_servil_sse41_merkle_path", regions, [Ptr("args", 0)])
    for wi, w in enumerate(args_words):
        s.m.store(Ptr("args", 8 * wi), w, 8)
    s.m.regions["args"].writable = False
    m = s.run()
    key_words = [simplify(w) for w in spec.words(key)]
    zero32, f32 = BitVecVal(0, 32), ZeroExt(24, flags)
    cur = list(spec.words(leaf))
    idx = idx_val
    for h in range(height):
        sib = list(spec.words(auth[16 * h:16 * (h + 1)]))
        mask = BitVecVal(0xFFFFFFFF if (idx & 1) else 0, 32)
        left = [c ^ ((c ^ sb) & mask) for c, sb in zip(cur, sib)]
        right = [sb ^ ((c ^ sb) & mask) for c, sb in zip(cur, sib)]
        idx >>= 1
        ctr = BitVecVal(base_ctr + h * level_stride + idx, 64)
        cur = spec.compress(key_words, left + right + [zero32] * 8, ctr, BitVecVal(32, 32), f32)[:4]
    got = spec.words([m.regions["leaf"].bytes.get(j, leaf[j]) for j in range(16)])
    for wi in range(4):
        if not same(got[wi], cur[wi]):
            raise Unproved(f"blake3_servil_sse41_merkle_path: h={height} idx={idx_val} w{wi} differs!")
    return m.steps


def _run_x86_case(args):
    kind = args[0]
    tk = time.monotonic()
    if kind == "packed":
        _, so, name, lpg, nbytes, groups, trunc16, tweak = args
        steps = prove_kernel(so, name, lpg, nbytes, groups, trunc16=trunc16, tweak=tweak)
        return f"PROVED {name:42s} {'t16' if trunc16 else 'f32'} groups={groups} ({lpg * groups:2d} symbolic lanes, {steps:4d} steps) in {time.monotonic() - tk:.2f}s"
    if kind == "chain16":
        _, so, name, lpg, groups, st = args
        steps = prove_tweak_chain16(so, name, lpg, groups, st)
        return f"PROVED {name:42s} g={groups} st={st} ({steps:5d} steps) in {time.monotonic() - tk:.2f}s"
    if kind == "xof0":
        _, so, name, lpg, groups, range0, trunc16 = args
        steps = prove_xof0(so, name, lpg, groups, range0=range0, trunc16=trunc16)
        mode = ("t16" if trunc16 else "f32") if range0 else "x64"
        return f"PROVED {name:42s} {mode} g={groups} ({steps:4d} steps) in {time.monotonic() - tk:.2f}s"
    if kind == "strided":
        _, so, name, lpg, groups, st = args
        steps = prove_tweak_chain16_strided(so, name, lpg, groups, st)
        return f"PROVED {name:48s} g={groups} st={st} ({steps:5d} steps) in {time.monotonic() - tk:.2f}s"
    if kind == "range16":
        _, so, name, lpg, groups, trunc16 = args
        steps = prove_tweak_range16(so, name, lpg, groups, trunc16=trunc16)
        return f"PROVED {name:48s} {'t16' if trunc16 else 'f32'} g={groups} ({steps:4d} steps) in {time.monotonic() - tk:.2f}s"
    if kind == "seq32":
        _, so, name, lpg, groups, trunc16 = args
        steps = prove_tweak_seq32(so, name, lpg, groups, trunc16=trunc16)
        return f"PROVED {name:48s} {'t16' if trunc16 else 'f32'} g={groups} ({steps:4d} steps) in {time.monotonic() - tk:.2f}s"
    if kind == "xof_many":
        _, so, groups = args
        steps = prove_avx2_xof_many(so, groups)
        return f"PROVED {'blake3_servil_xof_many_avx2':48s} g={groups} ({8 * groups:2d} x 64 B symbolic blocks, {steps:4d} steps) in {time.monotonic() - tk:.2f}s"
    if kind == "merkle":
        _, so, name, lpg, groups, height, with_leaf = args
        steps = prove_tweak_merkle(so, name, lpg, groups, height, with_leaf)
        return f"PROVED {name:48s} g={groups} h={height} leaf={with_leaf!s:5s} ({steps:5d} steps) in {time.monotonic() - tk:.2f}s"
    if kind == "merkle_path":
        _, so, height, idx_val = args
        steps = prove_sse41_merkle_path(so, height, idx_val)
        return f"PROVED {'blake3_servil_sse41_merkle_path':48s} h={height} idx={idx_val} ({steps:4d} steps) in {time.monotonic() - tk:.2f}s"
    raise ValueError(f"unknown case kind {kind}")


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


def prove_every(so, name, lanes, nbytes):
    """`name` at every group count from 2 to 2^40, by induction over its
    group loop (prove_packed_aarch64.prove_every's statement): group K's
    lane l hashes the `nbytes` input bytes at (lanes K + l) nbytes,
    zero-padded to a block of length nbytes, at out[32 (lanes K + l)..]."""
    import aarch64
    import induction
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


# The kernels `prove_every` covers: name prefix, lanes a group, suffix, widths.
EVERY = (
    ("blake3_servil_avx512_packed", 32, "_x32", (16, 32, 64)),
    ("blake3_servil_avx512_packed", 16, "", (16, 32, 64)),
    ("blake3_servil_avx2_packed", 8, "", (16, 32)),
)


def main():
    from concurrent.futures import ProcessPoolExecutor
    t0 = time.monotonic()
    so = assemble_so()
    only_new = "--new-only" in sys.argv
    r2_only = "--r2-only" in sys.argv
    r3_only = "--r3-only" in sys.argv
    jobs = []
    if not only_new and not r2_only and not r3_only:
        specs = [
            ("blake3_servil_avx512_packed", 32, "_x32", (16, 32, 64), False),
            ("blake3_servil_avx512_packed", 16, "", (16, 32, 64), False),
            ("blake3_servil_avx2_packed", 8, "", (16, 32), False),
            ("blake3_servil_avx512_packed_tweak", 32, "_x32", (16, 32, 64), True),
            ("blake3_servil_avx512_packed_tweak", 16, "", (16, 32, 64), True),
            ("blake3_servil_avx2_packed_tweak", 9, "_p9", (16, 32, 64), True),
            ("blake3_servil_avx2_packed_tweak", 8, "", (16, 32, 64), True),
        ]
        for prefix, lpg, suffix, widths, tweak in specs:
            for nbytes in widths:
                name = f"{prefix}{nbytes}{suffix}"
                for trunc16 in (False, True):
                    for groups in (0, 1, 2):
                        jobs.append(("packed", so, name, lpg, nbytes, groups, trunc16, tweak))
    if not r2_only and not r3_only:
        for name, lpg in (
            ("blake3_servil_avx512_tweak_chain16_x32", 32),
            ("blake3_servil_avx512_tweak_chain16", 16),
            ("blake3_servil_avx2_tweak_chain16", 8),
        ):
            for groups, st in ((0, 3), (1, 0), (1, 1), (1, 3), (2, 2)):
                jobs.append(("chain16", so, name, lpg, groups, st))
    for name, lpg in (
        ("blake3_servil_avx512_xof0_x32", 32),
        ("blake3_servil_avx512_xof0", 16),
        ("blake3_servil_avx2_xof0", 8),
    ):
        for groups in (0, 1, 2):
            jobs.append(("xof0", so, name, lpg, groups, False, False))
    for name, lpg in (
        ("blake3_servil_avx512_tweak_range0_x32", 32),
        ("blake3_servil_avx512_tweak_range0", 16),
        ("blake3_servil_avx2_tweak_range0_p9", 9),
        ("blake3_servil_avx2_tweak_range0", 8),
    ):
        for trunc16 in (False, True):
            for groups in (0, 1, 2):
                jobs.append(("xof0", so, name, lpg, groups, True, trunc16))
    if not r3_only:
        for name, lpg in (
            ("blake3_servil_avx512_tweak_chain16_strided_x32", 32),
            ("blake3_servil_avx512_tweak_chain16_strided", 16),
            ("blake3_servil_avx2_tweak_chain16_strided_p9", 9),
            ("blake3_servil_avx2_tweak_chain16_strided", 8),
        ):
            for groups, st in ((0, 3), (1, 0), (1, 1), (1, 3), (2, 2)):
                jobs.append(("strided", so, name, lpg, groups, st))
        for name, lpg in (
            ("blake3_servil_avx512_tweak_range16_x32", 32),
            ("blake3_servil_avx512_tweak_range16", 16),
            ("blake3_servil_avx2_tweak_range16", 8),
        ):
            for trunc16 in (False, True):
                for groups in (0, 1, 2):
                    jobs.append(("range16", so, name, lpg, groups, trunc16))
    for name, lpg in (
        ("blake3_servil_avx512_tweak_seq32_x32", 32),
        ("blake3_servil_avx512_tweak_seq32", 16),
        ("blake3_servil_avx2_tweak_seq32_p9", 9),
        ("blake3_servil_avx2_tweak_seq32", 8),
    ):
        for trunc16 in (False, True):
            for groups in (0, 1, 2):
                jobs.append(("seq32", so, name, lpg, groups, trunc16))
    if not r2_only and not r3_only:
        for groups in (0, 1, 2):
            jobs.append(("xof_many", so, groups))
    # Prove branchless swap lemma unconditionally via Z3 before Merkle batch/path proofs.
    _c, _s = BitVec("_swap_c", 32), BitVec("_swap_s", 32)
    for _b in (0, 1):
        _m = BitVecVal(0xFFFFFFFF if _b else 0, 32)
        if not aarch64.unsatisfiable([], (_c ^ ((_c ^ _s) & _m)) != (_s if _b else _c)):
            raise Unproved("swap lemma left failed")
        if not aarch64.unsatisfiable([], (_s ^ ((_c ^ _s) & _m)) != (_c if _b else _s)):
            raise Unproved("swap lemma right failed")
    for name, lpg in (("blake3_servil_avx512_tweak_merkle16", 16), ("blake3_servil_avx2_tweak_merkle8", 8)):
        for groups, height, with_leaf in ((0, 2, True), (1, 0, False), (1, 1, True), (1, 2, False), (2, 2, True)):
            jobs.append(("merkle", so, name, lpg, groups, height, with_leaf))
    for height, idx_val in ((0, 0), (1, 0), (1, 1), (2, 2), (2, 5)):
        jobs.append(("merkle_path", so, height, idx_val))

    # Every group count of the plain kernels, by induction over the group loop.
    every = 0
    if not only_new and not r2_only and not r3_only:
        for prefix, lpg, suffix, widths in EVERY:
            for nbytes in widths:
                tk = time.monotonic()
                prove_every(so, f"{prefix}{nbytes}{suffix}", lpg, nbytes)
                every += 1
                print(f"PROVED {prefix}{nbytes}{suffix} every group count (induction) in {time.monotonic() - tk:.2f}s", flush=True)

    workers = min(len(jobs), max(1, (os.cpu_count() or 1) // 2))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for line in ex.map(_run_x86_case, jobs):
            print(line, flush=True)
    if not r2_only and not r3_only:
        tk = time.monotonic()
        prove_avx2_xof_many_controls()
        print(f"CONTROLS blake3_servil_xof_many_avx2 (2/2 planted faults rejected) in {time.monotonic() - tk:.2f}s", flush=True)
    print(f"prove_packed_x86: all {len(jobs) + every} cases proved in {time.monotonic() - t0:.2f}s", flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
