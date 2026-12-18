"""Prove the RISC-V Tier 2 scalar (c/blake3_scalar_riscv64.S, #598) and
RVV 1.0 Zve32x/Zvkb vector (c/blake3_rvv_riscv64.S, #631) kernels equal to
BLAKE3's Lean specification, for every symbolic input, counter, block length,
and flags (tools/verify/README.md).

    python3 tools/verify/prove_riscv.py

Checks functional equivalence against `lean_spec.py`, strict buffer bounds
(no out-of-bounds or read-only writes, fail-closed rejection on invalid `vl`),
tail-agnostic lane independence (`ta`), and the RISC-V calling convention
(`sp` restored; `s0-s11`, `gp`, `tp`, and `ra` unchanged).
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from z3 import BitVec, BitVecVal, Extract, ZeroExt, Solver, sat, unsat

import riscv64
from riscv64 import Machine, Ptr, Region, Unproved
import lean_spec as spec

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STACK = 1 << 16
ROW_STRIDE = 64  # 16 u32 lanes per SoA row
RVV_MATTR = "+zve32x,+zvkb"


def same(a, b, timeout_ms=120_000):
    """Whether two terms are equal for all inputs (normal form, then solver).
    Raises `Unproved` on Z3 `unknown`/timeout instead of conflating solver
    inconclusiveness with a semantic counterexample (`sat`)."""
    import canon
    import terms
    if a.eq(b):
        return True
    if canon.canon(a) == canon.canon(b):
        return True
    s = Solver()
    s.set("timeout", timeout_ms)
    s.add(a != b)
    res = s.check()
    if res == unsat:
        return True
    if res == sat:
        return False
    raise Unproved(f"Z3 returned {res} (timeout/inconclusive at {timeout_ms} ms)")


def prove_compress16(obj, timeout_ms=120_000):
    syms = riscv64.symbols(obj)
    for name in ("blake3_servil_compress16_riscv64", "blake3_servil_compress16_riscv64_end"):
        if name not in syms:
            raise Unproved(f"symbol {name} not found in the assembled kernel")
    entry = syms["blake3_servil_compress16_riscv64"]
    stop = syms["blake3_servil_compress16_riscv64_end"]
    if not entry < stop:
        raise Unproved(f"kernel end ({stop:#x}) is not after its entry ({entry:#x})")
    code = riscv64.disassemble(obj, entry, stop)
    if not code:
        raise Unproved("no instructions disassembled for the kernel")

    cv_bytes = [BitVec(f"cv{i}", 8) for i in range(32)]
    block_bytes = [BitVec(f"in{i}", 8) for i in range(64)]
    counter = BitVec("counter", 64)
    block_len = BitVec("block_len", 8)
    flags = BitVec("flags", 8)

    regions = {
        "cv": Region("cv", 32, False, lambda o: cv_bytes[o]),
        "block": Region("block", 64, False, lambda o: block_bytes[o]),
        "out": Region("out", 64, True, None),
        "stack": Region("stack", STACK, True, None),
        "return": Region("return", 0, False, None),
    }
    m = Machine(code, regions)
    for i in range(12):
        m.x[f"s{i}"] = BitVec(f"s{i}_in", 64)
    # gp/tp are preserved by the ABI convention; model them as symbolic
    # junk too so any touch is caught by the same unchanged check.
    m.x["gp"] = BitVec("gp_in", 64)
    m.x["tp"] = BitVec("tp_in", 64)
    saved = {f"s{i}": m.x[f"s{i}"] for i in range(12)}
    saved["gp"] = m.x["gp"]
    saved["tp"] = m.x["tp"]
    sp0 = m.x["sp"]
    m.x["a0"] = Ptr("cv", 0)
    m.x["a1"] = Ptr("block", 0)
    m.x["a2"] = ZeroExt(56, block_len)
    m.x["a3"] = counter
    m.x["a4"] = ZeroExt(56, flags)
    m.x["a5"] = Ptr("out", 0)
    # Symbolic junk in the remaining caller-saved registers.
    for r in ("a6", "a7", "t0", "t1", "t2", "t3", "t4", "t5", "t6"):
        m.x[r] = BitVec(f"{r}_in", 64)

    riscv64.run(m, entry)

    # Calling convention: sp restored, ra points back to the caller,
    # and every callee-saved register is unchanged.
    if not (isinstance(m.x["sp"], Ptr) and m.x["sp"].region == "stack" and m.x["sp"].offset == sp0.offset):
        raise Unproved(f"sp not restored: {m.x['sp']!r} vs {sp0!r}")
    if not (isinstance(m.x["ra"], Ptr) and m.x["ra"].region == "return" and m.x["ra"].offset == 0):
        raise Unproved("ra changed")
    for name, val in saved.items():
        if not same(m.x[name], val, timeout_ms=timeout_ms):
            raise Unproved(f"callee-saved {name} changed")

    # The 16 output words equal the specification's.
    got = spec.words([regions["out"].read_byte(i) for i in range(64)])
    want = spec.compress(spec.words(cv_bytes), spec.words(block_bytes),
                         counter, ZeroExt(24, block_len), ZeroExt(24, flags))
    for i, (g, w) in enumerate(zip(got, want)):
        if not same(g, w, timeout_ms=timeout_ms):
            raise Unproved(f"output word {i} differs from the specification")
    return len(code)


def _init_abi_state(m):
    for i in range(12):
        m.x[f"s{i}"] = BitVec(f"s{i}_in", 64)
    m.x["gp"] = BitVec("gp_in", 64)
    m.x["tp"] = BitVec("tp_in", 64)
    saved = {f"s{i}": m.x[f"s{i}"] for i in range(12)}
    saved["gp"] = m.x["gp"]
    saved["tp"] = m.x["tp"]
    for r in ("a6", "a7", "t0", "t1", "t2", "t3", "t4", "t5", "t6"):
        m.x[r] = BitVec(f"{r}_in", 64)
    return saved, m.x["sp"]


def _check_abi_preserved(m, saved, sp0, timeout_ms=120_000):
    if not (isinstance(m.x["sp"], Ptr) and m.x["sp"].region == "stack" and m.x["sp"].offset == sp0.offset):
        raise Unproved(f"sp not restored: {m.x['sp']!r} vs {sp0!r}")
    if not (isinstance(m.x["ra"], Ptr) and m.x["ra"].region == "return" and m.x["ra"].offset == 0):
        raise Unproved("ra changed")
    for name, val in saved.items():
        if not same(m.x[name], val, timeout_ms=timeout_ms):
            raise Unproved(f"callee-saved {name} changed")


def _load_rvv_symbol(obj, name):
    syms = riscv64.symbols(obj)
    for sym in (name, f"{name}_end"):
        if sym not in syms:
            raise Unproved(f"symbol {sym} not found in the assembled RVV kernel")
    entry, stop = syms[name], syms[f"{name}_end"]
    if not entry < stop:
        raise Unproved(f"{name}: end ({stop:#x}) is not after entry ({entry:#x})")
    code = riscv64.disassemble(obj, entry, stop, mattr=RVV_MATTR)
    if not code:
        raise Unproved(f"{name}: no instructions disassembled")
    return entry, code


def _read_u32_le(region, off):
    return spec.words([region.read_byte(off + i) for i in range(4)])[0]


def prove_rvv_vlenb(obj, vlen, timeout_ms=120_000):
    entry, code = _load_rvv_symbol(obj, "blake3_servil_rvv_vlenb")
    regions = {
        "stack": Region("stack", STACK, True, None),
        "return": Region("return", 0, False, None),
    }
    m = Machine(code, regions, vlen=vlen)
    saved, sp0 = _init_abi_state(m)
    riscv64.run(m, entry)
    _check_abi_preserved(m, saved, sp0, timeout_ms=timeout_ms)
    if not same(m.x["a0"], BitVecVal(vlen // 8, 64), timeout_ms=timeout_ms):
        raise Unproved(f"vlenb returned {m.x['a0']}, expected {vlen // 8}")
    return len(code)


def prove_compress_rvv(obj, name, vlen, vl, timeout_ms=120_000):
    entry, code = _load_rvv_symbol(obj, name)
    vlmax = vlen // 32
    fail_expected = (vl == 0) or (vl > vlmax)

    if fail_expected:
        # Strict no-touch regions: read-only with initial=None so any read or write raises Unproved.
        regions = {
            "cv": Region("cv", 8 * ROW_STRIDE, False, None),
            "msg": Region("msg", 16 * ROW_STRIDE, False, None),
            "meta": Region("meta", 4 * ROW_STRIDE, False, None),
            "stack": Region("stack", STACK, True, None),
            "return": Region("return", 0, False, None),
        }
        m = Machine(code, regions, vlen=vlen)
        saved, sp0 = _init_abi_state(m)
        m.x["a0"] = Ptr("cv", 0)
        m.x["a1"] = Ptr("msg", 0)
        m.x["a2"] = Ptr("meta", 0)
        m.x["a3"] = BitVecVal(vl, 64)
        riscv64.run(m, entry)
        _check_abi_preserved(m, saved, sp0, timeout_ms=timeout_ms)
        if not same(m.x["a0"], BitVecVal(0, 64), timeout_ms=timeout_ms):
            raise Unproved(f"{name}: expected fail return 0 for vlen={vlen} vl={vl}, got {m.x['a0']}")
        for rname in ("cv", "msg", "meta"):
            if regions[rname].bytes:
                raise Unproved(f"{name}: wrote {rname} on fail-closed path (vl={vl})")
        return len(code)

    cv_bytes = [[BitVec(f"cv_{l}_{b}", 8) for b in range(32)] for l in range(vl)]
    msg_bytes = [[BitVec(f"msg_{l}_{b}", 8) for b in range(64)] for l in range(vl)]
    ctrs = [BitVec(f"ctr_{l}", 64) for l in range(vl)]
    blens = [BitVec(f"blen_{l}", 8) for l in range(vl)]
    flags = [BitVec(f"flags_{l}", 8) for l in range(vl)]

    def cv_init(o):
        row, col = divmod(o, ROW_STRIDE)
        lane, b = divmod(col, 4)
        if lane >= vl:
            raise Unproved(f"read of inactive cv lane {lane} (vl={vl})")
        return cv_bytes[lane][4 * row + b]

    def msg_init(o):
        row, col = divmod(o, ROW_STRIDE)
        lane, b = divmod(col, 4)
        if lane >= vl:
            raise Unproved(f"read of inactive msg lane {lane} (vl={vl})")
        return msg_bytes[lane][4 * row + b]

    def meta_init(o):
        row, col = divmod(o, ROW_STRIDE)
        lane, b = divmod(col, 4)
        if lane >= vl:
            raise Unproved(f"read of inactive meta lane {lane} (vl={vl})")
        if row == 0:
            w = Extract(31, 0, ctrs[lane])
        elif row == 1:
            w = Extract(63, 32, ctrs[lane])
        elif row == 2:
            w = ZeroExt(24, blens[lane])
        else:
            w = ZeroExt(24, flags[lane])
        return Extract(8 * b + 7, 8 * b, w)

    regions = {
        "cv": Region("cv", 8 * ROW_STRIDE, True, cv_init),
        "msg": Region("msg", 16 * ROW_STRIDE, False, msg_init),
        "meta": Region("meta", 4 * ROW_STRIDE, False, meta_init),
        "stack": Region("stack", STACK, True, None),
        "return": Region("return", 0, False, None),
    }
    m = Machine(code, regions, vlen=vlen)
    saved, sp0 = _init_abi_state(m)
    m.x["a0"] = Ptr("cv", 0)
    m.x["a1"] = Ptr("msg", 0)
    m.x["a2"] = Ptr("meta", 0)
    m.x["a3"] = BitVecVal(vl, 64)
    riscv64.run(m, entry)
    _check_abi_preserved(m, saved, sp0, timeout_ms=timeout_ms)
    if not same(m.x["a0"], BitVecVal(vl, 64), timeout_ms=timeout_ms):
        raise Unproved(f"{name}: expected return {vl}, got {m.x['a0']}")

    # Explicit write-set postconditions: read-only inputs untouched, and `cv` writes
    # cover exactly rows 0..8, active lanes 0..vl (inactive lanes [vl..16) untouched).
    for rname in ("msg", "meta"):
        if regions[rname].bytes:
            raise Unproved(f"{name}: read-only region {rname} was modified")
    want_cv_offsets = {row * ROW_STRIDE + b for row in range(8) for b in range(4 * vl)}
    if set(regions["cv"].bytes.keys()) != want_cv_offsets:
        raise Unproved(f"{name}: cv written byte set differs from exact active lanes 0..{vl}")

    for l in range(vl):
        want = spec.compress(
            spec.words(cv_bytes[l]),
            spec.words(msg_bytes[l]),
            ctrs[l],
            ZeroExt(24, blens[l]),
            ZeroExt(24, flags[l]),
        )[:8]
        for w_idx in range(8):
            got = _read_u32_le(regions["cv"], w_idx * ROW_STRIDE + 4 * l)
            if not same(got, want[w_idx], timeout_ms=timeout_ms):
                raise Unproved(f"{name}: vlen={vlen} vl={vl} lane={l} word={w_idx} differs from spec")
    return len(code)


def main():
    t0 = time.time()
    obj = riscv64.assemble(os.path.join(ROOT_DIR, "c/blake3_scalar_riscv64.S"))
    n = prove_compress16(obj)
    print(f"prove_riscv: compress16 proved ({n} instructions, {time.time() - t0:.1f}s)")

    rvv_obj = riscv64.assemble(os.path.join(ROOT_DIR, "c/blake3_rvv_riscv64.S"))
    for vlen in (128, 256):
        n_v = prove_rvv_vlenb(rvv_obj, vlen)
    print(f"prove_riscv: rvv_vlenb proved ({n_v} instructions, vlen=128,256)")

    for name in ("blake3_servil_compress_rvv_zve32x", "blake3_servil_compress_rvv_zvkb"):
        ts = time.time()
        cases = [(128, 0), (128, 5), (128, 3), (128, 4), (256, 0), (256, 9), (256, 5), (256, 8)]
        for vlen, vl in cases:
            n_k = prove_compress_rvv(rvv_obj, name, vlen, vl)
        print(f"prove_riscv: {name} proved ({n_k} instructions, {len(cases)} vlen/vl cases, {time.time() - ts:.1f}s)")


if __name__ == "__main__":
    main()
