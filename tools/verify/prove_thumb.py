"""Prove the Arm Cortex-M Tier 2 scalar kernel c/blake3_scalar_thumbv8m.S
equal to BLAKE3's compression function, for every input, counter,
block length, and flags (#616).

    python3 tools/verify/prove_thumb.py

Assembles c/blake3_scalar_thumbv8m.S for thumbv8m.main-none-eabi, disassembles
the exact ELF instructions, and runs them symbolically (thumb.py). Checks:
  - all 16 output words equal BLAKE3's Lean specification (lean_spec.py);
  - every memory access stays inside contracted buffers and stack frame;
  - every 4-byte load/store is strictly 4-byte aligned (and `block` is marked
    align=1 so any unaligned word load fails, proving CCR.UNALIGN_TRP=1 safety);
  - 32-bit AAPCS calling convention preserved (sp restored and 8-byte aligned;
    r4-r11 unchanged; returned via pop {r4-r11, pc} to original lr).
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from z3 import BitVec, BitVecVal, Concat, Extract, Solver, ZeroExt, unsat

import lean_spec as spec
import thumb
from thumb import Machine, Ptr, Region, Unproved

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STACK = 1 << 12  # 4 KiB stack (8-byte aligned)


def same(a, b):
    import canon
    if a.eq(b):
        return True
    if canon.canon(a) == canon.canon(b):
        return True
    s = Solver()
    s.set("timeout", 5_000)
    s.add(a != b)
    return s.check() == unsat


def _load_kernel(obj, name, mcpu="cortex-m33"):
    syms = thumb.symbols_with_sections(obj)
    expected_sec = f".text.{name}"
    for sym in (name, f"{name}_end"):
        if sym not in syms:
            raise Unproved(f"symbol {sym} not found in assembled kernel")
        if syms[sym][1] != expected_sec:
            raise Unproved(f"symbol {sym} is in section {syms[sym][1]!r}, expected {expected_sec!r}")
    entry = syms[name][0]
    stop = syms[f"{name}_end"][0]
    if not entry < stop:
        raise Unproved(f"{name} end ({stop:#x}) is not after entry ({entry:#x})")
    code = thumb.disassemble(obj, entry, stop, mcpu=mcpu, section=expected_sec)
    if not code:
        raise Unproved(f"no instructions disassembled for {name}")
    return entry, code


def _seed_abi(m, tag):
    saved = {}
    for i in range(4, 12):
        v = BitVec(f"{tag}_r{i}", 32)
        m.r[f"r{i}"] = v
        saved[f"r{i}"] = v
    # Caller-saved r12 seeded symbolically so uninitialized reads fail proof.
    m.r["r12"] = BitVec(f"{tag}_r12", 32)
    sp0 = m.r["sp"]
    if sp0.offset % 8 != 0:
        raise Unproved(f"initial sp not 8-byte aligned in {tag}: {sp0!r}")
    return sp0, saved


def _check_abi(m, sp0, saved, label):
    if not (isinstance(m.r["sp"], Ptr) and m.r["sp"].region == "stack" and m.r["sp"].offset == sp0.offset):
        raise Unproved(f"sp not restored in {label}: {m.r['sp']!r} vs {sp0!r}")
    for rname, val in saved.items():
        if not same(m.r[rname], val):
            raise Unproved(f"callee-saved {rname} changed in {label}")


def prove_compress16(obj):
    entry, code = _load_kernel(obj, "blake3_servil_compress16a_thumbv8m")

    cv_bytes = [BitVec(f"cv{i}", 8) for i in range(32)]
    block_bytes = [BitVec(f"in{i}", 8) for i in range(64)]
    counter = BitVec("counter", 64)
    block_len = BitVec("block_len", 8)
    flags = BitVec("flags", 8)

    # meta = [counter_lo, counter_hi, block_len, flags] as 16 little-endian bytes.
    meta_words = [
        Extract(31, 0, counter),
        Extract(63, 32, counter),
        ZeroExt(24, block_len),
        ZeroExt(24, flags),
    ]
    meta_bytes = []
    for w in meta_words:
        for b in range(4):
            meta_bytes.append(Extract(8 * b + 7, 8 * b, w))

    regions = {
        "cv": Region("cv", 32, False, lambda o: cv_bytes[o], align=4),
        # align=4 proves every 4-byte word load on `block` is strictly 4-byte
        # aligned (Rust copies unaligned inputs before calling, preserving CCR.UNALIGN_TRP=1).
        "block": Region("block", 64, False, lambda o: block_bytes[o], align=4),
        "meta": Region("meta", 16, False, lambda o: meta_bytes[o], align=4),
        "out": Region("out", 64, True, None, align=4),
        "stack": Region("stack", STACK, True, None, align=8),
        "return": Region("return", 0, False, None, align=4),
    }
    m = Machine(code, regions, allow_mve=False)
    sp0, saved = _seed_abi(m, "c16")

    m.r["r0"] = Ptr("cv", 0)
    m.r["r1"] = Ptr("block", 0)
    m.r["r2"] = Ptr("meta", 0)
    m.r["r3"] = Ptr("out", 0)

    thumb.run(m, entry)
    _check_abi(m, sp0, saved, "compress16a")

    # All 16 output words must equal BLAKE3's Lean specification.
    got = spec.words([regions["out"].read_byte(i) for i in range(64)])
    want = spec.compress(
        spec.words(cv_bytes),
        spec.words(block_bytes),
        counter,
        ZeroExt(24, block_len),
        ZeroExt(24, flags),
    )
    for i, (g, w) in enumerate(zip(got, want)):
        if not same(g, w):
            raise Unproved(f"output word {i} differs from BLAKE3 Lean specification")
    return len(code)


def prove_compress4_mve(obj, name="blake3_servil_compress4_mve", active_words=16, out_words=8):
    entry, code = _load_kernel(obj, name, mcpu="cortex-m55")

    # 4 independent symbolic lanes: each lane has its own CV, active_words block
    # (trailing words == 0), 64-bit counter, 8-bit block_len, and 8-bit flags.
    tag = f"{name}_w{active_words}_o{out_words}"
    cv_lanes = [[BitVec(f"{tag}_cv_l{l}_w{w}", 32) for w in range(8)] for l in range(4)]
    msg_lanes = [[BitVec(f"{tag}_msg_l{l}_w{w}", 32) for w in range(active_words)] for l in range(4)]
    counters = [BitVec(f"{tag}_cnt_l{l}", 64) for l in range(4)]
    block_lens = [BitVec(f"{tag}_blen_l{l}", 8) for l in range(4)]
    flags_list = [BitVec(f"{tag}_flags_l{l}", 8) for l in range(4)]

    def pack_transposed(rows):
        out_bytes = []
        for row in rows:
            for w in row:
                for b in range(4):
                    out_bytes.append(Extract(8 * b + 7, 8 * b, w))
        return out_bytes

    cv4_init_bytes = pack_transposed([[cv_lanes[l][w] for l in range(4)] for w in range(8)])
    cv4_bytes = cv4_init_bytes + [BitVecVal(0, 8)] * (16 * (out_words - 8))
    msg4_bytes = pack_transposed([[msg_lanes[l][w] for l in range(4)] for w in range(active_words)])
    meta4_bytes = pack_transposed([
        [Extract(31, 0, counters[l]) for l in range(4)],
        [Extract(63, 32, counters[l]) for l in range(4)],
        [ZeroExt(24, block_lens[l]) for l in range(4)],
        [ZeroExt(24, flags_list[l]) for l in range(4)],
    ])

    regions = {
        "cv4": Region("cv4", 16 * out_words, True, lambda o: cv4_bytes[o] if o < len(cv4_init_bytes) else None, align=4),
        "msg4": Region("msg4", 16 * active_words, False, lambda o: msg4_bytes[o], align=4),
        "meta4": Region("meta4", 64, False, lambda o: meta4_bytes[o], align=4),
        "stack": Region("stack", STACK, True, None, align=8),
        "return": Region("return", 0, False, None, align=4),
    }
    m = Machine(code, regions)
    sp0, saved_r = _seed_abi(m, tag)
    m.r["r3"] = BitVec(f"{tag}_r3_in", 32)
    for q in range(4):
        m.set_q(f"q{q}", [BitVec(f"{tag}_q{q}_l{l}_in", 32) for l in range(4)])
    saved_q = {}
    for q in range(4, 8):
        lanes = [BitVec(f"{tag}_q{q}_l{l}_in", 32) for l in range(4)]
        m.set_q(f"q{q}", lanes)
        saved_q[f"q{q}"] = lanes

    m.r["r0"] = Ptr("cv4", 0)
    m.r["r1"] = Ptr("msg4", 0)
    m.r["r2"] = Ptr("meta4", 0)

    thumb.run(m, entry)

    _check_abi(m, sp0, saved_r, tag)
    for qname, lanes in saved_q.items():
        for l, (g, w) in enumerate(zip(m.qreg(qname), lanes)):
            if not same(g, w):
                raise Unproved(f"callee-saved {qname}[{l}] changed in {tag}")

    zero_tail = [BitVecVal(0, 32)] * (16 - active_words)
    for l in range(4):
        want = spec.compress(
            cv_lanes[l],
            msg_lanes[l] + zero_tail,
            counters[l],
            ZeroExt(24, block_lens[l]),
            ZeroExt(24, flags_list[l]),
        )[:out_words]
        for w in range(out_words):
            off = 16 * w + 4 * l
            got_w = Concat(*reversed([regions["cv4"].read_byte(off + b) for b in range(4)]))
            if not same(got_w, want[w]):
                raise Unproved(f"{tag} lane {l} output word {w} differs from BLAKE3 Lean specification")
    return len(code)


def prove_compress8(obj, name, active_words):
    entry, code = _load_kernel(obj, name)
    nbytes = 4 * active_words
    tag = f"w{nbytes}"

    cv_bytes = [BitVec(f"cv_{tag}_{i}", 8) for i in range(32)]
    msg_bytes = [BitVec(f"m_{tag}_{i}", 8) for i in range(nbytes)]
    full_block = msg_bytes + [BitVecVal(0, 8)] * (64 - nbytes)
    counter = BitVec(f"counter_{tag}", 64)
    block_len = BitVec(f"block_len_{tag}", 8)
    flags = BitVec(f"flags_{tag}", 8)

    meta_words = [
        Extract(31, 0, counter),
        Extract(63, 32, counter),
        ZeroExt(24, block_len),
        ZeroExt(24, flags),
    ]
    meta_bytes = []
    for w in meta_words:
        for b in range(4):
            meta_bytes.append(Extract(8 * b + 7, 8 * b, w))

    regions = {
        "cv": Region("cv", 32, True, lambda o: cv_bytes[o], align=4),
        "msg": Region("msg", nbytes, False, lambda o: msg_bytes[o], align=4),
        "meta": Region("meta", 16, False, lambda o: meta_bytes[o], align=4),
        "stack": Region("stack", STACK, True, None, align=8),
        "return": Region("return", 0, False, None, align=4),
    }
    m = Machine(code, regions, allow_mve=False)
    sp0, saved = _seed_abi(m, tag)

    m.r["r0"] = Ptr("cv", 0)
    m.r["r1"] = Ptr("msg", 0)
    m.r["r2"] = Ptr("meta", 0)

    thumb.run(m, entry)
    _check_abi(m, sp0, saved, tag)

    got = spec.words([regions["cv"].read_byte(i) for i in range(32)])
    want = spec.compress(
        spec.words(cv_bytes),
        spec.words(full_block),
        counter,
        ZeroExt(24, block_len),
        ZeroExt(24, flags),
    )[:8]
    for i, (g, w) in enumerate(zip(got, want)):
        if not same(g, w):
            raise Unproved(f"w36 output word {i} differs from BLAKE3 Lean specification")
    return len(code)


def prove_unpack16(obj):
    entry, code = _load_kernel(obj, "blake3_servil_unpack16_thumbv8m")
    src_bytes = [BitVec(f"u_src{i}", 8) for i in range(64)]
    regions = {
        # align=1 enforces byte-only loads (ldrb.w), proving CCR.UNALIGN_TRP=1 safety!
        "src": Region("src", 64, False, lambda o: src_bytes[o], align=1),
        "dst": Region("dst", 64, True, None, align=4),
        "stack": Region("stack", STACK, True, None, align=8),
        "return": Region("return", 0, False, None, align=4),
    }
    m = Machine(code, regions, allow_mve=False)
    sp0, saved = _seed_abi(m, "unpack16")
    m.r["r0"] = Ptr("src", 0)
    m.r["r1"] = Ptr("dst", 0)
    thumb.run(m, entry)
    _check_abi(m, sp0, saved, "unpack16")
    for i in range(64):
        if not same(regions["dst"].read_byte(i), src_bytes[i]):
            raise Unproved(f"unpack16 byte {i} differs")
    return len(code)


def prove_mve_xof_control():
    """Planted-fault control: verify `prove_compress4_mve(..., out_words=16)`
    rejects a kernel that drops the upper-half CV XOR (`vstrw q1` instead of
    `veor q0, q0, q1; vstrw q0`)."""
    import tempfile
    src_text = open(os.path.join(ROOT_DIR, "c", "blake3_mve_thumbv8m.S")).read()
    marker = "blake3_servil_compress4_xof_mve:"
    assert marker in src_text
    head, tail = src_text.split(marker, 1)
    old = "    veor q0, q0, q1\n    vstrw.32 q0, [r0, #128]"
    new = "    veor q0, q0, q1\n    vstrw.32 q1, [r0, #128]"
    assert old in tail, "compress4_xof_mve upper-half XOR pattern not found"
    mut_path = os.path.join(tempfile.mkdtemp(), "bad_mve_xof.S")
    open(mut_path, "w").write(head + marker + tail.replace(old, new, 1))
    bad_obj = thumb.assemble(mut_path, mcpu="cortex-m55")
    try:
        prove_compress4_mve(bad_obj, "blake3_servil_compress4_xof_mve", active_words=16, out_words=16)
    except Unproved:
        return
    raise AssertionError("planted fault in blake3_servil_compress4_xof_mve unexpectedly passed prove_compress4_mve!")


def main():
    t0 = time.time()
    obj_scalar = thumb.assemble(os.path.join(ROOT_DIR, "c/blake3_scalar_thumbv8m.S"), mcpu="cortex-m33")
    n_scalar = prove_compress16(obj_scalar)
    t1 = time.time()
    print(f"prove_thumb: compress16a proved ({n_scalar} instructions, {t1 - t0:.1f}s)")

    for name, nw in (
        ("blake3_servil_compress8_w16a_thumbv8m", 4),
        ("blake3_servil_compress8_w36a_thumbv8m", 9),
        ("blake3_servil_compress8_w48a_thumbv8m", 12),
        ("blake3_servil_compress8_w64a_thumbv8m", 16),
    ):
        ts = time.time()
        n_w = prove_compress8(obj_scalar, name, active_words=nw)
        print(f"prove_thumb: {name} proved ({n_w} instructions, {time.time() - ts:.1f}s)")
    t2 = time.time()

    n_unpack = prove_unpack16(obj_scalar)
    t3 = time.time()
    print(f"prove_thumb: unpack16 proved ({n_unpack} instructions, align=1, {t3 - t2:.1f}s)")

    obj_mve = thumb.assemble(os.path.join(ROOT_DIR, "c/blake3_mve_thumbv8m.S"), mcpu="cortex-m55")
    for name, nw, ow in (
        ("blake3_servil_compress4_mve", 16, 8),
        ("blake3_servil_compress4_xof_mve", 16, 16),
        ("blake3_servil_compress4_w4_mve", 4, 8),
        ("blake3_servil_compress4_w8_mve", 8, 8),
        ("blake3_servil_compress4_w12_mve", 12, 8),
    ):
        ts = time.time()
        n_m = prove_compress4_mve(obj_mve, name, active_words=nw, out_words=ow)
        print(f"prove_thumb: {name} proved ({n_m} instructions, 4 lanes, out={ow}, {time.time() - ts:.1f}s)")
    ts = time.time()
    prove_mve_xof_control()
    print(f"prove_thumb: compress4_xof_mve planted-fault control rejected ({time.time() - ts:.1f}s)")


if __name__ == "__main__":
    main()
