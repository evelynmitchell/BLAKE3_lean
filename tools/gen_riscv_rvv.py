#!/usr/bin/env python3
"""Generate c/blake3_rvv_riscv64.S: RISC-V Tier 2 RVV 1.0 (Zve32x + optional
Zvkb) multi-lane BLAKE3 compression kernels (#631).

Pure 32-bit integer vectors (Zve32x, SEW=32, LMUL=1, zero floating-point
vector instructions) — vector-length agnostic across VLEN >= 128 (4 lanes at
VLEN=128, 8 lanes at VLEN=256, up to 16 lanes at VLEN>=512).

Three functions (all zero-stack, zero-callee-saved, concrete instructions only,
no assembler-dependent `li` pseudo-op):

1. size_t blake3_servil_rvv_vlenb(void);
   Returns hardware VLEN in bytes (`csrr a0, vlenb`).

2. size_t blake3_servil_compress_rvv_zve32x(
       uint32_t *cv_soa, const uint32_t *msg_soa,
       const uint32_t *meta_soa, size_t vl);
3. size_t blake3_servil_compress_rvv_zvkb(...);
   Compresses `vl` independent 64-byte blocks in parallel. Each SoA buffer has
   fixed 64-byte (16 x u32) row stride: `cv_soa` is 8 rows (in/out), `msg_soa`
   is 16 rows (read-only), `meta_soa` is 4 rows (`[ctr_lo, ctr_hi, blen, flags]`,
   read-only). Fail-closed: if `vl == 0` or `vl > VLEN/32`, returns 0 without
   accessing memory; otherwise updates `cv_soa[0..8][0..vl]` and returns `vl`.
"""

PERM = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8]
IV = [0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A]
COLS = [(0, 4, 8, 12), (1, 5, 9, 13), (2, 6, 10, 14), (3, 7, 11, 15)]
DIAGS = [(0, 5, 10, 15), (1, 6, 11, 12), (2, 7, 8, 13), (3, 4, 9, 14)]
ROW_STRIDE = 64  # 16 u32 lanes per SoA row


def emit_const32(out, reg, val):
    """Emit concrete RV64I `lui` + `addiw` loading sign-extended 32-bit `val`
    into `reg`, avoiding assembler-dependent `li` pseudo-op expansion (#633)."""
    lo = val & 0xFFF
    if lo >= 0x800:
        lo -= 0x1000
    hi = ((val - lo) >> 12) & 0xFFFFF
    out.append(f"        lui {reg}, 0x{hi:x}")
    if lo != 0:
        lo_s = f"-0x{-lo:x}" if lo < 0 else f"0x{lo:x}"
        out.append(f"        addiw {reg}, {reg}, {lo_s}")


def schedules():
    sched = [list(range(16))]
    for _ in range(6):
        prev = sched[-1]
        sched.append([prev[PERM[i]] for i in range(16)])
    return sched


def emit_rot32(out, vreg, n, zvkb):
    if zvkb:
        out.append(f"        vror.vi {vreg}, {vreg}, {n}")
    else:
        out.append(f"        vsrl.vi v31, {vreg}, {n}")
        out.append(f"        vsll.vi {vreg}, {vreg}, {32 - n}")
        out.append(f"        vor.vv {vreg}, {vreg}, v31")


def emit_add_msg(out, va, m_idx, zvkb, active_words, m15_ptr_reg=None):
    if m_idx >= active_words:
        return
    if m_idx == 15 and not zvkb:
        assert m15_ptr_reg is not None
        out.append(f"        vle32.v v31, ({m15_ptr_reg})")
        out.append(f"        vadd.vv {va}, {va}, v31")
    else:
        out.append(f"        vadd.vv {va}, {va}, v{16 + m_idx}")


def emit_g(out, a, b, c, d, mx, my, zvkb, active_words, m15_ptr_reg=None):
    va, vb, vc, vd = f"v{a}", f"v{b}", f"v{c}", f"v{d}"
    out.append(f"        vadd.vv {va}, {va}, {vb}")
    emit_add_msg(out, va, mx, zvkb, active_words, m15_ptr_reg)
    out.append(f"        vxor.vv {vd}, {vd}, {va}")
    emit_rot32(out, vd, 16, zvkb)
    out.append(f"        vadd.vv {vc}, {vc}, {vd}")
    out.append(f"        vxor.vv {vb}, {vb}, {vc}")
    emit_rot32(out, vb, 12, zvkb)
    out.append(f"        vadd.vv {va}, {va}, {vb}")
    emit_add_msg(out, va, my, zvkb, active_words, m15_ptr_reg)
    out.append(f"        vxor.vv {vd}, {vd}, {va}")
    emit_rot32(out, vd, 8, zvkb)
    out.append(f"        vadd.vv {vc}, {vc}, {vd}")
    out.append(f"        vxor.vv {vb}, {vb}, {vc}")
    emit_rot32(out, vb, 7, zvkb)


def emit_vlenb(out):
    name = "blake3_servil_rvv_vlenb"
    out.append(".option push")
    out.append(".option norvc")
    out.append(".option norelax")
    out.append(".option arch, +zve32x")
    out.append(f".global {name}")
    out.append(f".global _{name}")
    out.append(f".global {name}_end")
    out.append(f".global _{name}_end")
    out.append(f"{name}:")
    out.append(f"_{name}:")
    out.append("        csrr a0, vlenb")
    out.append("        ret")
    out.append(f"{name}_end:")
    out.append(f"_{name}_end:")
    out.append(".option pop")
    out.append("")


def emit_compress(out, zvkb):
    suffix = "zvkb" if zvkb else "zve32x"
    name = f"blake3_servil_compress_rvv_{suffix}"
    arch = "+zve32x, +zvkb" if zvkb else "+zve32x"
    fail_lbl = f".L_{name}_fail"
    ok_lbl = f".L_{name}_ok"

    out.append(".option push")
    out.append(".option norvc")
    out.append(".option norelax")
    out.append(f".option arch, {arch}")
    out.append(f".global {name}")
    out.append(f".global _{name}")
    out.append(f".global {name}_end")
    out.append(f".global _{name}_end")
    out.append(f"{name}:")
    out.append(f"_{name}:")
    # Fail-closed VLA guard placed locally (< 16 B) so branches never relax
    # across LLVM versions: require 1 <= a3 <= VLMAX (VLEN/32).
    out.append("        vsetvli t0, a3, e32, m1, ta, ma")
    out.append(f"        beq t0, zero, {fail_lbl}")
    out.append(f"        beq t0, a3, {ok_lbl}")
    out.append(f"{fail_lbl}:")
    out.append("        addi a0, zero, 0")
    out.append("        ret")
    out.append(f"{ok_lbl}:")
    # Load chaining values cv_soa[0..8] -> v0..v7.
    out.append("        addi t1, a0, 0")
    for i in range(8):
        out.append(f"        vle32.v v{i}, (t1)")
        if i < 7:
            out.append(f"        addi t1, t1, {ROW_STRIDE}")
    # Load IV[0..4] -> v8..v11.
    for i in range(4):
        emit_const32(out, "t2", IV[i])
        out.append(f"        vmv.v.x v{8 + i}, t2")
    # Load meta_soa[0..4] -> v12..v15.
    out.append("        addi t1, a2, 0")
    for i in range(4):
        out.append(f"        vle32.v v{12 + i}, (t1)")
        if i < 3:
            out.append(f"        addi t1, t1, {ROW_STRIDE}")
    # Load msg_soa[0..15] -> v16..v30 (and v31 for Zvkb; for Zve32x t1 stays at &msg_soa[15]).
    out.append("        addi t1, a1, 0")
    for i in range(15):
        out.append(f"        vle32.v v{16 + i}, (t1)")
        out.append(f"        addi t1, t1, {ROW_STRIDE}")
    if zvkb:
        out.append("        vle32.v v31, (t1)")
    # Seven rounds.
    sched = schedules()
    for r in range(7):
        s = sched[r]
        for (a, b, c, d), (mx, my) in zip(COLS, [(s[0], s[1]), (s[2], s[3]), (s[4], s[5]), (s[6], s[7])]):
            emit_g(out, a, b, c, d, mx, my, zvkb=zvkb, active_words=16, m15_ptr_reg="t1")
        for (a, b, c, d), (mx, my) in zip(DIAGS, [(s[8], s[9]), (s[10], s[11]), (s[12], s[13]), (s[14], s[15])]):
            emit_g(out, a, b, c, d, mx, my, zvkb=zvkb, active_words=16, m15_ptr_reg="t1")
    # Output cv_soa[i] = v[i] ^ v[i+8] for i in 0..8.
    out.append("        addi t1, a0, 0")
    for i in range(8):
        out.append(f"        vxor.vv v{i}, v{i}, v{8 + i}")
        out.append(f"        vse32.v v{i}, (t1)")
        if i < 7:
            out.append(f"        addi t1, t1, {ROW_STRIDE}")
    out.append("        addi a0, t0, 0")
    out.append("        ret")
    out.append(f"{name}_end:")
    out.append(f"_{name}_end:")
    out.append(".option pop")
    out.append("")


def main():
    out = [
        "// RISC-V Tier 2 RVV 1.0 (Zve32x + optional Zvkb) multi-lane BLAKE3",
        "// compression kernels (#631).",
        "// Generated by tools/gen_riscv_rvv.py; edit the generator, not this file.",
        "",
        ".text",
        "",
    ]
    emit_vlenb(out)
    emit_compress(out, zvkb=False)
    emit_compress(out, zvkb=True)
    print("\n".join(out))


if __name__ == "__main__":
    main()
