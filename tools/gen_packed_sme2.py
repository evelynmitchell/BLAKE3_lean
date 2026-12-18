#!/usr/bin/env python3
"""Generate direct-load AArch64 SME2 (SVL=512-bit, 16 lanes/group) kernels for
Packed<16>, Packed<32>, and Packed<64> (#501, #639).

AArch64 ABI:
  fn(input: *const u8, key: *const u32, flags: u32, out: *mut u8, groups: u64) -> u64
     x0                x1               w2          x3            x4
Returns SVL in 32-bit lanes (16 on Apple M4/M6; does work only when == 16 and groups > 0).
Zero 8 KiB stack buffer, zero pointer table, persistent key in ZA3.S and IV in ZA2.S,
contiguous predicated ld1w directly into ZA0.S pipelined inside rounds 0..3,
and all zero-word message adds omitted at generation time.
"""
IV = [0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A]
SCHEDULE = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8],
    [3, 4, 10, 12, 13, 2, 7, 14, 6, 5, 9, 0, 11, 15, 8, 1],
    [10, 7, 12, 9, 14, 3, 13, 15, 4, 0, 11, 2, 5, 8, 1, 6],
    [12, 13, 9, 11, 15, 10, 14, 8, 7, 2, 5, 3, 0, 1, 6, 4],
    [9, 14, 11, 5, 8, 12, 15, 1, 13, 3, 0, 10, 2, 6, 4, 7],
    [11, 15, 5, 0, 1, 9, 8, 6, 14, 10, 2, 12, 3, 4, 7, 13],
]
COLS = [(0, 4, 8, 12), (1, 5, 9, 13), (2, 6, 10, 14), (3, 7, 11, 15)]
DIAGS = [(0, 5, 10, 15), (1, 6, 11, 12), (2, 7, 8, 13), (3, 4, 9, 14)]
ZA_SELS = ["w12", "w13", "w14", "w15"]


def emit_load_row(row_idx, nbytes):
    sel = ZA_SELS[row_idx // 4]
    sl = row_idx % 4
    off = row_idx * nbytes
    if off == 0:
        return [f"    ld1w {{ za0h.s[{sel}, {sl}] }}, p1/z, [x0]"]
    return [
        f"    add x8, x0, #{off}",
        f"    ld1w {{ za0h.s[{sel}, {sl}] }}, p1/z, [x8]",
    ]


def emit_half_round(quads, sched, base, nwords, prefetch_rows=()):
    cols = [(ai, bi, ci, di, sched[base + k], sched[base + k + 1])
            for (ai, bi, ci, di), k in zip(quads, range(0, 8, 2))]
    L = []
    e = lambda s: L.append(f"    {s}")
    for a, b, _, _, _, _ in cols:
        e(f"add z{a}.s, z{a}.s, z{b}.s")
    for a, _, _, _, mx, _ in cols:
        if mx < nwords:
            e(f"add z{a}.s, z{a}.s, z{16 + mx}.s")
    for a, _, _, d, _, _ in cols:
        e(f"xar z{d}.s, z{d}.s, z{a}.s, #16")
    for _, _, c, d, _, _ in cols:
        e(f"add z{c}.s, z{c}.s, z{d}.s")
    for _, b, c, _, _, _ in cols:
        e(f"xar z{b}.s, z{b}.s, z{c}.s, #12")
    if prefetch_rows:
        for r_idx, nb in prefetch_rows[:len(prefetch_rows) // 2]:
            L.extend(emit_load_row(r_idx, nb))
    for a, b, _, _, _, _ in cols:
        e(f"add z{a}.s, z{a}.s, z{b}.s")
    for a, _, _, _, _, my in cols:
        if my < nwords:
            e(f"add z{a}.s, z{a}.s, z{16 + my}.s")
    for a, _, _, d, _, _ in cols:
        e(f"xar z{d}.s, z{d}.s, z{a}.s, #8")
    for _, _, c, d, _, _ in cols:
        e(f"add z{c}.s, z{c}.s, z{d}.s")
    for _, b, c, _, _, _ in cols:
        e(f"xar z{b}.s, z{b}.s, z{c}.s, #7")
    if prefetch_rows:
        for r_idx, nb in prefetch_rows[len(prefetch_rows) // 2:]:
            L.extend(emit_load_row(r_idx, nb))
    return L


def emit_kernel(name, nbytes, tweak=False):
    nwords = nbytes // 4
    L = [
        f".globl _{name}",
        f".globl {name}",
        ".p2align 4",
        f"_{name}:",
        f"{name}:",
    ]
    e = lambda s: L.append(f"    {s}")

    # Check SVL == 16 lanes (64 B) and groups > 0 before touching SME state.
    e("rdsvl x8, #1")
    e("lsr x8, x8, #2")
    e("cmp x8, #16")
    e(f"b.ne L_{name}_early")
    e(f"cbz x4, L_{name}_early")

    # Respect AAPCS64 TPIDR2_EL0 reserved bytes [10..15]: if nonzero, decline
    # with 0 without touching stack, TPIDR2_EL0, or ZA so the wrapper falls
    # back to NEON.
    e("mrs x16, tpidr2_el0")
    e(f"cbz x16, L_{name}_tpidr2_ok")
    e("ldrh w15, [x16, #10]")
    e("ldr w14, [x16, #12]")
    e("orr w15, w15, w14")
    e(f"cbz w15, L_{name}_tpidr2_ok")
    e("mov x8, #0")
    e(f"b L_{name}_early")
    L.append(f"L_{name}_tpidr2_ok:")

    e("sub sp, sp, #64")
    e("stp d8, d9, [sp, #0]")
    e("stp d10, d11, [sp, #16]")
    e("stp d12, d13, [sp, #32]")
    e("stp d14, d15, [sp, #48]")

    # AAPCS64 SME private-ZA lazy-saving protocol.
    e("mrs x16, tpidr2_el0")
    e(f"cbz x16, L_{name}_za_ok")
    e("ldr x14, [x16]")
    e(f"cbz x14, L_{name}_za_clr")
    e("ldrh w15, [x16, #8]")
    e(f"cbz w15, L_{name}_za_clr")
    e("mov w12, #0")
    L.append(f"L_{name}_za_save:")
    e("str za[w12, 0], [x14]")
    e("addsvl x14, x14, #1")
    e("add w12, w12, #1")
    e("cmp w12, w15")
    e(f"b.lo L_{name}_za_save")
    L.append(f"L_{name}_za_clr:")
    e("msr tpidr2_el0, xzr")
    L.append(f"L_{name}_za_ok:")

    e("smstart sm")
    e("smstart za")

    e("ptrue p0.s")
    if nbytes > 0:
        e(f"mov x8, #{nwords}")
        e("whilelo p1.s, xzr, x8")

    e("mov w12, #0")
    e("mov w13, #4")
    e("mov w14, #8")
    e("mov w15, #12")

    # Persistent IV in ZA2 rows 0..3.
    for i in range(4):
        e(f"mov w8, #{IV[i] & 0xffff}")
        e(f"movk w8, #{IV[i] >> 16}, lsl #16")
        e(f"dup z{16 + i}.s, w8")
    e("mov za2h.s[w12, 0:3], { z16.s - z19.s }")

    # Persistent key in ZA3 rows 0..7.
    for i in range(8):
        e(f"ldr w8, [x1, #{4 * i}]")
        e(f"dup z{16 + i}.s, w8")
    e("mov za3h.s[w12, 0:3], { z16.s - z19.s }")
    e("mov za3h.s[w13, 0:3], { z20.s - z23.s }")

    if nbytes > 0:
        for r_idx in range(16):
            L.extend(emit_load_row(r_idx, nbytes))

    loop_lbl = f"L_{name}_loop"
    last_lbl = f"L_{name}_last"
    ff_lbl = f"L_{name}_ff"
    L.append(f"{loop_lbl}:")

    e("mov { z0.s - z3.s }, za3h.s[w12, 0:3]")
    e("mov { z4.s - z7.s }, za3h.s[w13, 0:3]")
    e("mov { z8.s - z11.s }, za2h.s[w12, 0:3]")
    if tweak:
        e("ld1w { z14.s }, p0/z, [x5]")
        e("add x8, x5, #64")
        e("ld1w { z15.s }, p0/z, [x8]")
        e("uzp1 z12.s, z14.s, z15.s")
        e("uzp2 z13.s, z14.s, z15.s")
        e("add x5, x5, #128")
    else:
        e("mov z12.s, #0")
        e("mov z13.s, #0")
    e(f"mov z14.s, #{nbytes}")
    e("and w8, w2, #0xff")
    e("dup z15.s, w8")

    if nwords >= 1:
        e("mov { z16.s - z19.s }, za0v.s[w12, 0:3]")
    if nwords >= 5:
        e("mov { z20.s - z23.s }, za0v.s[w13, 0:3]")
    if nwords >= 9:
        e("mov { z24.s - z27.s }, za0v.s[w14, 0:3]")
    if nwords >= 13:
        e("mov { z28.s - z31.s }, za0v.s[w15, 0:3]")

    if nbytes > 0:
        e(f"add x0, x0, #{16 * nbytes}")
        e("cmp x4, #1")
        e(f"b.eq {last_lbl}")

        row_cursor = 0
        for r in range(7):
            sched = SCHEDULE[r]
            for quads, base in ((COLS, 0), (DIAGS, 8)):
                pf = []
                if row_cursor < 16:
                    pf = [(row_cursor, nbytes), (row_cursor + 1, nbytes)]
                    row_cursor += 2
                L.extend(emit_half_round(quads, sched, base, nwords, pf))
        e(f"b {ff_lbl}")

        L.append(f"{last_lbl}:")
    for r in range(7):
        sched = SCHEDULE[r]
        for quads, base in ((COLS, 0), (DIAGS, 8)):
            L.extend(emit_half_round(quads, sched, base, nwords))

    L.append(f"{ff_lbl}:")
    for i in range(4):
        e(f"eor z{i}.d, z{i}.d, z{8 + i}.d")
    e(f"tbnz w2, #8, L_{name}_t16")
    for i in range(4, 8):
        e(f"eor z{i}.d, z{i}.d, z{8 + i}.d")

    # Mirror z0..z7 into both halves of ZA1 (cols 0..7 and 8..15), pack
    # adjacent 32-byte lanes with `ext #32`, and emit 8 full-line 64-byte
    # unmasked `st1w p0` stores (eliminating 16 partial `st1w za1h, p2` stores).
    e("mov za1v.s[w12, 0:3], { z0.s - z3.s }")
    e("mov za1v.s[w13, 0:3], { z4.s - z7.s }")
    e("mov za1v.s[w14, 0:3], { z0.s - z3.s }")
    e("mov za1v.s[w15, 0:3], { z4.s - z7.s }")
    for q, sel in enumerate(ZA_SELS):
        e(f"mov {{ z0.s - z3.s }}, za1h.s[{sel}, 0:3]")
        e("ext z0.b, z0.b, z1.b, #32")
        e("ext z2.b, z2.b, z3.b, #32")
        off0 = 128 * q
        if off0 == 0:
            e("st1w { z0.s }, p0, [x3]")
        else:
            e(f"add x8, x3, #{off0}")
            e("st1w { z0.s }, p0, [x8]")
        e(f"add x8, x3, #{off0 + 64}")
        e("st1w { z2.s }, p0, [x8]")
    e("add x3, x3, #512")
    e(f"b L_{name}_next")

    # 16-byte truncated output (256 B/group): in-register transpose z0..z3
    # into 4 full-line 64-byte `st1w p0` stores (zero ZA tile traffic).
    L.append(f"L_{name}_t16:")
    e("zip1 z4.s, z0.s, z1.s")
    e("zip2 z5.s, z0.s, z1.s")
    e("zip1 z6.s, z2.s, z3.s")
    e("zip2 z7.s, z2.s, z3.s")
    e("zip1 z0.d, z4.d, z6.d")
    e("zip2 z1.d, z4.d, z6.d")
    e("zip1 z2.d, z5.d, z7.d")
    e("zip2 z3.d, z5.d, z7.d")
    e("st1w { z0.s }, p0, [x3]")
    e("add x8, x3, #64")
    e("st1w { z1.s }, p0, [x8]")
    e("add x8, x3, #128")
    e("st1w { z2.s }, p0, [x8]")
    e("add x8, x3, #192")
    e("st1w { z3.s }, p0, [x8]")
    e("add x3, x3, #256")

    L.append(f"L_{name}_next:")
    e("subs x4, x4, #1")
    e(f"b.ne {loop_lbl}")

    e("mov x0, #16")
    e("smstop za")
    e("smstop sm")
    e("ldp d8, d9, [sp, #0]")
    e("ldp d10, d11, [sp, #16]")
    e("ldp d12, d13, [sp, #32]")
    e("ldp d14, d15, [sp, #48]")
    e("add sp, sp, #64")
    e("ret")

    L.append(f"L_{name}_early:")
    e("mov x0, x8")
    e("ret")
    L.append(f".globl _{name}_end")
    L.append(f".globl {name}_end")
    L.append(f"_{name}_end:")
    L.append(f"{name}_end:")
    return "\n".join(L)


def interleave(a, b):
    if not b:
        return list(a)
    if not a:
        return list(b)
    out, j = [], 0
    for i, ins in enumerate(a):
        out.append(ins)
        target = (i + 1) * len(b) // len(a)
        while j < target:
            out.append(b[j])
            j += 1
    out += b[j:]
    return out


def emit_tpidr2_and_za_save(L, name, decline_lbl, decline_val, save_x19_off=None, save_d8_off=0, frame=64):
    e = lambda s: L.append(f"    {s}")
    e("mrs x16, tpidr2_el0")
    e(f"cbz x16, L_{name}_tpidr2_ok")
    e("ldrh w15, [x16, #10]")
    e("ldr w14, [x16, #12]")
    e("orr w15, w15, w14")
    e(f"cbz w15, L_{name}_tpidr2_ok")
    if decline_val is not None:
        e(f"mov x8, #{decline_val}")
    e(f"b {decline_lbl}")
    L.append(f"L_{name}_tpidr2_ok:")

    e(f"sub sp, sp, #{frame}")
    for n in range(8, 16, 2):
        e(f"stp d{n}, d{n + 1}, [sp, #{save_d8_off + 8 * (n - 8)}]")
    if save_x19_off is not None:
        for n in range(19, 31, 2):
            e(f"stp x{n}, x{n + 1}, [sp, #{save_x19_off + 8 * (n - 19)}]")

    e("mrs x16, tpidr2_el0")
    e(f"cbz x16, L_{name}_za_ok")
    e("ldr x14, [x16]")
    e(f"cbz x14, L_{name}_za_clr")
    e("ldrh w15, [x16, #8]")
    e(f"cbz w15, L_{name}_za_clr")
    e("mov w12, #0")
    L.append(f"L_{name}_za_save:")
    e("str za[w12, 0], [x14]")
    e("addsvl x14, x14, #1")
    e("add w12, w12, #1")
    e("cmp w12, w15")
    e(f"b.lo L_{name}_za_save")
    L.append(f"L_{name}_za_clr:")
    e("msr tpidr2_el0, xzr")
    L.append(f"L_{name}_za_ok:")


def emit_scalar_col_hoist(L, col, key_reg, d_init_insns, mx_insn=None, my_insn=None, dst_off=None, dst_z_base=None):
    """Run Round-0 quarter-round for `col` in scalar w8..w11 (a=w8, b=w9, d=w10, c=w11).
    Optionally stores to `[sp, #dst_off + 4*{col, col+4, col+8, col+12}]` and/or
    broadcasts into `z{dst_z_base + col}`, `z{dst_z_base + col + 4}`, etc."""
    e = lambda s: L.append(f"    {s}")
    e(f"ldr w8, [{key_reg}, #{4 * col}]")
    e(f"ldr w9, [{key_reg}, #{4 * (col + 4)}]")
    e("add w8, w8, w9")
    if mx_insn:
        e(mx_insn)
        e("add w8, w8, w11")
    for ins in d_init_insns:
        e(ins)
    e("eor w10, w10, w8")
    e("ror w10, w10, #16")
    e(f"mov w11, #{IV[col] & 0xffff}")
    e(f"movk w11, #{IV[col] >> 16}, lsl #16")
    e("add w11, w11, w10")
    e("eor w9, w9, w11")
    e("ror w9, w9, #12")
    e("add w8, w8, w9")
    if my_insn:
        e(my_insn)
        e("add w8, w8, w7")
    e("eor w10, w10, w8")
    e("ror w10, w10, #8")
    e("add w11, w11, w10")
    e("eor w9, w9, w11")
    e("ror w9, w9, #7")
    if dst_off is not None:
        e(f"str w8, [sp, #{dst_off + 4 * col}]")
        e(f"str w9, [sp, #{dst_off + 4 * (col + 4)}]")
        e(f"str w11, [sp, #{dst_off + 4 * (col + 8)}]")
        e(f"str w10, [sp, #{dst_off + 4 * (col + 12)}]")
    if dst_z_base is not None:
        e(f"dup z{dst_z_base + col}.s, w8")
        e(f"dup z{dst_z_base + col + 4}.s, w9")
        e(f"dup z{dst_z_base + col + 8}.s, w11")
        e(f"dup z{dst_z_base + col + 12}.s, w10")


def emit_sme2_tweak_chain16(name):
    """Pure 16-lane SME2 fused multi-step chain kernel:
    16 B counter-tweak chain (t increments +1/step, blen=16, R0 Cols 2&3 hoisted).
    """
    nwords = 4
    L = [f".globl _{name}", f".globl {name}", ".p2align 4", f"_{name}:", f"{name}:"]
    e = lambda s: L.append(f"    {s}")

    e("rdsvl x8, #1")
    e("lsr x8, x8, #2")
    e("cmp x8, #16")
    e(f"b.ne L_{name}_early")
    e(f"cbz x1, L_{name}_early")
    e("lsr x9, x3, #32")
    e(f"cbz x9, L_{name}_early")

    emit_tpidr2_and_za_save(L, name, f"L_{name}_early", 0, save_x19_off=None, save_d8_off=0, frame=64)

    e("smstart sm")
    e("smstart za")
    e("ptrue p0.s")
    e("mov w12, #0")
    e("mov w13, #4")
    e("mov w14, #8")
    e("mov w15, #12")

    for zi, off in ((0, 0), (1, 4), (4, 16), (5, 20)):
        e(f"ldr w8, [x2, #{off}]")
        e(f"dup z{zi}.s, w8")
    for i in (0, 1):
        e(f"mov w8, #{IV[i] & 0xffff}")
        e(f"movk w8, #{IV[i] >> 16}, lsl #16")
        e(f"dup z{8 + i}.s, w8")
    e("mov z12.s, #0")
    e("mov z13.s, #0")
    emit_scalar_col_hoist(L, 2, "x2", ["mov w10, #16"], dst_z_base=0)
    emit_scalar_col_hoist(L, 3, "x2", ["and w10, w3, #0xff"], dst_z_base=0)
    e("mov za3h.s[w12, 0:3], { z0.s - z3.s }")
    e("mov za3h.s[w13, 0:3], { z4.s - z7.s }")
    e("mov za2h.s[w12, 0:3], { z8.s - z11.s }")
    e("mov za2h.s[w13, 0:3], { z12.s - z15.s }")

    e("mov z22.s, #1")
    e("mov z23.s, #0")
    e("lsr x6, x3, #32")  # steps_total

    grp_lbl = f"L_{name}_grp"
    step_lbl = f"L_{name}_step"
    L.append(f"{grp_lbl}:")

    e("ld1w { z0.s }, p0/z, [x0]")
    e("add x8, x0, #64")
    e("ld1w { z1.s }, p0/z, [x8]")
    e("add x8, x0, #128")
    e("ld1w { z2.s }, p0/z, [x8]")
    e("add x8, x0, #192")
    e("ld1w { z3.s }, p0/z, [x8]")
    e("add x0, x0, #256")
    e("uzp1 z4.s, z0.s, z1.s")
    e("uzp2 z5.s, z0.s, z1.s")
    e("uzp1 z6.s, z2.s, z3.s")
    e("uzp2 z7.s, z2.s, z3.s")
    e("uzp1 z16.s, z4.s, z6.s")
    e("uzp2 z18.s, z4.s, z6.s")
    e("uzp1 z17.s, z5.s, z7.s")
    e("uzp2 z19.s, z5.s, z7.s")

    e("ld1w { z0.s }, p0/z, [x5]")
    e("add x8, x5, #64")
    e("ld1w { z1.s }, p0/z, [x8]")
    e("add x5, x5, #128")
    e("uzp1 z20.s, z0.s, z1.s")
    e("uzp2 z21.s, z0.s, z1.s")

    e("mov w7, w6")
    L.append(f"{step_lbl}:")
    e("mov { z0.s - z3.s }, za3h.s[w12, 0:3]")
    e("mov { z4.s - z7.s }, za3h.s[w13, 0:3]")
    e("mov { z8.s - z11.s }, za2h.s[w12, 0:3]")
    e("mov { z12.s - z15.s }, za2h.s[w13, 0:3]")
    e("mov z12.d, z20.d")
    e("mov z13.d, z21.d")
    for r in range(7):
        sched = SCHEDULE[r]
        for quads, base in ((COLS, 0), (DIAGS, 8)):
            active = quads[:2] if (r == 0 and base == 0) else quads
            cols = [(ai, bi, ci, di, sched[base + k], sched[base + k + 1])
                    for (ai, bi, ci, di), k in zip(active, range(0, 2 * len(active), 2))]
            for a, b, _, _, _, _ in cols:
                e(f"add z{a}.s, z{a}.s, z{b}.s")
            for a, _, _, _, mx, _ in cols:
                if mx < nwords:
                    e(f"add z{a}.s, z{a}.s, z{16 + mx}.s")
            for a, _, _, d, _, _ in cols:
                e(f"xar z{d}.s, z{d}.s, z{a}.s, #16")
            for _, _, c, d, _, _ in cols:
                e(f"add z{c}.s, z{c}.s, z{d}.s")
            for _, b, c, _, _, _ in cols:
                e(f"xar z{b}.s, z{b}.s, z{c}.s, #12")
            for a, b, _, _, _, _ in cols:
                e(f"add z{a}.s, z{a}.s, z{b}.s")
            for a, _, _, _, _, my in cols:
                if my < nwords:
                    e(f"add z{a}.s, z{a}.s, z{16 + my}.s")
            for a, _, _, d, _, _ in cols:
                e(f"xar z{d}.s, z{d}.s, z{a}.s, #8")
            for _, _, c, d, _, _ in cols:
                e(f"add z{c}.s, z{c}.s, z{d}.s")
            for _, b, c, _, _, _ in cols:
                e(f"xar z{b}.s, z{b}.s, z{c}.s, #7")
    for i in range(4):
        e(f"eor z{16 + i}.d, z{i}.d, z{8 + i}.d")
    e("add z20.s, z20.s, z22.s")
    e("cmpeq p2.s, p0/z, z20.s, z23.s")
    e("add z21.s, p2/m, z21.s, z22.s")
    e("subs w7, w7, #1")
    e(f"b.ne {step_lbl}")

    e("zip1 z4.s, z16.s, z17.s")
    e("zip2 z5.s, z16.s, z17.s")
    e("zip1 z6.s, z18.s, z19.s")
    e("zip2 z7.s, z18.s, z19.s")
    e("zip1 z0.d, z4.d, z6.d")
    e("zip2 z1.d, z4.d, z6.d")
    e("zip1 z2.d, z5.d, z7.d")
    e("zip2 z3.d, z5.d, z7.d")
    e("st1w { z0.s }, p0, [x4]")
    e("add x8, x4, #64")
    e("st1w { z1.s }, p0, [x8]")
    e("add x8, x4, #128")
    e("st1w { z2.s }, p0, [x8]")
    e("add x8, x4, #192")
    e("st1w { z3.s }, p0, [x8]")
    e("add x4, x4, #256")

    e("subs x1, x1, #1")
    e(f"b.ne {grp_lbl}")

    e("mov x0, #16")
    e("smstop za")
    e("smstop sm")
    e("ldp d8, d9, [sp, #0]")
    e("ldp d10, d11, [sp, #16]")
    e("ldp d12, d13, [sp, #32]")
    e("ldp d14, d15, [sp, #48]")
    e("add sp, sp, #64")
    e("ret")

    L.append(f"L_{name}_early:")
    e("mov x0, x8")
    e("ret")
    L.append(f".globl _{name}_end")
    L.append(f".globl {name}_end")
    L.append(f"_{name}_end:")
    L.append(f"{name}_end:")
    return "\n".join(L)


def emit_sme2_tweak_chain16_strided(name):
    """Pure 16-lane SME2 fused multi-step 16-byte counter-tweak chain with arithmetic-strided
    initial counters (`start_ctr + lane * stride`, constant `t_hi`, zero counter array, zero carry!).
    ABI: fn(inputs: *const u8, groups: u64, key: *const u32, flags_steps_stride: u64, out: *mut u8, start_ctr: u64) -> u64
    flags_steps_stride = flags_u8 | (steps_u24 << 8) | (stride_u32 << 32)."""
    L = [f".globl _{name}", f".globl {name}", ".p2align 4", f"_{name}:", f"{name}:"]
    e = lambda s: L.append(f"    {s}")

    e("rdsvl x8, #1")
    e("lsr x8, x8, #2")
    e("cmp x8, #16")
    e(f"b.ne L_{name}_early")
    e(f"cbz x1, L_{name}_early")
    e("lsr w9, w3, #8")
    e(f"cbz w9, L_{name}_early")

    emit_tpidr2_and_za_save(L, name, f"L_{name}_early", 0, save_x19_off=None, save_d8_off=0, frame=64)

    e("smstart sm")
    e("smstart za")
    e("ptrue p0.s")
    e("mov w12, #0")
    e("mov w13, #4")
    e("mov w14, #8")
    e("mov w15, #12")

    # Hoisted S0[0..15]: Col 0 & Col 1 initial (incl. constant t_hi in z13!), Cols 2 & 3 finished!
    for zi, off in ((0, 0), (1, 4), (4, 16), (5, 20)):
        e(f"ldr w8, [x2, #{off}]")
        e(f"dup z{zi}.s, w8")
    for i in (0, 1):
        e(f"mov w8, #{IV[i] & 0xffff}")
        e(f"movk w8, #{IV[i] >> 16}, lsl #16")
        e(f"dup z{8 + i}.s, w8")
    e("mov z12.s, #0")
    e("lsr x8, x5, #32")
    e("dup z13.s, w8")
    emit_scalar_col_hoist(L, 2, "x2", ["mov w10, #16"], dst_z_base=0)
    emit_scalar_col_hoist(L, 3, "x2", ["and w10, w3, #0xff"], dst_z_base=0)
    e("mov za3h.s[w12, 0:3], { z0.s - z3.s }")
    e("mov za3h.s[w13, 0:3], { z4.s - z7.s }")
    e("mov za2h.s[w12, 0:3], { z8.s - z11.s }")
    e("mov za2h.s[w13, 0:3], { z12.s - z15.s }")

    e("lsr x10, x3, #32")         # stride_u32 in w10
    e("index z24.s, w5, w10")     # group base t_lo = start_lo + i * stride
    e("lsl w11, w10, #4")         # 16 * stride
    e("dup z25.s, w11")
    e("mov z22.s, #1")
    e("lsr w6, w3, #8")           # steps_u24

    grp_lbl = f"L_{name}_grp"
    step_lbl = f"L_{name}_step"
    L.append(f"{grp_lbl}:")

    e("ld1w { z0.s }, p0/z, [x0]")
    e("add x8, x0, #64")
    e("ld1w { z1.s }, p0/z, [x8]")
    e("add x8, x0, #128")
    e("ld1w { z2.s }, p0/z, [x8]")
    e("add x8, x0, #192")
    e("ld1w { z3.s }, p0/z, [x8]")
    e("add x0, x0, #256")
    e("uzp1 z4.s, z0.s, z1.s")
    e("uzp2 z5.s, z0.s, z1.s")
    e("uzp1 z6.s, z2.s, z3.s")
    e("uzp2 z7.s, z2.s, z3.s")
    e("uzp1 z16.s, z4.s, z6.s")
    e("uzp2 z18.s, z4.s, z6.s")
    e("uzp1 z17.s, z5.s, z7.s")
    e("uzp2 z19.s, z5.s, z7.s")

    e("mov z20.d, z24.d")
    e("add z24.s, z24.s, z25.s")
    e("mov w7, w6")

    L.append(f"{step_lbl}:")
    e("mov { z0.s - z3.s }, za3h.s[w12, 0:3]")
    e("mov { z4.s - z7.s }, za3h.s[w13, 0:3]")
    e("mov { z8.s - z11.s }, za2h.s[w12, 0:3]")
    e("mov { z12.s - z15.s }, za2h.s[w13, 0:3]")
    e("mov z12.d, z20.d")
    for r in range(7):
        sched = SCHEDULE[r]
        for quads, base in ((COLS, 0), (DIAGS, 8)):
            active = quads[:2] if (r == 0 and base == 0) else quads
            cols = [(ai, bi, ci, di, sched[base + k], sched[base + k + 1])
                    for (ai, bi, ci, di), k in zip(active, range(0, 2 * len(active), 2))]
            for a, b, _, _, _, _ in cols:
                e(f"add z{a}.s, z{a}.s, z{b}.s")
            for a, _, _, _, mx, _ in cols:
                if mx < 4:
                    e(f"add z{a}.s, z{a}.s, z{16 + mx}.s")
            for a, _, _, d, _, _ in cols:
                e(f"xar z{d}.s, z{d}.s, z{a}.s, #16")
            for _, _, c, d, _, _ in cols:
                e(f"add z{c}.s, z{c}.s, z{d}.s")
            for _, b, c, _, _, _ in cols:
                e(f"xar z{b}.s, z{b}.s, z{c}.s, #12")
            for a, b, _, _, _, _ in cols:
                e(f"add z{a}.s, z{a}.s, z{b}.s")
            for a, _, _, _, _, my in cols:
                if my < 4:
                    e(f"add z{a}.s, z{a}.s, z{16 + my}.s")
            for a, _, _, d, _, _ in cols:
                e(f"xar z{d}.s, z{d}.s, z{a}.s, #8")
            for _, _, c, d, _, _ in cols:
                e(f"add z{c}.s, z{c}.s, z{d}.s")
            for _, b, c, _, _, _ in cols:
                e(f"xar z{b}.s, z{b}.s, z{c}.s, #7")
    for i in range(4):
        e(f"eor z{16 + i}.d, z{i}.d, z{8 + i}.d")
    e("add z20.s, z20.s, z22.s")
    e("subs w7, w7, #1")
    e(f"b.ne {step_lbl}")

    e("zip1 z4.s, z16.s, z17.s")
    e("zip2 z5.s, z16.s, z17.s")
    e("zip1 z6.s, z18.s, z19.s")
    e("zip2 z7.s, z18.s, z19.s")
    e("zip1 z0.d, z4.d, z6.d")
    e("zip2 z1.d, z4.d, z6.d")
    e("zip1 z2.d, z5.d, z7.d")
    e("zip2 z3.d, z5.d, z7.d")
    e("st1w { z0.s }, p0, [x4]")
    e("add x8, x4, #64")
    e("st1w { z1.s }, p0, [x8]")
    e("add x8, x4, #128")
    e("st1w { z2.s }, p0, [x8]")
    e("add x8, x4, #192")
    e("st1w { z3.s }, p0, [x8]")
    e("add x4, x4, #256")

    e("subs x1, x1, #1")
    e(f"b.ne {grp_lbl}")

    e("mov x0, #16")
    e("smstop za")
    e("smstop sm")
    e("ldp d8, d9, [sp, #0]")
    e("ldp d10, d11, [sp, #16]")
    e("ldp d12, d13, [sp, #32]")
    e("ldp d14, d15, [sp, #48]")
    e("add sp, sp, #64")
    e("ret")

    L.append(f"L_{name}_early:")
    e("mov x0, x8")
    e("ret")
    L.append(f".globl _{name}_end")
    L.append(f".globl {name}_end")
    L.append(f"_{name}_end:")
    L.append(f"{name}_end:")
    return "\n".join(L)


def emit_sme2_tweak_range16(name):
    """Pure 16-lane SME2 constant-16B-input sequential counter-range kernel (Round-0 Cols 1, 2, AND 3
    all hoisted, input16[0..3] live in z16..z19, zero loads inside all 7 rounds, zero tile copy).
    ABI: fn(input16: *const u32, start_ctr: u64, groups: u64, key: *const u32, flags: u32, out: *mut u8) -> u64
    Bit 8 of flags selects 16-byte truncated output (256 B/group vs 512 B/group)."""
    L = [f".globl _{name}", f".globl {name}", ".p2align 4", f"_{name}:", f"{name}:"]
    e = lambda s: L.append(f"    {s}")

    e("rdsvl x8, #1")
    e("lsr x8, x8, #2")
    e("cmp x8, #16")
    e(f"b.ne L_{name}_early")
    e(f"cbz x2, L_{name}_early")

    emit_tpidr2_and_za_save(L, name, f"L_{name}_early", 0, save_x19_off=None, save_d8_off=0, frame=64)

    e("smstart sm")
    e("smstart za")
    e("ptrue p0.s")
    e("mov w12, #0")
    e("mov w13, #4")
    e("mov w14, #8")
    e("mov w15, #12")

    # Build hoisted S0[0..15] (Col 0 initial, Cols 1, 2, 3 finished!) directly in z0..z15 -> ZA3/ZA2.
    e("ldr w8, [x3, #0]")
    e("dup z0.s, w8")
    e("ldr w8, [x3, #16]")
    e("dup z4.s, w8")
    e(f"mov w8, #{IV[0] & 0xffff}")
    e(f"movk w8, #{IV[0] >> 16}, lsl #16")
    e("dup z8.s, w8")
    e("mov z12.s, #0")
    emit_scalar_col_hoist(L, 1, "x3", ["lsr x10, x1, #32"], mx_insn="ldr w11, [x0, #8]", my_insn="ldr w7, [x0, #12]", dst_z_base=0)
    emit_scalar_col_hoist(L, 2, "x3", ["mov w10, #16"], dst_z_base=0)
    emit_scalar_col_hoist(L, 3, "x3", ["and w10, w4, #0xff"], dst_z_base=0)
    e("mov za3h.s[w12, 0:3], { z0.s - z3.s }")
    e("mov za3h.s[w13, 0:3], { z4.s - z7.s }")
    e("mov za2h.s[w12, 0:3], { z8.s - z11.s }")
    e("mov za2h.s[w13, 0:3], { z12.s - z15.s }")

    for i in range(4):
        e(f"ldr w8, [x0, #{4 * i}]")
        e(f"dup z{16 + i}.s, w8")
    e("index z20.s, w1, #1")
    e("mov z21.s, #16")

    loop_lbl = f"L_{name}_loop"
    L.append(f"{loop_lbl}:")
    e("mov { z0.s - z3.s }, za3h.s[w12, 0:3]")
    e("mov { z4.s - z7.s }, za3h.s[w13, 0:3]")
    e("mov { z8.s - z11.s }, za2h.s[w12, 0:3]")
    e("mov { z12.s - z15.s }, za2h.s[w13, 0:3]")
    e("mov z12.d, z20.d")

    for r in range(7):
        sched = SCHEDULE[r]
        for quads, base in ((COLS, 0), (DIAGS, 8)):
            active = quads[:1] if (r == 0 and base == 0) else quads
            cols = [(ai, bi, ci, di, sched[base + k], sched[base + k + 1])
                    for (ai, bi, ci, di), k in zip(active, range(0, 2 * len(active), 2))]
            for a, b, _, _, _, _ in cols:
                e(f"add z{a}.s, z{a}.s, z{b}.s")
            for a, _, _, _, mx, _ in cols:
                if mx < 4:
                    e(f"add z{a}.s, z{a}.s, z{16 + mx}.s")
            for a, _, _, d, _, _ in cols:
                e(f"xar z{d}.s, z{d}.s, z{a}.s, #16")
            for _, _, c, d, _, _ in cols:
                e(f"add z{c}.s, z{c}.s, z{d}.s")
            for _, b, c, _, _, _ in cols:
                e(f"xar z{b}.s, z{b}.s, z{c}.s, #12")
            for a, b, _, _, _, _ in cols:
                e(f"add z{a}.s, z{a}.s, z{b}.s")
            for a, _, _, _, _, my in cols:
                if my < 4:
                    e(f"add z{a}.s, z{a}.s, z{16 + my}.s")
            for a, _, _, d, _, _ in cols:
                e(f"xar z{d}.s, z{d}.s, z{a}.s, #8")
            for _, _, c, d, _, _ in cols:
                e(f"add z{c}.s, z{c}.s, z{d}.s")
            for _, b, c, _, _, _ in cols:
                e(f"xar z{b}.s, z{b}.s, z{c}.s, #7")

    for i in range(4):
        e(f"eor z{i}.d, z{i}.d, z{8 + i}.d")
    e(f"tbnz w4, #8, L_{name}_t16")
    for i in range(4, 8):
        e(f"eor z{i}.d, z{i}.d, z{8 + i}.d")

    e("mov za1v.s[w12, 0:3], { z0.s - z3.s }")
    e("mov za1v.s[w13, 0:3], { z4.s - z7.s }")
    e("mov za1v.s[w14, 0:3], { z0.s - z3.s }")
    e("mov za1v.s[w15, 0:3], { z4.s - z7.s }")
    for q, sel in enumerate(ZA_SELS):
        e(f"mov {{ z0.s - z3.s }}, za1h.s[{sel}, 0:3]")
        e("ext z0.b, z0.b, z1.b, #32")
        e("ext z2.b, z2.b, z3.b, #32")
        off0 = 128 * q
        if off0 == 0:
            e("st1w { z0.s }, p0, [x5]")
        else:
            e(f"add x8, x5, #{off0}")
            e("st1w { z0.s }, p0, [x8]")
        e(f"add x8, x5, #{off0 + 64}")
        e("st1w { z2.s }, p0, [x8]")
    e("add x5, x5, #512")
    e(f"b L_{name}_next")

    L.append(f"L_{name}_t16:")
    e("zip1 z4.s, z0.s, z1.s")
    e("zip2 z5.s, z0.s, z1.s")
    e("zip1 z6.s, z2.s, z3.s")
    e("zip2 z7.s, z2.s, z3.s")
    e("zip1 z0.d, z4.d, z6.d")
    e("zip2 z1.d, z4.d, z6.d")
    e("zip1 z2.d, z5.d, z7.d")
    e("zip2 z3.d, z5.d, z7.d")
    e("st1w { z0.s }, p0, [x5]")
    e("add x8, x5, #64")
    e("st1w { z1.s }, p0, [x8]")
    e("add x8, x5, #128")
    e("st1w { z2.s }, p0, [x8]")
    e("add x8, x5, #192")
    e("st1w { z3.s }, p0, [x8]")
    e("add x5, x5, #256")

    L.append(f"L_{name}_next:")
    e("add z20.s, z20.s, z21.s")
    e("subs x2, x2, #1")
    e(f"b.ne {loop_lbl}")

    e("mov x0, #16")
    e("smstop za")
    e("smstop sm")
    e("ldp d8, d9, [sp, #0]")
    e("ldp d10, d11, [sp, #16]")
    e("ldp d12, d13, [sp, #32]")
    e("ldp d14, d15, [sp, #48]")
    e("add sp, sp, #64")
    e("ret")

    L.append(f"L_{name}_early:")
    e("mov x0, x8")
    e("ret")
    L.append(f".globl _{name}_end")
    L.append(f".globl {name}_end")
    L.append(f"_{name}_end:")
    L.append(f"{name}_end:")
    return "\n".join(L)


def emit_sme2_xof0(name, range0=False):
    """Pure 16-lane SME2 sequential 0-byte kernel (64-byte XOF blocks when range0=False, or
    32-byte/16-byte folded outputs when range0=True; zero scalar lanes -> zero Apple M6
    coprocessor memory-ordering drains, Round-0 Cols 1, 2, AND 3 all hoisted, zero msg adds).
    ABI: fn(start_ctr: u64, groups: u64, key: *const u32, flags: u32, out: *mut u8) -> u64"""
    L = [f".globl _{name}", f".globl {name}", ".p2align 4", f"_{name}:", f"{name}:"]
    e = lambda s: L.append(f"    {s}")

    e("rdsvl x8, #1")
    e("lsr x8, x8, #2")
    e("cmp x8, #16")
    e(f"b.ne L_{name}_early")
    e(f"cbz x1, L_{name}_early")

    emit_tpidr2_and_za_save(L, name, f"L_{name}_early", 0, save_x19_off=None, save_d8_off=0, frame=64)

    e("smstart sm")
    e("smstart za")
    e("ptrue p0.s")
    e("mov w12, #0")
    e("mov w13, #4")
    e("mov w14, #8")
    e("mov w15, #12")

    # Build hoisted S0[0..15] directly in z0..z15 (Col 0 initial, Cols 1, 2, 3 finished!).
    e("ldr w8, [x2, #0]")
    e("dup z0.s, w8")
    e("ldr w8, [x2, #16]")
    e("dup z4.s, w8")
    e(f"mov w8, #{IV[0] & 0xffff}")
    e(f"movk w8, #{IV[0] >> 16}, lsl #16")
    e("dup z8.s, w8")
    e("mov z12.s, #0")
    emit_scalar_col_hoist(L, 1, "x2", ["lsr x10, x0, #32"], dst_z_base=0)
    emit_scalar_col_hoist(L, 2, "x2", ["mov w10, #0"], dst_z_base=0)
    emit_scalar_col_hoist(L, 3, "x2", ["and w10, w3, #0xff"], dst_z_base=0)

    e("mov za3h.s[w12, 0:3], { z0.s - z3.s }")
    e("mov za3h.s[w13, 0:3], { z4.s - z7.s }")
    e("mov za2h.s[w12, 0:3], { z8.s - z11.s }")
    e("mov za2h.s[w13, 0:3], { z12.s - z15.s }")

    e("index z16.s, w0, #1")
    e("mov z17.s, #16")

    loop_lbl = f"L_{name}_loop"
    L.append(f"{loop_lbl}:")
    e("mov { z0.s - z3.s }, za3h.s[w12, 0:3]")
    e("mov { z4.s - z7.s }, za3h.s[w13, 0:3]")
    e("mov { z8.s - z11.s }, za2h.s[w12, 0:3]")
    e("mov { z12.s - z15.s }, za2h.s[w13, 0:3]")
    e("mov z12.d, z16.d")

    # Round 0: ONLY Col 0 (8 insns, zero msg adds) + Diags; Rounds 1..6: zero msg adds!
    for r in range(7):
        for quads, base in ((COLS, 0), (DIAGS, 8)):
            active = quads[:1] if (r == 0 and base == 0) else quads
            for a, b, _, _ in active:
                e(f"add z{a}.s, z{a}.s, z{b}.s")
            for a, _, _, d in active:
                e(f"xar z{d}.s, z{d}.s, z{a}.s, #16")
            for _, _, c, d in active:
                e(f"add z{c}.s, z{c}.s, z{d}.s")
            for _, b, c, _ in active:
                e(f"xar z{b}.s, z{b}.s, z{c}.s, #12")
            for a, b, _, _ in active:
                e(f"add z{a}.s, z{a}.s, z{b}.s")
            for a, _, _, d in active:
                e(f"xar z{d}.s, z{d}.s, z{a}.s, #8")
            for _, _, c, d in active:
                e(f"add z{c}.s, z{c}.s, z{d}.s")
            for _, b, c, _ in active:
                e(f"xar z{b}.s, z{b}.s, z{c}.s, #7")

    if not range0:
        for i in range(8):
            e(f"eor z{i}.d, z{i}.d, z{8 + i}.d")
        for i in range(8):
            e(f"ldr w8, [x2, #{4 * i}]")
            e("dup z18.s, w8")
            e(f"eor z{8 + i}.d, z{8 + i}.d, z18.d")
        e("mov za1v.s[w12, 0:3], { z0.s - z3.s }")
        e("mov za1v.s[w13, 0:3], { z4.s - z7.s }")
        e("mov za1v.s[w14, 0:3], { z8.s - z11.s }")
        e("mov za1v.s[w15, 0:3], { z12.s - z15.s }")
        for q, sel in enumerate(ZA_SELS):
            e(f"mov {{ z0.s - z3.s }}, za1h.s[{sel}, 0:3]")
            for lane in range(4):
                off = 256 * q + 64 * lane
                if off == 0:
                    e(f"st1w {{ z{lane}.s }}, p0, [x4]")
                else:
                    e(f"add x8, x4, #{off}")
                    e(f"st1w {{ z{lane}.s }}, p0, [x8]")
        e("add x4, x4, #1024")
    else:
        for i in range(4):
            e(f"eor z{i}.d, z{i}.d, z{8 + i}.d")
        e(f"tbnz w3, #8, L_{name}_t16")
        for i in range(4, 8):
            e(f"eor z{i}.d, z{i}.d, z{8 + i}.d")
        e("mov za1v.s[w12, 0:3], { z0.s - z3.s }")
        e("mov za1v.s[w13, 0:3], { z4.s - z7.s }")
        e("mov za1v.s[w14, 0:3], { z0.s - z3.s }")
        e("mov za1v.s[w15, 0:3], { z4.s - z7.s }")
        for q, sel in enumerate(ZA_SELS):
            e(f"mov {{ z0.s - z3.s }}, za1h.s[{sel}, 0:3]")
            e("ext z0.b, z0.b, z1.b, #32")
            e("ext z2.b, z2.b, z3.b, #32")
            off0 = 128 * q
            if off0 == 0:
                e("st1w { z0.s }, p0, [x4]")
            else:
                e(f"add x8, x4, #{off0}")
                e("st1w { z0.s }, p0, [x8]")
            e(f"add x8, x4, #{off0 + 64}")
            e("st1w { z2.s }, p0, [x8]")
        e("add x4, x4, #512")
        e(f"b L_{name}_next")

        L.append(f"L_{name}_t16:")
        e("zip1 z4.s, z0.s, z1.s")
        e("zip2 z5.s, z0.s, z1.s")
        e("zip1 z6.s, z2.s, z3.s")
        e("zip2 z7.s, z2.s, z3.s")
        e("zip1 z0.d, z4.d, z6.d")
        e("zip2 z1.d, z4.d, z6.d")
        e("zip1 z2.d, z5.d, z7.d")
        e("zip2 z3.d, z5.d, z7.d")
        e("st1w { z0.s }, p0, [x4]")
        e("add x8, x4, #64")
        e("st1w { z1.s }, p0, [x8]")
        e("add x8, x4, #128")
        e("st1w { z2.s }, p0, [x8]")
        e("add x8, x4, #192")
        e("st1w { z3.s }, p0, [x8]")
        e("add x4, x4, #256")
        L.append(f"L_{name}_next:")
    e("add z16.s, z16.s, z17.s")
    e("subs x1, x1, #1")
    e(f"b.ne {loop_lbl}")

    e("mov x0, #16")
    e("smstop za")
    e("smstop sm")
    e("ldp d8, d9, [sp, #0]")
    e("ldp d10, d11, [sp, #16]")
    e("ldp d12, d13, [sp, #32]")
    e("ldp d14, d15, [sp, #48]")
    e("add sp, sp, #64")
    e("ret")

    L.append(f"L_{name}_early:")
    e("mov x0, x8")
    e("ret")
    L.append(f".globl _{name}_end")
    L.append(f".globl {name}_end")
    L.append(f"_{name}_end:")
    L.append(f"{name}_end:")
    return "\n".join(L)


def emit_sme2_tweak_seq32(name):
    """Pure 16-lane SME2 sequential-counter 32-byte message kernel (zero counter array,
    constant t_hi, bit 8 of flags -> trunc16, 64-byte d8..d15-only frame).
    ABI: fn(inputs: *const u8, start_ctr: u64, groups: u64, key: *const u32, flags: u32, out: *mut u8) -> u64"""
    L = [f".globl _{name}", f".globl {name}", ".p2align 4", f"_{name}:", f"{name}:"]
    e = lambda s: L.append(f"    {s}")

    e("rdsvl x8, #1")
    e("lsr x8, x8, #2")
    e("cmp x8, #16")
    e(f"b.ne L_{name}_early")
    e(f"cbz x2, L_{name}_early")

    emit_tpidr2_and_za_save(L, name, f"L_{name}_early", 0, frame=64)

    e("smstart sm")
    e("smstart za")
    e("ptrue p0.s")
    e("mov x8, #8")
    e("whilelo p1.s, xzr, x8")
    e("mov w12, #0")
    e("mov w13, #4")
    e("mov w14, #8")
    e("mov w15, #12")

    for i in range(8):
        e(f"ldr w8, [x3, #{4 * i}]")
        e(f"dup z{i}.s, w8")
    for i in range(4):
        e(f"mov w8, #{IV[i] & 0xffff}")
        e(f"movk w8, #{IV[i] >> 16}, lsl #16")
        e(f"dup z{8 + i}.s, w8")
    e("mov z12.s, #0")
    e("lsr x8, x1, #32")
    e("dup z13.s, w8")
    e("mov z14.s, #32")
    e("and w8, w4, #0xff")
    e("dup z15.s, w8")
    e("mov za3h.s[w12, 0:3], { z0.s - z3.s }")
    e("mov za3h.s[w13, 0:3], { z4.s - z7.s }")
    e("mov za2h.s[w12, 0:3], { z8.s - z11.s }")
    e("mov za2h.s[w13, 0:3], { z12.s - z15.s }")

    e("index z24.s, w1, #1")
    e("mov z25.s, #16")

    loop_lbl = f"L_{name}_loop"
    L.append(f"{loop_lbl}:")
    for r_idx in range(16):
        L.extend(emit_load_row(r_idx, 32))
    e("add x0, x0, #512")

    e("mov { z0.s - z3.s }, za3h.s[w12, 0:3]")
    e("mov { z4.s - z7.s }, za3h.s[w13, 0:3]")
    e("mov { z8.s - z11.s }, za2h.s[w12, 0:3]")
    e("mov { z12.s - z15.s }, za2h.s[w13, 0:3]")
    e("mov z12.d, z24.d")
    e("mov { z16.s - z19.s }, za0v.s[w12, 0:3]")
    e("mov { z20.s - z23.s }, za0v.s[w13, 0:3]")

    for r in range(7):
        sched = SCHEDULE[r]
        for quads, base in ((COLS, 0), (DIAGS, 8)):
            cols = [(ai, bi, ci, di, sched[base + k], sched[base + k + 1])
                    for (ai, bi, ci, di), k in zip(quads, range(0, 8, 2))]
            for a, b, _, _, _, _ in cols:
                e(f"add z{a}.s, z{a}.s, z{b}.s")
            for a, _, _, _, mx, _ in cols:
                if mx < 8:
                    e(f"add z{a}.s, z{a}.s, z{16 + mx}.s")
            for a, _, _, d, _, _ in cols:
                e(f"xar z{d}.s, z{d}.s, z{a}.s, #16")
            for _, _, c, d, _, _ in cols:
                e(f"add z{c}.s, z{c}.s, z{d}.s")
            for _, b, c, _, _, _ in cols:
                e(f"xar z{b}.s, z{b}.s, z{c}.s, #12")
            for a, b, _, _, _, _ in cols:
                e(f"add z{a}.s, z{a}.s, z{b}.s")
            for a, _, _, _, _, my in cols:
                if my < 8:
                    e(f"add z{a}.s, z{a}.s, z{16 + my}.s")
            for a, _, _, d, _, _ in cols:
                e(f"xar z{d}.s, z{d}.s, z{a}.s, #8")
            for _, _, c, d, _, _ in cols:
                e(f"add z{c}.s, z{c}.s, z{d}.s")
            for _, b, c, _, _, _ in cols:
                e(f"xar z{b}.s, z{b}.s, z{c}.s, #7")

    for i in range(4):
        e(f"eor z{i}.d, z{i}.d, z{8 + i}.d")
    e(f"tbnz w4, #8, L_{name}_t16")
    for i in range(4, 8):
        e(f"eor z{i}.d, z{i}.d, z{8 + i}.d")

    e("mov za1v.s[w12, 0:3], { z0.s - z3.s }")
    e("mov za1v.s[w13, 0:3], { z4.s - z7.s }")
    e("mov za1v.s[w14, 0:3], { z0.s - z3.s }")
    e("mov za1v.s[w15, 0:3], { z4.s - z7.s }")
    for q, sel in enumerate(ZA_SELS):
        e(f"mov {{ z0.s - z3.s }}, za1h.s[{sel}, 0:3]")
        e("ext z0.b, z0.b, z1.b, #32")
        e("ext z2.b, z2.b, z3.b, #32")
        off0 = 128 * q
        if off0 == 0:
            e("st1w { z0.s }, p0, [x5]")
        else:
            e(f"add x8, x5, #{off0}")
            e("st1w { z0.s }, p0, [x8]")
        e(f"add x8, x5, #{off0 + 64}")
        e("st1w { z2.s }, p0, [x8]")
    e("add x5, x5, #512")
    e(f"b L_{name}_next")

    L.append(f"L_{name}_t16:")
    e("zip1 z4.s, z0.s, z1.s")
    e("zip2 z5.s, z0.s, z1.s")
    e("zip1 z6.s, z2.s, z3.s")
    e("zip2 z7.s, z2.s, z3.s")
    e("zip1 z0.d, z4.d, z6.d")
    e("zip2 z1.d, z4.d, z6.d")
    e("zip1 z2.d, z5.d, z7.d")
    e("zip2 z3.d, z5.d, z7.d")
    e("st1w { z0.s }, p0, [x5]")
    e("add x8, x5, #64")
    e("st1w { z1.s }, p0, [x8]")
    e("add x8, x5, #128")
    e("st1w { z2.s }, p0, [x8]")
    e("add x8, x5, #192")
    e("st1w { z3.s }, p0, [x8]")
    e("add x5, x5, #256")

    L.append(f"L_{name}_next:")
    e("add z24.s, z24.s, z25.s")
    e("subs x2, x2, #1")
    e(f"b.ne {loop_lbl}")

    e("mov x0, #16")
    e("smstop za")
    e("smstop sm")
    e("ldp d8, d9, [sp, #0]")
    e("ldp d10, d11, [sp, #16]")
    e("ldp d12, d13, [sp, #32]")
    e("ldp d14, d15, [sp, #48]")
    e("add sp, sp, #64")
    e("ret")

    L.append(f"L_{name}_early:")
    e("mov x0, x8")
    e("ret")
    L.append(f".globl _{name}_end")
    L.append(f".globl {name}_end")
    L.append(f"_{name}_end:")
    L.append(f"{name}_end:")
    return "\n".join(L)


def _interleave(a, b):
    if not b:
        return list(a)
    if not a:
        return list(b)
    out, j = [], 0
    for i, ins in enumerate(a):
        out.append(ins)
        target = (i + 1) * len(b) // len(a)
        while j < target:
            out.append(b[j])
            j += 1
    out += b[j:]
    return out


_SC_S = ["w1", "w2", "w3", "w4", "w5", "w6", "w7", "w9", "w10", "w11", "w16", "w17", "w19", "w20", "w21", "w22"]
_SC_M = ["w23", "w24", "w25", "w26", "w27", "w28", "w0", "w8"]


def _ldp_w(L, r1, r2, off):
    if off <= 252:
        L.append(f"    ldp {r1}, {r2}, [sp, #{off}]")
    else:
        L.append(f"    ldr {r1}, [sp, #{off}]")
        L.append(f"    ldr {r2}, [sp, #{off + 4}]")


def _stp_w(L, r1, r2, off):
    if off <= 252:
        L.append(f"    stp {r1}, {r2}, [sp, #{off}]")
    else:
        L.append(f"    str {r1}, [sp, #{off}]")
        L.append(f"    str {r2}, [sp, #{off + 4}]")


def _emit_sc_compress(nwords, hoisted_cols, hoist_off, in_off, out_off, ctr_off, inc_ctr, full32):
    """Emit one register-resident scalar compression (ZERO memory ops inside all 7 rounds!).
    hoisted_cols: set of Round-0 cols already folded into [sp + hoist_off]."""
    S = _SC_S
    M = _SC_M
    L = []
    e = lambda s: L.append(f"    {s}")
    # Load message words into M[0..nwords-1].
    for i in range(0, nwords, 2):
        _ldp_w(L, M[i], M[i + 1], in_off + 4 * i)
    # Load initial/hoisted state S[0..15] from [sp + hoist_off].
    for i in range(0, 16, 2):
        _ldp_w(L, S[i], S[i + 1], hoist_off + 4 * i)
    # Load per-lane t_lo into S[12] (and increment + store back if inc_ctr).
    e(f"ldr {S[12]}, [sp, #{ctr_off}]")
    if inc_ctr:
        e(f"add w27, {S[12]}, #1")
        e(f"str w27, [sp, #{ctr_off}]")
    # 7 BLAKE3 rounds — ZERO memory loads/stores!
    for r in range(7):
        sched = SCHEDULE[r]
        for quads, base in ((COLS, 0), (DIAGS, 8)):
            for q_idx, (ai, bi, ci, di) in enumerate(quads):
                if r == 0 and base == 0 and q_idx in hoisted_cols:
                    continue
                a, b, c, d = S[ai], S[bi], S[ci], S[di]
                mx, my = sched[base + 2 * q_idx], sched[base + 2 * q_idx + 1]
                if mx < nwords:
                    e(f"add {a}, {a}, {M[mx]}")
                e(f"add {a}, {a}, {b}")
                e(f"eor {d}, {d}, {a}")
                e(f"ror {d}, {d}, #16")
                e(f"add {c}, {c}, {d}")
                e(f"eor {b}, {b}, {c}")
                e(f"ror {b}, {b}, #12")
                if my < nwords:
                    e(f"add {a}, {a}, {M[my]}")
                e(f"add {a}, {a}, {b}")
                e(f"eor {d}, {d}, {a}")
                e(f"ror {d}, {d}, #8")
                e(f"add {c}, {c}, {d}")
                e(f"eor {b}, {b}, {c}")
                e(f"ror {b}, {b}, #7")
    for i in range(4):
        e(f"eor {S[i]}, {S[i]}, {S[8 + i]}")
    _stp_w(L, S[0], S[1], out_off)
    _stp_w(L, S[2], S[3], out_off + 8)
    if full32:
        for i in range(4):
            e(f"eor {S[4 + i]}, {S[4 + i]}, {S[12 + i]}")
        _stp_w(L, S[4], S[5], out_off + 16)
        _stp_w(L, S[6], S[7], out_off + 24)
    return L

def emit_sme2_tweak_chain16_strided_sep(name, k):
    """Separate-buffer hybrid (16 SME2 + k scalar): SME2 processes [0..16*G), scalar processes
    [16*G..(16+k)*G) with ZERO shared cache lines and ZERO stack spills inside the 7 rounds!
    For steps=4 (and any steps), scalar lane j runs steps back-to-back in registers without
    spilling between steps when k=2 (each scalar lane runs 2 steps per SME2 step? No: run 1 step
    of each of k lanes, keeping k=1 wholly in registers -> test k=1 zero-spill and k=2 sep-buf!).
    ABI: fn(inp, groups, key, fss, out, start_ctr) -> u64"""
    lpg = 16 + k
    F_D8 = 0
    F_X19 = 64
    F_HOIST = 160   # 64 B (Col 0/1 init, Col 2/3 hoisted)
    F_SC_IN = 224   # k * 16 B (only used if k > 1)
    F_SC_CTR = 288  # k * 4 B
    F_META = 304    # +0=sme_in, +8=groups, +16=sme_out, +24=steps, +28=steps_rem, +32=stride, +36=sc_ctr, +40=sc_in, +48=sc_out
    FRAME = 368

    L = [f".globl _{name}", f".globl {name}", ".p2align 4", f"_{name}:", f"{name}:"]
    e = lambda s: L.append(f"    {s}")

    e("rdsvl x8, #1")
    e("lsr x8, x8, #2")
    e("cmp x8, #16")
    e(f"b.ne L_{name}_early")
    e(f"cbz x1, L_{name}_early")
    e("lsr w9, w3, #8")
    e(f"cbz w9, L_{name}_early")

    emit_tpidr2_and_za_save(L, name, f"L_{name}_early", 0, save_x19_off=F_X19, save_d8_off=F_D8, frame=FRAME)

    e(f"str x0, [sp, #{F_META + 0}]")
    e(f"str x1, [sp, #{F_META + 8}]")
    e(f"str x4, [sp, #{F_META + 16}]")
    e("lsr w9, w3, #8")
    e(f"str w9, [sp, #{F_META + 24}]")
    e("lsr x10, x3, #32")
    e(f"str w10, [sp, #{F_META + 32}]")
    # Scalar lanes live at [16*groups .. (16+k)*groups): COMPLETELY SEPARATE memory region!
    e("lsl x11, x1, #8")              # 16 * groups * 16 bytes
    e("add x8, x0, x11")
    e(f"str x8, [sp, #{F_META + 40}]") # sc_in
    e("add x8, x4, x11")
    e(f"str x8, [sp, #{F_META + 48}]") # sc_out
    e("lsl w11, w1, #4")              # 16 * groups
    e("mul w11, w11, w10")            # 16 * groups * stride
    e("add w11, w5, w11")             # sc_base_lo = start_lo + 16*groups*stride
    e(f"str w11, [sp, #{F_META + 36}]")

    e("smstart sm")
    e("smstart za")
    e("ptrue p0.s")
    e("mov w12, #0")
    e("mov w13, #4")
    e("mov w14, #8")
    e("mov w15, #12")

    for zi, off in ((0, 0), (1, 4), (4, 16), (5, 20)):
        e(f"ldr w8, [x2, #{off}]")
        e(f"str w8, [sp, #{F_HOIST + 4 * zi}]")
        e(f"dup z{zi}.s, w8")
    for i in (0, 1):
        e(f"mov w8, #{IV[i] & 0xffff}")
        e(f"movk w8, #{IV[i] >> 16}, lsl #16")
        e(f"str w8, [sp, #{F_HOIST + 4 * (8 + i)}]")
        e(f"dup z{8 + i}.s, w8")
    e("mov z12.s, #0")
    e(f"str wzr, [sp, #{F_HOIST + 48}]")
    e("lsr x8, x5, #32")
    e(f"str w8, [sp, #{F_HOIST + 52}]")
    e("dup z13.s, w8")
    emit_scalar_col_hoist(L, 2, "x2", ["mov w10, #16"], dst_off=F_HOIST, dst_z_base=0)
    emit_scalar_col_hoist(L, 3, "x2", ["and w10, w3, #0xff"], dst_off=F_HOIST, dst_z_base=0)
    e("mov za3h.s[w12, 0:3], { z0.s - z3.s }")
    e("mov za3h.s[w13, 0:3], { z4.s - z7.s }")
    e("mov za2h.s[w12, 0:3], { z8.s - z11.s }")
    e("mov za2h.s[w13, 0:3], { z12.s - z15.s }")

    e(f"ldr w10, [sp, #{F_META + 32}]")
    e("index z24.s, w5, w10")
    e("lsl w11, w10, #4")             # 16 * stride (contiguous SME2 region!)
    e("dup z25.s, w11")
    e("mov z22.s, #1")

    sme = []
    se = lambda s: sme.append(f"    {s}")
    for r in range(7):
        sched = SCHEDULE[r]
        for quads, base in ((COLS, 0), (DIAGS, 8)):
            active = quads[:2] if (r == 0 and base == 0) else quads
            cols = [(ai, bi, ci, di, sched[base + idx], sched[base + idx + 1])
                    for (ai, bi, ci, di), idx in zip(active, range(0, 2 * len(active), 2))]
            for a, b, _, _, _, _ in cols:
                se(f"add z{a}.s, z{a}.s, z{b}.s")
            for a, _, _, _, mx, _ in cols:
                if mx < 4:
                    se(f"add z{a}.s, z{a}.s, z{16 + mx}.s")
            for a, _, _, d, _, _ in cols:
                se(f"xar z{d}.s, z{d}.s, z{a}.s, #16")
            for _, _, c, d, _, _ in cols:
                se(f"add z{c}.s, z{c}.s, z{d}.s")
            for _, b, c, _, _, _ in cols:
                se(f"xar z{b}.s, z{b}.s, z{c}.s, #12")
            for a, b, _, _, _, _ in cols:
                se(f"add z{a}.s, z{a}.s, z{b}.s")
            for a, _, _, _, _, my in cols:
                if my < 4:
                    se(f"add z{a}.s, z{a}.s, z{16 + my}.s")
            for a, _, _, d, _, _ in cols:
                se(f"xar z{d}.s, z{d}.s, z{a}.s, #8")
            for _, _, c, d, _, _ in cols:
                se(f"add z{c}.s, z{c}.s, z{d}.s")
            for _, b, c, _, _, _ in cols:
                se(f"xar z{b}.s, z{b}.s, z{c}.s, #7")
    for i in range(4):
        se(f"eor z{16 + i}.d, z{i}.d, z{8 + i}.d")

    sc = []
    if k == 1:
        # ZERO stack loads/stores of M[0..3] or t_lo inside the step loop!
        # M[0..3] stay in w23..w26, t_lo stays in w27 across ALL steps!
        S = _SC_S
        M = _SC_M
        for i in range(0, 16, 2):
            _ldp_w(sc, S[i], S[i + 1], F_HOIST + 4 * i)
        sc.append(f"    mov {S[12]}, w27")
        sc.append("    add w27, w27, #1")
        for r in range(7):
            sched = SCHEDULE[r]
            for quads, base in ((COLS, 0), (DIAGS, 8)):
                for q_idx, (ai, bi, ci, di) in enumerate(quads):
                    if r == 0 and base == 0 and q_idx in (2, 3):
                        continue
                    a, b, c, d = S[ai], S[bi], S[ci], S[di]
                    mx, my = sched[base + 2 * q_idx], sched[base + 2 * q_idx + 1]
                    if mx < 4:
                        sc.append(f"    add {a}, {a}, {M[mx]}")
                    sc.append(f"    add {a}, {a}, {b}")
                    sc.append(f"    eor {d}, {d}, {a}")
                    sc.append(f"    ror {d}, {d}, #16")
                    sc.append(f"    add {c}, {c}, {d}")
                    sc.append(f"    eor {b}, {b}, {c}")
                    sc.append(f"    ror {b}, {b}, #12")
                    if my < 4:
                        sc.append(f"    add {a}, {a}, {M[my]}")
                    sc.append(f"    add {a}, {a}, {b}")
                    sc.append(f"    eor {d}, {d}, {a}")
                    sc.append(f"    ror {d}, {d}, #8")
                    sc.append(f"    add {c}, {c}, {d}")
                    sc.append(f"    eor {b}, {b}, {c}")
                    sc.append(f"    ror {b}, {b}, #7")
        for i in range(4):
            sc.append(f"    eor {M[i]}, {S[i]}, {S[8 + i]}")
    else:
        for j in range(k):
            sc.extend(_emit_sc_compress(4, {2, 3}, F_HOIST, F_SC_IN + 16 * j, F_SC_IN + 16 * j, F_SC_CTR + 4 * j, True, False))
    merged = _interleave(sme, sc)

    grp_lbl = f"L_{name}_grp"
    step_lbl = f"L_{name}_step"
    L.append(f"{grp_lbl}:")
    e(f"ldr x0, [sp, #{F_META + 0}]")
    e("ld1w { z0.s }, p0/z, [x0]")
    e("add x8, x0, #64")
    e("ld1w { z1.s }, p0/z, [x8]")
    e("add x8, x0, #128")
    e("ld1w { z2.s }, p0/z, [x8]")
    e("add x8, x0, #192")
    e("ld1w { z3.s }, p0/z, [x8]")
    e("add x0, x0, #256")
    e(f"str x0, [sp, #{F_META + 0}]")

    e(f"ldr x0, [sp, #{F_META + 40}]")
    if k == 1:
        e("ldp w23, w24, [x0]")
        e("ldp w25, w26, [x0, #8]")
        e("add x0, x0, #16")
        e(f"str x0, [sp, #{F_META + 40}]")
        e(f"ldr w27, [sp, #{F_META + 36}]")
        e(f"ldr w9, [sp, #{F_META + 32}]")
        e("add w8, w27, w9")
        e(f"str w8, [sp, #{F_META + 36}]")
    else:
        for j in range(k):
            e(f"ldp x8, x9, [x0, #{16 * j}]")
            e(f"stp x8, x9, [sp, #{F_SC_IN + 16 * j}]")
        e(f"add x0, x0, #{k * 16}")
        e(f"str x0, [sp, #{F_META + 40}]")
        e(f"ldr w8, [sp, #{F_META + 36}]")
        e(f"ldr w9, [sp, #{F_META + 32}]")
        for j in range(k):
            e(f"str w8, [sp, #{F_SC_CTR + 4 * j}]")
            e("add w8, w8, w9")
        e(f"str w8, [sp, #{F_META + 36}]")

    e("uzp1 z4.s, z0.s, z1.s")
    e("uzp2 z5.s, z0.s, z1.s")
    e("uzp1 z6.s, z2.s, z3.s")
    e("uzp2 z7.s, z2.s, z3.s")
    e("uzp1 z16.s, z4.s, z6.s")
    e("uzp2 z18.s, z4.s, z6.s")
    e("uzp1 z17.s, z5.s, z7.s")
    e("uzp2 z19.s, z5.s, z7.s")

    e("mov z20.d, z24.d")
    e("add z24.s, z24.s, z25.s")
    e(f"ldr w8, [sp, #{F_META + 24}]")
    e(f"str w8, [sp, #{F_META + 28}]")

    L.append(f"{step_lbl}:")
    e("mov { z0.s - z3.s }, za3h.s[w12, 0:3]")
    e("mov { z4.s - z7.s }, za3h.s[w13, 0:3]")
    e("mov { z8.s - z11.s }, za2h.s[w12, 0:3]")
    e("mov { z12.s - z15.s }, za2h.s[w13, 0:3]")
    e("mov z12.d, z20.d")
    L.extend(merged)
    e("add z20.s, z20.s, z22.s")
    e(f"ldr w8, [sp, #{F_META + 28}]")
    e("subs w8, w8, #1")
    e(f"str w8, [sp, #{F_META + 28}]")
    e(f"b.ne {step_lbl}")

    e(f"ldr x4, [sp, #{F_META + 16}]")
    e("zip1 z4.s, z16.s, z17.s")
    e("zip2 z5.s, z16.s, z17.s")
    e("zip1 z6.s, z18.s, z19.s")
    e("zip2 z7.s, z18.s, z19.s")
    e("zip1 z0.d, z4.d, z6.d")
    e("zip2 z1.d, z4.d, z6.d")
    e("zip1 z2.d, z5.d, z7.d")
    e("zip2 z3.d, z5.d, z7.d")
    e("st1w { z0.s }, p0, [x4]")
    e("add x8, x4, #64")
    e("st1w { z1.s }, p0, [x8]")
    e("add x8, x4, #128")
    e("st1w { z2.s }, p0, [x8]")
    e("add x8, x4, #192")
    e("st1w { z3.s }, p0, [x8]")
    e("add x4, x4, #256")
    e(f"str x4, [sp, #{F_META + 16}]")

    e(f"ldr x4, [sp, #{F_META + 48}]")
    if k == 1:
        e("stp w23, w24, [x4]")
        e("stp w25, w26, [x4, #8]")
        e("add x4, x4, #16")
    else:
        for j in range(k):
            e(f"ldp x8, x9, [sp, #{F_SC_IN + 16 * j}]")
            e(f"stp x8, x9, [x4, #{16 * j}]")
        e(f"add x4, x4, #{k * 16}")
    e(f"str x4, [sp, #{F_META + 48}]")

    e(f"ldr x1, [sp, #{F_META + 8}]")
    e("subs x1, x1, #1")
    e(f"str x1, [sp, #{F_META + 8}]")
    e(f"b.ne {grp_lbl}")

    e("mov x0, #16")
    e("smstop za")
    e("smstop sm")
    for n in range(8, 16, 2):
        e(f"ldp d{n}, d{n + 1}, [sp, #{F_D8 + 8 * (n - 8)}]")
    for n in range(19, 31, 2):
        e(f"ldp x{n}, x{n + 1}, [sp, #{F_X19 + 8 * (n - 19)}]")
    e(f"add sp, sp, #{FRAME}")
    e("ret")

    L.append(f"L_{name}_early:")
    e("mov x0, x8")
    e("ret")
    L.append(f".globl _{name}_end")
    L.append(f".globl {name}_end")
    L.append(f"_{name}_end:")
    L.append(f"{name}_end:")
    return "\n".join(L)




def emit_sme2_tweak_range0_sep(name, k):
    """Separate-buffer hybrid (16 SME2 + k scalar) sequential 0-byte kernel: SME2 writes [0..16*G),
    scalar writes [16*G..(16+k)*G) -> ZERO Apple M6/M4 SME coprocessor memory-ordering drains!
    ABI: fn(start_ctr: u64, groups: u64, key: *const u32, flags: u32, out: *mut u8) -> u64"""
    F_D8 = 0
    F_X19 = 64
    F_HOIST = 160    # 64 B
    F_SC_OUT = 224   # k * 32 <= 128 B
    F_SC_CTR = 352   # k * 4 <= 16 B
    F_META = 368     # +0=groups, +8=sme_out, +16=flags, +20=sc_base_lo, +24=sc_out
    FRAME = 416

    L = [f".globl _{name}", f".globl {name}", ".p2align 4", f"_{name}:", f"{name}:"]
    e = lambda s: L.append(f"    {s}")

    e("rdsvl x8, #1")
    e("lsr x8, x8, #2")
    e("cmp x8, #16")
    e(f"b.ne L_{name}_early")
    e(f"cbz x1, L_{name}_early")

    emit_tpidr2_and_za_save(L, name, f"L_{name}_early", 0, save_x19_off=F_X19, save_d8_off=F_D8, frame=FRAME)

    e(f"str x1, [sp, #{F_META + 0}]")
    e(f"str x4, [sp, #{F_META + 8}]")
    e(f"str w3, [sp, #{F_META + 16}]")
    e("lsl w8, w1, #4")              # 16 * groups
    e("add w8, w0, w8")              # sc_base_lo = start_lo + 16*groups
    e(f"str w8, [sp, #{F_META + 20}]")
    # sc_out = out + 16*groups * (16 if trunc16 else 32)
    e("lsl x8, x1, #8")              # 16 * groups * 16
    e("lsl x9, x1, #9")              # 16 * groups * 32
    e("tst w3, #256")
    e("csel x8, x8, x9, ne")
    e("add x8, x4, x8")
    e(f"str x8, [sp, #{F_META + 24}]")

    e("smstart sm")
    e("smstart za")
    e("ptrue p0.s")
    e("mov w12, #0")
    e("mov w13, #4")
    e("mov w14, #8")
    e("mov w15, #12")

    e("ldr w8, [x2, #0]")
    e(f"str w8, [sp, #{F_HOIST + 0}]")
    e("dup z0.s, w8")
    e("ldr w8, [x2, #16]")
    e(f"str w8, [sp, #{F_HOIST + 16}]")
    e("dup z4.s, w8")
    e(f"mov w8, #{IV[0] & 0xffff}")
    e(f"movk w8, #{IV[0] >> 16}, lsl #16")
    e(f"str w8, [sp, #{F_HOIST + 32}]")
    e("dup z8.s, w8")
    e("mov z12.s, #0")
    e(f"str wzr, [sp, #{F_HOIST + 48}]")
    emit_scalar_col_hoist(L, 1, "x2", ["lsr x10, x0, #32"], dst_off=F_HOIST, dst_z_base=0)
    emit_scalar_col_hoist(L, 2, "x2", ["mov w10, #0"], dst_off=F_HOIST, dst_z_base=0)
    emit_scalar_col_hoist(L, 3, "x2", ["and w10, w3, #0xff"], dst_off=F_HOIST, dst_z_base=0)

    e("mov za3h.s[w12, 0:3], { z0.s - z3.s }")
    e("mov za3h.s[w13, 0:3], { z4.s - z7.s }")
    e("mov za2h.s[w12, 0:3], { z8.s - z11.s }")
    e("mov za2h.s[w13, 0:3], { z12.s - z15.s }")

    e("index z16.s, w0, #1")
    e("mov z17.s, #16")

    sme = []
    se = lambda s: sme.append(f"    {s}")
    for r in range(7):
        for quads, base in ((COLS, 0), (DIAGS, 8)):
            active = quads[:1] if (r == 0 and base == 0) else quads
            for a, b, _, _ in active:
                se(f"add z{a}.s, z{a}.s, z{b}.s")
            for a, _, _, d in active:
                se(f"xar z{d}.s, z{d}.s, z{a}.s, #16")
            for _, _, c, d in active:
                se(f"add z{c}.s, z{c}.s, z{d}.s")
            for _, b, c, _ in active:
                se(f"xar z{b}.s, z{b}.s, z{c}.s, #12")
            for a, b, _, _ in active:
                se(f"add z{a}.s, z{a}.s, z{b}.s")
            for a, _, _, d in active:
                se(f"xar z{d}.s, z{d}.s, z{a}.s, #8")
            for _, _, c, d in active:
                se(f"add z{c}.s, z{c}.s, z{d}.s")
            for _, b, c, _ in active:
                se(f"xar z{b}.s, z{b}.s, z{c}.s, #7")
    for i in range(4):
        se(f"eor z{i}.d, z{i}.d, z{8 + i}.d")

    sc = []
    for j in range(k):
        sc.extend(_emit_sc_compress(0, {1, 2, 3}, F_HOIST, 0, F_SC_OUT + 32 * j, F_SC_CTR + 4 * j, False, True))
    merged = _interleave(sme, sc)

    loop_lbl = f"L_{name}_loop"
    L.append(f"{loop_lbl}:")
    e(f"ldr w8, [sp, #{F_META + 20}]")
    for j in range(k):
        e(f"str w8, [sp, #{F_SC_CTR + 4 * j}]")
        e("add w8, w8, #1")
    e(f"str w8, [sp, #{F_META + 20}]")

    e("mov { z0.s - z3.s }, za3h.s[w12, 0:3]")
    e("mov { z4.s - z7.s }, za3h.s[w13, 0:3]")
    e("mov { z8.s - z11.s }, za2h.s[w12, 0:3]")
    e("mov { z12.s - z15.s }, za2h.s[w13, 0:3]")
    e("mov z12.d, z16.d")
    L.extend(merged)

    e(f"ldr x4, [sp, #{F_META + 8}]")
    e(f"ldr w3, [sp, #{F_META + 16}]")
    e(f"tbnz w3, #8, L_{name}_t16")
    for i in range(4, 8):
        e(f"eor z{i}.d, z{i}.d, z{8 + i}.d")
    e("mov za1v.s[w12, 0:3], { z0.s - z3.s }")
    e("mov za1v.s[w13, 0:3], { z4.s - z7.s }")
    e("mov za1v.s[w14, 0:3], { z0.s - z3.s }")
    e("mov za1v.s[w15, 0:3], { z4.s - z7.s }")
    for q, sel in enumerate(ZA_SELS):
        e(f"mov {{ z0.s - z3.s }}, za1h.s[{sel}, 0:3]")
        e("ext z0.b, z0.b, z1.b, #32")
        e("ext z2.b, z2.b, z3.b, #32")
        off0 = 128 * q
        if off0 == 0:
            e("st1w { z0.s }, p0, [x4]")
        else:
            e(f"add x8, x4, #{off0}")
            e("st1w { z0.s }, p0, [x8]")
        e(f"add x8, x4, #{off0 + 64}")
        e("st1w { z2.s }, p0, [x8]")
    e("add x4, x4, #512")
    e(f"str x4, [sp, #{F_META + 8}]")
    e(f"ldr x4, [sp, #{F_META + 24}]")
    for j in range(k):
        e(f"ldp x8, x9, [sp, #{F_SC_OUT + 32 * j}]")
        e(f"ldp x10, x11, [sp, #{F_SC_OUT + 32 * j + 16}]")
        e(f"stp x8, x9, [x4, #{32 * j}]")
        e(f"stp x10, x11, [x4, #{32 * j + 16}]")
    e(f"add x4, x4, #{k * 32}")
    e(f"str x4, [sp, #{F_META + 24}]")
    e(f"b L_{name}_next")

    L.append(f"L_{name}_t16:")
    e("zip1 z4.s, z0.s, z1.s")
    e("zip2 z5.s, z0.s, z1.s")
    e("zip1 z6.s, z2.s, z3.s")
    e("zip2 z7.s, z2.s, z3.s")
    e("zip1 z0.d, z4.d, z6.d")
    e("zip2 z1.d, z4.d, z6.d")
    e("zip1 z2.d, z5.d, z7.d")
    e("zip2 z3.d, z5.d, z7.d")
    e("st1w { z0.s }, p0, [x4]")
    e("add x8, x4, #64")
    e("st1w { z1.s }, p0, [x8]")
    e("add x8, x4, #128")
    e("st1w { z2.s }, p0, [x8]")
    e("add x8, x4, #192")
    e("st1w { z3.s }, p0, [x8]")
    e("add x4, x4, #256")
    e(f"str x4, [sp, #{F_META + 8}]")
    e(f"ldr x4, [sp, #{F_META + 24}]")
    for j in range(k):
        e(f"ldp x8, x9, [sp, #{F_SC_OUT + 32 * j}]")
        e(f"stp x8, x9, [x4, #{16 * j}]")
    e(f"add x4, x4, #{k * 16}")
    e(f"str x4, [sp, #{F_META + 24}]")

    L.append(f"L_{name}_next:")
    e("add z16.s, z16.s, z17.s")
    e(f"ldr x1, [sp, #{F_META + 0}]")
    e("subs x1, x1, #1")
    e(f"str x1, [sp, #{F_META + 0}]")
    e(f"b.ne {loop_lbl}")

    e("mov x0, #16")
    e("smstop za")
    e("smstop sm")
    for n in range(8, 16, 2):
        e(f"ldp d{n}, d{n + 1}, [sp, #{F_D8 + 8 * (n - 8)}]")
    for n in range(19, 31, 2):
        e(f"ldp x{n}, x{n + 1}, [sp, #{F_X19 + 8 * (n - 19)}]")
    e(f"add sp, sp, #{FRAME}")
    e("ret")

    L.append(f"L_{name}_early:")
    e("mov x0, x8")
    e("ret")
    L.append(f".globl _{name}_end")
    L.append(f".globl {name}_end")
    L.append(f"_{name}_end:")
    L.append(f"{name}_end:")
    return "\n".join(L)


def emit_sme2_tweak_seq32_sep(name, k):
    """Separate-buffer hybrid (16 SME2 + k scalar) sequential 32-byte kernel: SME2 reads/writes
    [0..16*G), scalar reads/writes [16*G..(16+k)*G) -> ZERO Apple M6/M4 SME memory-ordering drains!
    ABI: fn(inputs: *const u8, start_ctr: u64, groups: u64, key: *const u32, flags: u32, out: *mut u8) -> u64"""
    F_D8 = 0
    F_X19 = 64
    F_HOIST = 160    # 64 B
    F_SC_IN = 224    # k * 32 <= 128 B
    F_SC_OUT = 352   # k * 32 <= 128 B
    F_SC_CTR = 480   # k * 4 <= 16 B
    F_META = 496     # +0=sme_in, +8=groups, +16=sme_out, +24=flags, +28=sc_base_lo, +32=sc_in, +40=sc_out
    FRAME = 544

    L = [f".globl _{name}", f".globl {name}", ".p2align 4", f"_{name}:", f"{name}:"]
    e = lambda s: L.append(f"    {s}")

    e("rdsvl x8, #1")
    e("lsr x8, x8, #2")
    e("cmp x8, #16")
    e(f"b.ne L_{name}_early")
    e(f"cbz x2, L_{name}_early")

    emit_tpidr2_and_za_save(L, name, f"L_{name}_early", 0, save_x19_off=F_X19, save_d8_off=F_D8, frame=FRAME)

    e(f"str x0, [sp, #{F_META + 0}]")
    e(f"str x2, [sp, #{F_META + 8}]")
    e(f"str x5, [sp, #{F_META + 16}]")
    e(f"str w4, [sp, #{F_META + 24}]")
    e("lsl w8, w2, #4")              # 16 * groups
    e("add w8, w1, w8")
    e(f"str w8, [sp, #{F_META + 28}]")
    e("lsl x8, x2, #9")              # 16 * groups * 32
    e("add x9, x0, x8")
    e(f"str x9, [sp, #{F_META + 32}]")  # sc_in
    e("lsl x9, x2, #8")              # 16 * groups * 16
    e("tst w4, #256")
    e("csel x8, x9, x8, ne")
    e("add x8, x5, x8")
    e(f"str x8, [sp, #{F_META + 40}]")  # sc_out

    e("smstart sm")
    e("smstart za")
    e("ptrue p0.s")
    e("mov x8, #8")
    e("whilelo p1.s, xzr, x8")
    e("mov w12, #0")
    e("mov w13, #4")
    e("mov w14, #8")
    e("mov w15, #12")

    for i in range(8):
        e(f"ldr w8, [x3, #{4 * i}]")
        e(f"str w8, [sp, #{F_HOIST + 4 * i}]")
        e(f"dup z{i}.s, w8")
    for i in range(4):
        e(f"mov w8, #{IV[i] & 0xffff}")
        e(f"movk w8, #{IV[i] >> 16}, lsl #16")
        e(f"str w8, [sp, #{F_HOIST + 4 * (8 + i)}]")
        e(f"dup z{8 + i}.s, w8")
    e("mov z12.s, #0")
    e(f"str wzr, [sp, #{F_HOIST + 48}]")
    e("lsr x8, x1, #32")
    e(f"str w8, [sp, #{F_HOIST + 52}]")
    e("dup z13.s, w8")
    e("mov w8, #32")
    e(f"str w8, [sp, #{F_HOIST + 56}]")
    e("mov z14.s, #32")
    e("and w8, w4, #0xff")
    e(f"str w8, [sp, #{F_HOIST + 60}]")
    e("dup z15.s, w8")
    e("mov za3h.s[w12, 0:3], { z0.s - z3.s }")
    e("mov za3h.s[w13, 0:3], { z4.s - z7.s }")
    e("mov za2h.s[w12, 0:3], { z8.s - z11.s }")
    e("mov za2h.s[w13, 0:3], { z12.s - z15.s }")

    e("index z24.s, w1, #1")
    e("mov z25.s, #16")

    sme = []
    se = lambda s: sme.append(f"    {s}")
    for r in range(7):
        sched = SCHEDULE[r]
        for quads, base in ((COLS, 0), (DIAGS, 8)):
            cols = [(ai, bi, ci, di, sched[base + idx], sched[base + idx + 1])
                    for (ai, bi, ci, di), idx in zip(quads, range(0, 8, 2))]
            for a, b, _, _, _, _ in cols:
                se(f"add z{a}.s, z{a}.s, z{b}.s")
            for a, _, _, _, mx, _ in cols:
                if mx < 8:
                    se(f"add z{a}.s, z{a}.s, z{16 + mx}.s")
            for a, _, _, d, _, _ in cols:
                se(f"xar z{d}.s, z{d}.s, z{a}.s, #16")
            for _, _, c, d, _, _ in cols:
                se(f"add z{c}.s, z{c}.s, z{d}.s")
            for _, b, c, _, _, _ in cols:
                se(f"xar z{b}.s, z{b}.s, z{c}.s, #12")
            for a, b, _, _, _, _ in cols:
                se(f"add z{a}.s, z{a}.s, z{b}.s")
            for a, _, _, _, _, my in cols:
                if my < 8:
                    se(f"add z{a}.s, z{a}.s, z{16 + my}.s")
            for a, _, _, d, _, _ in cols:
                se(f"xar z{d}.s, z{d}.s, z{a}.s, #8")
            for _, _, c, d, _, _ in cols:
                se(f"add z{c}.s, z{c}.s, z{d}.s")
            for _, b, c, _, _, _ in cols:
                se(f"xar z{b}.s, z{b}.s, z{c}.s, #7")
    for i in range(4):
        se(f"eor z{i}.d, z{i}.d, z{8 + i}.d")

    sc = []
    for j in range(k):
        sc.extend(_emit_sc_compress(8, set(), F_HOIST, F_SC_IN + 32 * j, F_SC_OUT + 32 * j, F_SC_CTR + 4 * j, False, True))
    merged = _interleave(sme, sc)

    loop_lbl = f"L_{name}_loop"
    L.append(f"{loop_lbl}:")
    e(f"ldr x0, [sp, #{F_META + 0}]")
    for r_idx in range(16):
        L.extend(emit_load_row(r_idx, 32))
    e("add x0, x0, #512")
    e(f"str x0, [sp, #{F_META + 0}]")

    e(f"ldr x0, [sp, #{F_META + 32}]")
    for j in range(k):
        e(f"ldp x8, x10, [x0, #{32 * j}]")
        e(f"ldp x11, x16, [x0, #{32 * j + 16}]")
        e(f"stp x8, x10, [sp, #{F_SC_IN + 32 * j}]")
        e(f"stp x11, x16, [sp, #{F_SC_IN + 32 * j + 16}]")
    e(f"add x0, x0, #{k * 32}")
    e(f"str x0, [sp, #{F_META + 32}]")

    e(f"ldr w8, [sp, #{F_META + 28}]")
    for j in range(k):
        e(f"str w8, [sp, #{F_SC_CTR + 4 * j}]")
        e("add w8, w8, #1")
    e(f"str w8, [sp, #{F_META + 28}]")

    e("mov { z0.s - z3.s }, za3h.s[w12, 0:3]")
    e("mov { z4.s - z7.s }, za3h.s[w13, 0:3]")
    e("mov { z8.s - z11.s }, za2h.s[w12, 0:3]")
    e("mov { z12.s - z15.s }, za2h.s[w13, 0:3]")
    e("mov z12.d, z24.d")
    e("mov { z16.s - z19.s }, za0v.s[w12, 0:3]")
    e("mov { z20.s - z23.s }, za0v.s[w13, 0:3]")
    L.extend(merged)

    e(f"ldr x5, [sp, #{F_META + 16}]")
    e(f"ldr w4, [sp, #{F_META + 24}]")
    e(f"tbnz w4, #8, L_{name}_t16")
    for i in range(4, 8):
        e(f"eor z{i}.d, z{i}.d, z{8 + i}.d")
    e("mov za1v.s[w12, 0:3], { z0.s - z3.s }")
    e("mov za1v.s[w13, 0:3], { z4.s - z7.s }")
    e("mov za1v.s[w14, 0:3], { z0.s - z3.s }")
    e("mov za1v.s[w15, 0:3], { z4.s - z7.s }")
    for q, sel in enumerate(ZA_SELS):
        e(f"mov {{ z0.s - z3.s }}, za1h.s[{sel}, 0:3]")
        e("ext z0.b, z0.b, z1.b, #32")
        e("ext z2.b, z2.b, z3.b, #32")
        off0 = 128 * q
        if off0 == 0:
            e("st1w { z0.s }, p0, [x5]")
        else:
            e(f"add x8, x5, #{off0}")
            e("st1w { z0.s }, p0, [x8]")
        e(f"add x8, x5, #{off0 + 64}")
        e("st1w { z2.s }, p0, [x8]")
    e("add x5, x5, #512")
    e(f"str x5, [sp, #{F_META + 16}]")
    e(f"ldr x5, [sp, #{F_META + 40}]")
    for j in range(k):
        e(f"ldp x8, x9, [sp, #{F_SC_OUT + 32 * j}]")
        e(f"ldp x10, x11, [sp, #{F_SC_OUT + 32 * j + 16}]")
        e(f"stp x8, x9, [x5, #{32 * j}]")
        e(f"stp x10, x11, [x5, #{32 * j + 16}]")
    e(f"add x5, x5, #{k * 32}")
    e(f"str x5, [sp, #{F_META + 40}]")
    e(f"b L_{name}_next")

    L.append(f"L_{name}_t16:")
    e("zip1 z4.s, z0.s, z1.s")
    e("zip2 z5.s, z0.s, z1.s")
    e("zip1 z6.s, z2.s, z3.s")
    e("zip2 z7.s, z2.s, z3.s")
    e("zip1 z0.d, z4.d, z6.d")
    e("zip2 z1.d, z4.d, z6.d")
    e("zip1 z2.d, z5.d, z7.d")
    e("zip2 z3.d, z5.d, z7.d")
    e("st1w { z0.s }, p0, [x5]")
    e("add x8, x5, #64")
    e("st1w { z1.s }, p0, [x8]")
    e("add x8, x5, #128")
    e("st1w { z2.s }, p0, [x8]")
    e("add x8, x5, #192")
    e("st1w { z3.s }, p0, [x8]")
    e("add x5, x5, #256")
    e(f"str x5, [sp, #{F_META + 16}]")
    e(f"ldr x5, [sp, #{F_META + 40}]")
    for j in range(k):
        e(f"ldp x8, x9, [sp, #{F_SC_OUT + 32 * j}]")
        e(f"stp x8, x9, [x5, #{16 * j}]")
    e(f"add x5, x5, #{k * 16}")
    e(f"str x5, [sp, #{F_META + 40}]")

    L.append(f"L_{name}_next:")
    e("add z24.s, z24.s, z25.s")
    e(f"ldr x2, [sp, #{F_META + 8}]")
    e("subs x2, x2, #1")
    e(f"str x2, [sp, #{F_META + 8}]")
    e(f"b.ne {loop_lbl}")

    e("mov x0, #16")
    e("smstop za")
    e("smstop sm")
    for n in range(8, 16, 2):
        e(f"ldp d{n}, d{n + 1}, [sp, #{F_D8 + 8 * (n - 8)}]")
    for n in range(19, 31, 2):
        e(f"ldp x{n}, x{n + 1}, [sp, #{F_X19 + 8 * (n - 19)}]")
    e(f"add sp, sp, #{FRAME}")
    e("ret")

    L.append(f"L_{name}_early:")
    e("mov x0, x8")
    e("ret")
    L.append(f".globl _{name}_end")
    L.append(f".globl {name}_end")
    L.append(f"_{name}_end:")
    L.append(f"{name}_end:")
    return "\n".join(L)



def _emit_sc_compress_64(hoist_off, in_off, out_off, ctr_off, full32):
    """Emit one scalar 64-byte compression with arbitrary 64-bit counter at [sp + ctr_off]
    (m[0..7] live in _SC_M[0..7], m[8..15] loaded via w29 on demand)."""
    S = _SC_S
    M = _SC_M
    L = []
    e = lambda s: L.append(f"    {s}")
    for i in range(0, 8, 2):
        _ldp_w(L, M[i], M[i + 1], in_off + 4 * i)
    for i in range(0, 16, 2):
        _ldp_w(L, S[i], S[i + 1], hoist_off + 4 * i)
    e(f"ldr {S[12]}, [sp, #{ctr_off}]")
    e(f"ldr {S[13]}, [sp, #{ctr_off + 4}]")
    for r in range(7):
        sched = SCHEDULE[r]
        for quads, base in ((COLS, 0), (DIAGS, 8)):
            for q_idx, (ai, bi, ci, di) in enumerate(quads):
                a, b, c, d = S[ai], S[bi], S[ci], S[di]
                mx, my = sched[base + 2 * q_idx], sched[base + 2 * q_idx + 1]
                if mx < 8:
                    e(f"add {a}, {a}, {M[mx]}")
                else:
                    e(f"ldr w29, [sp, #{in_off + 4 * mx}]")
                    e(f"add {a}, {a}, w29")
                e(f"add {a}, {a}, {b}")
                e(f"eor {d}, {d}, {a}")
                e(f"ror {d}, {d}, #16")
                e(f"add {c}, {c}, {d}")
                e(f"eor {b}, {b}, {c}")
                e(f"ror {b}, {b}, #12")
                if my < 8:
                    e(f"add {a}, {a}, {M[my]}")
                else:
                    e(f"ldr w29, [sp, #{in_off + 4 * my}]")
                    e(f"add {a}, {a}, w29")
                e(f"add {a}, {a}, {b}")
                e(f"eor {d}, {d}, {a}")
                e(f"ror {d}, {d}, #8")
                e(f"add {c}, {c}, {d}")
                e(f"eor {b}, {b}, {c}")
                e(f"ror {b}, {b}, #7")
    for i in range(4):
        e(f"eor {S[i]}, {S[i]}, {S[8 + i]}")
    _stp_w(L, S[0], S[1], out_off)
    _stp_w(L, S[2], S[3], out_off + 8)
    if full32:
        for i in range(4):
            e(f"eor {S[4 + i]}, {S[4 + i]}, {S[12 + i]}")
        _stp_w(L, S[4], S[5], out_off + 16)
        _stp_w(L, S[6], S[7], out_off + 24)
    return L


def emit_sme2_packed_tweak64_sep(name, k):
    """Separate-buffer hybrid (16 SME2 + k scalar) packed 64-byte per-lane counter-tweak kernel:
    SME2 processes [0..16*G), scalar processes [16*G..(16+k)*G) -> ZERO SME memory-ordering drains!
    ABI: fn(inputs: *const u8, key: *const u32, flags: u32, out: *mut u8, groups: u64, counters: *const u64) -> u64"""
    F_D8 = 0
    F_X19 = 64
    F_HOIST = 160    # 64 B (key[0..7], IV[0..3], 0, 0, 64, flags)
    F_SC_IN = 224    # k * 64 <= 192 B (224..416)
    F_SC_OUT = 416   # k * 32 <= 96 B  (416..512)
    F_SC_CTR = 512   # k * 8 <= 24 B   (512..536)
    F_META = 544     # +0=sme_in, +8=groups, +16=sme_out, +24=flags, +32=sme_ctrs, +40=sc_in, +48=sc_out, +56=sc_ctrs
    FRAME = 608

    L = [f".globl _{name}", f".globl {name}", ".p2align 4", f"_{name}:", f"{name}:"]
    e = lambda s: L.append(f"    {s}")

    e("rdsvl x8, #1")
    e("lsr x8, x8, #2")
    e("cmp x8, #16")
    e(f"b.ne L_{name}_early")
    e(f"cbz x4, L_{name}_early")

    emit_tpidr2_and_za_save(L, name, f"L_{name}_early", 0, save_x19_off=F_X19, save_d8_off=F_D8, frame=FRAME)

    e(f"str x0, [sp, #{F_META + 0}]")
    e(f"str x4, [sp, #{F_META + 8}]")
    e(f"str x3, [sp, #{F_META + 16}]")
    e(f"str w2, [sp, #{F_META + 24}]")
    e(f"str x5, [sp, #{F_META + 32}]")
    # sc_in = inputs + 16 * groups * 64 = inputs + (groups << 10)
    e("lsl x8, x4, #10")
    e("add x8, x0, x8")
    e(f"str x8, [sp, #{F_META + 40}]")
    # sc_out = out + 16 * groups * (16 if trunc16 else 32)
    e("lsl x8, x4, #9")
    e("lsl x9, x4, #8")
    e("tst w2, #256")
    e("csel x8, x9, x8, ne")
    e("add x8, x3, x8")
    e(f"str x8, [sp, #{F_META + 48}]")
    # sc_ctrs = counters + 16 * groups * 8 = counters + (groups << 7)
    e("lsl x8, x4, #7")
    e("add x8, x5, x8")
    e(f"str x8, [sp, #{F_META + 56}]")

    e("smstart sm")
    e("smstart za")
    e("ptrue p0.s")
    e("ptrue p1.s")
    e("mov w12, #0")
    e("mov w13, #4")
    e("mov w14, #8")
    e("mov w15, #12")

    for i in range(8):
        e(f"ldr w8, [x1, #{4 * i}]")
        e(f"str w8, [sp, #{F_HOIST + 4 * i}]")
        e(f"dup z{i}.s, w8")
    for i in range(4):
        e(f"mov w8, #{IV[i] & 0xffff}")
        e(f"movk w8, #{IV[i] >> 16}, lsl #16")
        e(f"str w8, [sp, #{F_HOIST + 4 * (8 + i)}]")
        e(f"dup z{8 + i}.s, w8")
    e("mov z12.s, #0")
    e(f"str wzr, [sp, #{F_HOIST + 48}]")
    e("mov z13.s, #0")
    e(f"str wzr, [sp, #{F_HOIST + 52}]")
    e("mov w8, #64")
    e(f"str w8, [sp, #{F_HOIST + 56}]")
    e("mov z14.s, #64")
    e("and w8, w2, #0xff")
    e(f"str w8, [sp, #{F_HOIST + 60}]")
    e("dup z15.s, w8")
    e("mov za3h.s[w12, 0:3], { z0.s - z3.s }")
    e("mov za3h.s[w13, 0:3], { z4.s - z7.s }")
    e("mov za2h.s[w12, 0:3], { z8.s - z11.s }")
    e("mov za2h.s[w13, 0:3], { z12.s - z15.s }")

    sme = []
    for r in range(7):
        sched = SCHEDULE[r]
        for quads, base in ((COLS, 0), (DIAGS, 8)):
            sme.extend(emit_half_round(quads, sched, base, 16))
    for i in range(4):
        sme.append(f"    eor z{i}.d, z{i}.d, z{8 + i}.d")

    sc = []
    for j in range(k):
        sc.extend(_emit_sc_compress_64(F_HOIST, F_SC_IN + 64 * j, F_SC_OUT + 32 * j, F_SC_CTR + 8 * j, True))
    merged = _interleave(sme, sc)

    loop_lbl = f"L_{name}_loop"
    L.append(f"{loop_lbl}:")
    e(f"ldr x0, [sp, #{F_META + 0}]")
    for r_idx in range(16):
        L.extend(emit_load_row(r_idx, 64))
    e("add x0, x0, #1024")
    e(f"str x0, [sp, #{F_META + 0}]")

    e(f"ldr x0, [sp, #{F_META + 40}]")
    for j in range(k):
        for q in range(4):
            e(f"ldp x8, x10, [x0, #{64 * j + 16 * q}]")
            e(f"stp x8, x10, [sp, #{F_SC_IN + 64 * j + 16 * q}]")
    e(f"add x0, x0, #{k * 64}")
    e(f"str x0, [sp, #{F_META + 40}]")

    e(f"ldr x0, [sp, #{F_META + 56}]")
    for j in range(k):
        e(f"ldr x8, [x0, #{8 * j}]")
        e(f"str x8, [sp, #{F_SC_CTR + 8 * j}]")
    e(f"add x0, x0, #{k * 8}")
    e(f"str x0, [sp, #{F_META + 56}]")

    e("mov { z0.s - z3.s }, za3h.s[w12, 0:3]")
    e("mov { z4.s - z7.s }, za3h.s[w13, 0:3]")
    e("mov { z8.s - z11.s }, za2h.s[w12, 0:3]")
    e("mov { z12.s - z15.s }, za2h.s[w13, 0:3]")
    e(f"ldr x5, [sp, #{F_META + 32}]")
    e("ld1w { z16.s }, p0/z, [x5]")
    e("add x8, x5, #64")
    e("ld1w { z17.s }, p0/z, [x8]")
    e("uzp1 z12.s, z16.s, z17.s")
    e("uzp2 z13.s, z16.s, z17.s")
    e("add x5, x5, #128")
    e(f"str x5, [sp, #{F_META + 32}]")

    e("mov { z16.s - z19.s }, za0v.s[w12, 0:3]")
    e("mov { z20.s - z23.s }, za0v.s[w13, 0:3]")
    e("mov { z24.s - z27.s }, za0v.s[w14, 0:3]")
    e("mov { z28.s - z31.s }, za0v.s[w15, 0:3]")
    L.extend(merged)

    e(f"ldr x3, [sp, #{F_META + 16}]")
    e(f"ldr w2, [sp, #{F_META + 24}]")
    e(f"tbnz w2, #8, L_{name}_t16")
    for i in range(4, 8):
        e(f"eor z{i}.d, z{i}.d, z{8 + i}.d")
    e("mov za1v.s[w12, 0:3], { z0.s - z3.s }")
    e("mov za1v.s[w13, 0:3], { z4.s - z7.s }")
    e("mov za1v.s[w14, 0:3], { z0.s - z3.s }")
    e("mov za1v.s[w15, 0:3], { z4.s - z7.s }")
    for q, sel in enumerate(ZA_SELS):
        e(f"mov {{ z0.s - z3.s }}, za1h.s[{sel}, 0:3]")
        e("ext z0.b, z0.b, z1.b, #32")
        e("ext z2.b, z2.b, z3.b, #32")
        off0 = 128 * q
        if off0 == 0:
            e("st1w { z0.s }, p0, [x3]")
        else:
            e(f"add x8, x3, #{off0}")
            e("st1w { z0.s }, p0, [x8]")
        e(f"add x8, x3, #{off0 + 64}")
        e("st1w { z2.s }, p0, [x8]")
    e("add x3, x3, #512")
    e(f"str x3, [sp, #{F_META + 16}]")
    e(f"ldr x3, [sp, #{F_META + 48}]")
    for j in range(k):
        e(f"ldp x8, x9, [sp, #{F_SC_OUT + 32 * j}]")
        e(f"ldp x10, x11, [sp, #{F_SC_OUT + 32 * j + 16}]")
        e(f"stp x8, x9, [x3, #{32 * j}]")
        e(f"stp x10, x11, [x3, #{32 * j + 16}]")
    e(f"add x3, x3, #{k * 32}")
    e(f"str x3, [sp, #{F_META + 48}]")
    e(f"b L_{name}_next")

    L.append(f"L_{name}_t16:")
    e("zip1 z4.s, z0.s, z1.s")
    e("zip2 z5.s, z0.s, z1.s")
    e("zip1 z6.s, z2.s, z3.s")
    e("zip2 z7.s, z2.s, z3.s")
    e("zip1 z0.d, z4.d, z6.d")
    e("zip2 z1.d, z4.d, z6.d")
    e("zip1 z2.d, z5.d, z7.d")
    e("zip2 z3.d, z5.d, z7.d")
    e("st1w { z0.s }, p0, [x3]")
    e("add x8, x3, #64")
    e("st1w { z1.s }, p0, [x8]")
    e("add x8, x3, #128")
    e("st1w { z2.s }, p0, [x8]")
    e("add x8, x3, #192")
    e("st1w { z3.s }, p0, [x8]")
    e("add x3, x3, #256")
    e(f"str x3, [sp, #{F_META + 16}]")
    e(f"ldr x3, [sp, #{F_META + 48}]")
    for j in range(k):
        e(f"ldp x8, x9, [sp, #{F_SC_OUT + 32 * j}]")
        e(f"stp x8, x9, [x3, #{16 * j}]")
    e(f"add x3, x3, #{k * 16}")
    e(f"str x3, [sp, #{F_META + 48}]")

    L.append(f"L_{name}_next:")
    e(f"ldr x4, [sp, #{F_META + 8}]")
    e("subs x4, x4, #1")
    e(f"str x4, [sp, #{F_META + 8}]")
    e(f"b.ne {loop_lbl}")

    e("mov x0, #16")
    e("smstop za")
    e("smstop sm")
    for n in range(8, 16, 2):
        e(f"ldp d{n}, d{n + 1}, [sp, #{F_D8 + 8 * (n - 8)}]")
    for n in range(19, 31, 2):
        e(f"ldp x{n}, x{n + 1}, [sp, #{F_X19 + 8 * (n - 19)}]")
    e(f"add sp, sp, #{FRAME}")
    e("ret")

    L.append(f"L_{name}_early:")
    e("mov x0, x8")
    e("ret")
    L.append(f".globl _{name}_end")
    L.append(f".globl {name}_end")
    L.append(f"_{name}_end:")
    L.append(f"{name}_end:")
    return "\n".join(L)


def emit_sme2_tweak_merkle16(name):
    """16-lane SME2 register-resident fused binary Merkle forest walker (ONE smstart/smstop
    across optional leaf hash + all `height` Merkle levels of all `groups`!).
    ABI: fn(args: *const MerkleBatchArgs, groups: u64) -> u64
    MerkleBatchArgs (80 B):
      +0=records, +8=indices, +16=leaf_counters, +24=node_base_ctrs, +32=key, +40=out,
      +48=record_stride_bytes, +56=height, +64=level_stride, +72=flags"""
    F_D8 = 0         # 64 B (d8..d15)
    F_IDX = 64       # 64 B (16 running u32 indices)
    F_BIT = 128      # 64 B (16 per-level u32 swap bits 0/1)
    F_META = 192     # 80 B (+0=records, +8=indices, +16=leaf_ctrs, +24=node_ctrs, +32=out, +40=stride, +48=height, +56=groups, +64=flags, +72=cur_rec_base)
    FRAME = 272

    L = [f".globl _{name}", f".globl {name}", ".p2align 4", f"_{name}:", f"{name}:"]
    e = lambda s: L.append(f"    {s}")

    e("rdsvl x8, #1")
    e("lsr x8, x8, #2")
    e("cmp x8, #16")
    e(f"b.ne L_{name}_early")
    e(f"cbz x1, L_{name}_early")

    emit_tpidr2_and_za_save(L, name, f"L_{name}_early", 0, save_x19_off=None, save_d8_off=F_D8, frame=FRAME)

    # Copy MerkleBatchArgs into F_META before smstart.
    for src_off, dst_off in ((0, 0), (8, 8), (16, 16), (24, 24), (40, 32), (48, 40), (56, 48)):
        e(f"ldr x8, [x0, #{src_off}]")
        e(f"str x8, [sp, #{F_META + dst_off}]")
    e(f"str x1, [sp, #{F_META + 56}]")
    e("ldr w4, [x0, #72]")
    e("and w4, w4, #255")
    e(f"str w4, [sp, #{F_META + 64}]")
    e("ldr w5, [x0, #64]")     # level_stride_lo
    e("ldr x3, [x0, #32]")     # key pointer

    e("smstart sm")
    e("smstart za")
    e("ptrue p0.s")
    e("mov x8, #4")
    e("whilelo p1.s, xzr, x8")
    e("mov w12, #0")
    e("mov w13, #4")
    e("mov w14, #8")
    e("mov w15, #12")

    # Broadcast key[0..7] -> za3h[0..7], IV[0..3] + (0, 0, 32, flags) -> za2h[0..7].
    for i in range(8):
        e(f"ldr w8, [x3, #{4 * i}]")
        e(f"dup z{i}.s, w8")
    for i in range(4):
        e(f"mov w8, #{IV[i] & 0xffff}")
        e(f"movk w8, #{IV[i] >> 16}, lsl #16")
        e(f"dup z{8 + i}.s, w8")
    e("mov z12.s, #0")
    e("mov z13.s, #0")
    e("mov z14.s, #32")
    e("dup z15.s, w4")
    e("mov za3h.s[w12, 0:3], { z0.s - z3.s }")
    e("mov za3h.s[w13, 0:3], { z4.s - z7.s }")
    e("mov za2h.s[w12, 0:3], { z8.s - z11.s }")
    e("mov za2h.s[w13, 0:3], { z12.s - z15.s }")

    e("dup z27.s, w5")         # level_stride_lo
    e("mov z28.s, #1")         # constant 1 for swap predicate cmpeq

    def emit_load_strided16_za0(ptr_reg, stride_reg):
        for r_idx in range(16):
            sel = ZA_SELS[r_idx // 4]
            e(f"ld1w {{ za0h.s[{sel}, {r_idx % 4}] }}, p1/z, [{ptr_reg}]")
            e(f"add {ptr_reg}, {ptr_reg}, {stride_reg}")

    grp_lbl = f"L_{name}_grp"
    noleaf_lbl = f"L_{name}_noleaf"
    hlp_lbl = f"L_{name}_h"
    hdone_lbl = f"L_{name}_hdone"

    L.append(f"{grp_lbl}:")
    e(f"ldr x0, [sp, #{F_META + 0}]")    # group records base
    e(f"str x0, [sp, #{F_META + 72}]")   # cur_rec_base (will step by +16 per sibling)
    e(f"ldr x1, [sp, #{F_META + 40}]")   # record_stride_bytes
    emit_load_strided16_za0("x0", "x1")
    e(f"str x0, [sp, #{F_META + 0}]")    # next group's records base
    e("mov { z16.s - z19.s }, za0v.s[w12, 0:3]")

    # Optional 16-byte leaf compression (if leaf_counters != NULL).
    e(f"ldr x9, [sp, #{F_META + 16}]")
    e(f"cbz x9, {noleaf_lbl}")
    e("mov { z0.s - z3.s }, za3h.s[w12, 0:3]")
    e("mov { z4.s - z7.s }, za3h.s[w13, 0:3]")
    e("mov { z8.s - z11.s }, za2h.s[w12, 0:3]")
    e("mov { z12.s - z15.s }, za2h.s[w13, 0:3]")
    e("ld1w { z20.s }, p0/z, [x9]")
    e("add x8, x9, #64")
    e("ld1w { z21.s }, p0/z, [x8]")
    e("uzp1 z12.s, z20.s, z21.s")
    e("uzp2 z13.s, z20.s, z21.s")
    e("mov z14.s, #16")
    e("add x9, x9, #128")
    e(f"str x9, [sp, #{F_META + 16}]")
    for r in range(7):
        sched = SCHEDULE[r]
        for quads, base in ((COLS, 0), (DIAGS, 8)):
            cols = [(ai, bi, ci, di, sched[base + idx], sched[base + idx + 1])
                    for (ai, bi, ci, di), idx in zip(quads, range(0, 8, 2))]
            for a, b, _, _, _, _ in cols:
                e(f"add z{a}.s, z{a}.s, z{b}.s")
            for a, _, _, _, mx, _ in cols:
                if mx < 4:
                    e(f"add z{a}.s, z{a}.s, z{16 + mx}.s")
            for a, _, _, d, _, _ in cols:
                e(f"xar z{d}.s, z{d}.s, z{a}.s, #16")
            for _, _, c, d, _, _ in cols:
                e(f"add z{c}.s, z{c}.s, z{d}.s")
            for _, b, c, _, _, _ in cols:
                e(f"xar z{b}.s, z{b}.s, z{c}.s, #12")
            for a, b, _, _, _, _ in cols:
                e(f"add z{a}.s, z{a}.s, z{b}.s")
            for a, _, _, _, _, my in cols:
                if my < 4:
                    e(f"add z{a}.s, z{a}.s, z{16 + my}.s")
            for a, _, _, d, _, _ in cols:
                e(f"xar z{d}.s, z{d}.s, z{a}.s, #8")
            for _, _, c, d, _, _ in cols:
                e(f"add z{c}.s, z{c}.s, z{d}.s")
            for _, b, c, _, _, _ in cols:
                e(f"xar z{b}.s, z{b}.s, z{c}.s, #7")
    for i in range(4):
        e(f"eor z{16 + i}.d, z{i}.d, z{8 + i}.d")

    L.append(f"{noleaf_lbl}:")
    e(f"ldr x6, [sp, #{F_META + 48}]")   # height
    e(f"cbz x6, {hdone_lbl}")

    # Load 16 indices into [sp + F_IDX] and advance indices pointer.
    e(f"ldr x10, [sp, #{F_META + 8}]")
    for q in range(4):
        e(f"ldp x8, x9, [x10, #{16 * q}]")
        e(f"stp x8, x9, [sp, #{F_IDX + 16 * q}]")
    e("add x10, x10, #64")
    e(f"str x10, [sp, #{F_META + 8}]")

    # Load 16 node_base_ctrs into z25 (base_lo) and z26 (t_hi), advance pointer.
    e(f"ldr x9, [sp, #{F_META + 24}]")
    e("ld1w { z20.s }, p0/z, [x9]")
    e("add x8, x9, #64")
    e("ld1w { z21.s }, p0/z, [x8]")
    e("uzp1 z25.s, z20.s, z21.s")
    e("uzp2 z26.s, z20.s, z21.s")
    e("add x9, x9, #128")
    e(f"str x9, [sp, #{F_META + 24}]")

    # Advance cur_rec_base by +16 to sibling 0.
    e(f"ldr x7, [sp, #{F_META + 72}]")
    e("add x7, x7, #16")
    e(f"ldr x1, [sp, #{F_META + 40}]")   # record_stride_bytes

    L.append(f"{hlp_lbl}:")
    # Load 16 siblings at [x7 + i * x1] into za0h, transpose to z0..z3 via za0v!
    e("mov x0, x7")
    e("add x7, x7, #16")
    emit_load_strided16_za0("x0", "x1")
    e("mov { z0.s - z3.s }, za0v.s[w12, 0:3]")

    # Update 16 indices: bit = idx & 1 -> F_BIT, idx >>= 1 -> F_IDX.
    for lane in range(16):
        e(f"ldr w8, [sp, #{F_IDX + 4 * lane}]")
        e("and w9, w8, #1")
        e("lsr w8, w8, #1")
        e(f"str w9, [sp, #{F_BIT + 4 * lane}]")
        e(f"str w8, [sp, #{F_IDX + 4 * lane}]")

    # Predicate swap: p2 = (bit == 1) -> right = sel(p2, cur, sib), left = sel(p2, sib, cur).
    e(f"add x8, sp, #{F_BIT}")
    e("ld1w { z24.s }, p0/z, [x8]")
    e("cmpeq p2.s, p0/z, z24.s, z28.s")
    for w in range(4):
        e(f"sel z{20 + w}.s, p2, z{16 + w}.s, z{w}.s")
        e(f"sel z{16 + w}.s, p2, z{w}.s, z{16 + w}.s")

    # Load shifted idx into z24, initialize state from za3h/za2h, set counter.
    e(f"add x8, sp, #{F_IDX}")
    e("ld1w { z24.s }, p0/z, [x8]")
    e("mov { z0.s - z3.s }, za3h.s[w12, 0:3]")
    e("mov { z4.s - z7.s }, za3h.s[w13, 0:3]")
    e("mov { z8.s - z11.s }, za2h.s[w12, 0:3]")
    e("mov { z12.s - z15.s }, za2h.s[w13, 0:3]")
    e("add z12.s, z25.s, z24.s")
    e("add z25.s, z25.s, z27.s")
    e("mov z13.d, z26.d")

    # 7 BLAKE3 rounds — ZERO stack spills (m[0..7] live in z16..z23!).
    for r in range(7):
        sched = SCHEDULE[r]
        for quads, base in ((COLS, 0), (DIAGS, 8)):
            cols = [(ai, bi, ci, di, sched[base + idx], sched[base + idx + 1])
                    for (ai, bi, ci, di), idx in zip(quads, range(0, 8, 2))]
            for a, b, _, _, _, _ in cols:
                e(f"add z{a}.s, z{a}.s, z{b}.s")
            for a, _, _, _, mx, _ in cols:
                if mx < 8:
                    e(f"add z{a}.s, z{a}.s, z{16 + mx}.s")
            for a, _, _, d, _, _ in cols:
                e(f"xar z{d}.s, z{d}.s, z{a}.s, #16")
            for _, _, c, d, _, _ in cols:
                e(f"add z{c}.s, z{c}.s, z{d}.s")
            for _, b, c, _, _, _ in cols:
                e(f"xar z{b}.s, z{b}.s, z{c}.s, #12")
            for a, b, _, _, _, _ in cols:
                e(f"add z{a}.s, z{a}.s, z{b}.s")
            for a, _, _, _, _, my in cols:
                if my < 8:
                    e(f"add z{a}.s, z{a}.s, z{16 + my}.s")
            for a, _, _, d, _, _ in cols:
                e(f"xar z{d}.s, z{d}.s, z{a}.s, #8")
            for _, _, c, d, _, _ in cols:
                e(f"add z{c}.s, z{c}.s, z{d}.s")
            for _, b, c, _, _, _ in cols:
                e(f"xar z{b}.s, z{b}.s, z{c}.s, #7")
    for i in range(4):
        e(f"eor z{16 + i}.d, z{i}.d, z{8 + i}.d")

    e("subs x6, x6, #1")
    e(f"b.ne {hlp_lbl}")

    L.append(f"{hdone_lbl}:")
    # Unpack 16 x 16-byte roots from z16..z19 -> [out] and advance out += 256.
    e(f"ldr x5, [sp, #{F_META + 32}]")
    e("zip1 z4.s, z16.s, z17.s")
    e("zip2 z5.s, z16.s, z17.s")
    e("zip1 z6.s, z18.s, z19.s")
    e("zip2 z7.s, z18.s, z19.s")
    e("zip1 z0.d, z4.d, z6.d")
    e("zip2 z1.d, z4.d, z6.d")
    e("zip1 z2.d, z5.d, z7.d")
    e("zip2 z3.d, z5.d, z7.d")
    e("st1w { z0.s }, p0, [x5]")
    e("add x8, x5, #64")
    e("st1w { z1.s }, p0, [x8]")
    e("add x8, x5, #128")
    e("st1w { z2.s }, p0, [x8]")
    e("add x8, x5, #192")
    e("st1w { z3.s }, p0, [x8]")
    e("add x5, x5, #256")
    e(f"str x5, [sp, #{F_META + 32}]")

    e(f"ldr x2, [sp, #{F_META + 56}]")
    e("subs x2, x2, #1")
    e(f"str x2, [sp, #{F_META + 56}]")
    e(f"b.ne {grp_lbl}")

    e("mov x0, #16")
    e("smstop za")
    e("smstop sm")
    for n in range(8, 16, 2):
        e(f"ldp d{n}, d{n + 1}, [sp, #{F_D8 + 8 * (n - 8)}]")
    e(f"add sp, sp, #{FRAME}")
    e("ret")

    L.append(f"L_{name}_early:")
    e("mov x0, x8")
    e("ret")
    L.append(f".globl _{name}_end")
    L.append(f".globl {name}_end")
    L.append(f"_{name}_end:")
    L.append(f"{name}_end:")
    return "\n".join(L)


def main():
    parts = [
        "// Generated by tools/gen_packed_sme2.py; direct-load SME2 Packed<16/32/64>, PackedTweak<16/32/64>, xof0, and tweak_{chain16,chain16_strided,range0,range16,seq32,merkle16} contracts in its header.",
        ".arch armv9-a+sme2\n.text",
    ]
    for n in (16, 32, 64):
        parts.append(emit_kernel(f"blake3_servil_sme2_packed{n}", n))
    for n in (16, 32, 64):
        parts.append(emit_kernel(f"blake3_servil_sme2_packed_tweak{n}", n, tweak=True))
    parts.append(emit_sme2_tweak_chain16("blake3_servil_sme2_tweak_chain16"))
    parts.append(emit_sme2_tweak_chain16_strided("blake3_servil_sme2_tweak_chain16_strided"))
    parts.append(emit_sme2_xof0("blake3_servil_sme2_xof0"))
    parts.append(emit_sme2_xof0("blake3_servil_sme2_tweak_range0", range0=True))
    parts.append(emit_sme2_tweak_range16("blake3_servil_sme2_tweak_range16"))
    parts.append(emit_sme2_tweak_seq32("blake3_servil_sme2_tweak_seq32"))
    parts.append(emit_sme2_tweak_chain16_strided_sep("blake3_servil_sme2_tweak_chain16_strided_h18", 2))
    parts.append(emit_sme2_tweak_range0_sep("blake3_servil_sme2_tweak_range0_h18", 2))
    parts.append(emit_sme2_tweak_seq32_sep("blake3_servil_sme2_tweak_seq32_h19", 3))
    parts.append(emit_sme2_packed_tweak64_sep("blake3_servil_sme2_packed_tweak64_h19", 3))
    parts.append(emit_sme2_tweak_merkle16("blake3_servil_sme2_tweak_merkle16"))
    parts.append('#if defined(__ELF__) && defined(__linux__)\n.section .note.GNU-stack,"",@progbits\n#endif')
    print("\n\n".join(parts))


if __name__ == "__main__":
    main()
