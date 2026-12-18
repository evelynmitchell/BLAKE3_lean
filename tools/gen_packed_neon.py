#!/usr/bin/env python3
"""Generate direct-load AArch64 NEON dual-quad + 3 zero-spill sequential scalar
(8+3 = 11 lanes/group) kernels for Packed<16>, Packed<32>, and
Packed<64> (#501, #639).

AArch64 ABI:
  fn(input: *const u8, groups: u64, key: *const u32, flags: u32, out: *mut u8)
     x0                x1           x2               w3          x4
Hashes `11 * groups` contiguous packed messages in one call with zero 8 KiB
stack expansion, zero pointer table, zero scalar stack spills, and all
zero-word message loads/adds omitted at generation time.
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
ROT8_TABLE = [1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 13, 14, 15, 12]

F_SC = 0        # 3 scalar lane digests (3 * 32 = 96 B; offset <= 88 < 252 for stp w!)
F_IVT = 96      # IV[0..4] (16 B; offset <= 104 < 252 for stp/ldp w!)
F_ROT8 = 112    # ROT8_TABLE (16 B)
F_X19 = 128     # x19..x30 (96 B; offset <= 208 < 504 for stp x!)
F_D8 = 224      # d8..d15 (64 B; offset <= 272 < 504 for stp d!)
F_DSPILL = 288  # unit 1 spilled d row (64 B)
F_MSG0 = 352    # unit 0 transposed msg words (up to 16*16 = 256 B)
F_MSG1 = 608    # unit 1 transposed msg words (256 B)
F_GROUPS = 864  # remaining groups counter (u64)
FRAME = 880

SC_REGS = [f"w{i}" for i in list(range(6, 18)) + list(range(19, 23))]


def interleave(a, b):
    if not a:
        return list(b)
    if not b:
        return list(a)
    out = []
    na, nb = len(a), len(b)
    ia = ib = 0
    while ia < na or ib < nb:
        if ia < na and (ib == nb or ia * nb <= ib * na):
            out.append(a[ia])
            ia += 1
        else:
            out.append(b[ib])
            ib += 1
    return out


def scalar_one(slot, nbytes, nwords, tweak=False):
    s = SC_REGS
    L = []
    e = lambda inst: L.append(f"    {inst}")
    if nbytes > 0:
        if slot == 0:
            e("mov x24, x30")
        else:
            e(f"add x24, x30, #{nbytes * slot}")
    for i in range(0, 8, 2):
        e(f"ldp {s[i]}, {s[i + 1]}, [x26, #{4 * i}]")
    e(f"ldp {s[8]}, {s[9]}, [sp, #{F_IVT}]")
    e(f"ldp {s[10]}, {s[11]}, [sp, #{F_IVT + 8}]")
    if tweak:
        e(f"ldp {s[12]}, {s[13]}, [x29, #{8 * slot}]")
    else:
        e(f"mov {s[12]}, wzr")
        e(f"mov {s[13]}, wzr")
    e(f"mov {s[14]}, #{nbytes}")
    e(f"mov {s[15]}, w27")

    for r in range(7):
        sched = SCHEDULE[r]
        for quads, base in ((COLS, 0), (DIAGS, 8)):
            for half, (r1, r2) in ((0, (16, 12)), (1, (8, 7))):
                for (ai, bi, ci, di), k in zip(quads, range(0, 8, 2)):
                    a, b, c, d = s[ai], s[bi], s[ci], s[di]
                    word = sched[base + k + half]
                    if word < nwords:
                        e(f"ldr w23, [x24, #{4 * word}]")
                        e(f"add {a}, {a}, w23")
                    e(f"add {a}, {a}, {b}")
                    e(f"eor {d}, {d}, {a}")
                    e(f"ror {d}, {d}, #{r1}")
                    e(f"add {c}, {c}, {d}")
                    e(f"eor {b}, {b}, {c}")
                    e(f"ror {b}, {b}, #{r2}")

    for i in range(8):
        e(f"eor {s[i]}, {s[i]}, {s[i + 8]}")
    off = F_SC + 32 * slot
    for i in range(0, 8, 2):
        e(f"stp {s[i]}, {s[i + 1]}, [sp, #{off + 4 * i}]")
    return L


def neon_transpose_quad(slots, nbytes, msg_base, nwords):
    L = []
    e = lambda inst: L.append(f"    {inst}")
    for q in range(nwords // 4):
        for j in range(4):
            off = nbytes * slots[j] + 16 * q
            if off % 16 == 0:
                e(f"ldr q{j}, [x30, #{off}]")
            else:
                e(f"add x6, x30, #{off}")
                e(f"ldr q{j}, [x6]")
        e("trn1 v4.4s, v0.4s, v1.4s")
        e("trn2 v5.4s, v0.4s, v1.4s")
        e("trn1 v6.4s, v2.4s, v3.4s")
        e("trn2 v7.4s, v2.4s, v3.4s")
        e("trn1 v0.2d, v4.2d, v6.2d")
        e("trn1 v1.2d, v5.2d, v7.2d")
        e("trn2 v2.2d, v4.2d, v6.2d")
        e("trn2 v3.2d, v5.2d, v7.2d")
        e(f"stp q0, q1, [sp, #{msg_base + 64 * q}]")
        e(f"stp q2, q3, [sp, #{msg_base + 64 * q + 32}]")
    if nwords % 4 == 2:
        q = nwords // 4
        for j in range(4):
            off = nbytes * slots[j] + 16 * q
            e(f"ldr d{j}, [x30, #{off}]")
        e("trn1 v4.4s, v0.4s, v1.4s")
        e("trn2 v5.4s, v0.4s, v1.4s")
        e("trn1 v6.4s, v2.4s, v3.4s")
        e("trn2 v7.4s, v2.4s, v3.4s")
        e("trn1 v0.2d, v4.2d, v6.2d")
        e("trn1 v1.2d, v5.2d, v7.2d")
        e(f"stp q0, q1, [sp, #{msg_base + 64 * q}]")
    return L


def neon_quad_g(base_reg, ai, bi, ci, di, msg_base, mx, my, nwords):
    a = f"v{base_reg + ai}"
    b = f"v{base_reg + bi}"
    c = f"v{base_reg + ci}"
    t = "v30"
    L = []
    e = lambda inst: L.append(f"    {inst}")
    doff = F_DSPILL + 16 * (di - 12)
    e(f"ldr q29, [sp, #{doff}]")
    if mx < nwords:
        e(f"ldr q28, [sp, #{msg_base + 16 * mx}]")
        e(f"add {a}.4s, {a}.4s, v28.4s")
    e(f"add {a}.4s, {a}.4s, {b}.4s")
    e(f"eor v29.16b, v29.16b, {a}.16b")
    e("rev32 v29.8h, v29.8h")
    e(f"add {c}.4s, {c}.4s, v29.4s")
    e(f"eor {b}.16b, {b}.16b, {c}.16b")
    e(f"shl {t}.4s, {b}.4s, #20")
    e(f"sri {t}.4s, {b}.4s, #12")
    if my < nwords:
        e(f"ldr q28, [sp, #{msg_base + 16 * my}]")
        e(f"add {a}.4s, {a}.4s, v28.4s")
    e(f"add {a}.4s, {a}.4s, {t}.4s")
    e(f"eor v29.16b, v29.16b, {a}.16b")
    e("tbl v29.16b, {v29.16b}, v31.16b")
    e(f"add {c}.4s, {c}.4s, v29.4s")
    e(f"str q29, [sp, #{doff}]")
    e(f"eor {t}.16b, {t}.16b, {c}.16b")
    e(f"shl {b}.4s, {t}.4s, #25")
    e(f"sri {b}.4s, {t}.4s, #7")
    return L


def neon_quad_half_step(base_reg, spill_d, quads, sched, base, msg_base, nwords):
    if spill_d:
        out = []
        for (ai, bi, ci, di), k in zip(quads, range(0, 8, 2)):
            out.extend(neon_quad_g(base_reg, ai, bi, ci, di, msg_base, sched[base + k], sched[base + k + 1], nwords))
        return out
    cols = [(f"v{base_reg + ai}", f"v{base_reg + bi}", f"v{base_reg + ci}", f"v{base_reg + di}", sched[base + k], sched[base + k + 1])
            for (ai, bi, ci, di), k in zip(quads, range(0, 8, 2))]
    home = [b for _, b, _, _, _, _ in cols]
    at, spare = list(home), "v30"
    out = []
    e = lambda inst: out.append(f"    {inst}")
    for a, _, _, _, mx, _ in cols:
        if mx < nwords:
            e(f"ldr q28, [sp, #{msg_base + 16 * mx}]")
            e(f"add {a}.4s, {a}.4s, v28.4s")
    for a, b, _, _, _, _ in cols:
        e(f"add {a}.4s, {a}.4s, {b}.4s")
    for a, _, _, d, _, _ in cols:
        e(f"eor {d}.16b, {d}.16b, {a}.16b")
    for _, _, _, d, _, _ in cols:
        e(f"rev32 {d}.8h, {d}.8h")
    for _, _, c, d, _, _ in cols:
        e(f"add {c}.4s, {c}.4s, {d}.4s")
    for _, b, c, _, _, _ in cols:
        e(f"eor {b}.16b, {b}.16b, {c}.16b")
    for j in range(4):
        e(f"shl {spare}.4s, {at[j]}.4s, #20")
        e(f"sri {spare}.4s, {at[j]}.4s, #12")
        at[j], spare = spare, at[j]
    for a, _, _, _, _, my in cols:
        if my < nwords:
            e(f"ldr q28, [sp, #{msg_base + 16 * my}]")
            e(f"add {a}.4s, {a}.4s, v28.4s")
    for j in range(4):
        e(f"add {cols[j][0]}.4s, {cols[j][0]}.4s, {at[j]}.4s")
    for a, _, _, d, _, _ in cols:
        e(f"eor {d}.16b, {d}.16b, {a}.16b")
    for _, _, _, d, _, _ in cols:
        e(f"tbl {d}.16b, {{{d}.16b}}, v31.16b")
    for _, _, c, d, _, _ in cols:
        e(f"add {c}.4s, {c}.4s, {d}.4s")
    for j in range(4):
        e(f"eor {at[j]}.16b, {at[j]}.16b, {cols[j][2]}.16b")
    for j in reversed(range(4)):
        e(f"shl {spare}.4s, {at[j]}.4s, #25")
        e(f"sri {spare}.4s, {at[j]}.4s, #7")
        at[j], spare = spare, at[j]
    assert at == home and spare == "v30"
    return out


def neon_store_quad(base_reg, slots, stride=32, base_off=0):
    L = []
    e = lambda inst: L.append(f"    {inst}")
    t = list(range(8, 16)) if base_reg == 0 else list(range(0, 8))
    for half in (0, 4):
        h = [base_reg + half + j for j in range(4)]
        e(f"trn1 v{t[0]}.4s, v{h[0]}.4s, v{h[1]}.4s")
        e(f"trn2 v{t[1]}.4s, v{h[0]}.4s, v{h[1]}.4s")
        e(f"trn1 v{t[2]}.4s, v{h[2]}.4s, v{h[3]}.4s")
        e(f"trn2 v{t[3]}.4s, v{h[2]}.4s, v{h[3]}.4s")
        e(f"trn1 v{t[4]}.2d, v{t[0]}.2d, v{t[2]}.2d")
        e(f"trn1 v{t[5]}.2d, v{t[1]}.2d, v{t[3]}.2d")
        e(f"trn2 v{t[6]}.2d, v{t[0]}.2d, v{t[2]}.2d")
        e(f"trn2 v{t[7]}.2d, v{t[1]}.2d, v{t[3]}.2d")
        for j in range(4):
            off = stride * slots[j] + base_off + 4 * half
            e(f"str q{t[4 + j]}, [x25, #{off}]")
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
    e = lambda inst: L.append(f"    {inst}")

    done_lbl = f"L_{name}_done"
    loop_lbl = f"L_{name}_loop"

    e(f"cbz x1, {done_lbl}")

    e(f"sub sp, sp, #{FRAME}")
    for i, r in enumerate(range(19, 31, 2)):
        e(f"stp x{r}, x{r + 1}, [sp, #{F_X19 + 16 * i}]")
    for i, r in enumerate(range(8, 16, 2)):
        e(f"stp d{r}, d{r + 1}, [sp, #{F_D8 + 16 * i}]")

    # x30 = input, x26 = key, w28 = flags | (trunc16 << 8), w27 = flags & 0xff, x25 = out, x29 = counters (tweak)
    e("mov x30, x0")
    e(f"str x1, [sp, #{F_GROUPS}]")
    e("mov x26, x2")
    e("mov w28, w3")
    e("and w27, w3, #0xff")
    e("mov x25, x4")
    if tweak:
        e("mov x29, x5")

    for i in range(0, 4, 2):
        e(f"mov w6, #{IV[i] & 0xffff}")
        e(f"movk w6, #{IV[i] >> 16}, lsl #16")
        e(f"mov w7, #{IV[i + 1] & 0xffff}")
        e(f"movk w7, #{IV[i + 1] >> 16}, lsl #16")
        e(f"stp w6, w7, [sp, #{F_IVT + 4 * i}]")
    lo = sum(ROT8_TABLE[i] << (8 * i) for i in range(8))
    hi = sum(ROT8_TABLE[8 + i] << (8 * i) for i in range(8))
    for reg, val in (("x6", lo), ("x7", hi)):
        e(f"mov {reg}, #{val & 0xffff}")
        for sh in range(1, 4):
            e(f"movk {reg}, #{(val >> (16 * sh)) & 0xffff}, lsl #{16 * sh}")
    e(f"stp x6, x7, [sp, #{F_ROT8}]")
    e(f"ldr q31, [sp, #{F_ROT8}]")

    # Slots 0, 1, 2 -> 3 sequential scalars (keeps stp offsets <= 96 < 252!);
    # Slots 3..6 -> NEON unit 0; Slots 7..10 -> NEON unit 1.
    u0_slots = [3, 4, 5, 6]
    u1_slots = [7, 8, 9, 10]

    L.append(f"{loop_lbl}:")

    if nbytes > 0:
        L.extend(neon_transpose_quad(u0_slots, nbytes, F_MSG0, nwords))
        L.extend(neon_transpose_quad(u1_slots, nbytes, F_MSG1, nwords))

    for i in range(8):
        e(f"ldr w6, [x26, #{4 * i}]")
        e(f"dup v{i}.4s, w6")
        e(f"mov v{16 + i}.16b, v{i}.16b")
    for i in range(4):
        e(f"ldr w6, [sp, #{F_IVT + 4 * i}]")
        e(f"dup v{8 + i}.4s, w6")
        e(f"mov v{24 + i}.16b, v{8 + i}.16b")
    e(f"mov w6, #{nbytes}")
    e("dup v14.4s, w6")
    e("dup v15.4s, w27")
    if tweak:
        e("add x6, x29, #24")
        e("ldp q28, q29, [x6]")
        e("uzp1 v12.4s, v28.4s, v29.4s")
        e("uzp2 v13.4s, v28.4s, v29.4s")
        e("add x6, x29, #56")
        e("ldp q28, q29, [x6]")
        e("uzp1 v30.4s, v28.4s, v29.4s")
        e("uzp2 v29.4s, v28.4s, v29.4s")
        e(f"stp q30, q29, [sp, #{F_DSPILL}]")
    else:
        e("movi v12.4s, #0")
        e("movi v13.4s, #0")
        e(f"stp q12, q13, [sp, #{F_DSPILL}]")
    e(f"stp q14, q15, [sp, #{F_DSPILL + 32}]")

    neon_stream = []
    for r in range(7):
        sched = SCHEDULE[r]
        for quads, base in ((COLS, 0), (DIAGS, 8)):
            neon_stream.extend(neon_quad_half_step(0, False, quads, sched, base, F_MSG0, nwords))
            neon_stream.extend(neon_quad_half_step(16, True, quads, sched, base, F_MSG1, nwords))

    scalar_stream = []
    for s in range(3):
        scalar_stream.extend(scalar_one(s, nbytes, nwords, tweak=tweak))

    L.extend(interleave(neon_stream, scalar_stream))

    for i in range(4):
        e(f"eor v{i}.16b, v{i}.16b, v{8 + i}.16b")
        e(f"eor v{16 + i}.16b, v{16 + i}.16b, v{24 + i}.16b")

    e(f"tbnz w28, #8, L_{name}_t16")

    for s in range(3):
        e(f"ldp q28, q29, [sp, #{F_SC + 32 * s}]")
        e(f"stp q28, q29, [x25, #{32 * s}]")
    for i in range(4, 8):
        e(f"eor v{i}.16b, v{i}.16b, v{8 + i}.16b")
    L.extend(neon_store_quad(0, u0_slots))
    for i in range(4):
        e(f"ldr q28, [sp, #{F_DSPILL + 16 * i}]")
        e(f"eor v{20 + i}.16b, v{20 + i}.16b, v28.16b")
    L.extend(neon_store_quad(16, u1_slots))
    e("add x25, x25, #352")
    e(f"b L_{name}_next")

    L.append(f"L_{name}_t16:")
    for s in range(3):
        e(f"ldr q28, [sp, #{F_SC + 32 * s}]")
        e(f"str q28, [x25, #{16 * s}]")
    for base_reg, slots in ((0, u0_slots), (16, u1_slots)):
        h = [base_reg + i for i in range(4)]
        t = [8, 9, 10, 11, 12, 13, 14, 15] if base_reg == 0 else [0, 1, 2, 3, 4, 5, 6, 7]
        e(f"trn1 v{t[0]}.4s, v{h[0]}.4s, v{h[1]}.4s")
        e(f"trn2 v{t[1]}.4s, v{h[0]}.4s, v{h[1]}.4s")
        e(f"trn1 v{t[2]}.4s, v{h[2]}.4s, v{h[3]}.4s")
        e(f"trn2 v{t[3]}.4s, v{h[2]}.4s, v{h[3]}.4s")
        e(f"trn1 v{t[4]}.2d, v{t[0]}.2d, v{t[2]}.2d")
        e(f"trn1 v{t[5]}.2d, v{t[1]}.2d, v{t[3]}.2d")
        e(f"trn2 v{t[6]}.2d, v{t[0]}.2d, v{t[2]}.2d")
        e(f"trn2 v{t[7]}.2d, v{t[1]}.2d, v{t[3]}.2d")
        for j in range(4):
            e(f"str q{t[4 + j]}, [x25, #{16 * slots[j]}]")
    e("add x25, x25, #176")

    L.append(f"L_{name}_next:")
    if nbytes > 0:
        e(f"add x30, x30, #{11 * nbytes}")
    if tweak:
        e("add x29, x29, #88")
    e(f"ldr x6, [sp, #{F_GROUPS}]")
    e("subs x6, x6, #1")
    e(f"str x6, [sp, #{F_GROUPS}]")
    e(f"b.ne {loop_lbl}")

    for i, r in enumerate(range(8, 16, 2)):
        e(f"ldp d{r}, d{r + 1}, [sp, #{F_D8 + 16 * i}]")
    for i, r in enumerate(range(19, 31, 2)):
        e(f"ldp x{r}, x{r + 1}, [sp, #{F_X19 + 16 * i}]")
    e(f"add sp, sp, #{FRAME}")
    L.append(f"{done_lbl}:")
    e("ret")
    L.append(f".globl _{name}_end")
    L.append(f".globl {name}_end")
    L.append(f"_{name}_end:")
    L.append(f"{name}_end:")
    return "\n".join(L)


def emit_neon_scalar_col_hoist(L, col, key_reg, d_init_insns, mx_insn=None, my_insn=None, dst_off=0):
    """Run Round-0 quarter-round for `col` in scalar w6..w9 (a=w6, b=w7, d=w8, c=w9)
    and store into `[sp, #dst_off + 4*{col, col+4, col+8, col+12}]`."""
    e = lambda s: L.append(f"    {s}")
    e(f"ldr w6, [{key_reg}, #{4 * col}]")
    e(f"ldr w7, [{key_reg}, #{4 * (col + 4)}]")
    e("add w6, w6, w7")
    if mx_insn:
        e(mx_insn)
        e("add w6, w6, w9")
    for ins in d_init_insns:
        e(ins)
    e("eor w8, w8, w6")
    e("ror w8, w8, #16")
    e(f"mov w9, #{IV[col] & 0xffff}")
    e(f"movk w9, #{IV[col] >> 16}, lsl #16")
    e("add w9, w9, w8")
    e("eor w7, w7, w9")
    e("ror w7, w7, #12")
    e("add w6, w6, w7")
    if my_insn:
        e(my_insn)
        e("add w6, w6, w10")
    e("eor w8, w8, w6")
    e("ror w8, w8, #8")
    e("add w9, w9, w8")
    e("eor w7, w7, w9")
    e("ror w7, w7, #7")
    e(f"str w6, [sp, #{dst_off + 4 * col}]")
    e(f"str w7, [sp, #{dst_off + 4 * (col + 4)}]")
    e(f"str w9, [sp, #{dst_off + 4 * (col + 8)}]")
    e(f"str w8, [sp, #{dst_off + 4 * (col + 12)}]")


def neon_quad_half_step_subset(base_reg, spill_d, quads, sched, base, msg_base, nwords, dspill_off=F_DSPILL):
    """Same as neon_quad_half_step, but runs only `quads` (e.g. COLS[:2] or COLS[:1] when Round-0 cols are hoisted)."""
    if spill_d:
        out = []
        for (ai, bi, ci, di), k in zip(quads, range(0, 2 * len(quads), 2)):
            a, b, c = f"v{base_reg + ai}", f"v{base_reg + bi}", f"v{base_reg + ci}"
            t = "v30"
            e = lambda inst: out.append(f"    {inst}")
            doff = dspill_off + 16 * (di - 12)
            mx, my = sched[base + k], sched[base + k + 1]
            e(f"ldr q29, [sp, #{doff}]")
            if mx < nwords:
                e(f"ldr q28, [sp, #{msg_base + 16 * mx}]")
                e(f"add {a}.4s, {a}.4s, v28.4s")
            e(f"add {a}.4s, {a}.4s, {b}.4s")
            e(f"eor v29.16b, v29.16b, {a}.16b")
            e("rev32 v29.8h, v29.8h")
            e(f"add {c}.4s, {c}.4s, v29.4s")
            e(f"eor {b}.16b, {b}.16b, {c}.16b")
            e(f"shl {t}.4s, {b}.4s, #20")
            e(f"sri {t}.4s, {b}.4s, #12")
            if my < nwords:
                e(f"ldr q28, [sp, #{msg_base + 16 * my}]")
                e(f"add {a}.4s, {a}.4s, v28.4s")
            e(f"add {a}.4s, {a}.4s, {t}.4s")
            e(f"eor v29.16b, v29.16b, {a}.16b")
            e("tbl v29.16b, {v29.16b}, v31.16b")
            e(f"add {c}.4s, {c}.4s, v29.4s")
            e(f"str q29, [sp, #{doff}]")
            e(f"eor {t}.16b, {t}.16b, {c}.16b")
            e(f"shl {b}.4s, {t}.4s, #25")
            e(f"sri {b}.4s, {t}.4s, #7")
        return out
    cols = [(f"v{base_reg + ai}", f"v{base_reg + bi}", f"v{base_reg + ci}", f"v{base_reg + di}", sched[base + k], sched[base + k + 1])
            for (ai, bi, ci, di), k in zip(quads, range(0, 2 * len(quads), 2))]
    home = [b for _, b, _, _, _, _ in cols]
    at, spare = list(home), "v30"
    out = []
    e = lambda inst: out.append(f"    {inst}")
    for a, _, _, _, mx, _ in cols:
        if mx < nwords:
            e(f"ldr q28, [sp, #{msg_base + 16 * mx}]")
            e(f"add {a}.4s, {a}.4s, v28.4s")
    for a, b, _, _, _, _ in cols:
        e(f"add {a}.4s, {a}.4s, {b}.4s")
    for a, _, _, d, _, _ in cols:
        e(f"eor {d}.16b, {d}.16b, {a}.16b")
    for _, _, _, d, _, _ in cols:
        e(f"rev32 {d}.8h, {d}.8h")
    for _, _, c, d, _, _ in cols:
        e(f"add {c}.4s, {c}.4s, {d}.4s")
    for _, b, c, _, _, _ in cols:
        e(f"eor {b}.16b, {b}.16b, {c}.16b")
    for j in range(len(cols)):
        e(f"shl {spare}.4s, {at[j]}.4s, #20")
        e(f"sri {spare}.4s, {at[j]}.4s, #12")
        at[j], spare = spare, at[j]
    for a, _, _, _, _, my in cols:
        if my < nwords:
            e(f"ldr q28, [sp, #{msg_base + 16 * my}]")
            e(f"add {a}.4s, {a}.4s, v28.4s")
    for j in range(len(cols)):
        e(f"add {cols[j][0]}.4s, {cols[j][0]}.4s, {at[j]}.4s")
    for a, _, _, d, _, _ in cols:
        e(f"eor {d}.16b, {d}.16b, {a}.16b")
    for _, _, _, d, _, _ in cols:
        e(f"tbl {d}.16b, {{{d}.16b}}, v31.16b")
    for _, _, c, d, _, _ in cols:
        e(f"add {c}.4s, {c}.4s, {d}.4s")
    for j in range(len(cols)):
        e(f"eor {at[j]}.16b, {at[j]}.16b, {cols[j][2]}.16b")
    for j in reversed(range(len(cols))):
        e(f"shl {spare}.4s, {at[j]}.4s, #25")
        e(f"sri {spare}.4s, {at[j]}.4s, #7")
        at[j], spare = spare, at[j]
    assert at == home and spare == "v30"
    return out


def emit_neon_tweak_chain16(name):
    """11-lane (8 NEON + 3 zero-spill scalar) fused multi-step chain kernel:
    16 B counter-tweak chain (t increments +1/step, blen=16, R0 Cols 2&3 hoisted).
    """
    nwords = 4
    C_SC = 0       # 3 * 32 B = 96 B (slot s: +0..15 state, +16..23 ctr lo/hi)
    C_R0 = 96      # 64 B hoisted S0[0..15]
    C_ROT8 = 160   # 16 B
    C_X19 = 176    # 96 B
    C_D8 = 272     # 64 B
    C_DSPILL = 336 # 64 B
    C_MSG0 = 400   # 64 B
    C_MSG1 = 464   # 64 B
    C_CTRU0 = 528  # 32 B
    C_CTRU1 = 560  # 32 B
    C_R0V = 592    # 256 B
    C_GROUPS = 848
    C_STEPS = 856
    C_SREM = 864
    C_FRAME = 880

    L = [f".globl _{name}", f".globl {name}", ".p2align 4", f"_{name}:", f"{name}:"]
    e = lambda inst: L.append(f"    {inst}")
    done_lbl = f"L_{name}_done"
    grp_lbl = f"L_{name}_grp"
    step_lbl = f"L_{name}_step"

    e(f"cbz x1, {done_lbl}")
    e("lsr x6, x3, #32")
    e(f"cbz x6, {done_lbl}")

    e(f"sub sp, sp, #{C_FRAME}")
    for i, r in enumerate(range(19, 31, 2)):
        e(f"stp x{r}, x{r + 1}, [sp, #{C_X19 + 16 * i}]")
    for i, r in enumerate(range(8, 16, 2)):
        e(f"stp d{r}, d{r + 1}, [sp, #{C_D8 + 16 * i}]")

    e("mov x30, x0")   # inputs
    e(f"str x1, [sp, #{C_GROUPS}]")
    e("mov x26, x2")   # key
    e("and w27, w3, #0xff")  # flags
    e("lsr x6, x3, #32")
    e(f"str x6, [sp, #{C_STEPS}]")
    e("mov x25, x4")   # out
    e("mov x29, x5")   # counters/addrs

    lo = sum(ROT8_TABLE[i] << (8 * i) for i in range(8))
    hi = sum(ROT8_TABLE[8 + i] << (8 * i) for i in range(8))
    for reg, val in (("x6", lo), ("x7", hi)):
        e(f"mov {reg}, #{val & 0xffff}")
        for sh in range(1, 4):
            e(f"movk {reg}, #{(val >> (16 * sh)) & 0xffff}, lsl #{16 * sh}")
    e(f"stp x6, x7, [sp, #{C_ROT8}]")
    e(f"ldr q31, [sp, #{C_ROT8}]")

    for i, off in ((0, 0), (1, 4), (4, 16), (5, 20)):
        e(f"ldr w6, [x26, #{off}]")
        e(f"str w6, [sp, #{C_R0 + 4 * i}]")
    for i in (0, 1):
        e(f"mov w6, #{IV[i] & 0xffff}")
        e(f"movk w6, #{IV[i] >> 16}, lsl #16")
        e(f"str w6, [sp, #{C_R0 + 4 * (8 + i)}]")
    e(f"stp wzr, wzr, [sp, #{C_R0 + 48}]")
    emit_neon_scalar_col_hoist(L, 2, "x26", ["mov w8, #16"], dst_off=C_R0)
    emit_neon_scalar_col_hoist(L, 3, "x26", ["mov w8, w27"], dst_off=C_R0)
    for i in range(16):
        e(f"ldr w6, [sp, #{C_R0 + 4 * i}]")
        e("dup v0.4s, w6")
        e(f"str q0, [sp, #{C_R0V + 16 * i}]")

    u0_slots = [3, 4, 5, 6]
    u1_slots = [7, 8, 9, 10]

    L.append(f"{grp_lbl}:")
    for s in range(3):
        e(f"ldp x6, x7, [x30, #{16 * s}]")
        e(f"stp x6, x7, [sp, #{C_SC + 32 * s}]")
        e(f"ldp w6, w7, [x29, #{8 * s}]")
        e(f"stp w6, w7, [sp, #{C_SC + 32 * s + 16}]")
    L.extend(neon_transpose_quad(u0_slots, 16, C_MSG0, 4))
    L.extend(neon_transpose_quad(u1_slots, 16, C_MSG1, 4))
    e("add x6, x29, #24")
    e("ldp q0, q1, [x6]")
    e(f"stp q0, q1, [sp, #{C_CTRU0}]")
    e("add x6, x29, #56")
    e("ldp q0, q1, [x6]")
    e(f"stp q0, q1, [sp, #{C_CTRU1}]")

    e(f"ldr x6, [sp, #{C_STEPS}]")
    e(f"str x6, [sp, #{C_SREM}]")

    L.append(f"{step_lbl}:")
    for i in range(0, 12, 2):
        e(f"ldp q{i}, q{i + 1}, [sp, #{C_R0V + 16 * i}]")
        e(f"mov v{16 + i}.16b, v{i}.16b")
        e(f"mov v{17 + i}.16b, v{i + 1}.16b")
    e(f"ldp q14, q15, [sp, #{C_R0V + 16 * 14}]")
    e(f"stp q14, q15, [sp, #{C_DSPILL + 32}]")
    e(f"ldp q28, q29, [sp, #{C_CTRU0}]")
    e("uzp1 v12.4s, v28.4s, v29.4s")
    e("uzp2 v13.4s, v28.4s, v29.4s")
    e(f"ldp q28, q29, [sp, #{C_CTRU1}]")
    e("uzp1 v30.4s, v28.4s, v29.4s")
    e("uzp2 v29.4s, v28.4s, v29.4s")
    e(f"stp q30, q29, [sp, #{C_DSPILL}]")

    neon_stream = []
    for r in range(7):
        sched = SCHEDULE[r]
        for quads, base in ((COLS, 0), (DIAGS, 8)):
            active = quads[:2] if (r == 0 and base == 0) else quads
            neon_stream.extend(neon_quad_half_step_subset(0, False, active, sched, base, C_MSG0, nwords, dspill_off=C_DSPILL))
            neon_stream.extend(neon_quad_half_step_subset(16, True, active, sched, base, C_MSG1, nwords, dspill_off=C_DSPILL))

    scalar_stream = []
    st = SC_REGS
    for slot in range(3):
        boff = C_SC + 32 * slot
        for i in range(0, 16, 2):
            scalar_stream.append(f"    ldp {st[i]}, {st[i + 1]}, [sp, #{C_R0 + 4 * i}]")
        scalar_stream.append(f"    ldp {st[12]}, {st[13]}, [sp, #{boff + 16}]")
        for r in range(7):
            sched = SCHEDULE[r]
            for quads, base in ((COLS, 0), (DIAGS, 8)):
                active = quads[:2] if (r == 0 and base == 0) else quads
                for half, (r1, r2) in ((0, (16, 12)), (1, (8, 7))):
                    for (ai, bi, ci, di), q in zip(active, range(len(active))):
                        a, b, c, d = st[ai], st[bi], st[ci], st[di]
                        word = sched[base + 2 * q + half]
                        if word < nwords:
                            scalar_stream.append(f"    ldr w23, [sp, #{boff + 4 * word}]")
                            scalar_stream.append(f"    add {a}, {a}, w23")
                        scalar_stream.append(f"    add {a}, {a}, {b}")
                        scalar_stream.append(f"    eor {d}, {d}, {a}")
                        scalar_stream.append(f"    ror {d}, {d}, #{r1}")
                        scalar_stream.append(f"    add {c}, {c}, {d}")
                        scalar_stream.append(f"    eor {b}, {b}, {c}")
                        scalar_stream.append(f"    ror {b}, {b}, #{r2}")
        for i in range(4):
            scalar_stream.append(f"    eor {st[i]}, {st[i]}, {st[8 + i]}")
        scalar_stream.append(f"    stp {st[0]}, {st[1]}, [sp, #{boff}]")
        scalar_stream.append(f"    stp {st[2]}, {st[3]}, [sp, #{boff + 8}]")
        scalar_stream.append(f"    ldr x6, [sp, #{boff + 16}]")
        scalar_stream.append("    add x6, x6, #1")
        scalar_stream.append(f"    str x6, [sp, #{boff + 16}]")

    L.extend(interleave(neon_stream, scalar_stream))

    # Feedforward -> store back into C_MSG0 / C_MSG1 (v0..3 and v16..19 stay live for post-loop store!).
    for i in range(4):
        e(f"eor v{i}.16b, v{i}.16b, v{8 + i}.16b")
        e(f"eor v{16 + i}.16b, v{16 + i}.16b, v{24 + i}.16b")
    e(f"stp q0, q1, [sp, #{C_MSG0}]")
    e(f"stp q2, q3, [sp, #{C_MSG0 + 32}]")
    e(f"stp q16, q17, [sp, #{C_MSG1}]")
    e(f"stp q18, q19, [sp, #{C_MSG1 + 32}]")

    # Exact 64-bit counter increment for u0 & u1 via NEON add.2d!
    e("mov x6, #1")
    e("dup v30.2d, x6")
    e(f"ldp q28, q29, [sp, #{C_CTRU0}]")
    e("add v28.2d, v28.2d, v30.2d")
    e("add v29.2d, v29.2d, v30.2d")
    e(f"stp q28, q29, [sp, #{C_CTRU0}]")
    e(f"ldp q28, q29, [sp, #{C_CTRU1}]")
    e("add v28.2d, v28.2d, v30.2d")
    e("add v29.2d, v29.2d, v30.2d")
    e(f"stp q28, q29, [sp, #{C_CTRU1}]")

    e(f"ldr x6, [sp, #{C_SREM}]")
    e("subs x6, x6, #1")
    e(f"str x6, [sp, #{C_SREM}]")
    e(f"b.ne {step_lbl}")

    # Store 11 x 16 B outputs (v0..3 and v16..19 already hold the final state!).
    for s in range(3):
        e(f"ldr q28, [sp, #{C_SC + 32 * s}]")
        e(f"str q28, [x25, #{16 * s}]")
    for base_reg, slots in ((0, u0_slots), (16, u1_slots)):
        h = [base_reg + i for i in range(4)]
        t = [8, 9, 10, 11, 12, 13, 14, 15] if base_reg == 0 else [0, 1, 2, 3, 4, 5, 6, 7]
        e(f"trn1 v{t[0]}.4s, v{h[0]}.4s, v{h[1]}.4s")
        e(f"trn2 v{t[1]}.4s, v{h[0]}.4s, v{h[1]}.4s")
        e(f"trn1 v{t[2]}.4s, v{h[2]}.4s, v{h[3]}.4s")
        e(f"trn2 v{t[3]}.4s, v{h[2]}.4s, v{h[3]}.4s")
        e(f"trn1 v{t[4]}.2d, v{t[0]}.2d, v{t[2]}.2d")
        e(f"trn1 v{t[5]}.2d, v{t[1]}.2d, v{t[3]}.2d")
        e(f"trn2 v{t[6]}.2d, v{t[0]}.2d, v{t[2]}.2d")
        e(f"trn2 v{t[7]}.2d, v{t[1]}.2d, v{t[3]}.2d")
        for j in range(4):
            e(f"str q{t[4 + j]}, [x25, #{16 * slots[j]}]")
    e("add x25, x25, #176")
    e("add x30, x30, #176")
    e("add x29, x29, #88")

    e(f"ldr x6, [sp, #{C_GROUPS}]")
    e("subs x6, x6, #1")
    e(f"str x6, [sp, #{C_GROUPS}]")
    e(f"b.ne {grp_lbl}")

    for i, r in enumerate(range(8, 16, 2)):
        e(f"ldp d{r}, d{r + 1}, [sp, #{C_D8 + 16 * i}]")
    for i, r in enumerate(range(19, 31, 2)):
        e(f"ldp x{r}, x{r + 1}, [sp, #{C_X19 + 16 * i}]")
    e(f"add sp, sp, #{C_FRAME}")
    L.append(f"{done_lbl}:")
    e("ret")
    L.append(f".globl _{name}_end")
    L.append(f".globl {name}_end")
    L.append(f"_{name}_end:")
    L.append(f"{name}_end:")
    return "\n".join(L)


def emit_neon_xof0(name, range0=False):
    """11-lane (8 NEON + 3 zero-spill scalar) sequential 0-byte kernel (704 B/group XOF when
    range0=False, or 352 B/176 B folded outputs when range0=True).
    ABI: fn(start_ctr: u64, groups: u64, key: *const u32, flags: u32, out: *mut u8)
    Round-0 Cols 1, 2, AND 3 all hoisted once in prologue; zero message adds."""
    R_SC = 0       # 192 B: 3 scalar 64 B XOF blocks (max off 184 <= 252)
    R_R0 = 192     # 64 B: hoisted S0[0..15] (max off 248 <= 252)
    R_ROT8 = 256   # 16 B
    R_X19 = 272    # 96 B (max off 352 <= 504)
    R_D8 = 368     # 64 B (max off 416 <= 504)
    R_DSPILL = 432 # 64 B
    R_R0V = 496    # 256 B
    R_U0LO = 752   # 16 B
    R_U1LO = 768   # 16 B
    R_GROUPS = 784 # 8 B
    R_U0HI = 800   # 128 B: save u0 s[8..15] during lo32 transpose
    R_FRAME = 944

    L = [f".globl _{name}", f".globl {name}", ".p2align 4", f"_{name}:", f"{name}:"]
    e = lambda inst: L.append(f"    {inst}")
    done_lbl = f"L_{name}_done"
    loop_lbl = f"L_{name}_loop"

    e(f"cbz x1, {done_lbl}")
    e(f"sub sp, sp, #{R_FRAME}")
    for i, r in enumerate(range(19, 31, 2)):
        e(f"stp x{r}, x{r + 1}, [sp, #{R_X19 + 16 * i}]")
    for i, r in enumerate(range(8, 16, 2)):
        e(f"stp d{r}, d{r + 1}, [sp, #{R_D8 + 16 * i}]")

    e("mov w29, w0")       # base_lo (u32)
    e("lsr x24, x0, #32")  # t_hi (w24)
    e(f"str x1, [sp, #{R_GROUPS}]")
    e("mov x26, x2")       # key
    e("mov w28, w3")       # flags | (t16 << 8)
    e("and w27, w3, #0xff")
    e("mov x25, x4")       # out

    lo = sum(ROT8_TABLE[i] << (8 * i) for i in range(8))
    hi = sum(ROT8_TABLE[8 + i] << (8 * i) for i in range(8))
    for reg, val in (("x6", lo), ("x7", hi)):
        e(f"mov {reg}, #{val & 0xffff}")
        for sh in range(1, 4):
            e(f"movk {reg}, #{(val >> (16 * sh)) & 0xffff}, lsl #{16 * sh}")
    e(f"stp x6, x7, [sp, #{R_ROT8}]")
    e(f"ldr q31, [sp, #{R_ROT8}]")

    # Precompute hoisted S0[0..15] (Cols 1, 2, AND 3 finished!).
    e("ldr w6, [x26, #0]")
    e(f"str w6, [sp, #{R_R0}]")
    e("ldr w6, [x26, #16]")
    e(f"str w6, [sp, #{R_R0 + 16}]")
    e(f"mov w6, #{IV[0] & 0xffff}")
    e(f"movk w6, #{IV[0] >> 16}, lsl #16")
    e(f"str w6, [sp, #{R_R0 + 32}]")
    e(f"str wzr, [sp, #{R_R0 + 48}]")
    emit_neon_scalar_col_hoist(L, 1, "x26", ["mov w8, w24"], dst_off=R_R0)
    emit_neon_scalar_col_hoist(L, 2, "x26", ["mov w8, #0"], dst_off=R_R0)
    emit_neon_scalar_col_hoist(L, 3, "x26", ["mov w8, w27"], dst_off=R_R0)
    for i in range(16):
        e(f"ldr w6, [sp, #{R_R0 + 4 * i}]")
        e("dup v0.4s, w6")
        e(f"str q0, [sp, #{R_R0V + 16 * i}]")

    # Initialize u0 t_lo = base + {3,4,5,6} and u1 t_lo = base + {7,8,9,10}.
    for off_mem, start in ((R_U0LO, 3), (R_U1LO, 7)):
        for j in range(4):
            e(f"add w6, w29, #{start + j}")
            e(f"str w6, [sp, #{off_mem + 4 * j}]")

    u0_slots = [3, 4, 5, 6]
    u1_slots = [7, 8, 9, 10]

    L.append(f"{loop_lbl}:")
    for i in range(0, 12, 2):
        e(f"ldp q{i}, q{i + 1}, [sp, #{R_R0V + 16 * i}]")
        e(f"mov v{16 + i}.16b, v{i}.16b")
        e(f"mov v{17 + i}.16b, v{i + 1}.16b")
    e(f"ldr q12, [sp, #{R_U0LO}]")
    e(f"ldr q13, [sp, #{R_R0V + 16 * 13}]")
    e(f"ldp q14, q15, [sp, #{R_R0V + 16 * 14}]")
    e(f"ldr q28, [sp, #{R_U1LO}]")
    e(f"stp q28, q13, [sp, #{R_DSPILL}]")
    e(f"stp q14, q15, [sp, #{R_DSPILL + 32}]")

    neon_stream = []
    for r in range(7):
        sched = SCHEDULE[r]
        for quads, base in ((COLS, 0), (DIAGS, 8)):
            active = quads[:1] if (r == 0 and base == 0) else quads
            neon_stream.extend(neon_quad_half_step_subset(0, False, active, sched, base, 0, 0, dspill_off=R_DSPILL))
            neon_stream.extend(neon_quad_half_step_subset(16, True, active, sched, base, 0, 0, dspill_off=R_DSPILL))

    scalar_stream = []
    st = SC_REGS
    for slot in range(3):
        for i in range(0, 16, 2):
            scalar_stream.append(f"    ldp {st[i]}, {st[i + 1]}, [sp, #{R_R0 + 4 * i}]")
        if slot == 0:
            scalar_stream.append(f"    mov {st[12]}, w29")
        else:
            scalar_stream.append(f"    add {st[12]}, w29, #{slot}")
        for r in range(7):
            for quads, base in ((COLS, 0), (DIAGS, 8)):
                active = quads[:1] if (r == 0 and base == 0) else quads
                for half, (r1, r2) in ((0, (16, 12)), (1, (8, 7))):
                    for ai, bi, ci, di in active:
                        a, b, c, d = st[ai], st[bi], st[ci], st[di]
                        scalar_stream.append(f"    add {a}, {a}, {b}")
                        scalar_stream.append(f"    eor {d}, {d}, {a}")
                        scalar_stream.append(f"    ror {d}, {d}, #{r1}")
                        scalar_stream.append(f"    add {c}, {c}, {d}")
                        scalar_stream.append(f"    eor {b}, {b}, {c}")
                        scalar_stream.append(f"    ror {b}, {b}, #{r2}")
        for i in range(8):
            scalar_stream.append(f"    eor {st[i]}, {st[i]}, {st[i + 8]}")
        if not range0:
            off = R_SC + 64 * slot
            for i in range(0, 8, 2):
                scalar_stream.append(f"    stp {st[i]}, {st[i + 1]}, [sp, #{off + 4 * i}]")
            for i in range(0, 8, 2):
                scalar_stream.append(f"    ldp {st[0]}, {st[1]}, [x26, #{4 * i}]")
                scalar_stream.append(f"    eor {st[8 + i]}, {st[8 + i]}, {st[0]}")
                scalar_stream.append(f"    eor {st[9 + i]}, {st[9 + i]}, {st[1]}")
                scalar_stream.append(f"    stp {st[8 + i]}, {st[9 + i]}, [sp, #{off + 32 + 4 * i}]")
        else:
            off = R_SC + 32 * slot
            for i in range(0, 8, 2):
                scalar_stream.append(f"    stp {st[i]}, {st[i + 1]}, [sp, #{off + 4 * i}]")

    L.extend(interleave(neon_stream, scalar_stream))

    if not range0:
        for s in range(3):
            e(f"ldp q28, q29, [sp, #{R_SC + 64 * s}]")
            e(f"stp q28, q29, [x25, #{64 * s}]")
            e(f"ldp q28, q29, [sp, #{R_SC + 64 * s + 32}]")
            e(f"stp q28, q29, [x25, #{64 * s + 32}]")
        for i in range(0, 8, 2):
            e(f"stp q{8 + i}, q{9 + i}, [sp, #{R_U0HI + 16 * i}]")
        for i in range(8):
            e(f"eor v{i}.16b, v{i}.16b, v{8 + i}.16b")
        L.extend(neon_store_quad(0, u0_slots, stride=64, base_off=0))
        for i in range(0, 8, 2):
            e(f"ldp q{i}, q{i + 1}, [sp, #{R_U0HI + 16 * i}]")
        for i in range(8):
            e(f"ldr w6, [x26, #{4 * i}]")
            e("dup v8.4s, w6")
            e(f"eor v{i}.16b, v{i}.16b, v8.16b")
        L.extend(neon_store_quad(0, u0_slots, stride=64, base_off=32))
        for i in range(4):
            e(f"eor v{16 + i}.16b, v{16 + i}.16b, v{24 + i}.16b")
        for i in range(0, 4, 2):
            e(f"ldp q{8 + i}, q{9 + i}, [sp, #{R_DSPILL + 16 * i}]")
        for i in range(4):
            e(f"eor v{20 + i}.16b, v{20 + i}.16b, v{8 + i}.16b")
        L.extend(neon_store_quad(16, u1_slots, stride=64, base_off=0))
        for i in range(4):
            e(f"ldr w6, [x26, #{4 * i}]")
            e("dup v0.4s, w6")
            e(f"eor v{16 + i}.16b, v{24 + i}.16b, v0.16b")
        for i in range(4):
            e(f"ldr w6, [x26, #{16 + 4 * i}]")
            e("dup v0.4s, w6")
            e(f"eor v{20 + i}.16b, v{8 + i}.16b, v0.16b")
        L.extend(neon_store_quad(16, u1_slots, stride=64, base_off=32))
        e("add x25, x25, #704")
    else:
        for i in range(4):
            e(f"eor v{i}.16b, v{i}.16b, v{8 + i}.16b")
            e(f"eor v{16 + i}.16b, v{16 + i}.16b, v{24 + i}.16b")
        e(f"tbnz w28, #8, L_{name}_t16")
        for s in range(3):
            e(f"ldp q28, q29, [sp, #{R_SC + 32 * s}]")
            e(f"stp q28, q29, [x25, #{32 * s}]")
        for i in range(4, 8):
            e(f"eor v{i}.16b, v{i}.16b, v{8 + i}.16b")
        L.extend(neon_store_quad(0, u0_slots))
        for i in range(4):
            e(f"ldr q28, [sp, #{R_DSPILL + 16 * i}]")
            e(f"eor v{20 + i}.16b, v{20 + i}.16b, v28.16b")
        L.extend(neon_store_quad(16, u1_slots))
        e("add x25, x25, #352")
        e(f"b L_{name}_next")

        L.append(f"L_{name}_t16:")
        for s in range(3):
            e(f"ldr q28, [sp, #{R_SC + 32 * s}]")
            e(f"str q28, [x25, #{16 * s}]")
        for base_reg, slots in ((0, u0_slots), (16, u1_slots)):
            h = [base_reg + i for i in range(4)]
            t = [8, 9, 10, 11, 12, 13, 14, 15] if base_reg == 0 else [0, 1, 2, 3, 4, 5, 6, 7]
            e(f"trn1 v{t[0]}.4s, v{h[0]}.4s, v{h[1]}.4s")
            e(f"trn2 v{t[1]}.4s, v{h[0]}.4s, v{h[1]}.4s")
            e(f"trn1 v{t[2]}.4s, v{h[2]}.4s, v{h[3]}.4s")
            e(f"trn2 v{t[3]}.4s, v{h[2]}.4s, v{h[3]}.4s")
            e(f"trn1 v{t[4]}.2d, v{t[0]}.2d, v{t[2]}.2d")
            e(f"trn1 v{t[5]}.2d, v{t[1]}.2d, v{t[3]}.2d")
            e(f"trn2 v{t[6]}.2d, v{t[0]}.2d, v{t[2]}.2d")
            e(f"trn2 v{t[7]}.2d, v{t[1]}.2d, v{t[3]}.2d")
            for j in range(4):
                e(f"str q{t[4 + j]}, [x25, #{16 * slots[j]}]")
        e("add x25, x25, #176")
        L.append(f"L_{name}_next:")
    e("add w29, w29, #11")
    e("mov w6, #11")
    e("dup v30.4s, w6")
    e(f"ldp q28, q29, [sp, #{R_U0LO}]")
    e("add v28.4s, v28.4s, v30.4s")
    e("add v29.4s, v29.4s, v30.4s")
    e(f"stp q28, q29, [sp, #{R_U0LO}]")
    e(f"ldr x6, [sp, #{R_GROUPS}]")
    e("subs x6, x6, #1")
    e(f"str x6, [sp, #{R_GROUPS}]")
    e(f"b.ne {loop_lbl}")

    for i, r in enumerate(range(8, 16, 2)):
        e(f"ldp d{r}, d{r + 1}, [sp, #{R_D8 + 16 * i}]")
    for i, r in enumerate(range(19, 31, 2)):
        e(f"ldp x{r}, x{r + 1}, [sp, #{R_X19 + 16 * i}]")
    e(f"add sp, sp, #{R_FRAME}")
    L.append(f"{done_lbl}:")
    e("ret")
    L.append(f".globl _{name}_end")
    L.append(f".globl {name}_end")
    L.append(f"_{name}_end:")
    L.append(f"{name}_end:")
    return "\n".join(L)


def emit_neon_tweak_chain16_strided(name):
    """11-lane (8 NEON + 3 zero-spill scalar) fused multi-step 16-byte counter-tweak chain
    with arithmetic-strided initial counters (`start_ctr + lane * stride`, constant `t_hi`,
    zero counter array, zero 64-bit carry!).
    ABI: fn(inputs: *const u8, groups: u64, key: *const u32, flags_steps_stride: u64, out: *mut u8, start_ctr: u64)
    flags_steps_stride = flags_u8 | (steps_u24 << 8) | (stride_u32 << 32)."""
    C_SC = 0        # 3 * 32 B = 96 B (slot s: +0..15 state, +16 t_lo)
    C_R0 = 96       # 64 B hoisted S0[0..15] (max off 156 <= 252!)
    C_ROT8 = 160    # 16 B
    C_X19 = 176     # 96 B
    C_D8 = 272      # 64 B
    C_DSPILL = 336  # 64 B
    C_MSG0 = 400    # 64 B
    C_MSG1 = 464    # 64 B
    C_U0BASE = 528  # 16 B group base t_lo for u0
    C_U1BASE = 544  # 16 B group base t_lo for u1
    C_U0CUR = 560   # 16 B current step t_lo for u0
    C_U1CUR = 576   # 16 B current step t_lo for u1
    C_R0V = 592     # 256 B hoisted S0[0..15] as 16 x 16 B vectors
    C_GROUPS = 848  # 8 B
    C_STEPS = 856   # 8 B
    C_SREM = 864    # 8 B
    C_STRIDE = 872  # 8 B (stride_u32 in low 32, 11*stride in high 32)
    C_FRAME = 880

    L = [f".globl _{name}", f".globl {name}", ".p2align 4", f"_{name}:", f"{name}:"]
    e = lambda inst: L.append(f"    {inst}")
    done_lbl = f"L_{name}_done"
    grp_lbl = f"L_{name}_grp"
    step_lbl = f"L_{name}_step"

    e(f"cbz x1, {done_lbl}")
    e("lsr w6, w3, #8")
    e(f"cbz w6, {done_lbl}")

    e(f"sub sp, sp, #{C_FRAME}")
    for i, r in enumerate(range(19, 31, 2)):
        e(f"stp x{r}, x{r + 1}, [sp, #{C_X19 + 16 * i}]")
    for i, r in enumerate(range(8, 16, 2)):
        e(f"stp d{r}, d{r + 1}, [sp, #{C_D8 + 16 * i}]")

    e("mov x30, x0")        # inputs
    e(f"str x1, [sp, #{C_GROUPS}]")
    e("mov x26, x2")        # key
    e("and w27, w3, #0xff") # flags
    e("lsr w6, w3, #8")
    e(f"str x6, [sp, #{C_STEPS}]")
    e("mov x25, x4")        # out
    e("mov w29, w5")        # base_lo (group start)
    e("lsr x24, x5, #32")   # constant t_hi (w24)
    e("lsr x28, x3, #32")   # stride (w28)
    e("mov w6, #11")
    e("mul w7, w28, w6")    # 11 * stride
    e(f"str w28, [sp, #{C_STRIDE}]")
    e(f"str w7, [sp, #{C_STRIDE + 4}]")

    lo = sum(ROT8_TABLE[i] << (8 * i) for i in range(8))
    hi = sum(ROT8_TABLE[8 + i] << (8 * i) for i in range(8))
    for reg, val in (("x6", lo), ("x7", hi)):
        e(f"mov {reg}, #{val & 0xffff}")
        for sh in range(1, 4):
            e(f"movk {reg}, #{(val >> (16 * sh)) & 0xffff}, lsl #{16 * sh}")
    e(f"stp x6, x7, [sp, #{C_ROT8}]")
    e(f"ldr q31, [sp, #{C_ROT8}]")

    # Precompute hoisted R0 S0[0..15] (Cols 2 & 3 finished, constant t_hi in slot 13!).
    for i, off in ((0, 0), (1, 4), (4, 16), (5, 20)):
        e(f"ldr w6, [x26, #{off}]")
        e(f"str w6, [sp, #{C_R0 + 4 * i}]")
    for i in (0, 1):
        e(f"mov w6, #{IV[i] & 0xffff}")
        e(f"movk w6, #{IV[i] >> 16}, lsl #16")
        e(f"str w6, [sp, #{C_R0 + 4 * (8 + i)}]")
    e(f"stp wzr, w24, [sp, #{C_R0 + 48}]")
    emit_neon_scalar_col_hoist(L, 2, "x26", ["mov w8, #16"], dst_off=C_R0)
    emit_neon_scalar_col_hoist(L, 3, "x26", ["mov w8, w27"], dst_off=C_R0)
    for i in range(16):
        e(f"ldr w6, [sp, #{C_R0 + 4 * i}]")
        e("dup v0.4s, w6")
        e(f"str q0, [sp, #{C_R0V + 16 * i}]")

    # Initialize u0_base = base_lo + {3,4,5,6}*stride and u1_base = base_lo + {7,8,9,10}*stride.
    e("add w6, w29, w28")
    e("add w6, w6, w28")
    e("add w6, w6, w28")   # base + 3*stride
    for off_mem in (C_U0BASE, C_U1BASE):
        for j in range(4):
            e(f"str w6, [sp, #{off_mem + 4 * j}]")
            e("add w6, w6, w28")

    u0_slots = [3, 4, 5, 6]
    u1_slots = [7, 8, 9, 10]

    L.append(f"{grp_lbl}:")
    e("mov w6, w29")
    for s in range(3):
        e(f"ldp x8, x9, [x30, #{16 * s}]")
        e(f"stp x8, x9, [sp, #{C_SC + 32 * s}]")
        e(f"str w6, [sp, #{C_SC + 32 * s + 16}]")
        if s < 2:
            e("add w6, w6, w28")
    L.extend(neon_transpose_quad(u0_slots, 16, C_MSG0, 4))
    L.extend(neon_transpose_quad(u1_slots, 16, C_MSG1, 4))
    e(f"ldp q0, q1, [sp, #{C_U0BASE}]")
    e(f"stp q0, q1, [sp, #{C_U0CUR}]")

    e(f"ldr x6, [sp, #{C_STEPS}]")
    e(f"str x6, [sp, #{C_SREM}]")

    L.append(f"{step_lbl}:")
    for i in range(0, 12, 2):
        e(f"ldp q{i}, q{i + 1}, [sp, #{C_R0V + 16 * i}]")
        e(f"mov v{16 + i}.16b, v{i}.16b")
        e(f"mov v{17 + i}.16b, v{i + 1}.16b")
    e(f"ldr q12, [sp, #{C_U0CUR}]")
    e(f"ldr q13, [sp, #{C_R0V + 16 * 13}]")
    e(f"ldp q14, q15, [sp, #{C_R0V + 16 * 14}]")
    e(f"ldr q28, [sp, #{C_U1CUR}]")
    e(f"stp q28, q13, [sp, #{C_DSPILL}]")
    e(f"stp q14, q15, [sp, #{C_DSPILL + 32}]")

    neon_stream = []
    for r in range(7):
        sched = SCHEDULE[r]
        for quads, base in ((COLS, 0), (DIAGS, 8)):
            active = quads[:2] if (r == 0 and base == 0) else quads
            neon_stream.extend(neon_quad_half_step_subset(0, False, active, sched, base, C_MSG0, 4, dspill_off=C_DSPILL))
            neon_stream.extend(neon_quad_half_step_subset(16, True, active, sched, base, C_MSG1, 4, dspill_off=C_DSPILL))

    scalar_stream = []
    st = SC_REGS
    for slot in range(3):
        boff = C_SC + 32 * slot
        for i in range(0, 16, 2):
            scalar_stream.append(f"    ldp {st[i]}, {st[i + 1]}, [sp, #{C_R0 + 4 * i}]")
        scalar_stream.append(f"    ldr {st[12]}, [sp, #{boff + 16}]")
        for r in range(7):
            sched = SCHEDULE[r]
            for quads, base in ((COLS, 0), (DIAGS, 8)):
                active = quads[:2] if (r == 0 and base == 0) else quads
                for half, (r1, r2) in ((0, (16, 12)), (1, (8, 7))):
                    for (ai, bi, ci, di), q in zip(active, range(len(active))):
                        a, b, c, d = st[ai], st[bi], st[ci], st[di]
                        word = sched[base + 2 * q + half]
                        if word < 4:
                            scalar_stream.append(f"    ldr w23, [sp, #{boff + 4 * word}]")
                            scalar_stream.append(f"    add {a}, {a}, w23")
                        scalar_stream.append(f"    add {a}, {a}, {b}")
                        scalar_stream.append(f"    eor {d}, {d}, {a}")
                        scalar_stream.append(f"    ror {d}, {d}, #{r1}")
                        scalar_stream.append(f"    add {c}, {c}, {d}")
                        scalar_stream.append(f"    eor {b}, {b}, {c}")
                        scalar_stream.append(f"    ror {b}, {b}, #{r2}")
        for i in range(4):
            scalar_stream.append(f"    eor {st[i]}, {st[i]}, {st[8 + i]}")
        scalar_stream.append(f"    stp {st[0]}, {st[1]}, [sp, #{boff}]")
        scalar_stream.append(f"    stp {st[2]}, {st[3]}, [sp, #{boff + 8}]")
        scalar_stream.append(f"    ldr w6, [sp, #{boff + 16}]")
        scalar_stream.append("    add w6, w6, #1")
        scalar_stream.append(f"    str w6, [sp, #{boff + 16}]")

    L.extend(interleave(neon_stream, scalar_stream))

    for i in range(4):
        e(f"eor v{i}.16b, v{i}.16b, v{8 + i}.16b")
        e(f"eor v{16 + i}.16b, v{16 + i}.16b, v{24 + i}.16b")
    e(f"stp q0, q1, [sp, #{C_MSG0}]")
    e(f"stp q2, q3, [sp, #{C_MSG0 + 32}]")
    e(f"stp q16, q17, [sp, #{C_MSG1}]")
    e(f"stp q18, q19, [sp, #{C_MSG1 + 32}]")

    e("mov w6, #1")
    e("dup v30.4s, w6")
    e(f"ldp q28, q29, [sp, #{C_U0CUR}]")
    e("add v28.4s, v28.4s, v30.4s")
    e("add v29.4s, v29.4s, v30.4s")
    e(f"stp q28, q29, [sp, #{C_U0CUR}]")

    e(f"ldr x6, [sp, #{C_SREM}]")
    e("subs x6, x6, #1")
    e(f"str x6, [sp, #{C_SREM}]")
    e(f"b.ne {step_lbl}")

    for s in range(3):
        e(f"ldr q28, [sp, #{C_SC + 32 * s}]")
        e(f"str q28, [x25, #{16 * s}]")
    for base_reg, slots in ((0, u0_slots), (16, u1_slots)):
        h = [base_reg + i for i in range(4)]
        t = [8, 9, 10, 11, 12, 13, 14, 15] if base_reg == 0 else [0, 1, 2, 3, 4, 5, 6, 7]
        e(f"trn1 v{t[0]}.4s, v{h[0]}.4s, v{h[1]}.4s")
        e(f"trn2 v{t[1]}.4s, v{h[0]}.4s, v{h[1]}.4s")
        e(f"trn1 v{t[2]}.4s, v{h[2]}.4s, v{h[3]}.4s")
        e(f"trn2 v{t[3]}.4s, v{h[2]}.4s, v{h[3]}.4s")
        e(f"trn1 v{t[4]}.2d, v{t[0]}.2d, v{t[2]}.2d")
        e(f"trn1 v{t[5]}.2d, v{t[1]}.2d, v{t[3]}.2d")
        e(f"trn2 v{t[6]}.2d, v{t[0]}.2d, v{t[2]}.2d")
        e(f"trn2 v{t[7]}.2d, v{t[1]}.2d, v{t[3]}.2d")
        for j in range(4):
            e(f"str q{t[4 + j]}, [x25, #{16 * slots[j]}]")
    e("add x25, x25, #176")
    e("add x30, x30, #176")
    e(f"ldr w7, [sp, #{C_STRIDE + 4}]")  # 11 * stride
    e("add w29, w29, w7")
    e("dup v30.4s, w7")
    e(f"ldp q28, q29, [sp, #{C_U0BASE}]")
    e("add v28.4s, v28.4s, v30.4s")
    e("add v29.4s, v29.4s, v30.4s")
    e(f"stp q28, q29, [sp, #{C_U0BASE}]")

    e(f"ldr x6, [sp, #{C_GROUPS}]")
    e("subs x6, x6, #1")
    e(f"str x6, [sp, #{C_GROUPS}]")
    e(f"b.ne {grp_lbl}")

    for i, r in enumerate(range(8, 16, 2)):
        e(f"ldp d{r}, d{r + 1}, [sp, #{C_D8 + 16 * i}]")
    for i, r in enumerate(range(19, 31, 2)):
        e(f"ldp x{r}, x{r + 1}, [sp, #{C_X19 + 16 * i}]")
    e(f"add sp, sp, #{C_FRAME}")
    L.append(f"{done_lbl}:")
    e("ret")
    L.append(f".globl _{name}_end")
    L.append(f".globl {name}_end")
    L.append(f"_{name}_end:")
    L.append(f"{name}_end:")
    return "\n".join(L)


def emit_neon_tweak_range16(name):
    """11-lane (8 NEON + 3 zero-spill scalar) constant-16B-input sequential counter-range kernel.
    ABI: fn(input16: *const u32, start_ctr: u64, groups: u64, key: *const u32, flags: u32, out: *mut u8)
    Bit 8 of flags selects 16-byte truncated output (176 B/group vs 352 B/group).
    Round-0 Cols 1, 2, AND 3 all hoisted once in prologue."""
    R_SC = 0       # 96 B: 3 scalar 32 B digests
    R_R0 = 96      # 64 B: hoisted S0[0..15] (max off 156 <= 252)
    R_ROT8 = 160   # 16 B
    R_X19 = 176    # 96 B
    R_D8 = 272     # 64 B
    R_DSPILL = 336 # 64 B
    R_MSG = 400    # 64 B: shared broadcast input16[0..3]
    R_R0V = 464    # 256 B: hoisted S0[0..15] as 16 x 16 B vectors
    R_U0LO = 720   # 16 B: u0 t_lo = base + {3,4,5,6}
    R_U1LO = 736   # 16 B: u1 t_lo = base + {7,8,9,10}
    R_GROUPS = 752 # 8 B
    R_FRAME = 768

    L = [f".globl _{name}", f".globl {name}", ".p2align 4", f"_{name}:", f"{name}:"]
    e = lambda inst: L.append(f"    {inst}")
    done_lbl = f"L_{name}_done"
    loop_lbl = f"L_{name}_loop"

    e(f"cbz x2, {done_lbl}")
    e(f"sub sp, sp, #{R_FRAME}")
    for i, r in enumerate(range(19, 31, 2)):
        e(f"stp x{r}, x{r + 1}, [sp, #{R_X19 + 16 * i}]")
    for i, r in enumerate(range(8, 16, 2)):
        e(f"stp d{r}, d{r + 1}, [sp, #{R_D8 + 16 * i}]")

    e("mov x30, x0")       # input16
    e("mov w29, w1")       # base_lo (u32)
    e("lsr x24, x1, #32")  # t_hi (w24)
    e(f"str x2, [sp, #{R_GROUPS}]")
    e("mov x26, x3")       # key
    e("mov w28, w4")       # flags | (t16 << 8)
    e("and w27, w4, #0xff")
    e("mov x25, x5")       # out

    lo = sum(ROT8_TABLE[i] << (8 * i) for i in range(8))
    hi = sum(ROT8_TABLE[8 + i] << (8 * i) for i in range(8))
    for reg, val in (("x6", lo), ("x7", hi)):
        e(f"mov {reg}, #{val & 0xffff}")
        for sh in range(1, 4):
            e(f"movk {reg}, #{(val >> (16 * sh)) & 0xffff}, lsl #{16 * sh}")
    e(f"stp x6, x7, [sp, #{R_ROT8}]")
    e(f"ldr q31, [sp, #{R_ROT8}]")

    for i in range(4):
        e(f"ldr w6, [x30, #{4 * i}]")
        e("dup v0.4s, w6")
        e(f"str q0, [sp, #{R_MSG + 16 * i}]")

    # Precompute hoisted S0[0..15] (Cols 1, 2, AND 3 finished!).
    e("ldr w6, [x26, #0]")
    e(f"str w6, [sp, #{R_R0}]")
    e("ldr w6, [x26, #16]")
    e(f"str w6, [sp, #{R_R0 + 16}]")
    e(f"mov w6, #{IV[0] & 0xffff}")
    e(f"movk w6, #{IV[0] >> 16}, lsl #16")
    e(f"str w6, [sp, #{R_R0 + 32}]")
    e(f"str wzr, [sp, #{R_R0 + 48}]")
    emit_neon_scalar_col_hoist(L, 1, "x26", ["mov w8, w24"], mx_insn="ldr w9, [x30, #8]", my_insn="ldr w10, [x30, #12]", dst_off=R_R0)
    emit_neon_scalar_col_hoist(L, 2, "x26", ["mov w8, #16"], dst_off=R_R0)
    emit_neon_scalar_col_hoist(L, 3, "x26", ["mov w8, w27"], dst_off=R_R0)
    for i in range(16):
        e(f"ldr w6, [sp, #{R_R0 + 4 * i}]")
        e("dup v0.4s, w6")
        e(f"str q0, [sp, #{R_R0V + 16 * i}]")

    for off_mem, start in ((R_U0LO, 3), (R_U1LO, 7)):
        for j in range(4):
            e(f"add w6, w29, #{start + j}")
            e(f"str w6, [sp, #{off_mem + 4 * j}]")

    u0_slots = [3, 4, 5, 6]
    u1_slots = [7, 8, 9, 10]

    L.append(f"{loop_lbl}:")
    for i in range(0, 12, 2):
        e(f"ldp q{i}, q{i + 1}, [sp, #{R_R0V + 16 * i}]")
        e(f"mov v{16 + i}.16b, v{i}.16b")
        e(f"mov v{17 + i}.16b, v{i + 1}.16b")
    e(f"ldr q12, [sp, #{R_U0LO}]")
    e(f"ldr q13, [sp, #{R_R0V + 16 * 13}]")
    e(f"ldp q14, q15, [sp, #{R_R0V + 16 * 14}]")
    e(f"ldr q28, [sp, #{R_U1LO}]")
    e(f"stp q28, q13, [sp, #{R_DSPILL}]")
    e(f"stp q14, q15, [sp, #{R_DSPILL + 32}]")

    neon_stream = []
    for r in range(7):
        sched = SCHEDULE[r]
        for quads, base in ((COLS, 0), (DIAGS, 8)):
            active = quads[:1] if (r == 0 and base == 0) else quads
            neon_stream.extend(neon_quad_half_step_subset(0, False, active, sched, base, R_MSG, 4, dspill_off=R_DSPILL))
            neon_stream.extend(neon_quad_half_step_subset(16, True, active, sched, base, R_MSG, 4, dspill_off=R_DSPILL))

    scalar_stream = []
    st = SC_REGS
    for slot in range(3):
        for i in range(0, 16, 2):
            scalar_stream.append(f"    ldp {st[i]}, {st[i + 1]}, [sp, #{R_R0 + 4 * i}]")
        if slot == 0:
            scalar_stream.append(f"    mov {st[12]}, w29")
        else:
            scalar_stream.append(f"    add {st[12]}, w29, #{slot}")
        for r in range(7):
            sched = SCHEDULE[r]
            for quads, base in ((COLS, 0), (DIAGS, 8)):
                active = quads[:1] if (r == 0 and base == 0) else quads
                for half, (r1, r2) in ((0, (16, 12)), (1, (8, 7))):
                    for (ai, bi, ci, di), q in zip(active, range(len(active))):
                        a, b, c, d = st[ai], st[bi], st[ci], st[di]
                        word = sched[base + 2 * q + half]
                        if word < 4:
                            scalar_stream.append(f"    ldr w23, [x30, #{4 * word}]")
                            scalar_stream.append(f"    add {a}, {a}, w23")
                        scalar_stream.append(f"    add {a}, {a}, {b}")
                        scalar_stream.append(f"    eor {d}, {d}, {a}")
                        scalar_stream.append(f"    ror {d}, {d}, #{r1}")
                        scalar_stream.append(f"    add {c}, {c}, {d}")
                        scalar_stream.append(f"    eor {b}, {b}, {c}")
                        scalar_stream.append(f"    ror {b}, {b}, #{r2}")
        for i in range(8):
            scalar_stream.append(f"    eor {st[i]}, {st[i]}, {st[i + 8]}")
        off = R_SC + 32 * slot
        for i in range(0, 8, 2):
            scalar_stream.append(f"    stp {st[i]}, {st[i + 1]}, [sp, #{off + 4 * i}]")

    L.extend(interleave(neon_stream, scalar_stream))

    for i in range(4):
        e(f"eor v{i}.16b, v{i}.16b, v{8 + i}.16b")
        e(f"eor v{16 + i}.16b, v{16 + i}.16b, v{24 + i}.16b")

    e(f"tbnz w28, #8, L_{name}_t16")
    for s in range(3):
        e(f"ldp q28, q29, [sp, #{R_SC + 32 * s}]")
        e(f"stp q28, q29, [x25, #{32 * s}]")
    for i in range(4, 8):
        e(f"eor v{i}.16b, v{i}.16b, v{8 + i}.16b")
    L.extend(neon_store_quad(0, u0_slots))
    for i in range(4):
        e(f"ldr q28, [sp, #{R_DSPILL + 16 * i}]")
        e(f"eor v{20 + i}.16b, v{20 + i}.16b, v28.16b")
    L.extend(neon_store_quad(16, u1_slots))
    e("add x25, x25, #352")
    e(f"b L_{name}_next")

    L.append(f"L_{name}_t16:")
    for s in range(3):
        e(f"ldr q28, [sp, #{R_SC + 32 * s}]")
        e(f"str q28, [x25, #{16 * s}]")
    for base_reg, slots in ((0, u0_slots), (16, u1_slots)):
        h = [base_reg + i for i in range(4)]
        t = [8, 9, 10, 11, 12, 13, 14, 15] if base_reg == 0 else [0, 1, 2, 3, 4, 5, 6, 7]
        e(f"trn1 v{t[0]}.4s, v{h[0]}.4s, v{h[1]}.4s")
        e(f"trn2 v{t[1]}.4s, v{h[0]}.4s, v{h[1]}.4s")
        e(f"trn1 v{t[2]}.4s, v{h[2]}.4s, v{h[3]}.4s")
        e(f"trn2 v{t[3]}.4s, v{h[2]}.4s, v{h[3]}.4s")
        e(f"trn1 v{t[4]}.2d, v{t[0]}.2d, v{t[2]}.2d")
        e(f"trn1 v{t[5]}.2d, v{t[1]}.2d, v{t[3]}.2d")
        e(f"trn2 v{t[6]}.2d, v{t[0]}.2d, v{t[2]}.2d")
        e(f"trn2 v{t[7]}.2d, v{t[1]}.2d, v{t[3]}.2d")
        for j in range(4):
            e(f"str q{t[4 + j]}, [x25, #{16 * slots[j]}]")
    e("add x25, x25, #176")

    L.append(f"L_{name}_next:")
    e("add w29, w29, #11")
    e("mov w6, #11")
    e("dup v30.4s, w6")
    e(f"ldp q28, q29, [sp, #{R_U0LO}]")
    e("add v28.4s, v28.4s, v30.4s")
    e("add v29.4s, v29.4s, v30.4s")
    e(f"stp q28, q29, [sp, #{R_U0LO}]")
    e(f"ldr x6, [sp, #{R_GROUPS}]")
    e("subs x6, x6, #1")
    e(f"str x6, [sp, #{R_GROUPS}]")
    e(f"b.ne {loop_lbl}")

    for i, r in enumerate(range(8, 16, 2)):
        e(f"ldp d{r}, d{r + 1}, [sp, #{R_D8 + 16 * i}]")
    for i, r in enumerate(range(19, 31, 2)):
        e(f"ldp x{r}, x{r + 1}, [sp, #{R_X19 + 16 * i}]")
    e(f"add sp, sp, #{R_FRAME}")
    L.append(f"{done_lbl}:")
    e("ret")
    L.append(f".globl _{name}_end")
    L.append(f".globl {name}_end")
    L.append(f"_{name}_end:")
    L.append(f"{name}_end:")
    return "\n".join(L)


def emit_neon_tweak_seq32(name):
    """11-lane (8 NEON + 3 zero-spill scalar) sequential-counter 32-byte message kernel
    (zero counter array, constant t_hi, bit 8 of flags selects 16-byte truncated output).
    ABI: fn(inputs: *const u8, start_ctr: u64, groups: u64, key: *const u32, flags: u32, out: *mut u8)"""
    S_SC = 0        # 3 * 32 B = 96 B scalar outputs
    S_R0 = 96       # 64 B S0[0..15] (max off 156 <= 252)
    S_ROT8 = 160    # 16 B
    S_X19 = 176     # 96 B
    S_D8 = 272      # 64 B
    S_DSPILL = 336  # 64 B
    S_MSG0 = 400    # 128 B (8 x 16 B)
    S_MSG1 = 528    # 128 B (8 x 16 B)
    S_U0LO = 656    # 16 B
    S_U1LO = 672    # 16 B
    S_R0V = 688     # 256 B (16 x 16 B)
    S_GROUPS = 944  # 8 B
    S_FRAME = 960

    L = [f".globl _{name}", f".globl {name}", ".p2align 4", f"_{name}:", f"{name}:"]
    e = lambda inst: L.append(f"    {inst}")
    done_lbl = f"L_{name}_done"
    loop_lbl = f"L_{name}_loop"

    e(f"cbz x2, {done_lbl}")
    e(f"sub sp, sp, #{S_FRAME}")
    for i, r in enumerate(range(19, 31, 2)):
        e(f"stp x{r}, x{r + 1}, [sp, #{S_X19 + 16 * i}]")
    for i, r in enumerate(range(8, 16, 2)):
        e(f"stp d{r}, d{r + 1}, [sp, #{S_D8 + 16 * i}]")

    e("mov x30, x0")              # inputs ptr
    e("mov w29, w1")              # scalar lane 0 running t_lo
    e(f"str x2, [sp, #{S_GROUPS}]")
    e("mov w28, w4")              # flags | (trunc16 << 8)
    e("mov x25, x5")              # out ptr

    for i in range(8):
        e(f"ldr w6, [x3, #{4 * i}]")
        e(f"str w6, [sp, #{S_R0 + 4 * i}]")
    for i in range(4):
        e(f"mov w6, #{IV[i] & 0xffff}")
        e(f"movk w6, #{IV[i] >> 16}, lsl #16")
        e(f"str w6, [sp, #{S_R0 + 4 * (8 + i)}]")
    e(f"str wzr, [sp, #{S_R0 + 48}]")
    e("lsr x6, x1, #32")
    e(f"str w6, [sp, #{S_R0 + 52}]")
    e("mov w6, #32")
    e(f"str w6, [sp, #{S_R0 + 56}]")
    e("and w6, w4, #0xff")
    e(f"str w6, [sp, #{S_R0 + 60}]")

    for i in range(16):
        e(f"ldr w6, [sp, #{S_R0 + 4 * i}]")
        e("dup v0.4s, w6")
        e(f"str q0, [sp, #{S_R0V + 16 * i}]")

    lo, hi = 0x0407060500030201, 0x0C0F0E0D080B0A09
    for reg, val in (("x6", lo), ("x7", hi)):
        e(f"mov {reg}, #{val & 0xffff}")
        for sh in range(1, 4):
            e(f"movk {reg}, #{(val >> (16 * sh)) & 0xffff}, lsl #{16 * sh}")
    e(f"stp x6, x7, [sp, #{S_ROT8}]")
    e(f"ldr q31, [sp, #{S_ROT8}]")

    for off_mem, start in ((S_U0LO, 3), (S_U1LO, 7)):
        for j in range(4):
            e(f"add w6, w29, #{start + j}")
            e(f"str w6, [sp, #{off_mem + 4 * j}]")

    u0_slots = [3, 4, 5, 6]
    u1_slots = [7, 8, 9, 10]

    L.append(f"{loop_lbl}:")
    L.extend(neon_transpose_quad(u0_slots, 32, S_MSG0, 8))
    L.extend(neon_transpose_quad(u1_slots, 32, S_MSG1, 8))

    for i in range(0, 12, 2):
        e(f"ldp q{i}, q{i + 1}, [sp, #{S_R0V + 16 * i}]")
        e(f"mov v{16 + i}.16b, v{i}.16b")
        e(f"mov v{17 + i}.16b, v{i + 1}.16b")
    e(f"ldr q12, [sp, #{S_U0LO}]")
    e(f"ldr q13, [sp, #{S_R0V + 16 * 13}]")
    e(f"ldp q14, q15, [sp, #{S_R0V + 16 * 14}]")
    e(f"ldr q28, [sp, #{S_U1LO}]")
    e(f"stp q28, q13, [sp, #{S_DSPILL}]")
    e(f"stp q14, q15, [sp, #{S_DSPILL + 32}]")

    neon_stream = []
    for r in range(7):
        sched = SCHEDULE[r]
        for quads, base in ((COLS, 0), (DIAGS, 8)):
            neon_stream.extend(neon_quad_half_step_subset(0, False, quads, sched, base, S_MSG0, 8, dspill_off=S_DSPILL))
            neon_stream.extend(neon_quad_half_step_subset(16, True, quads, sched, base, S_MSG1, 8, dspill_off=S_DSPILL))

    scalar_stream = []
    st = SC_REGS
    for slot in range(3):
        for i in range(0, 16, 2):
            scalar_stream.append(f"    ldp {st[i]}, {st[i + 1]}, [sp, #{S_R0 + 4 * i}]")
        if slot == 0:
            scalar_stream.append(f"    mov {st[12]}, w29")
        else:
            scalar_stream.append(f"    add {st[12]}, w29, #{slot}")
        for r in range(7):
            sched = SCHEDULE[r]
            for quads, base in ((COLS, 0), (DIAGS, 8)):
                for half, (r1, r2) in ((0, (16, 12)), (1, (8, 7))):
                    for (ai, bi, ci, di), q in zip(quads, range(4)):
                        a, b, c, d = st[ai], st[bi], st[ci], st[di]
                        word = sched[base + 2 * q + half]
                        if word < 8:
                            scalar_stream.append(f"    ldr w23, [x30, #{32 * slot + 4 * word}]")
                            scalar_stream.append(f"    add {a}, {a}, w23")
                        scalar_stream.append(f"    add {a}, {a}, {b}")
                        scalar_stream.append(f"    eor {d}, {d}, {a}")
                        scalar_stream.append(f"    ror {d}, {d}, #{r1}")
                        scalar_stream.append(f"    add {c}, {c}, {d}")
                        scalar_stream.append(f"    eor {b}, {b}, {c}")
                        scalar_stream.append(f"    ror {b}, {b}, #{r2}")
        for i in range(8):
            scalar_stream.append(f"    eor {st[i]}, {st[i]}, {st[i + 8]}")
        off = S_SC + 32 * slot
        for i in range(0, 8, 2):
            scalar_stream.append(f"    stp {st[i]}, {st[i + 1]}, [sp, #{off + 4 * i}]")

    L.extend(interleave(neon_stream, scalar_stream))

    for i in range(4):
        e(f"eor v{i}.16b, v{i}.16b, v{8 + i}.16b")
        e(f"eor v{16 + i}.16b, v{16 + i}.16b, v{24 + i}.16b")

    e(f"tbnz w28, #8, L_{name}_t16")
    for s in range(3):
        e(f"ldp q28, q29, [sp, #{S_SC + 32 * s}]")
        e(f"stp q28, q29, [x25, #{32 * s}]")
    for i in range(4, 8):
        e(f"eor v{i}.16b, v{i}.16b, v{8 + i}.16b")
    L.extend(neon_store_quad(0, u0_slots))
    for i in range(4):
        e(f"ldr q28, [sp, #{S_DSPILL + 16 * i}]")
        e(f"eor v{20 + i}.16b, v{20 + i}.16b, v28.16b")
    L.extend(neon_store_quad(16, u1_slots))
    e("add x25, x25, #352")
    e(f"b L_{name}_next")

    L.append(f"L_{name}_t16:")
    for s in range(3):
        e(f"ldr q28, [sp, #{S_SC + 32 * s}]")
        e(f"str q28, [x25, #{16 * s}]")
    for base_reg, slots in ((0, u0_slots), (16, u1_slots)):
        h = [base_reg + i for i in range(4)]
        t = [8, 9, 10, 11, 12, 13, 14, 15] if base_reg == 0 else [0, 1, 2, 3, 4, 5, 6, 7]
        e(f"trn1 v{t[0]}.4s, v{h[0]}.4s, v{h[1]}.4s")
        e(f"trn2 v{t[1]}.4s, v{h[0]}.4s, v{h[1]}.4s")
        e(f"trn1 v{t[2]}.4s, v{h[2]}.4s, v{h[3]}.4s")
        e(f"trn2 v{t[3]}.4s, v{h[2]}.4s, v{h[3]}.4s")
        e(f"trn1 v{t[4]}.2d, v{t[0]}.2d, v{t[2]}.2d")
        e(f"trn1 v{t[5]}.2d, v{t[1]}.2d, v{t[3]}.2d")
        e(f"trn2 v{t[6]}.2d, v{t[0]}.2d, v{t[2]}.2d")
        e(f"trn2 v{t[7]}.2d, v{t[1]}.2d, v{t[3]}.2d")
        for j in range(4):
            e(f"str q{t[4 + j]}, [x25, #{16 * slots[j]}]")
    e("add x25, x25, #176")

    L.append(f"L_{name}_next:")
    e("add x30, x30, #352")
    e("add w29, w29, #11")
    e("mov w6, #11")
    e("dup v30.4s, w6")
    e(f"ldp q28, q29, [sp, #{S_U0LO}]")
    e("add v28.4s, v28.4s, v30.4s")
    e("add v29.4s, v29.4s, v30.4s")
    e(f"stp q28, q29, [sp, #{S_U0LO}]")
    e(f"ldr x6, [sp, #{S_GROUPS}]")
    e("subs x6, x6, #1")
    e(f"str x6, [sp, #{S_GROUPS}]")
    e(f"b.ne {loop_lbl}")

    for i, r in enumerate(range(8, 16, 2)):
        e(f"ldp d{r}, d{r + 1}, [sp, #{S_D8 + 16 * i}]")
    for i, r in enumerate(range(19, 31, 2)):
        e(f"ldp x{r}, x{r + 1}, [sp, #{S_X19 + 16 * i}]")
    e(f"add sp, sp, #{S_FRAME}")
    L.append(f"{done_lbl}:")
    e("ret")
    L.append(f".globl _{name}_end")
    L.append(f".globl {name}_end")
    L.append(f"_{name}_end:")
    L.append(f"{name}_end:")
    return "\n".join(L)




def emit_aarch64_merkle_path(name):
    """1-lane fused AArch64 integer binary Merkle authentication-path walker:
    fn(leaf_out: *mut u8, auth_path: *const u8, height: u64, leaf_index: u32,
       base_ctr: u64, level_stride: u64, key: *const u32, flags: u32)
       x0                 x1                    x2           w3
       x4             x5                 x6               w7
    Updates `leaf_out` (16 B) in place across `height` Merkle levels with zero
    per-level FFI, zero key reloads from caller memory, branchless csel swap,
    and all m[8..15]==0 additions pruned."""
    # State in w8..w17, w19..w24 (16 regs); running node in w25..w28; temps x0..x7, w29, w30.
    # Never touch x18! Save x19..x30 (96 B).
    S = ["w8", "w9", "w10", "w11", "w12", "w13", "w14", "w15", "w16", "w17", "w19", "w20", "w21", "w22", "w23", "w24"]
    NODE = ["w25", "w26", "w27", "w28"]
    F_X19 = 0       # 96 B (x19..x30)
    F_KEY = 96      # 32 B
    F_M = 128       # 32 B (left || right)
    F_ARGS = 160    # +0=leaf_out, +8=auth_path, +16=height, +24=base_ctr, +32=level_stride, +40=idx, +44=flags
    FRAME = 208

    L = [f".globl _{name}", f".globl {name}", ".p2align 4", f"_{name}:", f"{name}:"]
    e = lambda s: L.append(f"    {s}")
    done_lbl = f"L_{name}_done"
    hlp_lbl = f"L_{name}_h"

    e(f"cbz x2, {done_lbl}")
    e(f"sub sp, sp, #{FRAME}")
    for i, r in enumerate(range(19, 31, 2)):
        e(f"stp x{r}, x{r + 1}, [sp, #{F_X19 + 16 * i}]")

    e(f"str x0, [sp, #{F_ARGS + 0}]")
    e(f"str x1, [sp, #{F_ARGS + 8}]")
    e(f"str x2, [sp, #{F_ARGS + 16}]")
    e(f"str x4, [sp, #{F_ARGS + 24}]")
    e(f"str x5, [sp, #{F_ARGS + 32}]")
    e(f"str w3, [sp, #{F_ARGS + 40}]")
    e("and w7, w7, #255")
    e(f"str w7, [sp, #{F_ARGS + 44}]")

    # Copy key[0..7] to [sp + F_KEY] and load leaf into NODE[0..3].
    for i in range(0, 8, 2):
        e(f"ldp w8, w9, [x6, #{4 * i}]")
        e(f"stp w8, w9, [sp, #{F_KEY + 4 * i}]")
    e(f"ldp {NODE[0]}, {NODE[1]}, [x0, #0]")
    e(f"ldp {NODE[2]}, {NODE[3]}, [x0, #8]")

    L.append(f"{hlp_lbl}:")
    # Load 16B sibling into w0..w3, branchlessly place (NODE, sib) or (sib, NODE) into [sp + F_M].
    e(f"ldr x4, [sp, #{F_ARGS + 8}]")
    e("ldp w0, w1, [x4, #0]")
    e("ldp w2, w3, [x4, #8]")
    e("add x4, x4, #16")
    e(f"str x4, [sp, #{F_ARGS + 8}]")

    e(f"ldr w5, [sp, #{F_ARGS + 40}]")
    e("tst w5, #1")
    e("lsr w6, w5, #1")
    e(f"str w6, [sp, #{F_ARGS + 40}]")
    for i in range(4):
        sib_r = f"w{i}"
        e(f"csel w29, {sib_r}, {NODE[i]}, ne")   # left
        e(f"csel w30, {NODE[i]}, {sib_r}, ne")   # right
        e(f"str w29, [sp, #{F_M + 4 * i}]")
        e(f"str w30, [sp, #{F_M + 16 + 4 * i}]")

    # Compute 64-bit counter = base_ctr + idx_shifted; base_ctr += level_stride.
    e(f"ldr x4, [sp, #{F_ARGS + 24}]")
    e(f"ldr x5, [sp, #{F_ARGS + 32}]")
    e("add x7, x4, x5")
    e(f"str x7, [sp, #{F_ARGS + 24}]")
    e("add x4, x4, x6")

    # Load key[0..7] -> S[0..7], IV[0..3] -> S[8..11], ctr/32/flags -> S[12..15].
    for i in range(0, 8, 2):
        e(f"ldp {S[i]}, {S[i + 1]}, [sp, #{F_KEY + 4 * i}]")
    for i in range(4):
        e(f"mov {S[8 + i]}, #{IV[i] & 0xffff}")
        e(f"movk {S[8 + i]}, #{IV[i] >> 16}, lsl #16")
    e(f"mov {S[12]}, w4")
    e(f"lsr x4, x4, #32")
    e(f"mov {S[13]}, w4")
    e(f"mov {S[14]}, #32")
    e(f"ldr {S[15]}, [sp, #{F_ARGS + 44}]")

    # Load all 8 message words into w0..w7 -> ZERO memory loads inside all 7 rounds!
    M = ["w0", "w1", "w2", "w3", "w4", "w5", "w6", "w7"]
    for i in range(0, 8, 2):
        e(f"ldp {M[i]}, {M[i + 1]}, [sp, #{F_M + 4 * i}]")

    for r in range(7):
        sched = SCHEDULE[r]
        for quads, base in ((COLS, 0), (DIAGS, 8)):
            for (ai, bi, ci, di), k in zip(quads, range(0, 8, 2)):
                a, b, c, d = S[ai], S[bi], S[ci], S[di]
                mx, my = sched[base + k], sched[base + k + 1]
                if mx < 8:
                    e(f"add {a}, {a}, {M[mx]}")
                e(f"add {a}, {a}, {b}")
                e(f"eor {d}, {d}, {a}")
                e(f"ror {d}, {d}, #16")
                e(f"add {c}, {c}, {d}")
                e(f"eor {b}, {b}, {c}")
                e(f"ror {b}, {b}, #12")
                if my < 8:
                    e(f"add {a}, {a}, {M[my]}")
                e(f"add {a}, {a}, {b}")
                e(f"eor {d}, {d}, {a}")
                e(f"ror {d}, {d}, #8")
                e(f"add {c}, {c}, {d}")
                e(f"eor {b}, {b}, {c}")
                e(f"ror {b}, {b}, #7")

    for i in range(4):
        e(f"eor {NODE[i]}, {S[i]}, {S[8 + i]}")

    e(f"ldr x2, [sp, #{F_ARGS + 16}]")
    e("subs x2, x2, #1")
    e(f"str x2, [sp, #{F_ARGS + 16}]")
    e(f"b.ne {hlp_lbl}")

    e(f"ldr x0, [sp, #{F_ARGS + 0}]")
    e(f"stp {NODE[0]}, {NODE[1]}, [x0, #0]")
    e(f"stp {NODE[2]}, {NODE[3]}, [x0, #8]")

    for i, r in enumerate(range(19, 31, 2)):
        e(f"ldp x{r}, x{r + 1}, [sp, #{F_X19 + 16 * i}]")
    e(f"add sp, sp, #{FRAME}")
    L.append(f"{done_lbl}:")
    e("ret")
    L.append(f".globl _{name}_end")
    L.append(f".globl {name}_end")
    L.append(f"_{name}_end:")
    L.append(f"{name}_end:")
    return "\n".join(L)


def emit_neon_tweak_merkle8(name):
    """8-lane dual-quad (2 x 4 NEON interleaved) register-resident fused binary Merkle forest walker:
    fn(args: *const MerkleBatchArgs, groups: u64)
       x0                            x1
    Processes 16 FORS trees in exactly 2 iterations with zero SME2 entry, zero inter-level transpose,
    zero per-level FFI, and 100% vector swap (only existing verified NEON opcodes)."""
    # Frame layout: M_X19/M_D8 at bottom (offsets <= 160 < 504 for 64-bit stp/ldp),
    # q/w offsets follow cleanly up to M_FRAME = 1024.
    M_X19 = 0        # 96 B: x19..x30
    M_D8 = 96        # 64 B: d8..d15
    M_IVT = 160      # 16 B: IV[0..3]
    M_ROT8 = 176     # 16 B: ROT8_TABLE
    M_KEY = 192      # 128 B: broadcast key[0..7] (8 x 16 B)
    M_CUR0 = 320     # 64 B: unit 0 running transposed cur[0..3] (lanes 0..3)
    M_CUR1 = 384     # 64 B: unit 1 running transposed cur[0..3] (lanes 4..7)
    M_MSG0 = 448     # 128 B: unit 0 msg[0..7] (8 x 16 B)
    M_MSG1 = 576     # 128 B: unit 1 msg[0..7] (8 x 16 B)
    M_DSPILL = 704   # 64 B: unit 1 spilled d row
    M_U0LO = 768     # 16 B: unit 0 running node base_lo
    M_U0HI = 784     # 16 B: unit 0 constant node t_hi
    M_U1LO = 800     # 16 B: unit 1 running node base_lo
    M_U1HI = 816     # 16 B: unit 1 constant node t_hi
    M_IDX = 832      # 32 B: 8 running u32 indices (lanes 0..7)
    M_MASK = 864     # 32 B: 8 u32 swap masks (0 or 0xFFFFFFFF)
    M_SHFT = 896     # 32 B: 8 u32 shifted indices (idx >> 1)
    M_LSTR = 928     # 16 B: broadcast level_stride_lo
    M_META = 944     # +0=records, +8=indices, +16=leaf_ctrs, +24=node_ctrs, +32=out, +40=stride, +48=height, +56=groups, +64=flags
    M_FRAME = 1024

    L = [f".globl _{name}", f".globl {name}", ".p2align 4", f"_{name}:", f"{name}:"]
    e = lambda s: L.append(f"    {s}")
    done_lbl = f"L_{name}_done"
    grp_lbl = f"L_{name}_grp"
    noleaf_lbl = f"L_{name}_noleaf"
    hlp_lbl = f"L_{name}_h"
    hdone_lbl = f"L_{name}_hdone"
    hskip_lbl = f"L_{name}_hskip"

    e(f"cbz x1, {done_lbl}")
    e(f"sub sp, sp, #{M_FRAME}")
    for i, r in enumerate(range(19, 31, 2)):
        e(f"stp x{r}, x{r + 1}, [sp, #{M_X19 + 16 * i}]")
    for i, r in enumerate(range(8, 16, 2)):
        e(f"stp d{r}, d{r + 1}, [sp, #{M_D8 + 16 * i}]")

    # Copy MerkleBatchArgs into M_META.
    for off, moff in ((0, 0), (8, 8), (16, 16), (24, 24), (40, 32), (48, 40), (56, 48)):
        e(f"ldr x8, [x0, #{off}]")
        e(f"str x8, [sp, #{M_META + moff}]")
    e(f"str x1, [sp, #{M_META + 56}]")
    e("ldr w8, [x0, #72]")
    e("and w8, w8, #255")
    e(f"str w8, [sp, #{M_META + 64}]")
    e("ldr w8, [x0, #64]")
    e("dup v0.4s, w8")
    e(f"str q0, [sp, #{M_LSTR}]")

    # Broadcast key[0..7] once into M_KEY.
    e("ldr x9, [x0, #32]")
    for i in range(8):
        e(f"ldr w8, [x9, #{4 * i}]")
        e("dup v0.4s, w8")
        e(f"str q0, [sp, #{M_KEY + 16 * i}]")

    # Store IV[0..3] and ROT8_TABLE -> v31.
    for i, val in enumerate(IV):
        e(f"mov w8, #{val & 0xffff}")
        e(f"movk w8, #{val >> 16}, lsl #16")
        e(f"str w8, [sp, #{M_IVT + 4 * i}]")
    for i in range(0, 16, 4):
        w = ROT8_TABLE[i] | (ROT8_TABLE[i + 1] << 8) | (ROT8_TABLE[i + 2] << 16) | (ROT8_TABLE[i + 3] << 24)
        e(f"mov w8, #{w & 0xffff}")
        e(f"movk w8, #{w >> 16}, lsl #16")
        e(f"str w8, [sp, #{M_ROT8 + i}]")
    e(f"ldr q31, [sp, #{M_ROT8}]")

    def emit_load_strided4(ptr_reg, stride_reg, dst_off):
        """Load 4 16-byte chunks at [ptr_reg + j*stride_reg], transpose 4x4, store to [sp + dst_off + 16*0..3]."""
        for j in range(4):
            e(f"ldr q{j}, [{ptr_reg}]")
            e(f"add {ptr_reg}, {ptr_reg}, {stride_reg}")
        e("trn1 v4.4s, v0.4s, v1.4s")
        e("trn2 v5.4s, v0.4s, v1.4s")
        e("trn1 v6.4s, v2.4s, v3.4s")
        e("trn2 v7.4s, v2.4s, v3.4s")
        e("trn1 v0.2d, v4.2d, v6.2d")
        e("trn1 v1.2d, v5.2d, v7.2d")
        e("trn2 v2.2d, v4.2d, v6.2d")
        e("trn2 v3.2d, v5.2d, v7.2d")
        for j in range(4):
            e(f"str q{j}, [sp, #{dst_off + 16 * j}]")

    def emit_load_ctrs4(ptr_reg, base_byte_off, lo_off, hi_off):
        for j in range(4):
            e(f"ldr w8, [{ptr_reg}, #{base_byte_off + 8 * j}]")
            e(f"ldr w9, [{ptr_reg}, #{base_byte_off + 8 * j + 4}]")
            e(f"str w8, [sp, #{lo_off + 4 * j}]")
            e(f"str w9, [sp, #{hi_off + 4 * j}]")

    def emit_dual_quad_rounds(msg0_off, msg1_off, nwords):
        for r in range(7):
            sched = SCHEDULE[r]
            for quads, base in ((COLS, 0), (DIAGS, 8)):
                L.extend(neon_quad_half_step(0, False, quads, sched, base, msg0_off, nwords))
                for (ai, bi, ci, di), k in zip(quads, range(0, 8, 2)):
                    a, b, c = f"v{16 + ai}", f"v{16 + bi}", f"v{16 + ci}"
                    t = "v30"
                    doff = M_DSPILL + 16 * (di - 12)
                    mx, my = sched[base + k], sched[base + k + 1]
                    L.append(f"    ldr q29, [sp, #{doff}]")
                    if mx < nwords:
                        L.append(f"    ldr q28, [sp, #{msg1_off + 16 * mx}]")
                        L.append(f"    add {a}.4s, {a}.4s, v28.4s")
                    L.append(f"    add {a}.4s, {a}.4s, {b}.4s")
                    L.append(f"    eor v29.16b, v29.16b, {a}.16b")
                    L.append("    rev32 v29.8h, v29.8h")
                    L.append(f"    add {c}.4s, {c}.4s, v29.4s")
                    L.append(f"    eor {b}.16b, {b}.16b, {c}.16b")
                    L.append(f"    shl {t}.4s, {b}.4s, #20")
                    L.append(f"    sri {t}.4s, {b}.4s, #12")
                    if my < nwords:
                        L.append(f"    ldr q28, [sp, #{msg1_off + 16 * my}]")
                        L.append(f"    add {a}.4s, {a}.4s, v28.4s")
                    L.append(f"    add {a}.4s, {a}.4s, {t}.4s")
                    L.append(f"    eor v29.16b, v29.16b, {a}.16b")
                    L.append("    tbl v29.16b, {v29.16b}, v31.16b")
                    L.append(f"    add {c}.4s, {c}.4s, v29.4s")
                    L.append(f"    str q29, [sp, #{doff}]")
                    L.append(f"    eor {t}.16b, {t}.16b, {c}.16b")
                    L.append(f"    shl {b}.4s, {t}.4s, #25")
                    L.append(f"    sri {b}.4s, {t}.4s, #7")

    def emit_init_dual_state(blen):
        for i in range(8):
            e(f"ldr q{i}, [sp, #{M_KEY + 16 * i}]")
            e(f"mov v{16 + i}.16b, v{i}.16b")
        for i in range(4):
            e(f"ldr w8, [sp, #{M_IVT + 4 * i}]")
            e(f"dup v{8 + i}.4s, w8")
            e(f"mov v{24 + i}.16b, v{8 + i}.16b")
        e(f"mov w8, #{blen}")
        e("dup v14.4s, w8")
        e(f"str q14, [sp, #{M_DSPILL + 32}]")
        e(f"ldr w8, [sp, #{M_META + 64}]")
        e("dup v15.4s, w8")
        e(f"str q15, [sp, #{M_DSPILL + 48}]")

    L.append(f"{grp_lbl}:")
    e(f"ldr x19, [sp, #{M_META + 0}]")    # group records base
    e(f"ldr x20, [sp, #{M_META + 40}]")   # record_stride_bytes

    # 1. Load 8 leaves into M_CUR0 (lanes 0..3) and M_CUR1 (lanes 4..7).
    e("mov x21, x19")
    emit_load_strided4("x21", "x20", M_CUR0)
    emit_load_strided4("x21", "x20", M_CUR1)
    e(f"str x21, [sp, #{M_META + 0}]")    # save next group's records base

    # 2. Optional leaf hash (16-byte input).
    e(f"ldr x22, [sp, #{M_META + 16}]")
    e(f"cbz x22, {noleaf_lbl}")
    emit_load_ctrs4("x22", 0, M_U0LO, M_U0HI)
    emit_load_ctrs4("x22", 32, M_U1LO, M_U1HI)
    e("add x22, x22, #64")
    e(f"str x22, [sp, #{M_META + 16}]")
    emit_init_dual_state(16)
    e(f"ldr q12, [sp, #{M_U0LO}]")
    e(f"ldr q13, [sp, #{M_U0HI}]")
    e(f"ldr q28, [sp, #{M_U1LO}]")
    e(f"ldr q29, [sp, #{M_U1HI}]")
    e(f"str q28, [sp, #{M_DSPILL + 0}]")
    e(f"str q29, [sp, #{M_DSPILL + 16}]")
    emit_dual_quad_rounds(M_CUR0, M_CUR1, 4)
    for i in range(4):
        e(f"eor v{i}.16b, v{i}.16b, v{8 + i}.16b")
        e(f"str q{i}, [sp, #{M_CUR0 + 16 * i}]")
        e(f"eor v{16 + i}.16b, v{16 + i}.16b, v{24 + i}.16b")
        e(f"str q{16 + i}, [sp, #{M_CUR1 + 16 * i}]")

    L.append(f"{noleaf_lbl}:")
    e(f"ldr x23, [sp, #{M_META + 48}]")   # height
    e(f"cbz x23, {hdone_lbl}")

    # Load 8 u32 indices into M_IDX and 8 u64 node_base_ctrs into M_U0LO/HI & M_U1LO/HI.
    e(f"ldr x22, [sp, #{M_META + 8}]")
    for j in range(0, 8, 2):
        e(f"ldp w8, w9, [x22, #{4 * j}]")
        e(f"str w8, [sp, #{M_IDX + 4 * j}]")
        e(f"str w9, [sp, #{M_IDX + 4 * (j + 1)}]")
    e("add x22, x22, #32")
    e(f"str x22, [sp, #{M_META + 8}]")

    e(f"ldr x22, [sp, #{M_META + 24}]")
    emit_load_ctrs4("x22", 0, M_U0LO, M_U0HI)
    emit_load_ctrs4("x22", 32, M_U1LO, M_U1HI)
    e("add x22, x22, #64")
    e(f"str x22, [sp, #{M_META + 24}]")

    e("add x19, x19, #16")  # sibling 0 at record + 16

    L.append(f"{hlp_lbl}:")
    # Load 8 siblings into M_MSG0[0..3] and M_MSG1[0..3].
    e("mov x21, x19")
    emit_load_strided4("x21", "x20", M_MSG0)
    emit_load_strided4("x21", "x20", M_MSG1)
    e("add x19, x19, #16")

    # Compute 8 swap masks (0 or 0xFFFFFFFF) and shifted indices in scalar GP regs (zero new NEON ops!).
    for j in range(8):
        e(f"ldr w8, [sp, #{M_IDX + 4 * j}]")
        e("and w9, w8, #1")
        e("neg w9, w9")
        e(f"str w9, [sp, #{M_MASK + 4 * j}]")
        e("lsr w8, w8, #1")
        e(f"str w8, [sp, #{M_IDX + 4 * j}]")
        e(f"str w8, [sp, #{M_SHFT + 4 * j}]")

    # Branchless vector swap into M_MSG0[0..7] and M_MSG1[0..7]!
    for cur_off, msg_off, mask_off in ((M_CUR0, M_MSG0, M_MASK), (M_CUR1, M_MSG1, M_MASK + 16)):
        e(f"ldr q4, [sp, #{mask_off}]")
        for w in range(4):
            e(f"ldr q0, [sp, #{cur_off + 16 * w}]")
            e(f"ldr q1, [sp, #{msg_off + 16 * w}]")
            e("eor v2.16b, v0.16b, v1.16b")
            e("and v2.16b, v2.16b, v4.16b")
            e("eor v0.16b, v0.16b, v2.16b")
            e("eor v1.16b, v1.16b, v2.16b")
            e(f"str q0, [sp, #{msg_off + 16 * w}]")
            e(f"str q1, [sp, #{msg_off + 16 * (4 + w)}]")

    # Update counters: t_lo = base_lo + idx_shifted; base_lo += level_stride.
    emit_init_dual_state(32)
    e(f"ldr q28, [sp, #{M_LSTR}]")
    e(f"ldr q12, [sp, #{M_U0LO}]")
    e(f"ldr q29, [sp, #{M_SHFT}]")
    e("add v30.4s, v12.4s, v28.4s")
    e(f"str q30, [sp, #{M_U0LO}]")
    e("add v12.4s, v12.4s, v29.4s")
    e(f"ldr q13, [sp, #{M_U0HI}]")

    e(f"ldr q29, [sp, #{M_U1LO}]")
    e(f"ldr q30, [sp, #{M_SHFT + 16}]")
    e("add v28.4s, v29.4s, v28.4s")
    e(f"str q28, [sp, #{M_U1LO}]")
    e("add v29.4s, v29.4s, v30.4s")
    e(f"str q29, [sp, #{M_DSPILL + 0}]")
    e(f"ldr q29, [sp, #{M_U1HI}]")
    e(f"str q29, [sp, #{M_DSPILL + 16}]")

    emit_dual_quad_rounds(M_MSG0, M_MSG1, 8)
    for i in range(4):
        e(f"eor v{i}.16b, v{i}.16b, v{8 + i}.16b")
        e(f"str q{i}, [sp, #{M_CUR0 + 16 * i}]")
        e(f"eor v{16 + i}.16b, v{16 + i}.16b, v{24 + i}.16b")
        e(f"str q{16 + i}, [sp, #{M_CUR1 + 16 * i}]")

    e("subs x23, x23, #1")
    e(f"b.ne {hlp_lbl}")

    L.append(f"{hdone_lbl}:")
    e(f"ldr x23, [sp, #{M_META + 48}]")
    e(f"cbnz x23, {hskip_lbl}")
    e(f"ldr x22, [sp, #{M_META + 8}]")
    e("add x22, x22, #32")
    e(f"str x22, [sp, #{M_META + 8}]")
    e(f"ldr x22, [sp, #{M_META + 24}]")
    e("add x22, x22, #64")
    e(f"str x22, [sp, #{M_META + 24}]")
    L.append(f"{hskip_lbl}:")

    # Transpose M_CUR0 & M_CUR1 once and store 8 x 16B = 128 B to out!
    e(f"ldr x24, [sp, #{M_META + 32}]")
    for cur_off, out_base in ((M_CUR0, 0), (M_CUR1, 64)):
        for i in range(4):
            e(f"ldr q{i}, [sp, #{cur_off + 16 * i}]")
        e("trn1 v4.4s, v0.4s, v1.4s")
        e("trn2 v5.4s, v0.4s, v1.4s")
        e("trn1 v6.4s, v2.4s, v3.4s")
        e("trn2 v7.4s, v2.4s, v3.4s")
        e("trn1 v8.2d, v4.2d, v6.2d")
        e("trn1 v9.2d, v5.2d, v7.2d")
        e("trn2 v10.2d, v4.2d, v6.2d")
        e("trn2 v11.2d, v5.2d, v7.2d")
        for j in range(4):
            e(f"str q{8 + j}, [x24, #{out_base + 16 * j}]")
    e("add x24, x24, #128")
    e(f"str x24, [sp, #{M_META + 32}]")

    e(f"ldr x1, [sp, #{M_META + 56}]")
    e("subs x1, x1, #1")
    e(f"str x1, [sp, #{M_META + 56}]")
    e(f"b.ne {grp_lbl}")

    for i, r in enumerate(range(8, 16, 2)):
        e(f"ldp d{r}, d{r + 1}, [sp, #{M_D8 + 16 * i}]")
    for i, r in enumerate(range(19, 31, 2)):
        e(f"ldp x{r}, x{r + 1}, [sp, #{M_X19 + 16 * i}]")
    e(f"add sp, sp, #{M_FRAME}")
    L.append(f"{done_lbl}:")
    e("ret")
    L.append(f".globl _{name}_end")
    L.append(f".globl {name}_end")
    L.append(f"_{name}_end:")
    L.append(f"{name}_end:")
    return "\n".join(L)


def main():
    parts = [
        "// Generated by tools/gen_packed_neon.py; direct-load NEON 8+3 Packed<16/32/64>, PackedTweak<16/32/64>, xof0, and tweak_{chain16,chain16_strided,range0,range16,seq32,merkle8} contracts in its header.",
        ".text",
    ]
    for n in (16, 32, 64):
        parts.append(emit_kernel(f"blake3_servil_neon_p11_packed{n}", n))
    for n in (16, 32, 64):
        parts.append(emit_kernel(f"blake3_servil_neon_p11_packed_tweak{n}", n, tweak=True))
    parts.append(emit_neon_tweak_chain16("blake3_servil_neon_p11_tweak_chain16"))
    parts.append(emit_neon_tweak_chain16_strided("blake3_servil_neon_p11_tweak_chain16_strided"))
    parts.append(emit_neon_xof0("blake3_servil_neon_p11_xof0"))
    parts.append(emit_neon_xof0("blake3_servil_neon_p11_tweak_range0", range0=True))
    parts.append(emit_neon_tweak_range16("blake3_servil_neon_p11_tweak_range16"))
    parts.append(emit_neon_tweak_seq32("blake3_servil_neon_p11_tweak_seq32"))
    parts.append(emit_aarch64_merkle_path("blake3_servil_aarch64_merkle_path"))
    parts.append(emit_neon_tweak_merkle8("blake3_servil_neon_tweak_merkle8"))
    parts.append('#if defined(__ELF__) && defined(__linux__)\n.section .note.GNU-stack,"",@progbits\n#endif')
    print("\n\n".join(parts))


if __name__ == "__main__":
    main()
