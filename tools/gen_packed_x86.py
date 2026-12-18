#!/usr/bin/env python3
"""Generate direct-load x86-64 AVX-512 and AVX2 kernels for Packed<16>,
Packed<32>, and Packed<64> (#501, #639).

Every kernel hashes contiguous packed one-block messages directly from input
memory with zero stack expansion, zero pointer table, and zero-word message
adds omitted at generation time.

System V x86-64 ABI (all eleven kernels):
  fn(input: *const u8, groups: u64, key: *const u32, flags: u32, out: *mut u8)
     rdi               rsi          rdx              ecx         r8
  - blake3_servil_avx512_packed{16,32,64}_x32: 32 messages/group (2x16 interleaved)
  - blake3_servil_avx512_packed{16,32,64}:     16 messages/group, 0-byte stack frame
  - blake3_servil_avx2_packed{16,32}:           8 messages/group, 544-byte frame
  Requires groups >= 1 (returns immediately if groups == 0).
  `flags` carries `CHUNK_START | CHUNK_END | ROOT | mode_flags` in bits `0..7`
  and an optional `trunc16` output flag in bit `8` (`0x100`): when bit `8` is
  set, each kernel writes only the first 16 bytes of every digest (half the
  output stride: 512 / 256 / 128 B per group) and skips the upper-half XORs
  and transposes.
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

F_MSG = 0
F_D = 384
F_SCR = 512
FRAME = 544

ROT16_LO = 0x0504070601000302
ROT16_HI = 0x0D0C0F0E09080B0A
ROT8_LO = 0x0407060500030201
ROT8_HI = 0x0C0F0E0D080B0A09


def transpose4x4(a, b, c, d, t0, t1, t2, t3):
    return [
        f"    vpunpckldq {t0}, {a}, {b}",
        f"    vpunpckhdq {t1}, {a}, {b}",
        f"    vpunpckldq {t2}, {c}, {d}",
        f"    vpunpckhdq {t3}, {c}, {d}",
        f"    vpunpcklqdq {a}, {t0}, {t2}",
        f"    vpunpckhqdq {b}, {t0}, {t2}",
        f"    vpunpcklqdq {c}, {t1}, {t3}",
        f"    vpunpckhqdq {d}, {t1}, {t3}",
    ]


def emit_avx512_deinterleave_u64(L, lo_reg, hi_reg, t0, t1):
    """Deinterleave 16 sequential u64 values held in (lo_reg=lanes 0..7, hi_reg=lanes 8..15)
    into lo_reg (u32 lo) and hi_reg (u32 hi) in AVX-512 4x4-transposed lane order
    [0,4,8,12, 1,5,9,13, 2,6,10,14, 3,7,11,15] with zero memory constants."""
    e = lambda s: L.append(f"    {s}")
    e(f"vshufps {t0}, {lo_reg}, {hi_reg}, 0x88")
    e(f"vshufps {t1}, {lo_reg}, {hi_reg}, 0xdd")
    e(f"vshufi32x4 {lo_reg}, {t0}, {t1}, 0x44")
    e(f"vshufi32x4 {hi_reg}, {t0}, {t1}, 0xee")
    e(f"vpunpckldq {t0}, {lo_reg}, {hi_reg}")
    e(f"vpunpckhdq {t1}, {lo_reg}, {hi_reg}")
    e(f"vpunpcklqdq {lo_reg}, {t0}, {t1}")
    e(f"vpunpckhqdq {hi_reg}, {t0}, {t1}")
    e(f"vshufi32x4 {t0}, {lo_reg}, {hi_reg}, 0x44")
    e(f"vshufi32x4 {t1}, {lo_reg}, {hi_reg}, 0xee")
    e(f"vshufi32x4 {lo_reg}, {t0}, {t0}, 0xd8")
    e(f"vshufi32x4 {hi_reg}, {t1}, {t1}, 0xd8")


def emit_avx512_gather_u64_strided(L, lo_reg, hi_reg, stride, field_off, in_off=0):
    """Gather 16 u64 values at [rdi + in_off + lane*stride + field_off] into lo_reg (u32 lo)
    and hi_reg (u32 hi) in AVX-512 4x4 lane order using zmm0..zmm3 as temps."""
    e = lambda s: L.append(f"    {s}")
    for half, dst in ((0, lo_reg), (8, hi_reg)):
        for q, zr in ((0, "zmm0"), (4, "zmm2")):
            l0 = half + q
            b0 = in_off + l0 * stride + field_off
            b1 = in_off + (l0 + 1) * stride + field_off
            b2 = in_off + (l0 + 2) * stride + field_off
            b3 = in_off + (l0 + 3) * stride + field_off
            xr = "xmm0" if q == 0 else "xmm2"
            xr2 = "xmm1" if q == 0 else "xmm3"
            yr = "ymm0" if q == 0 else "ymm2"
            e(f"vmovq {xr}, qword ptr [rdi + {b0}]" if b0 else f"vmovq {xr}, qword ptr [rdi]")
            e(f"vpinsrq {xr}, {xr}, qword ptr [rdi + {b1}], 1")
            e(f"vmovq {xr2}, qword ptr [rdi + {b2}]")
            e(f"vpinsrq {xr2}, {xr2}, qword ptr [rdi + {b3}], 1")
            e(f"vinserti128 {yr}, {yr}, {xr2}, 1")
        e(f"vinserti64x4 {dst}, zmm0, ymm2, 1")
    emit_avx512_deinterleave_u64(L, lo_reg, hi_reg, "zmm0", "zmm1")


def emit_avx512_load(L, nbytes, in_off=0):
    e = lambda s: L.append(f"    {s}")
    if nbytes == 0:
        return
    elif nbytes == 16:
        for p in range(4):
            e(f"vmovdqu32 zmm{16 + p}, zmmword ptr [rdi + {in_off + 64 * p}]")
        L.extend(transpose4x4("zmm16", "zmm17", "zmm18", "zmm19", "zmm28", "zmm29", "zmm30", "zmm31"))
    elif nbytes == 32:
        for p in range(4):
            e(f"vmovdqu32 zmm0, zmmword ptr [rdi + {in_off + 128 * p}]")
            e(f"vmovdqu32 zmm1, zmmword ptr [rdi + {in_off + 128 * p + 64}]")
            e(f"vshufi32x4 zmm{16 + p}, zmm0, zmm1, 0x88")
            e(f"vshufi32x4 zmm{20 + p}, zmm0, zmm1, 0xdd")
        L.extend(transpose4x4("zmm16", "zmm17", "zmm18", "zmm19", "zmm28", "zmm29", "zmm30", "zmm31"))
        L.extend(transpose4x4("zmm20", "zmm21", "zmm22", "zmm23", "zmm28", "zmm29", "zmm30", "zmm31"))
    elif nbytes == 64:
        # Four 64-byte messages per p-group (16 full ZMM loads -> 4 x 4x4 transposes).
        for p in range(4):
            base = in_off + 256 * p
            e(f"vmovdqu32 zmm0, zmmword ptr [rdi + {base}]")
            e(f"vmovdqu32 zmm1, zmmword ptr [rdi + {base + 64}]")
            e(f"vmovdqu32 zmm2, zmmword ptr [rdi + {base + 128}]")
            e(f"vmovdqu32 zmm3, zmmword ptr [rdi + {base + 192}]")
            e("vshufi32x4 zmm4, zmm0, zmm1, 0x44")
            e("vshufi32x4 zmm5, zmm2, zmm3, 0x44")
            e(f"vshufi32x4 zmm{16 + p}, zmm4, zmm5, 0x88")
            e(f"vshufi32x4 zmm{20 + p}, zmm4, zmm5, 0xdd")
            e("vshufi32x4 zmm4, zmm0, zmm1, 0xee")
            e("vshufi32x4 zmm5, zmm2, zmm3, 0xee")
            e(f"vshufi32x4 zmm{24 + p}, zmm4, zmm5, 0x88")
            e(f"vshufi32x4 zmm{28 + p}, zmm4, zmm5, 0xdd")
        for b in (16, 20, 24, 28):
            L.extend(transpose4x4(f"zmm{b}", f"zmm{b + 1}", f"zmm{b + 2}", f"zmm{b + 3}", "zmm0", "zmm1", "zmm2", "zmm3"))
    else:
        raise ValueError(nbytes)


def emit_avx512_load_counters(L, lo_reg, hi_reg, t0, t1, off):
    """Load 16 u64 counters from [r9 + off] into lo_reg (t_lo) and hi_reg (t_hi)
    in AVX-512 4x4-transposed lane order [0,4,8,12, 1,5,9,13, 2,6,10,14, 3,7,11,15]
    using only (lo_reg, hi_reg, t0, t1) and zero memory constants."""
    e = lambda s: L.append(f"    {s}")
    e(f"vmovdqu32 {lo_reg}, zmmword ptr [r9 + {off}]" if off else f"vmovdqu32 {lo_reg}, zmmword ptr [r9]")
    e(f"vmovdqu32 {hi_reg}, zmmword ptr [r9 + {off + 64}]")
    e(f"vshufps {t0}, {lo_reg}, {hi_reg}, 0x88")
    e(f"vshufps {t1}, {lo_reg}, {hi_reg}, 0xdd")
    e(f"vshufi32x4 {lo_reg}, {t0}, {t1}, 0x44")
    e(f"vshufi32x4 {hi_reg}, {t0}, {t1}, 0xee")
    e(f"vpunpckldq {t0}, {lo_reg}, {hi_reg}")
    e(f"vpunpckhdq {t1}, {lo_reg}, {hi_reg}")
    e(f"vpunpcklqdq {lo_reg}, {t0}, {t1}")
    e(f"vpunpckhqdq {hi_reg}, {t0}, {t1}")
    e(f"vshufi32x4 {t0}, {lo_reg}, {hi_reg}, 0x44")
    e(f"vshufi32x4 {t1}, {lo_reg}, {hi_reg}, 0xee")
    e(f"vshufi32x4 {lo_reg}, {t0}, {t0}, 0xd8")
    e(f"vshufi32x4 {hi_reg}, {t1}, {t1}, 0xd8")


def emit_avx512(name, nbytes, tweak=False):
    nwords = nbytes // 4
    L = [
        ".p2align 6",
        f".global {name}",
        f".hidden {name}",
        f".type {name}, @function",
        f"{name}:",
        ".cfi_startproc",
    ]
    e = lambda s: L.append(f"    {s}")

    loop_lbl = f".L_{name}_loop"
    done_lbl = f".L_{name}_done"

    e("endbr64")
    e("test rsi, rsi")
    e(f"jz {done_lbl}")

    L.append(".p2align 5")
    L.append(f"{loop_lbl}:")

    emit_avx512_load(L, nbytes, in_off=0)

    for i in range(8):
        e(f"vpbroadcastd zmm{i}, dword ptr [rdx + {4 * i}]")
    for i in range(4):
        e(f"mov eax, {IV[i]}")
        e(f"vpbroadcastd zmm{8 + i}, eax")
    if tweak:
        emit_avx512_load_counters(L, "zmm12", "zmm13", "zmm14", "zmm15", 0)
    else:
        e("vpxord zmm12, zmm12, zmm12")
        e("vpxord zmm13, zmm13, zmm13")
    e(f"mov eax, {nbytes}")
    e("vpbroadcastd zmm14, eax")
    e("mov eax, ecx")
    e("and eax, 255")
    e("vpbroadcastd zmm15, eax")

    for r in range(7):
        sched = SCHEDULE[r]
        for quads, base in ((COLS, 0), (DIAGS, 8)):
            cols = [(f"zmm{ai}", f"zmm{bi}", f"zmm{ci}", f"zmm{di}", sched[base + k], sched[base + k + 1])
                    for (ai, bi, ci, di), k in zip(quads, range(0, 8, 2))]
            for a, _, _, _, mx, _ in cols:
                if mx < nwords:
                    e(f"vpaddd {a}, {a}, zmm{16 + mx}")
            for a, b, _, _, _, _ in cols:
                e(f"vpaddd {a}, {a}, {b}")
            for a, _, _, d, _, _ in cols:
                e(f"vpxord {d}, {d}, {a}")
            for _, _, _, d, _, _ in cols:
                e(f"vprord {d}, {d}, 16")
            for _, _, c, d, _, _ in cols:
                e(f"vpaddd {c}, {c}, {d}")
            for _, b, c, _, _, _ in cols:
                e(f"vpxord {b}, {b}, {c}")
            for _, b, _, _, _, _ in cols:
                e(f"vprord {b}, {b}, 12")

            for a, _, _, _, _, my in cols:
                if my < nwords:
                    e(f"vpaddd {a}, {a}, zmm{16 + my}")
            for a, b, _, _, _, _ in cols:
                e(f"vpaddd {a}, {a}, {b}")
            for a, _, _, d, _, _ in cols:
                e(f"vpxord {d}, {d}, {a}")
            for _, _, _, d, _, _ in cols:
                e(f"vprord {d}, {d}, 8")
            for _, _, c, d, _, _ in cols:
                e(f"vpaddd {c}, {c}, {d}")
            for _, b, c, _, _, _ in cols:
                e(f"vpxord {b}, {b}, {c}")
            for _, b, _, _, _, _ in cols:
                e(f"vprord {b}, {b}, 7")

    t16_lbl = f".L_{name}_t16"
    nxt_lbl = f".L_{name}_next"

    e("test ecx, 256")
    e(f"jnz {t16_lbl}")

    for i in range(8):
        e(f"vpxord zmm{i}, zmm{i}, zmm{8 + i}")
    L.extend(transpose4x4("zmm0", "zmm1", "zmm2", "zmm3", "zmm28", "zmm29", "zmm30", "zmm31"))
    L.extend(transpose4x4("zmm4", "zmm5", "zmm6", "zmm7", "zmm28", "zmm29", "zmm30", "zmm31"))
    for p in range(4):
        e(f"vshufi32x4 zmm28, zmm{p}, zmm{4 + p}, 0x44")
        e("vshufi32x4 zmm28, zmm28, zmm28, 0xd8")
        e(f"vmovdqu32 zmmword ptr [r8 + {128 * p}], zmm28")
        e(f"vshufi32x4 zmm29, zmm{p}, zmm{4 + p}, 0xee")
        e("vshufi32x4 zmm29, zmm29, zmm29, 0xd8")
        e(f"vmovdqu32 zmmword ptr [r8 + {128 * p + 64}], zmm29")
    e("add r8, 512")
    e(f"jmp {nxt_lbl}")

    L.append(f"{t16_lbl}:")
    for i in range(4):
        e(f"vpxord zmm{i}, zmm{i}, zmm{8 + i}")
    L.extend(transpose4x4("zmm0", "zmm1", "zmm2", "zmm3", "zmm28", "zmm29", "zmm30", "zmm31"))
    e("vmovdqu32 zmmword ptr [r8], zmm0")
    e("vmovdqu32 zmmword ptr [r8 + 64], zmm1")
    e("vmovdqu32 zmmword ptr [r8 + 128], zmm2")
    e("vmovdqu32 zmmword ptr [r8 + 192], zmm3")
    e("add r8, 256")

    L.append(f"{nxt_lbl}:")
    if nbytes > 0:
        e(f"add rdi, {16 * nbytes}")
    if tweak:
        e("add r9, 128")
    e("dec rsi")
    e(f"jnz {loop_lbl}")
    e("vzeroupper")
    L.append(f"{done_lbl}:")
    e("ret")
    L.append(".cfi_endproc")
    L.append(f".size {name}, .-{name}")
    return "\n".join(L)


def emit_avx512_x32(name, nbytes, tweak=False):
    """32-lane double-pumped (2x16 interleaved) AVX-512 Packed<16/32/64> kernel:
    Group A state in zmm0..15, Group B state in zmm16..31 (zero state spills),
    messages on 64-byte aligned L1 stack memory-folded into vpaddd."""
    nwords = nbytes // 4
    F_MA = 0
    F_MB = 64 * nwords
    F_IV = 2 * 64 * nwords
    FRAME = F_IV + 384
    assert FRAME % 64 == 0 and FRAME < 4096

    L = [
        ".p2align 6",
        f".global {name}",
        f".hidden {name}",
        f".type {name}, @function",
        f"{name}:",
        ".cfi_startproc",
    ]
    e = lambda s: L.append(f"    {s}")

    loop_lbl = f".L_{name}_loop"
    done_lbl = f".L_{name}_done"

    e("endbr64")
    e("test rsi, rsi")
    e(f"jz {done_lbl}")

    e("push rbp")
    L.append(".cfi_def_cfa_offset 16")
    L.append(".cfi_offset rbp, -16")
    e("mov rbp, rsp")
    L.append(".cfi_def_cfa_register rbp")
    e("and rsp, -64")
    e(f"sub rsp, {FRAME}")

    for i in range(4):
        e(f"mov eax, {IV[i]}")
        e("vpbroadcastd zmm0, eax")
        e(f"vmovdqa32 zmmword ptr [rsp + {F_IV + 64 * i}], zmm0")
    e(f"mov eax, {nbytes}")
    e("vpbroadcastd zmm0, eax")
    e(f"vmovdqa32 zmmword ptr [rsp + {F_IV + 256}], zmm0")
    e("mov eax, ecx")
    e("and eax, 255")
    e("vpbroadcastd zmm0, eax")
    e(f"vmovdqa32 zmmword ptr [rsp + {F_IV + 320}], zmm0")

    L.append(".p2align 5")
    L.append(f"{loop_lbl}:")

    for in_off, dst_off in ((0, F_MA), (16 * nbytes, F_MB)):
        emit_avx512_load(L, nbytes, in_off=in_off)
        for i in range(nwords):
            e(f"vmovdqa32 zmmword ptr [rsp + {dst_off + 64 * i}], zmm{16 + i}")

    for i in range(8):
        e(f"vpbroadcastd zmm{i}, dword ptr [rdx + {4 * i}]")
        e(f"vmovdqa32 zmm{16 + i}, zmm{i}")
    for i in range(4):
        e(f"vmovdqa32 zmm{8 + i}, zmmword ptr [rsp + {F_IV + 64 * i}]")
        e(f"vmovdqa32 zmm{24 + i}, zmm{8 + i}")
    if tweak:
        emit_avx512_load_counters(L, "zmm12", "zmm13", "zmm14", "zmm15", 0)
        emit_avx512_load_counters(L, "zmm28", "zmm29", "zmm30", "zmm31", 128)
    else:
        e("vpxord zmm12, zmm12, zmm12")
        e("vpxord zmm28, zmm28, zmm28")
        e("vpxord zmm13, zmm13, zmm13")
        e("vpxord zmm29, zmm29, zmm29")
    e(f"vmovdqa32 zmm14, zmmword ptr [rsp + {F_IV + 256}]")
    e("vmovdqa32 zmm30, zmm14")
    e(f"vmovdqa32 zmm15, zmmword ptr [rsp + {F_IV + 320}]")
    e("vmovdqa32 zmm31, zmm15")

    for r in range(7):
        sched = SCHEDULE[r]
        for quads, base in ((COLS, 0), (DIAGS, 8)):
            colsA = [(f"zmm{ai}", f"zmm{bi}", f"zmm{ci}", f"zmm{di}", sched[base + k], sched[base + k + 1])
                     for (ai, bi, ci, di), k in zip(quads, range(0, 8, 2))]
            colsB = [(f"zmm{16 + ai}", f"zmm{16 + bi}", f"zmm{16 + ci}", f"zmm{16 + di}", sched[base + k], sched[base + k + 1])
                     for (ai, bi, ci, di), k in zip(quads, range(0, 8, 2))]
            for (aA, _, _, _, mx, _), (aB, _, _, _, _, _) in zip(colsA, colsB):
                if mx < nwords:
                    e(f"vpaddd {aA}, {aA}, zmmword ptr [rsp + {F_MA + 64 * mx}]")
                    e(f"vpaddd {aB}, {aB}, zmmword ptr [rsp + {F_MB + 64 * mx}]")
            for (aA, bA, _, _, _, _), (aB, bB, _, _, _, _) in zip(colsA, colsB):
                e(f"vpaddd {aA}, {aA}, {bA}")
                e(f"vpaddd {aB}, {aB}, {bB}")
            for (aA, _, _, dA, _, _), (aB, _, _, dB, _, _) in zip(colsA, colsB):
                e(f"vpxord {dA}, {dA}, {aA}")
                e(f"vpxord {dB}, {dB}, {aB}")
            for (_, _, _, dA, _, _), (_, _, _, dB, _, _) in zip(colsA, colsB):
                e(f"vprord {dA}, {dA}, 16")
                e(f"vprord {dB}, {dB}, 16")
            for (_, _, cA, dA, _, _), (_, _, cB, dB, _, _) in zip(colsA, colsB):
                e(f"vpaddd {cA}, {cA}, {dA}")
                e(f"vpaddd {cB}, {cB}, {dB}")
            for (_, bA, cA, _, _, _), (_, bB, cB, _, _, _) in zip(colsA, colsB):
                e(f"vpxord {bA}, {bA}, {cA}")
                e(f"vpxord {bB}, {bB}, {cB}")
            for (_, bA, _, _, _, _), (_, bB, _, _, _, _) in zip(colsA, colsB):
                e(f"vprord {bA}, {bA}, 12")
                e(f"vprord {bB}, {bB}, 12")

            for (aA, _, _, _, _, my), (aB, _, _, _, _, _) in zip(colsA, colsB):
                if my < nwords:
                    e(f"vpaddd {aA}, {aA}, zmmword ptr [rsp + {F_MA + 64 * my}]")
                    e(f"vpaddd {aB}, {aB}, zmmword ptr [rsp + {F_MB + 64 * my}]")
            for (aA, bA, _, _, _, _), (aB, bB, _, _, _, _) in zip(colsA, colsB):
                e(f"vpaddd {aA}, {aA}, {bA}")
                e(f"vpaddd {aB}, {aB}, {bB}")
            for (aA, _, _, dA, _, _), (aB, _, _, dB, _, _) in zip(colsA, colsB):
                e(f"vpxord {dA}, {dA}, {aA}")
                e(f"vpxord {dB}, {dB}, {aB}")
            for (_, _, _, dA, _, _), (_, _, _, dB, _, _) in zip(colsA, colsB):
                e(f"vprord {dA}, {dA}, 8")
                e(f"vprord {dB}, {dB}, 8")
            for (_, _, cA, dA, _, _), (_, _, cB, dB, _, _) in zip(colsA, colsB):
                e(f"vpaddd {cA}, {cA}, {dA}")
                e(f"vpaddd {cB}, {cB}, {dB}")
            for (_, bA, cA, _, _, _), (_, bB, cB, _, _, _) in zip(colsA, colsB):
                e(f"vpxord {bA}, {bA}, {cA}")
                e(f"vpxord {bB}, {bB}, {cB}")
            for (_, bA, _, _, _, _), (_, bB, _, _, _, _) in zip(colsA, colsB):
                e(f"vprord {bA}, {bA}, 7")
                e(f"vprord {bB}, {bB}, 7")

    t16_lbl = f".L_{name}_t16"
    nxt_lbl = f".L_{name}_next"

    e("test ecx, 256")
    e(f"jnz {t16_lbl}")

    for i in range(8):
        e(f"vpxord zmm{i}, zmm{i}, zmm{8 + i}")
        e(f"vpxord zmm{16 + i}, zmm{16 + i}, zmm{24 + i}")

    # Untranspose Group A (zmm0..7) using zmm8..15 as temps.
    L.extend(transpose4x4("zmm0", "zmm1", "zmm2", "zmm3", "zmm8", "zmm9", "zmm10", "zmm11"))
    L.extend(transpose4x4("zmm4", "zmm5", "zmm6", "zmm7", "zmm12", "zmm13", "zmm14", "zmm15"))
    for p in range(4):
        e(f"vshufi32x4 zmm8, zmm{p}, zmm{4 + p}, 0x44")
        e("vshufi32x4 zmm8, zmm8, zmm8, 0xd8")
        e(f"vmovdqu32 zmmword ptr [r8 + {128 * p}], zmm8")
        e(f"vshufi32x4 zmm9, zmm{p}, zmm{4 + p}, 0xee")
        e("vshufi32x4 zmm9, zmm9, zmm9, 0xd8")
        e(f"vmovdqu32 zmmword ptr [r8 + {128 * p + 64}], zmm9")

    # Untranspose Group B (zmm16..23) using zmm0..7 as temps.
    L.extend(transpose4x4("zmm16", "zmm17", "zmm18", "zmm19", "zmm0", "zmm1", "zmm2", "zmm3"))
    L.extend(transpose4x4("zmm20", "zmm21", "zmm22", "zmm23", "zmm4", "zmm5", "zmm6", "zmm7"))
    for p in range(4):
        e(f"vshufi32x4 zmm0, zmm{16 + p}, zmm{20 + p}, 0x44")
        e("vshufi32x4 zmm0, zmm0, zmm0, 0xd8")
        e(f"vmovdqu32 zmmword ptr [r8 + {512 + 128 * p}], zmm0")
        e(f"vshufi32x4 zmm1, zmm{16 + p}, zmm{20 + p}, 0xee")
        e("vshufi32x4 zmm1, zmm1, zmm1, 0xd8")
        e(f"vmovdqu32 zmmword ptr [r8 + {512 + 128 * p + 64}], zmm1")
    e("add r8, 1024")
    e(f"jmp {nxt_lbl}")

    L.append(f"{t16_lbl}:")
    for i in range(4):
        e(f"vpxord zmm{i}, zmm{i}, zmm{8 + i}")
        e(f"vpxord zmm{16 + i}, zmm{16 + i}, zmm{24 + i}")
    L.extend(transpose4x4("zmm0", "zmm1", "zmm2", "zmm3", "zmm8", "zmm9", "zmm10", "zmm11"))
    e("vmovdqu32 zmmword ptr [r8], zmm0")
    e("vmovdqu32 zmmword ptr [r8 + 64], zmm1")
    e("vmovdqu32 zmmword ptr [r8 + 128], zmm2")
    e("vmovdqu32 zmmword ptr [r8 + 192], zmm3")
    L.extend(transpose4x4("zmm16", "zmm17", "zmm18", "zmm19", "zmm0", "zmm1", "zmm2", "zmm3"))
    e("vmovdqu32 zmmword ptr [r8 + 256], zmm16")
    e("vmovdqu32 zmmword ptr [r8 + 320], zmm17")
    e("vmovdqu32 zmmword ptr [r8 + 384], zmm18")
    e("vmovdqu32 zmmword ptr [r8 + 448], zmm19")
    e("add r8, 512")

    L.append(f"{nxt_lbl}:")
    if nbytes > 0:
        e(f"add rdi, {32 * nbytes}")
    if tweak:
        e("add r9, 256")
    e("dec rsi")
    e(f"jnz {loop_lbl}")

    e("vzeroupper")
    e("mov rsp, rbp")
    L.append(".cfi_def_cfa_register rsp")
    e("pop rbp")
    L.append(".cfi_def_cfa_offset 8")
    L.append(".cfi_restore rbp")
    e("ret")
    L.append(f"{done_lbl}:")
    e("ret")
    L.append(".cfi_endproc")
    L.append(f".size {name}, .-{name}")
    return "\n".join(L)


def emit_avx2_deinterleave_u64_to_msg(L, dst_off):
    """Deinterleave 8 sequential u64s in (ymm0=lanes 0..3, ymm1=lanes 4..7) into AVX2
    lane order [0,2,4,6 | 1,3,5,7] and store lo/hi to [rsp + dst_off] / [rsp + dst_off + 32]."""
    e = lambda s: L.append(f"    {s}")
    e("vshufps ymm2, ymm0, ymm1, 0x88")
    e("vshufps ymm3, ymm0, ymm1, 0xdd")
    e("vperm2i128 ymm0, ymm2, ymm3, 0x20")
    e("vperm2i128 ymm1, ymm2, ymm3, 0x31")
    e("vpunpckldq ymm2, ymm0, ymm1")
    e("vpunpckhdq ymm3, ymm0, ymm1")
    e("vpunpcklqdq ymm0, ymm2, ymm3")
    e("vpunpckhqdq ymm1, ymm2, ymm3")
    e("vperm2i128 ymm2, ymm0, ymm1, 0x20")
    e("vperm2i128 ymm3, ymm0, ymm1, 0x31")
    e(f"vmovdqa ymmword ptr [rsp + {dst_off}], ymm2")
    e(f"vmovdqa ymmword ptr [rsp + {dst_off + 32}], ymm3")


def emit_avx2_gather_u64_strided_to_msg(L, stride, field_off, dst_off):
    """Gather 8 u64s at [rdi + lane*stride + field_off] into AVX2 lane order and store to dst_off."""
    e = lambda s: L.append(f"    {s}")
    for half, ydst in ((0, "ymm0"), (4, "ymm1")):
        b0 = half * stride + field_off
        b1 = (half + 1) * stride + field_off
        b2 = (half + 2) * stride + field_off
        b3 = (half + 3) * stride + field_off
        e(f"vmovq xmm4, qword ptr [rdi + {b0}]" if b0 else "vmovq xmm4, qword ptr [rdi]")
        e(f"vpinsrq xmm4, xmm4, qword ptr [rdi + {b1}], 1")
        e(f"vmovq xmm5, qword ptr [rdi + {b2}]")
        e(f"vpinsrq xmm5, xmm5, qword ptr [rdi + {b3}], 1")
        e(f"vinserti128 {ydst}, ymm4, xmm5, 1")
    emit_avx2_deinterleave_u64_to_msg(L, dst_off)


def emit_avx2(name, nbytes, tweak=False):
    nwords = nbytes // 4
    f_d = F_D if nbytes < 64 else 512
    f_scr = F_SCR if nbytes < 64 else 640
    frame = FRAME if nbytes < 64 else 672
    L = [
        ".p2align 6",
        f".global {name}",
        f".hidden {name}",
        f".type {name}, @function",
        f"{name}:",
        ".cfi_startproc",
    ]
    e = lambda s: L.append(f"    {s}")

    loop_lbl = f".L_{name}_loop"
    done_lbl = f".L_{name}_done"

    e("endbr64")
    e("test rsi, rsi")
    e(f"jz {done_lbl}")

    e("push rbp")
    L.append(".cfi_def_cfa_offset 16")
    L.append(".cfi_offset rbp, -16")
    e("mov rbp, rsp")
    L.append(".cfi_def_cfa_register rbp")
    e("and rsp, -32")
    e(f"sub rsp, {frame}")

    e(f"movabs rax, {ROT16_LO}")
    e(f"mov qword ptr [rsp + {f_scr}], rax")
    e(f"mov qword ptr [rsp + {f_scr + 16}], rax")
    e(f"movabs rax, {ROT16_HI}")
    e(f"mov qword ptr [rsp + {f_scr + 8}], rax")
    e(f"mov qword ptr [rsp + {f_scr + 24}], rax")
    e(f"vmovdqa ymm13, ymmword ptr [rsp + {f_scr}]")

    e(f"movabs rax, {ROT8_LO}")
    e(f"mov qword ptr [rsp + {f_scr}], rax")
    e(f"mov qword ptr [rsp + {f_scr + 16}], rax")
    e(f"movabs rax, {ROT8_HI}")
    e(f"mov qword ptr [rsp + {f_scr + 8}], rax")
    e(f"mov qword ptr [rsp + {f_scr + 24}], rax")
    e(f"vmovdqa ymm14, ymmword ptr [rsp + {f_scr}]")

    L.append(".p2align 5")
    L.append(f"{loop_lbl}:")

    if nbytes == 0:
        pass
    elif nbytes == 16:
        for p in range(4):
            e(f"vmovdqu ymm{p}, ymmword ptr [rdi + {32 * p}]")
        L.extend(transpose4x4("ymm0", "ymm1", "ymm2", "ymm3", "ymm8", "ymm9", "ymm10", "ymm11"))
        for i in range(4):
            e(f"vmovdqa ymmword ptr [rsp + {F_MSG + 32 * i}], ymm{i}")
    elif nbytes == 32:
        for p in range(4):
            e(f"vmovdqu ymm8, ymmword ptr [rdi + {64 * p}]")
            e(f"vmovdqu ymm9, ymmword ptr [rdi + {64 * p + 32}]")
            e(f"vperm2i128 ymm{p}, ymm8, ymm9, 0x20")
            e(f"vperm2i128 ymm{4 + p}, ymm8, ymm9, 0x31")
        L.extend(transpose4x4("ymm0", "ymm1", "ymm2", "ymm3", "ymm8", "ymm9", "ymm10", "ymm11"))
        for i in range(4):
            e(f"vmovdqa ymmword ptr [rsp + {F_MSG + 32 * i}], ymm{i}")
        L.extend(transpose4x4("ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11"))
        for i in range(4):
            e(f"vmovdqa ymmword ptr [rsp + {F_MSG + 32 * (4 + i)}], ymm{4 + i}")
    elif nbytes == 64:
        for q in range(4):
            for p in range(4):
                base = 128 * p + 16 * q
                e(f"vmovdqu xmm{p}, xmmword ptr [rdi + {base}]")
                e(f"vinserti128 ymm{p}, ymm{p}, xmmword ptr [rdi + {base + 64}], 1")
            L.extend(transpose4x4("ymm0", "ymm1", "ymm2", "ymm3", "ymm8", "ymm9", "ymm10", "ymm11"))
            for i in range(4):
                e(f"vmovdqa ymmword ptr [rsp + {F_MSG + 32 * (4 * q + i)}], ymm{i}")
    else:
        raise ValueError(nbytes)

    if tweak:
        # Load 8 u64 counters from [r9] into AVX2 lane order [0,2,4,6 | 1,3,5,7].
        e("vmovdqu ymm0, ymmword ptr [r9]")
        e("vmovdqu ymm1, ymmword ptr [r9 + 32]")
        e("vshufps ymm2, ymm0, ymm1, 0x88")
        e("vshufps ymm3, ymm0, ymm1, 0xdd")
        e("vperm2i128 ymm0, ymm2, ymm3, 0x20")
        e("vperm2i128 ymm1, ymm2, ymm3, 0x31")
        e("vpunpckldq ymm2, ymm0, ymm1")
        e("vpunpckhdq ymm3, ymm0, ymm1")
        e("vpunpcklqdq ymm0, ymm2, ymm3")
        e("vpunpckhqdq ymm1, ymm2, ymm3")
        e("vperm2i128 ymm2, ymm0, ymm1, 0x20")
        e("vperm2i128 ymm3, ymm0, ymm1, 0x31")
        e(f"vmovdqa ymmword ptr [rsp + {f_d}], ymm2")
        e(f"vmovdqa ymmword ptr [rsp + {f_d + 32}], ymm3")

    for i in range(8):
        e(f"vpbroadcastd ymm{i}, dword ptr [rdx + {4 * i}]")
    for i in range(4):
        e(f"mov eax, {IV[i]}")
        e("vmovd xmm12, eax")
        e(f"vpbroadcastd ymm{8 + i}, xmm12")
    if not tweak:
        e("vpxor ymm12, ymm12, ymm12")
        e(f"vmovdqa ymmword ptr [rsp + {f_d}], ymm12")
        e(f"vmovdqa ymmword ptr [rsp + {f_d + 32}], ymm12")
    e(f"mov eax, {nbytes}")
    e("vmovd xmm12, eax")
    e("vpbroadcastd ymm12, xmm12")
    e(f"vmovdqa ymmword ptr [rsp + {f_d + 64}], ymm12")
    e("mov eax, ecx")
    e("and eax, 255")
    e("vmovd xmm12, eax")
    e("vpbroadcastd ymm12, xmm12")
    e(f"vmovdqa ymmword ptr [rsp + {f_d + 96}], ymm12")

    for r in range(7):
        sched = SCHEDULE[r]
        for quads, base in ((COLS, 0), (DIAGS, 8)):
            for (ai, bi, ci, di), k in zip(quads, range(0, 8, 2)):
                a, b, c = f"ymm{ai}", f"ymm{bi}", f"ymm{ci}"
                doff = f_d + 32 * (di - 12)
                mx, my = sched[base + k], sched[base + k + 1]
                e(f"vmovdqa ymm12, ymmword ptr [rsp + {doff}]")
                if mx < nwords:
                    e(f"vpaddd {a}, {a}, ymmword ptr [rsp + {F_MSG + 32 * mx}]")
                e(f"vpaddd {a}, {a}, {b}")
                e(f"vpxor ymm12, ymm12, {a}")
                e("vpshufb ymm12, ymm12, ymm13")
                e(f"vpaddd {c}, {c}, ymm12")
                e(f"vpxor {b}, {b}, {c}")
                e(f"vpsrld ymm15, {b}, 12")
                e(f"vpslld {b}, {b}, 20")
                e(f"vpor {b}, {b}, ymm15")
                if my < nwords:
                    e(f"vpaddd {a}, {a}, ymmword ptr [rsp + {F_MSG + 32 * my}]")
                e(f"vpaddd {a}, {a}, {b}")
                e(f"vpxor ymm12, ymm12, {a}")
                e("vpshufb ymm12, ymm12, ymm14")
                e(f"vpaddd {c}, {c}, ymm12")
                e(f"vmovdqa ymmword ptr [rsp + {doff}], ymm12")
                e(f"vpxor {b}, {b}, {c}")
                e(f"vpsrld ymm15, {b}, 7")
                e(f"vpslld {b}, {b}, 25")
                e(f"vpor {b}, {b}, ymm15")

    t16_lbl = f".L_{name}_t16"
    nxt_lbl = f".L_{name}_next"

    for i in range(4):
        e(f"vpxor ymm{i}, ymm{i}, ymm{8 + i}")
    e("test ecx, 256")
    e(f"jnz {t16_lbl}")

    for i in range(4):
        e(f"vpxor ymm{4 + i}, ymm{4 + i}, ymmword ptr [rsp + {f_d + 32 * i}]")
    L.extend(transpose4x4("ymm0", "ymm1", "ymm2", "ymm3", "ymm8", "ymm9", "ymm10", "ymm11"))
    L.extend(transpose4x4("ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11"))
    for p in range(4):
        e(f"vperm2i128 ymm8, ymm{p}, ymm{4 + p}, 0x20")
        e(f"vperm2i128 ymm9, ymm{p}, ymm{4 + p}, 0x31")
        e(f"vmovdqu ymmword ptr [r8 + {64 * p}], ymm8")
        e(f"vmovdqu ymmword ptr [r8 + {64 * p + 32}], ymm9")
    e("add r8, 256")
    e(f"jmp {nxt_lbl}")

    L.append(f"{t16_lbl}:")
    L.extend(transpose4x4("ymm0", "ymm1", "ymm2", "ymm3", "ymm8", "ymm9", "ymm10", "ymm11"))
    e("vmovdqu ymmword ptr [r8], ymm0")
    e("vmovdqu ymmword ptr [r8 + 32], ymm1")
    e("vmovdqu ymmword ptr [r8 + 64], ymm2")
    e("vmovdqu ymmword ptr [r8 + 96], ymm3")
    e("add r8, 128")

    L.append(f"{nxt_lbl}:")
    if nbytes > 0:
        e(f"add rdi, {8 * nbytes}")
    if tweak:
        e("add r9, 64")
    e("dec rsi")
    e(f"jnz {loop_lbl}")

    e("vzeroupper")
    e("mov rsp, rbp")
    L.append(".cfi_def_cfa_register rsp")
    e("pop rbp")
    L.append(".cfi_def_cfa_offset 8")
    L.append(".cfi_restore rbp")
    e("ret")
    L.append(f"{done_lbl}:")
    e("ret")
    L.append(".cfi_endproc")
    L.append(f".size {name}, .-{name}")
    return "\n".join(L)


def emit_scalar_g(L, a, b, c, d, mx=None, my=None):
    """Exact 32-bit scalar BLAKE3 G(a, b, c, d, mx, my) in x86 GPRs."""
    e = lambda s: L.append(f"    {s}")
    if mx:
        e(f"add {a}, {mx}")
    e(f"add {a}, {b}")
    e(f"xor {d}, {a}")
    e(f"ror {d}, 16")
    e(f"add {c}, {d}")
    e(f"xor {b}, {c}")
    e(f"ror {b}, 12")
    if my:
        e(f"add {a}, {my}")
    e(f"add {a}, {b}")
    e(f"xor {d}, {a}")
    e(f"ror {d}, 8")
    e(f"add {c}, {d}")
    e(f"xor {b}, {c}")
    e(f"ror {b}, 7")


def emit_hoist_r0_col_zmm(L, col, key_reg, d_init_insn, out_regs_or_offs, mx_expr=None, my_expr=None, use_stack=False):
    """Compute Round-0 column `col` (1, 2, or 3) in scalar GPRs (eax, r10d, r11d, r12d)
    and broadcast the 4 resulting state words into either ZMM registers or aligned [rsp+off] slots."""
    e = lambda s: L.append(f"    {s}")
    e(f"mov eax, dword ptr [{key_reg} + {4 * col}]")
    e(f"mov r10d, dword ptr [{key_reg} + {4 * (4 + col)}]")
    e(f"mov r11d, {IV[col]}")
    e(d_init_insn)  # sets r12d
    emit_scalar_g(L, "eax", "r10d", "r11d", "r12d", mx=mx_expr, my=my_expr)
    for gpr, dst in zip(("eax", "r10d", "r11d", "r12d"), out_regs_or_offs):
        if use_stack:
            e(f"vpbroadcastd zmm0, {gpr}")
            e(f"vmovdqa32 zmmword ptr [rsp + {dst}], zmm0")
        else:
            e(f"vpbroadcastd {dst}, {gpr}")


def emit_hoist_r0_col_ymm(L, col, key_reg, d_init_insn, stack_offs, mx_expr=None, my_expr=None):
    """Compute Round-0 column `col` (1, 2, or 3) in scalar GPRs and store 4 broadcast YMMs to stack."""
    e = lambda s: L.append(f"    {s}")
    e(f"mov eax, dword ptr [{key_reg} + {4 * col}]")
    e(f"mov r10d, dword ptr [{key_reg} + {4 * (4 + col)}]")
    e(f"mov r11d, {IV[col]}")
    e(d_init_insn)
    emit_scalar_g(L, "eax", "r10d", "r11d", "r12d", mx=mx_expr, my=my_expr)
    for gpr, off in zip(("eax", "r10d", "r11d", "r12d"), stack_offs):
        e(f"vmovd xmm0, {gpr}")
        e("vpbroadcastd ymm0, xmm0")
        e(f"vmovdqa ymmword ptr [rsp + {off}], ymm0")


def emit_avx512_tweak_chain16(name):
    """16-lane AVX-512 fused multi-step chain kernel (trunc16):
    16 B counter-tweak chain (t increments +1/step, blen=16, R0 Cols 2&3 hoisted).
    Zero stack spills inside step loop: m0..3 in zmm16..19, ctr in zmm20..21."""
    L = [
        ".p2align 6",
        f".global {name}",
        f".hidden {name}",
        f".type {name}, @function",
        f"{name}:",
        ".cfi_startproc",
    ]
    e = lambda s: L.append(f"    {s}")
    done_lbl = f".L_{name}_done"
    g_lbl = f".L_{name}_grp"
    s_lbl = f".L_{name}_step"
    nwords = 4

    e("endbr64")
    e("test rsi, rsi")
    e(f"jz {done_lbl}")
    e("mov rax, rcx")
    e("shr rax, 32")
    e("test eax, eax")
    e(f"jz {done_lbl}")

    e("push r12")
    L.append(".cfi_def_cfa_offset 16")
    L.append(".cfi_offset r12, -16")
    e("push r13")
    L.append(".cfi_def_cfa_offset 24")
    L.append(".cfi_offset r13, -24")
    e("mov r13d, eax")  # r13d = steps

    emit_hoist_r0_col_zmm(L, 2, "rdx", "mov r12d, 16", ("zmm22", "zmm23", "zmm24", "zmm25"))
    emit_hoist_r0_col_zmm(L, 3, "rdx", "mov r12d, ecx\n    and r12d, 255", ("zmm26", "zmm27", "zmm28", "zmm29"))
    e("mov eax, 1")
    e("vpbroadcastd zmm30, eax")
    e("vpxord zmm31, zmm31, zmm31")

    L.append(".p2align 5")
    L.append(f"{g_lbl}:")
    for p in range(4):
        e(f"vmovdqu32 zmm{16 + p}, zmmword ptr [rdi + {64 * p}]")
    L.extend(transpose4x4("zmm16", "zmm17", "zmm18", "zmm19", "zmm0", "zmm1", "zmm2", "zmm3"))
    emit_avx512_load_counters(L, "zmm20", "zmm21", "zmm0", "zmm1", 0)

    e("mov r10d, r13d")  # step counter
    L.append(".p2align 5")
    L.append(f"{s_lbl}:")
    for i in (0, 1, 4, 5):
        e(f"vpbroadcastd zmm{i}, dword ptr [rdx + {4 * i}]")
    for i in (0, 1):
        e(f"mov eax, {IV[i]}")
        e(f"vpbroadcastd zmm{8 + i}, eax")
    e("vmovdqa32 zmm12, zmm20")
    e("vmovdqa32 zmm13, zmm21")
    e("vmovdqa32 zmm2, zmm22")
    e("vmovdqa32 zmm6, zmm23")
    e("vmovdqa32 zmm10, zmm24")
    e("vmovdqa32 zmm14, zmm25")
    e("vmovdqa32 zmm3, zmm26")
    e("vmovdqa32 zmm7, zmm27")
    e("vmovdqa32 zmm11, zmm28")
    e("vmovdqa32 zmm15, zmm29")

    for r in range(7):
        sched = SCHEDULE[r]
        for quads, base in ((COLS, 0), (DIAGS, 8)):
            active = quads[:2] if (r == 0 and base == 0) else quads
            cols = [(f"zmm{ai}", f"zmm{bi}", f"zmm{ci}", f"zmm{di}", sched[base + k], sched[base + k + 1])
                    for (ai, bi, ci, di), k in zip(active, range(0, 2 * len(active), 2))]
            for a, _, _, _, mx, _ in cols:
                if mx < nwords:
                    e(f"vpaddd {a}, {a}, zmm{16 + mx}")
            for a, b, _, _, _, _ in cols:
                e(f"vpaddd {a}, {a}, {b}")
            for a, _, _, d, _, _ in cols:
                e(f"vpxord {d}, {d}, {a}")
            for _, _, _, d, _, _ in cols:
                e(f"vprord {d}, {d}, 16")
            for _, _, c, d, _, _ in cols:
                e(f"vpaddd {c}, {c}, {d}")
            for _, b, c, _, _, _ in cols:
                e(f"vpxord {b}, {b}, {c}")
            for _, b, _, _, _, _ in cols:
                e(f"vprord {b}, {b}, 12")
            for a, _, _, _, _, my in cols:
                if my < nwords:
                    e(f"vpaddd {a}, {a}, zmm{16 + my}")
            for a, b, _, _, _, _ in cols:
                e(f"vpaddd {a}, {a}, {b}")
            for a, _, _, d, _, _ in cols:
                e(f"vpxord {d}, {d}, {a}")
            for _, _, _, d, _, _ in cols:
                e(f"vprord {d}, {d}, 8")
            for _, _, c, d, _, _ in cols:
                e(f"vpaddd {c}, {c}, {d}")
            for _, b, c, _, _, _ in cols:
                e(f"vpxord {b}, {b}, {c}")
            for _, b, _, _, _, _ in cols:
                e(f"vprord {b}, {b}, 7")

    for i in range(4):
        e(f"vpxord zmm{16 + i}, zmm{i}, zmm{8 + i}")
    e("dec r10d")
    e(f"jz .L_{name}_store")
    e("vpaddd zmm20, zmm20, zmm30")
    e("vpcmpeqd k1, zmm20, zmm31")
    e("vpaddd zmm21{k1}, zmm21, zmm30")
    e(f"jmp {s_lbl}")

    L.append(f".L_{name}_store:")
    L.extend(transpose4x4("zmm16", "zmm17", "zmm18", "zmm19", "zmm0", "zmm1", "zmm2", "zmm3"))
    for p in range(4):
        e(f"vmovdqu32 zmmword ptr [r8 + {64 * p}], zmm{16 + p}")
    e("add rdi, 256")
    e("add r8, 256")
    e("add r9, 128")
    e("dec rsi")
    e(f"jnz {g_lbl}")

    e("vzeroupper")
    e("pop r13")
    L.append(".cfi_def_cfa_offset 16")
    L.append(".cfi_restore r13")
    e("pop r12")
    L.append(".cfi_def_cfa_offset 8")
    L.append(".cfi_restore r12")
    L.append(f"{done_lbl}:")
    e("ret")
    L.append(".cfi_endproc")
    L.append(f".size {name}, .-{name}")
    return "\n".join(L)


def emit_avx512_tweak_chain16_x32(name):
    """32-lane double-pumped (2x16 interleaved) AVX-512 fused multi-step chain kernel (trunc16):
    Group A in zmm0..15, Group B in zmm16..31 (zero state spills)."""
    nwords = 4
    F_MA = 0       # 4 x 64 = 256 B
    F_MB = 256     # 4 x 64 = 256 B
    F_TA = 512     # 2 x 64 = 128 B
    F_TB = 640     # 2 x 64 = 128 B
    F_C23 = 768    # 8 x 64 = 512 B (Col 2 & Col 3)
    F_K01 = 1280   # 6 x 64 = 384 B (k0, k1, k4, k5, iv0, iv1)
    F_ONE = 1664   # 64 B
    F_ZER = 1728   # 64 B
    FRAME = 1792
    L = [
        ".p2align 6",
        f".global {name}",
        f".hidden {name}",
        f".type {name}, @function",
        f"{name}:",
        ".cfi_startproc",
    ]
    e = lambda s: L.append(f"    {s}")
    done_lbl = f".L_{name}_done"
    g_lbl = f".L_{name}_grp"
    s_lbl = f".L_{name}_step"

    e("endbr64")
    e("test rsi, rsi")
    e(f"jz {done_lbl}")
    e("mov rax, rcx")
    e("shr rax, 32")
    e("test eax, eax")
    e(f"jz {done_lbl}")

    e("push rbp")
    L.append(".cfi_def_cfa_offset 16")
    L.append(".cfi_offset rbp, -16")
    e("push r12")
    L.append(".cfi_def_cfa_offset 24")
    L.append(".cfi_offset r12, -24")
    e("push r13")
    L.append(".cfi_def_cfa_offset 32")
    L.append(".cfi_offset r13, -32")
    e("mov rbp, rsp")
    L.append(".cfi_def_cfa_register rbp")
    e("mov r13d, eax")
    e("and rsp, -64")
    e(f"sub rsp, {FRAME}")

    emit_hoist_r0_col_zmm(L, 2, "rdx", "mov r12d, 16", [F_C23 + 64 * i for i in range(4)], use_stack=True)
    emit_hoist_r0_col_zmm(L, 3, "rdx", "mov r12d, ecx\n    and r12d, 255", [F_C23 + 256 + 64 * i for i in range(4)], use_stack=True)
    for idx, ki in enumerate((0, 1, 4, 5)):
        e(f"vpbroadcastd zmm0, dword ptr [rdx + {4 * ki}]")
        e(f"vmovdqa32 zmmword ptr [rsp + {F_K01 + 64 * idx}], zmm0")
    for idx in (0, 1):
        e(f"mov eax, {IV[idx]}")
        e("vpbroadcastd zmm0, eax")
        e(f"vmovdqa32 zmmword ptr [rsp + {F_K01 + 256 + 64 * idx}], zmm0")
    e("mov eax, 1")
    e("vpbroadcastd zmm0, eax")
    e(f"vmovdqa32 zmmword ptr [rsp + {F_ONE}], zmm0")
    e("vpxord zmm0, zmm0, zmm0")
    e(f"vmovdqa32 zmmword ptr [rsp + {F_ZER}], zmm0")

    L.append(".p2align 5")
    L.append(f"{g_lbl}:")
    for in_off, dst_off in ((0, F_MA), (256, F_MB)):
        emit_avx512_load(L, 16, in_off=in_off)
        for i in range(4):
            e(f"vmovdqa32 zmmword ptr [rsp + {dst_off + 64 * i}], zmm{16 + i}")
    emit_avx512_load_counters(L, "zmm0", "zmm1", "zmm2", "zmm3", 0)
    e(f"vmovdqa32 zmmword ptr [rsp + {F_TA}], zmm0")
    e(f"vmovdqa32 zmmword ptr [rsp + {F_TA + 64}], zmm1")
    emit_avx512_load_counters(L, "zmm0", "zmm1", "zmm2", "zmm3", 128)
    e(f"vmovdqa32 zmmword ptr [rsp + {F_TB}], zmm0")
    e(f"vmovdqa32 zmmword ptr [rsp + {F_TB + 64}], zmm1")

    e("mov r10d, r13d")
    L.append(".p2align 5")
    L.append(f"{s_lbl}:")
    for idx, zi in enumerate((0, 1, 4, 5)):
        e(f"vmovdqa32 zmm{zi}, zmmword ptr [rsp + {F_K01 + 64 * idx}]")
        e(f"vmovdqa32 zmm{16 + zi}, zmm{zi}")
    for idx, zi in enumerate((8, 9)):
        e(f"vmovdqa32 zmm{zi}, zmmword ptr [rsp + {F_K01 + 256 + 64 * idx}]")
        e(f"vmovdqa32 zmm{16 + zi}, zmm{zi}")
    e(f"vmovdqa32 zmm12, zmmword ptr [rsp + {F_TA}]")
    e(f"vmovdqa32 zmm13, zmmword ptr [rsp + {F_TA + 64}]")
    e(f"vmovdqa32 zmm28, zmmword ptr [rsp + {F_TB}]")
    e(f"vmovdqa32 zmm29, zmmword ptr [rsp + {F_TB + 64}]")
    for idx, zi in enumerate((2, 6, 10, 14, 3, 7, 11, 15)):
        e(f"vmovdqa32 zmm{zi}, zmmword ptr [rsp + {F_C23 + 64 * idx}]")
        e(f"vmovdqa32 zmm{16 + zi}, zmm{zi}")

    for r in range(7):
        sched = SCHEDULE[r]
        for quads, base in ((COLS, 0), (DIAGS, 8)):
            active = quads[:2] if (r == 0 and base == 0) else quads
            colsA = [(f"zmm{ai}", f"zmm{bi}", f"zmm{ci}", f"zmm{di}", sched[base + k], sched[base + k + 1])
                     for (ai, bi, ci, di), k in zip(active, range(0, 2 * len(active), 2))]
            colsB = [(f"zmm{16 + ai}", f"zmm{16 + bi}", f"zmm{16 + ci}", f"zmm{16 + di}", sched[base + k], sched[base + k + 1])
                     for (ai, bi, ci, di), k in zip(active, range(0, 2 * len(active), 2))]
            for (aA, _, _, _, mx, _), (aB, _, _, _, _, _) in zip(colsA, colsB):
                if mx < nwords:
                    e(f"vpaddd {aA}, {aA}, zmmword ptr [rsp + {F_MA + 64 * mx}]")
                    e(f"vpaddd {aB}, {aB}, zmmword ptr [rsp + {F_MB + 64 * mx}]")
            for (aA, bA, _, _, _, _), (aB, bB, _, _, _, _) in zip(colsA, colsB):
                e(f"vpaddd {aA}, {aA}, {bA}")
                e(f"vpaddd {aB}, {aB}, {bB}")
            for (aA, _, _, dA, _, _), (aB, _, _, dB, _, _) in zip(colsA, colsB):
                e(f"vpxord {dA}, {dA}, {aA}")
                e(f"vpxord {dB}, {dB}, {aB}")
            for (_, _, _, dA, _, _), (_, _, _, dB, _, _) in zip(colsA, colsB):
                e(f"vprord {dA}, {dA}, 16")
                e(f"vprord {dB}, {dB}, 16")
            for (_, _, cA, dA, _, _), (_, _, cB, dB, _, _) in zip(colsA, colsB):
                e(f"vpaddd {cA}, {cA}, {dA}")
                e(f"vpaddd {cB}, {cB}, {dB}")
            for (_, bA, cA, _, _, _), (_, bB, cB, _, _, _) in zip(colsA, colsB):
                e(f"vpxord {bA}, {bA}, {cA}")
                e(f"vpxord {bB}, {bB}, {cB}")
            for (_, bA, _, _, _, _), (_, bB, _, _, _, _) in zip(colsA, colsB):
                e(f"vprord {bA}, {bA}, 12")
                e(f"vprord {bB}, {bB}, 12")
            for (aA, _, _, _, _, my), (aB, _, _, _, _, _) in zip(colsA, colsB):
                if my < nwords:
                    e(f"vpaddd {aA}, {aA}, zmmword ptr [rsp + {F_MA + 64 * my}]")
                    e(f"vpaddd {aB}, {aB}, zmmword ptr [rsp + {F_MB + 64 * my}]")
            for (aA, bA, _, _, _, _), (aB, bB, _, _, _, _) in zip(colsA, colsB):
                e(f"vpaddd {aA}, {aA}, {bA}")
                e(f"vpaddd {aB}, {aB}, {bB}")
            for (aA, _, _, dA, _, _), (aB, _, _, dB, _, _) in zip(colsA, colsB):
                e(f"vpxord {dA}, {dA}, {aA}")
                e(f"vpxord {dB}, {dB}, {aB}")
            for (_, _, _, dA, _, _), (_, _, _, dB, _, _) in zip(colsA, colsB):
                e(f"vprord {dA}, {dA}, 8")
                e(f"vprord {dB}, {dB}, 8")
            for (_, _, cA, dA, _, _), (_, _, cB, dB, _, _) in zip(colsA, colsB):
                e(f"vpaddd {cA}, {cA}, {dA}")
                e(f"vpaddd {cB}, {cB}, {dB}")
            for (_, bA, cA, _, _, _), (_, bB, cB, _, _, _) in zip(colsA, colsB):
                e(f"vpxord {bA}, {bA}, {cA}")
                e(f"vpxord {bB}, {bB}, {cB}")
            for (_, bA, _, _, _, _), (_, bB, _, _, _, _) in zip(colsA, colsB):
                e(f"vprord {bA}, {bA}, 7")
                e(f"vprord {bB}, {bB}, 7")

    for i in range(4):
        e(f"vpxord zmm{i}, zmm{i}, zmm{8 + i}")
        e(f"vpxord zmm{16 + i}, zmm{16 + i}, zmm{24 + i}")
    e("dec r10d")
    e(f"jz .L_{name}_store")
    for i in range(4):
        e(f"vmovdqa32 zmmword ptr [rsp + {F_MA + 64 * i}], zmm{i}")
        e(f"vmovdqa32 zmmword ptr [rsp + {F_MB + 64 * i}], zmm{16 + i}")
    e(f"vmovdqa32 zmm4, zmmword ptr [rsp + {F_ONE}]")
    e(f"vmovdqa32 zmm5, zmmword ptr [rsp + {F_ZER}]")
    for ft in (F_TA, F_TB):
        e(f"vmovdqa32 zmm0, zmmword ptr [rsp + {ft}]")
        e("vpaddd zmm0, zmm0, zmm4")
        e("vpcmpeqd k1, zmm0, zmm5")
        e(f"vmovdqa32 zmm1, zmmword ptr [rsp + {ft + 64}]")
        e("vpaddd zmm1{k1}, zmm1, zmm4")
        e(f"vmovdqa32 zmmword ptr [rsp + {ft}], zmm0")
        e(f"vmovdqa32 zmmword ptr [rsp + {ft + 64}], zmm1")
    e(f"jmp {s_lbl}")

    L.append(f".L_{name}_store:")
    L.extend(transpose4x4("zmm0", "zmm1", "zmm2", "zmm3", "zmm8", "zmm9", "zmm10", "zmm11"))
    for p in range(4):
        e(f"vmovdqu32 zmmword ptr [r8 + {64 * p}], zmm{p}")
    L.extend(transpose4x4("zmm16", "zmm17", "zmm18", "zmm19", "zmm0", "zmm1", "zmm2", "zmm3"))
    for p in range(4):
        e(f"vmovdqu32 zmmword ptr [r8 + {256 + 64 * p}], zmm{16 + p}")
    e("add rdi, 512")
    e("add r8, 512")
    e("add r9, 256")
    e("dec rsi")
    e(f"jnz {g_lbl}")

    e("vzeroupper")
    e("mov rsp, rbp")
    L.append(".cfi_def_cfa_register rsp")
    e("pop r13")
    L.append(".cfi_def_cfa_offset 24")
    L.append(".cfi_restore r13")
    e("pop r12")
    L.append(".cfi_def_cfa_offset 16")
    L.append(".cfi_restore r12")
    e("pop rbp")
    L.append(".cfi_def_cfa_offset 8")
    L.append(".cfi_restore rbp")
    e("ret")
    L.append(f"{done_lbl}:")
    e("ret")
    L.append(".cfi_endproc")
    L.append(f".size {name}, .-{name}")
    return "\n".join(L)


def emit_avx2_tweak_chain16(name):
    """8-lane AVX2 fused multi-step chain kernel (trunc16)."""
    nwords = 4
    F_M = 0       # 4 x 32 = 128 B
    F_TD = 128    # 4 x 32 = 128 B
    F_T = 256     # 2 x 32 = 64 B
    F_C23 = 320   # 8 x 32 = 256 B
    F_K01 = 576   # 6 x 32 = 192 B
    F_ONE = 768   # 32 B
    F_ZER = 800   # 32 B
    F_SCR = 832   # 32 B
    FRAME = 864
    L = [
        ".p2align 6",
        f".global {name}",
        f".hidden {name}",
        f".type {name}, @function",
        f"{name}:",
        ".cfi_startproc",
    ]
    e = lambda s: L.append(f"    {s}")
    done_lbl = f".L_{name}_done"
    g_lbl = f".L_{name}_grp"
    s_lbl = f".L_{name}_step"

    e("endbr64")
    e("test rsi, rsi")
    e(f"jz {done_lbl}")
    e("mov rax, rcx")
    e("shr rax, 32")
    e("test eax, eax")
    e(f"jz {done_lbl}")

    e("push rbp")
    L.append(".cfi_def_cfa_offset 16")
    L.append(".cfi_offset rbp, -16")
    e("push r12")
    L.append(".cfi_def_cfa_offset 24")
    L.append(".cfi_offset r12, -24")
    e("push r13")
    L.append(".cfi_def_cfa_offset 32")
    L.append(".cfi_offset r13, -32")
    e("mov rbp, rsp")
    L.append(".cfi_def_cfa_register rbp")
    e("mov r13d, eax")
    e("and rsp, -32")
    e(f"sub rsp, {FRAME}")

    emit_hoist_r0_col_ymm(L, 2, "rdx", "mov r12d, 16", [F_C23 + 32 * i for i in range(4)])
    emit_hoist_r0_col_ymm(L, 3, "rdx", "mov r12d, ecx\n    and r12d, 255", [F_C23 + 128 + 32 * i for i in range(4)])
    for idx, ki in enumerate((0, 1, 4, 5)):
        e(f"vpbroadcastd ymm0, dword ptr [rdx + {4 * ki}]")
        e(f"vmovdqa ymmword ptr [rsp + {F_K01 + 32 * idx}], ymm0")
    for idx in (0, 1):
        e(f"mov eax, {IV[idx]}")
        e("vmovd xmm0, eax")
        e("vpbroadcastd ymm0, xmm0")
        e(f"vmovdqa ymmword ptr [rsp + {F_K01 + 128 + 32 * idx}], ymm0")
    e("mov eax, 1")
    e("vmovd xmm0, eax")
    e("vpbroadcastd ymm0, xmm0")
    e(f"vmovdqa ymmword ptr [rsp + {F_ONE}], ymm0")
    e("vpxor ymm0, ymm0, ymm0")
    e(f"vmovdqa ymmword ptr [rsp + {F_ZER}], ymm0")

    e(f"mov rax, {ROT16_LO}")
    e(f"mov qword ptr [rsp + {F_SCR}], rax")
    e(f"mov rax, {ROT16_HI}")
    e(f"mov qword ptr [rsp + {F_SCR + 8}], rax")
    e(f"vbroadcasti128 ymm13, xmmword ptr [rsp + {F_SCR}]")
    e(f"mov rax, {ROT8_LO}")
    e(f"mov qword ptr [rsp + {F_SCR}], rax")
    e(f"mov rax, {ROT8_HI}")
    e(f"mov qword ptr [rsp + {F_SCR + 8}], rax")
    e(f"vbroadcasti128 ymm14, xmmword ptr [rsp + {F_SCR}]")

    L.append(".p2align 5")
    L.append(f"{g_lbl}:")
    for p in range(4):
        e(f"vmovdqu xmm{p}, xmmword ptr [rdi + {32 * p}]")
        e(f"vinserti128 ymm{p}, ymm{p}, xmmword ptr [rdi + {32 * p + 16}], 1")
    L.extend(transpose4x4("ymm0", "ymm1", "ymm2", "ymm3", "ymm8", "ymm9", "ymm10", "ymm11"))
    for i in range(4):
        e(f"vmovdqa ymmword ptr [rsp + {F_M + 32 * i}], ymm{i}")

    e("vmovdqu ymm0, ymmword ptr [r9]")
    e("vmovdqu ymm1, ymmword ptr [r9 + 32]")
    emit_avx2_deinterleave_u64_to_msg(L, F_T)

    e("mov r10d, r13d")
    L.append(".p2align 5")
    L.append(f"{s_lbl}:")
    for idx, yi in enumerate((0, 1, 4, 5)):
        e(f"vmovdqa ymm{yi}, ymmword ptr [rsp + {F_K01 + 32 * idx}]")
    for idx, yi in enumerate((8, 9)):
        e(f"vmovdqa ymm{yi}, ymmword ptr [rsp + {F_K01 + 128 + 32 * idx}]")
    e(f"vmovdqa ymm12, ymmword ptr [rsp + {F_T}]")
    e(f"vmovdqa ymmword ptr [rsp + {F_TD}], ymm12")
    e(f"vmovdqa ymm12, ymmword ptr [rsp + {F_T + 32}]")
    e(f"vmovdqa ymmword ptr [rsp + {F_TD + 32}], ymm12")
    for idx, yi in enumerate((2, 6, 10)):
        e(f"vmovdqa ymm{yi}, ymmword ptr [rsp + {F_C23 + 32 * idx}]")
    e(f"vmovdqa ymm12, ymmword ptr [rsp + {F_C23 + 96}]")
    e(f"vmovdqa ymmword ptr [rsp + {F_TD + 64}], ymm12")
    for idx, yi in enumerate((3, 7, 11)):
        e(f"vmovdqa ymm{yi}, ymmword ptr [rsp + {F_C23 + 128 + 32 * idx}]")
    e(f"vmovdqa ymm12, ymmword ptr [rsp + {F_C23 + 224}]")
    e(f"vmovdqa ymmword ptr [rsp + {F_TD + 96}], ymm12")

    for r in range(7):
        sched = SCHEDULE[r]
        for quads, base in ((COLS, 0), (DIAGS, 8)):
            active = quads[:2] if (r == 0 and base == 0) else quads
            for (ai, bi, ci, di), k in zip(active, range(0, 2 * len(active), 2)):
                a, b, c = f"ymm{ai}", f"ymm{bi}", f"ymm{ci}"
                doff = F_TD + 32 * (di - 12)
                mx, my = sched[base + k], sched[base + k + 1]
                e(f"vmovdqa ymm12, ymmword ptr [rsp + {doff}]")
                if mx < nwords:
                    e(f"vpaddd {a}, {a}, ymmword ptr [rsp + {F_M + 32 * mx}]")
                e(f"vpaddd {a}, {a}, {b}")
                e(f"vpxor ymm12, ymm12, {a}")
                e("vpshufb ymm12, ymm12, ymm13")
                e(f"vpaddd {c}, {c}, ymm12")
                e(f"vpxor {b}, {b}, {c}")
                e(f"vpsrld ymm15, {b}, 12")
                e(f"vpslld {b}, {b}, 20")
                e(f"vpor {b}, {b}, ymm15")
                if my < nwords:
                    e(f"vpaddd {a}, {a}, ymmword ptr [rsp + {F_M + 32 * my}]")
                e(f"vpaddd {a}, {a}, {b}")
                e(f"vpxor ymm12, ymm12, {a}")
                e("vpshufb ymm12, ymm12, ymm14")
                e(f"vpaddd {c}, {c}, ymm12")
                e(f"vmovdqa ymmword ptr [rsp + {doff}], ymm12")
                e(f"vpxor {b}, {b}, {c}")
                e(f"vpsrld ymm15, {b}, 7")
                e(f"vpslld {b}, {b}, 25")
                e(f"vpor {b}, {b}, ymm15")

    for i in range(4):
        e(f"vpxor ymm{i}, ymm{i}, ymm{8 + i}")
    e("dec r10d")
    e(f"jz .L_{name}_store")
    for i in range(4):
        e(f"vmovdqa ymmword ptr [rsp + {F_M + 32 * i}], ymm{i}")
    e(f"vmovdqa ymm0, ymmword ptr [rsp + {F_T}]")
    e(f"vpaddd ymm0, ymm0, ymmword ptr [rsp + {F_ONE}]")
    e(f"vpcmpeqd ymm1, ymm0, ymmword ptr [rsp + {F_ZER}]")
    e(f"vmovdqa ymm2, ymmword ptr [rsp + {F_T + 32}]")
    e("vpsubd ymm2, ymm2, ymm1")
    e(f"vmovdqa ymmword ptr [rsp + {F_T}], ymm0")
    e(f"vmovdqa ymmword ptr [rsp + {F_T + 32}], ymm2")
    e(f"jmp {s_lbl}")

    L.append(f".L_{name}_store:")
    L.extend(transpose4x4("ymm0", "ymm1", "ymm2", "ymm3", "ymm8", "ymm9", "ymm10", "ymm11"))
    for p in range(4):
        e(f"vmovdqu ymmword ptr [r8 + {32 * p}], ymm{p}")
    e("add rdi, 128")
    e("add r8, 128")
    e("add r9, 64")
    e("dec rsi")
    e(f"jnz {g_lbl}")

    e("vzeroupper")
    e("mov rsp, rbp")
    L.append(".cfi_def_cfa_register rsp")
    e("pop r13")
    L.append(".cfi_def_cfa_offset 24")
    L.append(".cfi_restore r13")
    e("pop r12")
    L.append(".cfi_def_cfa_offset 16")
    L.append(".cfi_restore r12")
    e("pop rbp")
    L.append(".cfi_def_cfa_offset 8")
    L.append(".cfi_restore rbp")
    e("ret")
    L.append(f"{done_lbl}:")
    e("ret")
    L.append(".cfi_endproc")
    L.append(f".size {name}, .-{name}")
    return "\n".join(L)


def emit_avx512_xof0(name, x32=False, range0=False):
    """Sequential 0 B kernel (16 or 32 lanes/group, 64 B XOF blocks when range0=False or
    32 B/16 B folded outputs when range0=True; zero message adds, Round-0 Cols 1, 2, AND 3
    ALL hoisted once in prologue, zero counter array in RAM):
    fn(start_ctr: u64, groups: u64, key: *const u32, flags: u32, out: *mut u8)
       rdi             rsi          rdx              ecx         r8
    Caller ensures `start_ctr as u32` does not wrap across `groups * W` lanes."""
    W = 32 if x32 else 16
    lane_perm = [0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15]
    F_TLO_A = 0     # 64 B
    F_TLO_B = 64    # 64 B (x32 only)
    F_STEP = 128    # 64 B
    F_C123 = 192    # 12 x 64 = 768 B (hoisted R0 Col 1, 2, 3)
    F_K0 = 960      # 3 x 64 = 192 B (k0, k4, iv0)
    F_SAVE = 1152   # 4 x 64 = 256 B (x32 only: save zmm16..19 during Group A store)
    FRAME = 1408 if x32 else 1152
    L = [
        ".p2align 6",
        f".global {name}",
        f".hidden {name}",
        f".type {name}, @function",
        f"{name}:",
        ".cfi_startproc",
    ]
    e = lambda s: L.append(f"    {s}")
    done_lbl = f".L_{name}_done"
    g_lbl = f".L_{name}_grp"

    e("endbr64")
    e("test rsi, rsi")
    e(f"jz {done_lbl}")

    e("push rbp")
    L.append(".cfi_def_cfa_offset 16")
    L.append(".cfi_offset rbp, -16")
    e("push r12")
    L.append(".cfi_def_cfa_offset 24")
    L.append(".cfi_offset r12, -24")
    e("mov rbp, rsp")
    L.append(".cfi_def_cfa_register rbp")
    e("and rsp, -64")
    e(f"sub rsp, {FRAME}")

    # Hoist Round-0 Columns 1, 2, and 3 ONCE (only Column 0 runs in Round 0!).
    emit_hoist_r0_col_zmm(L, 1, "rdx", "mov r12, rdi\n    shr r12, 32", [F_C123 + 64 * i for i in range(4)], use_stack=True)
    emit_hoist_r0_col_zmm(L, 2, "rdx", "xor r12d, r12d", [F_C123 + 256 + 64 * i for i in range(4)], use_stack=True)
    emit_hoist_r0_col_zmm(L, 3, "rdx", "mov r12d, ecx\n    and r12d, 255", [F_C123 + 512 + 64 * i for i in range(4)], use_stack=True)

    e("vpbroadcastd zmm0, dword ptr [rdx]")
    e(f"vmovdqa32 zmmword ptr [rsp + {F_K0}], zmm0")
    e("vpbroadcastd zmm0, dword ptr [rdx + 16]")
    e(f"vmovdqa32 zmmword ptr [rsp + {F_K0 + 64}], zmm0")
    e(f"mov eax, {IV[0]}")
    e("vpbroadcastd zmm0, eax")
    e(f"vmovdqa32 zmmword ptr [rsp + {F_K0 + 128}], zmm0")

    for i, off_val in enumerate(lane_perm):
        e(f"mov dword ptr [rsp + {F_TLO_A + 4 * i}], {off_val}")
    e("vpbroadcastd zmm0, edi")
    e(f"vpaddd zmm0, zmm0, zmmword ptr [rsp + {F_TLO_A}]")
    e(f"vmovdqa32 zmmword ptr [rsp + {F_TLO_A}], zmm0")
    if x32:
        e("mov eax, 16")
        e("vpbroadcastd zmm1, eax")
        e("vpaddd zmm0, zmm0, zmm1")
        e(f"vmovdqa32 zmmword ptr [rsp + {F_TLO_B}], zmm0")
    e(f"mov eax, {W}")
    e("vpbroadcastd zmm0, eax")
    e(f"vmovdqa32 zmmword ptr [rsp + {F_STEP}], zmm0")

    L.append(".p2align 5")
    L.append(f"{g_lbl}:")
    e(f"vmovdqa32 zmm0, zmmword ptr [rsp + {F_K0}]")
    e(f"vmovdqa32 zmm4, zmmword ptr [rsp + {F_K0 + 64}]")
    e(f"vmovdqa32 zmm8, zmmword ptr [rsp + {F_K0 + 128}]")
    e(f"vmovdqa32 zmm12, zmmword ptr [rsp + {F_TLO_A}]")
    if x32:
        e("vmovdqa32 zmm16, zmm0")
        e("vmovdqa32 zmm20, zmm4")
        e("vmovdqa32 zmm24, zmm8")
        e(f"vmovdqa32 zmm28, zmmword ptr [rsp + {F_TLO_B}]")
    for idx, zi in enumerate((1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15)):
        e(f"vmovdqa32 zmm{zi}, zmmword ptr [rsp + {F_C123 + 64 * idx}]")
        if x32:
            e(f"vmovdqa32 zmm{16 + zi}, zmm{zi}")

    for r in range(7):
        for quads, base in ((COLS, 0), (DIAGS, 8)):
            active = quads[:1] if (r == 0 and base == 0) else quads
            if not x32:
                cols = [(f"zmm{ai}", f"zmm{bi}", f"zmm{ci}", f"zmm{di}") for (ai, bi, ci, di) in active]
                for a, b, _, _ in cols:
                    e(f"vpaddd {a}, {a}, {b}")
                for a, _, _, d in cols:
                    e(f"vpxord {d}, {d}, {a}")
                for _, _, _, d in cols:
                    e(f"vprord {d}, {d}, 16")
                for _, _, c, d in cols:
                    e(f"vpaddd {c}, {c}, {d}")
                for _, b, c, _ in cols:
                    e(f"vpxord {b}, {b}, {c}")
                for _, b, _, _ in cols:
                    e(f"vprord {b}, {b}, 12")
                for a, b, _, _ in cols:
                    e(f"vpaddd {a}, {a}, {b}")
                for a, _, _, d in cols:
                    e(f"vpxord {d}, {d}, {a}")
                for _, _, _, d in cols:
                    e(f"vprord {d}, {d}, 8")
                for _, _, c, d in cols:
                    e(f"vpaddd {c}, {c}, {d}")
                for _, b, c, _ in cols:
                    e(f"vpxord {b}, {b}, {c}")
                for _, b, _, _ in cols:
                    e(f"vprord {b}, {b}, 7")
            else:
                colsA = [(f"zmm{ai}", f"zmm{bi}", f"zmm{ci}", f"zmm{di}") for (ai, bi, ci, di) in active]
                colsB = [(f"zmm{16 + ai}", f"zmm{16 + bi}", f"zmm{16 + ci}", f"zmm{16 + di}") for (ai, bi, ci, di) in active]
                for (aA, bA, _, _), (aB, bB, _, _) in zip(colsA, colsB):
                    e(f"vpaddd {aA}, {aA}, {bA}")
                    e(f"vpaddd {aB}, {aB}, {bB}")
                for (aA, _, _, dA), (aB, _, _, dB) in zip(colsA, colsB):
                    e(f"vpxord {dA}, {dA}, {aA}")
                    e(f"vpxord {dB}, {dB}, {aB}")
                for (_, _, _, dA), (_, _, _, dB) in zip(colsA, colsB):
                    e(f"vprord {dA}, {dA}, 16")
                    e(f"vprord {dB}, {dB}, 16")
                for (_, _, cA, dA), (_, _, cB, dB) in zip(colsA, colsB):
                    e(f"vpaddd {cA}, {cA}, {dA}")
                    e(f"vpaddd {cB}, {cB}, {dB}")
                for (_, bA, cA, _), (_, bB, cB, _) in zip(colsA, colsB):
                    e(f"vpxord {bA}, {bA}, {cA}")
                    e(f"vpxord {bB}, {bB}, {cB}")
                for (_, bA, _, _), (_, bB, _, _) in zip(colsA, colsB):
                    e(f"vprord {bA}, {bA}, 12")
                    e(f"vprord {bB}, {bB}, 12")
                for (aA, bA, _, _), (aB, bB, _, _) in zip(colsA, colsB):
                    e(f"vpaddd {aA}, {aA}, {bA}")
                    e(f"vpaddd {aB}, {aB}, {bB}")
                for (aA, _, _, dA), (aB, _, _, dB) in zip(colsA, colsB):
                    e(f"vpxord {dA}, {dA}, {aA}")
                    e(f"vpxord {dB}, {dB}, {aB}")
                for (_, _, _, dA), (_, _, _, dB) in zip(colsA, colsB):
                    e(f"vprord {dA}, {dA}, 8")
                    e(f"vprord {dB}, {dB}, 8")
                for (_, _, cA, dA), (_, _, cB, dB) in zip(colsA, colsB):
                    e(f"vpaddd {cA}, {cA}, {dA}")
                    e(f"vpaddd {cB}, {cB}, {dB}")
                for (_, bA, cA, _), (_, bB, cB, _) in zip(colsA, colsB):
                    e(f"vpxord {bA}, {bA}, {cA}")
                    e(f"vpxord {bB}, {bB}, {cB}")
                for (_, bA, _, _), (_, bB, _, _) in zip(colsA, colsB):
                    e(f"vprord {bA}, {bA}, 7")
                    e(f"vprord {bB}, {bB}, 7")

    def emit_store_xof16(base_z, sc0, sc1, sc2, sc3, out_off):
        for i in range(8):
            e(f"vpxord zmm{base_z + i}, zmm{base_z + i}, zmm{base_z + 8 + i}")
        for i in range(8):
            e(f"vpbroadcastd {sc0}, dword ptr [rdx + {4 * i}]")
            e(f"vpxord zmm{base_z + 8 + i}, zmm{base_z + 8 + i}, {sc0}")
        L.extend(transpose4x4(f"zmm{base_z + 0}", f"zmm{base_z + 1}", f"zmm{base_z + 2}", f"zmm{base_z + 3}", sc0, sc1, sc2, sc3))
        L.extend(transpose4x4(f"zmm{base_z + 4}", f"zmm{base_z + 5}", f"zmm{base_z + 6}", f"zmm{base_z + 7}", sc0, sc1, sc2, sc3))
        L.extend(transpose4x4(f"zmm{base_z + 8}", f"zmm{base_z + 9}", f"zmm{base_z + 10}", f"zmm{base_z + 11}", sc0, sc1, sc2, sc3))
        L.extend(transpose4x4(f"zmm{base_z + 12}", f"zmm{base_z + 13}", f"zmm{base_z + 14}", f"zmm{base_z + 15}", sc0, sc1, sc2, sc3))
        for p in range(4):
            e(f"vshufi32x4 {sc0}, zmm{base_z + p}, zmm{base_z + 4 + p}, 0x44")
            e(f"vshufi32x4 {sc0}, {sc0}, {sc0}, 0xd8")
            e(f"vshufi32x4 {sc1}, zmm{base_z + 8 + p}, zmm{base_z + 12 + p}, 0x44")
            e(f"vshufi32x4 {sc1}, {sc1}, {sc1}, 0xd8")
            e(f"vshufi32x4 {sc2}, {sc0}, {sc1}, 0x44")
            e(f"vmovdqu32 zmmword ptr [r8 + {out_off + 256 * p}], {sc2}")
            e(f"vshufi32x4 {sc3}, {sc0}, {sc1}, 0xee")
            e(f"vmovdqu32 zmmword ptr [r8 + {out_off + 256 * p + 64}], {sc3}")
            e(f"vshufi32x4 {sc0}, zmm{base_z + p}, zmm{base_z + 4 + p}, 0xee")
            e(f"vshufi32x4 {sc0}, {sc0}, {sc0}, 0xd8")
            e(f"vshufi32x4 {sc1}, zmm{base_z + 8 + p}, zmm{base_z + 12 + p}, 0xee")
            e(f"vshufi32x4 {sc1}, {sc1}, {sc1}, 0xd8")
            e(f"vshufi32x4 {sc2}, {sc0}, {sc1}, 0x44")
            e(f"vmovdqu32 zmmword ptr [r8 + {out_off + 256 * p + 128}], {sc2}")
            e(f"vshufi32x4 {sc3}, {sc0}, {sc1}, 0xee")
            e(f"vmovdqu32 zmmword ptr [r8 + {out_off + 256 * p + 192}], {sc3}")

    if not range0:
        if not x32:
            emit_store_xof16(0, "zmm28", "zmm29", "zmm30", "zmm31", 0)
            e("add r8, 1024")
        else:
            for k in range(4):
                e(f"vmovdqa32 zmmword ptr [rsp + {F_SAVE + 64 * k}], zmm{16 + k}")
            emit_store_xof16(0, "zmm16", "zmm17", "zmm18", "zmm19", 0)
            for k in range(4):
                e(f"vmovdqa32 zmm{16 + k}, zmmword ptr [rsp + {F_SAVE + 64 * k}]")
            emit_store_xof16(16, "zmm0", "zmm1", "zmm2", "zmm3", 1024)
            e("add r8, 2048")
    else:
        for i in range(4):
            e(f"vpxord zmm{i}, zmm{i}, zmm{8 + i}")
            if x32:
                e(f"vpxord zmm{16 + i}, zmm{16 + i}, zmm{24 + i}")
        t16_lbl = f".L_{name}_t16"
        nxt_lbl = f".L_{name}_next"
        e("test ecx, 256")
        e(f"jnz {t16_lbl}")

        for i in range(4, 8):
            e(f"vpxord zmm{i}, zmm{i}, zmm{8 + i}")
            if x32:
                e(f"vpxord zmm{16 + i}, zmm{16 + i}, zmm{24 + i}")
        emit_avx512_store_f32_half(L, 0, 8, out_off=0)
        if x32:
            emit_avx512_store_f32_half(L, 16, 0, out_off=512)
        e(f"add r8, {32 * W}")
        e(f"jmp {nxt_lbl}")

        L.append(f"{t16_lbl}:")
        emit_avx512_store_t16_half(L, 0, 8, out_off=0)
        if x32:
            emit_avx512_store_t16_half(L, 16, 0, out_off=256)
        e(f"add r8, {16 * W}")
        L.append(f"{nxt_lbl}:")

    e(f"vmovdqa32 zmm0, zmmword ptr [rsp + {F_TLO_A}]")
    e(f"vpaddd zmm0, zmm0, zmmword ptr [rsp + {F_STEP}]")
    e(f"vmovdqa32 zmmword ptr [rsp + {F_TLO_A}], zmm0")
    if x32:
        e(f"vmovdqa32 zmm0, zmmword ptr [rsp + {F_TLO_B}]")
        e(f"vpaddd zmm0, zmm0, zmmword ptr [rsp + {F_STEP}]")
        e(f"vmovdqa32 zmmword ptr [rsp + {F_TLO_B}], zmm0")
    e("dec rsi")
    e(f"jnz {g_lbl}")

    e("vzeroupper")
    e("mov rsp, rbp")
    L.append(".cfi_def_cfa_register rsp")
    e("pop r12")
    L.append(".cfi_def_cfa_offset 16")
    L.append(".cfi_restore r12")
    e("pop rbp")
    L.append(".cfi_def_cfa_offset 8")
    L.append(".cfi_restore rbp")
    e("ret")
    L.append(f"{done_lbl}:")
    e("ret")
    L.append(".cfi_endproc")
    L.append(f".size {name}, .-{name}")
    return "\n".join(L)


def emit_avx2_xof0(name, range0=False):
    """8-lane AVX2 sequential 0 B kernel (64 B XOF blocks when range0=False or 32 B/16 B
    folded outputs when range0=True; Round-0 Cols 1, 2, 3 hoisted)."""
    lane_perm = [0, 2, 4, 6, 1, 3, 5, 7]
    F_TD = 0       # 4 x 32 = 128 B
    F_TLO = 128    # 32 B
    F_STEP = 160   # 32 B
    F_C123 = 192   # 12 x 32 = 384 B
    F_K0 = 576     # 3 x 32 = 96 B
    F_SCR = 672    # 32 B
    F_S8 = 704     # 4 x 32 = 128 B (save ymm8..11 during lo32 transpose)
    FRAME = 832
    L = [
        ".p2align 6",
        f".global {name}",
        f".hidden {name}",
        f".type {name}, @function",
        f"{name}:",
        ".cfi_startproc",
    ]
    e = lambda s: L.append(f"    {s}")
    done_lbl = f".L_{name}_done"
    g_lbl = f".L_{name}_grp"

    e("endbr64")
    e("test rsi, rsi")
    e(f"jz {done_lbl}")

    e("push rbp")
    L.append(".cfi_def_cfa_offset 16")
    L.append(".cfi_offset rbp, -16")
    e("push r12")
    L.append(".cfi_def_cfa_offset 24")
    L.append(".cfi_offset r12, -24")
    e("mov rbp, rsp")
    L.append(".cfi_def_cfa_register rbp")
    e("and rsp, -32")
    e(f"sub rsp, {FRAME}")

    emit_hoist_r0_col_ymm(L, 1, "rdx", "mov r12, rdi\n    shr r12, 32", [F_C123 + 32 * i for i in range(4)])
    emit_hoist_r0_col_ymm(L, 2, "rdx", "xor r12d, r12d", [F_C123 + 128 + 32 * i for i in range(4)])
    emit_hoist_r0_col_ymm(L, 3, "rdx", "mov r12d, ecx\n    and r12d, 255", [F_C123 + 256 + 32 * i for i in range(4)])
    e("vpbroadcastd ymm0, dword ptr [rdx]")
    e(f"vmovdqa ymmword ptr [rsp + {F_K0}], ymm0")
    e("vpbroadcastd ymm0, dword ptr [rdx + 16]")
    e(f"vmovdqa ymmword ptr [rsp + {F_K0 + 32}], ymm0")
    e(f"mov eax, {IV[0]}")
    e("vmovd xmm0, eax")
    e("vpbroadcastd ymm0, xmm0")
    e(f"vmovdqa ymmword ptr [rsp + {F_K0 + 64}], ymm0")

    for i, off_val in enumerate(lane_perm):
        e(f"mov dword ptr [rsp + {F_TLO + 4 * i}], {off_val}")
    e("vmovd xmm0, edi")
    e("vpbroadcastd ymm0, xmm0")
    e(f"vpaddd ymm0, ymm0, ymmword ptr [rsp + {F_TLO}]")
    e(f"vmovdqa ymmword ptr [rsp + {F_TLO}], ymm0")
    e("mov eax, 8")
    e("vmovd xmm0, eax")
    e("vpbroadcastd ymm0, xmm0")
    e(f"vmovdqa ymmword ptr [rsp + {F_STEP}], ymm0")

    e(f"mov rax, {ROT16_LO}")
    e(f"mov qword ptr [rsp + {F_SCR}], rax")
    e(f"mov rax, {ROT16_HI}")
    e(f"mov qword ptr [rsp + {F_SCR + 8}], rax")
    e(f"vbroadcasti128 ymm13, xmmword ptr [rsp + {F_SCR}]")
    e(f"mov rax, {ROT8_LO}")
    e(f"mov qword ptr [rsp + {F_SCR}], rax")
    e(f"mov rax, {ROT8_HI}")
    e(f"mov qword ptr [rsp + {F_SCR + 8}], rax")
    e(f"vbroadcasti128 ymm14, xmmword ptr [rsp + {F_SCR}]")

    L.append(".p2align 5")
    L.append(f"{g_lbl}:")
    e(f"vmovdqa ymm0, ymmword ptr [rsp + {F_K0}]")
    e(f"vmovdqa ymm4, ymmword ptr [rsp + {F_K0 + 32}]")
    e(f"vmovdqa ymm8, ymmword ptr [rsp + {F_K0 + 64}]")
    e(f"vmovdqa ymm12, ymmword ptr [rsp + {F_TLO}]")
    e(f"vmovdqa ymmword ptr [rsp + {F_TD}], ymm12")
    for ci, (r0, r1, r2, d_idx) in enumerate(((1, 5, 9, 1), (2, 6, 10, 2), (3, 7, 11, 3))):
        base_c = F_C123 + 128 * ci
        e(f"vmovdqa ymm{r0}, ymmword ptr [rsp + {base_c}]")
        e(f"vmovdqa ymm{r1}, ymmword ptr [rsp + {base_c + 32}]")
        e(f"vmovdqa ymm{r2}, ymmword ptr [rsp + {base_c + 64}]")
        e(f"vmovdqa ymm12, ymmword ptr [rsp + {base_c + 96}]")
        e(f"vmovdqa ymmword ptr [rsp + {F_TD + 32 * d_idx}], ymm12")

    for r in range(7):
        for quads, base in ((COLS, 0), (DIAGS, 8)):
            active = quads[:1] if (r == 0 and base == 0) else quads
            for (ai, bi, ci, di) in active:
                a, b, c = f"ymm{ai}", f"ymm{bi}", f"ymm{ci}"
                doff = F_TD + 32 * (di - 12)
                e(f"vmovdqa ymm12, ymmword ptr [rsp + {doff}]")
                e(f"vpaddd {a}, {a}, {b}")
                e(f"vpxor ymm12, ymm12, {a}")
                e("vpshufb ymm12, ymm12, ymm13")
                e(f"vpaddd {c}, {c}, ymm12")
                e(f"vpxor {b}, {b}, {c}")
                e(f"vpsrld ymm15, {b}, 12")
                e(f"vpslld {b}, {b}, 20")
                e(f"vpor {b}, {b}, ymm15")
                e(f"vpaddd {a}, {a}, {b}")
                e(f"vpxor ymm12, ymm12, {a}")
                e("vpshufb ymm12, ymm12, ymm14")
                e(f"vpaddd {c}, {c}, ymm12")
                e(f"vmovdqa ymmword ptr [rsp + {doff}], ymm12")
                e(f"vpxor {b}, {b}, {c}")
                e(f"vpsrld ymm15, {b}, 7")
                e(f"vpslld {b}, {b}, 25")
                e(f"vpor {b}, {b}, ymm15")

    if not range0:
        for i in range(4):
            e(f"vmovdqa ymmword ptr [rsp + {F_S8 + 32 * i}], ymm{8 + i}")
            e(f"vpxor ymm{i}, ymm{i}, ymm{8 + i}")
        for i in range(4):
            e(f"vpxor ymm{4 + i}, ymm{4 + i}, ymmword ptr [rsp + {F_TD + 32 * i}]")
        L.extend(transpose4x4("ymm0", "ymm1", "ymm2", "ymm3", "ymm8", "ymm9", "ymm10", "ymm11"))
        L.extend(transpose4x4("ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11"))
        for p in range(4):
            e(f"vperm2i128 ymm8, ymm{p}, ymm{4 + p}, 0x20")
            e(f"vperm2i128 ymm9, ymm{p}, ymm{4 + p}, 0x31")
            e(f"vmovdqu ymmword ptr [r8 + {128 * p}], ymm8")
            e(f"vmovdqu ymmword ptr [r8 + {128 * p + 64}], ymm9")
        for i in range(4):
            e(f"vpbroadcastd ymm12, dword ptr [rdx + {4 * i}]")
            e(f"vpxor ymm{i}, ymm12, ymmword ptr [rsp + {F_S8 + 32 * i}]")
        for i in range(4):
            e(f"vpbroadcastd ymm12, dword ptr [rdx + {16 + 4 * i}]")
            e(f"vpxor ymm{4 + i}, ymm12, ymmword ptr [rsp + {F_TD + 32 * i}]")
        L.extend(transpose4x4("ymm0", "ymm1", "ymm2", "ymm3", "ymm8", "ymm9", "ymm10", "ymm11"))
        L.extend(transpose4x4("ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11"))
        for p in range(4):
            e(f"vperm2i128 ymm8, ymm{p}, ymm{4 + p}, 0x20")
            e(f"vperm2i128 ymm9, ymm{p}, ymm{4 + p}, 0x31")
            e(f"vmovdqu ymmword ptr [r8 + {128 * p + 32}], ymm8")
            e(f"vmovdqu ymmword ptr [r8 + {128 * p + 96}], ymm9")
        e("add r8, 512")
    else:
        t16_lbl = f".L_{name}_t16"
        nxt_lbl = f".L_{name}_next"
        for i in range(4):
            e(f"vpxor ymm{i}, ymm{i}, ymm{8 + i}")
        e("test ecx, 256")
        e(f"jnz {t16_lbl}")

        for i in range(4):
            e(f"vpxor ymm{4 + i}, ymm{4 + i}, ymmword ptr [rsp + {F_TD + 32 * i}]")
        L.extend(transpose4x4("ymm0", "ymm1", "ymm2", "ymm3", "ymm8", "ymm9", "ymm10", "ymm11"))
        L.extend(transpose4x4("ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11"))
        for p in range(4):
            e(f"vperm2i128 ymm8, ymm{p}, ymm{4 + p}, 0x20")
            e(f"vperm2i128 ymm9, ymm{p}, ymm{4 + p}, 0x31")
            e(f"vmovdqu ymmword ptr [r8 + {64 * p}], ymm8")
            e(f"vmovdqu ymmword ptr [r8 + {64 * p + 32}], ymm9")
        e("add r8, 256")
        e(f"jmp {nxt_lbl}")

        L.append(f"{t16_lbl}:")
        L.extend(transpose4x4("ymm0", "ymm1", "ymm2", "ymm3", "ymm8", "ymm9", "ymm10", "ymm11"))
        e("vmovdqu ymmword ptr [r8], ymm0")
        e("vmovdqu ymmword ptr [r8 + 32], ymm1")
        e("vmovdqu ymmword ptr [r8 + 64], ymm2")
        e("vmovdqu ymmword ptr [r8 + 96], ymm3")
        e("add r8, 128")
        L.append(f"{nxt_lbl}:")

    e(f"vmovdqa ymm0, ymmword ptr [rsp + {F_TLO}]")
    e(f"vpaddd ymm0, ymm0, ymmword ptr [rsp + {F_STEP}]")
    e(f"vmovdqa ymmword ptr [rsp + {F_TLO}], ymm0")
    e("dec rsi")
    e(f"jnz {g_lbl}")

    e("vzeroupper")
    e("mov rsp, rbp")
    L.append(".cfi_def_cfa_register rsp")
    e("pop r12")
    L.append(".cfi_def_cfa_offset 16")
    L.append(".cfi_restore r12")
    e("pop rbp")
    L.append(".cfi_def_cfa_offset 8")
    L.append(".cfi_restore rbp")
    e("ret")
    L.append(f"{done_lbl}:")
    e("ret")
    L.append(".cfi_endproc")
    L.append(f".size {name}, .-{name}")
    return "\n".join(L)




def emit_avx2_packed_tweak_p9(name, nbytes):
    """9-lane (8 AVX2 + 1 GPR scalar) hybrid per-lane-counter packed kernel (nbytes in {16, 32, 64}):
    fn(input: *const u8, groups: u64, key: *const u32, flags: u32, out: *mut u8, counters: *const u64)
       rdi               rsi          rdx              ecx         r8            r9"""
    nwords = nbytes // 4
    F_M = 0        # nwords * 32 (<= 512 B)
    F_TD = 512     # 4 * 32 = 128 B
    F_KIV = 640    # 14 * 32 = 448 B (8 key + 4 IV + blen + flags)
    F_SCM = 1088   # 64 B: scalar input
    F_SC = 1152    # 32 B: scalar 32 B output
    F_SCD = 1184   # 16 B: scalar d0..d3
    F_META = 1200  # +0=in, +8=groups, +16=out, +24=ctrs, +32=flags
    FRAME = 1248

    L = [
        ".p2align 5",
        f".global {name}",
        f".hidden {name}",
        f".type {name}, @function",
        f"{name}:",
        ".cfi_startproc",
    ]
    e = lambda s: L.append(f"    {s}")
    done_lbl = f".L_{name}_done"
    g_lbl = f".L_{name}_grp"

    e("endbr64")
    e("test rsi, rsi")
    e(f"jz {done_lbl}")

    e("push rbp")
    L.append(".cfi_def_cfa_offset 16")
    L.append(".cfi_offset rbp, -16")
    for idx, reg in enumerate(("rbx", "r12", "r13", "r14", "r15"), start=1):
        e(f"push {reg}")
        L.append(f".cfi_def_cfa_offset {16 + 8 * idx}")
        L.append(f".cfi_offset {reg}, {-16 - 8 * idx}")
    e("mov rbp, rsp")
    L.append(".cfi_def_cfa_register rbp")
    e("and rsp, -32")
    e(f"sub rsp, {FRAME}")

    e(f"mov qword ptr [rsp + {F_META + 0}], rdi")
    e(f"mov qword ptr [rsp + {F_META + 8}], rsi")
    e(f"mov qword ptr [rsp + {F_META + 16}], r8")
    e(f"mov qword ptr [rsp + {F_META + 24}], r9")
    e(f"mov dword ptr [rsp + {F_META + 32}], ecx")

    e(f"mov rax, {ROT16_LO}")
    e(f"mov qword ptr [rsp + {F_TD}], rax")
    e(f"mov rax, {ROT16_HI}")
    e(f"mov qword ptr [rsp + {F_TD + 8}], rax")
    e(f"vbroadcasti128 ymm13, xmmword ptr [rsp + {F_TD}]")
    e(f"mov rax, {ROT8_LO}")
    e(f"mov qword ptr [rsp + {F_TD}], rax")
    e(f"mov rax, {ROT8_HI}")
    e(f"mov qword ptr [rsp + {F_TD + 8}], rax")
    e(f"vbroadcasti128 ymm14, xmmword ptr [rsp + {F_TD}]")

    for i in range(8):
        e(f"vpbroadcastd ymm0, dword ptr [rdx + {4 * i}]")
        e(f"vmovdqa ymmword ptr [rsp + {F_KIV + 32 * i}], ymm0")
    for i in range(4):
        e(f"mov eax, {IV[i]}")
        e("vmovd xmm0, eax")
        e("vpbroadcastd ymm0, xmm0")
        e(f"vmovdqa ymmword ptr [rsp + {F_KIV + 32 * (8 + i)}], ymm0")
    e(f"mov eax, {nbytes}")
    e("vmovd xmm0, eax")
    e("vpbroadcastd ymm0, xmm0")
    e(f"vmovdqa ymmword ptr [rsp + {F_KIV + 32 * 12}], ymm0")
    e("mov eax, ecx")
    e("and eax, 255")
    e("vmovd xmm0, eax")
    e("vpbroadcastd ymm0, xmm0")
    e(f"vmovdqa ymmword ptr [rsp + {F_KIV + 32 * 13}], ymm0")

    ymm_stream = []
    ye = lambda s: ymm_stream.append(f"    {s}")
    for i in range(12):
        ye(f"vmovdqa ymm{i}, ymmword ptr [rsp + {F_KIV + 32 * i}]")
    ye(f"vmovdqa ymm12, ymmword ptr [rsp + {F_KIV + 32 * 12}]")
    ye(f"vmovdqa ymmword ptr [rsp + {F_TD + 64}], ymm12")
    ye(f"vmovdqa ymm12, ymmword ptr [rsp + {F_KIV + 32 * 13}]")
    ye(f"vmovdqa ymmword ptr [rsp + {F_TD + 96}], ymm12")
    for r in range(7):
        sched = SCHEDULE[r]
        for quads, base in ((COLS, 0), (DIAGS, 8)):
            for (ai, bi, ci, di), k in zip(quads, range(0, 8, 2)):
                a, b, c = f"ymm{ai}", f"ymm{bi}", f"ymm{ci}"
                doff = F_TD + 32 * (di - 12)
                mx, my = sched[base + k], sched[base + k + 1]
                ye(f"vmovdqa ymm12, ymmword ptr [rsp + {doff}]")
                if mx < nwords:
                    ye(f"vpaddd {a}, {a}, ymmword ptr [rsp + {F_M + 32 * mx}]")
                ye(f"vpaddd {a}, {a}, {b}")
                ye(f"vpxor ymm12, ymm12, {a}")
                ye("vpshufb ymm12, ymm12, ymm13")
                ye(f"vpaddd {c}, {c}, ymm12")
                ye(f"vpxor {b}, {b}, {c}")
                ye(f"vpsrld ymm15, {b}, 12")
                ye(f"vpslld {b}, {b}, 20")
                ye(f"vpor {b}, {b}, ymm15")
                if my < nwords:
                    ye(f"vpaddd {a}, {a}, ymmword ptr [rsp + {F_M + 32 * my}]")
                ye(f"vpaddd {a}, {a}, {b}")
                ye(f"vpxor ymm12, ymm12, {a}")
                ye("vpshufb ymm12, ymm12, ymm14")
                ye(f"vpaddd {c}, {c}, ymm12")
                ye(f"vmovdqa ymmword ptr [rsp + {doff}], ymm12")
                ye(f"vpxor {b}, {b}, {c}")
                ye(f"vpsrld ymm15, {b}, 7")
                ye(f"vpslld {b}, {b}, 25")
                ye(f"vpor {b}, {b}, ymm15")

    S = ["eax", "ebx", "ecx", "edx", "esi", "edi", "r8d", "r9d", "r10d", "r11d", "r12d", "r13d"]
    DT = "r14d"
    sc_stream = []
    se = lambda s: sc_stream.append(f"    {s}")
    for i in range(12):
        se(f"mov {S[i]}, dword ptr [rsp + {F_KIV + 32 * i}]")
    se(f"mov {DT}, dword ptr [rsp + {F_KIV + 32 * 12}]")
    se(f"mov dword ptr [rsp + {F_SCD + 8}], {DT}")
    se(f"mov {DT}, dword ptr [rsp + {F_KIV + 32 * 13}]")
    se(f"mov dword ptr [rsp + {F_SCD + 12}], {DT}")
    for r in range(7):
        sched = SCHEDULE[r]
        for quads, base in ((COLS, 0), (DIAGS, 8)):
            for (ai, bi, ci, di), k in zip(quads, range(0, 8, 2)):
                a, b, c = S[ai], S[bi], S[ci]
                doff = F_SCD + 4 * (di - 12)
                mx, my = sched[base + k], sched[base + k + 1]
                se(f"mov {DT}, dword ptr [rsp + {doff}]")
                if mx < nwords:
                    se(f"add {a}, dword ptr [rsp + {F_SCM + 4 * mx}]")
                se(f"add {a}, {b}")
                se(f"xor {DT}, {a}")
                se(f"ror {DT}, 16")
                se(f"add {c}, {DT}")
                se(f"xor {b}, {c}")
                se(f"ror {b}, 12")
                if my < nwords:
                    se(f"add {a}, dword ptr [rsp + {F_SCM + 4 * my}]")
                se(f"add {a}, {b}")
                se(f"xor {DT}, {a}")
                se(f"ror {DT}, 8")
                se(f"add {c}, {DT}")
                se(f"mov dword ptr [rsp + {doff}], {DT}")
                se(f"xor {b}, {c}")
                se(f"ror {b}, 7")
    for i in range(4):
        se(f"xor {S[i]}, {S[8 + i]}")
        se(f"mov dword ptr [rsp + {F_SC + 4 * i}], {S[i]}")
    for i in range(4):
        se(f"xor {S[4 + i]}, dword ptr [rsp + {F_SCD + 4 * i}]")
        se(f"mov dword ptr [rsp + {F_SC + 16 + 4 * i}], {S[4 + i]}")

    L.append(".p2align 5")
    L.append(f"{g_lbl}:")
    e(f"mov rdi, qword ptr [rsp + {F_META + 0}]")
    if nbytes == 16:
        for p_idx in range(4):
            e(f"vmovdqu ymm{p_idx}, ymmword ptr [rdi + {32 * p_idx}]")
        e("vmovdqu xmm8, xmmword ptr [rdi + 128]")
        e(f"vmovdqa xmmword ptr [rsp + {F_SCM}], xmm8")
        e("add rdi, 144")
        L.extend(transpose4x4("ymm0", "ymm1", "ymm2", "ymm3", "ymm8", "ymm9", "ymm10", "ymm11"))
        for i in range(4):
            e(f"vmovdqa ymmword ptr [rsp + {F_M + 32 * i}], ymm{i}")
    elif nbytes == 32:
        for p_idx in range(4):
            e(f"vmovdqu ymm8, ymmword ptr [rdi + {64 * p_idx}]")
            e(f"vmovdqu ymm9, ymmword ptr [rdi + {64 * p_idx + 32}]")
            e(f"vperm2i128 ymm{p_idx}, ymm8, ymm9, 0x20")
            e(f"vperm2i128 ymm{4 + p_idx}, ymm8, ymm9, 0x31")
        e("vmovdqu ymm8, ymmword ptr [rdi + 256]")
        e(f"vmovdqa ymmword ptr [rsp + {F_SCM}], ymm8")
        e("add rdi, 288")
        L.extend(transpose4x4("ymm0", "ymm1", "ymm2", "ymm3", "ymm8", "ymm9", "ymm10", "ymm11"))
        L.extend(transpose4x4("ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11"))
        for i in range(8):
            e(f"vmovdqa ymmword ptr [rsp + {F_M + 32 * i}], ymm{i}")
    elif nbytes == 64:
        for q in range(4):
            for p_idx in range(4):
                base = 128 * p_idx + 16 * q
                e(f"vmovdqu xmm{p_idx}, xmmword ptr [rdi + {base}]")
                e(f"vinserti128 ymm{p_idx}, ymm{p_idx}, xmmword ptr [rdi + {base + 64}], 1")
            L.extend(transpose4x4("ymm0", "ymm1", "ymm2", "ymm3", "ymm8", "ymm9", "ymm10", "ymm11"))
            for i in range(4):
                e(f"vmovdqa ymmword ptr [rsp + {F_M + 32 * (4 * q + i)}], ymm{i}")
        e("vmovdqu ymm8, ymmword ptr [rdi + 512]")
        e("vmovdqu ymm9, ymmword ptr [rdi + 544]")
        e(f"vmovdqa ymmword ptr [rsp + {F_SCM}], ymm8")
        e(f"vmovdqa ymmword ptr [rsp + {F_SCM + 32}], ymm9")
        e("add rdi, 576")
    else:
        raise ValueError(nbytes)
    e(f"mov qword ptr [rsp + {F_META + 0}], rdi")

    # Load 8 AVX2 u64 counters into [F_TD + 0/32] + lane 8's u64 counter into [F_SCD + 0/4].
    e(f"mov r9, qword ptr [rsp + {F_META + 24}]")
    e("vmovdqu ymm0, ymmword ptr [r9]")
    e("vmovdqu ymm1, ymmword ptr [r9 + 32]")
    e("mov rax, qword ptr [r9 + 64]")
    e(f"mov qword ptr [rsp + {F_SCD}], rax")
    e("add r9, 72")
    e(f"mov qword ptr [rsp + {F_META + 24}], r9")
    e("vshufps ymm2, ymm0, ymm1, 0x88")
    e("vshufps ymm3, ymm0, ymm1, 0xdd")
    e("vperm2i128 ymm0, ymm2, ymm3, 0x20")
    e("vperm2i128 ymm1, ymm2, ymm3, 0x31")
    e("vpunpckldq ymm2, ymm0, ymm1")
    e("vpunpckhdq ymm3, ymm0, ymm1")
    e("vpunpcklqdq ymm0, ymm2, ymm3")
    e("vpunpckhqdq ymm1, ymm2, ymm3")
    e("vperm2i128 ymm2, ymm0, ymm1, 0x20")
    e("vperm2i128 ymm3, ymm0, ymm1, 0x31")
    e(f"vmovdqa ymmword ptr [rsp + {F_TD}], ymm2")
    e(f"vmovdqa ymmword ptr [rsp + {F_TD + 32}], ymm3")

    L.extend(_interleave(ymm_stream, sc_stream))

    t16_lbl = f".L_{name}_t16"
    nxt_lbl = f".L_{name}_next"
    e(f"mov r8, qword ptr [rsp + {F_META + 16}]")
    for i in range(4):
        e(f"vpxor ymm{i}, ymm{i}, ymm{8 + i}")
    e(f"mov eax, dword ptr [rsp + {F_META + 32}]")
    e("test eax, 256")
    e(f"jnz {t16_lbl}")

    for i in range(4):
        e(f"vpxor ymm{4 + i}, ymm{4 + i}, ymmword ptr [rsp + {F_TD + 32 * i}]")
    L.extend(transpose4x4("ymm0", "ymm1", "ymm2", "ymm3", "ymm8", "ymm9", "ymm10", "ymm11"))
    L.extend(transpose4x4("ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11"))
    for p_idx in range(4):
        e(f"vperm2i128 ymm8, ymm{p_idx}, ymm{4 + p_idx}, 0x20")
        e(f"vperm2i128 ymm9, ymm{p_idx}, ymm{4 + p_idx}, 0x31")
        e(f"vmovdqu ymmword ptr [r8 + {64 * p_idx}], ymm8")
        e(f"vmovdqu ymmword ptr [r8 + {64 * p_idx + 32}], ymm9")
    e(f"vmovdqa ymm0, ymmword ptr [rsp + {F_SC}]")
    e("vmovdqu ymmword ptr [r8 + 256], ymm0")
    e("add r8, 288")
    e(f"jmp {nxt_lbl}")

    L.append(f"{t16_lbl}:")
    L.extend(transpose4x4("ymm0", "ymm1", "ymm2", "ymm3", "ymm8", "ymm9", "ymm10", "ymm11"))
    for p_idx in range(4):
        e(f"vmovdqu ymmword ptr [r8 + {32 * p_idx}], ymm{p_idx}")
    e(f"vmovdqa xmm0, xmmword ptr [rsp + {F_SC}]")
    e("vmovdqu xmmword ptr [r8 + 128], xmm0")
    e("add r8, 144")

    L.append(f"{nxt_lbl}:")
    e(f"mov qword ptr [rsp + {F_META + 16}], r8")
    e(f"mov rsi, qword ptr [rsp + {F_META + 8}]")
    e("dec rsi")
    e(f"mov qword ptr [rsp + {F_META + 8}], rsi")
    e(f"jnz {g_lbl}")

    e("vzeroupper")
    e("mov rsp, rbp")
    L.append(".cfi_def_cfa_register rsp")
    for idx, reg in enumerate(("r15", "r14", "r13", "r12", "rbx")):
        e(f"pop {reg}")
        L.append(f".cfi_def_cfa_offset {48 - 8 * idx}")
        L.append(f".cfi_restore {reg}")
    e("pop rbp")
    L.append(".cfi_def_cfa_offset 8")
    L.append(".cfi_restore rbp")
    e("ret")
    L.append(f"{done_lbl}:")
    e("ret")
    L.append(".cfi_endproc")
    L.append(f".size {name}, .-{name}")
    return "\n".join(L)


def emit_avx2_tweak_seq32_p9(name):
    """9-lane (8 AVX2 + 1 GPR scalar) hybrid sequential-counter 32-byte message kernel:
    fn(inputs: *const u8, start_ctr: u64, groups: u64, key: *const u32, flags: u32, out: *mut u8)
       rdi                rsi             rdx          rcx              r8d         r9"""
    lane_perm = [0, 2, 4, 6, 1, 3, 5, 7]
    F_M = 0       # 8 x 32 = 256 B
    F_TD = 256    # 4 x 32 = 128 B
    F_TLO = 384   # 32 B
    F_STEP = 416  # 32 B (9)
    F_KIV = 448   # 15 x 32 = 480 B
    F_SCM = 928   # 32 B: scalar 32 B input
    F_SC = 960    # 32 B: scalar 32 B output
    F_SCD = 992   # 16 B: scalar d0..d3
    F_META = 1008 # +0=in, +8=groups, +16=out, +24=flags, +28=sc_lo
    FRAME = 1056

    L = [
        ".p2align 5",
        f".global {name}",
        f".hidden {name}",
        f".type {name}, @function",
        f"{name}:",
        ".cfi_startproc",
    ]
    e = lambda s: L.append(f"    {s}")
    done_lbl = f".L_{name}_done"
    g_lbl = f".L_{name}_grp"

    e("endbr64")
    e("test rdx, rdx")
    e(f"jz {done_lbl}")

    e("push rbp")
    L.append(".cfi_def_cfa_offset 16")
    L.append(".cfi_offset rbp, -16")
    for idx, reg in enumerate(("rbx", "r12", "r13", "r14", "r15"), start=1):
        e(f"push {reg}")
        L.append(f".cfi_def_cfa_offset {16 + 8 * idx}")
        L.append(f".cfi_offset {reg}, {-16 - 8 * idx}")
    e("mov rbp, rsp")
    L.append(".cfi_def_cfa_register rbp")
    e("and rsp, -32")
    e(f"sub rsp, {FRAME}")

    e(f"mov qword ptr [rsp + {F_META + 0}], rdi")
    e(f"mov qword ptr [rsp + {F_META + 8}], rdx")
    e(f"mov qword ptr [rsp + {F_META + 16}], r9")
    e(f"mov dword ptr [rsp + {F_META + 24}], r8d")
    e("mov eax, esi")
    e("add eax, 8")
    e(f"mov dword ptr [rsp + {F_META + 28}], eax")

    e(f"mov rax, {ROT16_LO}")
    e(f"mov qword ptr [rsp + {F_TD}], rax")
    e(f"mov rax, {ROT16_HI}")
    e(f"mov qword ptr [rsp + {F_TD + 8}], rax")
    e(f"vbroadcasti128 ymm13, xmmword ptr [rsp + {F_TD}]")
    e(f"mov rax, {ROT8_LO}")
    e(f"mov qword ptr [rsp + {F_TD}], rax")
    e(f"mov rax, {ROT8_HI}")
    e(f"mov qword ptr [rsp + {F_TD + 8}], rax")
    e(f"vbroadcasti128 ymm14, xmmword ptr [rsp + {F_TD}]")

    for i in range(8):
        e(f"vpbroadcastd ymm0, dword ptr [rcx + {4 * i}]")
        e(f"vmovdqa ymmword ptr [rsp + {F_KIV + 32 * i}], ymm0")
    for i in range(4):
        e(f"mov eax, {IV[i]}")
        e("vmovd xmm0, eax")
        e("vpbroadcastd ymm0, xmm0")
        e(f"vmovdqa ymmword ptr [rsp + {F_KIV + 32 * (8 + i)}], ymm0")
    e("mov rax, rsi")
    e("shr rax, 32")
    e("vmovd xmm0, eax")
    e("vpbroadcastd ymm0, xmm0")
    e(f"vmovdqa ymmword ptr [rsp + {F_KIV + 32 * 12}], ymm0")
    e("mov eax, 32")
    e("vmovd xmm0, eax")
    e("vpbroadcastd ymm0, xmm0")
    e(f"vmovdqa ymmword ptr [rsp + {F_KIV + 32 * 13}], ymm0")
    e("mov eax, r8d")
    e("and eax, 255")
    e("vmovd xmm0, eax")
    e("vpbroadcastd ymm0, xmm0")
    e(f"vmovdqa ymmword ptr [rsp + {F_KIV + 32 * 14}], ymm0")

    for i, off_val in enumerate(lane_perm):
        e(f"mov dword ptr [rsp + {F_TLO + 4 * i}], {off_val}")
    e("vmovd xmm0, esi")
    e("vpbroadcastd ymm0, xmm0")
    e(f"vpaddd ymm0, ymm0, ymmword ptr [rsp + {F_TLO}]")
    e(f"vmovdqa ymmword ptr [rsp + {F_TLO}], ymm0")
    e("mov eax, 9")
    e("vmovd xmm0, eax")
    e("vpbroadcastd ymm0, xmm0")
    e(f"vmovdqa ymmword ptr [rsp + {F_STEP}], ymm0")

    ymm_stream = []
    ye = lambda s: ymm_stream.append(f"    {s}")
    for i in range(12):
        ye(f"vmovdqa ymm{i}, ymmword ptr [rsp + {F_KIV + 32 * i}]")
    ye(f"vmovdqa ymm12, ymmword ptr [rsp + {F_TLO}]")
    ye(f"vmovdqa ymmword ptr [rsp + {F_TD}], ymm12")
    for idx in range(3):
        ye(f"vmovdqa ymm12, ymmword ptr [rsp + {F_KIV + 32 * (12 + idx)}]")
        ye(f"vmovdqa ymmword ptr [rsp + {F_TD + 32 * (1 + idx)}], ymm12")
    for r in range(7):
        sched = SCHEDULE[r]
        for quads, base in ((COLS, 0), (DIAGS, 8)):
            for (ai, bi, ci, di), k in zip(quads, range(0, 8, 2)):
                a, b, c = f"ymm{ai}", f"ymm{bi}", f"ymm{ci}"
                doff = F_TD + 32 * (di - 12)
                mx, my = sched[base + k], sched[base + k + 1]
                ye(f"vmovdqa ymm12, ymmword ptr [rsp + {doff}]")
                if mx < 8:
                    ye(f"vpaddd {a}, {a}, ymmword ptr [rsp + {F_M + 32 * mx}]")
                ye(f"vpaddd {a}, {a}, {b}")
                ye(f"vpxor ymm12, ymm12, {a}")
                ye("vpshufb ymm12, ymm12, ymm13")
                ye(f"vpaddd {c}, {c}, ymm12")
                ye(f"vpxor {b}, {b}, {c}")
                ye(f"vpsrld ymm15, {b}, 12")
                ye(f"vpslld {b}, {b}, 20")
                ye(f"vpor {b}, {b}, ymm15")
                if my < 8:
                    ye(f"vpaddd {a}, {a}, ymmword ptr [rsp + {F_M + 32 * my}]")
                ye(f"vpaddd {a}, {a}, {b}")
                ye(f"vpxor ymm12, ymm12, {a}")
                ye("vpshufb ymm12, ymm12, ymm14")
                ye(f"vpaddd {c}, {c}, ymm12")
                ye(f"vmovdqa ymmword ptr [rsp + {doff}], ymm12")
                ye(f"vpxor {b}, {b}, {c}")
                ye(f"vpsrld ymm15, {b}, 7")
                ye(f"vpslld {b}, {b}, 25")
                ye(f"vpor {b}, {b}, ymm15")

    S = ["eax", "ebx", "ecx", "edx", "esi", "edi", "r8d", "r9d", "r10d", "r11d", "r12d", "r13d"]
    DT = "r14d"
    sc_stream = []
    se = lambda s: sc_stream.append(f"    {s}")
    for i in range(12):
        se(f"mov {S[i]}, dword ptr [rsp + {F_KIV + 32 * i}]")
    se(f"mov {DT}, dword ptr [rsp + {F_META + 28}]")
    se(f"mov dword ptr [rsp + {F_SCD + 0}], {DT}")
    for idx in range(3):
        se(f"mov {DT}, dword ptr [rsp + {F_KIV + 32 * (12 + idx)}]")
        se(f"mov dword ptr [rsp + {F_SCD + 4 * (1 + idx)}], {DT}")
    for r in range(7):
        sched = SCHEDULE[r]
        for quads, base in ((COLS, 0), (DIAGS, 8)):
            for (ai, bi, ci, di), k in zip(quads, range(0, 8, 2)):
                a, b, c = S[ai], S[bi], S[ci]
                doff = F_SCD + 4 * (di - 12)
                mx, my = sched[base + k], sched[base + k + 1]
                se(f"mov {DT}, dword ptr [rsp + {doff}]")
                if mx < 8:
                    se(f"add {a}, dword ptr [rsp + {F_SCM + 4 * mx}]")
                se(f"add {a}, {b}")
                se(f"xor {DT}, {a}")
                se(f"ror {DT}, 16")
                se(f"add {c}, {DT}")
                se(f"xor {b}, {c}")
                se(f"ror {b}, 12")
                if my < 8:
                    se(f"add {a}, dword ptr [rsp + {F_SCM + 4 * my}]")
                se(f"add {a}, {b}")
                se(f"xor {DT}, {a}")
                se(f"ror {DT}, 8")
                se(f"add {c}, {DT}")
                se(f"mov dword ptr [rsp + {doff}], {DT}")
                se(f"xor {b}, {c}")
                se(f"ror {b}, 7")
    for i in range(4):
        se(f"xor {S[i]}, {S[8 + i]}")
        se(f"mov dword ptr [rsp + {F_SC + 4 * i}], {S[i]}")
    for i in range(4):
        se(f"xor {S[4 + i]}, dword ptr [rsp + {F_SCD + 4 * i}]")
        se(f"mov dword ptr [rsp + {F_SC + 16 + 4 * i}], {S[4 + i]}")

    L.append(".p2align 5")
    L.append(f"{g_lbl}:")
    e(f"mov rdi, qword ptr [rsp + {F_META + 0}]")
    for p in range(4):
        e(f"vmovdqu ymm8, ymmword ptr [rdi + {64 * p}]")
        e(f"vmovdqu ymm9, ymmword ptr [rdi + {64 * p + 32}]")
        e(f"vperm2i128 ymm{p}, ymm8, ymm9, 0x20")
        e(f"vperm2i128 ymm{4 + p}, ymm8, ymm9, 0x31")
    e("vmovdqu ymm8, ymmword ptr [rdi + 256]")
    e(f"vmovdqa ymmword ptr [rsp + {F_SCM}], ymm8")
    e("add rdi, 288")
    e(f"mov qword ptr [rsp + {F_META + 0}], rdi")
    L.extend(transpose4x4("ymm0", "ymm1", "ymm2", "ymm3", "ymm8", "ymm9", "ymm10", "ymm11"))
    L.extend(transpose4x4("ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11"))
    for i in range(8):
        e(f"vmovdqa ymmword ptr [rsp + {F_M + 32 * i}], ymm{i}")

    L.extend(_interleave(ymm_stream, sc_stream))

    t16_lbl = f".L_{name}_t16"
    nxt_lbl = f".L_{name}_next"
    e(f"mov r8, qword ptr [rsp + {F_META + 16}]")
    for i in range(4):
        e(f"vpxor ymm{i}, ymm{i}, ymm{8 + i}")
    e(f"mov eax, dword ptr [rsp + {F_META + 24}]")
    e("test eax, 256")
    e(f"jnz {t16_lbl}")

    for i in range(4):
        e(f"vpxor ymm{4 + i}, ymm{4 + i}, ymmword ptr [rsp + {F_TD + 32 * i}]")
    L.extend(transpose4x4("ymm0", "ymm1", "ymm2", "ymm3", "ymm8", "ymm9", "ymm10", "ymm11"))
    L.extend(transpose4x4("ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11"))
    for p in range(4):
        e(f"vperm2i128 ymm8, ymm{p}, ymm{4 + p}, 0x20")
        e(f"vperm2i128 ymm9, ymm{p}, ymm{4 + p}, 0x31")
        e(f"vmovdqu ymmword ptr [r8 + {64 * p}], ymm8")
        e(f"vmovdqu ymmword ptr [r8 + {64 * p + 32}], ymm9")
    e(f"vmovdqa ymm0, ymmword ptr [rsp + {F_SC}]")
    e("vmovdqu ymmword ptr [r8 + 256], ymm0")
    e("add r8, 288")
    e(f"jmp {nxt_lbl}")

    L.append(f"{t16_lbl}:")
    L.extend(transpose4x4("ymm0", "ymm1", "ymm2", "ymm3", "ymm8", "ymm9", "ymm10", "ymm11"))
    for p in range(4):
        e(f"vmovdqu ymmword ptr [r8 + {32 * p}], ymm{p}")
    e(f"vmovdqa xmm0, xmmword ptr [rsp + {F_SC}]")
    e("vmovdqu xmmword ptr [r8 + 128], xmm0")
    e("add r8, 144")

    L.append(f"{nxt_lbl}:")
    e(f"mov qword ptr [rsp + {F_META + 16}], r8")
    e(f"vmovdqa ymm0, ymmword ptr [rsp + {F_TLO}]")
    e(f"vpaddd ymm0, ymm0, ymmword ptr [rsp + {F_STEP}]")
    e(f"vmovdqa ymmword ptr [rsp + {F_TLO}], ymm0")
    e(f"mov eax, dword ptr [rsp + {F_META + 28}]")
    e("add eax, 9")
    e(f"mov dword ptr [rsp + {F_META + 28}], eax")
    e(f"mov rdx, qword ptr [rsp + {F_META + 8}]")
    e("dec rdx")
    e(f"mov qword ptr [rsp + {F_META + 8}], rdx")
    e(f"jnz {g_lbl}")

    e("vzeroupper")
    e("mov rsp, rbp")
    L.append(".cfi_def_cfa_register rsp")
    for idx, reg in enumerate(("r15", "r14", "r13", "r12", "rbx")):
        e(f"pop {reg}")
        L.append(f".cfi_def_cfa_offset {48 - 8 * idx}")
        L.append(f".cfi_restore {reg}")
    e("pop rbp")
    L.append(".cfi_def_cfa_offset 8")
    L.append(".cfi_restore rbp")
    e("ret")
    L.append(f"{done_lbl}:")
    e("ret")
    L.append(".cfi_endproc")
    L.append(f".size {name}, .-{name}")
    return "\n".join(L)


def emit_avx512_store_t16_half(L, base, tmp, out_off=0):
    e = lambda s: L.append(f"    {s}")
    L.extend(transpose4x4(f"zmm{base}", f"zmm{base + 1}", f"zmm{base + 2}", f"zmm{base + 3}",
                          f"zmm{tmp}", f"zmm{tmp + 1}", f"zmm{tmp + 2}", f"zmm{tmp + 3}"))
    for p in range(4):
        e(f"vmovdqu32 zmmword ptr [r8 + {out_off + 64 * p}], zmm{base + p}")


def emit_avx512_store_f32_half(L, base, tmp, out_off=0):
    e = lambda s: L.append(f"    {s}")
    L.extend(transpose4x4(f"zmm{base}", f"zmm{base + 1}", f"zmm{base + 2}", f"zmm{base + 3}",
                          f"zmm{tmp}", f"zmm{tmp + 1}", f"zmm{tmp + 2}", f"zmm{tmp + 3}"))
    L.extend(transpose4x4(f"zmm{base + 4}", f"zmm{base + 5}", f"zmm{base + 6}", f"zmm{base + 7}",
                          f"zmm{tmp + 4}", f"zmm{tmp + 5}", f"zmm{tmp + 6}", f"zmm{tmp + 7}"))
    for p in range(4):
        e(f"vshufi32x4 zmm{tmp}, zmm{base + p}, zmm{base + 4 + p}, 0x44")
        e(f"vshufi32x4 zmm{tmp}, zmm{tmp}, zmm{tmp}, 0xd8")
        e(f"vmovdqu32 zmmword ptr [r8 + {out_off + 128 * p}], zmm{tmp}")
        e(f"vshufi32x4 zmm{tmp + 1}, zmm{base + p}, zmm{base + 4 + p}, 0xee")
        e(f"vshufi32x4 zmm{tmp + 1}, zmm{tmp + 1}, zmm{tmp + 1}, 0xd8")
        e(f"vmovdqu32 zmmword ptr [r8 + {out_off + 128 * p + 64}], zmm{tmp + 1}")


def emit_avx512_tweak_chain16_strided(name, x32=False):
    """Strided 16-lane or 32-lane double-pumped AVX-512 fused multi-step 16 B counter-tweak chain
    kernel (trunc16): initial counters are `start_ctr + lane * stride` (constant `t_hi`, zero counter
    array loads, zero 64-bit carry!).
    ABI: fn(inputs: *const u8, groups: u64, key: *const u32, flags_steps_stride: u64, out: *mut u8, start_ctr: u64)
            rdi                rsi          rdx              rcx                      r8            r9
    flags_steps_stride = flags_u8 | (steps_u24 << 8) | (stride_u32 << 32)."""
    W = 32 if x32 else 16
    lane_perm = [0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15]
    L = [
        ".p2align 6",
        f".global {name}",
        f".hidden {name}",
        f".type {name}, @function",
        f"{name}:",
        ".cfi_startproc",
    ]
    e = lambda s: L.append(f"    {s}")
    done_lbl = f".L_{name}_done"
    g_lbl = f".L_{name}_grp"
    s_lbl = f".L_{name}_step"

    e("endbr64")
    e("test rsi, rsi")
    e(f"jz {done_lbl}")
    e("mov eax, ecx")
    e("shr eax, 8")
    e("test eax, eax")
    e(f"jz {done_lbl}")

    F_MA = 0        # 4 x 64 = 256 B
    F_MB = 256      # 4 x 64 = 256 B (x32)
    F_TLO_A = 512   # 64 B (group base A)
    F_TLO_B = 576   # 64 B (group base B)
    F_CUR_A = 640   # 64 B (step cur A)
    F_CUR_B = 704   # 64 B (step cur B)
    F_GSTEP = 768   # 64 B (W * stride)
    F_ONE = 832     # 64 B (1)
    F_C23 = 896     # 8 x 64 = 512 B (hoisted R0 Col 2 & Col 3)
    F_K01 = 1408    # 7 x 64 = 448 B (k0, k1, k4, k5, iv0, iv1, t_hi)
    FRAME = 1856

    e("push rbp")
    L.append(".cfi_def_cfa_offset 16")
    L.append(".cfi_offset rbp, -16")
    e("push r12")
    L.append(".cfi_def_cfa_offset 24")
    L.append(".cfi_offset r12, -24")
    e("push r13")
    L.append(".cfi_def_cfa_offset 32")
    L.append(".cfi_offset r13, -32")
    e("mov rbp, rsp")
    L.append(".cfi_def_cfa_register rbp")
    e("mov r13d, eax")  # steps_u24
    e("and rsp, -64")
    e(f"sub rsp, {FRAME}")

    emit_hoist_r0_col_zmm(L, 2, "rdx", "mov r12d, 16", [F_C23 + 64 * i for i in range(4)], use_stack=True)
    emit_hoist_r0_col_zmm(L, 3, "rdx", "mov r12d, ecx\n    and r12d, 255", [F_C23 + 256 + 64 * i for i in range(4)], use_stack=True)
    for idx, ki in enumerate((0, 1, 4, 5)):
        e(f"vpbroadcastd zmm0, dword ptr [rdx + {4 * ki}]")
        e(f"vmovdqa32 zmmword ptr [rsp + {F_K01 + 64 * idx}], zmm0")
    for idx in (0, 1):
        e(f"mov eax, {IV[idx]}")
        e("vpbroadcastd zmm0, eax")
        e(f"vmovdqa32 zmmword ptr [rsp + {F_K01 + 256 + 64 * idx}], zmm0")
    e("mov rax, r9")
    e("shr rax, 32")
    e("vpbroadcastd zmm0, eax")
    e(f"vmovdqa32 zmmword ptr [rsp + {F_K01 + 384}], zmm0")  # constant t_hi

    # Build initial per-lane t_lo vectors in exact AVX-512 lane_perm order.
    e("mov r10d, r9d")      # running base_lo + lane * stride
    e("mov r11, rcx")
    e("shr r11, 32")        # stride_u32 in r11d
    for lane in range(W):
        dst_base = F_TLO_A if lane < 16 else F_TLO_B
        pos = lane_perm.index(lane % 16)
        e(f"mov dword ptr [rsp + {dst_base + 4 * pos}], r10d")
        if lane + 1 < W:
            e("add r10d, r11d")
    sh = 5 if x32 else 4
    e(f"shl r11d, {sh}")    # W * stride
    e("vpbroadcastd zmm0, r11d")
    e(f"vmovdqa32 zmmword ptr [rsp + {F_GSTEP}], zmm0")
    e("mov eax, 1")
    e("vpbroadcastd zmm0, eax")
    e(f"vmovdqa32 zmmword ptr [rsp + {F_ONE}], zmm0")

    L.append(".p2align 5")
    L.append(f"{g_lbl}:")
    emit_avx512_load(L, 16, in_off=0)
    for i in range(4):
        e(f"vmovdqa32 zmmword ptr [rsp + {F_MA + 64 * i}], zmm{16 + i}")
    if x32:
        emit_avx512_load(L, 16, in_off=256)
        for i in range(4):
            e(f"vmovdqa32 zmmword ptr [rsp + {F_MB + 64 * i}], zmm{16 + i}")
    e(f"vmovdqa32 zmm0, zmmword ptr [rsp + {F_TLO_A}]")
    e(f"vmovdqa32 zmmword ptr [rsp + {F_CUR_A}], zmm0")
    e(f"vpaddd zmm0, zmm0, zmmword ptr [rsp + {F_GSTEP}]")
    e(f"vmovdqa32 zmmword ptr [rsp + {F_TLO_A}], zmm0")
    if x32:
        e(f"vmovdqa32 zmm0, zmmword ptr [rsp + {F_TLO_B}]")
        e(f"vmovdqa32 zmmword ptr [rsp + {F_CUR_B}], zmm0")
        e(f"vpaddd zmm0, zmm0, zmmword ptr [rsp + {F_GSTEP}]")
        e(f"vmovdqa32 zmmword ptr [rsp + {F_TLO_B}], zmm0")

    e("mov r10d, r13d")
    L.append(".p2align 5")
    L.append(f"{s_lbl}:")
    for idx, zi in enumerate((0, 1, 4, 5)):
        e(f"vmovdqa32 zmm{zi}, zmmword ptr [rsp + {F_K01 + 64 * idx}]")
        if x32:
            e(f"vmovdqa32 zmm{16 + zi}, zmm{zi}")
    for idx, zi in enumerate((8, 9)):
        e(f"vmovdqa32 zmm{zi}, zmmword ptr [rsp + {F_K01 + 256 + 64 * idx}]")
        if x32:
            e(f"vmovdqa32 zmm{16 + zi}, zmm{zi}")
    e(f"vmovdqa32 zmm12, zmmword ptr [rsp + {F_CUR_A}]")
    e(f"vmovdqa32 zmm13, zmmword ptr [rsp + {F_K01 + 384}]")
    if x32:
        e(f"vmovdqa32 zmm28, zmmword ptr [rsp + {F_CUR_B}]")
        e("vmovdqa32 zmm29, zmm13")
    for idx, zi in enumerate((2, 6, 10, 14, 3, 7, 11, 15)):
        e(f"vmovdqa32 zmm{zi}, zmmword ptr [rsp + {F_C23 + 64 * idx}]")
        if x32:
            e(f"vmovdqa32 zmm{16 + zi}, zmm{zi}")

    for r in range(7):
        sched = SCHEDULE[r]
        for quads, base in ((COLS, 0), (DIAGS, 8)):
            active = quads[:2] if (r == 0 and base == 0) else quads
            if not x32:
                cols = [(f"zmm{ai}", f"zmm{bi}", f"zmm{ci}", f"zmm{di}", sched[base + k], sched[base + k + 1])
                        for (ai, bi, ci, di), k in zip(active, range(0, 2 * len(active), 2))]
                for a, _, _, _, mx, _ in cols:
                    if mx < 4:
                        e(f"vpaddd {a}, {a}, zmmword ptr [rsp + {F_MA + 64 * mx}]")
                for a, b, _, _, _, _ in cols:
                    e(f"vpaddd {a}, {a}, {b}")
                for a, _, _, d, _, _ in cols:
                    e(f"vpxord {d}, {d}, {a}")
                for _, _, _, d, _, _ in cols:
                    e(f"vprord {d}, {d}, 16")
                for _, _, c, d, _, _ in cols:
                    e(f"vpaddd {c}, {c}, {d}")
                for _, b, c, _, _, _ in cols:
                    e(f"vpxord {b}, {b}, {c}")
                for _, b, _, _, _, _ in cols:
                    e(f"vprord {b}, {b}, 12")
                for a, _, _, _, _, my in cols:
                    if my < 4:
                        e(f"vpaddd {a}, {a}, zmmword ptr [rsp + {F_MA + 64 * my}]")
                for a, b, _, _, _, _ in cols:
                    e(f"vpaddd {a}, {a}, {b}")
                for a, _, _, d, _, _ in cols:
                    e(f"vpxord {d}, {d}, {a}")
                for _, _, _, d, _, _ in cols:
                    e(f"vprord {d}, {d}, 8")
                for _, _, c, d, _, _ in cols:
                    e(f"vpaddd {c}, {c}, {d}")
                for _, b, c, _, _, _ in cols:
                    e(f"vpxord {b}, {b}, {c}")
                for _, b, _, _, _, _ in cols:
                    e(f"vprord {b}, {b}, 7")
            else:
                colsA = [(f"zmm{ai}", f"zmm{bi}", f"zmm{ci}", f"zmm{di}", sched[base + k], sched[base + k + 1])
                         for (ai, bi, ci, di), k in zip(active, range(0, 2 * len(active), 2))]
                colsB = [(f"zmm{16 + ai}", f"zmm{16 + bi}", f"zmm{16 + ci}", f"zmm{16 + di}", sched[base + k], sched[base + k + 1])
                         for (ai, bi, ci, di), k in zip(active, range(0, 2 * len(active), 2))]
                for (aA, _, _, _, mx, _), (aB, _, _, _, _, _) in zip(colsA, colsB):
                    if mx < 4:
                        e(f"vpaddd {aA}, {aA}, zmmword ptr [rsp + {F_MA + 64 * mx}]")
                        e(f"vpaddd {aB}, {aB}, zmmword ptr [rsp + {F_MB + 64 * mx}]")
                for (aA, bA, _, _, _, _), (aB, bB, _, _, _, _) in zip(colsA, colsB):
                    e(f"vpaddd {aA}, {aA}, {bA}")
                    e(f"vpaddd {aB}, {aB}, {bB}")
                for (aA, _, _, dA, _, _), (aB, _, _, dB, _, _) in zip(colsA, colsB):
                    e(f"vpxord {dA}, {dA}, {aA}")
                    e(f"vpxord {dB}, {dB}, {aB}")
                for (_, _, _, dA, _, _), (_, _, _, dB, _, _) in zip(colsA, colsB):
                    e(f"vprord {dA}, {dA}, 16")
                    e(f"vprord {dB}, {dB}, 16")
                for (_, _, cA, dA, _, _), (_, _, cB, dB, _, _) in zip(colsA, colsB):
                    e(f"vpaddd {cA}, {cA}, {dA}")
                    e(f"vpaddd {cB}, {cB}, {dB}")
                for (_, bA, cA, _, _, _), (_, bB, cB, _, _, _) in zip(colsA, colsB):
                    e(f"vpxord {bA}, {bA}, {cA}")
                    e(f"vpxord {bB}, {bB}, {cB}")
                for (_, bA, _, _, _, _), (_, bB, _, _, _, _) in zip(colsA, colsB):
                    e(f"vprord {bA}, {bA}, 12")
                    e(f"vprord {bB}, {bB}, 12")
                for (aA, _, _, _, _, my), (aB, _, _, _, _, _) in zip(colsA, colsB):
                    if my < 4:
                        e(f"vpaddd {aA}, {aA}, zmmword ptr [rsp + {F_MA + 64 * my}]")
                        e(f"vpaddd {aB}, {aB}, zmmword ptr [rsp + {F_MB + 64 * my}]")
                for (aA, bA, _, _, _, _), (aB, bB, _, _, _, _) in zip(colsA, colsB):
                    e(f"vpaddd {aA}, {aA}, {bA}")
                    e(f"vpaddd {aB}, {aB}, {bB}")
                for (aA, _, _, dA, _, _), (aB, _, _, dB, _, _) in zip(colsA, colsB):
                    e(f"vpxord {dA}, {dA}, {aA}")
                    e(f"vpxord {dB}, {dB}, {aB}")
                for (_, _, _, dA, _, _), (_, _, _, dB, _, _) in zip(colsA, colsB):
                    e(f"vprord {dA}, {dA}, 8")
                    e(f"vprord {dB}, {dB}, 8")
                for (_, _, cA, dA, _, _), (_, _, cB, dB, _, _) in zip(colsA, colsB):
                    e(f"vpaddd {cA}, {cA}, {dA}")
                    e(f"vpaddd {cB}, {cB}, {dB}")
                for (_, bA, cA, _, _, _), (_, bB, cB, _, _, _) in zip(colsA, colsB):
                    e(f"vpxord {bA}, {bA}, {cA}")
                    e(f"vpxord {bB}, {bB}, {cB}")
                for (_, bA, _, _, _, _), (_, bB, _, _, _, _) in zip(colsA, colsB):
                    e(f"vprord {bA}, {bA}, 7")
                    e(f"vprord {bB}, {bB}, 7")

    for i in range(4):
        e(f"vpxord zmm{i}, zmm{i}, zmm{8 + i}")
        if x32:
            e(f"vpxord zmm{16 + i}, zmm{16 + i}, zmm{24 + i}")
    e("dec r10d")
    e(f"jz .L_{name}_store")
    for i in range(4):
        e(f"vmovdqa32 zmmword ptr [rsp + {F_MA + 64 * i}], zmm{i}")
        if x32:
            e(f"vmovdqa32 zmmword ptr [rsp + {F_MB + 64 * i}], zmm{16 + i}")
    e(f"vmovdqa32 zmm0, zmmword ptr [rsp + {F_CUR_A}]")
    e(f"vpaddd zmm0, zmm0, zmmword ptr [rsp + {F_ONE}]")
    e(f"vmovdqa32 zmmword ptr [rsp + {F_CUR_A}], zmm0")
    if x32:
        e(f"vmovdqa32 zmm0, zmmword ptr [rsp + {F_CUR_B}]")
        e(f"vpaddd zmm0, zmm0, zmmword ptr [rsp + {F_ONE}]")
        e(f"vmovdqa32 zmmword ptr [rsp + {F_CUR_B}], zmm0")
    e(f"jmp {s_lbl}")

    L.append(f".L_{name}_store:")
    emit_avx512_store_t16_half(L, 0, 8, out_off=0)
    if x32:
        emit_avx512_store_t16_half(L, 16, 0, out_off=256)
    e(f"add rdi, {16 * W}")
    e(f"add r8, {16 * W}")
    e("dec rsi")
    e(f"jnz {g_lbl}")

    e("vzeroupper")
    e("mov rsp, rbp")
    L.append(".cfi_def_cfa_register rsp")
    e("pop r13")
    L.append(".cfi_def_cfa_offset 24")
    L.append(".cfi_restore r13")
    e("pop r12")
    L.append(".cfi_def_cfa_offset 16")
    L.append(".cfi_restore r12")
    e("pop rbp")
    L.append(".cfi_def_cfa_offset 8")
    L.append(".cfi_restore rbp")
    e("ret")
    L.append(f"{done_lbl}:")
    e("ret")
    L.append(".cfi_endproc")
    L.append(f".size {name}, .-{name}")
    return "\n".join(L)


def emit_avx2_tweak_chain16_strided(name):
    """8-lane AVX2 strided fused multi-step 16 B counter-tweak chain (trunc16):
    fn(inputs: *const u8, groups: u64, key: *const u32, flags_steps_stride: u64, out: *mut u8, start_ctr: u64)
    flags_steps_stride = flags_u8 | (steps_u24 << 8) | (stride_u32 << 32)."""
    lane_perm = [0, 2, 4, 6, 1, 3, 5, 7]
    F_M = 0        # 4 x 32 = 128 B
    F_TD = 128     # 4 x 32 = 128 B
    F_TLO = 256    # 32 B (group base)
    F_CUR = 288    # 32 B (step cur)
    F_GSTEP = 320  # 32 B (8 * stride)
    F_ONE = 352    # 32 B (1)
    F_C23 = 384    # 8 x 32 = 256 B
    F_K01 = 640    # 7 x 32 = 224 B (k0, k1, k4, k5, iv0, iv1, t_hi)
    FRAME = 864
    L = [
        ".p2align 5",
        f".global {name}",
        f".hidden {name}",
        f".type {name}, @function",
        f"{name}:",
        ".cfi_startproc",
    ]
    e = lambda s: L.append(f"    {s}")
    done_lbl = f".L_{name}_done"
    g_lbl = f".L_{name}_grp"
    s_lbl = f".L_{name}_step"

    e("endbr64")
    e("test rsi, rsi")
    e(f"jz {done_lbl}")
    e("mov eax, ecx")
    e("shr eax, 8")
    e("test eax, eax")
    e(f"jz {done_lbl}")

    e("push rbp")
    L.append(".cfi_def_cfa_offset 16")
    L.append(".cfi_offset rbp, -16")
    e("push r12")
    L.append(".cfi_def_cfa_offset 24")
    L.append(".cfi_offset r12, -24")
    e("push r13")
    L.append(".cfi_def_cfa_offset 32")
    L.append(".cfi_offset r13, -32")
    e("mov rbp, rsp")
    L.append(".cfi_def_cfa_register rbp")
    e("mov r13d, eax")
    e("and rsp, -32")
    e(f"sub rsp, {FRAME}")

    e(f"mov rax, {ROT16_LO}")
    e(f"mov qword ptr [rsp + {F_TD}], rax")
    e(f"mov rax, {ROT16_HI}")
    e(f"mov qword ptr [rsp + {F_TD + 8}], rax")
    e(f"vbroadcasti128 ymm13, xmmword ptr [rsp + {F_TD}]")
    e(f"mov rax, {ROT8_LO}")
    e(f"mov qword ptr [rsp + {F_TD}], rax")
    e(f"mov rax, {ROT8_HI}")
    e(f"mov qword ptr [rsp + {F_TD + 8}], rax")
    e(f"vbroadcasti128 ymm14, xmmword ptr [rsp + {F_TD}]")
    emit_hoist_r0_col_ymm(L, 2, "rdx", "mov r12d, 16", [F_C23 + 32 * i for i in range(4)])
    emit_hoist_r0_col_ymm(L, 3, "rdx", "mov r12d, ecx\n    and r12d, 255", [F_C23 + 128 + 32 * i for i in range(4)])
    for idx, ki in enumerate((0, 1, 4, 5)):
        e(f"vpbroadcastd ymm0, dword ptr [rdx + {4 * ki}]")
        e(f"vmovdqa ymmword ptr [rsp + {F_K01 + 32 * idx}], ymm0")
    for idx in (0, 1):
        e(f"mov eax, {IV[idx]}")
        e("vmovd xmm0, eax")
        e("vpbroadcastd ymm0, xmm0")
        e(f"vmovdqa ymmword ptr [rsp + {F_K01 + 128 + 32 * idx}], ymm0")
    e("mov rax, r9")
    e("shr rax, 32")
    e("vmovd xmm0, eax")
    e("vpbroadcastd ymm0, xmm0")
    e(f"vmovdqa ymmword ptr [rsp + {F_K01 + 192}], ymm0")  # constant t_hi

    e("mov r10d, r9d")
    e("mov r11, rcx")
    e("shr r11, 32")
    for lane in range(8):
        pos = lane_perm.index(lane)
        e(f"mov dword ptr [rsp + {F_TLO + 4 * pos}], r10d")
        if lane + 1 < 8:
            e("add r10d, r11d")
    e("shl r11d, 3")  # 8 * stride
    e("vmovd xmm0, r11d")
    e("vpbroadcastd ymm0, xmm0")
    e(f"vmovdqa ymmword ptr [rsp + {F_GSTEP}], ymm0")
    e("mov eax, 1")
    e("vmovd xmm0, eax")
    e("vpbroadcastd ymm0, xmm0")
    e(f"vmovdqa ymmword ptr [rsp + {F_ONE}], ymm0")

    L.append(".p2align 5")
    L.append(f"{g_lbl}:")
    e("vmovdqu ymm0, ymmword ptr [rdi]")
    e("vmovdqu ymm1, ymmword ptr [rdi + 32]")
    e("vmovdqu ymm2, ymmword ptr [rdi + 64]")
    e("vmovdqu ymm3, ymmword ptr [rdi + 96]")
    L.extend(transpose4x4("ymm0", "ymm1", "ymm2", "ymm3", "ymm8", "ymm9", "ymm10", "ymm11"))
    for i in range(4):
        e(f"vmovdqa ymmword ptr [rsp + {F_M + 32 * i}], ymm{i}")
    e(f"vmovdqa ymm0, ymmword ptr [rsp + {F_TLO}]")
    e(f"vmovdqa ymmword ptr [rsp + {F_CUR}], ymm0")
    e(f"vpaddd ymm0, ymm0, ymmword ptr [rsp + {F_GSTEP}]")
    e(f"vmovdqa ymmword ptr [rsp + {F_TLO}], ymm0")

    e("mov r10d, r13d")
    L.append(".p2align 5")
    L.append(f"{s_lbl}:")
    for idx, yi in enumerate((0, 1, 4, 5)):
        e(f"vmovdqa ymm{yi}, ymmword ptr [rsp + {F_K01 + 32 * idx}]")
    e(f"vmovdqa ymm8, ymmword ptr [rsp + {F_K01 + 128}]")
    e(f"vmovdqa ymm9, ymmword ptr [rsp + {F_K01 + 160}]")
    e(f"vmovdqa ymm12, ymmword ptr [rsp + {F_CUR}]")
    e(f"vmovdqa ymmword ptr [rsp + {F_TD}], ymm12")
    e(f"vmovdqa ymm12, ymmword ptr [rsp + {F_K01 + 192}]")
    e(f"vmovdqa ymmword ptr [rsp + {F_TD + 32}], ymm12")
    for ci, (r0, r1, r2, d_idx) in enumerate(((2, 6, 10, 2), (3, 7, 11, 3))):
        base_c = F_C23 + 128 * ci
        e(f"vmovdqa ymm{r0}, ymmword ptr [rsp + {base_c}]")
        e(f"vmovdqa ymm{r1}, ymmword ptr [rsp + {base_c + 32}]")
        e(f"vmovdqa ymm{r2}, ymmword ptr [rsp + {base_c + 64}]")
        e(f"vmovdqa ymm12, ymmword ptr [rsp + {base_c + 96}]")
        e(f"vmovdqa ymmword ptr [rsp + {F_TD + 32 * d_idx}], ymm12")

    for r in range(7):
        sched = SCHEDULE[r]
        for quads, base in ((COLS, 0), (DIAGS, 8)):
            active = quads[:2] if (r == 0 and base == 0) else quads
            for (ai, bi, ci, di), k in zip(active, range(0, 2 * len(active), 2)):
                a, b, c = f"ymm{ai}", f"ymm{bi}", f"ymm{ci}"
                doff = F_TD + 32 * (di - 12)
                mx, my = sched[base + k], sched[base + k + 1]
                e(f"vmovdqa ymm12, ymmword ptr [rsp + {doff}]")
                if mx < 4:
                    e(f"vpaddd {a}, {a}, ymmword ptr [rsp + {F_M + 32 * mx}]")
                e(f"vpaddd {a}, {a}, {b}")
                e(f"vpxor ymm12, ymm12, {a}")
                e("vpshufb ymm12, ymm12, ymm13")
                e(f"vpaddd {c}, {c}, ymm12")
                e(f"vpxor {b}, {b}, {c}")
                e(f"vpsrld ymm15, {b}, 12")
                e(f"vpslld {b}, {b}, 20")
                e(f"vpor {b}, {b}, ymm15")
                if my < 4:
                    e(f"vpaddd {a}, {a}, ymmword ptr [rsp + {F_M + 32 * my}]")
                e(f"vpaddd {a}, {a}, {b}")
                e(f"vpxor ymm12, ymm12, {a}")
                e("vpshufb ymm12, ymm12, ymm14")
                e(f"vpaddd {c}, {c}, ymm12")
                e(f"vmovdqa ymmword ptr [rsp + {doff}], ymm12")
                e(f"vpxor {b}, {b}, {c}")
                e(f"vpsrld ymm15, {b}, 7")
                e(f"vpslld {b}, {b}, 25")
                e(f"vpor {b}, {b}, ymm15")

    for i in range(4):
        e(f"vpxor ymm{i}, ymm{i}, ymm{8 + i}")
    e("dec r10d")
    e(f"jz .L_{name}_store")
    for i in range(4):
        e(f"vmovdqa ymmword ptr [rsp + {F_M + 32 * i}], ymm{i}")
    e(f"vmovdqa ymm0, ymmword ptr [rsp + {F_CUR}]")
    e(f"vpaddd ymm0, ymm0, ymmword ptr [rsp + {F_ONE}]")
    e(f"vmovdqa ymmword ptr [rsp + {F_CUR}], ymm0")
    e(f"jmp {s_lbl}")

    L.append(f".L_{name}_store:")
    L.extend(transpose4x4("ymm0", "ymm1", "ymm2", "ymm3", "ymm8", "ymm9", "ymm10", "ymm11"))
    e("vmovdqu ymmword ptr [r8], ymm0")
    e("vmovdqu ymmword ptr [r8 + 32], ymm1")
    e("vmovdqu ymmword ptr [r8 + 64], ymm2")
    e("vmovdqu ymmword ptr [r8 + 96], ymm3")
    e("add rdi, 128")
    e("add r8, 128")
    e("dec rsi")
    e(f"jnz {g_lbl}")

    e("vzeroupper")
    e("mov rsp, rbp")
    L.append(".cfi_def_cfa_register rsp")
    e("pop r13")
    L.append(".cfi_def_cfa_offset 24")
    L.append(".cfi_restore r13")
    e("pop r12")
    L.append(".cfi_def_cfa_offset 16")
    L.append(".cfi_restore r12")
    e("pop rbp")
    L.append(".cfi_def_cfa_offset 8")
    L.append(".cfi_restore rbp")
    e("ret")
    L.append(f"{done_lbl}:")
    e("ret")
    L.append(".cfi_endproc")
    L.append(f".size {name}, .-{name}")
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


def scalar_tweak_chain16_step_insns(sc_off, scd_off, f_k01, f_c23, vec_stride):
    """One 7-round scalar GPR step for a 16 B counter-tweak chain with Round-0 Cols 2 & 3
    hoisted (reads element 0 of the existing broadcast vectors at f_k01 / f_c23).
    Uses GPRs eax..r14d only; leaves rsp, rbp, r15, and all XMM/YMM/ZMM untouched."""
    S = ["eax", "ebx", "ecx", "edx", "esi", "edi", "r8d", "r9d", "r10d", "r11d", "r12d", "r13d"]
    DT = "r14d"
    L = []
    e = lambda s: L.append(f"    {s}")

    # Load Col 0 & Col 1 initial (k0, k1, k4, k5, iv0, iv1) and t_lo, t_hi.
    for idx, si in enumerate((0, 1, 4, 5)):
        e(f"mov {S[si]}, dword ptr [rsp + {f_k01 + vec_stride * idx}]")
    e(f"mov {S[8]}, dword ptr [rsp + {f_k01 + vec_stride * 4}]")
    e(f"mov {S[9]}, dword ptr [rsp + {f_k01 + vec_stride * 5}]")
    e(f"mov {DT}, dword ptr [rsp + {sc_off + 16}]")
    e(f"mov dword ptr [rsp + {scd_off + 0}], {DT}")
    e(f"mov {DT}, dword ptr [rsp + {f_k01 + vec_stride * 6}]")
    e(f"mov dword ptr [rsp + {scd_off + 4}], {DT}")
    # Load hoisted Round-0 Col 2 (s2, s6, s10, s14) and Col 3 (s3, s7, s11, s15).
    for ci, (r0, r1, r2, d_idx) in enumerate(((2, 6, 10, 2), (3, 7, 11, 3))):
        bc = f_c23 + 4 * vec_stride * ci
        e(f"mov {S[r0]}, dword ptr [rsp + {bc}]")
        e(f"mov {S[r1]}, dword ptr [rsp + {bc + vec_stride}]")
        e(f"mov {S[r2]}, dword ptr [rsp + {bc + 2 * vec_stride}]")
        e(f"mov {DT}, dword ptr [rsp + {bc + 3 * vec_stride}]")
        e(f"mov dword ptr [rsp + {scd_off + 4 * d_idx}], {DT}")

    for r in range(7):
        sched = SCHEDULE[r]
        for quads, base in ((COLS, 0), (DIAGS, 8)):
            active = quads[:2] if (r == 0 and base == 0) else quads
            for (ai, bi, ci, di), k in zip(active, range(0, 2 * len(active), 2)):
                a, b, c = S[ai], S[bi], S[ci]
                doff = scd_off + 4 * (di - 12)
                mx, my = sched[base + k], sched[base + k + 1]
                e(f"mov {DT}, dword ptr [rsp + {doff}]")
                if mx < 4:
                    e(f"add {a}, dword ptr [rsp + {sc_off + 4 * mx}]")
                e(f"add {a}, {b}")
                e(f"xor {DT}, {a}")
                e(f"ror {DT}, 16")
                e(f"add {c}, {DT}")
                e(f"xor {b}, {c}")
                e(f"ror {b}, 12")
                if my < 4:
                    e(f"add {a}, dword ptr [rsp + {sc_off + 4 * my}]")
                e(f"add {a}, {b}")
                e(f"xor {DT}, {a}")
                e(f"ror {DT}, 8")
                e(f"add {c}, {DT}")
                if not (r == 6 and base == 8):
                    e(f"mov dword ptr [rsp + {doff}], {DT}")
                    e(f"xor {b}, {c}")
                    e(f"ror {b}, 7")

    for i in range(4):
        e(f"xor {S[i]}, {S[8 + i]}")
        e(f"mov dword ptr [rsp + {sc_off + 4 * i}], {S[i]}")
    e(f"mov {DT}, dword ptr [rsp + {sc_off + 16}]")
    e(f"inc {DT}")
    e(f"mov dword ptr [rsp + {sc_off + 16}], {DT}")
    return L


def emit_avx2_tweak_chain16_strided_p9(name):
    """9-lane (8 AVX2 + 1 GPR scalar) hybrid fused multi-step 16 B strided chain (trunc16):
    fn(inputs: *const u8, groups: u64, key: *const u32, flags_steps_stride: u64, out: *mut u8, start_ctr: u64)
    flags_steps_stride = flags_u8 | (steps_u24 << 8) | (stride_u32 << 32)."""
    lane_perm = [0, 2, 4, 6, 1, 3, 5, 7]
    F_M = 0        # 4 x 32 = 128 B
    F_TD = 128     # 4 x 32 = 128 B
    F_TLO = 256    # 32 B
    F_CUR = 288    # 32 B
    F_GSTEP = 320  # 32 B (9 * stride)
    F_ONE = 352    # 32 B
    F_C23 = 384    # 8 x 32 = 256 B
    F_K01 = 640    # 7 x 32 = 224 B
    F_SC0 = 864    # 32 B: lane 8 [m0..m3, t_lo]
    F_SCD = 896    # 16 B: scalar d0..d3
    F_META = 912   # +0=in, +8=groups, +16=out, +24=steps, +28=sc_base_lo, +32=9*stride
    FRAME = 960    # multiple of 32

    L = [
        ".p2align 5",
        f".global {name}",
        f".hidden {name}",
        f".type {name}, @function",
        f"{name}:",
        ".cfi_startproc",
    ]
    e = lambda s: L.append(f"    {s}")
    done_lbl = f".L_{name}_done"
    g_lbl = f".L_{name}_grp"
    s_lbl = f".L_{name}_step"

    e("endbr64")
    e("test rsi, rsi")
    e(f"jz {done_lbl}")
    e("mov eax, ecx")
    e("shr eax, 8")
    e("test eax, eax")
    e(f"jz {done_lbl}")

    e("push rbp")
    L.append(".cfi_def_cfa_offset 16")
    L.append(".cfi_offset rbp, -16")
    for idx, reg in enumerate(("rbx", "r12", "r13", "r14", "r15"), start=1):
        e(f"push {reg}")
        L.append(f".cfi_def_cfa_offset {16 + 8 * idx}")
        L.append(f".cfi_offset {reg}, {-16 - 8 * idx}")
    e("mov rbp, rsp")
    L.append(".cfi_def_cfa_register rbp")
    e("and rsp, -32")
    e(f"sub rsp, {FRAME}")

    e(f"mov qword ptr [rsp + {F_META + 0}], rdi")
    e(f"mov qword ptr [rsp + {F_META + 8}], rsi")
    e(f"mov qword ptr [rsp + {F_META + 16}], r8")
    e(f"mov dword ptr [rsp + {F_META + 24}], eax")

    e(f"mov rax, {ROT16_LO}")
    e(f"mov qword ptr [rsp + {F_TD}], rax")
    e(f"mov rax, {ROT16_HI}")
    e(f"mov qword ptr [rsp + {F_TD + 8}], rax")
    e(f"vbroadcasti128 ymm13, xmmword ptr [rsp + {F_TD}]")
    e(f"mov rax, {ROT8_LO}")
    e(f"mov qword ptr [rsp + {F_TD}], rax")
    e(f"mov rax, {ROT8_HI}")
    e(f"mov qword ptr [rsp + {F_TD + 8}], rax")
    e(f"vbroadcasti128 ymm14, xmmword ptr [rsp + {F_TD}]")

    emit_hoist_r0_col_ymm(L, 2, "rdx", "mov r12d, 16", [F_C23 + 32 * i for i in range(4)])
    emit_hoist_r0_col_ymm(L, 3, "rdx", "mov r12d, ecx\n    and r12d, 255", [F_C23 + 128 + 32 * i for i in range(4)])
    for idx, ki in enumerate((0, 1, 4, 5)):
        e(f"vpbroadcastd ymm0, dword ptr [rdx + {4 * ki}]")
        e(f"vmovdqa ymmword ptr [rsp + {F_K01 + 32 * idx}], ymm0")
    for idx in (0, 1):
        e(f"mov eax, {IV[idx]}")
        e("vmovd xmm0, eax")
        e("vpbroadcastd ymm0, xmm0")
        e(f"vmovdqa ymmword ptr [rsp + {F_K01 + 128 + 32 * idx}], ymm0")
    e("mov rax, r9")
    e("shr rax, 32")
    e("vmovd xmm0, eax")
    e("vpbroadcastd ymm0, xmm0")
    e(f"vmovdqa ymmword ptr [rsp + {F_K01 + 192}], ymm0")

    e("mov r10d, r9d")
    e("mov r11, rcx")
    e("shr r11, 32")
    for lane in range(8):
        pos = lane_perm.index(lane)
        e(f"mov dword ptr [rsp + {F_TLO + 4 * pos}], r10d")
        e("add r10d, r11d")
    e(f"mov dword ptr [rsp + {F_META + 28}], r10d")  # base_lo + 8 * stride
    e("mov eax, r11d")
    e("shl eax, 3")         # 8 * stride
    e("add eax, r11d")      # 9 * stride
    e(f"mov dword ptr [rsp + {F_META + 32}], eax")
    e("vmovd xmm0, eax")
    e("vpbroadcastd ymm0, xmm0")
    e(f"vmovdqa ymmword ptr [rsp + {F_GSTEP}], ymm0")
    e("mov eax, 1")
    e("vmovd xmm0, eax")
    e("vpbroadcastd ymm0, xmm0")
    e(f"vmovdqa ymmword ptr [rsp + {F_ONE}], ymm0")

    L.append(".p2align 5")
    L.append(f"{g_lbl}:")
    e(f"mov rdi, qword ptr [rsp + {F_META + 0}]")
    e("vmovdqu ymm0, ymmword ptr [rdi]")
    e("vmovdqu ymm1, ymmword ptr [rdi + 32]")
    e("vmovdqu ymm2, ymmword ptr [rdi + 64]")
    e("vmovdqu ymm3, ymmword ptr [rdi + 96]")
    L.extend(transpose4x4("ymm0", "ymm1", "ymm2", "ymm3", "ymm8", "ymm9", "ymm10", "ymm11"))
    for i in range(4):
        e(f"vmovdqa ymmword ptr [rsp + {F_M + 32 * i}], ymm{i}")
    e("vmovdqu xmm0, xmmword ptr [rdi + 128]")
    e(f"vmovdqa xmmword ptr [rsp + {F_SC0}], xmm0")
    e("add rdi, 144")
    e(f"mov qword ptr [rsp + {F_META + 0}], rdi")

    e(f"mov eax, dword ptr [rsp + {F_META + 28}]")
    e(f"mov dword ptr [rsp + {F_SC0 + 16}], eax")
    e(f"add eax, dword ptr [rsp + {F_META + 32}]")
    e(f"mov dword ptr [rsp + {F_META + 28}], eax")

    e(f"vmovdqa ymm0, ymmword ptr [rsp + {F_TLO}]")
    e(f"vmovdqa ymmword ptr [rsp + {F_CUR}], ymm0")
    e(f"vpaddd ymm0, ymm0, ymmword ptr [rsp + {F_GSTEP}]")
    e(f"vmovdqa ymmword ptr [rsp + {F_TLO}], ymm0")

    e(f"mov r15d, dword ptr [rsp + {F_META + 24}]")

    ymm_stream = []
    ye = lambda s: ymm_stream.append(f"    {s}")
    for idx, yi in enumerate((0, 1, 4, 5)):
        ye(f"vmovdqa ymm{yi}, ymmword ptr [rsp + {F_K01 + 32 * idx}]")
    ye(f"vmovdqa ymm8, ymmword ptr [rsp + {F_K01 + 128}]")
    ye(f"vmovdqa ymm9, ymmword ptr [rsp + {F_K01 + 160}]")
    ye(f"vmovdqa ymm12, ymmword ptr [rsp + {F_CUR}]")
    ye(f"vmovdqa ymmword ptr [rsp + {F_TD}], ymm12")
    ye(f"vmovdqa ymm12, ymmword ptr [rsp + {F_K01 + 192}]")
    ye(f"vmovdqa ymmword ptr [rsp + {F_TD + 32}], ymm12")
    for ci, (r0, r1, r2, d_idx) in enumerate(((2, 6, 10, 2), (3, 7, 11, 3))):
        base_c = F_C23 + 128 * ci
        ye(f"vmovdqa ymm{r0}, ymmword ptr [rsp + {base_c}]")
        ye(f"vmovdqa ymm{r1}, ymmword ptr [rsp + {base_c + 32}]")
        ye(f"vmovdqa ymm{r2}, ymmword ptr [rsp + {base_c + 64}]")
        ye(f"vmovdqa ymm12, ymmword ptr [rsp + {base_c + 96}]")
        ye(f"vmovdqa ymmword ptr [rsp + {F_TD + 32 * d_idx}], ymm12")
    for r in range(7):
        sched = SCHEDULE[r]
        for quads, base in ((COLS, 0), (DIAGS, 8)):
            active = quads[:2] if (r == 0 and base == 0) else quads
            for (ai, bi, ci, di), k in zip(active, range(0, 2 * len(active), 2)):
                a, b, c = f"ymm{ai}", f"ymm{bi}", f"ymm{ci}"
                doff = F_TD + 32 * (di - 12)
                mx, my = sched[base + k], sched[base + k + 1]
                ye(f"vmovdqa ymm12, ymmword ptr [rsp + {doff}]")
                if mx < 4:
                    ye(f"vpaddd {a}, {a}, ymmword ptr [rsp + {F_M + 32 * mx}]")
                ye(f"vpaddd {a}, {a}, {b}")
                ye(f"vpxor ymm12, ymm12, {a}")
                ye("vpshufb ymm12, ymm12, ymm13")
                ye(f"vpaddd {c}, {c}, ymm12")
                ye(f"vpxor {b}, {b}, {c}")
                ye(f"vpsrld ymm15, {b}, 12")
                ye(f"vpslld {b}, {b}, 20")
                ye(f"vpor {b}, {b}, ymm15")
                if my < 4:
                    ye(f"vpaddd {a}, {a}, ymmword ptr [rsp + {F_M + 32 * my}]")
                ye(f"vpaddd {a}, {a}, {b}")
                ye(f"vpxor ymm12, ymm12, {a}")
                ye("vpshufb ymm12, ymm12, ymm14")
                ye(f"vpaddd {c}, {c}, ymm12")
                ye(f"vmovdqa ymmword ptr [rsp + {doff}], ymm12")
                ye(f"vpxor {b}, {b}, {c}")
                ye(f"vpsrld ymm15, {b}, 7")
                ye(f"vpslld {b}, {b}, 25")
                ye(f"vpor {b}, {b}, ymm15")
    for i in range(4):
        ye(f"vpxor ymm{i}, ymm{i}, ymm{8 + i}")

    sc_stream = scalar_tweak_chain16_step_insns(F_SC0, F_SCD, F_K01, F_C23, 32)

    L.append(".p2align 5")
    L.append(f"{s_lbl}:")
    L.extend(_interleave(ymm_stream, sc_stream))
    e("dec r15d")
    e(f"jz .L_{name}_store")
    for i in range(4):
        e(f"vmovdqa ymmword ptr [rsp + {F_M + 32 * i}], ymm{i}")
    e(f"vmovdqa ymm0, ymmword ptr [rsp + {F_CUR}]")
    e(f"vpaddd ymm0, ymm0, ymmword ptr [rsp + {F_ONE}]")
    e(f"vmovdqa ymmword ptr [rsp + {F_CUR}], ymm0")
    e(f"jmp {s_lbl}")

    L.append(f".L_{name}_store:")
    e(f"mov r8, qword ptr [rsp + {F_META + 16}]")
    L.extend(transpose4x4("ymm0", "ymm1", "ymm2", "ymm3", "ymm8", "ymm9", "ymm10", "ymm11"))
    for p in range(4):
        e(f"vmovdqu ymmword ptr [r8 + {32 * p}], ymm{p}")
    e(f"vmovdqa xmm0, xmmword ptr [rsp + {F_SC0}]")
    e("vmovdqu xmmword ptr [r8 + 128], xmm0")
    e("add r8, 144")
    e(f"mov qword ptr [rsp + {F_META + 16}], r8")
    e(f"mov rsi, qword ptr [rsp + {F_META + 8}]")
    e("dec rsi")
    e(f"mov qword ptr [rsp + {F_META + 8}], rsi")
    e(f"jnz {g_lbl}")

    e("vzeroupper")
    e("mov rsp, rbp")
    L.append(".cfi_def_cfa_register rsp")
    for idx, reg in enumerate(("r15", "r14", "r13", "r12", "rbx")):
        e(f"pop {reg}")
        L.append(f".cfi_def_cfa_offset {48 - 8 * idx}")
        L.append(f".cfi_restore {reg}")
    e("pop rbp")
    L.append(".cfi_def_cfa_offset 8")
    L.append(".cfi_restore rbp")
    e("ret")
    L.append(f"{done_lbl}:")
    e("ret")
    L.append(".cfi_endproc")
    L.append(f".size {name}, .-{name}")
    return "\n".join(L)


def emit_avx512_tweak_range16(name, x32=False):
    """Constant-16B-input sequential counter-range kernel (16 or 32 lanes/group, Round-0
    Cols 1, 2, AND 3 ALL hoisted once in prologue, fused broadcast message adds, zero tile copy):
    fn(input16: *const u32, start_ctr: u64, groups: u64, key: *const u32, flags: u32, out: *mut u8)
       rdi                  rsi             rdx          rcx              r8d         r9"""
    W = 32 if x32 else 16
    lane_perm = [0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15]
    F_TLO_A = 0     # 64 B
    F_TLO_B = 64    # 64 B (x32 only)
    F_STEP = 128    # 64 B
    F_C123 = 192    # 12 x 64 = 768 B
    F_K0 = 960      # 3 x 64 = 192 B (k0, k4, iv0)
    FRAME = 1152
    L = [
        ".p2align 6",
        f".global {name}",
        f".hidden {name}",
        f".type {name}, @function",
        f"{name}:",
        ".cfi_startproc",
    ]
    e = lambda s: L.append(f"    {s}")
    done_lbl = f".L_{name}_done"
    g_lbl = f".L_{name}_grp"

    e("endbr64")
    e("test rdx, rdx")
    e(f"jz {done_lbl}")

    e("push rbp")
    L.append(".cfi_def_cfa_offset 16")
    L.append(".cfi_offset rbp, -16")
    e("push r12")
    L.append(".cfi_def_cfa_offset 24")
    L.append(".cfi_offset r12, -24")
    e("mov rbp, rsp")
    L.append(".cfi_def_cfa_register rbp")
    e("and rsp, -64")
    e(f"sub rsp, {FRAME}")

    emit_hoist_r0_col_zmm(L, 1, "rcx", "mov r12, rsi\n    shr r12, 32", [F_C123 + 64 * i for i in range(4)],
                          mx_expr="dword ptr [rdi + 8]", my_expr="dword ptr [rdi + 12]", use_stack=True)
    emit_hoist_r0_col_zmm(L, 2, "rcx", "mov r12d, 16", [F_C123 + 256 + 64 * i for i in range(4)], use_stack=True)
    emit_hoist_r0_col_zmm(L, 3, "rcx", "mov r12d, r8d\n    and r12d, 255", [F_C123 + 512 + 64 * i for i in range(4)], use_stack=True)

    e("mov r12d, r8d")  # preserve flags | (t16 << 8)
    e("mov r8, r9")     # out -> r8 (for emit_avx512_store helpers!)

    e("vpbroadcastd zmm0, dword ptr [rcx]")
    e(f"vmovdqa32 zmmword ptr [rsp + {F_K0}], zmm0")
    e("vpbroadcastd zmm0, dword ptr [rcx + 16]")
    e(f"vmovdqa32 zmmword ptr [rsp + {F_K0 + 64}], zmm0")
    e(f"mov eax, {IV[0]}")
    e("vpbroadcastd zmm0, eax")
    e(f"vmovdqa32 zmmword ptr [rsp + {F_K0 + 128}], zmm0")

    for i, off_val in enumerate(lane_perm):
        e(f"mov dword ptr [rsp + {F_TLO_A + 4 * i}], {off_val}")
    e("vpbroadcastd zmm0, esi")
    e(f"vpaddd zmm0, zmm0, zmmword ptr [rsp + {F_TLO_A}]")
    e(f"vmovdqa32 zmmword ptr [rsp + {F_TLO_A}], zmm0")
    if x32:
        e("mov eax, 16")
        e("vpbroadcastd zmm1, eax")
        e("vpaddd zmm0, zmm0, zmm1")
        e(f"vmovdqa32 zmmword ptr [rsp + {F_TLO_B}], zmm0")
    e(f"mov eax, {W}")
    e("vpbroadcastd zmm0, eax")
    e(f"vmovdqa32 zmmword ptr [rsp + {F_STEP}], zmm0")

    L.append(".p2align 5")
    L.append(f"{g_lbl}:")
    e(f"vmovdqa32 zmm0, zmmword ptr [rsp + {F_K0}]")
    e(f"vmovdqa32 zmm4, zmmword ptr [rsp + {F_K0 + 64}]")
    e(f"vmovdqa32 zmm8, zmmword ptr [rsp + {F_K0 + 128}]")
    e(f"vmovdqa32 zmm12, zmmword ptr [rsp + {F_TLO_A}]")
    if x32:
        e("vmovdqa32 zmm16, zmm0")
        e("vmovdqa32 zmm20, zmm4")
        e("vmovdqa32 zmm24, zmm8")
        e(f"vmovdqa32 zmm28, zmmword ptr [rsp + {F_TLO_B}]")
    for idx, zi in enumerate((1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15)):
        e(f"vmovdqa32 zmm{zi}, zmmword ptr [rsp + {F_C123 + 64 * idx}]")
        if x32:
            e(f"vmovdqa32 zmm{16 + zi}, zmm{zi}")

    for r in range(7):
        sched = SCHEDULE[r]
        for quads, base in ((COLS, 0), (DIAGS, 8)):
            active = quads[:1] if (r == 0 and base == 0) else quads
            if not x32:
                cols = [(f"zmm{ai}", f"zmm{bi}", f"zmm{ci}", f"zmm{di}", sched[base + k], sched[base + k + 1])
                        for (ai, bi, ci, di), k in zip(active, range(0, 2 * len(active), 2))]
                for a, _, _, _, mx, _ in cols:
                    if mx < 4:
                        e(f"vpaddd {a}, {a}, dword ptr [rdi + {4 * mx}]{{1to16}}")
                for a, b, _, _, _, _ in cols:
                    e(f"vpaddd {a}, {a}, {b}")
                for a, _, _, d, _, _ in cols:
                    e(f"vpxord {d}, {d}, {a}")
                for _, _, _, d, _, _ in cols:
                    e(f"vprord {d}, {d}, 16")
                for _, _, c, d, _, _ in cols:
                    e(f"vpaddd {c}, {c}, {d}")
                for _, b, c, _, _, _ in cols:
                    e(f"vpxord {b}, {b}, {c}")
                for _, b, _, _, _, _ in cols:
                    e(f"vprord {b}, {b}, 12")
                for a, _, _, _, _, my in cols:
                    if my < 4:
                        e(f"vpaddd {a}, {a}, dword ptr [rdi + {4 * my}]{{1to16}}")
                for a, b, _, _, _, _ in cols:
                    e(f"vpaddd {a}, {a}, {b}")
                for a, _, _, d, _, _ in cols:
                    e(f"vpxord {d}, {d}, {a}")
                for _, _, _, d, _, _ in cols:
                    e(f"vprord {d}, {d}, 8")
                for _, _, c, d, _, _ in cols:
                    e(f"vpaddd {c}, {c}, {d}")
                for _, b, c, _, _, _ in cols:
                    e(f"vpxord {b}, {b}, {c}")
                for _, b, _, _, _, _ in cols:
                    e(f"vprord {b}, {b}, 7")
            else:
                colsA = [(f"zmm{ai}", f"zmm{bi}", f"zmm{ci}", f"zmm{di}", sched[base + k], sched[base + k + 1])
                         for (ai, bi, ci, di), k in zip(active, range(0, 2 * len(active), 2))]
                colsB = [(f"zmm{16 + ai}", f"zmm{16 + bi}", f"zmm{16 + ci}", f"zmm{16 + di}", sched[base + k], sched[base + k + 1])
                         for (ai, bi, ci, di), k in zip(active, range(0, 2 * len(active), 2))]
                for (aA, _, _, _, mx, _), (aB, _, _, _, _, _) in zip(colsA, colsB):
                    if mx < 4:
                        e(f"vpaddd {aA}, {aA}, dword ptr [rdi + {4 * mx}]{{1to16}}")
                        e(f"vpaddd {aB}, {aB}, dword ptr [rdi + {4 * mx}]{{1to16}}")
                for (aA, bA, _, _, _, _), (aB, bB, _, _, _, _) in zip(colsA, colsB):
                    e(f"vpaddd {aA}, {aA}, {bA}")
                    e(f"vpaddd {aB}, {aB}, {bB}")
                for (aA, _, _, dA, _, _), (aB, _, _, dB, _, _) in zip(colsA, colsB):
                    e(f"vpxord {dA}, {dA}, {aA}")
                    e(f"vpxord {dB}, {dB}, {aB}")
                for (_, _, _, dA, _, _), (_, _, _, dB, _, _) in zip(colsA, colsB):
                    e(f"vprord {dA}, {dA}, 16")
                    e(f"vprord {dB}, {dB}, 16")
                for (_, _, cA, dA, _, _), (_, _, cB, dB, _, _) in zip(colsA, colsB):
                    e(f"vpaddd {cA}, {cA}, {dA}")
                    e(f"vpaddd {cB}, {cB}, {dB}")
                for (_, bA, cA, _, _, _), (_, bB, cB, _, _, _) in zip(colsA, colsB):
                    e(f"vpxord {bA}, {bA}, {cA}")
                    e(f"vpxord {bB}, {bB}, {cB}")
                for (_, bA, _, _, _, _), (_, bB, _, _, _, _) in zip(colsA, colsB):
                    e(f"vprord {bA}, {bA}, 12")
                    e(f"vprord {bB}, {bB}, 12")
                for (aA, _, _, _, _, my), (aB, _, _, _, _, _) in zip(colsA, colsB):
                    if my < 4:
                        e(f"vpaddd {aA}, {aA}, dword ptr [rdi + {4 * my}]{{1to16}}")
                        e(f"vpaddd {aB}, {aB}, dword ptr [rdi + {4 * my}]{{1to16}}")
                for (aA, bA, _, _, _, _), (aB, bB, _, _, _, _) in zip(colsA, colsB):
                    e(f"vpaddd {aA}, {aA}, {bA}")
                    e(f"vpaddd {aB}, {aB}, {bB}")
                for (aA, _, _, dA, _, _), (aB, _, _, dB, _, _) in zip(colsA, colsB):
                    e(f"vpxord {dA}, {dA}, {aA}")
                    e(f"vpxord {dB}, {dB}, {aB}")
                for (_, _, _, dA, _, _), (_, _, _, dB, _, _) in zip(colsA, colsB):
                    e(f"vprord {dA}, {dA}, 8")
                    e(f"vprord {dB}, {dB}, 8")
                for (_, _, cA, dA, _, _), (_, _, cB, dB, _, _) in zip(colsA, colsB):
                    e(f"vpaddd {cA}, {cA}, {dA}")
                    e(f"vpaddd {cB}, {cB}, {dB}")
                for (_, bA, cA, _, _, _), (_, bB, cB, _, _, _) in zip(colsA, colsB):
                    e(f"vpxord {bA}, {bA}, {cA}")
                    e(f"vpxord {bB}, {bB}, {cB}")
                for (_, bA, _, _, _, _), (_, bB, _, _, _, _) in zip(colsA, colsB):
                    e(f"vprord {bA}, {bA}, 7")
                    e(f"vprord {bB}, {bB}, 7")

    for i in range(4):
        e(f"vpxord zmm{i}, zmm{i}, zmm{8 + i}")
        if x32:
            e(f"vpxord zmm{16 + i}, zmm{16 + i}, zmm{24 + i}")
    t16_lbl = f".L_{name}_t16"
    nxt_lbl = f".L_{name}_next"
    e("test r12d, 256")
    e(f"jnz {t16_lbl}")

    for i in range(4, 8):
        e(f"vpxord zmm{i}, zmm{i}, zmm{8 + i}")
        if x32:
            e(f"vpxord zmm{16 + i}, zmm{16 + i}, zmm{24 + i}")
    emit_avx512_store_f32_half(L, 0, 8, out_off=0)
    if x32:
        emit_avx512_store_f32_half(L, 16, 0, out_off=512)
    e(f"add r8, {32 * W}")
    e(f"jmp {nxt_lbl}")

    L.append(f"{t16_lbl}:")
    emit_avx512_store_t16_half(L, 0, 8, out_off=0)
    if x32:
        emit_avx512_store_t16_half(L, 16, 0, out_off=256)
    e(f"add r8, {16 * W}")

    L.append(f"{nxt_lbl}:")
    e(f"vmovdqa32 zmm0, zmmword ptr [rsp + {F_TLO_A}]")
    e(f"vpaddd zmm0, zmm0, zmmword ptr [rsp + {F_STEP}]")
    e(f"vmovdqa32 zmmword ptr [rsp + {F_TLO_A}], zmm0")
    if x32:
        e(f"vmovdqa32 zmm0, zmmword ptr [rsp + {F_TLO_B}]")
        e(f"vpaddd zmm0, zmm0, zmmword ptr [rsp + {F_STEP}]")
        e(f"vmovdqa32 zmmword ptr [rsp + {F_TLO_B}], zmm0")
    e("dec rdx")
    e(f"jnz {g_lbl}")

    e("vzeroupper")
    e("mov rsp, rbp")
    L.append(".cfi_def_cfa_register rsp")
    e("pop r12")
    L.append(".cfi_def_cfa_offset 16")
    L.append(".cfi_restore r12")
    e("pop rbp")
    L.append(".cfi_def_cfa_offset 8")
    L.append(".cfi_restore rbp")
    e("ret")
    L.append(f"{done_lbl}:")
    e("ret")
    L.append(".cfi_endproc")
    L.append(f".size {name}, .-{name}")
    return "\n".join(L)


def emit_avx2_tweak_range16(name):
    """8-lane AVX2 constant-16B-input sequential counter-range kernel (Round-0 Cols 1, 2, 3 hoisted):
    fn(input16: *const u32, start_ctr: u64, groups: u64, key: *const u32, flags: u32, out: *mut u8)
       rdi                  rsi             rdx          rcx              r8d         r9"""
    lane_perm = [0, 2, 4, 6, 1, 3, 5, 7]
    F_M = 0        # 4 x 32 = 128 B
    F_TD = 128     # 4 x 32 = 128 B
    F_TLO = 256    # 32 B
    F_STEP = 288   # 32 B
    F_C123 = 320   # 12 x 32 = 384 B
    F_K0 = 704     # 3 x 32 = 96 B
    FRAME = 800
    L = [
        ".p2align 5",
        f".global {name}",
        f".hidden {name}",
        f".type {name}, @function",
        f"{name}:",
        ".cfi_startproc",
    ]
    e = lambda s: L.append(f"    {s}")
    done_lbl = f".L_{name}_done"
    g_lbl = f".L_{name}_grp"

    e("endbr64")
    e("test rdx, rdx")
    e(f"jz {done_lbl}")

    e("push rbp")
    L.append(".cfi_def_cfa_offset 16")
    L.append(".cfi_offset rbp, -16")
    e("push r12")
    L.append(".cfi_def_cfa_offset 24")
    L.append(".cfi_offset r12, -24")
    e("mov rbp, rsp")
    L.append(".cfi_def_cfa_register rbp")
    e("and rsp, -32")
    e(f"sub rsp, {FRAME}")

    e(f"mov rax, {ROT16_LO}")
    e(f"mov qword ptr [rsp + {F_TD}], rax")
    e(f"mov rax, {ROT16_HI}")
    e(f"mov qword ptr [rsp + {F_TD + 8}], rax")
    e(f"vbroadcasti128 ymm13, xmmword ptr [rsp + {F_TD}]")
    e(f"mov rax, {ROT8_LO}")
    e(f"mov qword ptr [rsp + {F_TD}], rax")
    e(f"mov rax, {ROT8_HI}")
    e(f"mov qword ptr [rsp + {F_TD + 8}], rax")
    e(f"vbroadcasti128 ymm14, xmmword ptr [rsp + {F_TD}]")

    for m in range(4):
        e(f"vpbroadcastd ymm0, dword ptr [rdi + {4 * m}]")
        e(f"vmovdqa ymmword ptr [rsp + {F_M + 32 * m}], ymm0")

    emit_hoist_r0_col_ymm(L, 1, "rcx", "mov r12, rsi\n    shr r12, 32", [F_C123 + 32 * i for i in range(4)],
                          mx_expr="dword ptr [rdi + 8]", my_expr="dword ptr [rdi + 12]")
    emit_hoist_r0_col_ymm(L, 2, "rcx", "mov r12d, 16", [F_C123 + 128 + 32 * i for i in range(4)])
    emit_hoist_r0_col_ymm(L, 3, "rcx", "mov r12d, r8d\n    and r12d, 255", [F_C123 + 256 + 32 * i for i in range(4)])

    e("mov r12d, r8d")  # flags | (t16 << 8)
    e("mov r8, r9")     # out -> r8

    e("vpbroadcastd ymm0, dword ptr [rcx]")
    e(f"vmovdqa ymmword ptr [rsp + {F_K0}], ymm0")
    e("vpbroadcastd ymm0, dword ptr [rcx + 16]")
    e(f"vmovdqa ymmword ptr [rsp + {F_K0 + 32}], ymm0")
    e(f"mov eax, {IV[0]}")
    e("vmovd xmm0, eax")
    e("vpbroadcastd ymm0, xmm0")
    e(f"vmovdqa ymmword ptr [rsp + {F_K0 + 64}], ymm0")

    for i, off_val in enumerate(lane_perm):
        e(f"mov dword ptr [rsp + {F_TLO + 4 * i}], {off_val}")
    e("vmovd xmm0, esi")
    e("vpbroadcastd ymm0, xmm0")
    e(f"vpaddd ymm0, ymm0, ymmword ptr [rsp + {F_TLO}]")
    e(f"vmovdqa ymmword ptr [rsp + {F_TLO}], ymm0")
    e("mov eax, 8")
    e("vmovd xmm0, eax")
    e("vpbroadcastd ymm0, xmm0")
    e(f"vmovdqa ymmword ptr [rsp + {F_STEP}], ymm0")

    L.append(".p2align 5")
    L.append(f"{g_lbl}:")
    e(f"vmovdqa ymm0, ymmword ptr [rsp + {F_K0}]")
    e(f"vmovdqa ymm4, ymmword ptr [rsp + {F_K0 + 32}]")
    e(f"vmovdqa ymm8, ymmword ptr [rsp + {F_K0 + 64}]")
    e(f"vmovdqa ymm12, ymmword ptr [rsp + {F_TLO}]")
    e(f"vmovdqa ymmword ptr [rsp + {F_TD}], ymm12")
    for ci, (r0, r1, r2, d_idx) in enumerate(((1, 5, 9, 1), (2, 6, 10, 2), (3, 7, 11, 3))):
        base_c = F_C123 + 128 * ci
        e(f"vmovdqa ymm{r0}, ymmword ptr [rsp + {base_c}]")
        e(f"vmovdqa ymm{r1}, ymmword ptr [rsp + {base_c + 32}]")
        e(f"vmovdqa ymm{r2}, ymmword ptr [rsp + {base_c + 64}]")
        e(f"vmovdqa ymm12, ymmword ptr [rsp + {base_c + 96}]")
        e(f"vmovdqa ymmword ptr [rsp + {F_TD + 32 * d_idx}], ymm12")

    for r in range(7):
        sched = SCHEDULE[r]
        for quads, base in ((COLS, 0), (DIAGS, 8)):
            active = quads[:1] if (r == 0 and base == 0) else quads
            for (ai, bi, ci, di), k in zip(active, range(0, 2 * len(active), 2)):
                a, b, c = f"ymm{ai}", f"ymm{bi}", f"ymm{ci}"
                doff = F_TD + 32 * (di - 12)
                mx, my = sched[base + k], sched[base + k + 1]
                e(f"vmovdqa ymm12, ymmword ptr [rsp + {doff}]")
                if mx < 4:
                    e(f"vpaddd {a}, {a}, ymmword ptr [rsp + {F_M + 32 * mx}]")
                e(f"vpaddd {a}, {a}, {b}")
                e(f"vpxor ymm12, ymm12, {a}")
                e("vpshufb ymm12, ymm12, ymm13")
                e(f"vpaddd {c}, {c}, ymm12")
                e(f"vpxor {b}, {b}, {c}")
                e(f"vpsrld ymm15, {b}, 12")
                e(f"vpslld {b}, {b}, 20")
                e(f"vpor {b}, {b}, ymm15")
                if my < 4:
                    e(f"vpaddd {a}, {a}, ymmword ptr [rsp + {F_M + 32 * my}]")
                e(f"vpaddd {a}, {a}, {b}")
                e(f"vpxor ymm12, ymm12, {a}")
                e("vpshufb ymm12, ymm12, ymm14")
                e(f"vpaddd {c}, {c}, ymm12")
                e(f"vmovdqa ymmword ptr [rsp + {doff}], ymm12")
                e(f"vpxor {b}, {b}, {c}")
                e(f"vpsrld ymm15, {b}, 7")
                e(f"vpslld {b}, {b}, 25")
                e(f"vpor {b}, {b}, ymm15")

    t16_lbl = f".L_{name}_t16"
    nxt_lbl = f".L_{name}_next"
    for i in range(4):
        e(f"vpxor ymm{i}, ymm{i}, ymm{8 + i}")
    e("test r12d, 256")
    e(f"jnz {t16_lbl}")

    for i in range(4):
        e(f"vpxor ymm{4 + i}, ymm{4 + i}, ymmword ptr [rsp + {F_TD + 32 * i}]")
    L.extend(transpose4x4("ymm0", "ymm1", "ymm2", "ymm3", "ymm8", "ymm9", "ymm10", "ymm11"))
    L.extend(transpose4x4("ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11"))
    for p in range(4):
        e(f"vperm2i128 ymm8, ymm{p}, ymm{4 + p}, 0x20")
        e(f"vperm2i128 ymm9, ymm{p}, ymm{4 + p}, 0x31")
        e(f"vmovdqu ymmword ptr [r8 + {64 * p}], ymm8")
        e(f"vmovdqu ymmword ptr [r8 + {64 * p + 32}], ymm9")
    e("add r8, 256")
    e(f"jmp {nxt_lbl}")

    L.append(f"{t16_lbl}:")
    L.extend(transpose4x4("ymm0", "ymm1", "ymm2", "ymm3", "ymm8", "ymm9", "ymm10", "ymm11"))
    e("vmovdqu ymmword ptr [r8], ymm0")
    e("vmovdqu ymmword ptr [r8 + 32], ymm1")
    e("vmovdqu ymmword ptr [r8 + 64], ymm2")
    e("vmovdqu ymmword ptr [r8 + 96], ymm3")
    e("add r8, 128")

    L.append(f"{nxt_lbl}:")
    e(f"vmovdqa ymm0, ymmword ptr [rsp + {F_TLO}]")
    e(f"vpaddd ymm0, ymm0, ymmword ptr [rsp + {F_STEP}]")
    e(f"vmovdqa ymmword ptr [rsp + {F_TLO}], ymm0")
    e("dec rdx")
    e(f"jnz {g_lbl}")

    e("vzeroupper")
    e("mov rsp, rbp")
    L.append(".cfi_def_cfa_register rsp")
    e("pop r12")
    L.append(".cfi_def_cfa_offset 16")
    L.append(".cfi_restore r12")
    e("pop rbp")
    L.append(".cfi_def_cfa_offset 8")
    L.append(".cfi_restore rbp")
    e("ret")
    L.append(f"{done_lbl}:")
    e("ret")
    L.append(".cfi_endproc")
    L.append(f".size {name}, .-{name}")
    return "\n".join(L)


def emit_avx512_tweak_seq32(name, x32=False):
    """Sequential-counter 32-byte message kernel (16 or 32 lanes/group, zero counter array loads,
    constant t_hi, bit 8 of flags selects 16-byte truncated output):
    fn(inputs: *const u8, start_ctr: u64, groups: u64, key: *const u32, flags: u32, out: *mut u8)
       rdi                rsi             rdx          rcx              r8d         r9"""
    W = 32 if x32 else 16
    lane_perm = [0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15]
    F_MA = 0       # 8 x 64 = 512 B
    F_MB = 512     # 8 x 64 = 512 B (x32 only)
    F_TLO_A = 1024 # 64 B
    F_TLO_B = 1088 # 64 B
    F_STEP = 1152  # 64 B
    F_KIV = 1216   # 15 x 64 = 960 B (k0..k7, iv0..iv3, t_hi, bl=32, flags&0xff)
    FRAME = 2176
    L = [
        ".p2align 6",
        f".global {name}",
        f".hidden {name}",
        f".type {name}, @function",
        f"{name}:",
        ".cfi_startproc",
    ]
    e = lambda s: L.append(f"    {s}")
    done_lbl = f".L_{name}_done"
    g_lbl = f".L_{name}_grp"

    e("endbr64")
    e("test rdx, rdx")
    e(f"jz {done_lbl}")

    e("push rbp")
    L.append(".cfi_def_cfa_offset 16")
    L.append(".cfi_offset rbp, -16")
    e("push r12")
    L.append(".cfi_def_cfa_offset 24")
    L.append(".cfi_offset r12, -24")
    e("mov rbp, rsp")
    L.append(".cfi_def_cfa_register rbp")
    e("and rsp, -64")
    e(f"sub rsp, {FRAME}")

    e("mov r12d, r8d")  # flags | (t16 << 8)
    e("mov r8, r9")     # out -> r8

    for i in range(8):
        e(f"vpbroadcastd zmm0, dword ptr [rcx + {4 * i}]")
        e(f"vmovdqa32 zmmword ptr [rsp + {F_KIV + 64 * i}], zmm0")
    for i in range(4):
        e(f"mov eax, {IV[i]}")
        e("vpbroadcastd zmm0, eax")
        e(f"vmovdqa32 zmmword ptr [rsp + {F_KIV + 64 * (8 + i)}], zmm0")
    e("mov rax, rsi")
    e("shr rax, 32")
    e("vpbroadcastd zmm0, eax")
    e(f"vmovdqa32 zmmword ptr [rsp + {F_KIV + 64 * 12}], zmm0")  # t_hi
    e("mov eax, 32")
    e("vpbroadcastd zmm0, eax")
    e(f"vmovdqa32 zmmword ptr [rsp + {F_KIV + 64 * 13}], zmm0")  # bl = 32
    e("mov eax, r12d")
    e("and eax, 255")
    e("vpbroadcastd zmm0, eax")
    e(f"vmovdqa32 zmmword ptr [rsp + {F_KIV + 64 * 14}], zmm0")  # flags & 0xff

    for i, off_val in enumerate(lane_perm):
        e(f"mov dword ptr [rsp + {F_TLO_A + 4 * i}], {off_val}")
    e("vpbroadcastd zmm0, esi")
    e(f"vpaddd zmm0, zmm0, zmmword ptr [rsp + {F_TLO_A}]")
    e(f"vmovdqa32 zmmword ptr [rsp + {F_TLO_A}], zmm0")
    if x32:
        e("mov eax, 16")
        e("vpbroadcastd zmm1, eax")
        e("vpaddd zmm0, zmm0, zmm1")
        e(f"vmovdqa32 zmmword ptr [rsp + {F_TLO_B}], zmm0")
    e(f"mov eax, {W}")
    e("vpbroadcastd zmm0, eax")
    e(f"vmovdqa32 zmmword ptr [rsp + {F_STEP}], zmm0")

    L.append(".p2align 5")
    L.append(f"{g_lbl}:")
    emit_avx512_load(L, 32, in_off=0)
    for i in range(8):
        e(f"vmovdqa32 zmmword ptr [rsp + {F_MA + 64 * i}], zmm{16 + i}")
    if x32:
        emit_avx512_load(L, 32, in_off=512)
        for i in range(8):
            e(f"vmovdqa32 zmmword ptr [rsp + {F_MB + 64 * i}], zmm{16 + i}")

    for i in range(12):
        e(f"vmovdqa32 zmm{i}, zmmword ptr [rsp + {F_KIV + 64 * i}]")
        if x32:
            e(f"vmovdqa32 zmm{16 + i}, zmm{i}")
    e(f"vmovdqa32 zmm12, zmmword ptr [rsp + {F_TLO_A}]")
    e(f"vmovdqa32 zmm13, zmmword ptr [rsp + {F_KIV + 64 * 12}]")
    e(f"vmovdqa32 zmm14, zmmword ptr [rsp + {F_KIV + 64 * 13}]")
    e(f"vmovdqa32 zmm15, zmmword ptr [rsp + {F_KIV + 64 * 14}]")
    if x32:
        e(f"vmovdqa32 zmm28, zmmword ptr [rsp + {F_TLO_B}]")
        e("vmovdqa32 zmm29, zmm13")
        e("vmovdqa32 zmm30, zmm14")
        e("vmovdqa32 zmm31, zmm15")

    for r in range(7):
        sched = SCHEDULE[r]
        for quads, base in ((COLS, 0), (DIAGS, 8)):
            if not x32:
                cols = [(f"zmm{ai}", f"zmm{bi}", f"zmm{ci}", f"zmm{di}", sched[base + k], sched[base + k + 1])
                        for (ai, bi, ci, di), k in zip(quads, range(0, 8, 2))]
                for a, _, _, _, mx, _ in cols:
                    if mx < 8:
                        e(f"vpaddd {a}, {a}, zmmword ptr [rsp + {F_MA + 64 * mx}]")
                for a, b, _, _, _, _ in cols:
                    e(f"vpaddd {a}, {a}, {b}")
                for a, _, _, d, _, _ in cols:
                    e(f"vpxord {d}, {d}, {a}")
                for _, _, _, d, _, _ in cols:
                    e(f"vprord {d}, {d}, 16")
                for _, _, c, d, _, _ in cols:
                    e(f"vpaddd {c}, {c}, {d}")
                for _, b, c, _, _, _ in cols:
                    e(f"vpxord {b}, {b}, {c}")
                for _, b, _, _, _, _ in cols:
                    e(f"vprord {b}, {b}, 12")
                for a, _, _, _, _, my in cols:
                    if my < 8:
                        e(f"vpaddd {a}, {a}, zmmword ptr [rsp + {F_MA + 64 * my}]")
                for a, b, _, _, _, _ in cols:
                    e(f"vpaddd {a}, {a}, {b}")
                for a, _, _, d, _, _ in cols:
                    e(f"vpxord {d}, {d}, {a}")
                for _, _, _, d, _, _ in cols:
                    e(f"vprord {d}, {d}, 8")
                for _, _, c, d, _, _ in cols:
                    e(f"vpaddd {c}, {c}, {d}")
                for _, b, c, _, _, _ in cols:
                    e(f"vpxord {b}, {b}, {c}")
                for _, b, _, _, _, _ in cols:
                    e(f"vprord {b}, {b}, 7")
            else:
                colsA = [(f"zmm{ai}", f"zmm{bi}", f"zmm{ci}", f"zmm{di}", sched[base + k], sched[base + k + 1])
                         for (ai, bi, ci, di), k in zip(quads, range(0, 8, 2))]
                colsB = [(f"zmm{16 + ai}", f"zmm{16 + bi}", f"zmm{16 + ci}", f"zmm{16 + di}", sched[base + k], sched[base + k + 1])
                         for (ai, bi, ci, di), k in zip(quads, range(0, 8, 2))]
                for (aA, _, _, _, mx, _), (aB, _, _, _, _, _) in zip(colsA, colsB):
                    if mx < 8:
                        e(f"vpaddd {aA}, {aA}, zmmword ptr [rsp + {F_MA + 64 * mx}]")
                        e(f"vpaddd {aB}, {aB}, zmmword ptr [rsp + {F_MB + 64 * mx}]")
                for (aA, bA, _, _, _, _), (aB, bB, _, _, _, _) in zip(colsA, colsB):
                    e(f"vpaddd {aA}, {aA}, {bA}")
                    e(f"vpaddd {aB}, {aB}, {bB}")
                for (aA, _, _, dA, _, _), (aB, _, _, dB, _, _) in zip(colsA, colsB):
                    e(f"vpxord {dA}, {dA}, {aA}")
                    e(f"vpxord {dB}, {dB}, {aB}")
                for (_, _, _, dA, _, _), (_, _, _, dB, _, _) in zip(colsA, colsB):
                    e(f"vprord {dA}, {dA}, 16")
                    e(f"vprord {dB}, {dB}, 16")
                for (_, _, cA, dA, _, _), (_, _, cB, dB, _, _) in zip(colsA, colsB):
                    e(f"vpaddd {cA}, {cA}, {dA}")
                    e(f"vpaddd {cB}, {cB}, {dB}")
                for (_, bA, cA, _, _, _), (_, bB, cB, _, _, _) in zip(colsA, colsB):
                    e(f"vpxord {bA}, {bA}, {cA}")
                    e(f"vpxord {bB}, {bB}, {cB}")
                for (_, bA, _, _, _, _), (_, bB, _, _, _, _) in zip(colsA, colsB):
                    e(f"vprord {bA}, {bA}, 12")
                    e(f"vprord {bB}, {bB}, 12")
                for (aA, _, _, _, _, my), (aB, _, _, _, _, _) in zip(colsA, colsB):
                    if my < 8:
                        e(f"vpaddd {aA}, {aA}, zmmword ptr [rsp + {F_MA + 64 * my}]")
                        e(f"vpaddd {aB}, {aB}, zmmword ptr [rsp + {F_MB + 64 * my}]")
                for (aA, bA, _, _, _, _), (aB, bB, _, _, _, _) in zip(colsA, colsB):
                    e(f"vpaddd {aA}, {aA}, {bA}")
                    e(f"vpaddd {aB}, {aB}, {bB}")
                for (aA, _, _, dA, _, _), (aB, _, _, dB, _, _) in zip(colsA, colsB):
                    e(f"vpxord {dA}, {dA}, {aA}")
                    e(f"vpxord {dB}, {dB}, {aB}")
                for (_, _, _, dA, _, _), (_, _, _, dB, _, _) in zip(colsA, colsB):
                    e(f"vprord {dA}, {dA}, 8")
                    e(f"vprord {dB}, {dB}, 8")
                for (_, _, cA, dA, _, _), (_, _, cB, dB, _, _) in zip(colsA, colsB):
                    e(f"vpaddd {cA}, {cA}, {dA}")
                    e(f"vpaddd {cB}, {cB}, {dB}")
                for (_, bA, cA, _, _, _), (_, bB, cB, _, _, _) in zip(colsA, colsB):
                    e(f"vpxord {bA}, {bA}, {cA}")
                    e(f"vpxord {bB}, {bB}, {cB}")
                for (_, bA, _, _, _, _), (_, bB, _, _, _, _) in zip(colsA, colsB):
                    e(f"vprord {bA}, {bA}, 7")
                    e(f"vprord {bB}, {bB}, 7")

    for i in range(4):
        e(f"vpxord zmm{i}, zmm{i}, zmm{8 + i}")
        if x32:
            e(f"vpxord zmm{16 + i}, zmm{16 + i}, zmm{24 + i}")
    t16_lbl = f".L_{name}_t16"
    nxt_lbl = f".L_{name}_next"
    e("test r12d, 256")
    e(f"jnz {t16_lbl}")

    for i in range(4, 8):
        e(f"vpxord zmm{i}, zmm{i}, zmm{8 + i}")
        if x32:
            e(f"vpxord zmm{16 + i}, zmm{16 + i}, zmm{24 + i}")
    emit_avx512_store_f32_half(L, 0, 8, out_off=0)
    if x32:
        emit_avx512_store_f32_half(L, 16, 0, out_off=512)
    e(f"add r8, {32 * W}")
    e(f"jmp {nxt_lbl}")

    L.append(f"{t16_lbl}:")
    emit_avx512_store_t16_half(L, 0, 8, out_off=0)
    if x32:
        emit_avx512_store_t16_half(L, 16, 0, out_off=256)
    e(f"add r8, {16 * W}")

    L.append(f"{nxt_lbl}:")
    e(f"add rdi, {32 * W}")
    e(f"vmovdqa32 zmm0, zmmword ptr [rsp + {F_TLO_A}]")
    e(f"vpaddd zmm0, zmm0, zmmword ptr [rsp + {F_STEP}]")
    e(f"vmovdqa32 zmmword ptr [rsp + {F_TLO_A}], zmm0")
    if x32:
        e(f"vmovdqa32 zmm0, zmmword ptr [rsp + {F_TLO_B}]")
        e(f"vpaddd zmm0, zmm0, zmmword ptr [rsp + {F_STEP}]")
        e(f"vmovdqa32 zmmword ptr [rsp + {F_TLO_B}], zmm0")
    e("dec rdx")
    e(f"jnz {g_lbl}")

    e("vzeroupper")
    e("mov rsp, rbp")
    L.append(".cfi_def_cfa_register rsp")
    e("pop r12")
    L.append(".cfi_def_cfa_offset 16")
    L.append(".cfi_restore r12")
    e("pop rbp")
    L.append(".cfi_def_cfa_offset 8")
    L.append(".cfi_restore rbp")
    e("ret")
    L.append(f"{done_lbl}:")
    e("ret")
    L.append(".cfi_endproc")
    L.append(f".size {name}, .-{name}")
    return "\n".join(L)


def emit_avx2_tweak_seq32(name):
    """8-lane AVX2 sequential-counter 32-byte message kernel (zero counter array loads, constant t_hi):
    fn(inputs: *const u8, start_ctr: u64, groups: u64, key: *const u32, flags: u32, out: *mut u8)
       rdi                rsi             rdx          rcx              r8d         r9"""
    lane_perm = [0, 2, 4, 6, 1, 3, 5, 7]
    F_M = 0       # 8 x 32 = 256 B
    F_TD = 256    # 4 x 32 = 128 B
    F_TLO = 384   # 32 B
    F_STEP = 416  # 32 B
    F_KIV = 448   # 15 x 32 = 480 B
    FRAME = 928
    L = [
        ".p2align 5",
        f".global {name}",
        f".hidden {name}",
        f".type {name}, @function",
        f"{name}:",
        ".cfi_startproc",
    ]
    e = lambda s: L.append(f"    {s}")
    done_lbl = f".L_{name}_done"
    g_lbl = f".L_{name}_grp"

    e("endbr64")
    e("test rdx, rdx")
    e(f"jz {done_lbl}")

    e("push rbp")
    L.append(".cfi_def_cfa_offset 16")
    L.append(".cfi_offset rbp, -16")
    e("push r12")
    L.append(".cfi_def_cfa_offset 24")
    L.append(".cfi_offset r12, -24")
    e("mov rbp, rsp")
    L.append(".cfi_def_cfa_register rbp")
    e("and rsp, -32")
    e(f"sub rsp, {FRAME}")

    e("mov r12d, r8d")  # flags | (t16 << 8)
    e("mov r8, r9")     # out -> r8

    e(f"mov rax, {ROT16_LO}")
    e(f"mov qword ptr [rsp + {F_TD}], rax")
    e(f"mov rax, {ROT16_HI}")
    e(f"mov qword ptr [rsp + {F_TD + 8}], rax")
    e(f"vbroadcasti128 ymm13, xmmword ptr [rsp + {F_TD}]")
    e(f"mov rax, {ROT8_LO}")
    e(f"mov qword ptr [rsp + {F_TD}], rax")
    e(f"mov rax, {ROT8_HI}")
    e(f"mov qword ptr [rsp + {F_TD + 8}], rax")
    e(f"vbroadcasti128 ymm14, xmmword ptr [rsp + {F_TD}]")

    for i in range(8):
        e(f"vpbroadcastd ymm0, dword ptr [rcx + {4 * i}]")
        e(f"vmovdqa ymmword ptr [rsp + {F_KIV + 32 * i}], ymm0")
    for i in range(4):
        e(f"mov eax, {IV[i]}")
        e("vmovd xmm0, eax")
        e("vpbroadcastd ymm0, xmm0")
        e(f"vmovdqa ymmword ptr [rsp + {F_KIV + 32 * (8 + i)}], ymm0")
    e("mov rax, rsi")
    e("shr rax, 32")
    e("vmovd xmm0, eax")
    e("vpbroadcastd ymm0, xmm0")
    e(f"vmovdqa ymmword ptr [rsp + {F_KIV + 32 * 12}], ymm0")  # t_hi
    e("mov eax, 32")
    e("vmovd xmm0, eax")
    e("vpbroadcastd ymm0, xmm0")
    e(f"vmovdqa ymmword ptr [rsp + {F_KIV + 32 * 13}], ymm0")  # bl = 32
    e("mov eax, r12d")
    e("and eax, 255")
    e("vmovd xmm0, eax")
    e("vpbroadcastd ymm0, xmm0")
    e(f"vmovdqa ymmword ptr [rsp + {F_KIV + 32 * 14}], ymm0")  # flags & 0xff

    for i, off_val in enumerate(lane_perm):
        e(f"mov dword ptr [rsp + {F_TLO + 4 * i}], {off_val}")
    e("vmovd xmm0, esi")
    e("vpbroadcastd ymm0, xmm0")
    e(f"vpaddd ymm0, ymm0, ymmword ptr [rsp + {F_TLO}]")
    e(f"vmovdqa ymmword ptr [rsp + {F_TLO}], ymm0")
    e("mov eax, 8")
    e("vmovd xmm0, eax")
    e("vpbroadcastd ymm0, xmm0")
    e(f"vmovdqa ymmword ptr [rsp + {F_STEP}], ymm0")

    L.append(".p2align 5")
    L.append(f"{g_lbl}:")
    # Load 8 x 32 B = 256 B in AVX2 lane_perm [0,2,4,6,1,3,5,7] order (identical to emit_avx2(32)).
    for p in range(4):
        e(f"vmovdqu ymm8, ymmword ptr [rdi + {64 * p}]")
        e(f"vmovdqu ymm9, ymmword ptr [rdi + {64 * p + 32}]")
        e(f"vperm2i128 ymm{p}, ymm8, ymm9, 0x20")
        e(f"vperm2i128 ymm{4 + p}, ymm8, ymm9, 0x31")
    L.extend(transpose4x4("ymm0", "ymm1", "ymm2", "ymm3", "ymm8", "ymm9", "ymm10", "ymm11"))
    L.extend(transpose4x4("ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11"))
    for i in range(8):
        e(f"vmovdqa ymmword ptr [rsp + {F_M + 32 * i}], ymm{i}")

    for i in range(12):
        e(f"vmovdqa ymm{i}, ymmword ptr [rsp + {F_KIV + 32 * i}]")
    e(f"vmovdqa ymm12, ymmword ptr [rsp + {F_TLO}]")
    e(f"vmovdqa ymmword ptr [rsp + {F_TD}], ymm12")
    for idx in range(3):
        e(f"vmovdqa ymm12, ymmword ptr [rsp + {F_KIV + 32 * (12 + idx)}]")
        e(f"vmovdqa ymmword ptr [rsp + {F_TD + 32 * (1 + idx)}], ymm12")

    for r in range(7):
        sched = SCHEDULE[r]
        for quads, base in ((COLS, 0), (DIAGS, 8)):
            for (ai, bi, ci, di), k in zip(quads, range(0, 8, 2)):
                a, b, c = f"ymm{ai}", f"ymm{bi}", f"ymm{ci}"
                doff = F_TD + 32 * (di - 12)
                mx, my = sched[base + k], sched[base + k + 1]
                e(f"vmovdqa ymm12, ymmword ptr [rsp + {doff}]")
                if mx < 8:
                    e(f"vpaddd {a}, {a}, ymmword ptr [rsp + {F_M + 32 * mx}]")
                e(f"vpaddd {a}, {a}, {b}")
                e(f"vpxor ymm12, ymm12, {a}")
                e("vpshufb ymm12, ymm12, ymm13")
                e(f"vpaddd {c}, {c}, ymm12")
                e(f"vpxor {b}, {b}, {c}")
                e(f"vpsrld ymm15, {b}, 12")
                e(f"vpslld {b}, {b}, 20")
                e(f"vpor {b}, {b}, ymm15")
                if my < 8:
                    e(f"vpaddd {a}, {a}, ymmword ptr [rsp + {F_M + 32 * my}]")
                e(f"vpaddd {a}, {a}, {b}")
                e(f"vpxor ymm12, ymm12, {a}")
                e("vpshufb ymm12, ymm12, ymm14")
                e(f"vpaddd {c}, {c}, ymm12")
                e(f"vmovdqa ymmword ptr [rsp + {doff}], ymm12")
                e(f"vpxor {b}, {b}, {c}")
                e(f"vpsrld ymm15, {b}, 7")
                e(f"vpslld {b}, {b}, 25")
                e(f"vpor {b}, {b}, ymm15")

    t16_lbl = f".L_{name}_t16"
    nxt_lbl = f".L_{name}_next"
    for i in range(4):
        e(f"vpxor ymm{i}, ymm{i}, ymm{8 + i}")
    e("test r12d, 256")
    e(f"jnz {t16_lbl}")

    for i in range(4):
        e(f"vpxor ymm{4 + i}, ymm{4 + i}, ymmword ptr [rsp + {F_TD + 32 * i}]")
    L.extend(transpose4x4("ymm0", "ymm1", "ymm2", "ymm3", "ymm8", "ymm9", "ymm10", "ymm11"))
    L.extend(transpose4x4("ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11"))
    for p in range(4):
        e(f"vperm2i128 ymm8, ymm{p}, ymm{4 + p}, 0x20")
        e(f"vperm2i128 ymm9, ymm{p}, ymm{4 + p}, 0x31")
        e(f"vmovdqu ymmword ptr [r8 + {64 * p}], ymm8")
        e(f"vmovdqu ymmword ptr [r8 + {64 * p + 32}], ymm9")
    e("add r8, 256")
    e(f"jmp {nxt_lbl}")

    L.append(f"{t16_lbl}:")
    L.extend(transpose4x4("ymm0", "ymm1", "ymm2", "ymm3", "ymm8", "ymm9", "ymm10", "ymm11"))
    e("vmovdqu ymmword ptr [r8], ymm0")
    e("vmovdqu ymmword ptr [r8 + 32], ymm1")
    e("vmovdqu ymmword ptr [r8 + 64], ymm2")
    e("vmovdqu ymmword ptr [r8 + 96], ymm3")
    e("add r8, 128")

    L.append(f"{nxt_lbl}:")
    e("add rdi, 256")
    e(f"vmovdqa ymm0, ymmword ptr [rsp + {F_TLO}]")
    e(f"vpaddd ymm0, ymm0, ymmword ptr [rsp + {F_STEP}]")
    e(f"vmovdqa ymmword ptr [rsp + {F_TLO}], ymm0")
    e("dec rdx")
    e(f"jnz {g_lbl}")

    e("vzeroupper")
    e("mov rsp, rbp")
    L.append(".cfi_def_cfa_register rsp")
    e("pop r12")
    L.append(".cfi_def_cfa_offset 16")
    L.append(".cfi_restore r12")
    e("pop rbp")
    L.append(".cfi_def_cfa_offset 8")
    L.append(".cfi_restore rbp")
    e("ret")
    L.append(f"{done_lbl}:")
    e("ret")
    L.append(".cfi_endproc")
    L.append(f".size {name}, .-{name}")
    return "\n".join(L)


def emit_avx2_tweak_range0_p9(name):
    """9-lane (8 AVX2 + 1 GPR scalar) hybrid sequential 0 B folded kernel (32 B / 16 B out):
    fn(start_ctr: u64, groups: u64, key: *const u32, flags: u32, out: *mut u8)
       rdi             rsi          rdx              ecx         r8
    Round-0 Cols 1, 2, AND 3 all hoisted once in prologue; zero message adds."""
    lane_perm = [0, 2, 4, 6, 1, 3, 5, 7]
    F_TD = 0       # 4 x 32 = 128 B
    F_TLO = 128    # 32 B
    F_STEP = 160   # 32 B (9)
    F_C123 = 192   # 12 x 32 = 384 B
    F_K0 = 576     # 3 x 32 = 96 B (k0, k4, iv0)
    F_SCR = 672    # 32 B
    F_SC = 704     # 32 B: scalar 32 B folded output
    F_SCD = 736    # 16 B: scalar d0..d3
    F_META = 752   # +0=groups, +8=out, +16=flags, +20=sc_lo
    FRAME = 800

    L = [
        ".p2align 5",
        f".global {name}",
        f".hidden {name}",
        f".type {name}, @function",
        f"{name}:",
        ".cfi_startproc",
    ]
    e = lambda s: L.append(f"    {s}")
    done_lbl = f".L_{name}_done"
    g_lbl = f".L_{name}_grp"

    e("endbr64")
    e("test rsi, rsi")
    e(f"jz {done_lbl}")

    e("push rbp")
    L.append(".cfi_def_cfa_offset 16")
    L.append(".cfi_offset rbp, -16")
    for idx, reg in enumerate(("rbx", "r12", "r13", "r14", "r15"), start=1):
        e(f"push {reg}")
        L.append(f".cfi_def_cfa_offset {16 + 8 * idx}")
        L.append(f".cfi_offset {reg}, {-16 - 8 * idx}")
    e("mov rbp, rsp")
    L.append(".cfi_def_cfa_register rbp")
    e("and rsp, -32")
    e(f"sub rsp, {FRAME}")

    e(f"mov qword ptr [rsp + {F_META + 0}], rsi")
    e(f"mov qword ptr [rsp + {F_META + 8}], r8")
    e(f"mov dword ptr [rsp + {F_META + 16}], ecx")
    e("mov eax, edi")
    e("add eax, 8")
    e(f"mov dword ptr [rsp + {F_META + 20}], eax")

    emit_hoist_r0_col_ymm(L, 1, "rdx", "mov r12, rdi\n    shr r12, 32", [F_C123 + 32 * i for i in range(4)])
    emit_hoist_r0_col_ymm(L, 2, "rdx", "xor r12d, r12d", [F_C123 + 128 + 32 * i for i in range(4)])
    emit_hoist_r0_col_ymm(L, 3, "rdx", "mov r12d, ecx\n    and r12d, 255", [F_C123 + 256 + 32 * i for i in range(4)])
    e("vpbroadcastd ymm0, dword ptr [rdx]")
    e(f"vmovdqa ymmword ptr [rsp + {F_K0}], ymm0")
    e("vpbroadcastd ymm0, dword ptr [rdx + 16]")
    e(f"vmovdqa ymmword ptr [rsp + {F_K0 + 32}], ymm0")
    e(f"mov eax, {IV[0]}")
    e("vmovd xmm0, eax")
    e("vpbroadcastd ymm0, xmm0")
    e(f"vmovdqa ymmword ptr [rsp + {F_K0 + 64}], ymm0")

    for i, off_val in enumerate(lane_perm):
        e(f"mov dword ptr [rsp + {F_TLO + 4 * i}], {off_val}")
    e("vmovd xmm0, edi")
    e("vpbroadcastd ymm0, xmm0")
    e(f"vpaddd ymm0, ymm0, ymmword ptr [rsp + {F_TLO}]")
    e(f"vmovdqa ymmword ptr [rsp + {F_TLO}], ymm0")
    e("mov eax, 9")
    e("vmovd xmm0, eax")
    e("vpbroadcastd ymm0, xmm0")
    e(f"vmovdqa ymmword ptr [rsp + {F_STEP}], ymm0")

    e(f"mov rax, {ROT16_LO}")
    e(f"mov qword ptr [rsp + {F_SCR}], rax")
    e(f"mov rax, {ROT16_HI}")
    e(f"mov qword ptr [rsp + {F_SCR + 8}], rax")
    e(f"vbroadcasti128 ymm13, xmmword ptr [rsp + {F_SCR}]")
    e(f"mov rax, {ROT8_LO}")
    e(f"mov qword ptr [rsp + {F_SCR}], rax")
    e(f"mov rax, {ROT8_HI}")
    e(f"mov qword ptr [rsp + {F_SCR + 8}], rax")
    e(f"vbroadcasti128 ymm14, xmmword ptr [rsp + {F_SCR}]")

    ymm_stream = []
    ye = lambda s: ymm_stream.append(f"    {s}")
    ye(f"vmovdqa ymm0, ymmword ptr [rsp + {F_K0}]")
    ye(f"vmovdqa ymm4, ymmword ptr [rsp + {F_K0 + 32}]")
    ye(f"vmovdqa ymm8, ymmword ptr [rsp + {F_K0 + 64}]")
    ye(f"vmovdqa ymm12, ymmword ptr [rsp + {F_TLO}]")
    ye(f"vmovdqa ymmword ptr [rsp + {F_TD}], ymm12")
    for ci, (r0, r1, r2, d_idx) in enumerate(((1, 5, 9, 1), (2, 6, 10, 2), (3, 7, 11, 3))):
        bc = F_C123 + 128 * ci
        ye(f"vmovdqa ymm{r0}, ymmword ptr [rsp + {bc}]")
        ye(f"vmovdqa ymm{r1}, ymmword ptr [rsp + {bc + 32}]")
        ye(f"vmovdqa ymm{r2}, ymmword ptr [rsp + {bc + 64}]")
        ye(f"vmovdqa ymm12, ymmword ptr [rsp + {bc + 96}]")
        ye(f"vmovdqa ymmword ptr [rsp + {F_TD + 32 * d_idx}], ymm12")
    for r in range(7):
        for quads, base in ((COLS, 0), (DIAGS, 8)):
            active = quads[:1] if (r == 0 and base == 0) else quads
            for ai, bi, ci, di in active:
                a, b, c = f"ymm{ai}", f"ymm{bi}", f"ymm{ci}"
                doff = F_TD + 32 * (di - 12)
                ye(f"vmovdqa ymm12, ymmword ptr [rsp + {doff}]")
                ye(f"vpaddd {a}, {a}, {b}")
                ye(f"vpxor ymm12, ymm12, {a}")
                ye("vpshufb ymm12, ymm12, ymm13")
                ye(f"vpaddd {c}, {c}, ymm12")
                ye(f"vpxor {b}, {b}, {c}")
                ye(f"vpsrld ymm15, {b}, 12")
                ye(f"vpslld {b}, {b}, 20")
                ye(f"vpor {b}, {b}, ymm15")
                ye(f"vpaddd {a}, {a}, {b}")
                ye(f"vpxor ymm12, ymm12, {a}")
                ye("vpshufb ymm12, ymm12, ymm14")
                ye(f"vpaddd {c}, {c}, ymm12")
                ye(f"vmovdqa ymmword ptr [rsp + {doff}], ymm12")
                ye(f"vpxor {b}, {b}, {c}")
                ye(f"vpsrld ymm15, {b}, 7")
                ye(f"vpslld {b}, {b}, 25")
                ye(f"vpor {b}, {b}, ymm15")

    S = ["eax", "ebx", "ecx", "edx", "esi", "edi", "r8d", "r9d", "r10d", "r11d", "r12d", "r13d"]
    DT = "r14d"
    sc_stream = []
    se = lambda s: sc_stream.append(f"    {s}")
    se(f"mov {S[0]}, dword ptr [rsp + {F_K0}]")
    se(f"mov {S[4]}, dword ptr [rsp + {F_K0 + 32}]")
    se(f"mov {S[8]}, dword ptr [rsp + {F_K0 + 64}]")
    se(f"mov {DT}, dword ptr [rsp + {F_META + 20}]")
    se(f"mov dword ptr [rsp + {F_SCD + 0}], {DT}")
    for ci, (r0, r1, r2, d_idx) in enumerate(((1, 5, 9, 1), (2, 6, 10, 2), (3, 7, 11, 3))):
        bc = F_C123 + 128 * ci
        se(f"mov {S[r0]}, dword ptr [rsp + {bc}]")
        se(f"mov {S[r1]}, dword ptr [rsp + {bc + 32}]")
        se(f"mov {S[r2]}, dword ptr [rsp + {bc + 64}]")
        se(f"mov {DT}, dword ptr [rsp + {bc + 96}]")
        se(f"mov dword ptr [rsp + {F_SCD + 4 * d_idx}], {DT}")
    for r in range(7):
        for quads, base in ((COLS, 0), (DIAGS, 8)):
            active = quads[:1] if (r == 0 and base == 0) else quads
            for ai, bi, ci, di in active:
                a, b, c = S[ai], S[bi], S[ci]
                doff = F_SCD + 4 * (di - 12)
                se(f"mov {DT}, dword ptr [rsp + {doff}]")
                se(f"add {a}, {b}")
                se(f"xor {DT}, {a}")
                se(f"ror {DT}, 16")
                se(f"add {c}, {DT}")
                se(f"xor {b}, {c}")
                se(f"ror {b}, 12")
                se(f"add {a}, {b}")
                se(f"xor {DT}, {a}")
                se(f"ror {DT}, 8")
                se(f"add {c}, {DT}")
                se(f"mov dword ptr [rsp + {doff}], {DT}")
                se(f"xor {b}, {c}")
                se(f"ror {b}, 7")
    for i in range(4):
        se(f"xor {S[i]}, {S[8 + i]}")
        se(f"mov dword ptr [rsp + {F_SC + 4 * i}], {S[i]}")
    for i in range(4):
        se(f"xor {S[4 + i]}, dword ptr [rsp + {F_SCD + 4 * i}]")
        se(f"mov dword ptr [rsp + {F_SC + 16 + 4 * i}], {S[4 + i]}")

    L.append(".p2align 5")
    L.append(f"{g_lbl}:")
    L.extend(_interleave(ymm_stream, sc_stream))

    t16_lbl = f".L_{name}_t16"
    nxt_lbl = f".L_{name}_next"
    e(f"mov r8, qword ptr [rsp + {F_META + 8}]")
    for i in range(4):
        e(f"vpxor ymm{i}, ymm{i}, ymm{8 + i}")
    e(f"mov eax, dword ptr [rsp + {F_META + 16}]")
    e("test eax, 256")
    e(f"jnz {t16_lbl}")

    for i in range(4):
        e(f"vpxor ymm{4 + i}, ymm{4 + i}, ymmword ptr [rsp + {F_TD + 32 * i}]")
    L.extend(transpose4x4("ymm0", "ymm1", "ymm2", "ymm3", "ymm8", "ymm9", "ymm10", "ymm11"))
    L.extend(transpose4x4("ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11"))
    for p in range(4):
        e(f"vperm2i128 ymm8, ymm{p}, ymm{4 + p}, 0x20")
        e(f"vperm2i128 ymm9, ymm{p}, ymm{4 + p}, 0x31")
        e(f"vmovdqu ymmword ptr [r8 + {64 * p}], ymm8")
        e(f"vmovdqu ymmword ptr [r8 + {64 * p + 32}], ymm9")
    e(f"vmovdqa ymm0, ymmword ptr [rsp + {F_SC}]")
    e("vmovdqu ymmword ptr [r8 + 256], ymm0")
    e("add r8, 288")
    e(f"jmp {nxt_lbl}")

    L.append(f"{t16_lbl}:")
    L.extend(transpose4x4("ymm0", "ymm1", "ymm2", "ymm3", "ymm8", "ymm9", "ymm10", "ymm11"))
    for p in range(4):
        e(f"vmovdqu ymmword ptr [r8 + {32 * p}], ymm{p}")
    e(f"vmovdqa xmm0, xmmword ptr [rsp + {F_SC}]")
    e("vmovdqu xmmword ptr [r8 + 128], xmm0")
    e("add r8, 144")

    L.append(f"{nxt_lbl}:")
    e(f"mov qword ptr [rsp + {F_META + 8}], r8")
    e(f"vmovdqa ymm0, ymmword ptr [rsp + {F_TLO}]")
    e(f"vpaddd ymm0, ymm0, ymmword ptr [rsp + {F_STEP}]")
    e(f"vmovdqa ymmword ptr [rsp + {F_TLO}], ymm0")
    e(f"mov eax, dword ptr [rsp + {F_META + 20}]")
    e("add eax, 9")
    e(f"mov dword ptr [rsp + {F_META + 20}], eax")
    e(f"mov rsi, qword ptr [rsp + {F_META + 0}]")
    e("dec rsi")
    e(f"mov qword ptr [rsp + {F_META + 0}], rsi")
    e(f"jnz {g_lbl}")

    e("vzeroupper")
    e("mov rsp, rbp")
    L.append(".cfi_def_cfa_register rsp")
    for idx, reg in enumerate(("r15", "r14", "r13", "r12", "rbx")):
        e(f"pop {reg}")
        L.append(f".cfi_def_cfa_offset {48 - 8 * idx}")
        L.append(f".cfi_restore {reg}")
    e("pop rbp")
    L.append(".cfi_def_cfa_offset 8")
    L.append(".cfi_restore rbp")
    e("ret")
    L.append(f"{done_lbl}:")
    e("ret")
    L.append(".cfi_endproc")
    L.append(f".size {name}, .-{name}")
    return "\n".join(L)


def emit_avx2_xof_many(name):
    """8-lane AVX2 extended-output kernel (`blake3_servil_xof_many_avx2`).

    System V x86-64 ABI (6 register arguments, zero stack args):
      rdi: cv        (*const u32, 8 readable u32 chaining-value words)
      rsi: block     (*const u8, 64 readable bytes, arbitrary alignment)
      rdx: len_flags (u64: low byte = block_len 0..=64, byte 1 = flags)
      rcx: counter   (u64: starting block counter; group g lane i uses counter + 8*g + i mod 2^64)
      r8:  groups    (usize: number of 8-block groups; writes 512 * groups bytes)
      r9:  out       (*mut u8, 512 * groups writable bytes)

    All 8 lanes share cv, block, block_len, and flags; counters are computed in
    exact 64-bit arithmetic before entering each 7-round compression so carries
    across 2^32 and wraparound across 2^64 are exact. Each group outputs 8
    contiguous 64-byte XOF blocks (words 0..8 = s[0..8] ^ s[8..16], words 8..16
    = s[8..16] ^ cv[0..8]). Preserves all callee-saved registers and clears upper
    YMM state with vzeroupper before ret.
    """
    XF_MSG = 0       # 16 * 32 = 512 B (broadcast block words 0..15)
    XF_D = 512       # 4 * 32  = 128 B (state row 3: ctr_lo, ctr_hi, blen, flags)
    XF_S8 = 640      # 4 * 32  = 128 B (saved s[8..11] before first 4x4 transpose)
    XF_BLEN = 768    # 32 B (broadcast block_len)
    XF_FLAGS = 800   # 32 B (broadcast flags)
    XF_SCR = 832     # 32 B (scratch for ROT16 / ROT8 setup)
    XF_FRAME = 864   # multiple of 32

    L = [
        f".globl {name}",
        f".hidden {name}",
        f".type {name}, @function",
        ".p2align 6",
        f"{name}:",
        ".cfi_startproc",
    ]
    e = lambda s: L.append(f"    {s}")

    done_lbl = f".L_{name}_done"
    loop_lbl = f".L_{name}_loop"

    e("endbr64")
    e("test r8, r8")
    e(f"jz {done_lbl}")

    e("push rbp")
    L.append(".cfi_def_cfa_offset 16")
    L.append(".cfi_offset rbp, -16")
    e("mov rbp, rsp")
    L.append(".cfi_def_cfa_register rbp")
    e("and rsp, -32")
    e(f"sub rsp, {XF_FRAME}")

    # Build ROT16 (ymm13) and ROT8 (ymm14) once; preserved across all groups.
    e(f"movabs rax, {ROT16_LO}")
    e(f"mov qword ptr [rsp + {XF_SCR}], rax")
    e(f"mov qword ptr [rsp + {XF_SCR + 16}], rax")
    e(f"movabs rax, {ROT16_HI}")
    e(f"mov qword ptr [rsp + {XF_SCR + 8}], rax")
    e(f"mov qword ptr [rsp + {XF_SCR + 24}], rax")
    e(f"vmovdqa ymm13, ymmword ptr [rsp + {XF_SCR}]")

    e(f"movabs rax, {ROT8_LO}")
    e(f"mov qword ptr [rsp + {XF_SCR}], rax")
    e(f"mov qword ptr [rsp + {XF_SCR + 16}], rax")
    e(f"movabs rax, {ROT8_HI}")
    e(f"mov qword ptr [rsp + {XF_SCR + 8}], rax")
    e(f"mov qword ptr [rsp + {XF_SCR + 24}], rax")
    e(f"vmovdqa ymm14, ymmword ptr [rsp + {XF_SCR}]")

    # Broadcast all 16 message words once before the group loop.
    for w in range(16):
        e(f"vpbroadcastd ymm0, dword ptr [rsi + {4 * w}]")
        e(f"vmovdqa ymmword ptr [rsp + {XF_MSG + 32 * w}], ymm0")

    # Broadcast block_len (rdx & 0xff) and flags ((rdx >> 8) & 0xff) once.
    e("mov eax, edx")
    e("and eax, 0xff")
    e("vmovd xmm0, eax")
    e("vpbroadcastd ymm0, xmm0")
    e(f"vmovdqa ymmword ptr [rsp + {XF_BLEN}], ymm0")

    e("mov eax, edx")
    e("shr eax, 8")
    e("and eax, 0xff")
    e("vmovd xmm0, eax")
    e("vpbroadcastd ymm0, xmm0")
    e(f"vmovdqa ymmword ptr [rsp + {XF_FLAGS}], ymm0")

    L.append(f"{loop_lbl}:")
    # Load chaining value into ymm0..ymm7 and IV[0..3] into ymm8..ymm11.
    for i in range(8):
        e(f"vpbroadcastd ymm{i}, dword ptr [rdi + {4 * i}]")
    for i in range(4):
        e(f"mov eax, {IV[i]}")
        e("vmovd xmm12, eax")
        e(f"vpbroadcastd ymm{8 + i}, xmm12")

    # Exact 64-bit counters (counter + 0..7 mod 2^64) into state[12] (lo) and state[13] (hi).
    for i in range(8):
        e(f"mov dword ptr [rsp + {XF_D + 4 * i}], ecx")
        e("mov rax, rcx")
        e("shr rax, 32")
        e(f"mov dword ptr [rsp + {XF_D + 32 + 4 * i}], eax")
        e("add rcx, 1")

    # Reload block_len and flags into state[14] and state[15].
    e(f"vmovdqa ymm12, ymmword ptr [rsp + {XF_BLEN}]")
    e(f"vmovdqa ymmword ptr [rsp + {XF_D + 64}], ymm12")
    e(f"vmovdqa ymm12, ymmword ptr [rsp + {XF_FLAGS}]")
    e(f"vmovdqa ymmword ptr [rsp + {XF_D + 96}], ymm12")

    # 7 full BLAKE3 rounds.
    for r in range(7):
        sched = SCHEDULE[r]
        for quads, base in ((COLS, 0), (DIAGS, 8)):
            for (ai, bi, ci, di), k in zip(quads, range(0, 8, 2)):
                a, b, c = f"ymm{ai}", f"ymm{bi}", f"ymm{ci}"
                doff = XF_D + 32 * (di - 12)
                mx, my = sched[base + k], sched[base + k + 1]
                e(f"vmovdqa ymm12, ymmword ptr [rsp + {doff}]")
                e(f"vpaddd {a}, {a}, ymmword ptr [rsp + {XF_MSG + 32 * mx}]")
                e(f"vpaddd {a}, {a}, {b}")
                e(f"vpxor ymm12, ymm12, {a}")
                e("vpshufb ymm12, ymm12, ymm13")
                e(f"vpaddd {c}, {c}, ymm12")
                e(f"vpxor {b}, {b}, {c}")
                e(f"vpsrld ymm15, {b}, 12")
                e(f"vpslld {b}, {b}, 20")
                e(f"vpor {b}, {b}, ymm15")
                e(f"vpaddd {a}, {a}, ymmword ptr [rsp + {XF_MSG + 32 * my}]")
                e(f"vpaddd {a}, {a}, {b}")
                e(f"vpxor ymm12, ymm12, {a}")
                e("vpshufb ymm12, ymm12, ymm14")
                e(f"vpaddd {c}, {c}, ymm12")
                e(f"vmovdqa ymmword ptr [rsp + {doff}], ymm12")
                e(f"vpxor {b}, {b}, {c}")
                e(f"vpsrld ymm15, {b}, 7")
                e(f"vpslld {b}, {b}, 25")
                e(f"vpor {b}, {b}, ymm15")

    # Save s[8..11] before transpose4x4 reuses ymm8..ymm11.
    for i in range(4):
        e(f"vmovdqa ymmword ptr [rsp + {XF_S8 + 32 * i}], ymm{8 + i}")

    # Lower 32 B of each block: s[0..8] ^ s[8..16].
    for i in range(4):
        e(f"vpxor ymm{i}, ymm{i}, ymm{8 + i}")
    for i in range(4):
        e(f"vpxor ymm{4 + i}, ymm{4 + i}, ymmword ptr [rsp + {XF_D + 32 * i}]")
    L.extend(transpose4x4("ymm0", "ymm1", "ymm2", "ymm3", "ymm8", "ymm9", "ymm10", "ymm11"))
    L.extend(transpose4x4("ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11"))
    for p in range(4):
        e(f"vperm2i128 ymm8, ymm{p}, ymm{4 + p}, 0x20")
        e(f"vperm2i128 ymm9, ymm{p}, ymm{4 + p}, 0x31")
        e(f"vmovdqu ymmword ptr [r9 + {64 * p}], ymm8")
        e(f"vmovdqu ymmword ptr [r9 + {64 * (p + 4)}], ymm9")

    # Upper 32 B of each block: s[8..16] ^ cv[0..8].
    for i in range(4):
        e(f"vpbroadcastd ymm12, dword ptr [rdi + {4 * i}]")
        e(f"vpxor ymm{i}, ymm12, ymmword ptr [rsp + {XF_S8 + 32 * i}]")
    for i in range(4):
        e(f"vpbroadcastd ymm12, dword ptr [rdi + {4 * (4 + i)}]")
        e(f"vpxor ymm{4 + i}, ymm12, ymmword ptr [rsp + {XF_D + 32 * i}]")
    L.extend(transpose4x4("ymm0", "ymm1", "ymm2", "ymm3", "ymm8", "ymm9", "ymm10", "ymm11"))
    L.extend(transpose4x4("ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11"))
    for p in range(4):
        e(f"vperm2i128 ymm8, ymm{p}, ymm{4 + p}, 0x20")
        e(f"vperm2i128 ymm9, ymm{p}, ymm{4 + p}, 0x31")
        e(f"vmovdqu ymmword ptr [r9 + {64 * p + 32}], ymm8")
        e(f"vmovdqu ymmword ptr [r9 + {64 * (p + 4) + 32}], ymm9")

    e("add r9, 512")
    e("dec r8")
    e(f"jnz {loop_lbl}")

    e("vzeroupper")
    e("mov rsp, rbp")
    L.append(".cfi_def_cfa_register rsp")
    e("pop rbp")
    L.append(".cfi_def_cfa_offset 8")
    L.append(".cfi_restore rbp")
    e("ret")
    L.append(f"{done_lbl}:")
    e("ret")
    L.append(".cfi_endproc")
    L.append(f".size {name}, .-{name}")
    return "\n".join(L)




def emit_avx512_tweak_merkle16(name):
    """16-lane AVX-512 register-resident fused binary Merkle forest walker (e.g. BLINCS FORS 16 x 11):
    fn(args: *const MerkleBatchArgs, groups: u64)
       rdi                           rsi
    MerkleBatchArgs (80 B):
      +0  records: *const u8           (each record starts with 16B leaf/seed followed by height*16B siblings)
      +8  indices: *const u32          (per-lane leaf index u32)
      +16 leaf_counters: *const u64    (NULL -> skip leaf hash; else 16B leaf hashed at leaf_counters[i])
      +24 node_base_ctrs: *const u64   (per-lane h=0, u=0 node counter; caller guarantees no u32 wrap across height)
      +32 key: *const u32              (8-word key CV)
      +40 out: *mut u8                 (16-byte output root per lane)
      +48 record_stride_bytes: u64
      +56 height: u64
      +64 level_stride: u64            (low 32 bits added to node_base_ctr per level)
      +72 flags: u64                   (low 8 bits = root_flags)"""
    lane_perm = [0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15]
    F_KIV = 0      # 12 x 64 = 768 B (key[0..7] + IV[0..3])
    F_IDX = 768    # 64 B (permuted 16 u32 indices)
    F_META = 832   # +0=records, +8=indices, +16=leaf_ctrs, +24=node_ctrs, +32=out, +40=stride, +48=height, +56=groups, +64=flags, +72=level_stride
    FRAME = 960

    L = [
        ".p2align 6",
        f".global {name}",
        f".hidden {name}",
        f".type {name}, @function",
        f"{name}:",
        ".cfi_startproc",
    ]
    e = lambda s: L.append(f"    {s}")
    done_lbl = f".L_{name}_done"
    grp_lbl = f".L_{name}_grp"
    noleaf_lbl = f".L_{name}_noleaf"
    hlp_lbl = f".L_{name}_h"
    hdone_lbl = f".L_{name}_hdone"

    e("endbr64")
    e("test rsi, rsi")
    e(f"jz {done_lbl}")

    e("push rbp")
    L.append(".cfi_def_cfa_offset 16")
    L.append(".cfi_offset rbp, -16")
    for idx, reg in enumerate(("rbx", "r12", "r13", "r14", "r15"), start=1):
        e(f"push {reg}")
        L.append(f".cfi_def_cfa_offset {16 + 8 * idx}")
        L.append(f".cfi_offset {reg}, {-16 - 8 * idx}")
    e("mov rbp, rsp")
    L.append(".cfi_def_cfa_register rbp")
    e("and rsp, -64")
    e(f"sub rsp, {FRAME}")

    # Copy MerkleBatchArgs into local meta & broadcast key + IV once!
    e("mov rax, qword ptr [rdi + 0]")
    e(f"mov qword ptr [rsp + {F_META + 0}], rax")
    e("mov rax, qword ptr [rdi + 8]")
    e(f"mov qword ptr [rsp + {F_META + 8}], rax")
    e("mov rax, qword ptr [rdi + 16]")
    e(f"mov qword ptr [rsp + {F_META + 16}], rax")
    e("mov rax, qword ptr [rdi + 24]")
    e(f"mov qword ptr [rsp + {F_META + 24}], rax")
    e("mov rax, qword ptr [rdi + 40]")
    e(f"mov qword ptr [rsp + {F_META + 32}], rax")
    e("mov rax, qword ptr [rdi + 48]")
    e(f"mov qword ptr [rsp + {F_META + 40}], rax")
    e("mov rax, qword ptr [rdi + 56]")
    e(f"mov qword ptr [rsp + {F_META + 48}], rax")
    e(f"mov qword ptr [rsp + {F_META + 56}], rsi")
    e("mov eax, dword ptr [rdi + 72]")
    e("and eax, 255")
    e(f"mov dword ptr [rsp + {F_META + 64}], eax")
    e("vpbroadcastd zmm31, eax")
    e("mov eax, dword ptr [rdi + 64]")
    e("vpbroadcastd zmm27, eax")
    e("mov eax, 1")
    e("vpbroadcastd zmm28, eax")
    e("vpxord zmm29, zmm29, zmm29")
    e("mov eax, 32")
    e("vpbroadcastd zmm30, eax")

    e("mov rdx, qword ptr [rdi + 32]")
    for i in range(8):
        e(f"vpbroadcastd zmm0, dword ptr [rdx + {4 * i}]")
        e(f"vmovdqa32 zmmword ptr [rsp + {F_KIV + 64 * i}], zmm0")
    for i in range(4):
        e(f"mov eax, {IV[i]}")
        e("vpbroadcastd zmm0, eax")
        e(f"vmovdqa32 zmmword ptr [rsp + {F_KIV + 64 * (8 + i)}], zmm0")

    def emit_load_strided16(base_reg, stride_reg, dst_base):
        """Load 16 16-byte chunks at [base_reg + i*stride_reg] into zmm{dst_base..dst_base+3}
        in 4x4 transposed form using zmm8..9 and zmm20..23 as temps; advances base_reg by 16*stride_reg."""
        for p_idx in range(4):
            e(f"vmovdqu xmm8, xmmword ptr [{base_reg}]")
            e(f"add {base_reg}, {stride_reg}")
            e(f"vinserti128 ymm8, ymm8, xmmword ptr [{base_reg}], 1")
            e(f"add {base_reg}, {stride_reg}")
            e(f"vmovdqu xmm9, xmmword ptr [{base_reg}]")
            e(f"add {base_reg}, {stride_reg}")
            e(f"vinserti128 ymm9, ymm9, xmmword ptr [{base_reg}], 1")
            e(f"add {base_reg}, {stride_reg}")
            e(f"vinserti64x4 zmm{dst_base + p_idx}, zmm8, ymm9, 1")
        L.extend(transpose4x4(
            f"zmm{dst_base}", f"zmm{dst_base + 1}", f"zmm{dst_base + 2}", f"zmm{dst_base + 3}",
            "zmm20", "zmm21", "zmm22", "zmm23",
        ))

    L.append(".p2align 5")
    L.append(f"{grp_lbl}:")
    e(f"mov rbx, qword ptr [rsp + {F_META + 0}]")   # group records base
    e(f"mov r12, qword ptr [rsp + {F_META + 40}]")  # record_stride_bytes

    # 1. Load 16 leaf seeds / height-0 nodes into zmm16..19 (transposed!).
    e("mov rax, rbx")
    emit_load_strided16("rax", "r12", 16)
    e(f"mov qword ptr [rsp + {F_META + 0}], rax")   # save next group's records base!

    # 2. Optional leaf hash (16-byte input -> 16-byte leaf) if leaf_counters != NULL.
    e(f"mov r9, qword ptr [rsp + {F_META + 16}]")
    e("test r9, r9")
    e(f"jz {noleaf_lbl}")
    emit_avx512_load_counters(L, "zmm12", "zmm13", "zmm14", "zmm15", 0)
    e("add r9, 128")
    e(f"mov qword ptr [rsp + {F_META + 16}], r9")
    for i in range(12):
        e(f"vmovdqa32 zmm{i}, zmmword ptr [rsp + {F_KIV + 64 * i}]")
    e("mov eax, 16")
    e("vpbroadcastd zmm14, eax")
    e("vmovdqa32 zmm15, zmm31")
    for r in range(7):
        sched = SCHEDULE[r]
        for quads, base in ((COLS, 0), (DIAGS, 8)):
            cols = [(f"zmm{ai}", f"zmm{bi}", f"zmm{ci}", f"zmm{di}", sched[base + k], sched[base + k + 1])
                    for (ai, bi, ci, di), k in zip(quads, range(0, 8, 2))]
            for a, _, _, _, mx, _ in cols:
                if mx < 4:
                    e(f"vpaddd {a}, {a}, zmm{16 + mx}")
            for a, b, _, _, _, _ in cols:
                e(f"vpaddd {a}, {a}, {b}")
            for a, _, _, d, _, _ in cols:
                e(f"vpxord {d}, {d}, {a}")
            for _, _, _, d, _, _ in cols:
                e(f"vprord {d}, {d}, 16")
            for _, _, c, d, _, _ in cols:
                e(f"vpaddd {c}, {c}, {d}")
            for _, b, c, _, _, _ in cols:
                e(f"vpxord {b}, {b}, {c}")
            for _, b, _, _, _, _ in cols:
                e(f"vprord {b}, {b}, 12")
            for a, _, _, _, _, my in cols:
                if my < 4:
                    e(f"vpaddd {a}, {a}, zmm{16 + my}")
            for a, b, _, _, _, _ in cols:
                e(f"vpaddd {a}, {a}, {b}")
            for a, _, _, d, _, _ in cols:
                e(f"vpxord {d}, {d}, {a}")
            for _, _, _, d, _, _ in cols:
                e(f"vprord {d}, {d}, 8")
            for _, _, c, d, _, _ in cols:
                e(f"vpaddd {c}, {c}, {d}")
            for _, b, c, _, _, _ in cols:
                e(f"vpxord {b}, {b}, {c}")
            for _, b, _, _, _, _ in cols:
                e(f"vprord {b}, {b}, 7")
    for i in range(4):
        e(f"vpxord zmm{16 + i}, zmm{i}, zmm{8 + i}")

    L.append(f"{noleaf_lbl}:")
    e(f"mov r13, qword ptr [rsp + {F_META + 48}]")  # height
    e("test r13, r13")
    e(f"jz {hdone_lbl}")

    # Load 16 indices into zmm24 in AVX-512 4x4 lane order.
    e(f"mov r10, qword ptr [rsp + {F_META + 8}]")
    for pos, lane in enumerate(lane_perm):
        e(f"mov eax, dword ptr [r10 + {4 * lane}]")
        e(f"mov dword ptr [rsp + {F_IDX + 4 * pos}], eax")
    e("add r10, 64")
    e(f"mov qword ptr [rsp + {F_META + 8}], r10")
    e(f"vmovdqa32 zmm24, zmmword ptr [rsp + {F_IDX}]")

    # Load 16 node_base_ctrs into zmm25 (base_lo) and zmm26 (t_hi).
    e(f"mov r9, qword ptr [rsp + {F_META + 24}]")
    emit_avx512_load_counters(L, "zmm25", "zmm26", "zmm20", "zmm21", 0)
    e("add r9, 128")
    e(f"mov qword ptr [rsp + {F_META + 24}], r9")

    e("add rbx, 16")  # sibling 0 sits at record + 16

    L.append(".p2align 5")
    L.append(f"{hlp_lbl}:")
    # Load 16 siblings at [rbx + i*r12] into zmm0..3 (transposed!).
    e("mov rax, rbx")
    emit_load_strided16("rax", "r12", 0)
    e("add rbx, 16")

    # Branchless (cur, sib) swap via bit = idx & 1, mask = 0 - bit.
    # Keep all 8 message words in zmm16..zmm23 (zero stack spills across all 7 rounds).
    e("vpandd zmm4, zmm24, zmm28")
    e("vpsubd zmm4, zmm29, zmm4")
    e("vpsrld zmm24, zmm24, 1")
    for w in range(4):
        e(f"vpxord zmm5, zmm{16 + w}, zmm{w}")
        e("vpandd zmm5, zmm5, zmm4")
        e(f"vpxord zmm{16 + w}, zmm{16 + w}, zmm5")
        e(f"vpxord zmm{20 + w}, zmm{w}, zmm5")

    # Counter: t_lo = base_lo + idx; base_lo += level_stride.
    e("vpaddd zmm12, zmm25, zmm24")
    e("vpaddd zmm25, zmm25, zmm27")
    e("vmovdqa32 zmm13, zmm26")
    e("vmovdqa32 zmm14, zmm30")
    e("vmovdqa32 zmm15, zmm31")
    for i in range(12):
        e(f"vmovdqa32 zmm{i}, zmmword ptr [rsp + {F_KIV + 64 * i}]")

    for r in range(7):
        sched = SCHEDULE[r]
        for quads, base in ((COLS, 0), (DIAGS, 8)):
            cols = [(f"zmm{ai}", f"zmm{bi}", f"zmm{ci}", f"zmm{di}", sched[base + k], sched[base + k + 1])
                    for (ai, bi, ci, di), k in zip(quads, range(0, 8, 2))]
            for a, _, _, _, mx, _ in cols:
                if mx < 8:
                    e(f"vpaddd {a}, {a}, zmm{16 + mx}")
            for a, b, _, _, _, _ in cols:
                e(f"vpaddd {a}, {a}, {b}")
            for a, _, _, d, _, _ in cols:
                e(f"vpxord {d}, {d}, {a}")
            for _, _, _, d, _, _ in cols:
                e(f"vprord {d}, {d}, 16")
            for _, _, c, d, _, _ in cols:
                e(f"vpaddd {c}, {c}, {d}")
            for _, b, c, _, _, _ in cols:
                e(f"vpxord {b}, {b}, {c}")
            for _, b, _, _, _, _ in cols:
                e(f"vprord {b}, {b}, 12")
            for a, _, _, _, _, my in cols:
                if my < 8:
                    e(f"vpaddd {a}, {a}, zmm{16 + my}")
            for a, b, _, _, _, _ in cols:
                e(f"vpaddd {a}, {a}, {b}")
            for a, _, _, d, _, _ in cols:
                e(f"vpxord {d}, {d}, {a}")
            for _, _, _, d, _, _ in cols:
                e(f"vprord {d}, {d}, 8")
            for _, _, c, d, _, _ in cols:
                e(f"vpaddd {c}, {c}, {d}")
            for _, b, c, _, _, _ in cols:
                e(f"vpxord {b}, {b}, {c}")
            for _, b, _, _, _, _ in cols:
                e(f"vprord {b}, {b}, 7")
    for i in range(4):
        e(f"vpxord zmm{16 + i}, zmm{i}, zmm{8 + i}")

    e("dec r13")
    e(f"jnz {hlp_lbl}")

    L.append(f"{hdone_lbl}:")
    # Advance indices/node_base_ctrs even when height == 0 (for multi-group height==0 calls).
    e(f"mov r13, qword ptr [rsp + {F_META + 48}]")
    e("test r13, r13")
    hskip_lbl = f".L_{name}_hskip"
    e(f"jnz {hskip_lbl}")
    e(f"mov r10, qword ptr [rsp + {F_META + 8}]")
    e("add r10, 64")
    e(f"mov qword ptr [rsp + {F_META + 8}], r10")
    e(f"mov r9, qword ptr [rsp + {F_META + 24}]")
    e("add r9, 128")
    e(f"mov qword ptr [rsp + {F_META + 24}], r9")
    L.append(f"{hskip_lbl}:")

    # Transpose final cur zmm16..19 once and store 16 x 16B = 256 B to out!
    L.extend(transpose4x4("zmm16", "zmm17", "zmm18", "zmm19", "zmm20", "zmm21", "zmm22", "zmm23"))
    e(f"mov r8, qword ptr [rsp + {F_META + 32}]")
    e("vmovdqu32 zmmword ptr [r8], zmm16")
    e("vmovdqu32 zmmword ptr [r8 + 64], zmm17")
    e("vmovdqu32 zmmword ptr [r8 + 128], zmm18")
    e("vmovdqu32 zmmword ptr [r8 + 192], zmm19")
    e("add r8, 256")
    e(f"mov qword ptr [rsp + {F_META + 32}], r8")

    e(f"mov rsi, qword ptr [rsp + {F_META + 56}]")
    e("dec rsi")
    e(f"mov qword ptr [rsp + {F_META + 56}], rsi")
    e(f"jnz {grp_lbl}")

    e("vzeroupper")
    e("mov rsp, rbp")
    L.append(".cfi_def_cfa_register rsp")
    for idx, reg in enumerate(("r15", "r14", "r13", "r12", "rbx")):
        e(f"pop {reg}")
        L.append(f".cfi_def_cfa_offset {48 - 8 * idx}")
        L.append(f".cfi_restore {reg}")
    e("pop rbp")
    L.append(".cfi_def_cfa_offset 8")
    L.append(".cfi_restore rbp")
    e("ret")
    L.append(f"{done_lbl}:")
    e("ret")
    L.append(".cfi_endproc")
    L.append(f".size {name}, .-{name}")
    return "\n".join(L)


def emit_avx2_tweak_merkle8(name):
    """8-lane AVX2 register-resident fused binary Merkle forest walker (same MerkleBatchArgs ABI):
    fn(args: *const MerkleBatchArgs, groups: u64)"""
    lane_perm = [0, 2, 4, 6, 1, 3, 5, 7]
    F_KIV = 0      # 12 x 32 = 384 B
    F_M = 384      # 8 x 32 = 256 B
    F_CUR = 640    # 4 x 32 = 128 B (running transposed cur[0..3])
    F_TD = 768     # 4 x 32 = 128 B
    F_IDX = 896    # 32 B
    F_BLO = 928    # 32 B (base_lo)
    F_THI = 960    # 32 B (t_hi)
    F_LSTR = 992   # 32 B (level_stride_lo)
    F_ONE = 1024   # 32 B (1)
    F_FLG = 1056   # 32 B (flags_u8)
    F_BL32 = 1088  # 32 B (32)
    F_BL16 = 1120  # 32 B (16)
    F_META = 1152  # +0=records, +8=indices, +16=leaf_ctrs, +24=node_ctrs, +32=out, +40=stride, +48=height, +56=groups
    FRAME = 1248

    L = [
        ".p2align 5",
        f".global {name}",
        f".hidden {name}",
        f".type {name}, @function",
        f"{name}:",
        ".cfi_startproc",
    ]
    e = lambda s: L.append(f"    {s}")
    done_lbl = f".L_{name}_done"
    grp_lbl = f".L_{name}_grp"
    noleaf_lbl = f".L_{name}_noleaf"
    hlp_lbl = f".L_{name}_h"
    hdone_lbl = f".L_{name}_hdone"
    hskip_lbl = f".L_{name}_hskip"

    e("endbr64")
    e("test rsi, rsi")
    e(f"jz {done_lbl}")

    e("push rbp")
    L.append(".cfi_def_cfa_offset 16")
    L.append(".cfi_offset rbp, -16")
    for idx, reg in enumerate(("rbx", "r12", "r13", "r14", "r15"), start=1):
        e(f"push {reg}")
        L.append(f".cfi_def_cfa_offset {16 + 8 * idx}")
        L.append(f".cfi_offset {reg}, {-16 - 8 * idx}")
    e("mov rbp, rsp")
    L.append(".cfi_def_cfa_register rbp")
    e("and rsp, -32")
    e(f"sub rsp, {FRAME}")

    for off, moff in ((0, 0), (8, 8), (16, 16), (24, 24), (40, 32), (48, 40), (56, 48)):
        e(f"mov rax, qword ptr [rdi + {off}]")
        e(f"mov qword ptr [rsp + {F_META + moff}], rax")
    e(f"mov qword ptr [rsp + {F_META + 56}], rsi")

    # Rotate constants in ymm13 (rot16) and ymm14 (rot8).
    e(f"mov rax, {ROT16_LO}")
    e(f"mov qword ptr [rsp + {F_TD}], rax")
    e(f"mov rax, {ROT16_HI}")
    e(f"mov qword ptr [rsp + {F_TD + 8}], rax")
    e(f"vbroadcasti128 ymm13, xmmword ptr [rsp + {F_TD}]")
    e(f"mov rax, {ROT8_LO}")
    e(f"mov qword ptr [rsp + {F_TD}], rax")
    e(f"mov rax, {ROT8_HI}")
    e(f"mov qword ptr [rsp + {F_TD + 8}], rax")
    e(f"vbroadcasti128 ymm14, xmmword ptr [rsp + {F_TD}]")

    e("mov rdx, qword ptr [rdi + 32]")
    for i in range(8):
        e(f"vpbroadcastd ymm0, dword ptr [rdx + {4 * i}]")
        e(f"vmovdqa ymmword ptr [rsp + {F_KIV + 32 * i}], ymm0")
    for i in range(4):
        e(f"mov eax, {IV[i]}")
        e("vmovd xmm0, eax")
        e("vpbroadcastd ymm0, xmm0")
        e(f"vmovdqa ymmword ptr [rsp + {F_KIV + 32 * (8 + i)}], ymm0")
    e("mov eax, dword ptr [rdi + 64]")
    e("vmovd xmm0, eax")
    e("vpbroadcastd ymm0, xmm0")
    e(f"vmovdqa ymmword ptr [rsp + {F_LSTR}], ymm0")
    e("mov eax, 1")
    e("vmovd xmm0, eax")
    e("vpbroadcastd ymm0, xmm0")
    e(f"vmovdqa ymmword ptr [rsp + {F_ONE}], ymm0")
    e("mov eax, dword ptr [rdi + 72]")
    e("and eax, 255")
    e("vmovd xmm0, eax")
    e("vpbroadcastd ymm0, xmm0")
    e(f"vmovdqa ymmword ptr [rsp + {F_FLG}], ymm0")
    e("mov eax, 32")
    e("vmovd xmm0, eax")
    e("vpbroadcastd ymm0, xmm0")
    e(f"vmovdqa ymmword ptr [rsp + {F_BL32}], ymm0")
    e("mov eax, 16")
    e("vmovd xmm0, eax")
    e("vpbroadcastd ymm0, xmm0")
    e(f"vmovdqa ymmword ptr [rsp + {F_BL16}], ymm0")

    def emit_load_strided8(base_reg, stride_reg, dst_off):
        """Load 8 16-byte chunks at [base_reg + i*stride_reg] transposed into [rsp + dst_off + 32*0..3]."""
        for p_idx in range(4):
            e(f"vmovdqu xmm{p_idx}, xmmword ptr [{base_reg}]")
            e(f"add {base_reg}, {stride_reg}")
            e(f"vinserti128 ymm{p_idx}, ymm{p_idx}, xmmword ptr [{base_reg}], 1")
            e(f"add {base_reg}, {stride_reg}")
        L.extend(transpose4x4("ymm0", "ymm1", "ymm2", "ymm3", "ymm8", "ymm9", "ymm10", "ymm11"))
        for i in range(4):
            e(f"vmovdqa ymmword ptr [rsp + {dst_off + 32 * i}], ymm{i}")

    def emit_load_ctrs8(ptr_reg, lo_off, hi_off):
        e(f"vmovdqu ymm0, ymmword ptr [{ptr_reg}]")
        e(f"vmovdqu ymm1, ymmword ptr [{ptr_reg} + 32]")
        e("vshufps ymm2, ymm0, ymm1, 0x88")
        e("vshufps ymm3, ymm0, ymm1, 0xdd")
        e("vperm2i128 ymm0, ymm2, ymm3, 0x20")
        e("vperm2i128 ymm1, ymm2, ymm3, 0x31")
        e("vpunpckldq ymm2, ymm0, ymm1")
        e("vpunpckhdq ymm3, ymm0, ymm1")
        e("vpunpcklqdq ymm0, ymm2, ymm3")
        e("vpunpckhqdq ymm1, ymm2, ymm3")
        e("vperm2i128 ymm2, ymm0, ymm1, 0x20")
        e("vperm2i128 ymm3, ymm0, ymm1, 0x31")
        e(f"vmovdqa ymmword ptr [rsp + {lo_off}], ymm2")
        e(f"vmovdqa ymmword ptr [rsp + {hi_off}], ymm3")

    def emit_avx2_rounds(nwords, m_off):
        for r in range(7):
            sched = SCHEDULE[r]
            for quads, base in ((COLS, 0), (DIAGS, 8)):
                for (ai, bi, ci, di), k in zip(quads, range(0, 8, 2)):
                    a, b, c = f"ymm{ai}", f"ymm{bi}", f"ymm{ci}"
                    doff = F_TD + 32 * (di - 12)
                    mx, my = sched[base + k], sched[base + k + 1]
                    e(f"vmovdqa ymm12, ymmword ptr [rsp + {doff}]")
                    if mx < nwords:
                        e(f"vpaddd {a}, {a}, ymmword ptr [rsp + {m_off + 32 * mx}]")
                    e(f"vpaddd {a}, {a}, {b}")
                    e(f"vpxor ymm12, ymm12, {a}")
                    e("vpshufb ymm12, ymm12, ymm13")
                    e(f"vpaddd {c}, {c}, ymm12")
                    e(f"vpxor {b}, {b}, {c}")
                    e(f"vpsrld ymm15, {b}, 12")
                    e(f"vpslld {b}, {b}, 20")
                    e(f"vpor {b}, {b}, ymm15")
                    if my < nwords:
                        e(f"vpaddd {a}, {a}, ymmword ptr [rsp + {m_off + 32 * my}]")
                    e(f"vpaddd {a}, {a}, {b}")
                    e(f"vpxor ymm12, ymm12, {a}")
                    e("vpshufb ymm12, ymm12, ymm14")
                    e(f"vpaddd {c}, {c}, ymm12")
                    e(f"vmovdqa ymmword ptr [rsp + {doff}], ymm12")
                    e(f"vpxor {b}, {b}, {c}")
                    e(f"vpsrld ymm15, {b}, 7")
                    e(f"vpslld {b}, {b}, 25")
                    e(f"vpor {b}, {b}, ymm15")

    L.append(".p2align 5")
    L.append(f"{grp_lbl}:")
    e(f"mov rbx, qword ptr [rsp + {F_META + 0}]")
    e(f"mov r12, qword ptr [rsp + {F_META + 40}]")

    # 1. Load 8 leaves into [F_CUR] (transposed).
    e("mov rax, rbx")
    emit_load_strided8("rax", "r12", F_CUR)
    e(f"mov qword ptr [rsp + {F_META + 0}], rax")

    # 2. Optional leaf hash (16-byte input).
    e(f"mov r9, qword ptr [rsp + {F_META + 16}]")
    e("test r9, r9")
    e(f"jz {noleaf_lbl}")
    emit_load_ctrs8("r9", F_TD, F_TD + 32)
    e("add r9, 64")
    e(f"mov qword ptr [rsp + {F_META + 16}], r9")
    e(f"vmovdqa ymm0, ymmword ptr [rsp + {F_BL16}]")
    e(f"vmovdqa ymmword ptr [rsp + {F_TD + 64}], ymm0")
    e(f"vmovdqa ymm0, ymmword ptr [rsp + {F_FLG}]")
    e(f"vmovdqa ymmword ptr [rsp + {F_TD + 96}], ymm0")
    for i in range(12):
        e(f"vmovdqa ymm{i}, ymmword ptr [rsp + {F_KIV + 32 * i}]")
    emit_avx2_rounds(4, F_CUR)
    for i in range(4):
        e(f"vpxor ymm{i}, ymm{i}, ymm{8 + i}")
        e(f"vmovdqa ymmword ptr [rsp + {F_CUR + 32 * i}], ymm{i}")

    L.append(f"{noleaf_lbl}:")
    e(f"mov r13, qword ptr [rsp + {F_META + 48}]")
    e("test r13, r13")
    e(f"jz {hdone_lbl}")

    e(f"mov r10, qword ptr [rsp + {F_META + 8}]")
    for pos, lane in enumerate(lane_perm):
        e(f"mov eax, dword ptr [r10 + {4 * lane}]")
        e(f"mov dword ptr [rsp + {F_IDX + 4 * pos}], eax")
    e("add r10, 32")
    e(f"mov qword ptr [rsp + {F_META + 8}], r10")

    e(f"mov r9, qword ptr [rsp + {F_META + 24}]")
    emit_load_ctrs8("r9", F_BLO, F_THI)
    e("add r9, 64")
    e(f"mov qword ptr [rsp + {F_META + 24}], r9")

    e("add rbx, 16")

    L.append(".p2align 5")
    L.append(f"{hlp_lbl}:")
    e("mov rax, rbx")
    emit_load_strided8("rax", "r12", F_M)
    e("add rbx, 16")

    # Branchless swap of cur ([F_CUR]) and sib ([F_M]) into [F_M + 0..3] (left) and [F_M + 4..7] (right).
    e(f"vmovdqa ymm4, ymmword ptr [rsp + {F_IDX}]")
    e(f"vpand ymm5, ymm4, ymmword ptr [rsp + {F_ONE}]")
    e("vpxor ymm6, ymm6, ymm6")
    e("vpsubd ymm5, ymm6, ymm5")
    e("vpsrld ymm4, ymm4, 1")
    e(f"vmovdqa ymmword ptr [rsp + {F_IDX}], ymm4")
    for w in range(4):
        e(f"vmovdqa ymm0, ymmword ptr [rsp + {F_CUR + 32 * w}]")
        e(f"vmovdqa ymm1, ymmword ptr [rsp + {F_M + 32 * w}]")
        e("vpxor ymm2, ymm0, ymm1")
        e("vpand ymm2, ymm2, ymm5")
        e("vpxor ymm0, ymm0, ymm2")
        e("vpxor ymm1, ymm1, ymm2")
        e(f"vmovdqa ymmword ptr [rsp + {F_M + 32 * w}], ymm0")
        e(f"vmovdqa ymmword ptr [rsp + {F_M + 32 * (4 + w)}], ymm1")

    # Counter: t_lo = base_lo + idx; base_lo += level_stride.
    e(f"vmovdqa ymm0, ymmword ptr [rsp + {F_BLO}]")
    e("vpaddd ymm1, ymm0, ymm4")
    e(f"vmovdqa ymmword ptr [rsp + {F_TD}], ymm1")
    e(f"vpaddd ymm0, ymm0, ymmword ptr [rsp + {F_LSTR}]")
    e(f"vmovdqa ymmword ptr [rsp + {F_BLO}], ymm0")
    e(f"vmovdqa ymm0, ymmword ptr [rsp + {F_THI}]")
    e(f"vmovdqa ymmword ptr [rsp + {F_TD + 32}], ymm0")
    e(f"vmovdqa ymm0, ymmword ptr [rsp + {F_BL32}]")
    e(f"vmovdqa ymmword ptr [rsp + {F_TD + 64}], ymm0")
    e(f"vmovdqa ymm0, ymmword ptr [rsp + {F_FLG}]")
    e(f"vmovdqa ymmword ptr [rsp + {F_TD + 96}], ymm0")
    for i in range(12):
        e(f"vmovdqa ymm{i}, ymmword ptr [rsp + {F_KIV + 32 * i}]")

    emit_avx2_rounds(8, F_M)
    for i in range(4):
        e(f"vpxor ymm{i}, ymm{i}, ymm{8 + i}")
        e(f"vmovdqa ymmword ptr [rsp + {F_CUR + 32 * i}], ymm{i}")

    e("dec r13")
    e(f"jnz {hlp_lbl}")

    L.append(f"{hdone_lbl}:")
    e(f"mov r13, qword ptr [rsp + {F_META + 48}]")
    e("test r13, r13")
    e(f"jnz {hskip_lbl}")
    e(f"mov r10, qword ptr [rsp + {F_META + 8}]")
    e("add r10, 32")
    e(f"mov qword ptr [rsp + {F_META + 8}], r10")
    e(f"mov r9, qword ptr [rsp + {F_META + 24}]")
    e("add r9, 64")
    e(f"mov qword ptr [rsp + {F_META + 24}], r9")
    L.append(f"{hskip_lbl}:")

    for i in range(4):
        e(f"vmovdqa ymm{i}, ymmword ptr [rsp + {F_CUR + 32 * i}]")
    L.extend(transpose4x4("ymm0", "ymm1", "ymm2", "ymm3", "ymm8", "ymm9", "ymm10", "ymm11"))
    e(f"mov r8, qword ptr [rsp + {F_META + 32}]")
    for p_idx in range(4):
        e(f"vmovdqu ymmword ptr [r8 + {32 * p_idx}], ymm{p_idx}")
    e("add r8, 128")
    e(f"mov qword ptr [rsp + {F_META + 32}], r8")

    e(f"mov rsi, qword ptr [rsp + {F_META + 56}]")
    e("dec rsi")
    e(f"mov qword ptr [rsp + {F_META + 56}], rsi")
    e(f"jnz {grp_lbl}")

    e("vzeroupper")
    e("mov rsp, rbp")
    L.append(".cfi_def_cfa_register rsp")
    for idx, reg in enumerate(("r15", "r14", "r13", "r12", "rbx")):
        e(f"pop {reg}")
        L.append(f".cfi_def_cfa_offset {48 - 8 * idx}")
        L.append(f".cfi_restore {reg}")
    e("pop rbp")
    L.append(".cfi_def_cfa_offset 8")
    L.append(".cfi_restore rbp")
    e("ret")
    L.append(f"{done_lbl}:")
    e("ret")
    L.append(".cfi_endproc")
    L.append(f".size {name}, .-{name}")
    return "\n".join(L)




def emit_sse41_merkle_path(name):
    """1-lane fused SSE4.1 binary Merkle authentication-path walker (for Ice Lake & Zen 3 AVX2):
    fn(leaf_out: *mut u8, auth_path: *const u8, height: u64, leaf_index: u32,
       base_ctr: u64, level_stride: u64, key: *const u32, flags: u32)
       rdi                rsi                   rdx          ecx
       r8             r9                 [rsp+8]          [rsp+16]
    Wait: SysV passes 6 args in rdi, rsi, rdx, rcx, r8, r9; use a 2-arg struct OR 6-arg + 2 stack!
    Even cleaner & matches MerkleBatchArgs:
      fn(leaf_out: *mut u8, auth_path: *const u8, height: u64, idx_flags: u64,
         base_ctr: u64, level_stride_key: *const MerklePathArgs)
    OR simply 1-arg struct `fn(args: *const MerklePathArgs)` — ZERO stack arguments, identical
    clean ABI:
      MerklePathArgs (64 B):
        +0  leaf_out: *mut u8
        +8  auth_path: *const u8
        +16 key: *const u32
        +24 height: u64
        +32 base_ctr: u64
        +40 level_stride: u64
        +48 leaf_index: u64   (low 32 bits)
        +56 flags: u64        (low 8 bits = root_flags)"""
    L = [
        ".p2align 5",
        f".global {name}",
        f".hidden {name}",
        f".type {name}, @function",
        f"{name}:",
        ".cfi_startproc",
    ]
    e = lambda s: L.append(f"    {s}")
    done_lbl = f".L_{name}_done"
    hlp_lbl = f".L_{name}_h"

    e("endbr64")
    e("mov rdx, qword ptr [rdi + 24]")   # height
    e("test rdx, rdx")
    e(f"jz {done_lbl}")

    e("push rbp")
    L.append(".cfi_def_cfa_offset 16")
    L.append(".cfi_offset rbp, -16")
    e("mov rbp, rsp")
    L.append(".cfi_def_cfa_register rbp")
    e("and rsp, -16")
    e("sub rsp, 64")

    # Load all scalar args into caller-saved regs (zero spills needed!).
    e("mov r10, qword ptr [rdi + 0]")    # leaf_out
    e("mov rsi, qword ptr [rdi + 8]")    # auth_path
    e("mov rax, qword ptr [rdi + 16]")   # key
    e("mov r8, qword ptr [rdi + 32]")    # base_ctr
    e("mov r9, qword ptr [rdi + 40]")    # level_stride
    e("mov ecx, dword ptr [rdi + 48]")   # idx (u32)
    e("mov r11d, dword ptr [rdi + 56]")  # flags (low 8 bits)
    e("and r11d, 255")
    e("shl r11, 32")
    e("or r11, 32")                      # r11 = (flags << 32) | 32 (blen=32)

    # Load key -> xmm12..xmm13, IV -> xmm10, rot16 -> xmm15, rot8 -> xmm14, node -> xmm9!
    e("movdqu xmm12, xmmword ptr [rax]")
    e("movdqu xmm13, xmmword ptr [rax + 16]")
    for i, val in enumerate(IV):
        e(f"mov dword ptr [rsp + {4 * i}], {val}")
    e("movdqa xmm10, xmmword ptr [rsp]")
    e(f"mov rax, {ROT16_LO}")
    e("mov qword ptr [rsp + 16], rax")
    e(f"mov rax, {ROT16_HI}")
    e("mov qword ptr [rsp + 24], rax")
    e("movdqa xmm15, xmmword ptr [rsp + 16]")
    e(f"mov rax, {ROT8_LO}")
    e("mov qword ptr [rsp + 32], rax")
    e(f"mov rax, {ROT8_HI}")
    e("mov qword ptr [rsp + 40], rax")
    e("movdqa xmm14, xmmword ptr [rsp + 32]")
    e("movdqu xmm9, xmmword ptr [r10]")  # running 16B node

    L.append(".p2align 4")
    L.append(f"{hlp_lbl}:")
    # Load 16B sibling into xmm5, branchlessly place (left, right) into (xmm4, xmm5).
    e("movdqu xmm5, xmmword ptr [rsi]")
    e("add rsi, 16")
    e("mov eax, ecx")
    e("and eax, 1")
    e("neg eax")
    e("movd xmm8, eax")
    e("pshufd xmm8, xmm8, 0")
    e("movdqa xmm4, xmm9")
    e("pxor xmm9, xmm5")
    e("pand xmm9, xmm8")
    e("pxor xmm4, xmm9")     # left  (m[0..3])
    e("pxor xmm5, xmm9")     # right (m[4..7])

    # Pair even/odd words into xmm4 = [m0,m2,m4,m6], xmm5 = [m1,m3,m5,m7]; xmm6=0, xmm7=0.
    e("movdqa xmm8, xmm4")
    e("shufps xmm4, xmm5, 0x88")
    e("shufps xmm8, xmm5, 0xdd")
    e("movdqa xmm5, xmm8")
    e("pxor xmm6, xmm6")
    e("pxor xmm7, xmm7")

    # Counter: ctr = base_ctr + (idx >> 1); base_ctr += level_stride.
    e("shr ecx, 1")
    e("mov eax, ecx")        # zero-extends u32 idx into rax
    e("add rax, r8")
    e("add r8, r9")
    e("movq xmm3, rax")
    e("movq xmm8, r11")
    e("punpcklqdq xmm3, xmm8")

    e("movdqa xmm0, xmm12")
    e("movdqa xmm1, xmm13")
    e("movdqa xmm2, xmm10")

    # 7 unrolled SSE4.1 rounds (Round 0 skips zero xmm6/xmm7; exact same 10-op permute as blake3_sse41).
    for r in range(7):
        e("paddd xmm0, xmm4")
        e("paddd xmm0, xmm1")
        e("pxor xmm3, xmm0")
        e("pshufb xmm3, xmm15")
        e("paddd xmm2, xmm3")
        e("pxor xmm1, xmm2")
        e("movdqa xmm11, xmm1")
        e("pslld xmm1, 20")
        e("psrld xmm11, 12")
        e("por xmm1, xmm11")
        e("paddd xmm0, xmm5")
        e("paddd xmm0, xmm1")
        e("pxor xmm3, xmm0")
        e("pshufb xmm3, xmm14")
        e("paddd xmm2, xmm3")
        e("pxor xmm1, xmm2")
        e("movdqa xmm11, xmm1")
        e("pslld xmm1, 25")
        e("psrld xmm11, 7")
        e("por xmm1, xmm11")
        e("pshufd xmm0, xmm0, 0x93")
        e("pshufd xmm3, xmm3, 0x4E")
        e("pshufd xmm2, xmm2, 0x39")
        if r > 0:
            e("paddd xmm0, xmm6")
        e("paddd xmm0, xmm1")
        e("pxor xmm3, xmm0")
        e("pshufb xmm3, xmm15")
        e("paddd xmm2, xmm3")
        e("pxor xmm1, xmm2")
        e("movdqa xmm11, xmm1")
        e("pslld xmm1, 20")
        e("psrld xmm11, 12")
        e("por xmm1, xmm11")
        if r > 0:
            e("paddd xmm0, xmm7")
        e("paddd xmm0, xmm1")
        e("pxor xmm3, xmm0")
        e("pshufb xmm3, xmm14")
        e("paddd xmm2, xmm3")
        e("pxor xmm1, xmm2")
        e("movdqa xmm11, xmm1")
        e("pslld xmm1, 25")
        e("psrld xmm11, 7")
        e("por xmm1, xmm11")
        e("pshufd xmm0, xmm0, 0x39")
        e("pshufd xmm3, xmm3, 0x4E")
        e("pshufd xmm2, xmm2, 0x93")
        if r < 6:
            e("movdqa xmm8, xmm4")
            e("shufps xmm8, xmm5, 214")
            e("pshufd xmm9, xmm4, 0x0F")
            e("pshufd xmm4, xmm8, 0x39")
            e("movdqa xmm8, xmm6")
            e("shufps xmm8, xmm7, 250")
            e("pblendw xmm9, xmm8, 0xCC")
            e("movdqa xmm8, xmm7")
            e("punpcklqdq xmm8, xmm5")
            e("pblendw xmm8, xmm6, 0xC0")
            e("pshufd xmm8, xmm8, 0x78")
            e("punpckhdq xmm5, xmm7")
            e("punpckldq xmm6, xmm5")
            e("pshufd xmm7, xmm6, 0x1E")
            e("movdqa xmm5, xmm9")
            e("movdqa xmm6, xmm8")

    e("pxor xmm0, xmm2")
    e("movdqa xmm9, xmm0")
    e("dec rdx")
    e(f"jnz {hlp_lbl}")

    e("movdqu xmmword ptr [r10], xmm9")
    e("mov rsp, rbp")
    L.append(".cfi_def_cfa_register rsp")
    e("pop rbp")
    L.append(".cfi_def_cfa_offset 8")
    L.append(".cfi_restore rbp")
    e("ret")
    L.append(f"{done_lbl}:")
    e("ret")
    L.append(".cfi_endproc")
    L.append(f".size {name}, .-{name}")
    return "\n".join(L)


def main():
    parts = [
        "// Generated by tools/gen_packed_x86.py; direct-load Packed<16/32/64>, PackedTweak<16/32/64>,",
        "// TweakChain16, TweakChain16Strided, TweakRange0/16, TweakSeq32, Merkle, Xof0, and Avx2XofMany contracts in its header.",
        ".intel_syntax noprefix\n.text",
    ]
    for n in (16, 32, 64):
        parts.append(emit_avx512_x32(f"blake3_servil_avx512_packed{n}_x32", n))
    for n in (16, 32, 64):
        parts.append(emit_avx512(f"blake3_servil_avx512_packed{n}", n))
    for n in (16, 32):
        parts.append(emit_avx2(f"blake3_servil_avx2_packed{n}", n))
    for n in (16, 32, 64):
        parts.append(emit_avx512_x32(f"blake3_servil_avx512_packed_tweak{n}_x32", n, tweak=True))
    for n in (16, 32, 64):
        parts.append(emit_avx512(f"blake3_servil_avx512_packed_tweak{n}", n, tweak=True))
    for n in (16, 32, 64):
        parts.append(emit_avx2(f"blake3_servil_avx2_packed_tweak{n}", n, tweak=True))
        parts.append(emit_avx2_packed_tweak_p9(f"blake3_servil_avx2_packed_tweak{n}_p9", n))
    parts.append(emit_avx512_tweak_chain16_x32("blake3_servil_avx512_tweak_chain16_x32"))
    parts.append(emit_avx512_tweak_chain16("blake3_servil_avx512_tweak_chain16"))
    parts.append(emit_avx2_tweak_chain16("blake3_servil_avx2_tweak_chain16"))
    parts.append(emit_avx512_tweak_chain16_strided("blake3_servil_avx512_tweak_chain16_strided_x32", x32=True))
    parts.append(emit_avx512_tweak_chain16_strided("blake3_servil_avx512_tweak_chain16_strided", x32=False))
    parts.append(emit_avx2_tweak_chain16_strided_p9("blake3_servil_avx2_tweak_chain16_strided_p9"))
    parts.append(emit_avx2_tweak_chain16_strided("blake3_servil_avx2_tweak_chain16_strided"))
    parts.append(emit_avx512_xof0("blake3_servil_avx512_xof0_x32", x32=True))
    parts.append(emit_avx512_xof0("blake3_servil_avx512_xof0", x32=False))
    parts.append(emit_avx2_xof0("blake3_servil_avx2_xof0"))
    parts.append(emit_avx512_xof0("blake3_servil_avx512_tweak_range0_x32", x32=True, range0=True))
    parts.append(emit_avx512_xof0("blake3_servil_avx512_tweak_range0", x32=False, range0=True))
    parts.append(emit_avx2_tweak_range0_p9("blake3_servil_avx2_tweak_range0_p9"))
    parts.append(emit_avx2_xof0("blake3_servil_avx2_tweak_range0", range0=True))
    parts.append(emit_avx512_tweak_range16("blake3_servil_avx512_tweak_range16_x32", x32=True))
    parts.append(emit_avx512_tweak_range16("blake3_servil_avx512_tweak_range16", x32=False))
    parts.append(emit_avx2_tweak_range16("blake3_servil_avx2_tweak_range16"))
    parts.append(emit_avx512_tweak_seq32("blake3_servil_avx512_tweak_seq32_x32", x32=True))
    parts.append(emit_avx512_tweak_seq32("blake3_servil_avx512_tweak_seq32", x32=False))
    parts.append(emit_avx2_tweak_seq32_p9("blake3_servil_avx2_tweak_seq32_p9"))
    parts.append(emit_avx2_tweak_seq32("blake3_servil_avx2_tweak_seq32"))
    parts.append(emit_avx2_xof_many("blake3_servil_xof_many_avx2"))
    parts.append(emit_avx512_tweak_merkle16("blake3_servil_avx512_tweak_merkle16"))
    parts.append(emit_avx2_tweak_merkle8("blake3_servil_avx2_tweak_merkle8"))
    parts.append(emit_sse41_merkle_path("blake3_servil_sse41_merkle_path"))
    parts.append('.section .note.GNU-stack,"",@progbits')
    print("\n\n".join(parts))


if __name__ == "__main__":
    main()
