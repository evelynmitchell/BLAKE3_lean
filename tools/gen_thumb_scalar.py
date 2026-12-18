#!/usr/bin/env python3
"""Generate c/blake3_scalar_thumbv8m.S: the Arm Cortex-M Tier 2 scalar BLAKE3
compression cores (#616) for Armv8-M Mainline and Armv8.1-M (Cortex-M33, M52,
M55, M85; soft-float and hard-float ABIs).

Three straight-line Thumb-2 functions (zero branches, strictly 4-byte aligned
word loads except `unpack16` which uses byte-only `ldrb.w` — 100% safe under
CCR.UNALIGN_TRP = 1):

1. Full 64-byte compression / XOF (16 output words):
     void blake3_servil_compress16a_thumbv8m(
         const uint32_t cv[8],      // r0: 8 u32 chaining value words
         const uint32_t block[16],  // r1: 16 u32 little-endian message words (4-byte aligned)
         const uint32_t meta[4],    // r2: [counter_lo, counter_hi, block_len, flags]
         uint32_t out[16]           // r3: 16 u32 output words
     );

2. Short-block / 8-word in-place compressions (8 output words, zero-word pruned):
     void blake3_servil_compress8_w16a_thumbv8m(uint32_t cv[8], const uint32_t msg4[4],   const uint32_t meta[4]);
     void blake3_servil_compress8_w36a_thumbv8m(uint32_t cv[8], const uint32_t msg9[9],   const uint32_t meta[4]);
     void blake3_servil_compress8_w48a_thumbv8m(uint32_t cv[8], const uint32_t msg12[12], const uint32_t meta[4]);
     void blake3_servil_compress8_w64a_thumbv8m(uint32_t cv[8], const uint32_t msg16[16], const uint32_t meta[4]);

3. Byte-only unaligned 64-byte unpacker (never folded to unaligned `ldr` by LLVM):
     void blake3_servil_unpack16_thumbv8m(
         const uint8_t src[64],     // r0: arbitrary alignment
         uint32_t dst[16]           // r1: 4-byte aligned output words
     );

Register allocation across all 7 rounds:
  r0..r3   = v0..v3
  r4..r7   = v4..v7
  r8..r11  = v8..v11
  r12      = active v12..v15 (loaded/stored once per G call at [sp, #V12_OFF..])
  lr       = current message word from [sp, #0..]
"""

PERM = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8]
IV = [0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A]

# Permanent registers for state words v0..v11.
V = ["r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8", "r9", "r10", "r11"]


def schedules():
    sched = [list(range(16))]
    for _ in range(6):
        prev = sched[-1]
        sched.append([prev[PERM[i]] for i in range(16)])
    return sched


def emit_g(out, a, b, c, d, mx_word, my_word, v12_off, active_words, b_rot, d_rot, load_d, store_d):
    """Emit one BLAKE3 G quarter-round with deferred-rotation barrel-shifter fusion.

    Instead of 4 standalone `ror.w` instructions per G call, every rotation is
    folded into the next Thumb-2 `add.w` / `eor.w` Operand2 barrel shifter
    (single-cycle on Cortex-M4 / M33). On entry, `V[b]` carries pending
    rotation `b_rot` (0 on round-0 columns, 7 thereafter) and `d` carries
    pending rotation `d_rot` (0 on round-0 columns, 8 thereafter). On exit,
    `V[b]` carries pending rotation 7 and `r12` (`d`) carries pending rotation 8.
    """
    assert 0 <= a < 4 and 4 <= b < 8 and 8 <= c < 12 and 12 <= d < 16
    assert b_rot in (0, 7) and d_rot in (0, 8)
    va, vb, vc = V[a], V[b], V[c]
    d_off = v12_off + 4 * (d - 12)
    b_sh = ", ror #7" if b_rot else ""
    d_sh = ", ror #8" if d_rot else ""

    if load_d:
        out.append(f"        ldr.w r12, [sp, #{d_off}]")
    if mx_word < active_words:
        out.append(f"        ldr.w lr, [sp, #{4 * mx_word}]")
    out.append(f"        add.w {va}, {va}, {vb}{b_sh}")
    if mx_word < active_words:
        out.append(f"        add.w {va}, {va}, lr")
    out.append(f"        eor.w r12, {va}, r12{d_sh}")
    out.append(f"        add.w {vc}, {vc}, r12, ror #16")
    out.append(f"        eor.w {vb}, {vc}, {vb}{b_sh}")
    if my_word < active_words:
        out.append(f"        ldr.w lr, [sp, #{4 * my_word}]")
    out.append(f"        add.w {va}, {va}, {vb}, ror #12")
    if my_word < active_words:
        out.append(f"        add.w {va}, {va}, lr")
    out.append(f"        eor.w r12, {va}, r12, ror #16")
    out.append(f"        add.w {vc}, {vc}, r12, ror #8")
    out.append(f"        eor.w {vb}, {vc}, {vb}, ror #12")
    if store_d:
        out.append(f"        str.w r12, [sp, #{d_off}]")


def emit_word_copy(out, count):
    """Copy `count` 4-byte-aligned words from [r1, #0..] to [sp, #0..] in 4-word bursts."""
    idx = 0
    while idx < count:
        chunk = min(4, count - idx)
        for j in range(chunk):
            out.append(f"        ldr.w r{4 + j}, [r1, #{4 * (idx + j)}]")
        for j in range(chunk):
            out.append(f"        str.w r{4 + j}, [sp, #{4 * (idx + j)}]")
        idx += chunk


def emit_rounds(out, v12_off, active_words):
    """Emit all 7 BLAKE3 rounds with deferred rotations and r12 v15/v14 handoff."""
    sched = schedules()
    # Column 3 ends on d=15, which Diagonal 0 immediately consumes in r12;
    # Diagonal 3 ends on d=14, so rounds 1..6 start with Column 2 (d=14) in r12.
    cols_r0 = [(0, 4, 8, 12, 0, 1), (1, 5, 9, 13, 2, 3), (2, 6, 10, 14, 4, 5), (3, 7, 11, 15, 6, 7)]
    cols_rx = [(2, 6, 10, 14, 4, 5), (0, 4, 8, 12, 0, 1), (1, 5, 9, 13, 2, 3), (3, 7, 11, 15, 6, 7)]
    diags = [(0, 5, 10, 15, 8, 9), (1, 6, 11, 12, 10, 11), (2, 7, 8, 13, 12, 13), (3, 4, 9, 14, 14, 15)]

    for r in range(7):
        s = sched[r]
        cols = cols_r0 if r == 0 else cols_rx
        for idx, (a, b, c, d, mxi, myi) in enumerate(cols):
            b_rot = 0 if r == 0 else 7
            d_rot = 0 if r == 0 else 8
            load_d = not (r > 0 and idx == 0)   # r > 0 receives v14 hot in r12
            store_d = idx != 3                  # col 3 hands v15 hot to diag 0
            emit_g(out, a, b, c, d, s[mxi], s[myi], v12_off, active_words, b_rot, d_rot, load_d, store_d)
        for idx, (a, b, c, d, mxi, myi) in enumerate(diags):
            load_d = idx != 0                   # diag 0 receives v15 hot in r12
            store_d = (idx != 3) or (r == 6)    # diag 3 hands v14 hot to next round's col 2 (except round 6)
            emit_g(out, a, b, c, d, s[mxi], s[myi], v12_off, active_words, 7, 8, load_d, store_d)


def emit_compress16(out):
    # Frame: push {r4-r11, lr} = 36 B + local 92 B = 128 B (8-byte AAPCS aligned).
    # [sp, #0..#60]  : 16 message words (64 B)
    # [sp, #64..#76] : v12..v15 (16 B)
    # [sp, #80]      : saved cv pointer
    # [sp, #84]      : saved out pointer
    v12_off = 64
    cv_off = 80
    out_off = 84
    local_bytes = 92

    out.append('.section .text.blake3_servil_compress16a_thumbv8m,"ax",%progbits')
    out.append(".align 2")
    out.append(".global blake3_servil_compress16a_thumbv8m")
    out.append(".type blake3_servil_compress16a_thumbv8m, %function")
    out.append(".thumb_func")
    out.append(".global blake3_servil_compress16a_thumbv8m_end")
    out.append("blake3_servil_compress16a_thumbv8m:")
    out.append("        push.w {r4-r11, lr}")
    out.append(f"        sub.w sp, sp, #{local_bytes}")
    out.append(f"        str.w r0, [sp, #{cv_off}]")
    out.append(f"        str.w r3, [sp, #{out_off}]")

    # Copy meta[0..3] = [counter_lo, counter_hi, block_len, flags] into v12..v15.
    for i in range(4):
        out.append(f"        ldr.w r{4 + i}, [r2, #{4 * i}]")
    for i in range(4):
        out.append(f"        str.w r{4 + i}, [sp, #{v12_off + 4 * i}]")

    # Copy 16 4-byte-aligned little-endian message words into [sp, #0..#60].
    emit_word_copy(out, 16)

    # Load cv[0..7] into r0..r7 (r0 last).
    for i in range(4, 8):
        out.append(f"        ldr.w r{i}, [r0, #{4 * i}]")
    for i in range(1, 4):
        out.append(f"        ldr.w r{i}, [r0, #{4 * i}]")
    out.append("        ldr.w r0, [r0, #0]")

    # Load IV[0..3] into r8..r11 via movw/movt (zero literal pools).
    for i, val in enumerate(IV):
        out.append(f"        movw r{8 + i}, #0x{val & 0xFFFF:04x}")
        out.append(f"        movt r{8 + i}, #0x{(val >> 16) & 0xFFFF:04x}")

    emit_rounds(out, v12_off, active_words=16)

    # Output words 0..7: out[i] = v[i] ^ v[i + 8] (materialize pending ror #7 on v4..v7, ror #8 on v12..v15).
    out.append(f"        ldr.w lr, [sp, #{out_off}]")
    for i in range(4):
        out.append(f"        eor.w {V[i]}, {V[i]}, {V[8 + i]}")
        out.append(f"        str.w {V[i]}, [lr, #{4 * i}]")
    for i in range(4, 8):
        out.append(f"        ror.w {V[i]}, {V[i]}, #7")
        out.append(f"        ldr.w r12, [sp, #{v12_off + 4 * (i - 4)}]")
        out.append(f"        eor.w {V[i]}, {V[i]}, r12, ror #8")
        out.append(f"        str.w {V[i]}, [lr, #{4 * i}]")

    # Output words 8..15: out[8 + i] = v[8 + i] ^ cv[i].
    out.append(f"        ldr.w r0, [sp, #{cv_off}]")
    for i in range(4):
        out.append(f"        ldr.w r1, [r0, #{4 * i}]")
        out.append(f"        eor.w r1, {V[8 + i]}, r1")
        out.append(f"        str.w r1, [lr, #{32 + 4 * i}]")
    for i in range(4, 8):
        out.append(f"        ldr.w r1, [r0, #{4 * i}]")
        out.append(f"        ldr.w r12, [sp, #{v12_off + 4 * (i - 4)}]")
        out.append("        eor.w r1, r1, r12, ror #8")
        out.append(f"        str.w r1, [lr, #{32 + 4 * i}]")

    out.append(f"        add.w sp, sp, #{local_bytes}")
    out.append("        pop.w {r4-r11, pc}")
    out.append("blake3_servil_compress16a_thumbv8m_end:")
    out.append(".size blake3_servil_compress16a_thumbv8m, . - blake3_servil_compress16a_thumbv8m")


def emit_compress8(out, name, active_words):
    # Frame: push {r4-r11, lr} = 36 B + local_bytes == 0 (mod 8) AAPCS aligned.
    # [sp, #0..#4*(active_words-1)] : active_words message words (trailing words == 0)
    # [sp, #v12_off..#v12_off+12]   : v12..v15 (16 B)
    # [sp, #cv_off]                 : saved cv pointer (in-place destination)
    v12_off = 4 * active_words
    cv_off = v12_off + 16
    raw = cv_off + 4
    local_bytes = raw + ((4 - raw) % 8)
    assert (36 + local_bytes) % 8 == 0

    out.append("")
    out.append(f'.section .text.{name},"ax",%progbits')
    out.append(".align 2")
    out.append(f".global {name}")
    out.append(f".type {name}, %function")
    out.append(".thumb_func")
    out.append(f".global {name}_end")
    out.append(f"{name}:")
    out.append("        push.w {r4-r11, lr}")
    out.append(f"        sub.w sp, sp, #{local_bytes}")
    out.append(f"        str.w r0, [sp, #{cv_off}]")

    # Copy meta[0..3] = [counter_lo, counter_hi, block_len, flags] into v12..v15.
    for i in range(4):
        out.append(f"        ldr.w r{4 + i}, [r2, #{4 * i}]")
    for i in range(4):
        out.append(f"        str.w r{4 + i}, [sp, #{v12_off + 4 * i}]")

    # Copy only active_words message words (words >= active_words statically pruned).
    emit_word_copy(out, active_words)

    # Load cv[0..7] into r0..r7 (r0 last).
    for i in range(4, 8):
        out.append(f"        ldr.w r{i}, [r0, #{4 * i}]")
    for i in range(1, 4):
        out.append(f"        ldr.w r{i}, [r0, #{4 * i}]")
    out.append("        ldr.w r0, [r0, #0]")

    # Load IV[0..3] into r8..r11 via movw/movt (zero literal pools).
    for i, val in enumerate(IV):
        out.append(f"        movw r{8 + i}, #0x{val & 0xFFFF:04x}")
        out.append(f"        movt r{8 + i}, #0x{(val >> 16) & 0xFFFF:04x}")

    emit_rounds(out, v12_off, active_words=active_words)

    # In-place output cv[i] = v[i] ^ v[i + 8] for i = 0..7 (pending ror #7 on v4..v7, ror #8 on v12..v15).
    out.append(f"        ldr.w lr, [sp, #{cv_off}]")
    for i in range(4):
        out.append(f"        eor.w {V[i]}, {V[i]}, {V[8 + i]}")
        out.append(f"        str.w {V[i]}, [lr, #{4 * i}]")
    for i in range(4, 8):
        out.append(f"        ror.w {V[i]}, {V[i]}, #7")
        out.append(f"        ldr.w r12, [sp, #{v12_off + 4 * (i - 4)}]")
        out.append(f"        eor.w {V[i]}, {V[i]}, r12, ror #8")
        out.append(f"        str.w {V[i]}, [lr, #{4 * i}]")

    out.append(f"        add.w sp, sp, #{local_bytes}")
    out.append("        pop.w {r4-r11, pc}")
    out.append(f"{name}_end:")
    out.append(f".size {name}, . - {name}")


def emit_unpack16(out):
    """Assemble 16 little-endian u32 words from arbitrary byte alignment via ldrb.w only."""
    out.append("")
    out.append('.section .text.blake3_servil_unpack16_thumbv8m,"ax",%progbits')
    out.append(".align 2")
    out.append(".global blake3_servil_unpack16_thumbv8m")
    out.append(".type blake3_servil_unpack16_thumbv8m, %function")
    out.append(".thumb_func")
    out.append(".global blake3_servil_unpack16_thumbv8m_end")
    out.append("blake3_servil_unpack16_thumbv8m:")
    for i in range(16):
        base = 4 * i
        out.append(f"        ldrb.w r2, [r0, #{base}]")
        out.append(f"        ldrb.w r3, [r0, #{base + 1}]")
        out.append("        orr.w r2, r2, r3, lsl #8")
        out.append(f"        ldrb.w r3, [r0, #{base + 2}]")
        out.append("        orr.w r2, r2, r3, lsl #16")
        out.append(f"        ldrb.w r3, [r0, #{base + 3}]")
        out.append("        orr.w r2, r2, r3, lsl #24")
        out.append(f"        str.w r2, [r1, #{base}]")
    out.append("        bx lr")
    out.append("blake3_servil_unpack16_thumbv8m_end:")
    out.append(".size blake3_servil_unpack16_thumbv8m, . - blake3_servil_unpack16_thumbv8m")


def main():
    out = [
        "// Arm Cortex-M Tier 2 scalar BLAKE3 compression cores (#616).",
        "// Generated by tools/gen_thumb_scalar.py; edit the generator, not this file.",
        "//",
        "// 1. void blake3_servil_compress16a_thumbv8m(",
        "//        const uint32_t cv[8], const uint32_t block[16],",
        "//        const uint32_t meta[4], uint32_t out[16]);",
        "// 2. void blake3_servil_compress8_w36a_thumbv8m(",
        "//        uint32_t cv[8], const uint32_t msg9[9], const uint32_t meta[4]);",
        "// 3. void blake3_servil_unpack16_thumbv8m(",
        "//        const uint8_t src[64], uint32_t dst[16]);",
        "// Straight-line Thumb-2 (Armv8-M Mainline): strictly 4-byte aligned word",
        "// loads in compress16a/compress8_w36a, byte-only ldrb.w in unpack16",
        "// (100% CCR.UNALIGN_TRP = 1 safe), zero branches, zero literal pools.",
        "",
        ".syntax unified",
        ".arch armv8-m.main",
        ".thumb",
    ]
    emit_compress16(out)
    emit_compress8(out, "blake3_servil_compress8_w16a_thumbv8m", active_words=4)
    emit_compress8(out, "blake3_servil_compress8_w36a_thumbv8m", active_words=9)
    emit_compress8(out, "blake3_servil_compress8_w48a_thumbv8m", active_words=12)
    emit_compress8(out, "blake3_servil_compress8_w64a_thumbv8m", active_words=16)
    emit_unpack16(out)
    print("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
