#!/usr/bin/env python3
"""Generate the Armv8.1-M Helium MVE 4-lane BLAKE3 compression kernel
(`c/blake3_mve_thumbv8m.S`).

Architecture & ABI:
  Target: Armv8.1-M Mainline with Integer Helium MVE (Cortex-M55 / M85 / M52).
  Signature (AAPCS32, identical on soft-float and hard-float targets):
      void blake3_servil_compress4_mve(
          uint32_t *cv4,         // r0: 8 x 4 u32 words (128 B, 4B-aligned, in/out)
          const uint32_t *msg4,  // r1: 16 x 4 u32 words (256 B, 4B-aligned, in)
          const uint32_t *meta4  // r2: 4 x 4 u32 words (64 B, 4B-aligned, in):
                                 //     [counter_lo[4], counter_hi[4],
                                 //      block_len[4],  flags[4]]
      );

  Computes four independent BLAKE3 32-byte chaining values in parallel (one per
  32-bit lane of each 128-bit Q register) and stores `v[i] ^ v[i + 8]` back
  into `cv4[i]` for `i = 0..7`.

  All inputs/outputs pass in `r0..r2` (zero VFP argument registers), no
  literal pools or `.rodata` loads are emitted (execute-only flash safe), only
  `q0..q5` and `r3` are modified (`vpush {d8-d11}` / `vpop {d8-d11}` preserves
  callee-saved `q4..q5`, leaving `r4..r11` and `q6..q7` untouched), and the
  256-byte state frame keeps `sp` 8-byte aligned throughout.

  Byte-exact against `c/blake3_mve_thumbv8m.S` (checked by CI and
  `tools/verify/long-proofs.sh`) and formally proved against BLAKE3's Lean spec
  by `tools/verify/prove_thumb.py`.
"""

IV = (0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A)
MSG_PERM = (2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8)
SCHEDULE = []
_s = list(range(16))
for _ in range(7):
    SCHEDULE.append(tuple(_s))
    _s = [_s[i] for i in MSG_PERM]

COLS = ((0, 4, 8, 12), (1, 5, 9, 13), (2, 6, 10, 14), (3, 7, 11, 15))
DIAGS = ((0, 5, 10, 15), (1, 6, 11, 12), (2, 7, 8, 13), (3, 4, 9, 14))


def _state_off(idx):
    return 16 * idx


def _g_pruned(out, a, b, c, d, mx, my, nwords, read_off=None):
    """Emit one 4-lane vertical BLAKE3 quarter-round with zero-word pruning
    (`mx >= nwords` or `my >= nwords` skipped) and optional custom read offsets."""
    roff = read_off if read_off is not None else _state_off
    out.append(f"    vldrw.u32 q0, [sp, #{roff(a)}]")
    out.append(f"    vldrw.u32 q1, [sp, #{roff(b)}]")
    out.append(f"    vldrw.u32 q2, [sp, #{roff(c)}]")
    out.append(f"    vldrw.u32 q3, [sp, #{roff(d)}]")
    out.append("    vadd.i32 q0, q0, q1")
    if mx < nwords:
        out.append(f"    vldrw.u32 q4, [r1, #{16 * mx}]")
        out.append("    vadd.i32 q0, q0, q4")
    out.append("    veor q3, q3, q0")
    out.append("    vrev32.16 q3, q3")
    out.append("    vadd.i32 q2, q2, q3")
    out.append("    veor q1, q1, q2")
    out.append("    vshr.u32 q5, q1, #12")
    out.append("    vsli.32 q5, q1, #20")
    out.append("    vadd.i32 q0, q0, q5")
    if my < nwords:
        out.append(f"    vldrw.u32 q4, [r1, #{16 * my}]")
        out.append("    vadd.i32 q0, q0, q4")
    out.append("    veor q3, q3, q0")
    out.append("    vshr.u32 q1, q3, #8")
    out.append("    vsli.32 q1, q3, #24")
    out.append("    vadd.i32 q2, q2, q1")
    out.append("    veor q5, q5, q2")
    out.append("    vshr.u32 q3, q5, #7")
    out.append("    vsli.32 q3, q5, #25")
    out.append(f"    vstrw.32 q0, [sp, #{_state_off(a)}]")
    out.append(f"    vstrw.32 q3, [sp, #{_state_off(b)}]")
    out.append(f"    vstrw.32 q2, [sp, #{_state_off(c)}]")
    out.append(f"    vstrw.32 q1, [sp, #{_state_off(d)}]")


def _emit_compress4_mve(out, name, nwords=16, out_words=8):
    """Emit a 4-lane vertical Helium MVE BLAKE3 compression kernel with
    zero-word pruning (`nwords` in {4, 8, 12, 16}) and `out_words` in {8, 12, 16}.

    ABI: fn(cv4: *mut u32, msg4: *const u32, meta4: *const u32)
      - cv4: 8 (or 12 / 16 when out_words > 8) transposed 4-lane words; input
        cv4[0..8] holds the 8 chaining-value words and is overwritten in place
        with output words 0..out_words (when out_words > 8, cv4[8..out_words] is
        written with state[8..out_words] ^ input_cv4[0..(out_words - 8)] for
        48/64 B XOF output).
      - msg4: at least `nwords` transposed 4-lane words (`msg4[nwords..16] == 0`).
      - meta4: [counter_lo[4], counter_hi[4], block_len[4], flags[4]].
    """
    assert out_words in (8, 12, 16) and 1 <= nwords <= 16
    out.extend([
        f'.section .text.{name},"ax",%progbits',
        ".balign 4",
        f".global {name}",
        f".type {name}, %function",
        ".thumb_func",
        f".global {name}_end",
        f"{name}:",
        "    vpush {d8-d11}",
        "    sub.w sp, sp, #256",
    ])
    for i in range(8):
        out.append(f"    vldrw.u32 q0, [r0, #{16 * i}]")
        out.append(f"    vstrw.32 q0, [sp, #{_state_off(i)}]")
    for i, iv in enumerate(IV):
        out.append(f"    movw r3, #{iv & 0xFFFF:#06x}")
        out.append(f"    movt r3, #{(iv >> 16) & 0xFFFF:#06x}")
        out.append("    vdup.32 q0, r3")
        out.append(f"    vstrw.32 q0, [sp, #{_state_off(8 + i)}]")
    for i in range(4):
        out.append(f"    vldrw.u32 q0, [r2, #{16 * i}]")
        out.append(f"    vstrw.32 q0, [sp, #{_state_off(12 + i)}]")
    for r, sched in enumerate(SCHEDULE):
        out.append(f"    /* Round {r} */")
        for g_idx, (a, b, c, d) in enumerate(COLS):
            _g_pruned(out, a, b, c, d, sched[2 * g_idx], sched[2 * g_idx + 1], nwords)
        for g_idx, (a, b, c, d) in enumerate(DIAGS):
            _g_pruned(out, a, b, c, d, sched[8 + 2 * g_idx], sched[8 + 2 * g_idx + 1], nwords)
    # When out_words > 8 (XOF output), compute cv4[8..out_words] =
    # state[8..out_words] ^ input_cv4[0..(out_words - 8)] BEFORE overwriting cv4[0..8]!
    if out_words > 8:
        for i in range(out_words - 8):
            out.append(f"    vldrw.u32 q0, [r0, #{16 * i}]")
            out.append(f"    vldrw.u32 q1, [sp, #{_state_off(8 + i)}]")
            out.append("    veor q0, q0, q1")
            out.append(f"    vstrw.32 q0, [r0, #{16 * (8 + i)}]")
    for i in range(8):
        out.append(f"    vldrw.u32 q0, [sp, #{_state_off(i)}]")
        out.append(f"    vldrw.u32 q1, [sp, #{_state_off(i + 8)}]")
        out.append("    veor q0, q0, q1")
        out.append(f"    vstrw.32 q0, [r0, #{16 * i}]")
    out.extend([
        "    add.w sp, sp, #256",
        "    vpop {d8-d11}",
        "    bx lr",
        f"{name}_end:",
        f".size {name}, .-{name}",
        "",
    ])


def generate():
    out = [
        "/* Generated by tools/gen_mve.py — DO NOT EDIT.",
        " * Armv8.1-M Helium MVE 4-lane BLAKE3 compression kernels (#616).",
        " * Formally proved by tools/verify/prove_thumb.py.",
        " */",
        ".syntax unified",
        ".cpu cortex-m55",
        ".thumb",
    ]
    _emit_compress4_mve(out, "blake3_servil_compress4_mve", nwords=16, out_words=8)
    _emit_compress4_mve(out, "blake3_servil_compress4_xof_mve", nwords=16, out_words=16)
    _emit_compress4_mve(out, "blake3_servil_compress4_w4_mve", nwords=4, out_words=8)
    _emit_compress4_mve(out, "blake3_servil_compress4_w8_mve", nwords=8, out_words=8)
    _emit_compress4_mve(out, "blake3_servil_compress4_w12_mve", nwords=12, out_words=8)
    return "\n".join(out)


if __name__ == "__main__":
    print(generate(), end="")
