#!/usr/bin/env python3
"""Cross-check tools/verify/thumb.py against live QEMU Cortex-M33 & Cortex-M55
execution (CCR.UNALIGN_TRP = 1 enabled, #616).

    python3 tools/verify/cross_check_thumb.py [CASES]

Runs two independent freestanding QEMU cross-checks:
  1. Scalar Thumb-2 (`c/blake3_scalar_thumbv8m.S`) on `mps2-an505` /
     `cortex-m33`: CASES randomized inputs at byte offsets +0..+3 with
     `r4..r11` ABI sentinel checking, asserting every 16-word output matches
     `tools/verify/thumb.py` bit for bit.
  2. 4-lane Helium MVE (`c/blake3_mve_thumbv8m.S`) on `mps3-an547` /
     `cortex-m55`: CASES randomized 4-lane inputs (= 4*CASES compressions) with
     `r4..r11` AND `d8..d15` (`q4..q7`) ABI sentinel checking, asserting all 32
     output CV words match `tools/verify/thumb.py` bit for bit.
"""

import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(__file__))
from z3 import BitVecVal, simplify

import thumb
from thumb import Machine, Ptr, Region

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

LINKER_SCRIPT = """\
MEMORY {
    FLASH (rx) : ORIGIN = 0x10000000, LENGTH = 256K
    RAM  (rwx) : ORIGIN = 0x38000000, LENGTH = 256K
}
ENTRY(_start);
SECTIONS {
    .vectors ORIGIN(FLASH) : {
        LONG(ORIGIN(RAM) + LENGTH(RAM));
        LONG(_start | 1);
        FILL(0);
        . = ORIGIN(FLASH) + 0x40;
    } > FLASH
    .text : ALIGN(4) { *(.text .text.*) *(.rodata .rodata.*) } > FLASH
    .bss (NOLOAD) : ALIGN(4) { *(.bss .bss.*) } > RAM
}
"""

HARNESS_C = """\
#include <stdint.h>

extern void blake3_servil_compress16a_thumbv8m(
    const uint32_t cv[8],
    const uint32_t block[16],
    const uint32_t meta[4],
    uint32_t out[16]);

extern void blake3_servil_compress8_w36a_thumbv8m(
    uint32_t cv[8],
    const uint32_t msg9[9],
    const uint32_t meta[4]);

extern void blake3_servil_unpack16_thumbv8m(
    const uint8_t src[64],
    uint32_t dst[16]);

struct TestCase {
    uint32_t cv[8];
    uint32_t meta[4];
    uint32_t offset;
    uint8_t block[68];
    uint32_t saved[8];
};

#include "cases.h"

static inline uint32_t semihost(uint32_t op, uint32_t arg) {
    register uint32_t r0 __asm__("r0") = op;
    register uint32_t r1 __asm__("r1") = arg;
    __asm__ volatile("bkpt #0xab" : "+r"(r0) : "r"(r1) : "memory");
    return r0;
}

static void put_str(const char *s) {
    (void)semihost(0x04, (uint32_t)(uintptr_t)s);
}

static void put_hex32(uint32_t v) {
    static const char HEX[16] = "0123456789abcdef";
    char buf[9];
    for (int i = 0; i < 8; i++) {
        buf[i] = HEX[(v >> (28 - 4 * i)) & 0xf];
    }
    buf[8] = '\\0';
    put_str(buf);
}

static void exit_qemu(uint32_t code) {
    uint32_t blk[2] = { 0x20026u, code };
    (void)semihost(0x20, (uint32_t)(uintptr_t)blk);
    for (;;) { __asm__ volatile("wfi"); }
}

/* Call compress16_thumbv8m with caller-seeded r4..r11 sentinels and verify
 * r4..r11 + sp are returned intact. Returns 0 on ABI match, 1 on clobber. */
__attribute__((naked))
static uint32_t call_checked(
    const uint32_t *cv,
    const uint32_t *block,
    const uint32_t *meta,
    uint32_t *out,
    const uint32_t *saved_in)
{
    __asm__ volatile(
        "push.w {r4-r11, lr}\\n"         /* 36 bytes pushed */
        "ldr.w r12, [sp, #36]\\n"        /* 5th arg: saved_in */
        "ldmia r12, {r4-r11}\\n"         /* seed r4..r11 with sentinels */
        "push.w {r12}\\n"                /* +4 bytes = 40 bytes total (8-byte AAPCS aligned!) */
        "bl blake3_servil_compress16a_thumbv8m\\n"
        "pop.w {r12}\\n"
        /* Compare r4..r11 against saved_in[0..7] into r0 (0 == all match). */
        "movs r0, #0\\n"
        "ldr.w r1, [r12, #0]\\n  eor.w r1, r1, r4\\n  orr.w r0, r0, r1\\n"
        "ldr.w r1, [r12, #4]\\n  eor.w r1, r1, r5\\n  orr.w r0, r0, r1\\n"
        "ldr.w r1, [r12, #8]\\n  eor.w r1, r1, r6\\n  orr.w r0, r0, r1\\n"
        "ldr.w r1, [r12, #12]\\n eor.w r1, r1, r7\\n  orr.w r0, r0, r1\\n"
        "ldr.w r1, [r12, #16]\\n eor.w r1, r1, r8\\n  orr.w r0, r0, r1\\n"
        "ldr.w r1, [r12, #20]\\n eor.w r1, r1, r9\\n  orr.w r0, r0, r1\\n"
        "ldr.w r1, [r12, #24]\\n eor.w r1, r1, r10\\n orr.w r0, r0, r1\\n"
        "ldr.w r1, [r12, #28]\\n eor.w r1, r1, r11\\n orr.w r0, r0, r1\\n"
        "pop.w {r4-r11, pc}\\n"
    );
}

__attribute__((naked))
static uint32_t call_checked_w36(
    uint32_t *cv,
    const uint32_t *msg9,
    const uint32_t *meta,
    const uint32_t *saved_in)
{
    __asm__ volatile(
        "push.w {r4-r11, lr}\\n"         /* 36 bytes pushed */
        "mov r12, r3\\n"                 /* 4th arg: saved_in */
        "ldmia r12, {r4-r11}\\n"
        "push.w {r12}\\n"                /* +4 bytes = 40 bytes total (8-byte AAPCS aligned!) */
        "bl blake3_servil_compress8_w36a_thumbv8m\\n"
        "pop.w {r12}\\n"
        "movs r0, #0\\n"
        "ldr.w r1, [r12, #0]\\n  eor.w r1, r1, r4\\n  orr.w r0, r0, r1\\n"
        "ldr.w r1, [r12, #4]\\n  eor.w r1, r1, r5\\n  orr.w r0, r0, r1\\n"
        "ldr.w r1, [r12, #8]\\n  eor.w r1, r1, r6\\n  orr.w r0, r0, r1\\n"
        "ldr.w r1, [r12, #12]\\n eor.w r1, r1, r7\\n  orr.w r0, r0, r1\\n"
        "ldr.w r1, [r12, #16]\\n eor.w r1, r1, r8\\n  orr.w r0, r0, r1\\n"
        "ldr.w r1, [r12, #20]\\n eor.w r1, r1, r9\\n  orr.w r0, r0, r1\\n"
        "ldr.w r1, [r12, #24]\\n eor.w r1, r1, r10\\n orr.w r0, r0, r1\\n"
        "ldr.w r1, [r12, #28]\\n eor.w r1, r1, r11\\n orr.w r0, r0, r1\\n"
        "pop.w {r4-r11, pc}\\n"
    );
}

void _start(void) {
    /* Enable CCR.UNALIGN_TRP = 1 so any unaligned word access faults immediately. */
    volatile uint32_t *ccr = (volatile uint32_t *)0xE000ED14u;
    *ccr |= (1u << 3);
    __asm__ volatile("dsb\\nisb" ::: "memory");

    uint32_t out[16];
    uint32_t out_z[16];
    uint32_t cv36[8];
    uint32_t aligned[16];
    for (uint32_t i = 0; i < NUM_CASES; i++) {
        const struct TestCase *tc = &CASES[i];
        blake3_servil_unpack16_thumbv8m(tc->block + tc->offset, aligned);
        uint32_t abi_err = call_checked(tc->cv, aligned, tc->meta, out, tc->saved);
        for (int w = 9; w < 16; w++) aligned[w] = 0;
        abi_err |= call_checked(tc->cv, aligned, tc->meta, out_z, tc->saved);
        for (int w = 0; w < 8; w++) cv36[w] = tc->cv[w];
        abi_err |= call_checked_w36(cv36, aligned, tc->meta, tc->saved);
        for (int w = 0; w < 8; w++) abi_err |= (cv36[w] ^ out_z[w]);
        put_str("CASE ");
        put_hex32(i);
        put_str(" ");
        put_hex32(abi_err);
        for (int w = 0; w < 16; w++) {
            put_str(" ");
            put_hex32(out[w]);
        }
        for (int w = 0; w < 8; w++) {
            put_str(" ");
            put_hex32(cv36[w]);
        }
        put_str("\\n");
    }
    exit_qemu(0);
}
"""


def _lld():
    for c in ("ld.lld-21", "ld.lld-19", "ld.lld-18", "ld.lld", "lld"):
        p = shutil.which(c)
        if p:
            return p, []
    # Fall back to rustup's bundled rust-lld.
    rustc = shutil.which("rustc")
    if rustc:
        sysroot = subprocess.check_output([rustc, "--print", "sysroot"], text=True).strip()
        host = next(
            line.split(":", 1)[1].strip()
            for line in subprocess.check_output([rustc, "-vV"], text=True).splitlines()
            if line.startswith("host:")
        )
        p = os.path.join(sysroot, "lib", "rustlib", host, "bin", "rust-lld")
        if os.path.exists(p):
            return p, ["-flavor", "gnu"]
    raise RuntimeError("neither ld.lld nor rust-lld found")


def _qemu():
    env_q = os.environ.get("THUMB_QEMU", "").strip()
    if env_q:
        return env_q
    for c in ("qemu-system-arm",):
        p = shutil.which(c)
        if p:
            return p
    return None


def make_cases(n):
    rng = random.Random(0x616_C07E)
    cases = []
    for i in range(n):
        cv = [rng.getrandbits(32) for _ in range(8)]
        offset = i % 4
        block_64 = bytes(rng.getrandbits(8) for _ in range(64))
        padded = bytes([0xEE] * offset) + block_64 + bytes([0xDD] * (4 - offset))
        meta = [rng.getrandbits(32), rng.getrandbits(32), rng.randrange(65), rng.getrandbits(8)]
        saved = [rng.getrandbits(32) for _ in range(8)]
        cases.append((cv, meta, offset, block_64, padded, saved))
    return cases


def run_model(code, entry, cv, block_64, meta, saved):
    cv_b = b"".join(struct.pack("<I", w) for w in cv)
    meta_b = b"".join(struct.pack("<I", w) for w in meta)
    regions = {
        "cv": Region("cv", 32, False, lambda o: BitVecVal(cv_b[o], 8), align=4),
        "block": Region("block", 64, False, lambda o: BitVecVal(block_64[o], 8), align=4),
        "meta": Region("meta", 16, False, lambda o: BitVecVal(meta_b[o], 8), align=4),
        "out": Region("out", 64, True, None, align=4),
        "stack": Region("stack", 4096, True, None, align=8),
        "return": Region("return", 0, False, None, align=4),
    }
    m = Machine(code, regions)
    for i in range(8):
        m.r[f"r{4 + i}"] = BitVecVal(saved[i], 32)
    m.r["r0"] = Ptr("cv", 0)
    m.r["r1"] = Ptr("block", 0)
    m.r["r2"] = Ptr("meta", 0)
    m.r["r3"] = Ptr("out", 0)
    thumb.run(m, entry)
    out_bytes = bytes(simplify(regions["out"].read_byte(o)).as_long() for o in range(64))
    out_words = list(struct.unpack("<16I", out_bytes))
    saved_after = [simplify(m.r[f"r{4 + i}"]).as_long() for i in range(8)]
    if saved_after != saved:
        raise AssertionError(f"model r4..r11 clobbered: {saved_after} != {saved}")
    return out_words


def run_model_w36(code, entry, cv, block_64, meta, saved):
    cv_b = b"".join(struct.pack("<I", w) for w in cv)
    meta_b = b"".join(struct.pack("<I", w) for w in meta)
    regions = {
        "cv": Region("cv", 32, True, lambda o: BitVecVal(cv_b[o], 8), align=4),
        "msg9": Region("msg9", 36, False, lambda o: BitVecVal(block_64[o], 8), align=4),
        "meta": Region("meta", 16, False, lambda o: BitVecVal(meta_b[o], 8), align=4),
        "stack": Region("stack", 4096, True, None, align=8),
        "return": Region("return", 0, False, None, align=4),
    }
    m = Machine(code, regions)
    for i in range(8):
        m.r[f"r{4 + i}"] = BitVecVal(saved[i], 32)
    m.r["r0"] = Ptr("cv", 0)
    m.r["r1"] = Ptr("msg9", 0)
    m.r["r2"] = Ptr("meta", 0)
    thumb.run(m, entry)
    out_bytes = bytes(simplify(regions["cv"].read_byte(o)).as_long() for o in range(32))
    out_words = list(struct.unpack("<8I", out_bytes))
    saved_after = [simplify(m.r[f"r{4 + i}"]).as_long() for i in range(8)]
    if saved_after != saved:
        raise AssertionError(f"w36 model r4..r11 clobbered: {saved_after} != {saved}")
    return out_words


def main():
    qemu = _qemu()
    if not qemu:
        print("cross_check_thumb: qemu-system-arm not found; nothing checked")
        return
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    cases = make_cases(n)

    src_asm = os.path.join(ROOT_DIR, "c", "blake3_scalar_thumbv8m.S")
    obj_asm = thumb.assemble(src_asm)
    syms = thumb.symbols(obj_asm)
    entry = syms["blake3_servil_compress16a_thumbv8m"]
    stop = syms["blake3_servil_compress16a_thumbv8m_end"]
    code = thumb.disassemble(obj_asm, entry, stop, section=".text.blake3_servil_compress16a_thumbv8m")
    entry_w36 = syms["blake3_servil_compress8_w36a_thumbv8m"]
    stop_w36 = syms["blake3_servil_compress8_w36a_thumbv8m_end"]
    code_w36 = thumb.disassemble(obj_asm, entry_w36, stop_w36, section=".text.blake3_servil_compress8_w36a_thumbv8m")

    d = tempfile.mkdtemp()
    with open(os.path.join(d, "cases.h"), "w") as f:
        f.write(f"#define NUM_CASES {len(cases)}u\n")
        f.write("static const struct TestCase CASES[NUM_CASES] = {\n")
        for cv, meta, offset, _b64, padded, saved in cases:
            f.write("  {\n")
            f.write("    { " + ", ".join(f"0x{w:08x}u" for w in cv) + " },\n")
            f.write("    { " + ", ".join(f"0x{w:08x}u" for w in meta) + " },\n")
            f.write(f"    {offset}u,\n")
            f.write("    { " + ", ".join(f"0x{b:02x}u" for b in padded) + " },\n")
            f.write("    { " + ", ".join(f"0x{w:08x}u" for w in saved) + " },\n")
            f.write("  },\n")
        f.write("};\n")

    c_path = os.path.join(d, "harness.c")
    o_path = os.path.join(d, "harness.o")
    ld_path = os.path.join(d, "link.ld")
    elf_path = os.path.join(d, "harness.elf")
    with open(c_path, "w") as f:
        f.write(HARNESS_C)
    with open(ld_path, "w") as f:
        f.write(LINKER_SCRIPT)

    clang = thumb._clang()
    subprocess.run(
        [clang, "--target=thumbv8m.main-none-eabi", "-mcpu=cortex-m33", "-O2", "-ffreestanding", "-nostdlib", "-c", c_path, "-o", o_path],
        check=True,
    )
    lld_bin, lld_pre = _lld()
    subprocess.run(
        [lld_bin, *lld_pre, "-T", ld_path, o_path, obj_asm, "-o", elf_path],
        check=True,
    )

    proc = subprocess.run(
        [
            qemu, "-machine", "mps2-an505", "-cpu", "cortex-m33",
            "-nographic", "-monitor", "none", "-serial", "none",
            "-semihosting-config", "enable=on,target=native",
            "-kernel", elf_path,
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )

    if not cases:
        raise AssertionError("cross_check_thumb requires at least one case")
    seen_indices = set()
    for line in (proc.stdout + "\n" + proc.stderr).splitlines():
        if not line.startswith("CASE "):
            continue
        parts = line.split()
        idx = int(parts[1], 16)
        if not (0 <= idx < len(cases)) or idx in seen_indices:
            raise AssertionError(f"unexpected or duplicate QEMU case index {idx}")
        abi_err = int(parts[2], 16)
        if abi_err != 0:
            raise AssertionError(f"case {idx}: QEMU reported callee-saved clobber mask {abi_err:#x}")
        qemu_words = [int(w, 16) for w in parts[3:19]]
        qemu_w36 = [int(w, 16) for w in parts[19:27]]
        cv, meta, _off, block_64, _padded, saved = cases[idx]
        mod_words = run_model(code, entry, cv, block_64, meta, saved)
        mod_w36 = run_model_w36(code_w36, entry_w36, cv, block_64, meta, saved)
        if qemu_words != mod_words:
            raise AssertionError(f"case {idx} compress16 mismatch:\n  QEMU : {qemu_words}\n  model: {mod_words}")
        if qemu_w36 != mod_w36:
            raise AssertionError(f"case {idx} compress8_w36 mismatch:\n  QEMU : {qemu_w36}\n  model: {mod_w36}")
        seen_indices.add(idx)

    if seen_indices != set(range(len(cases))):
        raise AssertionError(f"expected cases 0..{len(cases) - 1}, parsed {len(seen_indices)} distinct (stderr={proc.stderr!r})")
    print(f"cross_check_thumb: {len(seen_indices)}/{len(cases)} random cases (compress16 + compress8_w36, UNALIGN_TRP=1, ABI check) match QEMU cortex-m33 bit-for-bit")


LINKER_SCRIPT_M55 = """\
MEMORY {
    FLASH (rx) : ORIGIN = 0x10000000, LENGTH = 256K
    RAM  (rwx) : ORIGIN = 0x30000000, LENGTH = 256K
}
ENTRY(_start);
SECTIONS {
    .vectors ORIGIN(FLASH) : {
        LONG(ORIGIN(RAM) + LENGTH(RAM));
        LONG(_start | 1);
        FILL(0);
        . = ORIGIN(FLASH) + 0x40;
    } > FLASH
    .text : ALIGN(4) { *(.text .text.*) *(.rodata .rodata.*) } > FLASH
    .bss (NOLOAD) : ALIGN(4) { *(.bss .bss.*) } > RAM
}
"""

HARNESS_MVE_C = """\
#include <stdint.h>

extern void MVE_KERNEL(
    uint32_t *cv4,
    const uint32_t *msg4,
    const uint32_t *meta4);

struct MveCase {
    uint32_t cv4[32];
    uint32_t msg4[64];
    uint32_t meta4[16];
    uint32_t saved_r[8];
    uint32_t saved_q[16]; /* q4..q7 == d8..d15 (16 x u32) */
};

#include "mve_cases.h"

static inline uint32_t semihost(uint32_t op, uint32_t arg) {
    register uint32_t r0 __asm__("r0") = op;
    register uint32_t r1 __asm__("r1") = arg;
    __asm__ volatile("bkpt #0xab" : "+r"(r0) : "r"(r1) : "memory");
    return r0;
}

static void put_str(const char *s) {
    (void)semihost(0x04, (uint32_t)(uintptr_t)s);
}

static void put_hex32(uint32_t v) {
    static const char HEX[16] = "0123456789abcdef";
    char buf[9];
    for (int i = 0; i < 8; i++) {
        buf[i] = HEX[(v >> (28 - 4 * i)) & 0xf];
    }
    buf[8] = '\\0';
    put_str(buf);
}

static void exit_qemu(uint32_t code) {
    uint32_t blk[2] = { 0x20026u, code };
    (void)semihost(0x20, (uint32_t)(uintptr_t)blk);
    for (;;) { __asm__ volatile("wfi"); }
}

/* Call compress4_mve with caller-seeded r4..r11 and q4..q7 (d8..d15) sentinels
 * and verify every callee-saved GPR and MVE register + sp return intact. */
__attribute__((naked))
static uint32_t call_mve_checked(
    uint32_t *cv4,
    const uint32_t *msg4,
    const uint32_t *meta4,
    const uint32_t *saved_r,
    const uint32_t *saved_q)
{
    __asm__ volatile(
        "push.w {r4-r11, lr}\\n"         /* 36 bytes */
        "vpush {d8-d15}\\n"              /* +64 bytes = 100 bytes */
        "ldr.w r12, [sp, #100]\\n"       /* 5th arg: saved_q */
        "vldrw.u32 q4, [r12, #0]\\n"
        "vldrw.u32 q5, [r12, #16]\\n"
        "vldrw.u32 q6, [r12, #32]\\n"
        "vldrw.u32 q7, [r12, #48]\\n"
        "ldmia r3, {r4-r11}\\n"          /* 4th arg: saved_r -> seed r4..r11 */
        "push.w {r3, r12}\\n"            /* +8 -> 108 bytes */
        "sub.w sp, sp, #4\\n"            /* +4 -> 112 bytes (8-byte AAPCS aligned!) */
        "bl MVE_KERNEL_SYM\\n"
        "add.w sp, sp, #4\\n"
        "pop.w {r3, r12}\\n"
        /* Check r4..r11 against saved_r into r0. */
        "movs r0, #0\\n"
        "ldr.w r1, [r3, #0]\\n  eor.w r1, r1, r4\\n  orr.w r0, r0, r1\\n"
        "ldr.w r1, [r3, #4]\\n  eor.w r1, r1, r5\\n  orr.w r0, r0, r1\\n"
        "ldr.w r1, [r3, #8]\\n  eor.w r1, r1, r6\\n  orr.w r0, r0, r1\\n"
        "ldr.w r1, [r3, #12]\\n eor.w r1, r1, r7\\n  orr.w r0, r0, r1\\n"
        "ldr.w r1, [r3, #16]\\n eor.w r1, r1, r8\\n  orr.w r0, r0, r1\\n"
        "ldr.w r1, [r3, #20]\\n eor.w r1, r1, r9\\n  orr.w r0, r0, r1\\n"
        "ldr.w r1, [r3, #24]\\n eor.w r1, r1, r10\\n orr.w r0, r0, r1\\n"
        "ldr.w r1, [r3, #28]\\n eor.w r1, r1, r11\\n orr.w r0, r0, r1\\n"
        /* Check q4..q7 against saved_q via scratch buffer on stack. */
        "sub.w sp, sp, #64\\n"
        "vstrw.32 q4, [sp, #0]\\n"
        "vstrw.32 q5, [sp, #16]\\n"
        "vstrw.32 q6, [sp, #32]\\n"
        "vstrw.32 q7, [sp, #48]\\n"
        "movs r2, #0\\n"
        "1:\\n"
        "ldr.w r1, [sp, r2]\\n"
        "ldr.w r4, [r12, r2]\\n"
        "eor.w r1, r1, r4\\n"
        "orr.w r0, r0, r1\\n"
        "adds r2, #4\\n"
        "cmp r2, #64\\n"
        "bne 1b\\n"
        "add.w sp, sp, #64\\n"
        "vpop {d8-d15}\\n"
        "pop.w {r4-r11, pc}\\n"
    );
}

__attribute__((noinline, used))
void run_mve_tests(void) {
    uint32_t cv4[MVE_OUT_WORDS];
    for (uint32_t i = 0; i < NUM_MVE_CASES; i++) {
        const struct MveCase *tc = &MVE_CASES[i];
        for (int w = 0; w < 32; w++) cv4[w] = tc->cv4[w];
        for (int w = 32; w < MVE_OUT_WORDS; w++) cv4[w] = 0u;
        uint32_t abi_err = call_mve_checked(cv4, tc->msg4, tc->meta4, tc->saved_r, tc->saved_q);
        put_str("MVE ");
        put_hex32(i);
        put_str(" ");
        put_hex32(abi_err);
        for (int w = 0; w < MVE_OUT_WORDS; w++) {
            put_str(" ");
            put_hex32(cv4[w]);
        }
        put_str("\\n");
    }
    exit_qemu(0);
}

/* Naked reset entry: enable CP10+CP11 (FPU/MVE) and CCR.UNALIGN_TRP BEFORE any
 * compiler-generated prologue can emit VFP/MVE instructions. */
__attribute__((naked))
void _start(void) {
    __asm__ volatile(
        "ldr r0, =0xE000ED88\\n"
        "ldr r1, [r0]\\n"
        "orr r1, r1, #(0xF << 20)\\n"
        "str r1, [r0]\\n"
        "ldr r0, =0xE000ED14\\n"
        "ldr r1, [r0]\\n"
        "orr r1, r1, #(1 << 3)\\n"
        "str r1, [r0]\\n"
        "dsb\\n"
        "isb\\n"
        "b run_mve_tests\\n"
    );
}
"""


def make_mve_cases(n):
    rng = random.Random(0x616_00E4)
    cases = []
    for _ in range(n):
        cv4 = [rng.getrandbits(32) for _ in range(32)]
        msg4 = [rng.getrandbits(32) for _ in range(64)]
        meta4 = (
            [rng.getrandbits(32) for _ in range(4)]
            + [rng.getrandbits(32) for _ in range(4)]
            + [rng.randrange(65) for _ in range(4)]
            + [rng.getrandbits(8) for _ in range(4)]
        )
        saved_r = [rng.getrandbits(32) for _ in range(8)]
        saved_q = [rng.getrandbits(32) for _ in range(16)]
        cases.append((cv4, msg4, meta4, saved_r, saved_q))
    return cases


def run_mve_model(code, entry, cv4, msg4, meta4, saved_r, saved_q, out_words=8):
    out_u32 = 4 * out_words
    out_b = 16 * out_words
    cv4_b = b"".join(struct.pack("<I", w) for w in cv4) + b"\x00" * (out_b - 128)
    msg4_b = b"".join(struct.pack("<I", w) for w in msg4)
    meta4_b = b"".join(struct.pack("<I", w) for w in meta4)
    regions = {
        "cv4": Region("cv4", out_b, True, lambda o: BitVecVal(cv4_b[o], 8), align=4),
        "msg4": Region("msg4", 256, False, lambda o: BitVecVal(msg4_b[o], 8), align=4),
        "meta4": Region("meta4", 64, False, lambda o: BitVecVal(meta4_b[o], 8), align=4),
        "stack": Region("stack", 4096, True, None, align=8),
        "return": Region("return", 0, False, None, align=4),
    }
    m = Machine(code, regions)
    for i in range(8):
        m.r[f"r{4 + i}"] = BitVecVal(saved_r[i], 32)
    for q in range(4):
        m.set_q(f"q{4 + q}", [BitVecVal(saved_q[4 * q + l], 32) for l in range(4)])
    m.r["r0"] = Ptr("cv4", 0)
    m.r["r1"] = Ptr("msg4", 0)
    m.r["r2"] = Ptr("meta4", 0)
    thumb.run(m, entry)
    out_bytes = bytes(simplify(regions["cv4"].read_byte(o)).as_long() for o in range(out_b))
    out_words_res = list(struct.unpack(f"<{out_u32}I", out_bytes))
    if [simplify(m.r[f"r{4 + i}"]).as_long() for i in range(8)] != saved_r:
        raise AssertionError("MVE model r4..r11 clobbered")
    for q in range(4):
        got_q = [simplify(v).as_long() for v in m.qreg(f"q{4 + q}")]
        if got_q != saved_q[4 * q:4 * q + 4]:
            raise AssertionError(f"MVE model q{4 + q} clobbered")
    return out_words_res


def check_mve(qemu, n, name="blake3_servil_compress4_mve", out_words=8):
    cases = make_mve_cases(n)
    out_u32 = 4 * out_words
    src_asm = os.path.join(ROOT_DIR, "c", "blake3_mve_thumbv8m.S")
    obj_asm = thumb.assemble(src_asm, mcpu="cortex-m55")
    syms = thumb.symbols(obj_asm)
    entry = syms[name]
    stop = syms[f"{name}_end"]
    code = thumb.disassemble(obj_asm, entry, stop, mcpu="cortex-m55", section=f".text.{name}")

    d = tempfile.mkdtemp()
    with open(os.path.join(d, "mve_cases.h"), "w") as f:
        f.write(f"#define NUM_MVE_CASES {len(cases)}u\n")
        f.write("static const struct MveCase MVE_CASES[NUM_MVE_CASES] = {\n")
        for cv4, msg4, meta4, saved_r, saved_q in cases:
            f.write("  {\n")
            f.write("    { " + ", ".join(f"0x{w:08x}u" for w in cv4) + " },\n")
            f.write("    { " + ", ".join(f"0x{w:08x}u" for w in msg4) + " },\n")
            f.write("    { " + ", ".join(f"0x{w:08x}u" for w in meta4) + " },\n")
            f.write("    { " + ", ".join(f"0x{w:08x}u" for w in saved_r) + " },\n")
            f.write("    { " + ", ".join(f"0x{w:08x}u" for w in saved_q) + " },\n")
            f.write("  },\n")
        f.write("};\n")

    c_path = os.path.join(d, "mve_harness.c")
    o_path = os.path.join(d, "mve_harness.o")
    ld_path = os.path.join(d, "m55.ld")
    elf_path = os.path.join(d, "mve_harness.elf")
    with open(c_path, "w") as f:
        c_src = (
            HARNESS_MVE_C
            .replace("MVE_KERNEL_SYM", name)
            .replace("MVE_KERNEL", name)
            .replace("MVE_OUT_WORDS", str(out_u32))
        )
        f.write(c_src)
    with open(ld_path, "w") as f:
        f.write(LINKER_SCRIPT_M55)

    clang = thumb._clang()
    subprocess.run(
        [clang, "--target=thumbv8m.main-none-eabihf", "-mcpu=cortex-m55", "-O2", "-ffreestanding", "-nostdlib", "-c", c_path, "-o", o_path],
        check=True,
    )
    lld_bin, lld_pre = _lld()
    subprocess.run(
        [lld_bin, *lld_pre, "-T", ld_path, o_path, obj_asm, "-o", elf_path],
        check=True,
    )

    proc = subprocess.run(
        [
            qemu, "-machine", "mps3-an547", "-cpu", "cortex-m55",
            "-nographic", "-monitor", "none", "-serial", "none",
            "-semihosting-config", "enable=on,target=native",
            "-kernel", elf_path,
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )

    if not cases:
        raise AssertionError("check_mve requires at least one case")
    seen_indices = set()
    for line in (proc.stdout + "\n" + proc.stderr).splitlines():
        if not line.startswith("MVE "):
            continue
        parts = line.split()
        idx = int(parts[1], 16)
        if not (0 <= idx < len(cases)) or idx in seen_indices:
            raise AssertionError(f"unexpected or duplicate QEMU MVE case index {idx}")
        abi_err = int(parts[2], 16)
        if abi_err != 0:
            raise AssertionError(f"MVE case {idx}: QEMU reported callee-saved GPR/Q clobber mask {abi_err:#x}")
        qemu_words = [int(w, 16) for w in parts[3:3 + out_u32]]
        cv4, msg4, meta4, saved_r, saved_q = cases[idx]
        mod_words = run_mve_model(code, entry, cv4, msg4, meta4, saved_r, saved_q, out_words=out_words)
        if qemu_words != mod_words:
            raise AssertionError(f"MVE {name} case {idx} mismatch:\n  QEMU : {qemu_words}\n  model: {mod_words}")
        seen_indices.add(idx)

    if seen_indices != set(range(len(cases))):
        raise AssertionError(f"expected MVE cases 0..{len(cases) - 1}, parsed {len(seen_indices)} distinct (stderr={proc.stderr!r})")
    print(f"cross_check_thumb: {len(seen_indices)}/{len(cases)} random 4-lane {name} cases ({4 * len(seen_indices)} compressions, out={out_words}w, UNALIGN_TRP=1, r4..r11 + q4..q7 ABI check) match QEMU cortex-m55 bit-for-bit")


if __name__ == "__main__":
    main()
    qemu = _qemu()
    if qemu:
        n_mve = int(sys.argv[1]) if len(sys.argv) > 1 else 40
        check_mve(qemu, n_mve, "blake3_servil_compress4_mve", out_words=8)
        check_mve(qemu, n_mve, "blake3_servil_compress4_xof_mve", out_words=16)
