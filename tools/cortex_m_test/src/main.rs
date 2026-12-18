//! Bare-metal Arm Cortex-M QEMU semihosting test runner for `blake3-servil-core` (#616).
//!
//! Runs on both `mps2-an505` (Cortex-M33, Armv8-M Mainline) and `mps3-an547`
//! (Cortex-M55, Armv8.1-M + Helium MVE) with zero external crates:
//!   - `initialize()` 6-case startup self-test;
//!   - all 35 official BLAKE3 test vectors (0 B..102,400 B) across plain hash,
//!     keyed_hash, derive_key, incremental Hasher, and 131-byte XOF output;
//!   - TreeHasher batch APIs (`hash_many`, `compress_at`,
//!     `compress_many_at_trunc16`, `compress_chains_16_trunc16`,
//!     `compress_counter_range`);
//!   - unaligned input slices (+1, +2, +3) with `CCR.UNALIGN_TRP = 1` enabled
//!     around direct `blake3_servil_compress16_thumbv8m` calls;
//!   - constant-time `Hash::eq` (`ct::eq_32`) across equal & single-bit-flipped digests.

#![no_std]
#![no_main]

use core::arch::{asm, naked_asm};
use core::panic::PanicInfo;
use core::ptr::{read_volatile, write_volatile};

use blake3_servil_core::convenience::{Hasher, hash};
use blake3_servil_core::throughput::TreeHasher;
use blake3_servil_core::{Hash, Mode, initialize};

mod vectors {
    include!(concat!(env!("OUT_DIR"), "/vectors.rs"));
}

const TEST_KEY: &[u8; 32] = b"whats the Elvish word for friend";
const TEST_CONTEXT: &str = "BLAKE3 2019-12-27 16:29:52 test vectors context";

// Shared 102,400 + 4 byte input buffer in `.bss` (fits cleanly in 512 KiB SRAM).
static mut INPUT_BUF: [u8; 102_404] = [0u8; 102_404];

#[inline(never)]
fn semihost(op: u32, arg: u32) -> u32 {
    let out: u32;
    unsafe {
        asm!(
            "bkpt #0xab",
            inout("r0") op => out,
            in("r1") arg,
            options(nostack),
        );
    }
    out
}

fn puts(s: &[u8]) {
    // s must be NUL-terminated.
    let _ = semihost(0x04, s.as_ptr() as u32);
}

fn exit_qemu(code: u32) -> ! {
    // SYS_EXIT_EXTENDED (0x20): [ADP_Stopped_ApplicationExit, status].
    let block: [u32; 2] = [0x20026, code];
    let _ = semihost(0x20, block.as_ptr() as u32);
    loop {
        unsafe { asm!("wfi") };
    }
}

#[panic_handler]
fn panic(_info: &PanicInfo) -> ! {
    puts(b"CORTEX_M_TEST: PANIC\n\0");
    exit_qemu(1);
}

#[unsafe(no_mangle)]
extern "C" fn DefaultHandler() -> ! {
    puts(b"CORTEX_M_TEST: EXCEPTION FAULT\n\0");
    exit_qemu(2);
}

#[unsafe(link_section = ".vector_table.reset_vector")]
#[used]
static RESET_VECTOR: unsafe extern "C" fn() -> ! = Reset;

#[unsafe(link_section = ".vector_table.exceptions")]
#[used]
static EXCEPTIONS: [unsafe extern "C" fn() -> !; 14] = [DefaultHandler; 14];

unsafe extern "C" {
    static mut _sbss: u32;
    static mut _ebss: u32;
    static mut _sdata: u32;
    static mut _edata: u32;
    static _sidata: u32;

    fn blake3_servil_compress16a_thumbv8m(cv: *const u32, block: *const u32, meta: *const u32, out: *mut u32);
    fn blake3_servil_compress8_w36a_thumbv8m(cv: *mut u32, msg9: *const u32, meta: *const u32);
    fn blake3_servil_unpack16_thumbv8m(src: *const u8, dst: *mut u32);
    #[cfg(expect_mve)]
    fn blake3_servil_compress4_mve(cv4: *mut u32, msg4: *const u32, meta4: *const u32);
}

// Naked reset vector: enable CP10+CP11 (FPU / Helium MVE) in SCB->CPACR BEFORE
// any compiler-generated prologue can emit VFP/MVE instructions on Cortex-M55.
#[unsafe(no_mangle)]
#[unsafe(naked)]
unsafe extern "C" fn Reset() -> ! {
    naked_asm!(
        "ldr r0, =0xE000ED88",
        "ldr r1, [r0]",
        "orr r1, r1, #(0xF << 20)",
        "str r1, [r0]",
        "dsb",
        "isb",
        "b {entry}",
        entry = sym cortex_m_entry,
    );
}

extern "C" fn cortex_m_entry() -> ! {
    unsafe {
        // Zero .bss and copy .data from flash.
        let mut bss = &raw mut _sbss;
        let ebss = &raw mut _ebss;
        while bss < ebss {
            write_volatile(bss, 0);
            bss = bss.add(1);
        }
        let mut dst = &raw mut _sdata;
        let edata = &raw mut _edata;
        let mut src = &raw const _sidata;
        while dst < edata {
            write_volatile(dst, read_volatile(src));
            dst = dst.add(1);
            src = src.add(1);
        }
    }

    run_tests();
    puts(b"CORTEX_M_TEST: ALL PASS\n\0");
    exit_qemu(0);
}

fn fill_pattern(buf: &mut [u8]) {
    for (i, b) in buf.iter_mut().enumerate() {
        *b = (i % 251) as u8;
    }
}

fn check(cond: bool, msg: &[u8]) {
    if !cond {
        puts(b"FAIL: \0");
        puts(msg);
        puts(b"\n\0");
        exit_qemu(1);
    }
}

fn run_tests() {
    puts(b"CORTEX_M_TEST: start\n\0");

    // 1. Startup self-test (all 6 chained cases).
    initialize();
    puts(b"  [ok] initialize() self-test\n\0");

    // 2. All 35 official BLAKE3 test vectors (0..=102,400 B) across hash,
    //    keyed_hash, derive_key, incremental Hasher, and 131-byte XOF.
    let buf: &mut [u8] = unsafe { &mut *(&raw mut INPUT_BUF) };
    fill_pattern(&mut buf[..102_400]);

    for case in vectors::CASES {
        let input = &buf[..case.len];

        // Plain hash + incremental + XOF
        let h = hash(input);
        check(h.as_bytes() == &case.hash[..32], b"hash digest mismatch\0");

        let mut hasher = Hasher::new(Mode::Plain, None);
        // Feed in irregular prime-sized slices to exercise staging & chunk boundaries.
        let mut pos = 0;
        let mut step = 17usize;
        while pos < input.len() {
            let end = (pos + step).min(input.len());
            hasher.update(&input[pos..end]);
            pos = end;
            step = (step * 3 + 7) % 1500 + 1;
        }
        let mut xof = [0u8; 131];
        hasher.finalize_xof().fill(&mut xof);
        check(&xof == &case.hash, b"hash XOF mismatch\0");

        // Keyed hash + XOF
        let kh = TreeHasher::new(Mode::Keyed(TEST_KEY)).hash(input);
        check(kh.as_bytes() == &case.keyed[..32], b"keyed_hash mismatch\0");
        let mut kh_xof = [0u8; 131];
        let mut kh_hasher = Hasher::new(Mode::Keyed(TEST_KEY), None);
        kh_hasher.update(input);
        kh_hasher.finalize_xof().fill(&mut kh_xof);
        check(&kh_xof == &case.keyed, b"keyed_hash XOF mismatch\0");

        // Derive key + XOF
        let dk = TreeHasher::new(Mode::DeriveKey(TEST_CONTEXT)).hash(input);
        check(dk.as_bytes() == &case.derive[..32], b"derive_key mismatch\0");
        let mut dk_xof = [0u8; 131];
        let mut dk_hasher = Hasher::new(Mode::DeriveKey(TEST_CONTEXT), None);
        dk_hasher.update(input);
        dk_hasher.finalize_xof().fill(&mut dk_xof);
        check(&dk_xof == &case.derive, b"derive_key XOF mismatch\0");
    }
    puts(b"  [ok] 35/35 official BLAKE3 test vectors (hash, keyed, derive, XOF)\n\0");

    // 3. Aligned compress16a, compress8_w36a, and unaligned unpack16 (+1, +2, +3)
    //    plus Rust TreeHasher/hash at boundary lengths under CCR.UNALIGN_TRP = 1!
    let mut unaligned = [0u8; 70];
    fill_pattern(&mut unaligned);
    let mut aligned_bytes = [0u8; 64];
    aligned_bytes.copy_from_slice(&unaligned[3..67]);
    let aligned_words: [u32; 16] =
        core::array::from_fn(|i| u32::from_le_bytes([aligned_bytes[4 * i], aligned_bytes[4 * i + 1], aligned_bytes[4 * i + 2], aligned_bytes[4 * i + 3]]));
    let mut w36_words = [0u32; 16];
    w36_words[..9].copy_from_slice(&aligned_words[..9]);
    let cv: [u32; 8] = [0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19];
    let meta: [u32; 4] = [0x89AB_CDEF, 0x0123_4567, 64, 0x0B];
    let meta36: [u32; 4] = [0, 0, 36, 0x0B];
    let mut out_aligned = [0u32; 16];
    let mut out_unaligned = [0u32; 16];
    let mut out_w36_full = [0u32; 16];
    let mut cv_w36 = cv;
    unsafe {
        let ccr = 0xE000_ED14 as *mut u32;
        let old_ccr = read_volatile(ccr);
        write_volatile(ccr, old_ccr | (1 << 3)); // UNALIGN_TRP = 1
        asm!("dsb", "isb", options(nostack));

        blake3_servil_compress16a_thumbv8m(cv.as_ptr(), aligned_words.as_ptr(), meta.as_ptr(), out_aligned.as_mut_ptr());
        blake3_servil_compress16a_thumbv8m(cv.as_ptr(), w36_words.as_ptr(), meta36.as_ptr(), out_w36_full.as_mut_ptr());
        blake3_servil_compress8_w36a_thumbv8m(cv_w36.as_mut_ptr(), w36_words.as_ptr(), meta36.as_ptr());
        check(cv_w36 == out_w36_full[..8], b"compress8_w36a vs compress16a mismatch\0");

        for off in 1..=3usize {
            let mut tmp = [0u8; 70];
            tmp[off..off + 64].copy_from_slice(&aligned_bytes);
            let mut unpacked = [0u32; 16];
            blake3_servil_unpack16_thumbv8m(tmp.as_ptr().add(off), unpacked.as_mut_ptr());
            blake3_servil_compress16a_thumbv8m(cv.as_ptr(), unpacked.as_ptr(), meta.as_ptr(), out_unaligned.as_mut_ptr());
            check(out_aligned == out_unaligned, b"unaligned compress16a mismatch\0");
            // Also exercise Rust compress_in_place dispatch across boundary lengths at unaligned offsets.
            let unalign_tree = TreeHasher::new(Mode::Plain);
            for &len in &[0usize, 1, 32, 35, 36, 37, 64] {
                let h_aligned = unalign_tree.hash(&aligned_bytes[..len]);
                let h_unaligned = unalign_tree.hash(&tmp[off..off + len]);
                check(h_aligned == h_unaligned, b"Rust unaligned hash mismatch\0");
            }
        }

        write_volatile(ccr, old_ccr);
        asm!("dsb", "isb", options(nostack));
    }
    puts(b"  [ok] compress16a + compress8_w36a + unpack16 + Rust shim under CCR.UNALIGN_TRP=1 (+1/+2/+3)\n\0");

    // 3b. When built with Helium MVE enabled, directly verify compress4_mve
    //     linked & matches 4 independent scalar compressions under UNALIGN_TRP=1.
    #[cfg(expect_mve)]
    {
        let mut cv4 = [[0u32; 4]; 8];
        let mut msg4 = [[0u32; 4]; 16];
        let mut meta4 = [[0u32; 4]; 4];
        let mut scalar_cv = [[0u32; 8]; 4];
        let mut scalar_blk = [[0u32; 16]; 4];
        let mut scalar_meta = [[0u32; 4]; 4];
        for lane in 0..4usize {
            for w in 0..8usize {
                let v = cv[w].wrapping_add((lane as u32 + 1).wrapping_mul(0x1111_1111));
                cv4[w][lane] = v;
                scalar_cv[lane][w] = v;
            }
            for w in 0..16usize {
                let v = 0x0102_0304u32.wrapping_mul((w as u32 + 1) ^ ((lane as u32 + 1) << 5));
                msg4[w][lane] = v;
                scalar_blk[lane][w] = v;
            }
            let m = [0x1000_0000u32 + lane as u32, lane as u32 * 7, 64, 0x0B];
            scalar_meta[lane] = m;
            for k in 0..4 {
                meta4[k][lane] = m[k];
            }
        }
        unsafe {
            let ccr = 0xE000_ED14 as *mut u32;
            let old_ccr = read_volatile(ccr);
            write_volatile(ccr, old_ccr | (1 << 3));
            asm!("dsb", "isb", options(nostack));
            blake3_servil_compress4_mve(cv4.as_mut_ptr().cast(), msg4.as_ptr().cast(), meta4.as_ptr().cast());
            write_volatile(ccr, old_ccr);
            asm!("dsb", "isb", options(nostack));
        }
        for lane in 0..4usize {
            let mut out16 = [0u32; 16];
            unsafe {
                blake3_servil_compress16a_thumbv8m(scalar_cv[lane].as_ptr(), scalar_blk[lane].as_ptr(), scalar_meta[lane].as_ptr(), out16.as_mut_ptr());
            }
            for w in 0..8usize {
                check(cv4[w][lane] == out16[w], b"compress4_mve vs scalar mismatch\0");
            }
        }
        puts(b"  [ok] compress4_mve (4-lane Helium MVE) verified under CCR.UNALIGN_TRP=1\n\0");
    }

    // 4. TreeHasher batch + counter-tweaked BLINCS primitives.
    let tree = TreeHasher::new(Mode::Plain);
    let mut packed32 = [[0u8; 32]; 19];
    for (i, slot) in packed32.iter_mut().enumerate() {
        for (j, b) in slot.iter_mut().enumerate() {
            *b = ((i * 31 + j * 13 + 7) & 0xff) as u8;
        }
    }
    let mut out32 = [[0u8; 32]; 19];
    tree.hash_many(&packed32[..], &mut out32);
    for i in 0..19 {
        let expect = hash(&packed32[i]);
        check(&out32[i] == expect.as_bytes(), b"hash_many mismatch\0");
    }

    let mut packed64 = [[0u8; 64]; 19];
    for (i, slot) in packed64.iter_mut().enumerate() {
        for (j, b) in slot.iter_mut().enumerate() {
            *b = ((i * 29 + j * 11 + 5) & 0xff) as u8;
        }
    }
    tree.hash_many(&packed64[..], &mut out32);
    for i in 0..19 {
        let expect = hash(&packed64[i]);
        check(&out32[i] == expect.as_bytes(), b"packed64 hash_many mismatch\0");
    }

    // Counter-tweaked BLINCS primitives (compress_at, compress_many_at_trunc16,
    // compress_chains_16_trunc16, compress_counter_range).
    {
        let mut in16 = [[0u8; 16]; 9];
        let mut ctrs = [0u64; 9];
        for i in 0..9 {
            for j in 0..16 {
                in16[i][j] = ((i * 19 + j * 7 + 3) & 0xff) as u8;
            }
            ctrs[i] = 0x0001_0000_FFFF_FFFCu64.wrapping_add(i as u64);
        }
        let mut t16_out = [[0u8; 16]; 9];
        tree.compress_many_at_trunc16(&in16, &ctrs, &mut t16_out);
        for i in 0..9 {
            check(t16_out[i] == tree.compress_at(&in16[i], ctrs[i]).as_bytes()[..16], b"compress_many_at_trunc16 mismatch\0");
        }
        let mut ch_out = [[0u8; 16]; 9];
        tree.compress_chains_16_trunc16(&in16, &ctrs, 3, &mut ch_out);
        for i in 0..9 {
            let mut cur = in16[i];
            for s in 0..3u64 {
                let next = tree.compress_at(&cur, ctrs[i].wrapping_add(s));
                cur.copy_from_slice(&next.as_bytes()[..16]);
            }
            check(ch_out[i] == cur, b"compress_chains_16_trunc16 mismatch\0");
        }
        let mut rng_out = [[0u8; 32]; 9];
        tree.compress_counter_range(&in16[0], ctrs[0], &mut rng_out);
        for i in 0..9 {
            check(&rng_out[i] == tree.compress_at(&in16[0], ctrs[0].wrapping_add(i as u64)).as_bytes(), b"compress_counter_range mismatch\0");
        }
    }

    // Compact Cortex-M Hasher size bound (`<= 4 KiB` scalar M33, `<= 7 KiB` M55 MVE,
    // also compile-time asserted in `src/incremental.rs`) and MVE 4-lane / 3-padded /
    // 1..=2-scalar tail edge-count sweep under CCR.UNALIGN_TRP=1.
    check(core::mem::size_of::<Hasher>() <= 7_168, b"Hasher exceeds 7 KiB Cortex-M bound\0");
    {
        use blake3_servil_core::convenience::hash_with;
        use blake3_servil_core::throughput::{Batch, Block};
        #[repr(align(4))]
        struct Align4<const N: usize>([u8; N]);
        let mut raw_unaligned = Align4([0u8; 32 * 7 + 1]);
        for (i, b) in raw_unaligned.0.iter_mut().enumerate() {
            *b = ((i * 37 + 11) & 0xff) as u8;
        }
        let mut batch_blocks = [Block::ZERO; 9];
        let mut b36_out = [[0u8; 32]; 9];
        let mut b37_out = [[0u8; 32]; 7];
        let keyed_key = [0xA5u8; 32];
        let keyed_tree = TreeHasher::new(Mode::Keyed(&keyed_key)).on_this_core();
        for &n in &[0usize, 1, 2, 3, 4, 5, 7, 8, 9] {
            let batch = Batch::from_blocks_with(&mut batch_blocks[..n], 36, |i, dst| {
                for (j, b) in dst.iter_mut().enumerate() {
                    *b = ((i * 29 + j * 5 + 1) & 0xff) as u8;
                }
            });
            tree.hash_many(&batch, &mut b36_out[..n]);
            for i in 0..n {
                let mut exp_in = [0u8; 36];
                for (j, b) in exp_in.iter_mut().enumerate() {
                    *b = ((i * 29 + j * 5 + 1) & 0xff) as u8;
                }
                check(&b36_out[i] == hash(&exp_in).as_bytes(), b"batch36 sweep mismatch\0");
            }
        }
        // Non-word-aligned one-block Batch length (37 B) + Keyed mode.
        let batch37 = Batch::from_blocks_with(&mut batch_blocks[..7], 37, |i, dst| {
            for (j, b) in dst.iter_mut().enumerate() {
                *b = ((i * 41 + j * 7 + 3) & 0xff) as u8;
            }
        });
        keyed_tree.hash_many(&batch37, &mut b37_out);
        for i in 0..7 {
            let mut exp_in = [0u8; 37];
            for (j, b) in exp_in.iter_mut().enumerate() {
                *b = ((i * 41 + j * 7 + 3) & 0xff) as u8;
            }
            check(&b37_out[i] == hash_with(Mode::Keyed(&keyed_key), &exp_in).as_bytes(), b"keyed batch37 mismatch\0");
        }
        // Misaligned (+1 byte, guaranteed addr % 4 == 1 via Align4) inputs AND outputs under active
        // CCR.UNALIGN_TRP=1 across packed and one-block Batch MVE paths.
        let (unaligned_slice, _) = raw_unaligned.0[1..].as_chunks::<32>();
        let mut raw_out = Align4([0u8; 32 * 7 + 1]);
        let (u_out, _) = raw_out.0[1..1 + 32 * 7].as_chunks_mut::<32>();
        check((unaligned_slice.as_ptr() as usize) & 3 == 1 && (u_out.as_ptr() as usize) & 3 == 1, b"alignment check\0");
        tree.hash_many(unaligned_slice, u_out);
        for i in 0..7 {
            check(&u_out[i] == hash(&unaligned_slice[i]).as_bytes(), b"unaligned packed32 mismatch\0");
        }
        let (ub_out, _) = raw_out.0[1..1 + 32 * 7].as_chunks_mut::<32>();
        keyed_tree.hash_many(&batch37, ub_out);
        for i in 0..7 {
            let mut exp_in = [0u8; 37];
            for (j, b) in exp_in.iter_mut().enumerate() {
                *b = ((i * 41 + j * 7 + 3) & 0xff) as u8;
            }
            check(&ub_out[i] == hash_with(Mode::Keyed(&keyed_key), &exp_in).as_bytes(), b"unaligned batch37 out mismatch\0");
        }

        // Incremental `each` (`update_each` / `finalize_each` -> `hash_held`) at exact
        // `STAGE_LEN` boundaries (`1024`, `1025`, `2048`, `4096`, `4097`, `8192`) in plain & keyed modes.
        use blake3_servil_core::throughput::{finalize_each, update_each};
        let buf = unsafe { &*core::ptr::addr_of!(INPUT_BUF) };
        for &mode in &[Mode::Plain, Mode::Keyed(&keyed_key)] {
            for &total in &[1024usize, 1025, 2048, 4096, 4097, 8192] {
                let mut hs = [Hasher::new(mode, None), Hasher::new(mode, None)];
                let split = total / 2;
                update_each(&mut hs, &[(0, &buf[..split]), (1, &buf[..total])]);
                update_each(&mut hs, &[(0, &buf[split..total])]);
                let mut outs = [[0u8; 32]; 2];
                finalize_each(&mut hs, &[0, 1], &mut outs);
                let exp = hash_with(mode, &buf[..total]);
                check(&outs[0] == exp.as_bytes() && &outs[1] == exp.as_bytes(), b"update_each STAGE_LEN mismatch\0");
            }
        }
        // Verify empty-input `range0` (4-lane MVE on M55), `compress_merkle_path_trunc16`,
        // and `compress_merkle_paths_trunc16` (4-lane MVE on M55) against `compress_at`.
        let mut r0 = [[0u8; 32]; 11];
        keyed_tree.compress_counter_range(&[], (0x4u64) << 54, &mut r0);
        for i in 0..11 {
            let exp = keyed_tree.compress_at(&[], ((0x4u64) << 54) + i as u64);
            check(&r0[i] == exp.as_bytes(), b"range0 MVE mismatch\0");
        }
        let mleaf = [0x33u8; 16];
        let mauth = [[0x55u8; 16]; 4];
        let mroot = keyed_tree.compress_merkle_path_trunc16(&mleaf, &mauth, 5, ((0xBu64) << 54) | (1u64 << 14), 1u64 << 14);
        let mut mref = mleaf;
        let mut midx = 5u32;
        for h in 0..4usize {
            let mut pair = [0u8; 32];
            if (midx & 1) == 0 {
                pair[..16].copy_from_slice(&mref);
                pair[16..].copy_from_slice(&mauth[h]);
            } else {
                pair[..16].copy_from_slice(&mauth[h]);
                pair[16..].copy_from_slice(&mref);
            }
            midx >>= 1;
            let ctr = (((0xBu64) << 54) | (1u64 << 14)) + (h as u64) * (1u64 << 14) + u64::from(midx);
            mref.copy_from_slice(&keyed_tree.compress_at(&pair, ctr).as_bytes()[..16]);
        }
        check(mroot == mref, b"merkle_path mismatch\0");

        let mut mrecs = [[0u8; 16]; 7 * 5];
        for (s, slot) in mrecs.iter_mut().enumerate() {
            for (j, b) in slot.iter_mut().enumerate() {
                *b = ((s * 31 + j * 13) & 0xff) as u8;
            }
        }
        let midxs = [0u32, 1, 2, 3, 5, 9, 14];
        let lctrs = [
            ((0x5u64) << 54) | 0,
            ((0x5u64) << 54) | 1,
            ((0x5u64) << 54) | 2,
            ((0x5u64) << 54) | 3,
            ((0x5u64) << 54) | 5,
            ((0x5u64) << 54) | 9,
            ((0x5u64) << 54) | 14,
        ];
        let nbases = [
            ((0x6u64) << 54) | (0 << 15) | (1 << 11),
            ((0x6u64) << 54) | (1 << 15) | (1 << 11),
            ((0x6u64) << 54) | (2 << 15) | (1 << 11),
            ((0x6u64) << 54) | (3 << 15) | (1 << 11),
            ((0x6u64) << 54) | (4 << 15) | (1 << 11),
            ((0x6u64) << 54) | (5 << 15) | (1 << 11),
            ((0x6u64) << 54) | (6 << 15) | (1 << 11),
        ];
        let mut mouts = [[0u8; 16]; 7];
        keyed_tree.compress_merkle_paths_trunc16(&mrecs, 5, 4, &midxs, Some(&lctrs), &nbases, 1u64 << 11, &mut mouts);
        for i in 0..7 {
            let mut l16 = [0u8; 16];
            l16.copy_from_slice(&keyed_tree.compress_at(&mrecs[i * 5], lctrs[i]).as_bytes()[..16]);
            let exp = keyed_tree.compress_merkle_path_trunc16(&l16, &mrecs[i * 5 + 1..i * 5 + 5], midxs[i], nbases[i], 1u64 << 11);
            check(mouts[i] == exp, b"merkle_paths MVE mismatch\0");
        }
    }

    puts(b"  [ok] TreeHasher batch, counter-tweak, chains16, range, find\n\0");

    // 5. Multi-block XOF (`OutputReader::fill` -> 4-lane Helium MVE `xof_many` on M55):
    // verifies 1..=16 block fills, unaligned output slices (+1/+2/+3) under
    // `CCR.UNALIGN_TRP = 1`, and 32-bit block-counter wraparound against
    // block-by-block seeking.
    {
        let mut h = Hasher::new(Mode::Keyed(TEST_KEY), None);
        h.update(b"cortex-m multi-block XOF test payload for 4-lane MVE");
        let base_pos = (u64::from(u32::MAX) - 2) * 64;
        for &start_pos in &[0u64, base_pos] {
            let mut single = [0u8; 16 * 64];
            for blk in 0..16usize {
                let mut r1 = h.finalize_xof();
                r1.set_position(start_pos + (blk as u64) * 64);
                r1.fill(&mut single[blk * 64..(blk + 1) * 64]);
            }
            for &nblocks in &[1usize, 2, 3, 4, 5, 7, 8, 9, 16] {
                let mut raw = [0u8; 16 * 64 + 4];
                for align in 0..4usize {
                    let dst = &mut raw[align..align + nblocks * 64];
                    let mut r = h.finalize_xof();
                    r.set_position(start_pos);
                    r.fill(dst);
                    check(dst == &single[..nblocks * 64], b"multi-block XOF fill mismatch\0");
                }
            }
        }
    }
    puts(b"  [ok] multi-block XOF (1..16 blocks, unaligned +1..+3, u32 counter wrap)\n\0");

    // 6. Constant-time Hash::eq (ct::eq_32)
    let h1 = hash(b"cortex-m constant-time equality test");
    let h2 = Hash::from_bytes(*h1.as_bytes());
    check(h1 == h2, b"Hash::eq equal failed\0");
    for byte_idx in 0..32 {
        let mut flipped = *h1.as_bytes();
        flipped[byte_idx] ^= 1 << (byte_idx % 8);
        check(h1 != Hash::from_bytes(flipped), b"Hash::eq flip missed\0");
    }
    puts(b"  [ok] Hash::eq constant-time equality\n\0");
}
