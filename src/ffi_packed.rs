//! Direct-load SIMD kernels for contiguous `Packed<16>`, `Packed<32>`, and `Packed<64>`
//! batches across AVX-512, AVX2, Apple/AArch64 SME2, and AArch64 NEON `8+3`
//! (#501, #583, #639).
//!
//! Full groups read contiguous messages without expanding them to blocks.
//! Ordinary hashes write 32 bytes; counter-tweaked calls can truncate to 16.
//! On AArch64 NEON,
//! `8..=10`-message remainders also finish in one 11-lane call — in place over
//! the final 11 messages when a prior group already ran (`done > 0`, zero
//! scratch and zero copies), or via an out-of-line size-matched `[[u8; N]; 11]`
//! input scratch (`176`/`352`/`704` B) and `[[u8; OUT]; 11]` output
//! scratch for a lone `8..=10`-message batch (#583).

use crate::{CHUNK_END, CHUNK_START, CVWords, OUT_LEN, ROOT, platform::Platform};

/// Bit 8 of `root_flags` requests 16-byte truncated digests (`OUT == 16`).
#[cfg_attr(not(any(target_arch = "x86_64", target_arch = "aarch64")), allow(dead_code))]
const PACKED_TRUNC16_BIT: u32 = 0x100;

/// Minimum AArch64 NEON remainder count hashed by padding into one 11-lane
/// `blake3_servil_neon_p11_packed{16,32,64}` call instead of expanding into a
/// 1 KiB block buffer and calling the `p8`/`p9`/`pn10` parent plans (#583).
///
/// Measured on Apple M6 (`mac-m6-timing`, `on_this_core()`, `Mode::Keyed`,
/// min of 9 x 20k warm calls, ns/call; jobs
/// `20261128T002745Z-john-example-blincs583586-{base3,cand3}`):
/// - `w = 7` / `18` are faster unpadded on `p7` (`Packed<32>`: `120.3` vs
///   `128.1 ns`, `242.2` vs `255.2 ns`), so padding starts at `8`.
/// - `w = 8..=10`: `Packed<16>` `139.0..146.1 -> 126.0..131.4 ns` (-6.9%..-13.3%),
///   `Packed<32>` `141.4..149.7 -> 128.3..130.0 ns` (-9.3%..-13.2%).
/// - `w = 19..=21`: `Packed<16>` `251.2..265.2 -> 244.0..245.1 ns` (-2.9%..-7.6%),
///   `Packed<32>` `258.0..275.5 -> 253.4..257.0 ns` (-1.4%..-6.7%).
///
/// Re-measuring the earlier inlined fixed-528-byte scratch (`67bf3eb6`, job
/// `20261128T034802Z-john-example-blincs586`) showed `+4.3..+8.5 ns` overhead
/// on tails and `+384 B` on `many::hash_packed`'s common frame. When a prior
/// group already ran (`done > 0`), at least 11 contiguous messages exist in
/// place, so the tail re-runs the final 11 slots directly (overlapping
/// `11 - rem` already-computed slots) with zero scratch or copies; only a lone
/// `8..=10` batch uses the out-of-line size-matched `neon_packed_tail::<N>`
/// (`[[0u8; N]; 11]`) scratch.
#[cfg(target_arch = "aarch64")]
const NEON_PACKED_PAD_MIN: usize = 8;

/// Minimum remainder for per-lane tweaked NEON `8+3` padding (beats serial
/// scalar `compress_in_place` from 3 lanes up).
#[cfg(target_arch = "aarch64")]
const NEON_TWEAK_PAD_MIN: usize = 3;

#[cfg(target_arch = "aarch64")]
#[inline]
fn neon_packed_tweak_kernel(len: usize) -> unsafe extern "C" fn(*const u8, u64, *const u32, u32, *mut u8, *const u64) {
    match len {
        16 => ffi_neon::blake3_servil_neon_p11_packed_tweak16,
        32 => ffi_neon::blake3_servil_neon_p11_packed_tweak32,
        64 => ffi_neon::blake3_servil_neon_p11_packed_tweak64,
        _ => unreachable!("asserted tweak len in {{16, 32, 64}}"),
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(never)]
fn neon_packed_tweak_tail<const N: usize, const OUT: usize>(input: &[u8], counters: &[u64], key: &CVWords, root_flags: u32, outputs: &mut [[u8; OUT]]) {
    const { assert!(N == 16 || N == 32 || N == 64, "tweak messages are 16, 32, or 64 bytes") };
    const { assert!(OUT == 16 || OUT == 32, "packed outputs are 16 or 32 bytes") };
    let rem = outputs.len();
    assert!((NEON_TWEAK_PAD_MIN..11).contains(&rem), "NEON tweak tail count must be in {NEON_TWEAK_PAD_MIN}..11");
    assert_eq!(counters.len(), rem, "NEON tweak tail counters size mismatch");
    assert_eq!(input.len(), rem * N, "NEON tweak tail input size mismatch");
    let kernel = neon_packed_tweak_kernel(N);
    let mut pad_in = core::mem::MaybeUninit::<[[u8; N]; 11]>::uninit();
    if N > 0 {
        // Sound: `pad_in` holds `11 * N` bytes; we initialize `[0..input.len()]`
        // from `input` and zero `[input.len()..11 * N]` so all `11 * N` bytes
        // read by the assembly kernel are initialized.
        unsafe {
            let dst = pad_in.as_mut_ptr().cast::<u8>();
            core::ptr::copy_nonoverlapping(input.as_ptr(), dst, input.len());
            core::ptr::write_bytes(dst.add(input.len()), 0, 11 * N - input.len());
        }
    }
    let mut pad_ctrs = core::mem::MaybeUninit::<[u64; 11]>::uninit();
    // Sound: initializes `[0..rem]` from `counters` and zeros `[rem..11]`.
    unsafe {
        let dst = pad_ctrs.as_mut_ptr().cast::<u64>();
        core::ptr::copy_nonoverlapping(counters.as_ptr(), dst, rem);
        core::ptr::write_bytes(dst.add(rem), 0, 11 - rem);
    }
    let mut pad_out = core::mem::MaybeUninit::<[[u8; OUT]; 11]>::uninit();
    crate::ran_kernel(kernel as *const ());
    // Sound: AArch64 NEON is mandatory on `Platform::NEON`/`SME2`; `kernel`
    // matches `N`, `pad_in` holds `11 * N` initialized readable bytes,
    // `pad_ctrs` holds 11 initialized `u64` counters, and `pad_out` holds 11
    // writable `OUT`-byte slots wholly written by the kernel.
    unsafe {
        kernel(pad_in.as_ptr().cast(), 1, key.as_ptr(), root_flags, pad_out.as_mut_ptr().cast(), pad_ctrs.as_ptr().cast());
        core::ptr::copy_nonoverlapping(pad_out.as_ptr().cast::<[u8; OUT]>(), outputs.as_mut_ptr(), rem);
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn neon_packed_kernel(len: usize) -> unsafe extern "C" fn(*const u8, u64, *const u32, u32, *mut u8) {
    match len {
        16 => ffi_neon::blake3_servil_neon_p11_packed16,
        32 => ffi_neon::blake3_servil_neon_p11_packed32,
        64 => ffi_neon::blake3_servil_neon_p11_packed64,
        _ => unreachable!("asserted len in {{16, 32, 64}}"),
    }
}

#[cfg(all(test, target_arch = "aarch64"))]
std::thread_local! {
    /// When `Some`, records `(inputs_ptr, outputs_ptr, groups)` for each NEON
    /// packed FFI invocation on this thread, letting tests distinguish in-place
    /// tails from stack-scratch tails without growing during unrelated tests.
    static NEON_PACKED_CALLS: core::cell::RefCell<Option<std::vec::Vec<(usize, usize, u64)>>> = const { core::cell::RefCell::new(None) };
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn call_neon_packed(
    kernel: unsafe extern "C" fn(*const u8, u64, *const u32, u32, *mut u8),
    inputs: *const u8,
    groups: u64,
    key: *const u32,
    root_flags: u32,
    outputs: *mut u8,
) {
    crate::ran_kernel(kernel as *const ());
    #[cfg(test)]
    let _ = NEON_PACKED_CALLS.try_with(|c| {
        if let Some(log) = c.borrow_mut().as_mut() {
            log.push((inputs as usize, outputs as usize, groups));
        }
    });
    // Sound: forwarded from caller's `unsafe fn` contract (`11 * groups * len`
    // readable input bytes and `11 * groups` writable 32-byte output slots).
    unsafe {
        kernel(inputs, groups, key, root_flags, outputs);
    }
}

/// Minimum x86-64 AVX-512 / AVX2 remainder padded directly into a packed SIMD
/// kernel (`32`/`16`-lane AVX-512 or `8`-lane AVX2) rather than falling back to
/// `hash_packed_expand` (`Block::ZERO` + `output8`/`output16` descriptors;
/// measured on EPYC 9255 / Ice Lake / Zen 3 at `-22%..-56%` faster).
#[cfg(target_arch = "x86_64")]
const X86_PACKED_PAD_MIN: usize = 3;
/// Minimum remainder for zero-copy in-place overlapping 8-lane AVX2 tail when
/// `done > 0` (beats 2 serial calls on Zen 3 for `N = 18 = 16 + 2`).
#[cfg(target_arch = "x86_64")]
const X86_PACKED_OVERLAP_MIN: usize = 2;

#[cfg(target_arch = "x86_64")]
#[inline]
fn avx512_packed_tweak_x32_kernel(len: usize) -> unsafe extern "sysv64" fn(*const u8, u64, *const u32, u32, *mut u8, *const u64) {
    match len {
        16 => ffi_x86::blake3_servil_avx512_packed_tweak16_x32,
        32 => ffi_x86::blake3_servil_avx512_packed_tweak32_x32,
        64 => ffi_x86::blake3_servil_avx512_packed_tweak64_x32,
        _ => unreachable!("asserted tweak len in {{16, 32, 64}}"),
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn avx512_packed_tweak_kernel(len: usize) -> unsafe extern "sysv64" fn(*const u8, u64, *const u32, u32, *mut u8, *const u64) {
    match len {
        16 => ffi_x86::blake3_servil_avx512_packed_tweak16,
        32 => ffi_x86::blake3_servil_avx512_packed_tweak32,
        64 => ffi_x86::blake3_servil_avx512_packed_tweak64,
        _ => unreachable!("asserted tweak len in {{16, 32, 64}}"),
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn avx2_packed_tweak_p9_kernel(len: usize) -> unsafe extern "sysv64" fn(*const u8, u64, *const u32, u32, *mut u8, *const u64) {
    match len {
        16 => ffi_x86::blake3_servil_avx2_packed_tweak16_p9,
        32 => ffi_x86::blake3_servil_avx2_packed_tweak32_p9,
        64 => ffi_x86::blake3_servil_avx2_packed_tweak64_p9,
        _ => unreachable!("asserted tweak len in {{16, 32, 64}}"),
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn avx2_packed_tweak_kernel(len: usize) -> unsafe extern "sysv64" fn(*const u8, u64, *const u32, u32, *mut u8, *const u64) {
    match len {
        16 => ffi_x86::blake3_servil_avx2_packed_tweak16,
        32 => ffi_x86::blake3_servil_avx2_packed_tweak32,
        64 => ffi_x86::blake3_servil_avx2_packed_tweak64,
        _ => unreachable!("asserted tweak len in {{16, 32, 64}}"),
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
fn x86_packed_tweak_tail<const N: usize, const OUT: usize, const W: usize>(
    kernel: unsafe extern "sysv64" fn(*const u8, u64, *const u32, u32, *mut u8, *const u64),
    input: &[u8],
    counters: &[u64],
    key: &CVWords,
    root_flags: u32,
    outputs: &mut [[u8; OUT]],
) {
    const { assert!(N == 16 || N == 32 || N == 64, "tweak messages are 16, 32, or 64 bytes") };
    const { assert!(OUT == 16 || OUT == 32, "packed outputs are 16 or 32 bytes") };
    const { assert!(W == 8 || W == 16 || W == 32, "x86 packed tweak tail width is 8, 16, or 32") };
    let rem = outputs.len();
    assert!((X86_PACKED_PAD_MIN..W).contains(&rem), "x86 tweak tail count must be in {X86_PACKED_PAD_MIN}..{W}");
    assert_eq!(counters.len(), rem, "x86 tweak tail counters size mismatch");
    assert_eq!(input.len(), rem * N, "x86 tweak tail input size mismatch");
    let mut pad_in = core::mem::MaybeUninit::<[[u8; N]; W]>::uninit();
    if N > 0 {
        // Sound: `pad_in` holds `W * N` bytes; we initialize `[0..input.len()]`
        // from `input` and zero `[input.len()..W * N]`.
        unsafe {
            let dst = pad_in.as_mut_ptr().cast::<u8>();
            core::ptr::copy_nonoverlapping(input.as_ptr(), dst, input.len());
            core::ptr::write_bytes(dst.add(input.len()), 0, W * N - input.len());
        }
    }
    let mut pad_ctrs = core::mem::MaybeUninit::<[u64; W]>::uninit();
    // Sound: initializes `[0..rem]` from `counters` and zeros `[rem..W]`.
    unsafe {
        let dst = pad_ctrs.as_mut_ptr().cast::<u64>();
        core::ptr::copy_nonoverlapping(counters.as_ptr(), dst, rem);
        core::ptr::write_bytes(dst.add(rem), 0, W - rem);
    }
    let mut pad_out = core::mem::MaybeUninit::<[[u8; OUT]; W]>::uninit();
    crate::ran_kernel(kernel as *const ());
    // Sound: caller verified AVX-512 (W in {16, 32}) or AVX2 (W == 8), `kernel`
    // matches `(N, W)`, `pad_in` holds `W * N` initialized readable bytes,
    // `pad_ctrs` holds `W` initialized `u64` counters, and `pad_out` holds `W`
    // writable `OUT`-byte slots wholly written by the kernel.
    unsafe {
        kernel(pad_in.as_ptr().cast(), 1, key.as_ptr(), root_flags, pad_out.as_mut_ptr().cast(), pad_ctrs.as_ptr().cast());
        core::ptr::copy_nonoverlapping(pad_out.as_ptr().cast::<[u8; OUT]>(), outputs.as_mut_ptr(), rem);
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn avx512_packed_x32_kernel(len: usize) -> unsafe extern "sysv64" fn(*const u8, u64, *const u32, u32, *mut u8) {
    match len {
        16 => ffi_x86::blake3_servil_avx512_packed16_x32,
        32 => ffi_x86::blake3_servil_avx512_packed32_x32,
        64 => ffi_x86::blake3_servil_avx512_packed64_x32,
        _ => unreachable!("asserted len in {{16, 32, 64}}"),
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn avx512_packed_kernel(len: usize) -> unsafe extern "sysv64" fn(*const u8, u64, *const u32, u32, *mut u8) {
    match len {
        16 => ffi_x86::blake3_servil_avx512_packed16,
        32 => ffi_x86::blake3_servil_avx512_packed32,
        64 => ffi_x86::blake3_servil_avx512_packed64,
        _ => unreachable!("asserted len in {{16, 32, 64}}"),
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn avx2_packed_kernel(len: usize) -> unsafe extern "sysv64" fn(*const u8, u64, *const u32, u32, *mut u8) {
    match len {
        16 => ffi_x86::blake3_servil_avx2_packed16,
        32 => ffi_x86::blake3_servil_avx2_packed32,
        _ => unreachable!("asserted len in {{16, 32}}"),
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
fn x86_packed_tail<const N: usize, const W: usize>(
    kernel: unsafe extern "sysv64" fn(*const u8, u64, *const u32, u32, *mut u8),
    input: &[u8],
    key: &CVWords,
    root_flags: u32,
    outputs: &mut [[u8; OUT_LEN]],
) {
    const { assert!(N == 16 || N == 32 || N == 64, "packed messages are 16, 32, or 64 bytes") };
    const { assert!(W == 8 || W == 16, "ordinary x86 packed tails use 8 or 16 lanes") };
    let rem = outputs.len();
    assert!((X86_PACKED_PAD_MIN..W).contains(&rem), "x86 packed tail count must be in {X86_PACKED_PAD_MIN}..{W}");
    assert_eq!(input.len(), rem * N, "x86 packed tail input size mismatch");
    let mut pad_in = core::mem::MaybeUninit::<[[u8; N]; W]>::uninit();
    // Sound: `pad_in` holds `W * N` bytes; we initialize `[0..input.len()]`
    // from `input` and zero `[input.len()..W * N]` so all `W * N` bytes
    // read by the assembly kernel are initialized.
    unsafe {
        let dst = pad_in.as_mut_ptr().cast::<u8>();
        core::ptr::copy_nonoverlapping(input.as_ptr(), dst, input.len());
        core::ptr::write_bytes(dst.add(input.len()), 0, W * N - input.len());
    }
    let mut pad_out = core::mem::MaybeUninit::<[[u8; OUT_LEN]; W]>::uninit();
    crate::ran_kernel(kernel as *const ());
    // Sound: caller verified AVX-512 (W == 16) or AVX2 (W == 8), `kernel`
    // matches `(N, W)`, `pad_in` holds `W * N` initialized readable bytes, and
    // `pad_out` holds `W` full digests wholly written by the kernel.
    unsafe {
        kernel(pad_in.as_ptr().cast(), 1, key.as_ptr(), root_flags, pad_out.as_mut_ptr().cast());
        core::ptr::copy_nonoverlapping(pad_out.as_ptr().cast::<[u8; OUT_LEN]>(), outputs.as_mut_ptr(), rem);
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(never)]
fn neon_packed_tail<const N: usize>(input: &[u8], key: &CVWords, root_flags: u32, outputs: &mut [[u8; OUT_LEN]]) {
    const { assert!(N == 16 || N == 32 || N == 64, "packed messages are 16, 32, or 64 bytes") };
    let rem = outputs.len();
    assert!((NEON_PACKED_PAD_MIN..11).contains(&rem), "NEON packed tail count must be in {NEON_PACKED_PAD_MIN}..11");
    assert_eq!(input.len(), rem * N, "NEON packed tail input size mismatch");
    let kernel = neon_packed_kernel(N);
    let mut pad_in = core::mem::MaybeUninit::<[[u8; N]; 11]>::uninit();
    // Sound: `pad_in` holds `11 * N` bytes; we initialize `[0..input.len()]`
    // from `input` and zero `[input.len()..11 * N]` so all `11 * N` bytes
    // read by the assembly kernel are initialized.
    unsafe {
        let dst = pad_in.as_mut_ptr().cast::<u8>();
        core::ptr::copy_nonoverlapping(input.as_ptr(), dst, input.len());
        core::ptr::write_bytes(dst.add(input.len()), 0, 11 * N - input.len());
    }
    let mut pad_out = core::mem::MaybeUninit::<[[u8; OUT_LEN]; 11]>::uninit();
    // Sound: AArch64 NEON is mandatory on `Platform::NEON`/`SME2`; `kernel`
    // matches `N`, so `pad_in` holds `11 * N` initialized readable bytes and
    // `pad_out` holds 11 full digests wholly written by the kernel.
    unsafe {
        call_neon_packed(kernel, pad_in.as_ptr().cast(), 1, key.as_ptr(), root_flags, pad_out.as_mut_ptr().cast());
        core::ptr::copy_nonoverlapping(pad_out.as_ptr().cast::<[u8; OUT_LEN]>(), outputs.as_mut_ptr(), rem);
    }
}

/// Hash full SIMD groups (and padded or overlapping small-batch remainders on
/// x86-64 AVX-512/AVX2 and AArch64 NEON) of `len`-byte packed messages (`len`
/// in `{16, 32, 64}`) on `platform`, writing one `OUT`-byte digest (`16` or
/// `32`) per message to `outputs` and returning the number of messages hashed.
///
/// Requires `input.len() == len * outputs.len()`.
/// Shared AArch64 packed-group dispatch ladder (16-lane SME2 -> 11-lane NEON
/// -> overlapping or padded 11-lane NEON tail), monomorphized over the
/// plain and per-lane-counter kernels.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn run_packed_aarch64<const OUT: usize>(
    outputs: &mut [[u8; OUT]],
    platform: Platform,
    pad_min: usize,
    mut run_sme2: impl FnMut(&mut [[u8; OUT]], usize) -> bool,
    mut run_neon: impl FnMut(&mut [[u8; OUT]], usize, usize),
    mut pad_neon: impl FnMut(&mut [[u8; OUT]]),
) -> usize {
    let total = outputs.len();
    let mut done = 0usize;
    if matches!(platform, Platform::SME2 { .. }) {
        let groups = total / 16;
        if groups > 0 && run_sme2(outputs, groups) {
            done += groups * 16;
        }
    }
    if matches!(platform, Platform::NEON { .. } | Platform::SME2 { .. }) {
        let rem = total - done;
        let groups = rem / 11;
        if groups > 0 {
            run_neon(outputs, done, groups);
            done += groups * 11;
        }
        let rem = total - done;
        if rem >= pad_min {
            if done > 0 {
                run_neon(outputs, total - 11, 1);
            } else {
                pad_neon(outputs);
            }
            done += rem;
        }
    }
    done
}

/// Shared x86-64 packed-group dispatch ladder (AVX-512 32 -> 16 -> AVX2 8,
/// with overlapping or padded tails), monomorphized over the plain and
/// per-lane-counter kernels.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn run_packed_x86<const OUT: usize>(
    outputs: &mut [[u8; OUT]],
    platform: Platform,
    wide: bool,
    allow_avx2: bool,
    mut run32: impl FnMut(&mut [[u8; OUT]], usize, usize),
    pad32: Option<impl FnOnce(&mut [[u8; OUT]])>,
    mut run16: impl FnMut(&mut [[u8; OUT]], usize, usize),
    mut pad16: impl FnMut(&mut [[u8; OUT]]),
    mut run8: impl FnMut(&mut [[u8; OUT]], usize, usize),
    mut pad8: impl FnMut(&mut [[u8; OUT]]),
) -> usize {
    let total = outputs.len();
    let mut done = 0usize;
    if matches!(platform, Platform::AVX512 { .. }) {
        let groups32 = total / 32;
        if groups32 > 0 {
            run32(outputs, 0, groups32);
            done += groups32 * 32;
        }
        let rem = total - done;
        // Reuse a hot x32 kernel by overlapping the last group. Only the
        // counter-tweaked path also pads a lone 17..=31-message batch.
        if wide && rem >= 17 {
            if done > 0 {
                run32(outputs, total - 32, 1);
                return total;
            }
            if let Some(pad) = pad32 {
                pad(outputs);
                return total;
            }
        }
        let rem = total - done;
        let groups = rem / 16;
        if groups > 0 {
            run16(outputs, done, groups);
            done += groups * 16;
        }
        let rem = total - done;
        // On wide AVX-512 (Zen 5), 16-lane AVX-512 beats AVX2 and `output16`
        // for `rem in 3..=15`; on !wide (Ice Lake), `rem in 9..=15` uses
        // 16-lane AVX-512 while `3..=8` falls through to 8-lane AVX2.
        if rem >= X86_PACKED_PAD_MIN && (wide || rem >= 9) {
            if done > 0 {
                run16(outputs, total - 16, 1);
            } else {
                pad16(outputs);
            }
            done += rem;
        }
    }
    if matches!(platform, Platform::AVX2 { .. } | Platform::AVX512 { .. }) && allow_avx2 {
        let rem = total - done;
        let groups = rem / 8;
        if groups > 0 {
            run8(outputs, done, groups);
            done += groups * 8;
        }
        let rem = total - done;
        let min_pad = if done > 0 { X86_PACKED_OVERLAP_MIN } else { X86_PACKED_PAD_MIN };
        if rem >= min_pad {
            if done > 0 {
                run8(outputs, total - 8, 1);
            } else {
                pad8(outputs);
            }
            done += rem;
        }
    }
    done
}

/// Hash full SIMD groups (and padded or overlapping remainders on x86-64
/// AVX-512/AVX2, AArch64 SME2/NEON, RISC-V RVV, and Cortex-M55 Helium MVE) of
/// `len`-byte packed messages (`len` in `{16, 32, 64}`),
/// returning the number of messages hashed.
#[cfg_attr(not(any(target_arch = "x86_64", target_arch = "aarch64")), allow(unused_variables, unused_mut))]
pub(crate) fn hash_packed_groups(input: &[u8], len: usize, key: &CVWords, flags: u8, outputs: &mut [[u8; OUT_LEN]], platform: Platform) -> usize {
    assert!(matches!(len, 16 | 32 | 64), "packed messages are 16, 32, or 64 bytes, not {len}");
    assert_eq!(input.len(), len.checked_mul(outputs.len()).expect("packed input size overflow"), "packed input length must equal len * outputs.len()");
    let root_flags = flags | CHUNK_START | CHUNK_END | ROOT;

    #[cfg(target_arch = "aarch64")]
    {
        let root_flags = u32::from(root_flags);
        run_packed_aarch64(
            outputs,
            platform,
            NEON_PACKED_PAD_MIN,
            |outputs, groups| {
                let kernel: unsafe extern "C" fn(*const u8, *const u32, u32, *mut u8, u64) -> u64 = match len {
                    16 => ffi_sme2::blake3_servil_sme2_packed16,
                    32 => ffi_sme2::blake3_servil_sme2_packed32,
                    64 => ffi_sme2::blake3_servil_sme2_packed64,
                    _ => unreachable!("asserted len in {{16, 32, 64}}"),
                };
                // Sound: `Platform::SME2` verified SME2; `input` and `outputs` cover `16 * groups` lanes.
                // The kernel verifies SVL == 16 via `rdsvl` before touching ZA/streaming state.
                let svl = unsafe { kernel(input.as_ptr(), key.as_ptr(), root_flags, outputs.as_mut_ptr().cast(), crate::proved_groups(groups)) };
                if svl == 16 {
                    crate::ran_kernel(kernel as *const ());
                    true
                } else {
                    false
                }
            },
            |outputs, start, groups| {
                let kernel = neon_packed_kernel(len);
                // Sound: AArch64 NEON is mandatory on `Platform::NEON`/`SME2`; slices cover `11 * groups` lanes from `start`.
                unsafe {
                    call_neon_packed(
                        kernel,
                        input[start * len..].as_ptr(),
                        crate::proved_groups(groups),
                        key.as_ptr(),
                        root_flags,
                        outputs[start..].as_mut_ptr().cast(),
                    );
                }
            },
            |outputs| match len {
                16 => neon_packed_tail::<16>(input, key, root_flags, outputs),
                32 => neon_packed_tail::<32>(input, key, root_flags, outputs),
                64 => neon_packed_tail::<64>(input, key, root_flags, outputs),
                _ => unreachable!("asserted len in {{16, 32, 64}}"),
            },
        )
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut done = 0usize;

        #[cfg(target_arch = "x86_64")]
        {
            done += hash_packed_groups_x86(input, len, key, root_flags, outputs, platform, crate::platform::wide_avx512());
        }

        #[cfg(target_arch = "riscv64")]
        if matches!(platform, Platform::RiscvZve32x | Platform::RiscvZvkb) {
            // Sound: `Platform::RiscvZve32x`/`RiscvZvkb` verified RVV (+Zvkb) and VLEN >= 128.
            done += unsafe { crate::riscv::hash_packed_rvv(input, len, key, root_flags, outputs, matches!(platform, Platform::RiscvZvkb)) };
        }

        #[cfg(all(target_arch = "arm", blake3_cortex_m_mve))]
        {
            done += crate::cortex_m::hash_packed_mve(input, len, key, root_flags, outputs);
        }

        done
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn hash_packed_groups_x86(input: &[u8], len: usize, key: &CVWords, root_flags: u8, outputs: &mut [[u8; OUT_LEN]], platform: Platform, wide: bool) -> usize {
    let root_flags = u32::from(root_flags);
    // For 64-byte messages, AVX2 `output8` beats an 8-lane packed64 kernel (#639).
    run_packed_x86(
        outputs,
        platform,
        wide,
        len != crate::BLOCK_LEN,
        |outputs, start, groups| {
            let kernel = avx512_packed_x32_kernel(len);
            crate::ran_kernel_width(kernel as *const (), groups * 32);
            // Sound: `Platform::AVX512` verified AVX-512F+VL; slices cover `32 * groups` lanes from `start`.
            unsafe { kernel(input[start * len..].as_ptr(), crate::proved_groups(groups), key.as_ptr(), root_flags, outputs[start..].as_mut_ptr().cast()) };
        },
        None::<fn(&mut [[u8; OUT_LEN]])>,
        |outputs, start, groups| {
            let kernel = avx512_packed_kernel(len);
            crate::ran_kernel_width(kernel as *const (), groups * 16);
            // Sound: `Platform::AVX512` verified AVX-512F+VL; slices cover `16 * groups` lanes from `start`.
            unsafe { kernel(input[start * len..].as_ptr(), crate::proved_groups(groups), key.as_ptr(), root_flags, outputs[start..].as_mut_ptr().cast()) };
        },
        |outputs| {
            let kernel = avx512_packed_kernel(len);
            match len {
                16 => x86_packed_tail::<16, 16>(kernel, input, key, root_flags, outputs),
                32 => x86_packed_tail::<32, 16>(kernel, input, key, root_flags, outputs),
                64 => x86_packed_tail::<64, 16>(kernel, input, key, root_flags, outputs),
                _ => unreachable!("asserted len in {{16, 32, 64}}"),
            }
        },
        |outputs, start, groups| {
            let kernel = avx2_packed_kernel(len);
            crate::ran_kernel(kernel as *const ());
            // Sound: `Platform::AVX2`/`AVX512` guarantees AVX2; slices cover `8 * groups` lanes from `start`.
            unsafe { kernel(input[start * len..].as_ptr(), crate::proved_groups(groups), key.as_ptr(), root_flags, outputs[start..].as_mut_ptr().cast()) };
        },
        |outputs| {
            let kernel = avx2_packed_kernel(len);
            match len {
                16 => x86_packed_tail::<16, 8>(kernel, input, key, root_flags, outputs),
                32 => x86_packed_tail::<32, 8>(kernel, input, key, root_flags, outputs),
                _ => unreachable!("asserted len in {{16, 32}}"),
            }
        },
    )
}

/// Compress one single-block (`0..=64` B) message at `counter` on `platform`,
/// writing the first `OUT` (`16` or `32`) digest bytes.
#[inline]
pub(crate) fn compress_one_at<const OUT: usize>(input: &[u8], counter: u64, key: &CVWords, flags: u8, platform: Platform) -> [u8; OUT] {
    const { assert!(OUT == 16 || OUT == 32, "compress_one_at outputs are 16 or 32 bytes") };
    assert!(input.len() <= crate::BLOCK_LEN, "single-block input must be <= 64 bytes, got {}", input.len());
    let mut block = [0u8; crate::BLOCK_LEN];
    block[..input.len()].copy_from_slice(input);
    let mut cv = *key;
    platform.compress_in_place(&mut cv, &block, u8::try_from(input.len()).expect("len <= 64"), counter, flags | CHUNK_START | CHUNK_END | ROOT);
    let mut out = [0u8; OUT];
    for (dst, &w) in out.chunks_exact_mut(4).zip(cv.iter()) {
        dst.copy_from_slice(&w.to_le_bytes());
    }
    out
}

/// Hash full SIMD groups (and padded or overlapping remainders on x86-64
/// AVX-512/AVX2, AArch64 SME2/NEON, and Cortex-M55 Helium MVE) of `len`-byte
/// packed messages (`len` in `{16, 32, 64}`) with per-lane 64-bit
/// `counters`, returning the number of messages hashed.
#[cfg_attr(not(any(target_arch = "x86_64", target_arch = "aarch64")), allow(unused_variables, unused_mut))]
pub(crate) fn hash_packed_tweak_groups<const OUT: usize>(
    input: &[u8],
    len: usize,
    counters: &[u64],
    key: &CVWords,
    flags: u8,
    outputs: &mut [[u8; OUT]],
    platform: Platform,
) -> usize {
    const { assert!(OUT == 16 || OUT == 32, "packed outputs are 16 or 32 bytes") };
    assert!(matches!(len, 16 | 32 | 64), "packed tweak messages are 16, 32, or 64 bytes, not {len}");
    assert_eq!(counters.len(), outputs.len(), "counters length must match outputs length");
    assert_eq!(input.len(), len.checked_mul(outputs.len()).expect("packed input size overflow"), "packed input length must equal len * outputs.len()");
    let out_bit = if OUT == 16 { PACKED_TRUNC16_BIT } else { 0 };
    let root_flags = u32::from(flags | CHUNK_START | CHUNK_END | ROOT) | out_bit;

    #[cfg(target_arch = "aarch64")]
    {
        let mut done = 0usize;
        if matches!(platform, Platform::SME2) && len == 64 {
            let g19 = outputs.len() / 19;
            if g19 >= 4 {
                // Sound: `Platform::SME2` verified SME2; slices cover `19 * g19` lanes.
                // Kernel verifies SVL == 16 and TPIDR2_EL0 before entering streaming mode.
                let svl = unsafe {
                    ffi_sme2::blake3_servil_sme2_packed_tweak64_h19(
                        input.as_ptr(),
                        key.as_ptr(),
                        root_flags,
                        outputs.as_mut_ptr().cast(),
                        g19 as u64,
                        counters.as_ptr(),
                    )
                };
                if svl == 16 {
                    crate::ran_kernel(ffi_sme2::blake3_servil_sme2_packed_tweak64_h19 as *const ());
                    done = g19 * 19;
                }
            }
        }
        let rem_in = &input[done * len..];
        let rem_ctrs = &counters[done..];
        let rem_out = &mut outputs[done..];
        done + run_packed_aarch64(
            rem_out,
            platform,
            NEON_TWEAK_PAD_MIN,
            |outputs, groups| {
                let kernel: unsafe extern "C" fn(*const u8, *const u32, u32, *mut u8, u64, *const u64) -> u64 = match len {
                    16 => ffi_sme2::blake3_servil_sme2_packed_tweak16,
                    32 => ffi_sme2::blake3_servil_sme2_packed_tweak32,
                    64 => ffi_sme2::blake3_servil_sme2_packed_tweak64,
                    _ => unreachable!("asserted len in {{16, 32, 64}}"),
                };
                // Sound: `Platform::SME2` verified SME2; slices cover `16 * groups` lanes.
                // The kernel verifies SVL == 16 via `rdsvl` before touching ZA/streaming state.
                let svl = unsafe { kernel(rem_in.as_ptr(), key.as_ptr(), root_flags, outputs.as_mut_ptr().cast(), groups as u64, rem_ctrs.as_ptr()) };
                if svl == 16 {
                    crate::ran_kernel(kernel as *const ());
                    true
                } else {
                    false
                }
            },
            |outputs, start, groups| {
                let kernel = neon_packed_tweak_kernel(len);
                crate::ran_kernel(kernel as *const ());
                // Sound: AArch64 NEON is mandatory on `Platform::NEON`/`SME2`; slices cover `11 * groups` lanes from `start`.
                unsafe {
                    kernel(
                        rem_in[start * len..].as_ptr(),
                        groups as u64,
                        key.as_ptr(),
                        root_flags,
                        outputs[start..].as_mut_ptr().cast(),
                        rem_ctrs[start..].as_ptr(),
                    );
                }
            },
            |outputs| match len {
                16 => neon_packed_tweak_tail::<16, OUT>(rem_in, rem_ctrs, key, root_flags, outputs),
                32 => neon_packed_tweak_tail::<32, OUT>(rem_in, rem_ctrs, key, root_flags, outputs),
                64 => neon_packed_tweak_tail::<64, OUT>(rem_in, rem_ctrs, key, root_flags, outputs),
                _ => unreachable!("asserted len in {{16, 32, 64}}"),
            },
        )
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut done = 0usize;

        #[cfg(target_arch = "x86_64")]
        {
            done += hash_packed_tweak_groups_x86::<OUT>(input, len, counters, key, root_flags, outputs, platform, crate::platform::wide_avx512());
        }

        #[cfg(all(target_arch = "arm", blake3_cortex_m_mve))]
        if OUT <= 32 {
            done += crate::cortex_m::hash_packed_tweak_mve::<OUT>(input, len, counters, key, flags | CHUNK_START | CHUNK_END | ROOT, outputs);
        }

        done
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[allow(clippy::too_many_arguments)]
fn hash_packed_tweak_groups_x86<const OUT: usize>(
    input: &[u8],
    len: usize,
    counters: &[u64],
    key: &CVWords,
    root_flags: u32,
    outputs: &mut [[u8; OUT]],
    platform: Platform,
    wide: bool,
) -> usize {
    let mut pre_done = 0usize;
    if matches!(platform, Platform::AVX2) {
        let g9 = avx2_p9_groups(outputs.len());
        if g9 > 0 {
            let kernel = avx2_packed_tweak_p9_kernel(len);
            crate::ran_kernel(kernel as *const ());
            // Sound: `Platform::AVX2` verified AVX2; slices cover `9 * g9` lanes.
            unsafe {
                kernel(input.as_ptr(), g9 as u64, key.as_ptr(), root_flags, outputs.as_mut_ptr().cast(), counters.as_ptr());
            }
            pre_done = g9 * 9;
            if pre_done == outputs.len() {
                return pre_done;
            }
        }
    }
    let input = &input[pre_done * len..];
    let counters = &counters[pre_done..];
    let outputs = &mut outputs[pre_done..];
    pre_done
        + run_packed_x86(
            outputs,
            platform,
            wide,
            true,
            |outputs, start, groups| {
                let kernel = avx512_packed_tweak_x32_kernel(len);
                crate::ran_kernel(kernel as *const ());
                // Sound: `Platform::AVX512` verified AVX-512F+VL; slices cover `32 * groups` lanes from `start`.
                unsafe {
                    kernel(
                        input[start * len..].as_ptr(),
                        groups as u64,
                        key.as_ptr(),
                        root_flags,
                        outputs[start..].as_mut_ptr().cast(),
                        counters[start..].as_ptr(),
                    );
                }
            },
            Some(|outputs: &mut [[u8; OUT]]| {
                let kernel = avx512_packed_tweak_x32_kernel(len);
                match len {
                    16 => x86_packed_tweak_tail::<16, OUT, 32>(kernel, input, counters, key, root_flags, outputs),
                    32 => x86_packed_tweak_tail::<32, OUT, 32>(kernel, input, counters, key, root_flags, outputs),
                    64 => x86_packed_tweak_tail::<64, OUT, 32>(kernel, input, counters, key, root_flags, outputs),
                    _ => unreachable!("asserted len in {{16, 32, 64}}"),
                }
            }),
            |outputs, start, groups| {
                let kernel = avx512_packed_tweak_kernel(len);
                crate::ran_kernel(kernel as *const ());
                // Sound: `Platform::AVX512` verified AVX-512F+VL; slices cover `16 * groups` lanes from `start`.
                unsafe {
                    kernel(
                        input[start * len..].as_ptr(),
                        groups as u64,
                        key.as_ptr(),
                        root_flags,
                        outputs[start..].as_mut_ptr().cast(),
                        counters[start..].as_ptr(),
                    );
                }
            },
            |outputs| {
                let kernel = avx512_packed_tweak_kernel(len);
                match len {
                    16 => x86_packed_tweak_tail::<16, OUT, 16>(kernel, input, counters, key, root_flags, outputs),
                    32 => x86_packed_tweak_tail::<32, OUT, 16>(kernel, input, counters, key, root_flags, outputs),
                    64 => x86_packed_tweak_tail::<64, OUT, 16>(kernel, input, counters, key, root_flags, outputs),
                    _ => unreachable!("asserted len in {{16, 32, 64}}"),
                }
            },
            |outputs, start, groups| {
                let kernel = avx2_packed_tweak_kernel(len);
                crate::ran_kernel(kernel as *const ());
                // Sound: `Platform::AVX2`/`AVX512` guarantees AVX2; slices cover `8 * groups` lanes from `start`.
                unsafe {
                    kernel(
                        input[start * len..].as_ptr(),
                        groups as u64,
                        key.as_ptr(),
                        root_flags,
                        outputs[start..].as_mut_ptr().cast(),
                        counters[start..].as_ptr(),
                    );
                }
            },
            |outputs| {
                let kernel = avx2_packed_tweak_kernel(len);
                match len {
                    16 => x86_packed_tweak_tail::<16, OUT, 8>(kernel, input, counters, key, root_flags, outputs),
                    32 => x86_packed_tweak_tail::<32, OUT, 8>(kernel, input, counters, key, root_flags, outputs),
                    64 => x86_packed_tweak_tail::<64, OUT, 8>(kernel, input, counters, key, root_flags, outputs),
                    _ => unreachable!("asserted len in {{16, 32, 64}}"),
                }
            },
        )
}

/// Compress `inputs.len()` fixed-width (`N` in `{16, 32, 64}`) single-block
/// messages with per-lane 64-bit `counters` into `OUT`-byte (`16` or `32`)
/// digests.
pub(crate) fn compress_many_at_on<const N: usize, const OUT: usize>(
    inputs: &[[u8; N]],
    counters: &[u64],
    key: &CVWords,
    flags: u8,
    outputs: &mut [[u8; OUT]],
    platform: Platform,
) {
    const { assert!(N == 16 || N == 32 || N == 64, "compress_many_at width N must be 16, 32, or 64") };
    const { assert!(OUT == 16 || OUT == 32, "compress_many_at output width must be 16 or 32") };
    assert_eq!(inputs.len(), outputs.len(), "inputs and outputs must have the same length");
    assert_eq!(counters.len(), outputs.len(), "counters and outputs must have the same length");
    if outputs.is_empty() {
        return;
    }
    let done = hash_packed_tweak_groups::<OUT>(inputs.as_flattened(), N, counters, key, flags, outputs, platform);
    for i in done..outputs.len() {
        outputs[i] = compress_one_at::<OUT>(&inputs[i], counters[i], key, flags, platform);
    }
}

/// Compress one fixed single-block (`0..=64` B) `input` at consecutive 64-bit
/// counters `start_counter.wrapping_add(i as u64)` for `i in 0..outputs.len()`.
pub(crate) fn compress_counter_range_on<const OUT: usize>(
    input: &[u8],
    start_counter: u64,
    key: &CVWords,
    flags: u8,
    outputs: &mut [[u8; OUT]],
    platform: Platform,
) {
    const { assert!(OUT == 16 || OUT == 32, "compress_counter_range output width must be 16 or 32") };
    assert!(input.len() <= crate::BLOCK_LEN, "single-block input must be <= 64 bytes, got {}", input.len());
    if outputs.is_empty() {
        return;
    }
    #[cfg(target_arch = "arm")]
    const CHUNK32: usize = 16;
    #[cfg(not(target_arch = "arm"))]
    const CHUNK32: usize = 256;
    #[cfg(target_arch = "arm")]
    const CHUNK64: usize = 16;
    #[cfg(not(target_arch = "arm"))]
    const CHUNK64: usize = 128;

    match input.len() {
        0 => {
            compress_range0_on::<OUT>(start_counter, key, flags, outputs, platform);
        }
        16 => {
            compress_range16_on::<OUT>(input, start_counter, key, flags, outputs, platform);
        }
        32 => {
            let mut tile = [[0u8; 32]; CHUNK32];
            let block: [u8; 32] = input.try_into().expect("len == 32");
            tile.fill(block);
            let mut ctrs = [0u64; CHUNK32];
            let mut offset = 0usize;
            while offset < outputs.len() {
                let take = (outputs.len() - offset).min(CHUNK32);
                for (i, slot) in ctrs[..take].iter_mut().enumerate() {
                    *slot = start_counter.wrapping_add((offset + i) as u64);
                }
                compress_many_at_on::<32, OUT>(&tile[..take], &ctrs[..take], key, flags, &mut outputs[offset..offset + take], platform);
                offset += take;
            }
        }
        64 => {
            let mut tile = [[0u8; 64]; CHUNK64];
            let block: [u8; 64] = input.try_into().expect("len == 64");
            tile.fill(block);
            let mut ctrs = [0u64; CHUNK64];
            let mut offset = 0usize;
            while offset < outputs.len() {
                let take = (outputs.len() - offset).min(CHUNK64);
                for (i, slot) in ctrs[..take].iter_mut().enumerate() {
                    *slot = start_counter.wrapping_add((offset + i) as u64);
                }
                compress_many_at_on::<64, OUT>(&tile[..take], &ctrs[..take], key, flags, &mut outputs[offset..offset + take], platform);
                offset += take;
            }
        }
        _ => {
            for (i, slot) in outputs.iter_mut().enumerate() {
                *slot = compress_one_at::<OUT>(input, start_counter.wrapping_add(i as u64), key, flags, platform);
            }
        }
    }
}

/// Zero-input sequential XOF (`block_len == 0`, 64-byte full output blocks)
/// using Round-0-hoisted `xof0` kernels across non-`u32`-wrapping segments.
/// Returns the number of output bytes written (a multiple of `BLOCK_LEN`).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(crate) fn xof_many_zero_on(cv: &CVWords, start_counter: u64, flags: u8, out: &mut [u8], platform: Platform) -> usize {
    assert_eq!(out.len() % crate::BLOCK_LEN, 0, "whole blocks only");
    let n_blocks = out.len() / crate::BLOCK_LEN;
    #[cfg(target_arch = "x86_64")]
    if !matches!(platform, Platform::AVX2 | Platform::AVX512) {
        return 0;
    }

    let flags32 = u32::from(flags);
    let mut offset = 0usize;
    while offset < n_blocks {
        let cur_ctr = start_counter.wrapping_add(offset as u64);
        let non_wrap = (u64::from(u32::MAX) - (cur_ctr & 0xFFFF_FFFF)) + 1;
        let seg_len = (n_blocks - offset).min(usize::try_from(non_wrap).unwrap_or(usize::MAX));
        let seg_out = &mut out[offset * crate::BLOCK_LEN..(offset + seg_len) * crate::BLOCK_LEN];
        let mut done = 0usize;

        #[cfg(target_arch = "x86_64")]
        {
            if matches!(platform, Platform::AVX512 { .. }) {
                let g32 = (seg_len - done) / 32;
                if g32 > 0 {
                    let ctr = cur_ctr.wrapping_add(done as u64);
                    crate::ran_kernel(ffi_x86::blake3_servil_avx512_xof0_x32 as *const ());
                    // Sound: `Platform::AVX512` verified AVX-512F+VL; `seg_out[done*64..]` covers
                    // `32 * g32` 64-byte slots and `ctr as u32` plus `32 * g32 - 1` does not wrap.
                    unsafe {
                        ffi_x86::blake3_servil_avx512_xof0_x32(ctr, g32 as u64, cv.as_ptr(), flags32, seg_out[done * crate::BLOCK_LEN..].as_mut_ptr());
                    }
                    done += g32 * 32;
                }
                let g16 = (seg_len - done) / 16;
                if g16 > 0 {
                    let ctr = cur_ctr.wrapping_add(done as u64);
                    crate::ran_kernel(ffi_x86::blake3_servil_avx512_xof0 as *const ());
                    // Sound: `Platform::AVX512` verified AVX-512F+VL; `seg_out[done*64..]` covers
                    // `16 * g16` 64-byte slots without `u32` wrap.
                    unsafe {
                        ffi_x86::blake3_servil_avx512_xof0(ctr, g16 as u64, cv.as_ptr(), flags32, seg_out[done * crate::BLOCK_LEN..].as_mut_ptr());
                    }
                    done += g16 * 16;
                }
            }
            if matches!(platform, Platform::AVX2 { .. } | Platform::AVX512 { .. }) {
                let g8 = (seg_len - done) / 8;
                if g8 > 0 {
                    let ctr = cur_ctr.wrapping_add(done as u64);
                    crate::ran_kernel(ffi_x86::blake3_servil_avx2_xof0 as *const ());
                    // Sound: `Platform::AVX2`/`AVX512` verified AVX2; `seg_out[done*64..]` covers
                    // `8 * g8` 64-byte slots without `u32` wrap.
                    unsafe {
                        ffi_x86::blake3_servil_avx2_xof0(ctr, g8 as u64, cv.as_ptr(), flags32, seg_out[done * crate::BLOCK_LEN..].as_mut_ptr());
                    }
                    done += g8 * 8;
                }
            }
        }

        #[cfg(target_arch = "aarch64")]
        {
            if matches!(platform, Platform::SME2) {
                let g16 = (seg_len - done) / 16;
                if g16 > 0 {
                    let ctr = cur_ctr.wrapping_add(done as u64);
                    crate::ran_kernel(ffi_sme2::blake3_servil_sme2_xof0 as *const ());
                    // Sound: `Platform::SME2` verified FEAT_SME2; kernel checks SVL == 16 and
                    // TPIDR2_EL0 before entering streaming mode; `seg_out[done*64..]` covers
                    // `16 * g16` 64-byte slots without `u32` wrap.
                    let svl =
                        unsafe { ffi_sme2::blake3_servil_sme2_xof0(ctr, g16 as u64, cv.as_ptr(), flags32, seg_out[done * crate::BLOCK_LEN..].as_mut_ptr()) };
                    if svl == 16 {
                        done += g16 * 16;
                    }
                }
            }
            if matches!(platform, Platform::NEON | Platform::SME2) {
                let g11 = (seg_len - done) / 11;
                if g11 > 0 {
                    let ctr = cur_ctr.wrapping_add(done as u64);
                    crate::ran_kernel(ffi_neon::blake3_servil_neon_p11_xof0 as *const ());
                    // Sound: AArch64 NEON is architectural; `seg_out[done*64..]` covers
                    // `11 * g11` 64-byte slots without `u32` wrap.
                    unsafe {
                        ffi_neon::blake3_servil_neon_p11_xof0(ctr, g11 as u64, cv.as_ptr(), flags32, seg_out[done * crate::BLOCK_LEN..].as_mut_ptr());
                    }
                    done += g11 * 11;
                }
            }
        }

        if offset + seg_len < n_blocks {
            // Crossing a 32-bit counter wrap boundary with more blocks ahead:
            // finish this segment's tiny remainder so the next segment uses `xof0`.
            let zero = [0u8; crate::BLOCK_LEN];
            for i in done..seg_len {
                let blk = platform.compress_xof(cv, &zero, 0, cur_ctr.wrapping_add(i as u64), flags);
                seg_out[i * crate::BLOCK_LEN..(i + 1) * crate::BLOCK_LEN].copy_from_slice(&blk);
            }
            offset += seg_len;
        } else {
            // Final segment: let the caller finish any remaining blocks.
            offset += done;
            break;
        }
    }
    offset * crate::BLOCK_LEN
}

/// Constant-16-byte-input sequential counter-range dispatch using Round-0
/// Cols 1–3 hoisted `tweak_range16` kernels across non-`u32`-wrapping segments.
/// Compress zero-length (`0 B`) single-block inputs at consecutive 64-bit counters
/// `start_counter.wrapping_add(i as u64)` into 32-byte or 16-byte folded digests
/// using Round-0-hoisted `range0` kernels across non-`u32`-wrapping segments.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn avx2_p9_groups(n: usize) -> usize {
    // Residue-optimal split into 9-lane (`p9`) + 8-lane (`p8`) groups (Frobenius number 55):
    // whenever `b = (9 - (n % 9)) % 9` satisfies `8 * b <= n`, `9 * ((n - 8*b)/9) + 8 * b == n`
    // with zero scalar tail (keeping exact 8-lane multiples 16/24/32/64 on pure `p8` while
    // packing 1024 as 112*9 + 2*8). For smaller `n`, use `p9` only when it doesn't strand a
    // 1..3 scalar tail on an otherwise 8-lane-divisible or overlapping-8-lane count.
    let b = (9 - (n % 9)) % 9;
    if n >= 8 * b {
        (n - 8 * b) / 9
    } else if n >= 9 && n % 8 != 0 && (n % 9 == 0 || n % 9 >= X86_PACKED_OVERLAP_MIN) {
        n / 9
    } else {
        0
    }
}

fn compress_range0_on<const OUT: usize>(start_counter: u64, key: &CVWords, flags: u8, outputs: &mut [[u8; OUT]], platform: Platform) {
    #[allow(unused_variables)]
    let root_flags = u32::from(flags | CHUNK_START | CHUNK_END | ROOT) | if OUT == 16 { 0x100 } else { 0 };
    let mut offset = 0usize;
    while offset < outputs.len() {
        let cur_ctr = start_counter.wrapping_add(offset as u64);
        let non_wrap = (u64::from(u32::MAX) - (cur_ctr & 0xFFFF_FFFF)) + 1;
        let seg_len = (outputs.len() - offset).min(usize::try_from(non_wrap).unwrap_or(usize::MAX));
        let seg_out = &mut outputs[offset..offset + seg_len];
        #[allow(unused_mut)]
        let mut done = 0usize;

        #[cfg(target_arch = "x86_64")]
        {
            if matches!(platform, Platform::AVX512 { .. }) {
                let g32 = (seg_len - done) / 32;
                if g32 > 0 {
                    let ctr = cur_ctr.wrapping_add(done as u64);
                    crate::ran_kernel(ffi_x86::blake3_servil_avx512_tweak_range0_x32 as *const ());
                    // Sound: `Platform::AVX512` verified AVX-512F+VL; `seg_out[done..]` covers
                    // `32 * g32` writable slots without `u32` counter wrap.
                    unsafe {
                        ffi_x86::blake3_servil_avx512_tweak_range0_x32(ctr, g32 as u64, key.as_ptr(), root_flags, seg_out[done..].as_mut_ptr().cast());
                    }
                    done += g32 * 32;
                }
                let g16 = (seg_len - done) / 16;
                if g16 > 0 {
                    let ctr = cur_ctr.wrapping_add(done as u64);
                    crate::ran_kernel(ffi_x86::blake3_servil_avx512_tweak_range0 as *const ());
                    // Sound: `Platform::AVX512` verified AVX-512F+VL; `seg_out[done..]` covers
                    // `16 * g16` writable slots without `u32` counter wrap.
                    unsafe {
                        ffi_x86::blake3_servil_avx512_tweak_range0(ctr, g16 as u64, key.as_ptr(), root_flags, seg_out[done..].as_mut_ptr().cast());
                    }
                    done += g16 * 16;
                }
            }
            if matches!(platform, Platform::AVX2 { .. } | Platform::AVX512 { .. }) {
                let g9 = avx2_p9_groups(seg_len - done);
                if g9 > 0 {
                    let ctr = cur_ctr.wrapping_add(done as u64);
                    crate::ran_kernel(ffi_x86::blake3_servil_avx2_tweak_range0_p9 as *const ());
                    // Sound: `Platform::AVX2`/`AVX512` verified AVX2; `seg_out[done..]` covers
                    // `9 * g9` writable slots without `u32` counter wrap.
                    unsafe {
                        ffi_x86::blake3_servil_avx2_tweak_range0_p9(ctr, g9 as u64, key.as_ptr(), root_flags, seg_out[done..].as_mut_ptr().cast());
                    }
                    done += g9 * 9;
                }
                let g8 = (seg_len - done) / 8;
                if g8 > 0 {
                    let ctr = cur_ctr.wrapping_add(done as u64);
                    crate::ran_kernel(ffi_x86::blake3_servil_avx2_tweak_range0 as *const ());
                    // Sound: `Platform::AVX2`/`AVX512` verified AVX2; `seg_out[done..]` covers
                    // `8 * g8` writable slots without `u32` counter wrap.
                    unsafe {
                        ffi_x86::blake3_servil_avx2_tweak_range0(ctr, g8 as u64, key.as_ptr(), root_flags, seg_out[done..].as_mut_ptr().cast());
                    }
                    done += g8 * 8;
                }
                if done > 0 && seg_len - done >= X86_PACKED_OVERLAP_MIN {
                    let tail = seg_len - 8;
                    let ctr = cur_ctr.wrapping_add(tail as u64);
                    crate::ran_kernel(ffi_x86::blake3_servil_avx2_tweak_range0 as *const ());
                    // Sound: `done > 0` implies `seg_len >= 8`; overlapping lanes write identical bytes.
                    unsafe {
                        ffi_x86::blake3_servil_avx2_tweak_range0(ctr, 1, key.as_ptr(), root_flags, seg_out[tail..].as_mut_ptr().cast());
                    }
                    done = seg_len;
                }
            }
        }

        #[cfg(target_arch = "aarch64")]
        {
            if matches!(platform, Platform::SME2) {
                let g18 = (seg_len - done) / 18;
                if g18 >= 4 {
                    let ctr = cur_ctr.wrapping_add(done as u64);
                    crate::ran_kernel(ffi_sme2::blake3_servil_sme2_tweak_range0_h18 as *const ());
                    // Sound: `Platform::SME2` verified FEAT_SME2; kernel checks SVL == 16 and
                    // TPIDR2_EL0 before entering streaming mode; `seg_out[done..]` covers
                    // `18 * g18` writable slots without `u32` counter wrap.
                    let svl = unsafe {
                        ffi_sme2::blake3_servil_sme2_tweak_range0_h18(ctr, g18 as u64, key.as_ptr(), root_flags, seg_out[done..].as_mut_ptr().cast())
                    };
                    if svl == 16 {
                        done += g18 * 18;
                    }
                }
                let g16 = (seg_len - done) / 16;
                if g16 > 0 {
                    let ctr = cur_ctr.wrapping_add(done as u64);
                    crate::ran_kernel(ffi_sme2::blake3_servil_sme2_tweak_range0 as *const ());
                    // Sound: `Platform::SME2` verified FEAT_SME2; kernel checks SVL == 16 and
                    // TPIDR2_EL0 before entering streaming mode; `seg_out[done..]` covers
                    // `16 * g16` writable slots without `u32` counter wrap.
                    let svl =
                        unsafe { ffi_sme2::blake3_servil_sme2_tweak_range0(ctr, g16 as u64, key.as_ptr(), root_flags, seg_out[done..].as_mut_ptr().cast()) };
                    if svl == 16 {
                        done += g16 * 16;
                    }
                }
            }
            if matches!(platform, Platform::NEON | Platform::SME2) {
                let g11 = (seg_len - done) / 11;
                if g11 > 0 {
                    let ctr = cur_ctr.wrapping_add(done as u64);
                    crate::ran_kernel(ffi_neon::blake3_servil_neon_p11_tweak_range0 as *const ());
                    // Sound: AArch64 NEON is architectural; `seg_out[done..]` covers
                    // `11 * g11` writable slots without `u32` counter wrap.
                    unsafe {
                        ffi_neon::blake3_servil_neon_p11_tweak_range0(ctr, g11 as u64, key.as_ptr(), root_flags, seg_out[done..].as_mut_ptr().cast());
                    }
                    done += g11 * 11;
                }
                if done > 0 && seg_len - done >= 4 {
                    let tail = seg_len - 11;
                    let ctr = cur_ctr.wrapping_add(tail as u64);
                    crate::ran_kernel(ffi_neon::blake3_servil_neon_p11_tweak_range0 as *const ());
                    // Sound: `done > 0` implies `seg_len >= 11`; overlapping lanes write identical bytes.
                    unsafe {
                        ffi_neon::blake3_servil_neon_p11_tweak_range0(ctr, 1, key.as_ptr(), root_flags, seg_out[tail..].as_mut_ptr().cast());
                    }
                    done = seg_len;
                }
            }
        }

        #[cfg(all(target_arch = "arm", blake3_cortex_m_mve))]
        {
            let mut ctrs = [0u64; 16];
            let mve_flags = flags | CHUNK_START | CHUNK_END | ROOT;
            while seg_len - done >= 3 {
                let take = (seg_len - done).min(16);
                for (i, slot) in ctrs[..take].iter_mut().enumerate() {
                    *slot = cur_ctr.wrapping_add((done + i) as u64);
                }
                let got = crate::cortex_m::hash_packed_tweak_mve::<OUT>(&[], 0, &ctrs[..take], key, mve_flags, &mut seg_out[done..done + take]);
                if got == 0 {
                    break;
                }
                done += got;
            }
        }

        for i in done..seg_len {
            seg_out[i] = compress_one_at::<OUT>(&[], cur_ctr.wrapping_add(i as u64), key, flags, platform);
        }
        offset += seg_len;
    }
}

fn compress_range16_on<const OUT: usize>(input: &[u8], start_counter: u64, key: &CVWords, flags: u8, outputs: &mut [[u8; OUT]], platform: Platform) {
    let block: [u8; 16] = input.try_into().expect("len == 16");
    #[allow(unused_variables)]
    let input16 = [
        u32::from_le_bytes([block[0], block[1], block[2], block[3]]),
        u32::from_le_bytes([block[4], block[5], block[6], block[7]]),
        u32::from_le_bytes([block[8], block[9], block[10], block[11]]),
        u32::from_le_bytes([block[12], block[13], block[14], block[15]]),
    ];
    #[allow(unused_variables)]
    let root_flags = u32::from(flags | CHUNK_START | CHUNK_END | ROOT) | if OUT == 16 { 0x100 } else { 0 };
    let mut offset = 0usize;
    while offset < outputs.len() {
        let cur_ctr = start_counter.wrapping_add(offset as u64);
        let non_wrap = (u64::from(u32::MAX) - (cur_ctr & 0xFFFF_FFFF)) + 1;
        let seg_len = (outputs.len() - offset).min(usize::try_from(non_wrap).unwrap_or(usize::MAX));
        let seg_out = &mut outputs[offset..offset + seg_len];
        let mut done = 0usize;

        #[cfg(target_arch = "x86_64")]
        {
            if matches!(platform, Platform::AVX512 { .. }) {
                let g32 = (seg_len - done) / 32;
                if g32 > 0 {
                    let ctr = cur_ctr.wrapping_add(done as u64);
                    crate::ran_kernel(ffi_x86::blake3_servil_avx512_tweak_range16_x32 as *const ());
                    // Sound: `Platform::AVX512` verified AVX-512F+VL; `input16` has 4 `u32`s,
                    // `seg_out[done..]` covers `32 * g32` writable slots without `u32` wrap.
                    unsafe {
                        ffi_x86::blake3_servil_avx512_tweak_range16_x32(
                            input16.as_ptr(),
                            ctr,
                            g32 as u64,
                            key.as_ptr(),
                            root_flags,
                            seg_out[done..].as_mut_ptr().cast(),
                        );
                    }
                    done += g32 * 32;
                }
                let g16 = (seg_len - done) / 16;
                if g16 > 0 {
                    let ctr = cur_ctr.wrapping_add(done as u64);
                    crate::ran_kernel(ffi_x86::blake3_servil_avx512_tweak_range16 as *const ());
                    // Sound: `Platform::AVX512` verified AVX-512F+VL; `input16` has 4 `u32`s,
                    // `seg_out[done..]` covers `16 * g16` writable slots without `u32` wrap.
                    unsafe {
                        ffi_x86::blake3_servil_avx512_tweak_range16(
                            input16.as_ptr(),
                            ctr,
                            g16 as u64,
                            key.as_ptr(),
                            root_flags,
                            seg_out[done..].as_mut_ptr().cast(),
                        );
                    }
                    done += g16 * 16;
                }
            }
            if matches!(platform, Platform::AVX2 { .. } | Platform::AVX512 { .. }) {
                let g8 = (seg_len - done) / 8;
                if g8 > 0 {
                    let ctr = cur_ctr.wrapping_add(done as u64);
                    crate::ran_kernel(ffi_x86::blake3_servil_avx2_tweak_range16 as *const ());
                    // Sound: `Platform::AVX2`/`AVX512` verified AVX2; `input16` has 4 `u32`s,
                    // `seg_out[done..]` covers `8 * g8` writable slots without `u32` wrap.
                    unsafe {
                        ffi_x86::blake3_servil_avx2_tweak_range16(
                            input16.as_ptr(),
                            ctr,
                            g8 as u64,
                            key.as_ptr(),
                            root_flags,
                            seg_out[done..].as_mut_ptr().cast(),
                        );
                    }
                    done += g8 * 8;
                }
            }
        }

        #[cfg(target_arch = "aarch64")]
        {
            if matches!(platform, Platform::SME2) {
                let g16 = (seg_len - done) / 16;
                if g16 > 0 {
                    let ctr = cur_ctr.wrapping_add(done as u64);
                    crate::ran_kernel(ffi_sme2::blake3_servil_sme2_tweak_range16 as *const ());
                    // Sound: `Platform::SME2` verified FEAT_SME2; kernel checks SVL == 16 and
                    // TPIDR2_EL0 before entering streaming mode; `input16` has 4 `u32`s and
                    // `seg_out[done..]` covers `16 * g16` writable slots without `u32` wrap.
                    let svl = unsafe {
                        ffi_sme2::blake3_servil_sme2_tweak_range16(
                            input16.as_ptr(),
                            ctr,
                            g16 as u64,
                            key.as_ptr(),
                            root_flags,
                            seg_out[done..].as_mut_ptr().cast(),
                        )
                    };
                    if svl == 16 {
                        done += g16 * 16;
                    }
                }
            }
            if matches!(platform, Platform::NEON | Platform::SME2) {
                let g11 = (seg_len - done) / 11;
                if g11 > 0 {
                    let ctr = cur_ctr.wrapping_add(done as u64);
                    crate::ran_kernel(ffi_neon::blake3_servil_neon_p11_tweak_range16 as *const ());
                    // Sound: AArch64 NEON is architectural; `input16` has 4 `u32`s and
                    // `seg_out[done..]` covers `11 * g11` writable slots without `u32` wrap.
                    unsafe {
                        ffi_neon::blake3_servil_neon_p11_tweak_range16(
                            input16.as_ptr(),
                            ctr,
                            g11 as u64,
                            key.as_ptr(),
                            root_flags,
                            seg_out[done..].as_mut_ptr().cast(),
                        );
                    }
                    done += g11 * 11;
                }
            }
        }

        #[cfg(all(target_arch = "arm", blake3_cortex_m_mve))]
        {
            if seg_len - done >= 4 {
                let tile = [block; 16];
                let mut ctrs = [0u64; 16];
                while seg_len - done >= 4 {
                    let take = ((seg_len - done) & !3).min(16);
                    for (i, slot) in ctrs[..take].iter_mut().enumerate() {
                        *slot = cur_ctr.wrapping_add((done + i) as u64);
                    }
                    let got =
                        hash_packed_tweak_groups::<OUT>(tile[..take].as_flattened(), 16, &ctrs[..take], key, flags, &mut seg_out[done..done + take], platform);
                    if got == 0 {
                        break;
                    }
                    done += got;
                }
            }
        }

        let rem = seg_len - done;
        if rem > 0 {
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            let use_padded = rem >= 4 && rem <= 16;
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            let use_padded = false;
            if use_padded {
                let tile = [block; 16];
                let mut ctrs = [0u64; 16];
                for (i, slot) in ctrs[..rem].iter_mut().enumerate() {
                    *slot = cur_ctr.wrapping_add((done + i) as u64);
                }
                let got = hash_packed_tweak_groups::<OUT>(tile[..rem].as_flattened(), 16, &ctrs[..rem], key, flags, &mut seg_out[done..], platform);
                done += got;
            }
            for i in done..seg_len {
                seg_out[i] = compress_one_at::<OUT>(&block, cur_ctr.wrapping_add(i as u64), key, flags, platform);
            }
        }
        offset += seg_len;
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn x86_tweak_chain16_strided_tail<const W: usize>(
    kernel: unsafe extern "sysv64" fn(*const u8, u64, *const u32, u64, *mut u8, u64),
    init: &[[u8; 16]],
    start_counter: u64,
    key: &CVWords,
    flags_steps_stride: u64,
    out: &mut [[u8; 16]],
) {
    let rem = out.len();
    assert!(rem > 0 && rem < W, "strided chain tail count must be in 1..{W}");
    let mut pad_in = [[0u8; 16]; W];
    let mut pad_out = [[0u8; 16]; W];
    pad_in[..rem].copy_from_slice(init);
    crate::ran_kernel(kernel as *const ());
    // Sound: caller verified the target ISA; `pad_in` and `pad_out` hold `W`
    // contiguous 16-byte slots covering 1 group; only `[..rem]` (verified
    // non-wrapping) are copied to `out`.
    unsafe {
        kernel(pad_in.as_ptr().cast(), 1, key.as_ptr(), flags_steps_stride, pad_out.as_mut_ptr().cast(), start_counter);
    }
    out.copy_from_slice(&pad_out[..rem]);
}

/// Evaluate `steps` iterated 16-byte single-block compressions per lane where
/// lane `i` begins at 64-bit counter `start_counter.wrapping_add((i as u64) * u64::from(lane_stride))`
/// and increments its counter by `1` on each step, writing its final 16-byte
/// digest to `out[i]`.
pub(crate) fn compress_chains_16_strided_on(
    init: &[[u8; 16]],
    start_counter: u64,
    lane_stride: u32,
    steps: u32,
    key: &CVWords,
    flags: u8,
    out: &mut [[u8; 16]],
    platform: Platform,
) {
    assert_eq!(init.len(), out.len(), "init and out must have the same length");
    if out.is_empty() {
        return;
    }
    if steps == 0 {
        out.copy_from_slice(init);
        return;
    }
    #[allow(unused_variables)]
    let root_flags = flags | CHUNK_START | CHUNK_END | ROOT;
    #[allow(unused_variables)]
    let can_strided_kernel = steps < (1u32 << 24);
    #[allow(unused_variables)]
    let flags_steps_stride = u64::from(root_flags) | (u64::from(steps & 0x00FF_FFFF) << 8) | (u64::from(lane_stride) << 32);

    let mut offset = 0usize;
    while offset < out.len() {
        let cur_ctr = start_counter.wrapping_add((offset as u64).wrapping_mul(u64::from(lane_stride)));
        let lo = cur_ctr & 0xFFFF_FFFF;
        let step_span = u64::from(steps - 1);
        let fits_u32 = can_strided_kernel && lo + step_span <= u64::from(u32::MAX);
        if !fits_u32 {
            let mut state = init[offset];
            let mut ctr = cur_ctr;
            for _ in 0..steps {
                state = compress_one_at::<16>(&state, ctr, key, flags, platform);
                ctr = ctr.wrapping_add(1);
            }
            out[offset] = state;
            offset += 1;
            continue;
        }
        let budget = u64::from(u32::MAX) - lo - step_span;
        let max_lanes = if lane_stride == 0 { u64::MAX } else { (budget / u64::from(lane_stride)) + 1 };
        let seg_len = (out.len() - offset).min(usize::try_from(max_lanes).unwrap_or(usize::MAX));
        let seg_in = &init[offset..offset + seg_len];
        let seg_out = &mut out[offset..offset + seg_len];
        #[allow(unused_mut)]
        let mut done = 0usize;

        #[cfg(target_arch = "x86_64")]
        {
            if matches!(platform, Platform::AVX512 { .. }) {
                let wide_zmm = crate::platform::wide_avx512();
                let g32 = (seg_len - done) / 32;
                if g32 > 0 {
                    let ctr = cur_ctr.wrapping_add((done as u64).wrapping_mul(u64::from(lane_stride)));
                    crate::ran_kernel(ffi_x86::blake3_servil_avx512_tweak_chain16_strided_x32 as *const ());
                    // Sound: `Platform::AVX512` verified AVX-512F+VL; slices cover `32 * g32` lanes
                    // inside `[0..seg_len)` where every lane/step fits in `u32` without wrap.
                    unsafe {
                        ffi_x86::blake3_servil_avx512_tweak_chain16_strided_x32(
                            seg_in[done..].as_ptr().cast(),
                            g32 as u64,
                            key.as_ptr(),
                            flags_steps_stride,
                            seg_out[done..].as_mut_ptr().cast(),
                            ctr,
                        );
                    }
                    done += g32 * 32;
                }
                let rem = seg_len - done;
                if wide_zmm && rem >= 17 {
                    if done > 0 {
                        let tail = seg_len - 32;
                        let ctr = cur_ctr.wrapping_add((tail as u64).wrapping_mul(u64::from(lane_stride)));
                        crate::ran_kernel(ffi_x86::blake3_servil_avx512_tweak_chain16_strided_x32 as *const ());
                        // Sound: `done > 0` guarantees `seg_len >= 32`; all trailing lanes lie inside
                        // `[0..seg_len)` with constant `t_hi`, and overlapping lanes write identical bytes.
                        unsafe {
                            ffi_x86::blake3_servil_avx512_tweak_chain16_strided_x32(
                                seg_in[tail..].as_ptr().cast(),
                                1,
                                key.as_ptr(),
                                flags_steps_stride,
                                seg_out[tail..].as_mut_ptr().cast(),
                                ctr,
                            );
                        }
                    } else {
                        let ctr = cur_ctr.wrapping_add((done as u64).wrapping_mul(u64::from(lane_stride)));
                        x86_tweak_chain16_strided_tail::<32>(
                            ffi_x86::blake3_servil_avx512_tweak_chain16_strided_x32,
                            &seg_in[done..],
                            ctr,
                            key,
                            flags_steps_stride,
                            &mut seg_out[done..],
                        );
                    }
                    done += rem;
                }
                let g16 = (seg_len - done) / 16;
                if g16 > 0 {
                    let ctr = cur_ctr.wrapping_add((done as u64).wrapping_mul(u64::from(lane_stride)));
                    crate::ran_kernel(ffi_x86::blake3_servil_avx512_tweak_chain16_strided as *const ());
                    // Sound: `Platform::AVX512` verified AVX-512F+VL; slices cover `16 * g16` lanes
                    // inside `[0..seg_len)` without `u32` wrap.
                    unsafe {
                        ffi_x86::blake3_servil_avx512_tweak_chain16_strided(
                            seg_in[done..].as_ptr().cast(),
                            g16 as u64,
                            key.as_ptr(),
                            flags_steps_stride,
                            seg_out[done..].as_mut_ptr().cast(),
                            ctr,
                        );
                    }
                    done += g16 * 16;
                }
                let rem = seg_len - done;
                if rem >= X86_PACKED_PAD_MIN && (wide_zmm || rem >= 9) {
                    if done > 0 {
                        let tail = seg_len - 16;
                        let ctr = cur_ctr.wrapping_add((tail as u64).wrapping_mul(u64::from(lane_stride)));
                        crate::ran_kernel(ffi_x86::blake3_servil_avx512_tweak_chain16_strided as *const ());
                        // Sound: `done > 0` guarantees `seg_len >= 16`; trailing lanes are non-wrapping.
                        unsafe {
                            ffi_x86::blake3_servil_avx512_tweak_chain16_strided(
                                seg_in[tail..].as_ptr().cast(),
                                1,
                                key.as_ptr(),
                                flags_steps_stride,
                                seg_out[tail..].as_mut_ptr().cast(),
                                ctr,
                            );
                        }
                    } else {
                        let ctr = cur_ctr.wrapping_add((done as u64).wrapping_mul(u64::from(lane_stride)));
                        x86_tweak_chain16_strided_tail::<16>(
                            ffi_x86::blake3_servil_avx512_tweak_chain16_strided,
                            &seg_in[done..],
                            ctr,
                            key,
                            flags_steps_stride,
                            &mut seg_out[done..],
                        );
                    }
                    done += rem;
                }
            }
            if matches!(platform, Platform::AVX2 { .. } | Platform::AVX512 { .. }) {
                if matches!(platform, Platform::AVX2 { .. }) {
                    let g9 = (seg_len - done) / 9;
                    if g9 >= 2 {
                        let ctr = cur_ctr.wrapping_add((done as u64).wrapping_mul(u64::from(lane_stride)));
                        crate::ran_kernel(ffi_x86::blake3_servil_avx2_tweak_chain16_strided_p9 as *const ());
                        // Sound: `Platform::AVX2` verified AVX2; slices cover `9 * g9` lanes
                        // inside `[0..seg_len)` without `u32` wrap.
                        unsafe {
                            ffi_x86::blake3_servil_avx2_tweak_chain16_strided_p9(
                                seg_in[done..].as_ptr().cast(),
                                g9 as u64,
                                key.as_ptr(),
                                flags_steps_stride,
                                seg_out[done..].as_mut_ptr().cast(),
                                ctr,
                            );
                        }
                        done += g9 * 9;
                    }
                }
                let g8 = (seg_len - done) / 8;
                if g8 > 0 {
                    let ctr = cur_ctr.wrapping_add((done as u64).wrapping_mul(u64::from(lane_stride)));
                    crate::ran_kernel(ffi_x86::blake3_servil_avx2_tweak_chain16_strided as *const ());
                    // Sound: `Platform::AVX2`/`AVX512` verified AVX2; slices cover `8 * g8` lanes
                    // inside `[0..seg_len)` without `u32` wrap.
                    unsafe {
                        ffi_x86::blake3_servil_avx2_tweak_chain16_strided(
                            seg_in[done..].as_ptr().cast(),
                            g8 as u64,
                            key.as_ptr(),
                            flags_steps_stride,
                            seg_out[done..].as_mut_ptr().cast(),
                            ctr,
                        );
                    }
                    done += g8 * 8;
                }
                let rem = seg_len - done;
                let min_pad = if done > 0 { X86_PACKED_OVERLAP_MIN } else { X86_PACKED_PAD_MIN };
                if rem >= min_pad {
                    if done > 0 {
                        let tail = seg_len - 8;
                        let ctr = cur_ctr.wrapping_add((tail as u64).wrapping_mul(u64::from(lane_stride)));
                        crate::ran_kernel(ffi_x86::blake3_servil_avx2_tweak_chain16_strided as *const ());
                        // Sound: `done > 0` guarantees `seg_len >= 8`; trailing lanes are non-wrapping.
                        unsafe {
                            ffi_x86::blake3_servil_avx2_tweak_chain16_strided(
                                seg_in[tail..].as_ptr().cast(),
                                1,
                                key.as_ptr(),
                                flags_steps_stride,
                                seg_out[tail..].as_mut_ptr().cast(),
                                ctr,
                            );
                        }
                    } else {
                        let ctr = cur_ctr.wrapping_add((done as u64).wrapping_mul(u64::from(lane_stride)));
                        x86_tweak_chain16_strided_tail::<8>(
                            ffi_x86::blake3_servil_avx2_tweak_chain16_strided,
                            &seg_in[done..],
                            ctr,
                            key,
                            flags_steps_stride,
                            &mut seg_out[done..],
                        );
                    }
                    done += rem;
                }
            }
        }

        #[cfg(target_arch = "aarch64")]
        {
            if matches!(platform, Platform::SME2) {
                let g18 = (seg_len - done) / 18;
                if g18 >= 4 {
                    let ctr = cur_ctr.wrapping_add((done as u64).wrapping_mul(u64::from(lane_stride)));
                    crate::ran_kernel(ffi_sme2::blake3_servil_sme2_tweak_chain16_strided_h18 as *const ());
                    // Sound: `Platform::SME2` verified FEAT_SME2; kernel checks SVL == 16 and
                    // TPIDR2_EL0 before entering streaming mode; slices cover `18 * g18` lanes
                    // inside `[0..seg_len)` without `u32` wrap.
                    let svl = unsafe {
                        ffi_sme2::blake3_servil_sme2_tweak_chain16_strided_h18(
                            seg_in[done..].as_ptr().cast(),
                            g18 as u64,
                            key.as_ptr(),
                            flags_steps_stride,
                            seg_out[done..].as_mut_ptr().cast(),
                            ctr,
                        )
                    };
                    if svl == 16 {
                        done += g18 * 18;
                    }
                }
                let g16 = (seg_len - done) / 16;
                if g16 > 0 {
                    let ctr = cur_ctr.wrapping_add((done as u64).wrapping_mul(u64::from(lane_stride)));
                    crate::ran_kernel(ffi_sme2::blake3_servil_sme2_tweak_chain16_strided as *const ());
                    // Sound: `Platform::SME2` verified FEAT_SME2; kernel checks SVL == 16 and
                    // TPIDR2_EL0 before entering streaming mode; slices cover `16 * g16` lanes
                    // inside `[0..seg_len)` without `u32` wrap.
                    let svl = unsafe {
                        ffi_sme2::blake3_servil_sme2_tweak_chain16_strided(
                            seg_in[done..].as_ptr().cast(),
                            g16 as u64,
                            key.as_ptr(),
                            flags_steps_stride,
                            seg_out[done..].as_mut_ptr().cast(),
                            ctr,
                        )
                    };
                    if svl == 16 {
                        done += g16 * 16;
                    }
                }
            }
            if matches!(platform, Platform::NEON | Platform::SME2) {
                let g11 = (seg_len - done) / 11;
                if g11 > 0 {
                    let ctr = cur_ctr.wrapping_add((done as u64).wrapping_mul(u64::from(lane_stride)));
                    crate::ran_kernel(ffi_neon::blake3_servil_neon_p11_tweak_chain16_strided as *const ());
                    // Sound: AArch64 NEON is architectural; slices cover `11 * g11` lanes
                    // inside `[0..seg_len)` without `u32` wrap.
                    unsafe {
                        ffi_neon::blake3_servil_neon_p11_tweak_chain16_strided(
                            seg_in[done..].as_ptr().cast(),
                            g11 as u64,
                            key.as_ptr(),
                            flags_steps_stride,
                            seg_out[done..].as_mut_ptr().cast(),
                            ctr,
                        );
                    }
                    done += g11 * 11;
                }
            }
        }

        #[cfg(all(target_arch = "arm", blake3_cortex_m_mve))]
        {
            let mut ctrs = [0u64; 16];
            while seg_len - done >= 4 {
                let take = ((seg_len - done) & !3).min(16);
                for (i, slot) in ctrs[..take].iter_mut().enumerate() {
                    *slot = cur_ctr.wrapping_add(((done + i) as u64).wrapping_mul(u64::from(lane_stride)));
                }
                let got =
                    crate::cortex_m::compress_chains_16_mve(&seg_in[done..done + take], &ctrs[..take], steps, key, root_flags, &mut seg_out[done..done + take]);
                if got == 0 {
                    break;
                }
                done += got;
            }
        }

        for i in done..seg_len {
            let mut state = seg_in[i];
            let mut ctr = cur_ctr.wrapping_add((i as u64).wrapping_mul(u64::from(lane_stride)));
            for _ in 0..steps {
                state = compress_one_at::<16>(&state, ctr, key, flags, platform);
                ctr = ctr.wrapping_add(1);
            }
            seg_out[i] = state;
        }
        offset += seg_len;
    }
}

/// Compress `inputs.len()` 32-byte single-block messages at consecutive 64-bit
/// counters `start_counter.wrapping_add(i as u64)` without materializing a
/// counter array.
pub(crate) fn compress_many_32_seq_on<const OUT: usize>(
    inputs: &[[u8; 32]],
    start_counter: u64,
    key: &CVWords,
    flags: u8,
    outputs: &mut [[u8; OUT]],
    platform: Platform,
) {
    const { assert!(OUT == 16 || OUT == 32, "compress_many_32_seq output width must be 16 or 32") };
    assert_eq!(inputs.len(), outputs.len(), "inputs and outputs must have the same length");
    if outputs.is_empty() {
        return;
    }
    #[allow(unused_variables)]
    let root_flags = u32::from(flags | CHUNK_START | CHUNK_END | ROOT) | if OUT == 16 { 0x100 } else { 0 };
    let mut offset = 0usize;
    while offset < outputs.len() {
        let cur_ctr = start_counter.wrapping_add(offset as u64);
        let non_wrap = (u64::from(u32::MAX) - (cur_ctr & 0xFFFF_FFFF)) + 1;
        let seg_len = (outputs.len() - offset).min(usize::try_from(non_wrap).unwrap_or(usize::MAX));
        let seg_in = &inputs[offset..offset + seg_len];
        let seg_out = &mut outputs[offset..offset + seg_len];
        let mut done = 0usize;

        #[cfg(target_arch = "x86_64")]
        {
            if matches!(platform, Platform::AVX512 { .. }) {
                let g32 = (seg_len - done) / 32;
                if g32 > 0 {
                    let ctr = cur_ctr.wrapping_add(done as u64);
                    crate::ran_kernel(ffi_x86::blake3_servil_avx512_tweak_seq32_x32 as *const ());
                    // Sound: `Platform::AVX512` verified AVX-512F+VL; slices cover `32 * g32` lanes
                    // without `u32` counter wrap.
                    unsafe {
                        ffi_x86::blake3_servil_avx512_tweak_seq32_x32(
                            seg_in[done..].as_ptr().cast(),
                            ctr,
                            g32 as u64,
                            key.as_ptr(),
                            root_flags,
                            seg_out[done..].as_mut_ptr().cast(),
                        );
                    }
                    done += g32 * 32;
                }
                let g16 = (seg_len - done) / 16;
                if g16 > 0 {
                    let ctr = cur_ctr.wrapping_add(done as u64);
                    crate::ran_kernel(ffi_x86::blake3_servil_avx512_tweak_seq32 as *const ());
                    // Sound: `Platform::AVX512` verified AVX-512F+VL; slices cover `16 * g16` lanes
                    // without `u32` counter wrap.
                    unsafe {
                        ffi_x86::blake3_servil_avx512_tweak_seq32(
                            seg_in[done..].as_ptr().cast(),
                            ctr,
                            g16 as u64,
                            key.as_ptr(),
                            root_flags,
                            seg_out[done..].as_mut_ptr().cast(),
                        );
                    }
                    done += g16 * 16;
                }
            }
            if matches!(platform, Platform::AVX2 { .. } | Platform::AVX512 { .. }) {
                let g9 = avx2_p9_groups(seg_len - done);
                if g9 > 0 {
                    let ctr = cur_ctr.wrapping_add(done as u64);
                    crate::ran_kernel(ffi_x86::blake3_servil_avx2_tweak_seq32_p9 as *const ());
                    // Sound: `Platform::AVX2`/`AVX512` verified AVX2; slices cover `9 * g9` lanes
                    // without `u32` counter wrap.
                    unsafe {
                        ffi_x86::blake3_servil_avx2_tweak_seq32_p9(
                            seg_in[done..].as_ptr().cast(),
                            ctr,
                            g9 as u64,
                            key.as_ptr(),
                            root_flags,
                            seg_out[done..].as_mut_ptr().cast(),
                        );
                    }
                    done += g9 * 9;
                }
                let g8 = (seg_len - done) / 8;
                if g8 > 0 {
                    let ctr = cur_ctr.wrapping_add(done as u64);
                    crate::ran_kernel(ffi_x86::blake3_servil_avx2_tweak_seq32 as *const ());
                    // Sound: `Platform::AVX2`/`AVX512` verified AVX2; slices cover `8 * g8` lanes
                    // without `u32` counter wrap.
                    unsafe {
                        ffi_x86::blake3_servil_avx2_tweak_seq32(
                            seg_in[done..].as_ptr().cast(),
                            ctr,
                            g8 as u64,
                            key.as_ptr(),
                            root_flags,
                            seg_out[done..].as_mut_ptr().cast(),
                        );
                    }
                    done += g8 * 8;
                }
            }
        }

        #[cfg(target_arch = "aarch64")]
        {
            if matches!(platform, Platform::SME2) {
                let g19 = (seg_len - done) / 19;
                if g19 >= 4 {
                    let ctr = cur_ctr.wrapping_add(done as u64);
                    crate::ran_kernel(ffi_sme2::blake3_servil_sme2_tweak_seq32_h19 as *const ());
                    // Sound: `Platform::SME2` verified FEAT_SME2; kernel checks SVL == 16 and
                    // TPIDR2_EL0 before entering streaming mode; slices cover `19 * g19` lanes
                    // without `u32` counter wrap.
                    let svl = unsafe {
                        ffi_sme2::blake3_servil_sme2_tweak_seq32_h19(
                            seg_in[done..].as_ptr().cast(),
                            ctr,
                            g19 as u64,
                            key.as_ptr(),
                            root_flags,
                            seg_out[done..].as_mut_ptr().cast(),
                        )
                    };
                    if svl == 16 {
                        done += g19 * 19;
                    }
                }
                let g16 = (seg_len - done) / 16;
                if g16 > 0 {
                    let ctr = cur_ctr.wrapping_add(done as u64);
                    crate::ran_kernel(ffi_sme2::blake3_servil_sme2_tweak_seq32 as *const ());
                    // Sound: `Platform::SME2` verified FEAT_SME2; kernel checks SVL == 16 and
                    // TPIDR2_EL0 before entering streaming mode; slices cover `16 * g16` lanes
                    // without `u32` counter wrap.
                    let svl = unsafe {
                        ffi_sme2::blake3_servil_sme2_tweak_seq32(
                            seg_in[done..].as_ptr().cast(),
                            ctr,
                            g16 as u64,
                            key.as_ptr(),
                            root_flags,
                            seg_out[done..].as_mut_ptr().cast(),
                        )
                    };
                    if svl == 16 {
                        done += g16 * 16;
                    }
                }
            }
            if matches!(platform, Platform::NEON | Platform::SME2) {
                let g11 = (seg_len - done) / 11;
                if g11 > 0 {
                    let ctr = cur_ctr.wrapping_add(done as u64);
                    crate::ran_kernel(ffi_neon::blake3_servil_neon_p11_tweak_seq32 as *const ());
                    // Sound: AArch64 NEON is architectural; slices cover `11 * g11` lanes
                    // without `u32` counter wrap.
                    unsafe {
                        ffi_neon::blake3_servil_neon_p11_tweak_seq32(
                            seg_in[done..].as_ptr().cast(),
                            ctr,
                            g11 as u64,
                            key.as_ptr(),
                            root_flags,
                            seg_out[done..].as_mut_ptr().cast(),
                        );
                    }
                    done += g11 * 11;
                }
            }
        }

        #[cfg(all(target_arch = "arm", blake3_cortex_m_mve))]
        {
            let mut ctrs = [0u64; 16];
            while seg_len - done >= 4 {
                let take = ((seg_len - done) & !3).min(16);
                for (i, slot) in ctrs[..take].iter_mut().enumerate() {
                    *slot = cur_ctr.wrapping_add((done + i) as u64);
                }
                let got = hash_packed_tweak_groups::<OUT>(
                    seg_in[done..done + take].as_flattened(),
                    32,
                    &ctrs[..take],
                    key,
                    flags,
                    &mut seg_out[done..done + take],
                    platform,
                );
                if got == 0 {
                    break;
                }
                done += got;
            }
        }

        let rem = seg_len - done;
        if rem > 0 {
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            let use_padded = rem >= 3 && rem <= 16;
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            let use_padded = false;
            if use_padded {
                let mut ctrs = [0u64; 16];
                for (i, slot) in ctrs[..rem].iter_mut().enumerate() {
                    *slot = cur_ctr.wrapping_add((done + i) as u64);
                }
                let got = hash_packed_tweak_groups::<OUT>(seg_in[done..].as_flattened(), 32, &ctrs[..rem], key, flags, &mut seg_out[done..], platform);
                done += got;
            }
            for i in done..seg_len {
                seg_out[i] = compress_one_at::<OUT>(&seg_in[i], cur_ctr.wrapping_add(i as u64), key, flags, platform);
            }
        }
        offset += seg_len;
    }
}

#[cfg(target_arch = "x86_64")]
type Chain16Fn = unsafe extern "sysv64" fn(*const u8, u64, *const u32, u64, *mut u8, *const u64);
#[cfg(target_arch = "aarch64")]
type Chain16Fn = unsafe extern "C" fn(*const u8, u64, *const u32, u64, *mut u8, *const u64);

// The same one-group ABI on x86 and NEON. Keep NEON scratch out of the
// common frame, and let x86 specialize the call for each kernel width.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[cfg_attr(target_arch = "x86_64", inline(always))]
#[cfg_attr(target_arch = "aarch64", inline(never))]
fn chain16_tail<const W: usize>(kernel: Chain16Fn, init: &[[u8; 16]], counters: &[u64], key: &CVWords, flags_and_steps: u64, out: &mut [[u8; 16]]) {
    let rem = out.len();
    assert!(rem > 0 && rem < W, "chain tail count must be in 1..{W}");
    use core::mem::MaybeUninit;
    // Write each lane once: copying over an already zeroed group adds work
    // to exactly the small batches this path is meant to accelerate.
    let mut pad_in = [MaybeUninit::uninit(); W];
    let mut pad_ctrs = [MaybeUninit::uninit(); W];
    pad_in[..rem].write_copy_of_slice(init);
    pad_in[rem..].fill(MaybeUninit::new([0; 16]));
    pad_ctrs[..rem].write_copy_of_slice(counters);
    pad_ctrs[rem..].fill(MaybeUninit::new(0));
    let mut pad_out = MaybeUninit::<[[u8; 16]; W]>::uninit();
    crate::ran_kernel(kernel as *const ());
    // Sound: callers select a verified W-lane kernel and nonzero steps.
    // Both inputs contain W initialized lanes. One group writes all W
    // digests, including the padded lanes, before we take the real prefix.
    unsafe {
        kernel(pad_in.as_ptr().cast(), 1, key.as_ptr(), flags_and_steps, pad_out.as_mut_ptr().cast(), pad_ctrs.as_ptr().cast());
        out.copy_from_slice(&pad_out.assume_init_ref()[..rem]);
    }
}

/// Evaluate `steps` iterated 16-byte single-block compressions per lane,
/// advancing each lane's 64-bit counter by `1` on each step.
pub(crate) fn compress_chains_16_on(init: &[[u8; 16]], base_counters: &[u64], steps: u32, key: &CVWords, flags: u8, out: &mut [[u8; 16]], platform: Platform) {
    assert_eq!(init.len(), out.len(), "init and out must have the same length");
    assert_eq!(base_counters.len(), out.len(), "base_counters and out must have the same length");
    if out.is_empty() {
        return;
    }
    if steps == 0 {
        out.copy_from_slice(init);
        return;
    }
    #[allow(unused_variables)]
    let root_flags = flags | CHUNK_START | CHUNK_END | ROOT;
    #[allow(unused_variables)]
    let flags_and_steps = u64::from(root_flags) | (u64::from(steps) << 32);
    #[allow(unused_mut)]
    let mut done = 0usize;

    #[cfg(target_arch = "x86_64")]
    {
        let k512_x32: Chain16Fn = ffi_x86::blake3_servil_avx512_tweak_chain16_x32;
        let k512: Chain16Fn = ffi_x86::blake3_servil_avx512_tweak_chain16;
        let kavx2: Chain16Fn = ffi_x86::blake3_servil_avx2_tweak_chain16;
        if matches!(platform, Platform::AVX512 { .. }) {
            let wide_zmm = crate::platform::wide_avx512();
            let g32 = (out.len() - done) / 32;
            if g32 > 0 {
                crate::ran_kernel(k512_x32 as *const ());
                // Sound: `Platform::AVX512` verified AVX-512F+VL; slices cover `32 * g32` lanes.
                unsafe {
                    k512_x32(
                        init[done..].as_ptr().cast(),
                        g32 as u64,
                        key.as_ptr(),
                        flags_and_steps,
                        out[done..].as_mut_ptr().cast(),
                        base_counters[done..].as_ptr(),
                    );
                }
                done += g32 * 32;
            }
            let rem = out.len() - done;
            if wide_zmm && rem >= 17 {
                if done > 0 {
                    let tail = out.len() - 32;
                    crate::ran_kernel(k512_x32 as *const ());
                    // Sound: `done > 0` guarantees `out.len() >= 32`; recomputing trailing lanes writes identical bytes.
                    unsafe {
                        k512_x32(
                            init[tail..].as_ptr().cast(),
                            1,
                            key.as_ptr(),
                            flags_and_steps,
                            out[tail..].as_mut_ptr().cast(),
                            base_counters[tail..].as_ptr(),
                        );
                    }
                } else {
                    chain16_tail::<32>(k512_x32, &init[done..], &base_counters[done..], key, flags_and_steps, &mut out[done..]);
                }
                done += rem;
            }
            let g16 = (out.len() - done) / 16;
            if g16 > 0 {
                crate::ran_kernel(k512 as *const ());
                // Sound: `Platform::AVX512` verified AVX-512F+VL; slices cover `16 * g16` lanes.
                unsafe {
                    k512(
                        init[done..].as_ptr().cast(),
                        g16 as u64,
                        key.as_ptr(),
                        flags_and_steps,
                        out[done..].as_mut_ptr().cast(),
                        base_counters[done..].as_ptr(),
                    );
                }
                done += g16 * 16;
            }
            let rem = out.len() - done;
            if rem >= X86_PACKED_PAD_MIN && (wide_zmm || rem >= 9) {
                if done > 0 {
                    let tail = out.len() - 16;
                    crate::ran_kernel(k512 as *const ());
                    // Sound: `done > 0` guarantees `out.len() >= 16`; recomputing trailing lanes writes identical bytes.
                    unsafe {
                        k512(init[tail..].as_ptr().cast(), 1, key.as_ptr(), flags_and_steps, out[tail..].as_mut_ptr().cast(), base_counters[tail..].as_ptr());
                    }
                } else {
                    chain16_tail::<16>(k512, &init[done..], &base_counters[done..], key, flags_and_steps, &mut out[done..]);
                }
                done += rem;
            }
        }
        if matches!(platform, Platform::AVX2 { .. } | Platform::AVX512 { .. }) {
            let g8 = (out.len() - done) / 8;
            if g8 > 0 {
                crate::ran_kernel(kavx2 as *const ());
                // Sound: `Platform::AVX2`/`AVX512` verified AVX2; slices cover `8 * g8` lanes.
                unsafe {
                    kavx2(
                        init[done..].as_ptr().cast(),
                        g8 as u64,
                        key.as_ptr(),
                        flags_and_steps,
                        out[done..].as_mut_ptr().cast(),
                        base_counters[done..].as_ptr(),
                    );
                }
                done += g8 * 8;
            }
            let rem = out.len() - done;
            let min_pad = if done > 0 { X86_PACKED_OVERLAP_MIN } else { X86_PACKED_PAD_MIN };
            if rem >= min_pad {
                if done > 0 {
                    let tail = out.len() - 8;
                    crate::ran_kernel(kavx2 as *const ());
                    // Sound: `done > 0` guarantees `out.len() >= 8`; recomputing trailing lanes writes identical bytes.
                    unsafe {
                        kavx2(init[tail..].as_ptr().cast(), 1, key.as_ptr(), flags_and_steps, out[tail..].as_mut_ptr().cast(), base_counters[tail..].as_ptr());
                    }
                } else {
                    chain16_tail::<8>(kavx2, &init[done..], &base_counters[done..], key, flags_and_steps, &mut out[done..]);
                }
                done += rem;
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        let ksme2: unsafe extern "C" fn(*const u8, u64, *const u32, u64, *mut u8, *const u64) -> u64 = ffi_sme2::blake3_servil_sme2_tweak_chain16;
        let kneon: unsafe extern "C" fn(*const u8, u64, *const u32, u64, *mut u8, *const u64) = ffi_neon::blake3_servil_neon_p11_tweak_chain16;
        if matches!(platform, Platform::SME2) {
            let g16 = (out.len() - done) / 16;
            if g16 > 0 {
                crate::ran_kernel(ksme2 as *const ());
                // Sound: `Platform::SME2` verified FEAT_SME2; kernel verifies SVL == 16 and
                // TPIDR2_EL0 before entering streaming mode; slices cover `16 * g16` lanes.
                let svl = unsafe {
                    ksme2(
                        init[done..].as_ptr().cast(),
                        g16 as u64,
                        key.as_ptr(),
                        flags_and_steps,
                        out[done..].as_mut_ptr().cast(),
                        base_counters[done..].as_ptr(),
                    )
                };
                if svl == 16 {
                    done += g16 * 16;
                }
            }
        }
        if matches!(platform, Platform::NEON | Platform::SME2) {
            let g11 = (out.len() - done) / 11;
            if g11 > 0 {
                crate::ran_kernel(kneon as *const ());
                // Sound: AArch64 NEON is architectural; slices cover `11 * g11` lanes.
                unsafe {
                    kneon(
                        init[done..].as_ptr().cast(),
                        g11 as u64,
                        key.as_ptr(),
                        flags_and_steps,
                        out[done..].as_mut_ptr().cast(),
                        base_counters[done..].as_ptr(),
                    );
                }
                done += g11 * 11;
            }
            let rem = out.len() - done;
            if rem >= NEON_TWEAK_PAD_MIN {
                if done > 0 {
                    let tail = out.len() - 11;
                    crate::ran_kernel(kneon as *const ());
                    // Sound: `done > 0` guarantees `out.len() >= 11`; recomputing trailing lanes writes identical bytes.
                    unsafe {
                        kneon(init[tail..].as_ptr().cast(), 1, key.as_ptr(), flags_and_steps, out[tail..].as_mut_ptr().cast(), base_counters[tail..].as_ptr());
                    }
                } else {
                    chain16_tail::<11>(kneon, &init[done..], &base_counters[done..], key, flags_and_steps, &mut out[done..]);
                }
                done += rem;
            }
        }
    }

    #[cfg(all(target_arch = "arm", blake3_cortex_m_mve))]
    {
        done += crate::cortex_m::compress_chains_16_mve(&init[done..], &base_counters[done..], steps, key, root_flags, &mut out[done..]);
    }

    for i in done..out.len() {
        let mut state = init[i];
        let mut ctr = base_counters[i];
        for _ in 0..steps {
            state = compress_one_at::<16>(&state, ctr, key, flags, platform);
            ctr = ctr.wrapping_add(1);
        }
        out[i] = state;
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
pub(crate) fn entries_avx2() -> [(&'static str, *const ()); 2] {
    [("avx2_packed16", ffi_x86::blake3_servil_avx2_packed16 as *const ()), ("avx2_packed32", ffi_x86::blake3_servil_avx2_packed32 as *const ())]
}

#[cfg(all(test, target_arch = "x86_64"))]
pub(crate) fn entries_avx512() -> [(&'static str, *const ()); 6] {
    [
        ("avx512_packed16", ffi_x86::blake3_servil_avx512_packed16 as *const ()),
        ("avx512_packed32", ffi_x86::blake3_servil_avx512_packed32 as *const ()),
        ("avx512_packed64", ffi_x86::blake3_servil_avx512_packed64 as *const ()),
        ("avx512_packed16_x32", ffi_x86::blake3_servil_avx512_packed16_x32 as *const ()),
        ("avx512_packed32_x32", ffi_x86::blake3_servil_avx512_packed32_x32 as *const ()),
        ("avx512_packed64_x32", ffi_x86::blake3_servil_avx512_packed64_x32 as *const ()),
    ]
}

#[cfg(target_arch = "x86_64")]
mod ffi_x86 {
    unsafe extern "sysv64" {
        pub fn blake3_servil_avx512_packed16_x32(input: *const u8, groups: u64, key: *const u32, flags: u32, out: *mut u8);
        pub fn blake3_servil_avx512_packed32_x32(input: *const u8, groups: u64, key: *const u32, flags: u32, out: *mut u8);
        pub fn blake3_servil_avx512_packed64_x32(input: *const u8, groups: u64, key: *const u32, flags: u32, out: *mut u8);

        pub fn blake3_servil_avx512_packed16(input: *const u8, groups: u64, key: *const u32, flags: u32, out: *mut u8);
        pub fn blake3_servil_avx512_packed32(input: *const u8, groups: u64, key: *const u32, flags: u32, out: *mut u8);
        pub fn blake3_servil_avx512_packed64(input: *const u8, groups: u64, key: *const u32, flags: u32, out: *mut u8);

        pub fn blake3_servil_avx2_packed16(input: *const u8, groups: u64, key: *const u32, flags: u32, out: *mut u8);
        pub fn blake3_servil_avx2_packed32(input: *const u8, groups: u64, key: *const u32, flags: u32, out: *mut u8);

        pub fn blake3_servil_avx512_packed_tweak16_x32(input: *const u8, groups: u64, key: *const u32, flags: u32, out: *mut u8, counters: *const u64);
        pub fn blake3_servil_avx512_packed_tweak32_x32(input: *const u8, groups: u64, key: *const u32, flags: u32, out: *mut u8, counters: *const u64);
        pub fn blake3_servil_avx512_packed_tweak64_x32(input: *const u8, groups: u64, key: *const u32, flags: u32, out: *mut u8, counters: *const u64);

        pub fn blake3_servil_avx512_packed_tweak16(input: *const u8, groups: u64, key: *const u32, flags: u32, out: *mut u8, counters: *const u64);
        pub fn blake3_servil_avx512_packed_tweak32(input: *const u8, groups: u64, key: *const u32, flags: u32, out: *mut u8, counters: *const u64);
        pub fn blake3_servil_avx512_packed_tweak64(input: *const u8, groups: u64, key: *const u32, flags: u32, out: *mut u8, counters: *const u64);

        pub fn blake3_servil_avx2_packed_tweak16(input: *const u8, groups: u64, key: *const u32, flags: u32, out: *mut u8, counters: *const u64);
        pub fn blake3_servil_avx2_packed_tweak32(input: *const u8, groups: u64, key: *const u32, flags: u32, out: *mut u8, counters: *const u64);
        pub fn blake3_servil_avx2_packed_tweak64(input: *const u8, groups: u64, key: *const u32, flags: u32, out: *mut u8, counters: *const u64);
        pub fn blake3_servil_avx2_packed_tweak16_p9(input: *const u8, groups: u64, key: *const u32, flags: u32, out: *mut u8, counters: *const u64);
        pub fn blake3_servil_avx2_packed_tweak32_p9(input: *const u8, groups: u64, key: *const u32, flags: u32, out: *mut u8, counters: *const u64);
        pub fn blake3_servil_avx2_packed_tweak64_p9(input: *const u8, groups: u64, key: *const u32, flags: u32, out: *mut u8, counters: *const u64);

        pub fn blake3_servil_avx512_tweak_chain16_x32(input: *const u8, groups: u64, key: *const u32, flags_and_steps: u64, out: *mut u8, counters: *const u64);
        pub fn blake3_servil_avx512_tweak_chain16(input: *const u8, groups: u64, key: *const u32, flags_and_steps: u64, out: *mut u8, counters: *const u64);
        pub fn blake3_servil_avx2_tweak_chain16(input: *const u8, groups: u64, key: *const u32, flags_and_steps: u64, out: *mut u8, counters: *const u64);

        pub fn blake3_servil_avx512_tweak_chain16_strided_x32(
            input: *const u8,
            groups: u64,
            key: *const u32,
            flags_steps_stride: u64,
            out: *mut u8,
            start_ctr: u64,
        );
        pub fn blake3_servil_avx512_tweak_chain16_strided(
            input: *const u8,
            groups: u64,
            key: *const u32,
            flags_steps_stride: u64,
            out: *mut u8,
            start_ctr: u64,
        );
        pub fn blake3_servil_avx2_tweak_chain16_strided_p9(
            input: *const u8,
            groups: u64,
            key: *const u32,
            flags_steps_stride: u64,
            out: *mut u8,
            start_ctr: u64,
        );
        pub fn blake3_servil_avx2_tweak_chain16_strided(input: *const u8, groups: u64, key: *const u32, flags_steps_stride: u64, out: *mut u8, start_ctr: u64);

        pub fn blake3_servil_avx512_xof0_x32(start_ctr: u64, groups: u64, key: *const u32, flags: u32, out: *mut u8);
        pub fn blake3_servil_avx512_xof0(start_ctr: u64, groups: u64, key: *const u32, flags: u32, out: *mut u8);
        pub fn blake3_servil_avx2_xof0(start_ctr: u64, groups: u64, key: *const u32, flags: u32, out: *mut u8);

        pub fn blake3_servil_avx512_tweak_range0_x32(start_ctr: u64, groups: u64, key: *const u32, flags: u32, out: *mut u8);
        pub fn blake3_servil_avx512_tweak_range0(start_ctr: u64, groups: u64, key: *const u32, flags: u32, out: *mut u8);
        pub fn blake3_servil_avx2_tweak_range0_p9(start_ctr: u64, groups: u64, key: *const u32, flags: u32, out: *mut u8);
        pub fn blake3_servil_avx2_tweak_range0(start_ctr: u64, groups: u64, key: *const u32, flags: u32, out: *mut u8);

        pub fn blake3_servil_avx512_tweak_range16_x32(input16: *const u32, start_ctr: u64, groups: u64, key: *const u32, flags: u32, out: *mut u8);
        pub fn blake3_servil_avx512_tweak_range16(input16: *const u32, start_ctr: u64, groups: u64, key: *const u32, flags: u32, out: *mut u8);
        pub fn blake3_servil_avx2_tweak_range16(input16: *const u32, start_ctr: u64, groups: u64, key: *const u32, flags: u32, out: *mut u8);

        pub fn blake3_servil_avx512_tweak_seq32_x32(inputs: *const u8, start_ctr: u64, groups: u64, key: *const u32, flags: u32, out: *mut u8);
        pub fn blake3_servil_avx512_tweak_seq32(inputs: *const u8, start_ctr: u64, groups: u64, key: *const u32, flags: u32, out: *mut u8);
        pub fn blake3_servil_avx2_tweak_seq32_p9(inputs: *const u8, start_ctr: u64, groups: u64, key: *const u32, flags: u32, out: *mut u8);
        pub fn blake3_servil_avx2_tweak_seq32(inputs: *const u8, start_ctr: u64, groups: u64, key: *const u32, flags: u32, out: *mut u8);

        pub fn blake3_servil_avx512_tweak_merkle16(args: *const super::MerkleBatchArgs, groups: u64);
        pub fn blake3_servil_avx2_tweak_merkle8(args: *const super::MerkleBatchArgs, groups: u64);
        pub fn blake3_servil_sse41_merkle_path(args: *const super::MerklePathArgs);
    }
}

#[cfg(all(test, target_arch = "aarch64"))]
pub(crate) unsafe fn call_sme2_packed(len: usize, input: *const u8, key: *const u32, flags: u32, out: *mut u8, groups: u64) -> u64 {
    // Sound: caller verified SME2 support and provided buffers covering `16 * groups` packed messages and outputs.
    unsafe {
        match len {
            16 => ffi_sme2::blake3_servil_sme2_packed16(input, key, flags, out, groups),
            32 => ffi_sme2::blake3_servil_sme2_packed32(input, key, flags, out, groups),
            64 => ffi_sme2::blake3_servil_sme2_packed64(input, key, flags, out, groups),
            _ => unreachable!("packed width {len}"),
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod ffi_sme2 {
    unsafe extern "C" {
        pub fn blake3_servil_sme2_packed16(input: *const u8, key: *const u32, flags: u32, out: *mut u8, groups: u64) -> u64;
        pub fn blake3_servil_sme2_packed32(input: *const u8, key: *const u32, flags: u32, out: *mut u8, groups: u64) -> u64;
        pub fn blake3_servil_sme2_packed64(input: *const u8, key: *const u32, flags: u32, out: *mut u8, groups: u64) -> u64;

        pub fn blake3_servil_sme2_packed_tweak16(input: *const u8, key: *const u32, flags: u32, out: *mut u8, groups: u64, counters: *const u64) -> u64;
        pub fn blake3_servil_sme2_packed_tweak32(input: *const u8, key: *const u32, flags: u32, out: *mut u8, groups: u64, counters: *const u64) -> u64;
        pub fn blake3_servil_sme2_packed_tweak64(input: *const u8, key: *const u32, flags: u32, out: *mut u8, groups: u64, counters: *const u64) -> u64;
        pub fn blake3_servil_sme2_packed_tweak64_h19(input: *const u8, key: *const u32, flags: u32, out: *mut u8, groups: u64, counters: *const u64) -> u64;
        pub fn blake3_servil_sme2_tweak_merkle16(args: *const super::MerkleBatchArgs, groups: u64) -> u64;

        pub fn blake3_servil_sme2_tweak_chain16(
            input: *const u8,
            groups: u64,
            key: *const u32,
            flags_and_steps: u64,
            out: *mut u8,
            counters: *const u64,
        ) -> u64;
        pub fn blake3_servil_sme2_tweak_chain16_strided(
            input: *const u8,
            groups: u64,
            key: *const u32,
            flags_steps_stride: u64,
            out: *mut u8,
            start_ctr: u64,
        ) -> u64;
        pub fn blake3_servil_sme2_tweak_chain16_strided_h18(
            input: *const u8,
            groups: u64,
            key: *const u32,
            flags_steps_stride: u64,
            out: *mut u8,
            start_ctr: u64,
        ) -> u64;
        pub fn blake3_servil_sme2_xof0(start_ctr: u64, groups: u64, key: *const u32, flags: u32, out: *mut u8) -> u64;
        pub fn blake3_servil_sme2_tweak_range0(start_ctr: u64, groups: u64, key: *const u32, flags: u32, out: *mut u8) -> u64;
        pub fn blake3_servil_sme2_tweak_range0_h18(start_ctr: u64, groups: u64, key: *const u32, flags: u32, out: *mut u8) -> u64;
        pub fn blake3_servil_sme2_tweak_range16(input16: *const u32, start_ctr: u64, groups: u64, key: *const u32, flags: u32, out: *mut u8) -> u64;
        pub fn blake3_servil_sme2_tweak_seq32(inputs: *const u8, start_ctr: u64, groups: u64, key: *const u32, flags: u32, out: *mut u8) -> u64;
        pub fn blake3_servil_sme2_tweak_seq32_h19(inputs: *const u8, start_ctr: u64, groups: u64, key: *const u32, flags: u32, out: *mut u8) -> u64;
    }
}

#[cfg(target_arch = "aarch64")]
mod ffi_neon {
    unsafe extern "C" {
        pub fn blake3_servil_neon_p11_packed16(input: *const u8, groups: u64, key: *const u32, flags: u32, out: *mut u8);
        pub fn blake3_servil_neon_p11_packed32(input: *const u8, groups: u64, key: *const u32, flags: u32, out: *mut u8);
        pub fn blake3_servil_neon_p11_packed64(input: *const u8, groups: u64, key: *const u32, flags: u32, out: *mut u8);

        pub fn blake3_servil_neon_p11_packed_tweak16(input: *const u8, groups: u64, key: *const u32, flags: u32, out: *mut u8, counters: *const u64);
        pub fn blake3_servil_neon_p11_packed_tweak32(input: *const u8, groups: u64, key: *const u32, flags: u32, out: *mut u8, counters: *const u64);
        pub fn blake3_servil_neon_p11_packed_tweak64(input: *const u8, groups: u64, key: *const u32, flags: u32, out: *mut u8, counters: *const u64);

        pub fn blake3_servil_neon_p11_tweak_chain16(input: *const u8, groups: u64, key: *const u32, flags_and_steps: u64, out: *mut u8, counters: *const u64);
        pub fn blake3_servil_neon_p11_tweak_chain16_strided(
            input: *const u8,
            groups: u64,
            key: *const u32,
            flags_steps_stride: u64,
            out: *mut u8,
            start_ctr: u64,
        );
        pub fn blake3_servil_neon_p11_xof0(start_ctr: u64, groups: u64, key: *const u32, flags: u32, out: *mut u8);
        pub fn blake3_servil_neon_p11_tweak_range0(start_ctr: u64, groups: u64, key: *const u32, flags: u32, out: *mut u8);
        pub fn blake3_servil_neon_p11_tweak_range16(input16: *const u32, start_ctr: u64, groups: u64, key: *const u32, flags: u32, out: *mut u8);
        pub fn blake3_servil_neon_p11_tweak_seq32(inputs: *const u8, start_ctr: u64, groups: u64, key: *const u32, flags: u32, out: *mut u8);
        pub fn blake3_servil_aarch64_merkle_path(
            leaf_out: *mut u8,
            auth_path: *const u8,
            height: u64,
            leaf_index: u32,
            base_ctr: u64,
            level_stride: u64,
            key: *const u32,
            flags: u32,
        );
        pub fn blake3_servil_neon_tweak_merkle8(args: *const super::MerkleBatchArgs, groups: u64);
    }
}

/// Argument block shared by x86-64 (`avx512_tweak_merkle16`, `avx2_tweak_merkle8`)
/// and AArch64 (`neon_tweak_merkle8`) fused Merkle forest kernels.
#[cfg_attr(not(any(target_arch = "x86_64", target_arch = "aarch64")), allow(dead_code))]
#[repr(C)]
struct MerkleBatchArgs {
    records: *const u8,
    indices: *const u32,
    leaf_counters: *const u64,
    node_base_ctrs: *const u64,
    key: *const u32,
    out: *mut u8,
    record_stride_bytes: u64,
    height: u64,
    level_stride: u64,
    flags: u64,
}

/// Argument block for `blake3_servil_sse41_merkle_path` (1-lane SSE4.1 auth-path walker).
#[cfg(target_arch = "x86_64")]
#[repr(C)]
struct MerklePathArgs {
    leaf_out: *mut u8,
    auth_path: *const u8,
    key: *const u32,
    height: u64,
    base_ctr: u64,
    level_stride: u64,
    leaf_index: u64,
    flags: u64,
}

/// Return `true` iff every lane in `[0..count)` stays within a single `u32` low-counter
/// half across all `height` levels (so `t_hi` stays constant inside SIMD Merkle kernels).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline]
fn merkle_batch_no_u32_wrap(node_base_ctrs: &[u64], indices: &[u32], height: usize, level_stride: u64) -> bool {
    if height == 0 {
        return true;
    }
    let Some(max_level_off) = u64::try_from(height - 1).ok().and_then(|h| h.checked_mul(level_stride)) else {
        return false;
    };
    if level_stride > u64::from(u32::MAX) || max_level_off > u64::from(u32::MAX) {
        return false;
    }
    for (&base, &idx) in node_base_ctrs.iter().zip(indices.iter()) {
        let base_lo = base & u64::from(u32::MAX);
        let max_idx_shift = u64::from(idx >> 1);
        if base_lo + max_level_off + max_idx_shift > u64::from(u32::MAX) {
            return false;
        }
    }
    true
}

/// Fused scalar 32-byte Merkle path walker for wide-ALU x86-64 hosts (Zen 5):
/// keeps `key` and the running 16-byte `node` in registers across all `h` levels
/// with zero `Block` zeroing, zero per-level FFI, and `m[8..15] == 0` pruned.
#[cfg(target_arch = "x86_64")]
#[inline]
fn compress_merkle_path_x86_scalar(
    leaf: &[u8; 16],
    auth_path: &[[u8; 16]],
    leaf_index: u32,
    base_counter: u64,
    level_stride: u64,
    key: &CVWords,
    root_flags: u32,
) -> [u8; 16] {
    #[inline(always)]
    fn g(s: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize, x: u32, y: u32) {
        s[a] = s[a].wrapping_add(s[b]).wrapping_add(x);
        s[d] = (s[d] ^ s[a]).rotate_right(16);
        s[c] = s[c].wrapping_add(s[d]);
        s[b] = (s[b] ^ s[c]).rotate_right(12);
        s[a] = s[a].wrapping_add(s[b]).wrapping_add(y);
        s[d] = (s[d] ^ s[a]).rotate_right(8);
        s[c] = s[c].wrapping_add(s[d]);
        s[b] = (s[b] ^ s[c]).rotate_right(7);
    }
    #[inline(always)]
    fn round32(s: &mut [u32; 16], m: &[u32; 8], r: usize) {
        const P: [[u8; 16]; 7] = [
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
            [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8],
            [3, 4, 10, 12, 13, 2, 7, 14, 6, 5, 9, 0, 11, 15, 8, 1],
            [10, 7, 12, 9, 14, 3, 13, 15, 4, 0, 11, 2, 5, 8, 1, 6],
            [12, 13, 9, 11, 15, 10, 14, 8, 7, 2, 5, 3, 0, 1, 6, 4],
            [9, 14, 11, 5, 8, 12, 15, 1, 13, 3, 0, 10, 2, 6, 4, 7],
            [11, 15, 5, 0, 1, 9, 8, 6, 14, 10, 2, 12, 3, 4, 7, 13],
        ];
        let p = P[r];
        let mw = |k: u8| if k < 8 { m[usize::from(k)] } else { 0 };
        g(s, 0, 4, 8, 12, mw(p[0]), mw(p[1]));
        g(s, 1, 5, 9, 13, mw(p[2]), mw(p[3]));
        g(s, 2, 6, 10, 14, mw(p[4]), mw(p[5]));
        g(s, 3, 7, 11, 15, mw(p[6]), mw(p[7]));
        g(s, 0, 5, 10, 15, mw(p[8]), mw(p[9]));
        g(s, 1, 6, 11, 12, mw(p[10]), mw(p[11]));
        g(s, 2, 7, 8, 13, mw(p[12]), mw(p[13]));
        g(s, 3, 4, 9, 14, mw(p[14]), mw(p[15]));
    }
    let mut node = [
        u32::from_le_bytes([leaf[0], leaf[1], leaf[2], leaf[3]]),
        u32::from_le_bytes([leaf[4], leaf[5], leaf[6], leaf[7]]),
        u32::from_le_bytes([leaf[8], leaf[9], leaf[10], leaf[11]]),
        u32::from_le_bytes([leaf[12], leaf[13], leaf[14], leaf[15]]),
    ];
    let mut idx = leaf_index;
    let mut level_base = base_counter;
    for sib_bytes in auth_path {
        let sib = [
            u32::from_le_bytes([sib_bytes[0], sib_bytes[1], sib_bytes[2], sib_bytes[3]]),
            u32::from_le_bytes([sib_bytes[4], sib_bytes[5], sib_bytes[6], sib_bytes[7]]),
            u32::from_le_bytes([sib_bytes[8], sib_bytes[9], sib_bytes[10], sib_bytes[11]]),
            u32::from_le_bytes([sib_bytes[12], sib_bytes[13], sib_bytes[14], sib_bytes[15]]),
        ];
        let m = if (idx & 1) == 0 {
            [node[0], node[1], node[2], node[3], sib[0], sib[1], sib[2], sib[3]]
        } else {
            [sib[0], sib[1], sib[2], sib[3], node[0], node[1], node[2], node[3]]
        };
        idx >>= 1;
        let ctr = level_base.wrapping_add(u64::from(idx));
        level_base = level_base.wrapping_add(level_stride);
        let mut s = [
            key[0],
            key[1],
            key[2],
            key[3],
            key[4],
            key[5],
            key[6],
            key[7],
            crate::IV[0],
            crate::IV[1],
            crate::IV[2],
            crate::IV[3],
            u32::try_from(ctr & u64::from(u32::MAX)).expect("masked to u32"),
            u32::try_from(ctr >> 32).expect("shifted to u32"),
            32,
            root_flags,
        ];
        round32(&mut s, &m, 0);
        round32(&mut s, &m, 1);
        round32(&mut s, &m, 2);
        round32(&mut s, &m, 3);
        round32(&mut s, &m, 4);
        round32(&mut s, &m, 5);
        round32(&mut s, &m, 6);
        node = [s[0] ^ s[8], s[1] ^ s[9], s[2] ^ s[10], s[3] ^ s[11]];
    }
    let mut out = [0u8; 16];
    out[0..4].copy_from_slice(&node[0].to_le_bytes());
    out[4..8].copy_from_slice(&node[1].to_le_bytes());
    out[8..12].copy_from_slice(&node[2].to_le_bytes());
    out[12..16].copy_from_slice(&node[3].to_le_bytes());
    out
}

/// Walk a single binary Merkle authentication path of `auth_path.len()` 16-byte siblings.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compress_merkle_path_on(
    leaf: &[u8; 16],
    auth_path: &[[u8; 16]],
    leaf_index: u32,
    base_counter: u64,
    level_stride: u64,
    key: &CVWords,
    flags: u8,
    platform: Platform,
) -> [u8; 16] {
    if auth_path.is_empty() {
        return *leaf;
    }
    #[cfg(target_arch = "x86_64")]
    {
        let root_flags = u32::from(flags | CHUNK_START | CHUNK_END | ROOT);
        if matches!(platform, Platform::AVX512) && crate::platform::wide_avx512() {
            crate::ran_kernel(compress_merkle_path_x86_scalar as *const ());
            return compress_merkle_path_x86_scalar(leaf, auth_path, leaf_index, base_counter, level_stride, key, root_flags);
        }
        if matches!(platform, Platform::SSE41 | Platform::AVX2 | Platform::AVX512) {
            let mut node = *leaf;
            let args = MerklePathArgs {
                leaf_out: node.as_mut_ptr(),
                auth_path: auth_path.as_ptr().cast(),
                key: key.as_ptr(),
                height: auth_path.len() as u64,
                base_ctr: base_counter,
                level_stride,
                leaf_index: u64::from(leaf_index),
                flags: u64::from(root_flags),
            };
            crate::ran_kernel(ffi_x86::blake3_servil_sse41_merkle_path as *const ());
            // Sound: `Platform::SSE41`/`AVX2`/`AVX512` guarantees SSE4.1; `args` points to
            // valid `node` (16 B writable), `auth_path` (`height * 16` B readable), and `key` (32 B).
            unsafe {
                ffi_x86::blake3_servil_sse41_merkle_path(&raw const args);
            }
            return node;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if matches!(platform, Platform::NEON | Platform::SME2) {
            let mut node = *leaf;
            let root_flags = u32::from(flags | CHUNK_START | CHUNK_END | ROOT);
            crate::ran_kernel(ffi_neon::blake3_servil_aarch64_merkle_path as *const ());
            // Sound: AArch64 integer kernel runs on every AArch64 core; `node` is 16 writable bytes,
            // `auth_path` holds `auth_path.len() * 16` readable bytes, and `key` holds 8 `u32` words.
            unsafe {
                ffi_neon::blake3_servil_aarch64_merkle_path(
                    node.as_mut_ptr(),
                    auth_path.as_ptr().cast(),
                    auth_path.len() as u64,
                    leaf_index,
                    base_counter,
                    level_stride,
                    key.as_ptr(),
                    root_flags,
                );
            }
            return node;
        }
    }
    #[allow(unreachable_code)]
    {
        let mut node = *leaf;
        let mut idx = leaf_index;
        let mut level_base = base_counter;
        let mut pair = [0u8; 32];
        for sib in auth_path {
            if (idx & 1) == 0 {
                pair[..16].copy_from_slice(&node);
                pair[16..].copy_from_slice(sib);
            } else {
                pair[..16].copy_from_slice(sib);
                pair[16..].copy_from_slice(&node);
            }
            idx >>= 1;
            let ctr = level_base.wrapping_add(u64::from(idx));
            level_base = level_base.wrapping_add(level_stride);
            node = compress_one_at::<16>(&pair, ctr, key, flags, platform);
        }
        node
    }
}

/// Walk `out.len()` parallel binary Merkle paths stored at fixed `record_stride` slots in `records`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compress_merkle_paths_on(
    records: &[[u8; 16]],
    record_stride: usize,
    height: usize,
    indices: &[u32],
    leaf_counters: Option<&[u64]>,
    node_base_counters: &[u64],
    level_stride: u64,
    key: &CVWords,
    flags: u8,
    out: &mut [[u8; 16]],
    platform: Platform,
) {
    let n = out.len();
    assert_eq!(indices.len(), n, "indices length must match out length");
    assert_eq!(node_base_counters.len(), n, "node_base_counters length must match out length");
    if let Some(lc) = leaf_counters {
        assert_eq!(lc.len(), n, "leaf_counters length must match out length");
    }
    if n == 0 {
        return;
    }
    let min_stride = height.checked_add(1).expect("merkle height overflow");
    assert!(record_stride >= min_stride, "record_stride {record_stride} must be >= height + 1 ({min_stride})");
    let needed = (n - 1).checked_mul(record_stride).and_then(|v| v.checked_add(min_stride)).expect("records slice length overflow");
    assert!(records.len() >= needed, "records length {} < required {}", records.len(), needed);

    #[cfg_attr(not(any(target_arch = "x86_64", target_arch = "aarch64", all(target_arch = "arm", blake3_cortex_m_mve))), allow(unused_mut))]
    let mut done = 0usize;

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    let root_flags = u64::from(flags | CHUNK_START | CHUNK_END | ROOT);
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    let stride_bytes = if n >= 8 { u64::try_from(record_stride.checked_mul(16).expect("stride bytes overflow")).expect("stride fits u64") } else { 0 };

    #[cfg(target_arch = "x86_64")]
    {
        if matches!(platform, Platform::AVX512) {
            while n - done >= 16 {
                let mut g = 0usize;
                while done + (g + 1) * 16 <= n
                    && merkle_batch_no_u32_wrap(
                        &node_base_counters[done + g * 16..done + (g + 1) * 16],
                        &indices[done + g * 16..done + (g + 1) * 16],
                        height,
                        level_stride,
                    )
                {
                    g += 1;
                }
                if g == 0 {
                    break;
                }
                let args = MerkleBatchArgs {
                    records: records[done * record_stride..].as_ptr().cast(),
                    indices: indices[done..].as_ptr(),
                    leaf_counters: leaf_counters.map_or(core::ptr::null(), |lc| lc[done..].as_ptr()),
                    node_base_ctrs: node_base_counters[done..].as_ptr(),
                    key: key.as_ptr(),
                    out: out[done..].as_mut_ptr().cast(),
                    record_stride_bytes: stride_bytes,
                    height: height as u64,
                    level_stride,
                    flags: root_flags,
                };
                crate::ran_kernel(ffi_x86::blake3_servil_avx512_tweak_merkle16 as *const ());
                // Sound: `Platform::AVX512` verified AVX-512F+VL; all slices cover `16 * g` lanes
                // and `merkle_batch_no_u32_wrap` verified no `u32` counter wrap across `height`.
                unsafe {
                    ffi_x86::blake3_servil_avx512_tweak_merkle16(&raw const args, g as u64);
                }
                done += g * 16;
            }
        }
        if matches!(platform, Platform::AVX2 | Platform::AVX512) {
            while n - done >= 8 {
                let mut g = 0usize;
                while done + (g + 1) * 8 <= n
                    && merkle_batch_no_u32_wrap(
                        &node_base_counters[done + g * 8..done + (g + 1) * 8],
                        &indices[done + g * 8..done + (g + 1) * 8],
                        height,
                        level_stride,
                    )
                {
                    g += 1;
                }
                if g == 0 {
                    break;
                }
                let args = MerkleBatchArgs {
                    records: records[done * record_stride..].as_ptr().cast(),
                    indices: indices[done..].as_ptr(),
                    leaf_counters: leaf_counters.map_or(core::ptr::null(), |lc| lc[done..].as_ptr()),
                    node_base_ctrs: node_base_counters[done..].as_ptr(),
                    key: key.as_ptr(),
                    out: out[done..].as_mut_ptr().cast(),
                    record_stride_bytes: stride_bytes,
                    height: height as u64,
                    level_stride,
                    flags: root_flags,
                };
                crate::ran_kernel(ffi_x86::blake3_servil_avx2_tweak_merkle8 as *const ());
                // Sound: `Platform::AVX2`/`AVX512` verified AVX2; all slices cover `8 * g` lanes
                // and `merkle_batch_no_u32_wrap` verified no `u32` counter wrap across `height`.
                unsafe {
                    ffi_x86::blake3_servil_avx2_tweak_merkle8(&raw const args, g as u64);
                }
                done += g * 8;
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        if matches!(platform, Platform::SME2) {
            while n - done >= 16 {
                let mut g = 0usize;
                while done + (g + 1) * 16 <= n
                    && merkle_batch_no_u32_wrap(
                        &node_base_counters[done + g * 16..done + (g + 1) * 16],
                        &indices[done + g * 16..done + (g + 1) * 16],
                        height,
                        level_stride,
                    )
                {
                    g += 1;
                }
                if g == 0 {
                    break;
                }
                let args = MerkleBatchArgs {
                    records: records[done * record_stride..].as_ptr().cast(),
                    indices: indices[done..].as_ptr(),
                    leaf_counters: leaf_counters.map_or(core::ptr::null(), |lc| lc[done..].as_ptr()),
                    node_base_ctrs: node_base_counters[done..].as_ptr(),
                    key: key.as_ptr(),
                    out: out[done..].as_mut_ptr().cast(),
                    record_stride_bytes: stride_bytes,
                    height: height as u64,
                    level_stride,
                    flags: root_flags,
                };
                // Sound: `Platform::SME2` verified FEAT_SME2; kernel checks SVL == 16 and
                // TPIDR2_EL0 before entering streaming mode; slices cover `16 * g` lanes
                // and `merkle_batch_no_u32_wrap` verified no `u32` counter wrap across `height`.
                let svl = unsafe { ffi_sme2::blake3_servil_sme2_tweak_merkle16(&raw const args, g as u64) };
                if svl == 16 {
                    crate::ran_kernel(ffi_sme2::blake3_servil_sme2_tweak_merkle16 as *const ());
                    done += g * 16;
                } else {
                    break;
                }
            }
        }
        if matches!(platform, Platform::NEON | Platform::SME2) {
            while n - done >= 8 {
                let mut g = 0usize;
                while done + (g + 1) * 8 <= n
                    && merkle_batch_no_u32_wrap(
                        &node_base_counters[done + g * 8..done + (g + 1) * 8],
                        &indices[done + g * 8..done + (g + 1) * 8],
                        height,
                        level_stride,
                    )
                {
                    g += 1;
                }
                if g == 0 {
                    break;
                }
                let args = MerkleBatchArgs {
                    records: records[done * record_stride..].as_ptr().cast(),
                    indices: indices[done..].as_ptr(),
                    leaf_counters: leaf_counters.map_or(core::ptr::null(), |lc| lc[done..].as_ptr()),
                    node_base_ctrs: node_base_counters[done..].as_ptr(),
                    key: key.as_ptr(),
                    out: out[done..].as_mut_ptr().cast(),
                    record_stride_bytes: stride_bytes,
                    height: height as u64,
                    level_stride,
                    flags: root_flags,
                };
                crate::ran_kernel(ffi_neon::blake3_servil_neon_tweak_merkle8 as *const ());
                // Sound: AArch64 NEON is architectural; all slices cover `8 * g` lanes
                // and `merkle_batch_no_u32_wrap` verified no `u32` counter wrap across `height`.
                unsafe {
                    ffi_neon::blake3_servil_neon_tweak_merkle8(&raw const args, g as u64);
                }
                done += g * 8;
            }
        }
    }

    #[cfg(all(target_arch = "arm", blake3_cortex_m_mve))]
    {
        done += crate::cortex_m::compress_merkle_paths_mve(
            records,
            record_stride,
            height,
            indices,
            leaf_counters,
            node_base_counters,
            level_stride,
            key,
            flags | CHUNK_START | CHUNK_END | ROOT,
            out,
        );
    }

    for i in done..n {
        let base = i * record_stride;
        let leaf = if let Some(lc) = leaf_counters { compress_one_at::<16>(&records[base], lc[i], key, flags, platform) } else { records[base] };
        out[i] = compress_merkle_path_on(&leaf, &records[base + 1..base + 1 + height], indices[i], node_base_counters[i], level_stride, key, flags, platform);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Mode;
    use crate::OUT_LEN;
    use crate::throughput::hash_many;

    fn check_width<const N: usize>()
    where
        [[u8; N]]: crate::block::Prepared,
    {
        crate::initialize();
        let key = [0x42u8; 32];
        let ctx = "blake3-servil packed direct-load test";
        for (m_idx, mode) in [Mode::Plain, Mode::Keyed(&key), Mode::DeriveKey(ctx)].into_iter().enumerate() {
            for count in [0usize, 1, 7, 8, 9, 10, 11, 12, 15, 16, 17, 22, 24, 27, 32, 33, 43] {
                let mut packed = std::vec![[0u8; N]; count];
                for (i, slot) in packed.iter_mut().enumerate() {
                    for (j, b) in slot.iter_mut().enumerate() {
                        *b = ((i.wrapping_mul(257).wrapping_add(j.wrapping_mul(31))) ^ 0x5c).to_le_bytes()[0];
                    }
                }
                let mut out = std::vec![[0u8; OUT_LEN]; count];
                hash_many(mode, packed.as_slice(), &mut out);
                for (i, slot) in packed.iter().enumerate() {
                    let want = crate::test::official::hash(mode, slot);
                    assert_eq!(out[i], want, "Packed<{N}> count={count} i={i} mode={m_idx}");
                }
            }
        }
    }

    #[test]
    fn packed_16_32_64_match_official_across_counts_and_modes() {
        check_width::<16>();
        check_width::<32>();
        check_width::<64>();
    }

    #[test]
    fn packed_whole_groups_take_direct_load_kernels() {
        crate::initialize();
        let platform = Platform::detect();
        let (group_len, entries): (usize, [usize; 2]) = match platform {
            #[cfg(target_arch = "aarch64")]
            Platform::SME2 { .. } => {
                (16, [ffi_sme2::blake3_servil_sme2_packed16 as *const () as usize, ffi_sme2::blake3_servil_sme2_packed32 as *const () as usize])
            }
            #[cfg(target_arch = "aarch64")]
            Platform::NEON { .. } => {
                (11, [ffi_neon::blake3_servil_neon_p11_packed16 as *const () as usize, ffi_neon::blake3_servil_neon_p11_packed32 as *const () as usize])
            }
            #[cfg(target_arch = "x86_64")]
            Platform::AVX512 { .. } => {
                (16, [ffi_x86::blake3_servil_avx512_packed16 as *const () as usize, ffi_x86::blake3_servil_avx512_packed32 as *const () as usize])
            }
            #[cfg(target_arch = "x86_64")]
            Platform::AVX2 { .. } => {
                (8, [ffi_x86::blake3_servil_avx2_packed16 as *const () as usize, ffi_x86::blake3_servil_avx2_packed32 as *const () as usize])
            }
            #[cfg(target_arch = "x86_64")]
            Platform::SSE41 { .. } => return, // (riscv64 arm follows; kept adjacent so the diff hunk stays anchored)
            #[cfg(target_arch = "riscv64")]
            Platform::RISCV | Platform::RiscvZve32x | Platform::RiscvZvkb => return, // Tier 2: no packed kernel dispatch
            #[cfg(target_arch = "arm")]
            Platform::CortexM { .. } => return, // Tier 2 scalar: no packed kernel dispatch
        };

        for (idx, len) in [16usize, 32].into_iter().enumerate() {
            #[cfg(target_arch = "aarch64")]
            let below_group = if matches!(platform, Platform::NEON { .. }) { NEON_PACKED_PAD_MIN - 1 } else { group_len - 1 };
            #[cfg(target_arch = "x86_64")]
            let below_group = X86_PACKED_PAD_MIN - 1;
            #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
            let below_group = group_len - 1;
            #[cfg(target_arch = "x86_64")]
            let x32_entry =
                [ffi_x86::blake3_servil_avx512_packed16_x32 as *const () as usize, ffi_x86::blake3_servil_avx512_packed32_x32 as *const () as usize][idx];
            for (count, reached) in [(group_len, true), (2 * group_len, true), (below_group, false)] {
                let mut input = std::vec![0u8; count * len];
                for (i, b) in input.iter_mut().enumerate() {
                    *b = (i.wrapping_mul(17) ^ 0x33).to_le_bytes()[0];
                }
                let mut out = std::vec![[0u8; OUT_LEN]; count];
                crate::RAN_ENTRIES.with(|r| r.borrow_mut().clear());
                crate::many::hash_many_on(&input, len, len, &crate::IV, 0, &mut out, platform);
                let ran = crate::RAN_ENTRIES.with(|r| r.borrow().clone());
                #[cfg(target_arch = "x86_64")]
                let expected = if matches!(platform, Platform::AVX512 { .. }) && count == 32 { x32_entry } else { entries[idx] };
                #[cfg(not(target_arch = "x86_64"))]
                let expected = entries[idx];
                assert_eq!(ran.contains(&expected), reached, "packed<{len}> count={count}");
                if reached {
                    assert_eq!(ran.len(), 1, "packed<{len}> exact groups run direct kernel alone: {ran:?}");
                }
            }
        }

        // Verify direct packed64 dispatch for 32-byte `hash_many` (AVX-512,
        // non-Apple NEON; #639).
        #[cfg(target_arch = "x86_64")]
        if matches!(platform, Platform::AVX512 { .. }) {
            for (count, expected) in [
                (16usize, ffi_x86::blake3_servil_avx512_packed64 as *const () as usize),
                (32usize, ffi_x86::blake3_servil_avx512_packed64_x32 as *const () as usize),
            ] {
                let input = std::vec![0x5Au8; count * 64];
                let mut out32 = std::vec![[0u8; OUT_LEN]; count];
                crate::RAN_ENTRIES.with(|r| r.borrow_mut().clear());
                crate::many::hash_many_on(&input, 64, 64, &crate::IV, 0, &mut out32, platform);
                let ran32 = crate::RAN_ENTRIES.with(|r| r.borrow().clone());
                assert!(ran32.contains(&expected) && ran32.len() == 1, "avx512 packed64 full32 count={count}: {ran32:?}");
            }
        }
        #[cfg(target_arch = "aarch64")]
        if matches!(platform, Platform::NEON { .. }) && !crate::neon_hybrid::apple_cores() {
            let expected64 = ffi_neon::blake3_servil_neon_p11_packed64 as *const () as usize;
            for count in [group_len, 2 * group_len] {
                let input = std::vec![0x5Au8; count * 64];
                let mut out32 = std::vec![[0u8; OUT_LEN]; count];
                crate::RAN_ENTRIES.with(|r| r.borrow_mut().clear());
                crate::many::hash_many_on(&input, 64, 64, &crate::IV, 0, &mut out32, platform);
                let ran32 = crate::RAN_ENTRIES.with(|r| r.borrow().clone());
                assert!(ran32.contains(&expected64) && ran32.len() == 1, "non-Apple NEON packed64 full32 count={count}: {ran32:?}");
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn packed_x86_both_wide_and_narrow_avx512_branches_dispatch_and_match() {
        crate::initialize();
        let Some(avx512) = Platform::avx512() else {
            return;
        };
        let avx2_entries = entries_avx2();
        let avx512_entries = entries_avx512();
        let rflags = crate::CHUNK_START | crate::CHUNK_END | crate::ROOT;
        for wide in [false, true] {
            for (idx, len) in [16usize, 32, 64].into_iter().enumerate() {
                let p2 = if len == crate::BLOCK_LEN { 0 } else { avx2_entries[idx].1 as usize };
                let p512 = avx512_entries[idx].1 as usize;
                let p512_x32 = avx512_entries[idx + 3].1 as usize;
                for count in 1usize..=64 {
                    let mut input = std::vec![0u8; count * len];
                    for (i, b) in input.iter_mut().enumerate() {
                        *b = ((i.wrapping_mul(37) ^ len.wrapping_mul(11) ^ 0x5c) & 0xff) as u8;
                    }
                    let mut out = std::vec![[0u8; OUT_LEN]; count];
                    crate::RAN_ENTRIES.with(|r| r.borrow_mut().clear());
                    let done = hash_packed_groups_x86(&input, len, crate::IV, rflags, &mut out, avx512, wide);
                    let ran = crate::RAN_ENTRIES.with(|r| r.borrow().clone());
                    let rem32 = count % 32;
                    let wide_x32_tail = wide && count >= 32 && rem32 >= 17;
                    let rem16 = if wide_x32_tail { 0 } else { count % 16 };
                    let avx512_tail = !wide_x32_tail && ((wide && rem16 >= 3) || (!wide && rem16 >= 9));
                    let avx2_tail = len != crate::BLOCK_LEN && !wide_x32_tail && ((!wide && (3..=8).contains(&rem16)) || (count >= 16 && rem16 == 2));
                    let want_done = if wide_x32_tail || avx512_tail || avx2_tail { count } else { count - rem16 };
                    assert_eq!(done, want_done, "wide={wide} len={len} count={count}");
                    let want_x32 = count >= 32;
                    let want_p512 = !wide_x32_tail && ((rem32 >= 16) || avx512_tail);
                    let want_p2 = avx2_tail;
                    assert_eq!(ran.contains(&p512_x32), want_x32, "wide={wide} len={len} count={count} x32");
                    assert_eq!(ran.contains(&p512), want_p512, "wide={wide} len={len} count={count} p512");
                    if p2 != 0 {
                        assert_eq!(ran.contains(&p2), want_p2, "wide={wide} len={len} count={count} p2");
                    }
                    for i in 0..done {
                        let want = crate::test::official::hash(Mode::Plain, &input[i * len..(i + 1) * len]);
                        assert_eq!(out[i], want, "wide={wide} len={len} count={count} lane={i}");
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    fn fill_distinct_packed(buf: &mut [u8], len: usize) {
        for (msg_idx, msg) in buf.chunks_exact_mut(len).enumerate() {
            let tag = (msg_idx as u32).to_le_bytes();
            msg[..4].copy_from_slice(&tag);
            for (j, b) in msg[4..].iter_mut().enumerate() {
                *b = ((msg_idx.wrapping_mul(37) ^ j.wrapping_mul(17) ^ 0xa5) & 0xff) as u8;
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn packed_neon_padded_tail_threshold_and_digests() {
        crate::initialize();
        let neon = Platform::own_core();
        let neon_entries = [
            ffi_neon::blake3_servil_neon_p11_packed16 as *const () as usize,
            ffi_neon::blake3_servil_neon_p11_packed32 as *const () as usize,
            ffi_neon::blake3_servil_neon_p11_packed64 as *const () as usize,
        ];
        let key_bytes = [0x42u8; 32];
        let ctx = "blake3-servil neon packed tail test";
        for mode in [Mode::Plain, Mode::Keyed(&key_bytes), Mode::DeriveKey(ctx)] {
            let (key, flags) = mode.key_and_flags();
            for (idx, len) in [16usize, 32, 64].into_iter().enumerate() {
                for (count, want_done, want_ran) in [
                    (NEON_PACKED_PAD_MIN - 1, 0, false),
                    (NEON_PACKED_PAD_MIN, NEON_PACKED_PAD_MIN, true),
                    (9, 9, true),
                    (10, 10, true),
                    (18, 11, true),
                    (19, 19, true),
                    (20, 20, true),
                    (21, 21, true),
                ] {
                    let mut input = std::vec![0u8; count * len];
                    fill_distinct_packed(&mut input, len);
                    let mut out = std::vec![[0u8; OUT_LEN]; count];
                    crate::RAN_ENTRIES.with(|r| r.borrow_mut().clear());
                    NEON_PACKED_CALLS.with(|c| *c.borrow_mut() = Some(std::vec::Vec::new()));
                    let done = hash_packed_groups(&input, len, &key, flags, &mut out, neon);
                    let calls = NEON_PACKED_CALLS.with(|c| c.borrow_mut().take()).unwrap();
                    let ran = crate::RAN_ENTRIES.with(|r| r.borrow().clone());
                    let in_base = input.as_ptr() as usize;
                    let out_base = out.as_ptr() as usize;
                    assert_eq!(done, want_done, "NEON packed<{len}> count={count}");
                    assert_eq!(ran.contains(&neon_entries[idx]), want_ran, "NEON packed<{len}> count={count} ran={ran:?}");
                    if !want_ran {
                        assert!(calls.is_empty(), "NEON packed<{len}> count={count} unexpected calls={calls:?}");
                    } else if count < 11 {
                        // Lone 8..=10-message batch runs through stack scratch.
                        assert_eq!(calls.len(), 1, "NEON lone tail packed<{len}> count={count}");
                        assert_eq!(calls[0].2, 1);
                        assert_ne!(calls[0].0, in_base, "NEON lone tail must use input scratch");
                        assert_ne!(calls[0].1, out_base, "NEON lone tail must use output scratch");
                    } else if count == 18 {
                        assert_eq!(calls, std::vec![(in_base, out_base, 1)], "NEON packed<{len}> count={count}");
                    } else {
                        // 19..=21: 1 full group at 0 + 1 in-place overlapping tail at count - 11.
                        let tail = count - 11;
                        assert_eq!(
                            calls,
                            std::vec![(in_base, out_base, 1), (in_base + tail * len, out_base + tail * OUT_LEN, 1)],
                            "NEON overlapping tail packed<{len}> count={count}"
                        );
                    }
                    for i in 0..done {
                        let want = crate::test::official::hash(mode, &input[i * len..][..len]);
                        assert_eq!(out[i], want, "NEON packed<{len}> count={count} i={i}");
                    }
                }
            }
        }
        // When running on a 512-bit SME2 thread, also verify post-SME2 NEON
        // in-place overlapping tails (16 + 7..=11 and 32 + 8..=10) check both
        // kernels, exact in-place pointer offsets, and distinct per-lane digests.
        if let Some(sme2) = Platform::sme2() {
            let sme2_entries = [
                ffi_sme2::blake3_servil_sme2_packed16 as *const () as usize,
                ffi_sme2::blake3_servil_sme2_packed32 as *const () as usize,
                ffi_sme2::blake3_servil_sme2_packed64 as *const () as usize,
            ];
            let (key, flags) = Mode::Keyed(&key_bytes).key_and_flags();
            for (idx, len) in [16usize, 32, 64].into_iter().enumerate() {
                for (count, want_done, want_neon) in
                    [(23, 16, false), (24, 24, true), (25, 25, true), (26, 26, true), (27, 27, true), (40, 40, true), (41, 41, true), (42, 42, true)]
                {
                    let mut input = std::vec![0u8; count * len];
                    fill_distinct_packed(&mut input, len);
                    let mut out = std::vec![[0u8; OUT_LEN]; count];
                    crate::RAN_ENTRIES.with(|r| r.borrow_mut().clear());
                    NEON_PACKED_CALLS.with(|c| *c.borrow_mut() = Some(std::vec::Vec::new()));
                    let done = hash_packed_groups(&input, len, &key, flags, &mut out, sme2);
                    let calls = NEON_PACKED_CALLS.with(|c| c.borrow_mut().take()).unwrap();
                    let ran = crate::RAN_ENTRIES.with(|r| r.borrow().clone());
                    let in_base = input.as_ptr() as usize;
                    let out_base = out.as_ptr() as usize;
                    assert_eq!(done, want_done, "SME2+NEON packed<{len}> count={count}");
                    assert!(ran.contains(&sme2_entries[idx]), "SME2 packed<{len}> count={count} ran={ran:?}");
                    assert_eq!(ran.contains(&neon_entries[idx]), want_neon, "post-SME2 NEON packed<{len}> count={count} ran={ran:?}");
                    if !want_neon {
                        assert!(calls.is_empty(), "post-SME2 packed<{len}> count={count} unexpected NEON calls={calls:?}");
                    } else {
                        let tail = count - 11;
                        assert_eq!(
                            calls,
                            std::vec![(in_base + tail * len, out_base + tail * OUT_LEN, 1)],
                            "post-SME2 in-place NEON tail packed<{len}> count={count}"
                        );
                    }
                    for i in 0..done {
                        let want = crate::test::official::hash(Mode::Keyed(&key_bytes), &input[i * len..][..len]);
                        assert_eq!(out[i], want, "SME2+NEON packed<{len}> count={count} i={i}");
                    }
                }
            }
        }
    }

    #[test]
    fn packed_direct_load_kernels_respect_guard_pages() {
        use crate::test::guard::Guarded;
        crate::initialize();
        let detected = Platform::detect();
        let own = Platform::own_core();
        let platforms: &[Platform] = if own == detected { &[detected] } else { &[detected, own] };
        for &platform in platforms {
            for len in [16usize, 32, 64] {
                for count in [8usize, 10, 11, 16, 19, 21, 22, 24, 26, 27, 32, 43] {
                    for at_end in [false, true] {
                        let mut input = Guarded::new(count * len, at_end);
                        for (msg_idx, msg) in input.bytes().chunks_exact_mut(len).enumerate() {
                            msg[..4].copy_from_slice(&(msg_idx as u32).to_le_bytes());
                            for (j, b) in msg[4..].iter_mut().enumerate() {
                                *b = ((msg_idx.wrapping_mul(29) ^ j.wrapping_mul(13) ^ 0x71) & 0xff) as u8;
                            }
                        }
                        let mut out = Guarded::new(count * OUT_LEN, at_end);
                        let out_slice = out.bytes().as_chunks_mut::<OUT_LEN>().0;
                        crate::many::hash_many_on(input.bytes(), len, len, &crate::IV, 0, out_slice, platform);
                        for (i, (msg, got)) in input.bytes().chunks_exact(len).zip(out_slice.iter()).enumerate() {
                            assert_eq!(*got, crate::test::official::hash(Mode::Plain, msg), "len={len} count={count} at_end={at_end} i={i}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "packed messages are 16, 32, or 64 bytes")]
    fn hash_packed_groups_rejects_invalid_len() {
        crate::initialize();
        // Use 1 output (below every packed SIMD group width of 4/8/16) so even
        // if validation were stripped, no SIMD kernel would run on this fixture.
        let input = [0u8; 56];
        let mut out = [[0u8; OUT_LEN]; 1];
        let _ = hash_packed_groups(&input, 56, &crate::IV, 0, &mut out, Platform::detect());
    }

    #[test]
    #[should_panic(expected = "packed input length must equal len * outputs.len()")]
    fn hash_packed_groups_rejects_short_input() {
        crate::initialize();
        let input = [0u8; 15];
        let mut out = [[0u8; OUT_LEN]; 1];
        let _ = hash_packed_groups(&input, 16, &crate::IV, 0, &mut out, Platform::detect());
    }

    #[test]
    #[should_panic(expected = "packed input length must equal len * outputs.len()")]
    fn hash_packed_groups_rejects_excess_input() {
        crate::initialize();
        let input = [0u8; 17];
        let mut out = [[0u8; OUT_LEN]; 1];
        let _ = hash_packed_groups(&input, 16, &crate::IV, 0, &mut out, Platform::detect());
    }

    fn ref_compress_at(key: &CVWords, flags: u8, input: &[u8], counter: u64) -> [u8; OUT_LEN] {
        let mut block = [0u8; crate::BLOCK_LEN];
        block[..input.len()].copy_from_slice(input);
        let mut m = [0u32; 16];
        for (w, ch) in m.iter_mut().zip(block.chunks_exact(4)) {
            *w = u32::from_le_bytes(ch.try_into().unwrap());
        }
        let mut s = [
            key[0],
            key[1],
            key[2],
            key[3],
            key[4],
            key[5],
            key[6],
            key[7],
            crate::IV[0],
            crate::IV[1],
            crate::IV[2],
            crate::IV[3],
            counter as u32,
            (counter >> 32) as u32,
            u32::try_from(input.len()).unwrap(),
            u32::from(flags | CHUNK_START | CHUNK_END | ROOT),
        ];
        let g = |st: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize, mx: u32, my: u32| {
            st[a] = st[a].wrapping_add(st[b]).wrapping_add(mx);
            st[d] = (st[d] ^ st[a]).rotate_right(16);
            st[c] = st[c].wrapping_add(st[d]);
            st[b] = (st[b] ^ st[c]).rotate_right(12);
            st[a] = st[a].wrapping_add(st[b]).wrapping_add(my);
            st[d] = (st[d] ^ st[a]).rotate_right(8);
            st[c] = st[c].wrapping_add(st[d]);
            st[b] = (st[b] ^ st[c]).rotate_right(7);
        };
        for _ in 0..7 {
            g(&mut s, 0, 4, 8, 12, m[0], m[1]);
            g(&mut s, 1, 5, 9, 13, m[2], m[3]);
            g(&mut s, 2, 6, 10, 14, m[4], m[5]);
            g(&mut s, 3, 7, 11, 15, m[6], m[7]);
            g(&mut s, 0, 5, 10, 15, m[8], m[9]);
            g(&mut s, 1, 6, 11, 12, m[10], m[11]);
            g(&mut s, 2, 7, 8, 13, m[12], m[13]);
            g(&mut s, 3, 4, 9, 14, m[14], m[15]);
            let perm = [m[2], m[6], m[3], m[10], m[7], m[0], m[4], m[13], m[1], m[11], m[12], m[5], m[9], m[14], m[15], m[8]];
            m = perm;
        }
        let mut out = [0u8; OUT_LEN];
        for i in 0..8 {
            out[4 * i..4 * i + 4].copy_from_slice(&(s[i] ^ s[i + 8]).to_le_bytes());
        }
        out
    }

    fn check_tweak_width<const N: usize>() {
        crate::initialize();
        let key = [0x60u8; 32];
        let th = crate::throughput::TreeHasher::new(Mode::Keyed(&key));
        let th_core = crate::throughput::TreeHasher::new(Mode::Keyed(&key)).on_this_core();
        let mut key_words = [0u32; 8];
        for (w, ch) in key_words.iter_mut().zip(key.chunks_exact(4)) {
            *w = u32::from_le_bytes(ch.try_into().unwrap());
        }
        for count in [0usize, 1, 2, 3, 4, 7, 8, 9, 10, 11, 12, 15, 16, 17, 19, 20, 22, 31, 32, 33, 48, 63, 64, 67] {
            let mut inputs = std::vec![[0u8; N]; count];
            let mut counters = std::vec![0u64; count];
            for i in 0..count {
                for j in 0..N {
                    inputs[i][j] = ((i.wrapping_mul(131).wrapping_add(j.wrapping_mul(17))) ^ 0xA5) as u8;
                }
                // Exercise low counters, u32::MAX carry boundary, t < 2^58 domains, and full 64-bit counters.
                counters[i] = match i % 4 {
                    0 => ((0xCu64) << 54) | (0x60u64 << 46) | (i as u64),
                    1 => 0xFFFF_FFFEu64.wrapping_add(i as u64),
                    2 => ((0xDu64) << 54) | ((i as u64).wrapping_mul(0x0101_0001)),
                    _ => 0xF000_0000_0000_0000u64 | ((i as u64) << 33) | (i as u64),
                };
            }
            for hasher in [&th, &th_core] {
                let mut out16 = std::vec![[0u8; 16]; count];
                hasher.compress_many_at_trunc16(&inputs, &counters, &mut out16);
                for i in 0..count {
                    let want = ref_compress_at(&key_words, crate::KEYED_HASH, &inputs[i], counters[i]);
                    assert_eq!(out16[i], want[..16], "compress_many_at_trunc16<{N}> count={count} i={i}");
                    // For t < 2^58, verify bit-exact parity with standard official BLAKE3 keyed XOF seek (64 * t).
                    if counters[i] < (1u64 << 58) {
                        let mut xof = blake3::Hasher::new_keyed(&key);
                        xof.update(&inputs[i]);
                        let mut reader = xof.finalize_xof();
                        reader.set_position(counters[i] * 64);
                        let mut xof_out = [0u8; 32];
                        reader.fill(&mut xof_out);
                        assert_eq!(out16[i], xof_out[..16], "XOF seek parity mismatch for N={N} i={i}");
                    }
                }
            }
        }
    }

    #[test]
    fn compress_many_at_16_32_64_match_reference_and_standard_xof() {
        check_tweak_width::<16>();
        check_tweak_width::<32>();
        check_tweak_width::<64>();
    }

    #[test]
    fn compress_at_counter_range_and_chains_16_match_reference_and_standard_xof() {
        crate::initialize();
        let key = [0x3Cu8; 32];
        let mut key_words = [0u32; 8];
        for (w, ch) in key_words.iter_mut().zip(key.chunks_exact(4)) {
            *w = u32::from_le_bytes(ch.try_into().unwrap());
        }
        let th = crate::throughput::TreeHasher::new(Mode::Keyed(&key));
        let th_core = crate::throughput::TreeHasher::new(Mode::Keyed(&key)).on_this_core();
        for len in [0usize, 1, 15, 16, 31, 32, 48, 64] {
            let mut input = std::vec![0u8; len];
            for (j, b) in input.iter_mut().enumerate() {
                *b = (j.wrapping_mul(37) ^ 0x5A) as u8;
            }
            // Test t = 2^58 - 1 boundary for compress_at against official keyed XOF seek!
            let boundary_t = (1u64 << 58) - 1;
            let got = th.compress_at(&input, boundary_t);
            let mut xof = blake3::Hasher::new_keyed(&key);
            xof.update(&input);
            let mut reader = xof.finalize_xof();
            reader.set_position(boundary_t * 64);
            let mut xof_out = [0u8; 32];
            reader.fill(&mut xof_out);
            assert_eq!(*got.as_bytes(), xof_out, "compress_at boundary t=2^58-1 len={len}");

            for start in [((0x4u64) << 54) | (0x60u64 << 46), 0xFFFF_FFFAu64] {
                for count in [0usize, 1, 3, 8, 11, 16, 32, 67] {
                    for hasher in [&th, &th_core] {
                        let mut out32 = std::vec![[0u8; OUT_LEN]; count];
                        hasher.compress_counter_range(&input, start, &mut out32);
                        for i in 0..count {
                            let c = start.wrapping_add(i as u64);
                            let want = ref_compress_at(&key_words, crate::KEYED_HASH, &input, c);
                            assert_eq!(out32[i], want, "counter_range len={len} count={count} i={i}");
                        }
                    }
                }
            }
        }

        // Test compress_chains_16_trunc16 across steps in {0, 1, 3, 7}, counts incl. 17/19/31/33/38/67,
        // and counters wrapping u32::MAX!
        for count in [0usize, 1, 2, 3, 4, 8, 11, 16, 17, 19, 20, 31, 32, 33, 38, 64, 67] {
            let mut init = std::vec![[0u8; 16]; count];
            let mut bases = std::vec![0u64; count];
            for i in 0..count {
                for j in 0..16 {
                    init[i][j] = (i.wrapping_mul(19).wrapping_add(j.wrapping_mul(7))) as u8;
                }
                bases[i] = if i % 5 == 0 { 0x0001_0000_FFFF_FFFEu64.wrapping_add((i % 3) as u64) } else { ((0x9u64) << 54) | ((i as u64) << 2) };
            }
            for steps in [0u32, 1, 3, 7] {
                for hasher in [&th, &th_core] {
                    let mut got = std::vec![[0u8; 16]; count];
                    hasher.compress_chains_16_trunc16(&init, &bases, steps, &mut got);
                    for i in 0..count {
                        let mut st = init[i];
                        let mut c = bases[i];
                        for _ in 0..steps {
                            let full = ref_compress_at(&key_words, crate::KEYED_HASH, &st, c);
                            st.copy_from_slice(&full[..16]);
                            c = c.wrapping_add(1);
                        }
                        assert_eq!(got[i], st, "chains_16 count={count} steps={steps} i={i}");
                    }
                }
            }
        }
    }

    #[test]
    fn compress_chains_16_strided_matches_reference_across_strides_steps_and_wrap() {
        crate::initialize();
        let key = [0x7Eu8; 32];
        let mut key_words = [0u32; 8];
        for (w, ch) in key_words.iter_mut().zip(key.chunks_exact(4)) {
            *w = u32::from_le_bytes(ch.try_into().unwrap());
        }
        let th = crate::throughput::TreeHasher::new(Mode::Keyed(&key));
        let th_core = crate::throughput::TreeHasher::new(Mode::Keyed(&key)).on_this_core();
        for start in [((0x9u64) << 54) | (0x60u64 << 46), 0x0001_0000_FFFF_FFCCu64, 0x0001_0000_FFFF_FFFEu64] {
            for stride in [0u32, 1, 4, 7] {
                for steps in [0u32, 1, 3] {
                    for count in [0usize, 1, 2, 3, 7, 8, 9, 11, 16, 17, 18, 19, 22, 31, 32, 33, 38, 48, 64, 67, 68, 70, 105] {
                        let mut init = std::vec![[0u8; 16]; count];
                        for i in 0..count {
                            for j in 0..16 {
                                init[i][j] = (i.wrapping_mul(43).wrapping_add(j.wrapping_mul(11)) ^ 0x3C) as u8;
                            }
                        }
                        for hasher in [&th, &th_core] {
                            let mut got = std::vec![[0u8; 16]; count];
                            hasher.compress_chains_16_strided_trunc16(&init, start, stride, steps, &mut got);
                            for i in 0..count {
                                let mut st = init[i];
                                let mut c = start.wrapping_add((i as u64).wrapping_mul(u64::from(stride)));
                                for _ in 0..steps {
                                    let full = ref_compress_at(&key_words, crate::KEYED_HASH, &st, c);
                                    st.copy_from_slice(&full[..16]);
                                    c = c.wrapping_add(1);
                                }
                                assert_eq!(got[i], st, "strided start={start:#x} stride={stride} steps={steps} count={count} i={i}");
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn compress_many_32_sequential_matches_reference_across_counts_and_wrap() {
        crate::initialize();
        let key = [0x91u8; 32];
        let mut key_words = [0u32; 8];
        for (w, ch) in key_words.iter_mut().zip(key.chunks_exact(4)) {
            *w = u32::from_le_bytes(ch.try_into().unwrap());
        }
        let th = crate::throughput::TreeHasher::new(Mode::Keyed(&key));
        let th_core = crate::throughput::TreeHasher::new(Mode::Keyed(&key)).on_this_core();
        for start in [((0x6u64) << 54) | (0x60u64 << 46), 0x0001_0000_FFFF_FFFAu64] {
            for count in [0usize, 1, 2, 3, 7, 8, 9, 11, 16, 17, 20, 22, 31, 32, 33, 40, 48, 64, 67] {
                let mut inputs = std::vec![[0u8; 32]; count];
                for i in 0..count {
                    for j in 0..32 {
                        inputs[i][j] = (i.wrapping_mul(53).wrapping_add(j.wrapping_mul(13)) ^ 0x5A) as u8;
                    }
                }
                for hasher in [&th, &th_core] {
                    let mut out16 = std::vec![[0u8; 16]; count];
                    hasher.compress_many_32_sequential_trunc16(&inputs, start, &mut out16);
                    for i in 0..count {
                        let want = ref_compress_at(&key_words, crate::KEYED_HASH, &inputs[i], start.wrapping_add(i as u64));
                        assert_eq!(out16[i], want[..16], "seq32_t16 start={start:#x} count={count} i={i}");
                    }
                }
            }
        }
    }

    // The ordinary XOF kernels give identical bytes, but dropping this dispatch
    // slowed 64 KiB fills by 20% on Zen 3 and 62% on Zen 5.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn empty_message_reader_uses_zero_block_kernel() {
        crate::initialize();
        let expected = match Platform::detect() {
            Platform::AVX512 => ffi_x86::blake3_servil_avx512_xof0_x32 as *const () as usize,
            Platform::AVX2 => ffi_x86::blake3_servil_avx2_xof0 as *const () as usize,
            _ => return,
        };
        let mut reader = crate::Hasher::new(Mode::Plain, None).finalize_xof();
        crate::RAN_ENTRIES.with(|r| r.borrow_mut().clear());
        reader.fill(&mut [0u8; 4096]);
        assert!(crate::RAN_ENTRIES.with(|r| r.borrow().contains(&expected)), "empty-input XOF specialization bypassed");
    }

    #[test]
    fn xof_many_zero_matches_official_blake3_across_lengths_and_wraps() {
        crate::initialize();
        let key = [0x63u8; 32];
        let mut key_words = [0u32; 8];
        for (w, ch) in key_words.iter_mut().zip(key.chunks_exact(4)) {
            *w = u32::from_le_bytes(ch.try_into().unwrap());
        }
        let mut platforms = std::vec![Platform::detect()];
        #[cfg(target_arch = "x86_64")]
        if let Some(p) = Platform::avx2() {
            platforms.push(p);
        }
        #[cfg(target_arch = "aarch64")]
        platforms.push(Platform::NEON);

        // 1. Public OutputReader XOF API with 0-byte input at normal, BLINCS-0x63, and u32-wrap positions.
        let starts: [u64; 3] = [0, ((0x8u64) << 54) | ((0x63u64) << 46), 0x0000_0001_FFFF_FFFBu64];
        for start in starts {
            for blocks in [0usize, 1, 7, 8, 9, 11, 15, 16, 17, 22, 31, 32, 33, 47, 48, 64, 67, 99] {
                let nbytes = blocks * crate::BLOCK_LEN;
                let mut got = std::vec![0u8; nbytes];
                let mut rdr = crate::Hasher::new(Mode::Keyed(&key), None).finalize_xof();
                rdr.set_position(start * 64);
                rdr.fill(&mut got);

                let mut want = std::vec![0u8; nbytes];
                let mut ref_rdr = blake3::Hasher::new_keyed(&key).finalize_xof();
                ref_rdr.set_position(start * 64);
                ref_rdr.fill(&mut want);
                assert_eq!(got, want, "OutputReader 0B XOF mismatch start={start:#x} blocks={blocks}");
            }
        }

        // 2. Direct Platform::xof_many across platforms including u32::MAX wrap, u64::MAX wrap,
        //    and non-zero block with block_len == 0 (must not take the zero-block fast path).
        let flags = crate::KEYED_HASH | CHUNK_START | CHUNK_END | ROOT;
        let zero_blk = [0u8; crate::BLOCK_LEN];
        let nonzero_blk = [0xA5u8; crate::BLOCK_LEN];
        for platform in platforms {
            for start in [0u64, 0xFFFF_FFFCu64, (1u64 << 58) - 5, u64::MAX - 5] {
                for blocks in [0usize, 1, 7, 8, 11, 16, 17, 32, 35, 64, 71] {
                    let nbytes = blocks * crate::BLOCK_LEN;
                    let mut got = std::vec![0u8; nbytes];
                    platform.xof_many(&key_words, &zero_blk, 0, start, flags, &mut got);
                    for b in 0..blocks {
                        let want = platform.compress_xof(&key_words, &zero_blk, 0, start.wrapping_add(b as u64), flags);
                        assert_eq!(&got[b * 64..(b + 1) * 64], &want, "xof_many 0B mismatch start={start:#x} blocks={blocks} b={b}");
                    }

                    let mut got_nz = std::vec![0u8; nbytes];
                    platform.xof_many(&key_words, &nonzero_blk, 0, start, flags, &mut got_nz);
                    for b in 0..blocks {
                        let want = platform.compress_xof(&key_words, &nonzero_blk, 0, start.wrapping_add(b as u64), flags);
                        assert_eq!(&got_nz[b * 64..(b + 1) * 64], &want, "xof_many nonzero-block mismatch start={start:#x} blocks={blocks} b={b}");
                    }

                    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
                    {
                        let mut got_direct = std::vec![0u8; nbytes];
                        let done_direct = xof_many_zero_on(&key_words, start, flags, &mut got_direct, platform);
                        assert_eq!(&got_direct[..done_direct], &got[..done_direct], "xof_many_zero_on direct mismatch start={start:#x} blocks={blocks}");
                    }
                }
            }
        }
    }

    #[test]
    fn compress_range0_and_seq32_p9_match_reference_across_platforms_and_wraps() {
        crate::initialize();
        let key = [0x5Du8; 32];
        let mut key_words = [0u32; 8];
        for (w, ch) in key_words.iter_mut().zip(key.chunks_exact(4)) {
            *w = u32::from_le_bytes(ch.try_into().unwrap());
        }
        let mut platforms = std::vec![Platform::detect()];
        #[cfg(target_arch = "x86_64")]
        if let Some(p) = Platform::avx2() {
            platforms.push(p);
        }
        #[cfg(target_arch = "aarch64")]
        platforms.push(Platform::NEON);

        let starts: [u64; 3] = [0, ((0x4u64) << 54) | (123u64 << 14), 0x0000_0001_FFFF_FFFBu64];
        for platform in &platforms {
            for start in starts {
                for count in [0usize, 1, 7, 8, 9, 10, 11, 15, 16, 17, 18, 19, 22, 31, 32, 33, 47, 48, 64, 67, 99] {
                    let mut out32 = std::vec![[0u8; 32]; count];
                    compress_counter_range_on::<32>(&[], start, &key_words, crate::KEYED_HASH, &mut out32, *platform);
                    let mut out16 = std::vec![[0u8; 16]; count];
                    compress_counter_range_on::<16>(&[], start, &key_words, crate::KEYED_HASH, &mut out16, *platform);
                    for i in 0..count {
                        let want = ref_compress_at(&key_words, crate::KEYED_HASH, &[], start.wrapping_add(i as u64));
                        assert_eq!(out32[i], want, "range0_32 platform={platform:?} start={start:#x} count={count} i={i}");
                        assert_eq!(out16[i], want[..16], "range0_16 platform={platform:?} start={start:#x} count={count} i={i}");
                    }
                }
            }
        }

        // Verify `compress_many_32_sequential_on` on every platform (exercises avx2_tweak_seq32_p9
        // for 9-lane multiples on Platform::AVX2 plus wrap boundary).
        for platform in &platforms {
            for start in [((0x6u64) << 54) | (7u64 << 19), 0x0000_0002_FFFF_FFF9u64] {
                for count in [0usize, 1, 8, 9, 10, 16, 17, 18, 19, 27, 32, 36, 45] {
                    let mut inputs = std::vec![[0u8; 32]; count];
                    for i in 0..count {
                        for j in 0..32 {
                            inputs[i][j] = (i.wrapping_mul(37).wrapping_add(j.wrapping_mul(17)) ^ 0xA3) as u8;
                        }
                    }
                    let mut out32 = std::vec![[0u8; 32]; count];
                    compress_many_32_seq_on::<32>(&inputs, start, &key_words, crate::KEYED_HASH, &mut out32, *platform);
                    let mut out16 = std::vec![[0u8; 16]; count];
                    compress_many_32_seq_on::<16>(&inputs, start, &key_words, crate::KEYED_HASH, &mut out16, *platform);
                    for i in 0..count {
                        let want = ref_compress_at(&key_words, crate::KEYED_HASH, &inputs[i], start.wrapping_add(i as u64));
                        assert_eq!(out32[i], want, "seq32_32 platform={platform:?} start={start:#x} count={count} i={i}");
                        assert_eq!(out16[i], want[..16], "seq32_16 platform={platform:?} start={start:#x} count={count} i={i}");
                    }
                }
            }
        }

        // Public TreeHasher::compress_counter_range(&[], ...) API + causal SIMD dispatch witness:
        // on x86-64 (AVX2/AVX-512) and AArch64 (NEON/SME2), 64-lane empty-input range must stay
        // on SIMD `range0` kernels (at most 1 trailing scalar fallback vs 64 on pre-range0 code).
        let th = crate::throughput::TreeHasher::new(Mode::Keyed(&key));
        let mut pub32 = std::vec![[0u8; 32]; 64];
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        let scalar_before = crate::COUNTED.with(|c| c[crate::Counted::CompressInPlace as usize].get());
        th.compress_counter_range(&[], (0x8u64) << 54, &mut pub32);
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        {
            let scalar_after = crate::COUNTED.with(|c| c[crate::Counted::CompressInPlace as usize].get());
            let det = Platform::detect();
            #[cfg(target_arch = "x86_64")]
            let has_simd_range0 = matches!(det, Platform::AVX512 { .. } | Platform::AVX2 { .. });
            #[cfg(target_arch = "aarch64")]
            let has_simd_range0 = matches!(det, Platform::SME2 { .. } | Platform::NEON { .. });
            if has_simd_range0 {
                assert_eq!(
                    scalar_after - scalar_before,
                    0,
                    "64-lane range0 fell back to {} scalar CompressInPlace calls on {det:?} (expected 0)",
                    scalar_after - scalar_before
                );
            }
            #[cfg(target_arch = "x86_64")]
            if let Some(avx2) = Platform::avx2() {
                // Verify residue-optimal AVX2 p9+p8 packing never strands scalar tails on 16/24/32/64.
                for count in [16usize, 24, 32, 64] {
                    let mut out = std::vec![[0u8; 32]; count];
                    let before = crate::COUNTED.with(|c| c[crate::Counted::CompressInPlace as usize].get());
                    compress_counter_range_on::<32>(&[], (0x4u64) << 54, &key_words, crate::KEYED_HASH, &mut out, avx2);
                    let after = crate::COUNTED.with(|c| c[crate::Counted::CompressInPlace as usize].get());
                    assert_eq!(after - before, 0, "AVX2 range0 count={count} fell back to {} scalar calls", after - before);
                }
            }
        }
        for (i, got) in pub32.iter().enumerate() {
            let want = ref_compress_at(&key_words, crate::KEYED_HASH, &[], ((0x8u64) << 54) + i as u64);
            assert_eq!(*got, want, "TreeHasher range0 i={i}");
        }
    }

    #[test]
    fn merkle_path_and_paths_match_reference_across_platforms_and_wrap() {
        crate::initialize();
        let key = [0x5Du8; 32];
        let mut key_words = [0u32; 8];
        for (w, ch) in key_words.iter_mut().zip(key.chunks_exact(4)) {
            *w = u32::from_le_bytes(ch.try_into().unwrap());
        }
        let ref_path = |leaf: &[u8; 16], auth: &[[u8; 16]], idx_in: u32, base_ctr: u64, level_stride: u64| -> [u8; 16] {
            let mut cur = *leaf;
            let mut idx = idx_in;
            let mut lbase = base_ctr;
            let mut pair = [0u8; 32];
            for sib in auth {
                if (idx & 1) == 0 {
                    pair[..16].copy_from_slice(&cur);
                    pair[16..].copy_from_slice(sib);
                } else {
                    pair[..16].copy_from_slice(sib);
                    pair[16..].copy_from_slice(&cur);
                }
                idx >>= 1;
                let ctr = lbase.wrapping_add(u64::from(idx));
                lbase = lbase.wrapping_add(level_stride);
                let full = ref_compress_at(&key_words, crate::KEYED_HASH, &pair, ctr);
                cur.copy_from_slice(&full[..16]);
            }
            cur
        };

        let mut platforms = std::vec![Platform::detect()];
        #[cfg(target_arch = "x86_64")]
        {
            if let Some(p) = Platform::avx2() {
                platforms.push(p);
            }
            if let Some(p) = Platform::sse41() {
                platforms.push(p);
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            platforms.push(Platform::NEON);
        }

        // 1. Single-path compress_merkle_path_on across all platforms, heights 0..14, and u32 wrap.
        for platform in &platforms {
            for height in [0usize, 1, 2, 8, 14] {
                let leaf = [0x33u8; 16];
                let mut auth = std::vec![[0u8; 16]; height];
                for (h, slot) in auth.iter_mut().enumerate() {
                    for (j, b) in slot.iter_mut().enumerate() {
                        *b = (h.wrapping_mul(41).wrapping_add(j.wrapping_mul(19)) ^ 0x7E) as u8;
                    }
                }
                for (base_ctr, stride) in [(((0xBu64) << 54) | (1u64 << 14), 1u64 << 14), (0x0000_0001_FFFF_FFE0u64, 16u64)] {
                    for idx in [0u32, 1, 5, 0x2AAA, 0x3FFF] {
                        let got = compress_merkle_path_on(&leaf, &auth, idx, base_ctr, stride, &key_words, crate::KEYED_HASH, *platform);
                        let want = ref_path(&leaf, &auth, idx, base_ctr, stride);
                        assert_eq!(got, want, "merkle_path platform={platform:?} h={height} idx={idx} base={base_ctr:#x}");
                    }
                }
            }
        }

        // 2. Batched compress_merkle_paths_on across counts, heights, strides, with/without leaf hash, and u32 wrap.
        for platform in &platforms {
            for count in [0usize, 1, 4, 7, 8, 9, 15, 16, 17, 24, 32] {
                for height in [0usize, 1, 2, 11] {
                    let record_stride = height + 2;
                    let mut records = std::vec![[0u8; 16]; count * record_stride];
                    for (s, slot) in records.iter_mut().enumerate() {
                        for (j, b) in slot.iter_mut().enumerate() {
                            *b = (s.wrapping_mul(29).wrapping_add(j.wrapping_mul(13)) ^ 0xC3) as u8;
                        }
                    }
                    let indices: std::vec::Vec<u32> = (0..count).map(|i| ((i as u32).wrapping_mul(137).wrapping_add(5)) & 0x7FF).collect();
                    let leaf_ctrs: std::vec::Vec<u64> = (0..count).map(|i| ((0x5u64) << 54) | ((i as u64) << 11) | u64::from(indices[i])).collect();
                    for wrap in [false, true] {
                        let level_stride = 1u64 << 11;
                        let node_bases: std::vec::Vec<u64> = (0..count)
                            .map(|i| {
                                if wrap && i == count.saturating_sub(1) {
                                    0x0000_0003_FFFF_F000u64
                                } else {
                                    ((0x6u64) << 54) | ((i as u64) << 15) | (1u64 << 11)
                                }
                            })
                            .collect();
                        for with_leaf in [false, true] {
                            let lc = if with_leaf { Some(leaf_ctrs.as_slice()) } else { None };
                            let mut out = std::vec![[0u8; 16]; count];
                            compress_merkle_paths_on(
                                &records,
                                record_stride,
                                height,
                                &indices,
                                lc,
                                &node_bases,
                                level_stride,
                                &key_words,
                                crate::KEYED_HASH,
                                &mut out,
                                *platform,
                            );
                            for i in 0..count {
                                let base = i * record_stride;
                                let leaf = if with_leaf {
                                    let f = ref_compress_at(&key_words, crate::KEYED_HASH, &records[base], leaf_ctrs[i]);
                                    f[..16].try_into().unwrap()
                                } else {
                                    records[base]
                                };
                                let want = ref_path(&leaf, &records[base + 1..base + 1 + height], indices[i], node_bases[i], level_stride);
                                assert_eq!(out[i], want, "merkle_paths platform={platform:?} n={count} h={height} leaf={with_leaf} wrap={wrap} i={i}");
                            }
                        }
                    }
                }
            }
        }

        // 3. Public TreeHasher APIs + causal witness (zero CompressInPlace on 16-lane FORS & 14-level HT on SIMD hosts).
        let th = crate::throughput::TreeHasher::new(Mode::Keyed(&key)).on_this_core();
        let leaf = [0xABu8; 16];
        let auth = [[0xCDu8; 16]; 14];
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        let before_p = crate::COUNTED.with(|c| c[crate::Counted::CompressInPlace as usize].get());
        let root = th.compress_merkle_path_trunc16(&leaf, &auth, 0x1234, ((0xBu64) << 54) | (1u64 << 14), 1u64 << 14);
        assert_eq!(root, ref_path(&leaf, &auth, 0x1234, ((0xBu64) << 54) | (1u64 << 14), 1u64 << 14));
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        {
            let after_p = crate::COUNTED.with(|c| c[crate::Counted::CompressInPlace as usize].get());
            assert_eq!(after_p - before_p, 0, "fused merkle_path fell back to CompressInPlace");
        }

        let records = [[0x42u8; 16]; 16 * 12];
        let indices = [0u32, 1, 2, 3, 7, 15, 31, 63, 127, 255, 511, 1023, 1365, 682, 2047, 1024];
        let leaf_ctrs: [u64; 16] = core::array::from_fn(|i| ((0x5u64) << 54) | ((i as u64) << 11) | u64::from(indices[i]));
        let node_bases: [u64; 16] = core::array::from_fn(|i| ((0x6u64) << 54) | ((i as u64) << 15) | (1u64 << 11));
        let mut out16 = [[0u8; 16]; 16];
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        let before_b = crate::COUNTED.with(|c| c[crate::Counted::CompressInPlace as usize].get());
        th.compress_merkle_paths_trunc16(&records, 12, 11, &indices, Some(&leaf_ctrs), &node_bases, 1u64 << 11, &mut out16);
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        {
            let after_b = crate::COUNTED.with(|c| c[crate::Counted::CompressInPlace as usize].get());
            let det = Platform::detect();
            #[cfg(target_arch = "x86_64")]
            let has_batch_merkle = matches!(det, Platform::AVX512 | Platform::AVX2);
            #[cfg(target_arch = "aarch64")]
            let has_batch_merkle = matches!(det, Platform::SME2 | Platform::NEON);
            if has_batch_merkle {
                assert_eq!(after_b - before_b, 0, "16-lane FORS merkle_paths fell back to CompressInPlace on {det:?}");
            }
        }
        for i in 0..16 {
            let f = ref_compress_at(&key_words, crate::KEYED_HASH, &records[i * 12], leaf_ctrs[i]);
            let want = ref_path(f[..16].try_into().unwrap(), &records[i * 12 + 1..i * 12 + 12], indices[i], node_bases[i], 1u64 << 11);
            assert_eq!(out16[i], want, "TreeHasher FORS 16x11 i={i}");
        }

        // 4. Exercise >= 76-lane batches (triggers Apple SME2 sep-hybrid h18/h19 & AVX2 p9+p8 Frobenius).
        for count in [72usize, 76, 95, 113, 144] {
            let mut r0_out = std::vec![[0u8; 32]; count];
            let th_bulk = crate::throughput::TreeHasher::new(Mode::Keyed(&key));
            th_bulk.compress_counter_range(&[], (0x8u64) << 54, &mut r0_out);
            for (i, got) in r0_out.iter().enumerate() {
                assert_eq!(*got, ref_compress_at(&key_words, crate::KEYED_HASH, &[], ((0x8u64) << 54) + i as u64));
            }
            let in16: std::vec::Vec<[u8; 16]> = (0..count).map(|i| [(i as u8).wrapping_mul(17); 16]).collect();
            let mut ch_out = std::vec![[0u8; 16]; count];
            th_bulk.compress_chains_16_strided_trunc16(&in16, (0x9u64) << 54, 4, 4, &mut ch_out);
            for i in 0..count {
                let mut st = in16[i];
                for s in 0..4u64 {
                    let f = ref_compress_at(&key_words, crate::KEYED_HASH, &st, ((0x9u64) << 54) + (i as u64) * 4 + s);
                    st.copy_from_slice(&f[..16]);
                }
                assert_eq!(ch_out[i], st, "strided h18 count={count} i={i}");
            }
            let in32: std::vec::Vec<[u8; 32]> = (0..count).map(|i| [(i as u8).wrapping_mul(23); 32]).collect();
            let mut s32_out = std::vec![[0u8; 16]; count];
            th_bulk.compress_many_32_sequential_trunc16(&in32, (0x6u64) << 54, &mut s32_out);
            for i in 0..count {
                let f = ref_compress_at(&key_words, crate::KEYED_HASH, &in32[i], ((0x6u64) << 54) + i as u64);
                assert_eq!(s32_out[i], f[..16], "seq32 h19 count={count} i={i}");
            }
            let in64: std::vec::Vec<[u8; 64]> = (0..count).map(|i| [(i as u8).wrapping_mul(31); 64]).collect();
            let ctrs64: std::vec::Vec<u64> = (0..count).map(|i| ((0xAu64) << 54) | ((i as u64) * 3)).collect();
            let mut q64_out = std::vec![[0u8; 16]; count];
            th_bulk.compress_many_at_trunc16(&in64, &ctrs64, &mut q64_out);
            for i in 0..count {
                let f = ref_compress_at(&key_words, crate::KEYED_HASH, &in64[i], ctrs64[i]);
                assert_eq!(q64_out[i], f[..16], "packed_tweak64 h19 count={count} i={i}");
            }
        }
        let th_bulk = crate::throughput::TreeHasher::new(Mode::Keyed(&key));
        let mut out16_bulk = [[0u8; 16]; 16];
        th_bulk.compress_merkle_paths_trunc16(&records, 12, 11, &indices, Some(&leaf_ctrs), &node_bases, 1u64 << 11, &mut out16_bulk);
        assert_eq!(out16_bulk, out16, "bulk SME2 FORS 16x11 mismatch vs on_this_core");
    }

    #[test]
    fn merkle_paths_single_lane_ignores_unused_stride_bytes() {
        crate::initialize();
        let th = crate::throughput::TreeHasher::new(Mode::Plain);
        let leaf = [42u8; 16];
        let mut out = [[0u8; 16]];
        // Single lane (n == 1, height == 0) satisfies the documented contract even with
        // record_stride == usize::MAX; byte stride is only used by >= 8-lane SIMD batches.
        th.compress_merkle_paths_trunc16(&[leaf], usize::MAX, 0, &[0], None, &[0], 0, &mut out);
        assert_eq!(out, [leaf]);

        let mut out_hashed = [[0u8; 16]];
        th.compress_merkle_paths_trunc16(&[leaf], usize::MAX, 0, &[0], Some(&[7]), &[0], 0, &mut out_hashed);
        assert_eq!(out_hashed[0], th.compress_at(&leaf, 7).as_bytes()[..16]);
    }
}
