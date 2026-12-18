use crate::{BLOCK_LEN, CHUNK_LEN, CVWords, IncrementCounter, OUT_LEN};

// Note that there is no AVX2 implementation of compress_in_place or
// compress_xof.

// Unsafe because this may only be called on platforms supporting AVX2.
pub unsafe fn hash_many<const N: usize>(
    inputs: &[&[u8; N]],
    key: &CVWords,
    counter: u64,
    increment_counter: IncrementCounter,
    flags: u8,
    flags_start: u8,
    flags_end: u8,
    out: &mut [u8],
) {
    // The proofs cover 1 to 16 blocks (prove_x86.py, prove_x86_loop.py; #45).
    const { assert!(N > 0 && N <= CHUNK_LEN && N % BLOCK_LEN == 0, "hash_many inputs are 1 to 16 whole blocks") };
    assert!(
        !increment_counter.yes() || crate::proved_increment(N / BLOCK_LEN, inputs.len(), 8),
        "incrementing counters outside the proofs"
    );
    // Sound: caller verified AVX2 support; `inputs` holds valid `N`-byte pointers and `out` is checked below to hold `inputs.len() * OUT_LEN` bytes.
    unsafe {
        // Check `out` capacity before calling assembly without multiplying
        // `inputs.len()`.
        assert!(inputs.len() <= out.len() / OUT_LEN);
        crate::ran_kernel_width(ffi::blake3_servil_hash_many_avx2 as *const (), inputs.len());
        ffi::blake3_servil_hash_many_avx2(
            inputs.as_ptr() as *const *const u8,
            inputs.len(),
            N / BLOCK_LEN,
            key.as_ptr(),
            counter,
            increment_counter.yes(),
            flags,
            flags_start,
            flags_end,
            out.as_mut_ptr(),
        )
    }
}

/// Extend output blocks 8 at a time on AVX2 (`blake3_servil_xof_many_avx2`).
///
/// Full 8-block (`512 B`) groups write directly into `out`; 2..=7 block tails
/// run one 8-lane pass into a stack buffer and copy the requested prefix; a
/// single remaining block uses SSE4.1 `compress_xof`.
// Unsafe because this may only be called on platforms supporting AVX2.
pub unsafe fn xof_many(cv: &CVWords, block: &[u8; BLOCK_LEN], block_len: u8, mut counter: u64, flags: u8, mut out: &mut [u8]) {
    assert_eq!(0, out.len() % BLOCK_LEN, "whole blocks only");
    let len_flags = u64::from(block_len) | (u64::from(flags) << 8);
    let groups = out.len() / (8 * BLOCK_LEN);
    if groups > 0 {
        let done = groups * (8 * BLOCK_LEN);
        // Sound: caller verified AVX2 support; `cv` holds 8 u32s, `block` holds
        // 64 bytes, and `out[..done]` holds `groups * 512` writable bytes.
        // Proved equal to BLAKE3's Lean spec by `tools/verify/prove_packed_x86.py`.
        unsafe {
            ffi::blake3_servil_xof_many_avx2(cv.as_ptr(), block.as_ptr(), len_flags, counter, groups, out.as_mut_ptr());
        }
        counter = counter.wrapping_add((groups * 8) as u64);
        out = &mut out[done..];
    }
    let rem_blocks = out.len() / BLOCK_LEN;
    if rem_blocks >= 2 {
        let mut buf = [0u8; 8 * BLOCK_LEN];
        // Sound: caller verified AVX2 support; `buf` holds 512 writable bytes (1 group).
        unsafe {
            ffi::blake3_servil_xof_many_avx2(cv.as_ptr(), block.as_ptr(), len_flags, counter, 1, buf.as_mut_ptr());
        }
        out.copy_from_slice(&buf[..out.len()]);
    } else if rem_blocks == 1 {
        let dst: &mut [u8; BLOCK_LEN] = out.try_into().expect("exactly one block remains");
        // Sound: AVX2 implies SSE4.1.
        *dst = unsafe { crate::sse41::compress_xof(cv, block, block_len, counter, flags) };
    }
}

pub mod ffi {
    unsafe extern "sysv64" {
        pub fn blake3_servil_hash_many_avx2(
            inputs: *const *const u8,
            num_inputs: usize,
            blocks: usize,
            key: *const u32,
            counter: u64,
            increment_counter: bool,
            flags: u8,
            flags_start: u8,
            flags_end: u8,
            out: *mut u8,
        );
        pub fn blake3_servil_xof_many_avx2(cv: *const u32, block: *const u8, len_flags: u64, counter: u64, groups: usize, out: *mut u8);
    }
}
