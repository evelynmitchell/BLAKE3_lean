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
        // The Rust hash_many implementations do bounds checking on the `out`
        // array, but the assembly implementations don't. Even though this is
        // an unsafe function, assert the bounds without multiplying `inputs.len()`.
        assert!(inputs.len() <= out.len() / OUT_LEN);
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

pub mod ffi {
    unsafe extern "C" {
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
    }
}
