//! A whole chunk and a partial one, side by side (x86-64, AVX2 or AVX-512).
//!
//! An input of 1089 to 2047 bytes is one whole chunk and a partial
//! chunk of 2 to 16 blocks. One chunk is one dependency chain, about 200
//! cycles a block, and the two chains are independent; the AVX2 and AVX-512
//! kernels hash two inputs side by side, in one register's two halves, for
//! about the price of one. So the first blocks of both chunks go to that
//! path together (all but the partial chunk's last, which alone carries
//! CHUNK_END), and each chunk then finishes alone. At 1536 bytes the chain
//! falls from 25 blocks to 18 (llvm-mca: a paired block costs 0.92-1.09
//! times a single one on Skylake to Zen 4). SSE4.1 hashes two inputs one
//! after the other, and the NEON and SME2 platforms have their own kernels
//! for a partial chunk (`k2` + `c1` / `q2..q9`), so [`takes`] admits AVX2 and AVX-512 alone.

use crate::platform::{Platform, words_from_le_bytes_32};
use crate::{BLOCK_LEN, CHUNK_END, CHUNK_LEN, CHUNK_START, CVWords, OUT_LEN};

/// Whether [`parent`] hashes an input of `len` bytes on `platform`: a whole
/// chunk and a partial one of two blocks or more, on AVX2 or AVX-512 (whose
/// assembly is in this build).
#[inline]
pub(crate) fn takes(platform: Platform, len: usize) -> bool {
    takes_platform(platform) && (CHUNK_LEN + BLOCK_LEN + 1..2 * CHUNK_LEN).contains(&len)
}

/// Whether the paired-chunk optimization (`parent` and wide `hash_many`
/// prefix batching) runs on `platform`: AVX2 or AVX-512, whose assembly is in
/// this build. (`hash_many_blocks` itself also dispatches `Platform::SSE41`
/// assembly directly on x86-64.)
#[inline]
pub(crate) fn takes_platform(platform: Platform) -> bool {
    matches!(platform, Platform::AVX2 | Platform::AVX512)
}

/// The chaining values of `input`'s two chunks, at `chunk_counter` and the
/// one after, as `compress_chunks_parallel` returns them. `takes(platform, input.len())` must hold.
pub(crate) fn parent(input: &[u8], key: &CVWords, chunk_counter: u64, flags: u8, platform: Platform) -> [u8; BLOCK_LEN] {
    assert!(takes(platform, input.len()), "a whole chunk and a partial one of two blocks or more, on AVX2 or AVX-512");
    let (whole, partial) = input.split_at(CHUNK_LEN);
    let paired = partial.len().div_ceil(BLOCK_LEN) - 1;
    let mut out = [0u8; BLOCK_LEN];
    // The first `paired` blocks of both chunks, side by side.
    let mut halfway = [0u8; 2 * OUT_LEN];
    // Sound: each pointer reaches `paired` whole blocks, `halfway` holds 2 CVs, and `takes` verified AVX2/AVX-512.
    unsafe {
        hash_many_blocks(platform, &[whole.as_ptr(), partial.as_ptr()], paired, key, chunk_counter, true, flags, CHUNK_START, 0, &mut halfway);
    }
    // The whole chunk's other blocks, from its chaining value so far.
    let cv = words_from_le_bytes_32(halfway[..OUT_LEN].try_into().unwrap());
    let rest = whole[paired * BLOCK_LEN..].as_ptr();
    // Sound: `rest` reaches `16 - paired` whole blocks inside `whole`, `out[..OUT_LEN]` holds 1 CV, and `takes` verified AVX2/AVX-512.
    unsafe {
        hash_many_blocks(platform, &[rest], CHUNK_LEN / BLOCK_LEN - paired, &cv, chunk_counter, false, flags, 0, CHUNK_END, &mut out[..OUT_LEN]);
    }
    // The partial chunk's last block, zero-padded with 16-byte stores to avoid
    // store-to-load forwarding stalls on x86-64 (as in `chunk_root::pad_block`).
    let mut cv = words_from_le_bytes_32(halfway[OUT_LEN..].try_into().unwrap());
    let last = &partial[paired * BLOCK_LEN..];
    #[repr(align(64))]
    struct Padded([core::mem::MaybeUninit<u8>; BLOCK_LEN]);
    let mut padded = Padded([core::mem::MaybeUninit::uninit(); BLOCK_LEN]);
    crate::chunk_root::pad_block(&mut padded.0, last);
    // Sound: `pad_block` initialized all 64 bytes of `padded.0`.
    let block: &[u8; BLOCK_LEN] = unsafe { &*(padded.0.as_ptr().cast::<[u8; BLOCK_LEN]>()) };
    platform.compress_in_place(&mut cv, block, u8::try_from(last.len()).expect("last block <= 64"), chunk_counter + 1, flags | CHUNK_END);
    out[OUT_LEN..].copy_from_slice(&crate::hasher::le_bytes(&cv));
    out
}

/// The platform's x86-64 assembly `hash_many` (AVX-512, AVX2, and SSE4.1) with
/// the block count at run time.
///
/// # Safety
///
/// Each pointer in `inputs` must be valid for reads of `blocks * BLOCK_LEN`
/// initialized bytes for the duration of this call, must not overlap `out`,
/// and the CPU must support `platform`.
#[allow(clippy::too_many_arguments)]
// Out of line: inlined into Platform::hash_many once its portable arm went,
// batches of one to three 64 B messages after other work ran 5-12% slower on
// the i7, and level with it out of line (24 pairs each; data
// 2026-10-27/no-portable-i7). Warm, both forms run the same instructions.
#[inline(never)]
pub(crate) unsafe fn hash_many_blocks(
    platform: Platform,
    inputs: &[*const u8],
    blocks: usize,
    key: &CVWords,
    counter: u64,
    increment: bool,
    flags: u8,
    flags_start: u8,
    flags_end: u8,
    out: &mut [u8],
) {
    assert!(inputs.len() <= out.len() / OUT_LEN && (1..=CHUNK_LEN / BLOCK_LEN).contains(&blocks));
    // Incrementing counters only where the assembly is proved for them (#45).
    let width = match platform {
        Platform::AVX512 => 16,
        _ => 8,
    };
    assert!(
        !increment || !takes_platform(platform) || crate::proved_increment(blocks, inputs.len(), width),
        "incrementing counters at {blocks} blocks and {} inputs: outside the proofs",
        inputs.len()
    );
    #[cfg(test)]
    let _ = BLOCKS_CALLS.try_with(|c| c.borrow_mut().push((blocks, inputs.len())));
    let (n, input, key_ptr, out_ptr) = (inputs.len(), inputs.as_ptr(), key.as_ptr(), out.as_mut_ptr());
    type HashManyFn = unsafe extern "sysv64" fn(*const *const u8, usize, usize, *const u32, u64, bool, u8, u8, u8, *mut u8);
    // Select the assembly entry point once so the test kernel-identity
    // record and the actual FFI call cannot diverge (#570).
    let entry: HashManyFn = match platform {
        Platform::AVX512 => crate::avx512::ffi::blake3_servil_hash_many_avx512,
        Platform::AVX2 => crate::avx2::ffi::blake3_servil_hash_many_avx2,
        Platform::SSE41 => crate::sse41::ffi::blake3_servil_hash_many_sse41,
    };
    #[cfg(test)]
    crate::record_hash_many_call(blocks, n);
    crate::ran_kernel_width(entry as *const (), n);
    // Sound: `platform` proves ISA support for `entry`; `inputs` holds valid `blocks`-block pointers and `out` was asserted to hold `n * OUT_LEN` bytes.
    unsafe { entry(input, n, blocks, key_ptr, counter, increment, flags, flags_start, flags_end, out_ptr) }
}

#[cfg(test)]
std::thread_local! {
    /// `(blocks, inputs.len())` calls to `hash_many_blocks` on this thread, for dispatch tests.
    pub(crate) static BLOCKS_CALLS: core::cell::RefCell<std::vec::Vec<(usize, usize)>> = const { core::cell::RefCell::new(std::vec::Vec::new()) };
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn hash_many_blocks_checks_output_room_and_block_count() {
        crate::initialize();
        let platform = Platform::detect();
        let block = [0u8; BLOCK_LEN];
        let ptrs = [block.as_ptr(), block.as_ptr()];
        let mut short_out = [0u8; 2 * OUT_LEN - 1];
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
                hash_many_blocks(platform, &ptrs, 1, crate::IV, 0, false, 0, CHUNK_START, CHUNK_END, &mut short_out);
            }))
            .is_err(),
            "one-byte-short output must panic"
        );
        let mut ok_out = [0u8; 2 * OUT_LEN];
        for bad_blocks in [0usize, CHUNK_LEN / BLOCK_LEN + 1] {
            assert!(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
                    hash_many_blocks(platform, &ptrs, bad_blocks, crate::IV, 0, false, 0, CHUNK_START, CHUNK_END, &mut ok_out);
                }))
                .is_err(),
                "invalid block count {bad_blocks} must panic"
            );
        }
    }
}
