//! Kani harnesses (#46): no input within each harness's bound reaches an
//! assembly kernel outside its proof's contract. Each kernel is replaced
//! by a stub that asserts that contract, with the predicates its wrapper
//! checks (`proved_increment`, `proved_groups`): each clause is written
//! once. A stub writes nondeterministic outputs of the kernel's size, so
//! what follows the call is explored for every value it could return.
//! Run by `tools/verify/kani/check.py`.

use crate::platform::Platform;
use crate::{BLOCK_LEN, CHUNK_LEN, IV, IncrementCounter, OUT_LEN};

/// SSE4.1 `hash_many`'s contract (prove_x86.py, prove_x86_loop.py): 1 to
/// 16 blocks, incrementing counters in the proved shapes; then each
/// output written.
#[cfg(blake3_sse41_ffi)]
unsafe extern "C" fn hash_many_sse41(
    _inputs: *const *const u8,
    num_inputs: usize,
    blocks: usize,
    _key: *const u32,
    _counter: u64,
    increment_counter: bool,
    _flags: u8,
    _flags_start: u8,
    _flags_end: u8,
    out: *mut u8,
) {
    assert!((1..=CHUNK_LEN / BLOCK_LEN).contains(&blocks), "hash_many_sse41: 1 to 16 blocks");
    assert!(!increment_counter || crate::proved_increment(blocks, num_inputs, 4), "hash_many_sse41: incrementing outside the proofs");
    for i in 0..num_inputs {
        // Sound: the wrapper checked that `out` holds `num_inputs` outputs.
        unsafe { out.add(i * OUT_LEN).cast::<[u8; OUT_LEN]>().write_unaligned(kani::any()) };
    }
}

/// Platform::hash_many on SSE4.1, for up to five inputs of `N` bytes, any
/// counter, flags and increment its own precondition admits.
#[cfg(blake3_sse41_ffi)]
fn dispatch<const N: usize>() {
    let data = [[0u8; N]; 5];
    let n: usize = kani::any();
    kani::assume(n <= data.len());
    let inputs: [&[u8; N]; 5] = core::array::from_fn(|i| &data[i]);
    let increment = if kani::any() { IncrementCounter::Yes } else { IncrementCounter::No };
    // The dispatch's own precondition, which its callers' harnesses meet.
    kani::assume(!increment.yes() || N == CHUNK_LEN);
    let mut out = [0u8; 5 * OUT_LEN];
    Platform::SSE41.hash_many(&inputs[..n], IV, kani::any(), increment, kani::any(), kani::any(), kani::any(), &mut out[..n * OUT_LEN]);
}

#[cfg(blake3_sse41_ffi)]
#[kani::proof]
#[kani::unwind(7)]
#[kani::stub(crate::sse41::ffi::blake3_servil_hash_many_sse41, hash_many_sse41)]
fn dispatch_sse41_one_block() {
    dispatch::<BLOCK_LEN>();
}

#[cfg(blake3_sse41_ffi)]
#[kani::proof]
#[kani::unwind(7)]
#[kani::stub(crate::sse41::ffi::blake3_servil_hash_many_sse41, hash_many_sse41)]
fn dispatch_sse41_whole_chunks() {
    dispatch::<CHUNK_LEN>();
}
