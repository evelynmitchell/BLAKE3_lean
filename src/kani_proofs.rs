//! Kani harnesses (#46): no input within each harness's bound reaches an
//! assembly kernel outside its proof's contract. Each kernel is replaced
//! by a stub that asserts that contract, with the predicates its wrapper
//! checks (`proved_increment`, `proved_groups`), so each clause is written
//! once; reads the first and last byte of every region the kernel reads,
//! so Kani checks each pointer reaches as far as the kernel would; and
//! writes nondeterministic outputs over every byte it would write, so what
//! follows the call is explored for every value it could return. The CPU's
//! features are any Kani chooses, read once into the real cache
//! (`read_x86_features`). Run by
//! `tools/verify/kani/check.py`.

#![allow(clippy::too_many_arguments)]

use crate::platform::Platform;
use crate::{BLOCK_LEN, CHUNK_LEN, CHUNK_START, IV, IncrementCounter, OUT_LEN};

/// Kani checks that `p` reaches `len` bytes (one object holds them: its
/// first and last byte are in bounds).
unsafe fn reads(p: *const u8, len: usize) {
    if len > 0 {
        // Sound: a stub's read, which Kani checks is in bounds.
        let _ = unsafe { (p.read_volatile(), p.add(len - 1).read_volatile()) };
    }
}

/// Nondeterministic bytes over `len` bytes at `p`, a 32-byte output at a time.
unsafe fn writes(p: *mut u8, len: usize) {
    assert!(len % OUT_LEN == 0);
    for i in 0..len / OUT_LEN {
        // Sound: a stub's write, which Kani checks is in bounds.
        unsafe { p.add(i * OUT_LEN).cast::<[u8; OUT_LEN]>().write_unaligned(kani::any()) };
    }
}

/// The CPUs `features_of` can describe, least first: each holds every
/// feature of the one before it.
const CPUS: [u8; 5] = {
    use crate::platform::x86_bits::*;
    [READ, READ | SSE41, READ | SSE41 | AVX2, READ | SSE41 | AVX2 | AVX512, READ | SSE41 | AVX2 | AVX512 | WIDE]
};
/// AVX-512 without and with the wide kernels: the two CPUs `Platform::AVX512` runs on.
const NARROW: u8 = CPUS[3];
const WIDE: u8 = CPUS[4];

static CPU: core::sync::atomic::AtomicU8 = core::sync::atomic::AtomicU8::new(0);

/// The CPU a harness named (`on_cpu`), read once into the real cache
/// (`x86_features`) as CPUID is, so each path sees one CPU.
fn read_x86_features() -> u8 {
    let features = CPU.load(core::sync::atomic::Ordering::Relaxed);
    assert!(features != 0, "each harness names its CPU");
    features
}

/// Runs the harness on `cpu`, or on any CPU `platform` runs on (its
/// constructors check its features: `Platform::avx2`, `detect`). A
/// concrete CPU keeps the lengths it decides concrete: AVX-512's lane
/// widths are 3 or 4 by the wide bit, and a symbolic count unwinds every
/// loop over them to the bound.
fn on_cpu(platform: Platform, cpu: Option<u8>) {
    let least = match platform {
        Platform::SSE41 => CPUS[1],
        Platform::AVX2 => CPUS[2],
        _ => CPUS[3],
    };
    let features = cpu.unwrap_or_else(|| {
        let i: usize = kani::any();
        kani::assume(i < CPUS.len());
        CPUS[i]
    });
    kani::assume(features & least == least);
    CPU.store(features, core::sync::atomic::Ordering::Relaxed);
}

/// One compression (prove_x86.py `compress`): any length, counter and flags.
unsafe extern "C" fn compress_in_place(cv: *mut u32, block: *const u8, _block_len: u8, _counter: u64, _flags: u8) {
    unsafe {
        reads(block, BLOCK_LEN);
        cv.cast::<[u32; 8]>().write_unaligned(kani::any());
    }
}

/// One compression's 64-byte output (prove_x86.py `xof`).
unsafe extern "C" fn compress_xof(cv: *const u32, block: *const u8, _block_len: u8, _counter: u64, _flags: u8, out: *mut u8) {
    unsafe {
        reads(cv.cast(), 32);
        reads(block, BLOCK_LEN);
        writes(out, 2 * OUT_LEN);
    }
}

/// `hash_many` (prove_x86.py, prove_x86_loop.py) on a kernel `width` lanes
/// wide: 1 to 16 blocks, incrementing counters in the proved shapes, each
/// input `blocks` blocks long.
unsafe fn hash_many(width: usize, inputs: *const *const u8, n: usize, blocks: usize, increment: bool, out: *mut u8) {
    assert!((1..=CHUNK_LEN / BLOCK_LEN).contains(&blocks), "hash_many: 1 to 16 blocks");
    assert!(!increment || crate::proved_increment(blocks, n, width), "hash_many: incrementing outside the proofs");
    for i in 0..n {
        unsafe { reads(*inputs.add(i), blocks * BLOCK_LEN) };
    }
    unsafe { writes(out, n * OUT_LEN) };
}

unsafe extern "C" fn hash_many_sse41(
    inputs: *const *const u8, n: usize, blocks: usize, _key: *const u32, _counter: u64, increment: bool, _flags: u8, _start: u8,
    _end: u8, out: *mut u8,
) {
    unsafe { hash_many(4, inputs, n, blocks, increment, out) }
}

unsafe extern "C" fn hash_many_avx2(
    inputs: *const *const u8, n: usize, blocks: usize, _key: *const u32, _counter: u64, increment: bool, _flags: u8, _start: u8,
    _end: u8, out: *mut u8,
) {
    unsafe { hash_many(8, inputs, n, blocks, increment, out) }
}

unsafe extern "C" fn hash_many_avx512(
    inputs: *const *const u8, n: usize, blocks: usize, _key: *const u32, _counter: u64, increment: bool, _flags: u8, _start: u8,
    _end: u8, out: *mut u8,
) {
    unsafe { hash_many(16, inputs, n, blocks, increment, out) }
}

/// The wide kernels (prove_x86.py `wide`): `n` inputs of 1 to 16 blocks.
unsafe fn wide(n: usize, inputs: *const *const u8, blocks: u64, out: *mut u8) {
    assert!((1..=16).contains(&blocks), "wide kernel: 1 to 16 blocks");
    for i in 0..n {
        unsafe { reads(*inputs.add(i), blocks as usize * BLOCK_LEN) };
    }
    unsafe { writes(out, n * OUT_LEN) };
}

unsafe extern "C" fn k32(inputs: *const *const u8, blocks: u64, _key: *const u32, _counter: u64, _flags: u64, out: *mut u8) {
    unsafe { wide(32, inputs, blocks, out) }
}

unsafe extern "C" fn p32(inputs: *const *const u8, blocks: u64, _key: *const u32, _counter: u64, _flags: u64, out: *mut u8) {
    unsafe { wide(32, inputs, blocks, out) }
}

unsafe extern "C" fn p16(inputs: *const *const u8, blocks: u64, _key: *const u32, _counter: u64, _flags: u64, out: *mut u8) {
    unsafe { wide(16, inputs, blocks, out) }
}

/// AVX-512 `xof_many` (prove_x86.py `xof_many`): 1 to 32 blocks.
unsafe extern "C" fn xof_many(cv: *const u32, block: *const u8, _block_len: u8, _counter: u64, _flags: u8, out: *mut u8, blocks: usize) {
    assert!((1..=32).contains(&blocks), "xof_many: 1 to 32 blocks");
    unsafe {
        reads(cv.cast(), 32);
        reads(block, BLOCK_LEN);
        for i in 0..blocks {
            // Sound: a stub's write, which Kani checks is in bounds.
            out.add(i * BLOCK_LEN).cast::<[u8; BLOCK_LEN]>().write_unaligned(kani::any());
        }
    }
}

/// The chunk root (prove_x86.py `chunk_root`): `whole` 0 to 15 blocks
/// before the last, no CHUNK_START in the flags (`flags & 0xFE`).
unsafe extern "C" fn chunk_root(input: *const u8, _key: *const u32, last: *const u8, packed: u64, out: *mut u8) {
    let whole = (packed >> 16) as usize;
    assert!(whole <= 15, "chunk_root: 0 to 15 whole blocks before the last");
    assert!(packed as u8 & CHUNK_START == 0, "chunk_root: no CHUNK_START in the flags");
    unsafe {
        reads(input, whole * BLOCK_LEN);
        reads(last, BLOCK_LEN);
        writes(out, OUT_LEN);
    }
}

/// Every x86-64 kernel `Platform` reaches, and the CPU's features. Loops
/// unwind 34 times, or `unwind N` times.
macro_rules! x86_harness {
    ($(#[$meta:meta])* fn $name:ident() $body:block) => {
        x86_harness! { unwind 34, $(#[$meta])* fn $name() $body }
    };
    (unwind $unwind:literal, $(#[$meta:meta])* fn $name:ident() $body:block) => {
        #[kani::proof]
        #[kani::unwind($unwind)]
        #[kani::stub(crate::platform::read_x86_features, read_x86_features)]
        #[kani::stub(crate::sse41::ffi::blake3_servil_compress_in_place_sse41, compress_in_place)]
        #[kani::stub(crate::sse41::ffi::blake3_servil_compress_xof_sse41, compress_xof)]
        #[kani::stub(crate::sse41::ffi::blake3_servil_hash_many_sse41, hash_many_sse41)]
        #[kani::stub(crate::avx2::ffi::blake3_servil_hash_many_avx2, hash_many_avx2)]
        #[kani::stub(crate::avx512::ffi::blake3_servil_compress_in_place_avx512, compress_in_place)]
        #[kani::stub(crate::avx512::ffi::blake3_servil_compress_xof_avx512, compress_xof)]
        #[kani::stub(crate::avx512::ffi::blake3_servil_hash_many_avx512, hash_many_avx512)]
        #[kani::stub(crate::avx512::ffi::blake3_servil_xof_many_avx512, xof_many)]
        #[kani::stub(crate::avx512_32::blake3_servil_avx512_k32, k32)]
        #[kani::stub(crate::avx512_32::blake3_servil_avx512_p32, p32)]
        #[kani::stub(crate::avx512_32::blake3_servil_avx512_p16, p16)]
        #[kani::stub(crate::chunk_root::ffi::blake3_servil_sse41_chunk_root, chunk_root)]
        #[kani::stub(crate::chunk_root::ffi::blake3_servil_avx512_chunk_root, chunk_root)]
        #[kani::stub(crate::ffi_partial::blake3_servil_partial_sse41, crate::ffi_partial::kani_stubs::partial4)]
        #[kani::stub(crate::ffi_partial::blake3_servil_partial_avx2, crate::ffi_partial::kani_stubs::partial8)]
        #[kani::stub(crate::ffi_partial::blake3_servil_partial_avx512_4, crate::ffi_partial::kani_stubs::partial4)]
        #[kani::stub(crate::ffi_partial::blake3_servil_partial_avx512_8, crate::ffi_partial::kani_stubs::partial8)]
        #[kani::stub(crate::ffi_partial::blake3_servil_partial_avx512_16, crate::ffi_partial::kani_stubs::partial16)]
        $(#[$meta])*
        fn $name() {
            $body;
            reached();
        }
    };
}

/// Every harness ends here, and check.py refuses one whose run doesn't
/// report this reached: assumptions that contradict each other would
/// verify everything after them, by checking nothing. (Kani's own check
/// of each assertion's reach is off, for its cost: check.py.)
fn reached() {
    kani::cover!(true, "the harness's end is reached");
}

/// An AVX-512 harness, once on each CPU it runs on (`NARROW`, `WIDE`):
/// `$name::narrow` and `$name::wide`, each with `$cpu` naming its CPU.
macro_rules! avx512_harness {
    ($name:ident, |$cpu:ident| $body:block) => {
        mod $name {
            use super::*;
            x86_harness! {
                fn narrow() {
                    let $cpu = Some(NARROW);
                    $body
                }
            }
            x86_harness! {
                fn wide() {
                    let $cpu = Some(WIDE);
                    $body
                }
            }
        }
    };
}

/// Each x86-64 platform.
fn any_platform() -> Platform {
    match kani::any::<u8>() % 3 {
        0 => Platform::SSE41,
        1 => Platform::AVX2,
        _ => Platform::AVX512,
    }
}

x86_harness! {
    /// One compression in place and its 64-byte output, on each platform,
    /// with any length, counter and flags.
    fn compress() {
        let platform = any_platform();
        on_cpu(platform, None);
        let mut cv = *IV;
        let block = [0u8; BLOCK_LEN];
        platform.compress_in_place(&mut cv, &block, kani::any(), kani::any(), kani::any());
        let _ = platform.compress_xof(&cv, &block, kani::any(), kani::any(), kani::any());
    }
}

/// Platform::hash_many on `platform`, up to `MAX` inputs of `N` bytes,
/// any counter, flags and increment its own precondition admits.
fn dispatch<const N: usize, const MAX: usize>(platform: Platform) {
    on_cpu(platform, None);
    // One buffer behind every input: the kernels only read them.
    let data = [0u8; N];
    let n: usize = kani::any();
    kani::assume(n <= MAX);
    let inputs: [&[u8; N]; MAX] = [&data; MAX];
    let increment = if kani::any() { IncrementCounter::Yes } else { IncrementCounter::No };
    // The dispatch's own precondition, which its callers' harnesses meet.
    kani::assume(!increment.yes() || N == CHUNK_LEN);
    let mut out = [[0u8; OUT_LEN]; MAX];
    platform.hash_many(&inputs[..n], IV, kani::any(), increment, kani::any(), kani::any(), kani::any(), out[..n].as_flattened_mut());
}

// Each platform's bound is the smallest count past every branch on count
// it has: two groups and one more on SSE4.1 (4 lanes) and AVX2 (8), any
// count up to it. Block counts 1, 15 and 16: a block, the most below a
// chunk, and a whole chunk (incrementing). AVX-512 below.
macro_rules! dispatch_harnesses {
    ($($name:ident: $platform:expr, $n:expr, $max:expr;)*) => {
        $(x86_harness! {
            fn $name() {
                dispatch::<{ $n }, { $max }>($platform);
            }
        })*
    };
}

dispatch_harnesses! {
    sse41_one_block: Platform::SSE41, BLOCK_LEN, 9;
    sse41_fifteen_blocks: Platform::SSE41, 15 * BLOCK_LEN, 9;
    sse41_whole_chunks: Platform::SSE41, CHUNK_LEN, 9;
    avx2_one_block: Platform::AVX2, BLOCK_LEN, 17;
    avx2_fifteen_blocks: Platform::AVX2, 15 * BLOCK_LEN, 17;
    avx2_whole_chunks: Platform::AVX2, CHUNK_LEN, 17;
}

/// Platform::hash_many on AVX-512 at exactly `n` inputs of `N` bytes.
fn dispatch_exactly<const N: usize>(n: usize) {
    let data = [0u8; N];
    let inputs: [&[u8; N]; 33] = [&data; 33];
    let increment = if kani::any() { IncrementCounter::Yes } else { IncrementCounter::No };
    kani::assume(!increment.yes() || N == CHUNK_LEN);
    let mut out = [[0u8; OUT_LEN]; 33];
    Platform::AVX512.hash_many(&inputs[..n], IV, kani::any(), increment, kani::any(), kani::any(), kani::any(), out[..n].as_flattened_mut());
}

// AVX-512's wrapper branches on the count by its wide kernels' 32 (whole
// chunks) and 16 (parents), and the remainder for the older kernel: these
// counts are every shape, each with any counter, flags and increment, on each CPU.
const AVX512_COUNTS: [usize; 8] = [0, 1, 15, 16, 17, 31, 32, 33];

avx512_harness! {
    avx512_one_block, |cpu| {
        on_cpu(Platform::AVX512, cpu);
        for n in AVX512_COUNTS {
            dispatch_exactly::<BLOCK_LEN>(n);
        }
    }
}

avx512_harness! {
    avx512_fifteen_blocks, |cpu| {
        on_cpu(Platform::AVX512, cpu);
        for n in AVX512_COUNTS {
            dispatch_exactly::<{ 15 * BLOCK_LEN }>(n);
        }
    }
}

avx512_harness! {
    avx512_whole_chunks, |cpu| {
        on_cpu(Platform::AVX512, cpu);
        for n in AVX512_COUNTS {
            dispatch_exactly::<CHUNK_LEN>(n);
        }
    }
}

/// Platform::xof_many on `platform`, up to `MAX` blocks.
fn extended<const MAX: usize>(platform: Platform) {
    on_cpu(platform, None);
    let mut out = [[0u8; BLOCK_LEN]; MAX];
    let blocks: usize = kani::any();
    kani::assume(blocks <= MAX);
    // Its caller's counter (OutputReader::fill): a byte position over 64,
    // so at most 2^58, and the output asserted to fit before 2^64 bytes.
    let counter: u64 = kani::any();
    kani::assume(counter <= u64::MAX / BLOCK_LEN as u64);
    platform.xof_many(IV, &[0u8; BLOCK_LEN], kani::any(), counter, kani::any(), out[..blocks].as_flattened_mut());
}

// SSE4.1 and AVX2 compress one block at a time: three blocks are every
// shape. AVX-512 calls its kernel for up to 32: one more needs a second call.
x86_harness! {
    fn sse41_extended_output() {
        extended::<3>(Platform::SSE41);
    }
}

x86_harness! {
    fn avx2_extended_output() {
        extended::<3>(Platform::AVX2);
    }
}

/// Platform::xof_many on AVX-512 at exactly `blocks` blocks.
fn extended_exactly(blocks: usize) {
    let mut out = [[0u8; BLOCK_LEN]; 33];
    let counter: u64 = kani::any();
    kani::assume(counter <= u64::MAX / BLOCK_LEN as u64);
    Platform::AVX512.xof_many(IV, &[0u8; BLOCK_LEN], kani::any(), counter, kani::any(), out[..blocks].as_flattened_mut());
}

// AVX-512's wrapper branches on the count only by its kernel's 32 blocks
// a call and the remainder: none, one, the most below a call, a call, and
// one past it are every shape (each with any counter and flags, on each CPU).
avx512_harness! {
    avx512_extended_output, |cpu| {
        on_cpu(Platform::AVX512, cpu);
        for blocks in [0, 1, 31, 32, 33] {
            extended_exactly(blocks);
        }
    }
}

/// A mode's flags, as its callers pass them (`Domain`: plain, keyed, and
/// the key derived from a context; `context_key` hashes the context with
/// its own). Any other byte is no caller's: CHUNK_START in particular,
/// which chunk_root's check stops (#45), the kernel setting it itself.
fn mode_flags() -> u8 {
    match kani::any::<u8>() % 4 {
        0 => 0,
        1 => crate::KEYED_HASH,
        2 => crate::DERIVE_KEY_CONTEXT,
        _ => crate::DERIVE_KEY_MATERIAL,
    }
}

/// tree::hash, the one-shot walk every whole-input hash takes, on
/// `platform` at exactly `len` bytes of input.
// Each input and output is cut from the end of its buffer: Kani checks an
// access against the buffer, not the slice, so only there is an access
// past the slice's end reported (an over-read cut from the front passed,
// #46).
fn tree_at(platform: Platform, cpu: Option<u8>, len: usize) {
    on_cpu(platform, cpu);
    let input = [0u8; TREE_MAX];
    let k = crate::tree::PlatformKernels { key: IV, flags: mode_flags(), platform };
    let _ = crate::tree::hash(&k, &input[TREE_MAX - len..]);
}

// Every shape tree::hash and the chunk step take, by length: none, a byte,
// a block and one more, a chunk and one more (the chunk root, then the
// pair of a whole chunk and a partial one), two chunks and one more, the
// partial pass's shapes, a whole SIMD degree of chunks and one more, and
// past two degrees (the walk below the root's children). With a degree of
// 4 on SSE4.1 and 8 on AVX2; AVX-512's 32 is at TREE_MAX (but see its
// lengths below). One harness a length: together their models outgrow the
// memory CBMC has.
const TREE_MAX: usize = 33 * CHUNK_LEN + 1;

macro_rules! tree_harnesses {
    ($($name:ident: $platform:expr, $len:expr;)*) => {
        $(x86_harness! {
            fn $name() {
                tree_at($platform, None, $len);
            }
        })*
    };
}

macro_rules! avx512_tree_harnesses {
    ($($name:ident: $len:expr;)*) => {
        $(avx512_harness! {
            $name, |cpu| {
                tree_at(Platform::AVX512, cpu, $len);
            }
        })*
    };
}

// The partial pass's shapes are 3 whole chunks and a partial one (4
// lanes), 5 to 7 (8 lanes), and 8 to 15 (16 lanes); the rest are the
// walk's: a chunk, two, a degree, two degrees, and past them.
tree_harnesses! {
    sse41_tree_empty: Platform::SSE41, 0;
    sse41_tree_byte: Platform::SSE41, 1;
    sse41_tree_block: Platform::SSE41, BLOCK_LEN;
    sse41_tree_block_and_byte: Platform::SSE41, BLOCK_LEN + 1;
    sse41_tree_chunk: Platform::SSE41, CHUNK_LEN;
    sse41_tree_chunk_and_byte: Platform::SSE41, CHUNK_LEN + 1;
    sse41_tree_two_chunks: Platform::SSE41, 2 * CHUNK_LEN;
    sse41_tree_two_chunks_and_byte: Platform::SSE41, 2 * CHUNK_LEN + 1;
    sse41_tree_three_chunks_and_byte: Platform::SSE41, 3 * CHUNK_LEN + 1;
    sse41_tree_four_chunks: Platform::SSE41, 4 * CHUNK_LEN;
    sse41_tree_four_chunks_and_byte: Platform::SSE41, 4 * CHUNK_LEN + 1;
    sse41_tree_five_chunks_and_byte: Platform::SSE41, 5 * CHUNK_LEN + 1;
    sse41_tree_seven_chunks_and_byte: Platform::SSE41, 7 * CHUNK_LEN + 1;
    sse41_tree_eight_chunks_and_byte: Platform::SSE41, 8 * CHUNK_LEN + 1;
    sse41_tree_nine_chunks_and_byte: Platform::SSE41, 9 * CHUNK_LEN + 1;
    sse41_tree_fifteen_chunks_and_byte: Platform::SSE41, 15 * CHUNK_LEN + 1;
    sse41_tree_sixteen_chunks_and_byte: Platform::SSE41, 16 * CHUNK_LEN + 1;
    sse41_tree_seventeen_chunks_and_byte: Platform::SSE41, 17 * CHUNK_LEN + 1;
    sse41_tree_most: Platform::SSE41, TREE_MAX;
    avx2_tree_empty: Platform::AVX2, 0;
    avx2_tree_byte: Platform::AVX2, 1;
    avx2_tree_block: Platform::AVX2, BLOCK_LEN;
    avx2_tree_block_and_byte: Platform::AVX2, BLOCK_LEN + 1;
    avx2_tree_chunk: Platform::AVX2, CHUNK_LEN;
    avx2_tree_chunk_and_byte: Platform::AVX2, CHUNK_LEN + 1;
    avx2_tree_two_chunks: Platform::AVX2, 2 * CHUNK_LEN;
    avx2_tree_two_chunks_and_byte: Platform::AVX2, 2 * CHUNK_LEN + 1;
    avx2_tree_three_chunks_and_byte: Platform::AVX2, 3 * CHUNK_LEN + 1;
    avx2_tree_four_chunks: Platform::AVX2, 4 * CHUNK_LEN;
    avx2_tree_four_chunks_and_byte: Platform::AVX2, 4 * CHUNK_LEN + 1;
    avx2_tree_five_chunks_and_byte: Platform::AVX2, 5 * CHUNK_LEN + 1;
    avx2_tree_seven_chunks_and_byte: Platform::AVX2, 7 * CHUNK_LEN + 1;
    avx2_tree_eight_chunks_and_byte: Platform::AVX2, 8 * CHUNK_LEN + 1;
    avx2_tree_nine_chunks_and_byte: Platform::AVX2, 9 * CHUNK_LEN + 1;
    avx2_tree_fifteen_chunks_and_byte: Platform::AVX2, 15 * CHUNK_LEN + 1;
    avx2_tree_sixteen_chunks_and_byte: Platform::AVX2, 16 * CHUNK_LEN + 1;
    avx2_tree_seventeen_chunks_and_byte: Platform::AVX2, 17 * CHUNK_LEN + 1;
    avx2_tree_most: Platform::AVX2, TREE_MAX;
}

// On AVX-512, the lengths whose chunk step takes the partial pass or
// rounds up (5, 7, 9, 15 and 17 chunks and a byte, and TREE_MAX) outgrow
// CBMC's memory end to end on one CPU or both. The walk harnesses and the
// chunks harnesses at those shapes prove them in two parts; the lengths
// here are the end-to-end cross-check.
avx512_tree_harnesses! {
    avx512_tree_empty: 0;
    avx512_tree_byte: 1;
    avx512_tree_block: BLOCK_LEN;
    avx512_tree_block_and_byte: BLOCK_LEN + 1;
    avx512_tree_chunk: CHUNK_LEN;
    avx512_tree_chunk_and_byte: CHUNK_LEN + 1;
    avx512_tree_two_chunks: 2 * CHUNK_LEN;
    avx512_tree_two_chunks_and_byte: 2 * CHUNK_LEN + 1;
    avx512_tree_three_chunks_and_byte: 3 * CHUNK_LEN + 1;
    avx512_tree_four_chunks: 4 * CHUNK_LEN;
    avx512_tree_four_chunks_and_byte: 4 * CHUNK_LEN + 1;
    avx512_tree_five_chunks_and_byte: 5 * CHUNK_LEN + 1;
    avx512_tree_seven_chunks_and_byte: 7 * CHUNK_LEN + 1;
    avx512_tree_eight_chunks_and_byte: 8 * CHUNK_LEN + 1;
    avx512_tree_nine_chunks_and_byte: 9 * CHUNK_LEN + 1;
    avx512_tree_fifteen_chunks_and_byte: 15 * CHUNK_LEN + 1;
    avx512_tree_sixteen_chunks_and_byte: 16 * CHUNK_LEN + 1;
    avx512_tree_seventeen_chunks_and_byte: 17 * CHUNK_LEN + 1;
    avx512_tree_most: TREE_MAX;
}

/// A stand-in for the kernels below tree::hash: it asserts what the
/// `Kernels` trait asks of each call the walk makes, and returns what the
/// trait promises, with chaining values Kani chooses. With it, the walk
/// is proved to keep every call inside those terms at every degree and
/// length; the kernel harnesses above prove `PlatformKernels` keeps its
/// kernels' contracts for every call inside them (#46).
struct Terms {
    degree: usize,
}

impl crate::tree::Kernels for Terms {
    fn degree(&self) -> usize {
        self.degree
    }

    fn chunks(&self, input: &[u8], _counter: u64, out: &mut [crate::tree::Cv]) -> usize {
        let n = input.len().div_ceil(CHUNK_LEN);
        assert!((1..=self.degree).contains(&n), "chunks: 1 to degree chunks");
        assert!(out.len() >= n, "chunks: room for each value");
        for cv in &mut out[..n] {
            *cv = kani::any();
        }
        n
    }

    fn parents(&self, children: &[crate::tree::Cv], out: &mut [crate::tree::Cv]) -> usize {
        let n = children.len().div_ceil(2);
        assert!((2..=2 * self.degree).contains(&children.len()), "parents: 2 to 2 degree children");
        assert!(out.len() >= n, "parents: room for each value");
        for cv in &mut out[..n] {
            *cv = kani::any();
        }
        n
    }

    fn subtree(&self, _input: &[u8], _ahead: usize, _counter: u64, _out: &mut [crate::tree::Cv]) -> Option<usize> {
        None
    }

    fn children(&self, _input: &[u8], _ahead: usize, _counter: u64) -> Option<[crate::tree::Cv; 2]> {
        None
    }

    fn chunk_root(&self, input: &[u8]) -> crate::tree::Cv {
        assert!(input.len() <= CHUNK_LEN, "chunk_root: a chunk or less");
        kani::any()
    }

    fn parent_root(&self, _children: &[crate::tree::Cv; 2]) -> crate::tree::Cv {
        kani::any()
    }
}

// tree::hash over the stand-in at each degree the trait allows, at every
// length where the walk splits differently: none, a byte, a chunk and one
// more, a degree of chunks and one more (the first split), two degrees and
// one more (the root's children each walking their own), three and four
// degrees and one more (an uneven right side, and the next power of two),
// and lengths that end mid-chunk. Each length is concrete: with the length
// left open, CBMC unrolls the walk's recursion to the unwind bound on every
// path, and degree 2 alone ran past ten minutes.
fn walk_at(degree: usize, len: usize) {
    const LEN: usize = 4 * 32 * CHUNK_LEN + 1;
    static INPUT: [u8; LEN] = [0u8; LEN];
    let _ = crate::tree::hash(&Terms { degree }, &INPUT[..len]);
}

fn walk(degree: usize) {
    let d = degree * CHUNK_LEN;
    for len in [0, 1, CHUNK_LEN, CHUNK_LEN + 1, 2 * CHUNK_LEN + 5, d, d + 1, d + CHUNK_LEN + 1, 2 * d, 2 * d + 1, 3 * d + 1, 4 * d, 4 * d + 1] {
        walk_at(degree, len);
    }
}

macro_rules! walk_harnesses {
    ($($name:ident: $degree:expr;)*) => {
        $(#[kani::proof]
        #[kani::unwind(66)]
        fn $name() {
            walk($degree);
            reached();
        })*
    };
}

walk_harnesses! {
    walk_degree_2: 2;
    walk_degree_4: 4;
    walk_degree_8: 8;
    walk_degree_16: 16;
    walk_degree_32: 32;
}

/// PlatformKernels::chunks on `platform` at `whole` whole chunks and a
/// partial one of `blocks` blocks (0: none; else its first byte only, the
/// most bytes past a block boundary), within the trait's terms (1 to
/// degree chunks): every kernel it reaches stays in its contract, and it
/// returns the count the trait promises. The first chunk's counter is any
/// an input of at most 2^64 bytes can number (2^54 chunks).
fn chunks_at(platform: Platform, cpu: Option<u8>, whole: usize, blocks: usize) {
    on_cpu(platform, cpu);
    static INPUT: [u8; 32 * CHUNK_LEN] = [0u8; 32 * CHUNK_LEN];
    let len = whole * CHUNK_LEN + if blocks == 0 { 0 } else { (blocks - 1) * BLOCK_LEN + 1 };
    let k = crate::tree::PlatformKernels { key: IV, flags: mode_flags(), platform };
    let counter: u64 = kani::any();
    kani::assume(counter <= 1 << 54);
    // Exactly the room the trait asks for, cut from the end of the array.
    let mut out = [[0u8; OUT_LEN]; 32];
    let room = len.div_ceil(CHUNK_LEN);
    let n = crate::tree::Kernels::chunks(&k, &INPUT[INPUT.len() - len..], counter, &mut out[32 - room..]);
    assert_eq!(n, room, "chunks returns its chunk count");
}

macro_rules! chunks_harnesses {
    ($($name:ident: $platform:expr, $whole:expr, $blocks:expr;)*) => {
        $(x86_harness! {
            fn $name() {
                chunks_at($platform, None, $whole, $blocks);
            }
        })*
    };
}

macro_rules! avx512_chunks_harnesses {
    ($($name:ident: $whole:expr, $blocks:expr;)*) => {
        $(avx512_harness! {
            $name, |cpu| {
                chunks_at(Platform::AVX512, cpu, $whole, $blocks);
            }
        })*
    };
}

// One harness a shape (several calls in one harness grow superlinearly:
// one call 6.6 s, three 154 s, twelve out of memory). The whole-chunk
// counts are those the dispatch tells apart: every count up to a degree on
// SSE4.1 and AVX2; on AVX-512, up to 9 (pair.rs at 1, the partial pass's 4,
// 8 and 16 lanes), 15 to 17 and 31 and 32 (the widths hash_many_rounded
// rounds to). The partial lengths, by blocks: none, and 1 to 6, 9, 10, 13,
// 14 and 16 (pair.rs and the partial pass choose past 1, 2, 4, 5, 9 and
// 13). Pairs past the platform's degree are not the trait's calls.
chunks_harnesses! {
    sse41_chunks_0_1: Platform::SSE41, 0, 1;
    sse41_chunks_0_2: Platform::SSE41, 0, 2;
    sse41_chunks_0_3: Platform::SSE41, 0, 3;
    sse41_chunks_0_4: Platform::SSE41, 0, 4;
    sse41_chunks_0_5: Platform::SSE41, 0, 5;
    sse41_chunks_0_6: Platform::SSE41, 0, 6;
    sse41_chunks_0_9: Platform::SSE41, 0, 9;
    sse41_chunks_0_10: Platform::SSE41, 0, 10;
    sse41_chunks_0_13: Platform::SSE41, 0, 13;
    sse41_chunks_0_14: Platform::SSE41, 0, 14;
    sse41_chunks_0_16: Platform::SSE41, 0, 16;
    sse41_chunks_1_0: Platform::SSE41, 1, 0;
    sse41_chunks_1_1: Platform::SSE41, 1, 1;
    sse41_chunks_1_2: Platform::SSE41, 1, 2;
    sse41_chunks_1_3: Platform::SSE41, 1, 3;
    sse41_chunks_1_4: Platform::SSE41, 1, 4;
    sse41_chunks_1_5: Platform::SSE41, 1, 5;
    sse41_chunks_1_6: Platform::SSE41, 1, 6;
    sse41_chunks_1_9: Platform::SSE41, 1, 9;
    sse41_chunks_1_10: Platform::SSE41, 1, 10;
    sse41_chunks_1_13: Platform::SSE41, 1, 13;
    sse41_chunks_1_14: Platform::SSE41, 1, 14;
    sse41_chunks_1_16: Platform::SSE41, 1, 16;
    sse41_chunks_2_0: Platform::SSE41, 2, 0;
    sse41_chunks_2_1: Platform::SSE41, 2, 1;
    sse41_chunks_2_2: Platform::SSE41, 2, 2;
    sse41_chunks_2_3: Platform::SSE41, 2, 3;
    sse41_chunks_2_4: Platform::SSE41, 2, 4;
    sse41_chunks_2_5: Platform::SSE41, 2, 5;
    sse41_chunks_2_6: Platform::SSE41, 2, 6;
    sse41_chunks_2_9: Platform::SSE41, 2, 9;
    sse41_chunks_2_10: Platform::SSE41, 2, 10;
    sse41_chunks_2_13: Platform::SSE41, 2, 13;
    sse41_chunks_2_14: Platform::SSE41, 2, 14;
    sse41_chunks_2_16: Platform::SSE41, 2, 16;
    sse41_chunks_3_0: Platform::SSE41, 3, 0;
    sse41_chunks_3_1: Platform::SSE41, 3, 1;
    sse41_chunks_3_2: Platform::SSE41, 3, 2;
    sse41_chunks_3_3: Platform::SSE41, 3, 3;
    sse41_chunks_3_4: Platform::SSE41, 3, 4;
    sse41_chunks_3_5: Platform::SSE41, 3, 5;
    sse41_chunks_3_6: Platform::SSE41, 3, 6;
    sse41_chunks_3_9: Platform::SSE41, 3, 9;
    sse41_chunks_3_10: Platform::SSE41, 3, 10;
    sse41_chunks_3_13: Platform::SSE41, 3, 13;
    sse41_chunks_3_14: Platform::SSE41, 3, 14;
    sse41_chunks_3_16: Platform::SSE41, 3, 16;
    sse41_chunks_4_0: Platform::SSE41, 4, 0;
    avx2_chunks_0_1: Platform::AVX2, 0, 1;
    avx2_chunks_0_2: Platform::AVX2, 0, 2;
    avx2_chunks_0_3: Platform::AVX2, 0, 3;
    avx2_chunks_0_4: Platform::AVX2, 0, 4;
    avx2_chunks_0_5: Platform::AVX2, 0, 5;
    avx2_chunks_0_6: Platform::AVX2, 0, 6;
    avx2_chunks_0_9: Platform::AVX2, 0, 9;
    avx2_chunks_0_10: Platform::AVX2, 0, 10;
    avx2_chunks_0_13: Platform::AVX2, 0, 13;
    avx2_chunks_0_14: Platform::AVX2, 0, 14;
    avx2_chunks_0_16: Platform::AVX2, 0, 16;
    avx2_chunks_1_0: Platform::AVX2, 1, 0;
    avx2_chunks_1_1: Platform::AVX2, 1, 1;
    avx2_chunks_1_2: Platform::AVX2, 1, 2;
    avx2_chunks_1_3: Platform::AVX2, 1, 3;
    avx2_chunks_1_4: Platform::AVX2, 1, 4;
    avx2_chunks_1_5: Platform::AVX2, 1, 5;
    avx2_chunks_1_6: Platform::AVX2, 1, 6;
    avx2_chunks_1_9: Platform::AVX2, 1, 9;
    avx2_chunks_1_10: Platform::AVX2, 1, 10;
    avx2_chunks_1_13: Platform::AVX2, 1, 13;
    avx2_chunks_1_14: Platform::AVX2, 1, 14;
    avx2_chunks_1_16: Platform::AVX2, 1, 16;
    avx2_chunks_2_0: Platform::AVX2, 2, 0;
    avx2_chunks_2_1: Platform::AVX2, 2, 1;
    avx2_chunks_2_2: Platform::AVX2, 2, 2;
    avx2_chunks_2_3: Platform::AVX2, 2, 3;
    avx2_chunks_2_4: Platform::AVX2, 2, 4;
    avx2_chunks_2_5: Platform::AVX2, 2, 5;
    avx2_chunks_2_6: Platform::AVX2, 2, 6;
    avx2_chunks_2_9: Platform::AVX2, 2, 9;
    avx2_chunks_2_10: Platform::AVX2, 2, 10;
    avx2_chunks_2_13: Platform::AVX2, 2, 13;
    avx2_chunks_2_14: Platform::AVX2, 2, 14;
    avx2_chunks_2_16: Platform::AVX2, 2, 16;
    avx2_chunks_3_0: Platform::AVX2, 3, 0;
    avx2_chunks_3_1: Platform::AVX2, 3, 1;
    avx2_chunks_3_2: Platform::AVX2, 3, 2;
    avx2_chunks_3_3: Platform::AVX2, 3, 3;
    avx2_chunks_3_4: Platform::AVX2, 3, 4;
    avx2_chunks_3_5: Platform::AVX2, 3, 5;
    avx2_chunks_3_6: Platform::AVX2, 3, 6;
    avx2_chunks_3_9: Platform::AVX2, 3, 9;
    avx2_chunks_3_10: Platform::AVX2, 3, 10;
    avx2_chunks_3_13: Platform::AVX2, 3, 13;
    avx2_chunks_3_14: Platform::AVX2, 3, 14;
    avx2_chunks_3_16: Platform::AVX2, 3, 16;
    avx2_chunks_4_0: Platform::AVX2, 4, 0;
    avx2_chunks_4_1: Platform::AVX2, 4, 1;
    avx2_chunks_4_2: Platform::AVX2, 4, 2;
    avx2_chunks_4_3: Platform::AVX2, 4, 3;
    avx2_chunks_4_4: Platform::AVX2, 4, 4;
    avx2_chunks_4_5: Platform::AVX2, 4, 5;
    avx2_chunks_4_6: Platform::AVX2, 4, 6;
    avx2_chunks_4_9: Platform::AVX2, 4, 9;
    avx2_chunks_4_10: Platform::AVX2, 4, 10;
    avx2_chunks_4_13: Platform::AVX2, 4, 13;
    avx2_chunks_4_14: Platform::AVX2, 4, 14;
    avx2_chunks_4_16: Platform::AVX2, 4, 16;
    avx2_chunks_5_0: Platform::AVX2, 5, 0;
    avx2_chunks_5_1: Platform::AVX2, 5, 1;
    avx2_chunks_5_2: Platform::AVX2, 5, 2;
    avx2_chunks_5_3: Platform::AVX2, 5, 3;
    avx2_chunks_5_4: Platform::AVX2, 5, 4;
    avx2_chunks_5_5: Platform::AVX2, 5, 5;
    avx2_chunks_5_6: Platform::AVX2, 5, 6;
    avx2_chunks_5_9: Platform::AVX2, 5, 9;
    avx2_chunks_5_10: Platform::AVX2, 5, 10;
    avx2_chunks_5_13: Platform::AVX2, 5, 13;
    avx2_chunks_5_14: Platform::AVX2, 5, 14;
    avx2_chunks_5_16: Platform::AVX2, 5, 16;
    avx2_chunks_6_0: Platform::AVX2, 6, 0;
    avx2_chunks_6_1: Platform::AVX2, 6, 1;
    avx2_chunks_6_2: Platform::AVX2, 6, 2;
    avx2_chunks_6_3: Platform::AVX2, 6, 3;
    avx2_chunks_6_4: Platform::AVX2, 6, 4;
    avx2_chunks_6_5: Platform::AVX2, 6, 5;
    avx2_chunks_6_6: Platform::AVX2, 6, 6;
    avx2_chunks_6_9: Platform::AVX2, 6, 9;
    avx2_chunks_6_10: Platform::AVX2, 6, 10;
    avx2_chunks_6_13: Platform::AVX2, 6, 13;
    avx2_chunks_6_14: Platform::AVX2, 6, 14;
    avx2_chunks_6_16: Platform::AVX2, 6, 16;
    avx2_chunks_7_0: Platform::AVX2, 7, 0;
    avx2_chunks_7_1: Platform::AVX2, 7, 1;
    avx2_chunks_7_2: Platform::AVX2, 7, 2;
    avx2_chunks_7_3: Platform::AVX2, 7, 3;
    avx2_chunks_7_4: Platform::AVX2, 7, 4;
    avx2_chunks_7_5: Platform::AVX2, 7, 5;
    avx2_chunks_7_6: Platform::AVX2, 7, 6;
    avx2_chunks_7_9: Platform::AVX2, 7, 9;
    avx2_chunks_7_10: Platform::AVX2, 7, 10;
    avx2_chunks_7_13: Platform::AVX2, 7, 13;
    avx2_chunks_7_14: Platform::AVX2, 7, 14;
    avx2_chunks_7_16: Platform::AVX2, 7, 16;
    avx2_chunks_8_0: Platform::AVX2, 8, 0;
}

avx512_chunks_harnesses! {
    avx512_chunks_0_1: 0, 1;
    avx512_chunks_0_2: 0, 2;
    avx512_chunks_0_3: 0, 3;
    avx512_chunks_0_4: 0, 4;
    avx512_chunks_0_5: 0, 5;
    avx512_chunks_0_6: 0, 6;
    avx512_chunks_0_9: 0, 9;
    avx512_chunks_0_10: 0, 10;
    avx512_chunks_0_13: 0, 13;
    avx512_chunks_0_14: 0, 14;
    avx512_chunks_0_16: 0, 16;
    avx512_chunks_1_0: 1, 0;
    avx512_chunks_1_1: 1, 1;
    avx512_chunks_1_2: 1, 2;
    avx512_chunks_1_3: 1, 3;
    avx512_chunks_1_4: 1, 4;
    avx512_chunks_1_5: 1, 5;
    avx512_chunks_1_6: 1, 6;
    avx512_chunks_1_9: 1, 9;
    avx512_chunks_1_10: 1, 10;
    avx512_chunks_1_13: 1, 13;
    avx512_chunks_1_14: 1, 14;
    avx512_chunks_1_16: 1, 16;
    avx512_chunks_2_0: 2, 0;
    avx512_chunks_2_1: 2, 1;
    avx512_chunks_2_2: 2, 2;
    avx512_chunks_2_3: 2, 3;
    avx512_chunks_2_4: 2, 4;
    avx512_chunks_2_5: 2, 5;
    avx512_chunks_2_6: 2, 6;
    avx512_chunks_2_9: 2, 9;
    avx512_chunks_2_10: 2, 10;
    avx512_chunks_2_13: 2, 13;
    avx512_chunks_2_14: 2, 14;
    avx512_chunks_2_16: 2, 16;
    avx512_chunks_3_0: 3, 0;
    avx512_chunks_3_1: 3, 1;
    avx512_chunks_3_2: 3, 2;
    avx512_chunks_3_3: 3, 3;
    avx512_chunks_3_4: 3, 4;
    avx512_chunks_3_5: 3, 5;
    avx512_chunks_3_6: 3, 6;
    avx512_chunks_3_9: 3, 9;
    avx512_chunks_3_10: 3, 10;
    avx512_chunks_3_13: 3, 13;
    avx512_chunks_3_14: 3, 14;
    avx512_chunks_3_16: 3, 16;
    avx512_chunks_4_0: 4, 0;
    avx512_chunks_4_1: 4, 1;
    avx512_chunks_4_2: 4, 2;
    avx512_chunks_4_3: 4, 3;
    avx512_chunks_4_4: 4, 4;
    avx512_chunks_4_5: 4, 5;
    avx512_chunks_4_6: 4, 6;
    avx512_chunks_4_9: 4, 9;
    avx512_chunks_4_10: 4, 10;
    avx512_chunks_4_13: 4, 13;
    avx512_chunks_4_14: 4, 14;
    avx512_chunks_4_16: 4, 16;
    avx512_chunks_5_0: 5, 0;
    avx512_chunks_5_1: 5, 1;
    avx512_chunks_5_2: 5, 2;
    avx512_chunks_5_3: 5, 3;
    avx512_chunks_5_4: 5, 4;
    avx512_chunks_5_5: 5, 5;
    avx512_chunks_5_6: 5, 6;
    avx512_chunks_5_9: 5, 9;
    avx512_chunks_5_10: 5, 10;
    avx512_chunks_5_13: 5, 13;
    avx512_chunks_5_14: 5, 14;
    avx512_chunks_5_16: 5, 16;
    avx512_chunks_6_0: 6, 0;
    avx512_chunks_6_1: 6, 1;
    avx512_chunks_6_2: 6, 2;
    avx512_chunks_6_3: 6, 3;
    avx512_chunks_6_4: 6, 4;
    avx512_chunks_6_5: 6, 5;
    avx512_chunks_6_6: 6, 6;
    avx512_chunks_6_9: 6, 9;
    avx512_chunks_6_10: 6, 10;
    avx512_chunks_6_13: 6, 13;
    avx512_chunks_6_14: 6, 14;
    avx512_chunks_6_16: 6, 16;
    avx512_chunks_7_0: 7, 0;
    avx512_chunks_7_1: 7, 1;
    avx512_chunks_7_2: 7, 2;
    avx512_chunks_7_3: 7, 3;
    avx512_chunks_7_4: 7, 4;
    avx512_chunks_7_5: 7, 5;
    avx512_chunks_7_6: 7, 6;
    avx512_chunks_7_9: 7, 9;
    avx512_chunks_7_10: 7, 10;
    avx512_chunks_7_13: 7, 13;
    avx512_chunks_7_14: 7, 14;
    avx512_chunks_7_16: 7, 16;
    avx512_chunks_8_0: 8, 0;
    avx512_chunks_8_1: 8, 1;
    avx512_chunks_8_2: 8, 2;
    avx512_chunks_8_3: 8, 3;
    avx512_chunks_8_4: 8, 4;
    avx512_chunks_8_5: 8, 5;
    avx512_chunks_8_6: 8, 6;
    avx512_chunks_8_9: 8, 9;
    avx512_chunks_8_10: 8, 10;
    avx512_chunks_8_13: 8, 13;
    avx512_chunks_8_14: 8, 14;
    avx512_chunks_8_16: 8, 16;
    avx512_chunks_9_0: 9, 0;
    avx512_chunks_9_1: 9, 1;
    avx512_chunks_9_2: 9, 2;
    avx512_chunks_9_3: 9, 3;
    avx512_chunks_9_4: 9, 4;
    avx512_chunks_9_5: 9, 5;
    avx512_chunks_9_6: 9, 6;
    avx512_chunks_9_9: 9, 9;
    avx512_chunks_9_10: 9, 10;
    avx512_chunks_9_13: 9, 13;
    avx512_chunks_9_14: 9, 14;
    avx512_chunks_9_16: 9, 16;
    avx512_chunks_15_0: 15, 0;
    avx512_chunks_15_1: 15, 1;
    avx512_chunks_15_2: 15, 2;
    avx512_chunks_15_3: 15, 3;
    avx512_chunks_15_4: 15, 4;
    avx512_chunks_15_5: 15, 5;
    avx512_chunks_15_6: 15, 6;
    avx512_chunks_15_9: 15, 9;
    avx512_chunks_15_10: 15, 10;
    avx512_chunks_15_13: 15, 13;
    avx512_chunks_15_14: 15, 14;
    avx512_chunks_15_16: 15, 16;
    avx512_chunks_16_0: 16, 0;
    avx512_chunks_16_1: 16, 1;
    avx512_chunks_16_2: 16, 2;
    avx512_chunks_16_3: 16, 3;
    avx512_chunks_16_4: 16, 4;
    avx512_chunks_16_5: 16, 5;
    avx512_chunks_16_6: 16, 6;
    avx512_chunks_16_9: 16, 9;
    avx512_chunks_16_10: 16, 10;
    avx512_chunks_16_13: 16, 13;
    avx512_chunks_16_14: 16, 14;
    avx512_chunks_16_16: 16, 16;
    avx512_chunks_17_0: 17, 0;
    avx512_chunks_17_1: 17, 1;
    avx512_chunks_17_2: 17, 2;
    avx512_chunks_17_3: 17, 3;
    avx512_chunks_17_4: 17, 4;
    avx512_chunks_17_5: 17, 5;
    avx512_chunks_17_6: 17, 6;
    avx512_chunks_17_9: 17, 9;
    avx512_chunks_17_10: 17, 10;
    avx512_chunks_17_13: 17, 13;
    avx512_chunks_17_14: 17, 14;
    avx512_chunks_17_16: 17, 16;
    avx512_chunks_31_0: 31, 0;
    avx512_chunks_31_1: 31, 1;
    avx512_chunks_31_2: 31, 2;
    avx512_chunks_31_3: 31, 3;
    avx512_chunks_31_4: 31, 4;
    avx512_chunks_31_5: 31, 5;
    avx512_chunks_31_6: 31, 6;
    avx512_chunks_31_9: 31, 9;
    avx512_chunks_31_10: 31, 10;
    avx512_chunks_31_13: 31, 13;
    avx512_chunks_31_14: 31, 14;
    avx512_chunks_31_16: 31, 16;
    avx512_chunks_32_0: 32, 0;
}


/// `PlatformKernels::parents` at `children` children (2 to 2 degree, the
/// walk's calls), into exactly the room the trait asks for: every kernel
/// it reaches stays in its contract, and it returns the count the trait
/// promises.
fn parents_at(platform: Platform, cpu: Option<u8>, children: usize) {
    on_cpu(platform, cpu);
    // The kernels only read the children, so one buffer serves every count.
    static CHILDREN: [crate::tree::Cv; 64] = [[0u8; OUT_LEN]; 64];
    let k = crate::tree::PlatformKernels { key: IV, flags: mode_flags(), platform };
    let mut out = [[0u8; OUT_LEN]; 32];
    let room = children.div_ceil(2);
    let n = crate::tree::Kernels::parents(&k, &CHILDREN[CHILDREN.len() - children..], &mut out[32 - room..]);
    assert_eq!(n, room, "parents returns its parent count, an odd child included");
}

macro_rules! parents_harnesses {
    ($($name:ident: $platform:expr, $children:expr;)*) => {
        $(x86_harness! {
            fn $name() {
                parents_at($platform, None, $children);
            }
        })*
    };
}

macro_rules! avx512_parents_harnesses {
    ($($name:ident: $children:expr;)*) => {
        $(avx512_harness! {
            $name, |cpu| {
                parents_at(Platform::AVX512, cpu, $children);
            }
        })*
    };
}

// One harness a count, every count the walk can pass: 2 to 2 degree
// (2 to 46 s each, at most 1.8 GB, so every count costs less than choosing).
parents_harnesses! {
    sse41_parents_2: Platform::SSE41, 2;
    sse41_parents_3: Platform::SSE41, 3;
    sse41_parents_4: Platform::SSE41, 4;
    sse41_parents_5: Platform::SSE41, 5;
    sse41_parents_6: Platform::SSE41, 6;
    sse41_parents_7: Platform::SSE41, 7;
    sse41_parents_8: Platform::SSE41, 8;
    avx2_parents_2: Platform::AVX2, 2;
    avx2_parents_3: Platform::AVX2, 3;
    avx2_parents_4: Platform::AVX2, 4;
    avx2_parents_5: Platform::AVX2, 5;
    avx2_parents_6: Platform::AVX2, 6;
    avx2_parents_7: Platform::AVX2, 7;
    avx2_parents_8: Platform::AVX2, 8;
    avx2_parents_9: Platform::AVX2, 9;
    avx2_parents_10: Platform::AVX2, 10;
    avx2_parents_11: Platform::AVX2, 11;
    avx2_parents_12: Platform::AVX2, 12;
    avx2_parents_13: Platform::AVX2, 13;
    avx2_parents_14: Platform::AVX2, 14;
    avx2_parents_15: Platform::AVX2, 15;
    avx2_parents_16: Platform::AVX2, 16;
}

// The Hasher's calls (HasherHooks::parents, from the stack's rows): an
// even count of children past 2 degree, up to 2 MAX_SIMD_DEGREE, on the
// same function as the tree's. AVX-512's are the counts above.
parents_harnesses! {
    sse41_parents_10: Platform::SSE41, 10;
    sse41_parents_12: Platform::SSE41, 12;
    sse41_parents_14: Platform::SSE41, 14;
    sse41_parents_16: Platform::SSE41, 16;
    sse41_parents_18: Platform::SSE41, 18;
    sse41_parents_20: Platform::SSE41, 20;
    sse41_parents_22: Platform::SSE41, 22;
    sse41_parents_24: Platform::SSE41, 24;
    sse41_parents_26: Platform::SSE41, 26;
    sse41_parents_28: Platform::SSE41, 28;
    sse41_parents_30: Platform::SSE41, 30;
    sse41_parents_32: Platform::SSE41, 32;
    sse41_parents_34: Platform::SSE41, 34;
    sse41_parents_36: Platform::SSE41, 36;
    sse41_parents_38: Platform::SSE41, 38;
    sse41_parents_40: Platform::SSE41, 40;
    sse41_parents_42: Platform::SSE41, 42;
    sse41_parents_44: Platform::SSE41, 44;
    sse41_parents_46: Platform::SSE41, 46;
    sse41_parents_48: Platform::SSE41, 48;
    sse41_parents_50: Platform::SSE41, 50;
    sse41_parents_52: Platform::SSE41, 52;
    sse41_parents_54: Platform::SSE41, 54;
    sse41_parents_56: Platform::SSE41, 56;
    sse41_parents_58: Platform::SSE41, 58;
    sse41_parents_60: Platform::SSE41, 60;
    sse41_parents_62: Platform::SSE41, 62;
    sse41_parents_64: Platform::SSE41, 64;
    avx2_parents_18: Platform::AVX2, 18;
    avx2_parents_20: Platform::AVX2, 20;
    avx2_parents_22: Platform::AVX2, 22;
    avx2_parents_24: Platform::AVX2, 24;
    avx2_parents_26: Platform::AVX2, 26;
    avx2_parents_28: Platform::AVX2, 28;
    avx2_parents_30: Platform::AVX2, 30;
    avx2_parents_32: Platform::AVX2, 32;
    avx2_parents_34: Platform::AVX2, 34;
    avx2_parents_36: Platform::AVX2, 36;
    avx2_parents_38: Platform::AVX2, 38;
    avx2_parents_40: Platform::AVX2, 40;
    avx2_parents_42: Platform::AVX2, 42;
    avx2_parents_44: Platform::AVX2, 44;
    avx2_parents_46: Platform::AVX2, 46;
    avx2_parents_48: Platform::AVX2, 48;
    avx2_parents_50: Platform::AVX2, 50;
    avx2_parents_52: Platform::AVX2, 52;
    avx2_parents_54: Platform::AVX2, 54;
    avx2_parents_56: Platform::AVX2, 56;
    avx2_parents_58: Platform::AVX2, 58;
    avx2_parents_60: Platform::AVX2, 60;
    avx2_parents_62: Platform::AVX2, 62;
    avx2_parents_64: Platform::AVX2, 64;
}

avx512_parents_harnesses! {
    avx512_parents_2: 2;
    avx512_parents_3: 3;
    avx512_parents_4: 4;
    avx512_parents_5: 5;
    avx512_parents_6: 6;
    avx512_parents_7: 7;
    avx512_parents_8: 8;
    avx512_parents_9: 9;
    avx512_parents_10: 10;
    avx512_parents_11: 11;
    avx512_parents_12: 12;
    avx512_parents_13: 13;
    avx512_parents_14: 14;
    avx512_parents_15: 15;
    avx512_parents_16: 16;
    avx512_parents_17: 17;
    avx512_parents_18: 18;
    avx512_parents_19: 19;
    avx512_parents_20: 20;
    avx512_parents_21: 21;
    avx512_parents_22: 22;
    avx512_parents_23: 23;
    avx512_parents_24: 24;
    avx512_parents_25: 25;
    avx512_parents_26: 26;
    avx512_parents_27: 27;
    avx512_parents_28: 28;
    avx512_parents_29: 29;
    avx512_parents_30: 30;
    avx512_parents_31: 31;
    avx512_parents_32: 32;
    avx512_parents_33: 33;
    avx512_parents_34: 34;
    avx512_parents_35: 35;
    avx512_parents_36: 36;
    avx512_parents_37: 37;
    avx512_parents_38: 38;
    avx512_parents_39: 39;
    avx512_parents_40: 40;
    avx512_parents_41: 41;
    avx512_parents_42: 42;
    avx512_parents_43: 43;
    avx512_parents_44: 44;
    avx512_parents_45: 45;
    avx512_parents_46: 46;
    avx512_parents_47: 47;
    avx512_parents_48: 48;
    avx512_parents_49: 49;
    avx512_parents_50: 50;
    avx512_parents_51: 51;
    avx512_parents_52: 52;
    avx512_parents_53: 53;
    avx512_parents_54: 54;
    avx512_parents_55: 55;
    avx512_parents_56: 56;
    avx512_parents_57: 57;
    avx512_parents_58: 58;
    avx512_parents_59: 59;
    avx512_parents_60: 60;
    avx512_parents_61: 61;
    avx512_parents_62: 62;
    avx512_parents_63: 63;
    avx512_parents_64: 64;
}

/// `PlatformKernels::chunk_root` at any length up to a chunk (the walk's
/// calls), with any mode's flags: its one kernel call stays in contract.
/// One harness a platform: the padding loop runs four times whatever the
/// length, so no loop unwinds to a symbolic length.
fn chunk_root_on(platform: Platform, cpu: Option<u8>) {
    on_cpu(platform, cpu);
    static INPUT: [u8; CHUNK_LEN] = [0u8; CHUNK_LEN];
    let len: usize = kani::any();
    kani::assume(len <= CHUNK_LEN);
    let k = crate::tree::PlatformKernels { key: IV, flags: mode_flags(), platform };
    let _ = crate::tree::Kernels::chunk_root(&k, &INPUT[CHUNK_LEN - len..]);
}

/// `PlatformKernels::parent_root` on any two children, with any mode's
/// flags: its compression stays in contract.
fn parent_root_on(platform: Platform, cpu: Option<u8>) {
    on_cpu(platform, cpu);
    let children: [crate::tree::Cv; 2] = kani::any();
    let k = crate::tree::PlatformKernels { key: IV, flags: mode_flags(), platform };
    let _ = crate::tree::Kernels::parent_root(&k, &children);
}

x86_harness! {
    fn sse41_chunk_root() {
        chunk_root_on(Platform::SSE41, None);
    }
}

x86_harness! {
    fn avx2_chunk_root() {
        chunk_root_on(Platform::AVX2, None);
    }
}

avx512_harness! {
    avx512_chunk_root, |cpu| {
        chunk_root_on(Platform::AVX512, cpu);
    }
}

x86_harness! {
    fn sse41_parent_root() {
        parent_root_on(Platform::SSE41, None);
    }
}

x86_harness! {
    fn avx2_parent_root() {
        parent_root_on(Platform::AVX2, None);
    }
}

avx512_harness! {
    avx512_parent_root, |cpu| {
        parent_root_on(Platform::AVX512, cpu);
    }
}

/// A chunk's state for the stand-in below: its number and its length.
struct StepChunk {
    counter: u64,
    len: usize,
}

impl crate::hasher::Chunk for StepChunk {
    fn counter(&self) -> u64 {
        self.counter
    }

    fn len(&self) -> usize {
        self.len
    }

    fn update(&mut self, input: &[u8]) {
        assert!(input.len() <= CHUNK_LEN - self.len, "update: at most the chunk's room");
        self.len += input.len();
    }

    fn advance(&mut self, chunks: u64) {
        assert_eq!(self.len, 0, "advance: an empty chunk");
        self.counter += chunks;
    }
}

/// A stand-in for the kernels below the Hasher's loop (`hasher::fill`,
/// `feed`, `final_node`, `above`, and the stack's merges): it asserts what
/// the `Parent`, `Feed` and `Nodes` traits ask of each call, and returns
/// what they promise, with chaining values Kani chooses. `degree` is the
/// lanes of the platform's kernels, which `cut` gives as many values as
/// (fewer for a subtree of fewer chunks), as `tree::wide` does; 0 for
/// kernels that cut nothing (`HasherHooks::cuts`).
struct Steps {
    degree: usize,
}

/// A whole subtree as the loop hands one to its kernels: a power of two
/// chunks, starting at a multiple of its own size.
fn whole_subtree(input: &[u8], counter: u64) {
    let chunks = input.len() / CHUNK_LEN;
    assert!(input.len() >= CHUNK_LEN, "a subtree of a chunk or more");
    assert!(input.len() % CHUNK_LEN == 0 && chunks.is_power_of_two(), "a subtree of a power of two chunks");
    assert!(counter % chunks as u64 == 0, "a subtree at its own boundary");
}

impl crate::hasher::Parent for Steps {
    fn parent(&self, _left: &crate::CVBytes, _right: &crate::CVBytes) -> crate::CVBytes {
        kani::any()
    }

    fn parents(&self, children: &[crate::CVBytes], out: &mut [crate::CVBytes]) -> usize {
        let n = children.len() / 2;
        assert!(children.len() % 2 == 0, "parents: an even count of children");
        assert!((2..=2 * crate::platform::MAX_SIMD_DEGREE).contains(&children.len()), "parents: 2 to 2 MAX_SIMD_DEGREE children");
        assert!(out.len() >= n, "parents: room for each value");
        for cv in &mut out[..n] {
            *cv = kani::any();
        }
        n
    }
}

impl crate::hasher::Feed<StepChunk> for Steps {
    fn new_chunk(&self, counter: u64) -> StepChunk {
        StepChunk { counter, len: 0 }
    }

    fn chunk_cv(&self, chunk: &StepChunk) -> crate::CVBytes {
        assert_eq!(chunk.len, CHUNK_LEN, "chunk_cv: a full chunk");
        kani::any()
    }

    fn whole_chunk_cv(&self, chunk: &[u8], _counter: u64) -> crate::CVBytes {
        assert_eq!(chunk.len(), CHUNK_LEN, "whole_chunk_cv: a whole chunk");
        kani::any()
    }

    fn subtree_cv(&self, input: &[u8], _ahead: usize, counter: u64) -> Option<crate::CVBytes> {
        whole_subtree(input, counter);
        None
    }

    fn children(&self, input: &[u8], _ahead: usize, counter: u64) -> [crate::CVBytes; 2] {
        whole_subtree(input, counter);
        assert!(input.len() > CHUNK_LEN, "children: a subtree of more than a chunk");
        kani::any()
    }

    fn cuts(&self, len: usize) -> bool {
        self.degree >= 4 && len >= crate::STAGE_LEN
    }

    fn cut(&self, input: &[u8], _ahead: usize, counter: u64, out: &mut [crate::CVBytes; crate::hasher::ROW]) -> usize {
        whole_subtree(input, counter);
        assert!(self.cuts(input.len()), "cut: only where cuts says");
        let n = self.degree.min(input.len() / CHUNK_LEN);
        for cv in &mut out[..n] {
            *cv = kani::any();
        }
        n
    }
}

impl crate::hasher::Nodes<StepChunk, ()> for Steps {
    fn chunk_node(&self, _chunk: &StepChunk) {}

    fn parent_node(&self, _left: &crate::CVBytes, _right: &crate::CVBytes) {}

    fn node_cv(&self, _node: &()) -> crate::CVBytes {
        kani::any()
    }
}

/// The Hasher's core over the stand-in, fed `pieces` in turn as
/// `HasherCore::update_pooled` feeds each (`hasher::fill`, then
/// `hasher::feed`), its output taken after each (`final_node`), and, where
/// the core then sits at a group boundary past chunk zero, a tail of
/// `tail` bytes hashed apart and folded in as `Hasher::root_output` does
/// (`hasher::above`).
fn core_at(degree: usize, pieces: &[usize], tail: usize) {
    // On the heap, never read (the stand-in reads no input): a static of
    // this size is written out byte by byte, and the compiler ran out of
    // memory at 13.6 GB.
    const LEN: usize = 1 << 24;
    let layout = std::alloc::Layout::from_size_align(LEN, 1).unwrap();
    // Sound: a layout of nonzero size; the bytes are never read.
    let p = unsafe { std::alloc::alloc(layout) };
    assert!(!p.is_null());
    // Sound: LEN bytes allocated above, never read, so never uninitialized when read.
    let input: &[u8] = unsafe { core::slice::from_raw_parts(p, LEN) };
    let k = Steps { degree };
    let mut chunk = StepChunk { counter: 0, len: 0 };
    let mut stack = crate::hasher::CvStack::new();
    for &len in pieces {
        let rest = crate::hasher::fill(&k, &mut chunk, &mut stack, 0, &input[LEN - len..]);
        crate::hasher::feed(&k, &mut chunk, &mut stack, 0, rest);
        crate::hasher::final_node(&k, &chunk, &stack);
    }
    let counter = chunk.counter;
    if tail > 0 && chunk.len == 0 && counter > 0 && counter % (crate::STAGE_LEN / CHUNK_LEN) as u64 == 0 {
        let mut tail_chunk = StepChunk { counter, len: 0 };
        let mut tail_stack = crate::hasher::CvStack::new();
        crate::hasher::feed(&k, &mut tail_chunk, &mut tail_stack, counter, &input[LEN - tail..]);
        crate::hasher::final_node(&k, &tail_chunk, &tail_stack);
        crate::hasher::above(&k, &stack, crate::hasher::ones(counter), ());
    }
}

const G: usize = crate::STAGE_LEN;

/// The sequences a Hasher's core can be fed, by what each exercises, and
/// the tail after them (0: none): pieces inside a chunk and across one;
/// whole chunks; groups, which after the first subtree become rows, and
/// rows merged; one piece of ragged length; groups of mixed sizes; and
/// halving sizes behind a large first subtree, so every slot holds a row
/// and rows collide (`narrow`).
const SEQUENCES: [(&[usize], usize); 6] = [
    (&[0, 1, CHUNK_LEN - 1, 1, 1, CHUNK_LEN + 5], 0),
    (&[CHUNK_LEN, CHUNK_LEN, CHUNK_LEN + 1, 3 * CHUNK_LEN], 0),
    (&[G, G, G, G, G], G - 1),
    (&[3 * G + 5], 0),
    (&[2 * G, G, G, 2 * G, 4 * G], 1),
    (&[512 * G, 256 * G, 128 * G, 64 * G, 32 * G, 16 * G, 8 * G, 4 * G, 2 * G, G], G),
];

/// One harness a sequence and degree: several sequences in one harness
/// grow superlinearly, as the tree's calls did. Halving runs at degrees 0,
/// 4 and 8: at 16 and 32 CBMC ran out of memory at 15 GB, and the rows'
/// collisions it reaches are the same code at every width.
macro_rules! core_harnesses {
    ($($name:ident: $degree:expr, $sequence:expr;)*) => {
        $(#[kani::proof]
        #[kani::unwind(66)]
        fn $name() {
            let (pieces, tail) = SEQUENCES[$sequence];
            core_at($degree, pieces, tail);
            reached();
        })*
    };
}

core_harnesses! {
    hasher_core_0_pieces: 0, 0;
    hasher_core_0_chunks: 0, 1;
    hasher_core_0_groups: 0, 2;
    hasher_core_0_ragged: 0, 3;
    hasher_core_0_mixed: 0, 4;
    hasher_core_0_halving: 0, 5;
    hasher_core_4_pieces: 4, 0;
    hasher_core_4_chunks: 4, 1;
    hasher_core_4_groups: 4, 2;
    hasher_core_4_ragged: 4, 3;
    hasher_core_4_mixed: 4, 4;
    hasher_core_4_halving: 4, 5;
    hasher_core_8_pieces: 8, 0;
    hasher_core_8_chunks: 8, 1;
    hasher_core_8_groups: 8, 2;
    hasher_core_8_ragged: 8, 3;
    hasher_core_8_mixed: 8, 4;
    hasher_core_8_halving: 8, 5;
    hasher_core_16_pieces: 16, 0;
    hasher_core_16_chunks: 16, 1;
    hasher_core_16_groups: 16, 2;
    hasher_core_16_ragged: 16, 3;
    hasher_core_16_mixed: 16, 4;
    hasher_core_16_halving: 16, 5;
    hasher_core_32_pieces: 32, 0;
    hasher_core_32_chunks: 32, 1;
    hasher_core_32_groups: 32, 2;
    hasher_core_32_ragged: 32, 3;
    hasher_core_32_mixed: 32, 4;
    hasher_core_32_halving: 32, 5;
}

/// A chunk's state (`ChunkState::absorb`, the Hasher's chunk step) on
/// `platform`, fed two pieces of any lengths that fit a chunk, then its
/// output as a chaining value and as the root: every compression stays in
/// contract, and nothing overflows its count. Two pieces are every call:
/// the first leaves every state a chunk can be in (any whole blocks
/// compressed and 1 to 64 bytes waiting), and the second is any call on it.
fn absorb_on(platform: Platform) {
    on_cpu(platform, None);
    static INPUT: [u8; CHUNK_LEN] = [0u8; CHUNK_LEN];
    let mut state = crate::hasher::ChunkState::new(IV, kani::any(), mode_flags(), platform);
    for _ in 0..2 {
        let len: usize = kani::any();
        kani::assume(len <= CHUNK_LEN - state.count());
        state.absorb(&INPUT[CHUNK_LEN - len..]);
    }
    let output = state.output();
    let _ = output.chaining_value();
    let _ = output.root_bytes();
}

x86_harness! {
    fn sse41_absorb() {
        absorb_on(Platform::SSE41);
    }
}

x86_harness! {
    fn avx2_absorb() {
        absorb_on(Platform::AVX2);
    }
}

x86_harness! {
    fn avx512_absorb() {
        absorb_on(Platform::AVX512);
    }
}

/// The bound the extended-output harnesses assume, shown: an
/// `OutputReader` at any position (`set_position`, as a seek leaves it)
/// reads `len` bytes through `Read::read`, which reads up to the output's
/// end and through `fill` reaches `xof_many` and `compress_xof`. Every call
/// keeps the counter at most `u64::MAX / 64` with its blocks after it, as
/// `extended` assumes, and the counter never overflows. A root node from
/// chunk zero, as every root is, with any flags (the kernels take any).
fn reader_at(platform: Platform, cpu: Option<u8>, len: usize) {
    let mut reader = any_reader(platform, cpu, 0);
    reader.set_position(kani::any());
    let n = std::io::Read::read(&mut reader, &mut buf()[READ_MAX - len..]).unwrap();
    assert!(n <= len, "read reads at most what it is asked");
}

/// AVX-512's `xof_many` loops by its count, so a length `read` cuts at
/// the output's end, from a position left open, unwinds to the bound: CBMC
/// ran out of memory at every length. That cut is `read`'s own code, shown
/// on SSE4.1 and AVX2 above; here `fill`, which `read` calls, reads `len`
/// bytes from any block counter that leaves room for them, `offset` bytes
/// into its block. The two are set apart, as `set_position` leaves them:
/// through it, the offset (an open position modulo 64) stayed open to
/// CBMC, and so did `xof_many`'s count.
fn fill_at(cpu: Option<u8>, offset: u8, len: usize) {
    let counter: u64 = kani::any();
    kani::assume(counter <= (u64::MAX - u64::from(offset) - len as u64) / BLOCK_LEN as u64);
    let mut reader = any_reader(Platform::AVX512, cpu, counter);
    reader.position_within_block = offset;
    reader.fill(&mut buf()[READ_MAX - len..]);
}

const READ_MAX: usize = 34 * BLOCK_LEN - 1;

fn buf() -> [u8; READ_MAX] {
    [0u8; READ_MAX]
}

fn any_reader(platform: Platform, cpu: Option<u8>, counter: u64) -> crate::OutputReader {
    on_cpu(platform, cpu);
    let block_len: u8 = kani::any();
    kani::assume(usize::from(block_len) <= BLOCK_LEN);
    let output = crate::Output { block: kani::any(), input_chaining_value: *IV, block_len, counter, flags: kani::any(), platform };
    crate::OutputReader::new(output)
}

macro_rules! reader_harnesses {
    ($($name:ident: $platform:expr, $len:expr;)*) => {
        $(x86_harness! {
            fn $name() {
                reader_at($platform, None, $len);
            }
        })*
    };
}

macro_rules! avx512_reader_harnesses {
    ($($name:ident: $offset:expr, $len:expr;)*) => {
        $(avx512_harness! {
            $name, |cpu| {
                fill_at(cpu, $offset, $len);
            }
        })*
    };
}

// A byte, a block, and a block and the most past it, each from any
// position: the output's end included, where `read` cuts the length.
reader_harnesses! {
    sse41_reader_1: Platform::SSE41, 1;
    sse41_reader_64: Platform::SSE41, 64;
    sse41_reader_191: Platform::SSE41, 3 * BLOCK_LEN - 1;
    avx2_reader_1: Platform::AVX2, 1;
    avx2_reader_64: Platform::AVX2, 64;
    avx2_reader_191: Platform::AVX2, 3 * BLOCK_LEN - 1;
}

// The whole blocks `fill` hands `xof_many`: none (a tail), one, two after
// a partial block, a kernel call's 32, and 33 after a partial block.
avx512_reader_harnesses! {
    avx512_fill_1: 0, 1;
    avx512_fill_64: 0, BLOCK_LEN;
    avx512_fill_191: 1, 3 * BLOCK_LEN - 1;
    avx512_fill_2048: 0, 32 * BLOCK_LEN;
    avx512_fill_2175: 1, 34 * BLOCK_LEN - 1;
}

/// The flags a Hasher hands its kernels are its `Domain`'s, one of the
/// modes' (`mode_flags`, which the kernel harnesses assume): for each mode,
/// with any key. `DeriveKey` hashes its context through `hash_serial`
/// first, a `throughput` entry point, so it waits for those harnesses
/// (past 80 minutes and 13 GB here); its flags are the same literal.
#[kani::proof]
#[kani::unwind(9)]
#[kani::stub(crate::platform::read_x86_features, read_x86_features)]
#[kani::stub(crate::sse41::ffi::blake3_servil_compress_in_place_sse41, compress_in_place)]
#[kani::stub(crate::avx512::ffi::blake3_servil_compress_in_place_avx512, compress_in_place)]
#[kani::stub(crate::chunk_root::ffi::blake3_servil_sse41_chunk_root, chunk_root)]
#[kani::stub(crate::chunk_root::ffi::blake3_servil_avx512_chunk_root, chunk_root)]
fn domain_flags() {
    on_cpu(Platform::SSE41, None);
    let key: [u8; 32] = kani::any();
    let context_key: crate::ContextKey = kani::any();
    for mode in [crate::Mode::Plain, crate::Mode::Keyed(&key), crate::Mode::DeriveKeyWith(&context_key)] {
        let flags = crate::Domain::from_mode(mode).flags();
        assert!([0, crate::KEYED_HASH, crate::DERIVE_KEY_MATERIAL].contains(&flags), "a Hasher's flags are a mode's");
    }
    reached();
}

/// The Hasher end to end on the CPU `cpu` (its platform the one `detect`
/// picks there): fed `pieces` in turn, in the plain mode or keyed with any
/// key, with `finalize` after each and `finalize_xof` read for a block at
/// the end. The mode is the harness's: left open, the paths that ask
/// whether it is plain doubled, and the empty message ran past 10 minutes
/// where each mode alone takes under a minute. A cross-check of the two parts above at a few
/// sequences, through the stage and every path `finalize` takes. Loops
/// unwind 66 times: `block_root` checks a block's padding byte by byte.
fn hasher_at(cpu: u8, keyed: bool, pieces: &[usize]) {
    on_cpu(Platform::SSE41, Some(cpu));
    // What `initialize` records once its self-test has passed.
    Platform::detect_unchecked().record();
    const LEN: usize = 2 * G + BLOCK_LEN;
    static INPUT: [u8; LEN] = [0u8; LEN];
    let key: [u8; 32] = kani::any();
    let mode = if keyed { crate::Mode::Keyed(&key) } else { crate::Mode::Plain };
    let mut hasher = crate::Hasher::new(mode, None);
    for &len in pieces {
        hasher.update(&INPUT[LEN - len..]);
        let _ = hasher.finalize();
    }
    let mut out = [0u8; BLOCK_LEN];
    hasher.finalize_xof().fill(&mut out);
}

macro_rules! hasher_harnesses {
    ($($name:ident: $pieces:expr;)*) => {
        $(mod $name {
            use super::*;
            x86_harness! {
                unwind 66,
                fn sse41() {
                    hasher_at(CPUS[1], false, &$pieces);
                }
            }
            x86_harness! {
                unwind 66,
                fn sse41_keyed() {
                    hasher_at(CPUS[1], true, &$pieces);
                }
            }
            x86_harness! {
                unwind 66,
                fn avx2() {
                    hasher_at(CPUS[2], false, &$pieces);
                }
            }
            x86_harness! {
                unwind 66,
                fn avx512_narrow() {
                    hasher_at(NARROW, false, &$pieces);
                }
            }
            x86_harness! {
                unwind 66,
                fn avx512_wide() {
                    hasher_at(WIDE, false, &$pieces);
                }
            }
        })*
    };
}

// The stage's paths and finalize's: nothing; a block (the padded first
// block, `block_root`); a block and a byte, in one piece and two; a chunk
// and a byte; the stage reaching its boundary from two pieces (a chunk
// and a byte, then the rest); and a group and a byte in one piece (the
// group to the core whole). A partial block staged (1 byte, and 63),
// alone or before a group, runs CBMC past 14 GB: one byte of the stage
// read back from inside the Hasher cost 5.9 GB at 64 bytes and 8.6 GB at
// 63, against 0.5 and 0.8 GB in a buffer of its own, and `finalize` reads
// more. `pad_block` alone verifies in the `chunk_root` harnesses, and
// those and `hasher_core` cover the kernel calls those sequences would
// make.
hasher_harnesses! {
    hasher_empty: [];
    hasher_byte: [1];
    hasher_partial_block: [BLOCK_LEN - 1];
    hasher_block_and_byte: [BLOCK_LEN + 1];
    hasher_block_then_byte: [BLOCK_LEN, 1];
    hasher_chunk_and_byte: [CHUNK_LEN + 1];
    hasher_to_boundary: [CHUNK_LEN + 1, G - CHUNK_LEN - 1];
    hasher_group_and_byte: [G + 1];
    hasher_byte_then_group: [1, G];
}
