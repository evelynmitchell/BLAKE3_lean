//! Whole chunks and a partial one in one pass, side by side (x86-64): the
//! five generated kernels of `c/blake3_partial_x86-64_unix.S` (`tools/gen_x86.py`),
//! four lanes on SSE4.1 (`partial_sse41`), eight on AVX2 (`partial_avx2`), and
//! zero-spill EVEX AVX-512F+VL kernels at four (horizontal `zmm`), eight
//! (vertical `ymm`), and sixteen (vertical `zmm`) lanes (`partial_avx512_{4,8,16}`).
//! The partial chunk takes the lane after the whole ones, its last block flagged
//! CHUNK_END at its own step, and its chaining value is the kernel's snapshot at
//! that step; so the longest chain of dependent blocks is a whole chunk's
//! sixteen, where hashing the partial chunk after the whole ones added its
//! blocks to it.

use crate::platform::Platform;
use crate::{BLOCK_LEN, CHUNK_END, CHUNK_LEN, CHUNK_START, CVWords, IV, OUT_LEN};

/// The kernels' parameter block for `W` lanes, laid out as gen_x86.py's
/// `layout` says (the test below checks the offsets): every value the
/// kernel reads per lane and per block, and its two outputs.
#[repr(C, align(64))]
pub struct Params<const W: usize> {
    msg: [*const u8; W],
    key: [[u32; W]; 8],
    iv: [[u32; W]; 4],
    rot16: [u32; W],
    rot8: [u32; W],
    ctr: [[u32; W]; 2],
    lens: [[u32; W]; 16],
    flags: [[u32; W]; 16],
    last: [u32; 16],
    h: [[u32; W]; 8],
    snap: [[u32; W]; 8],
}

/// The partial pass's stubs for the Kani harnesses (src/kani_proofs.rs),
/// here for `Params`'s fields: the contract its proof takes (prove_x86.py
/// `partial`): the partial chunk's last block 0 to 15 (`last` is 64 times
/// it), every lane's message a whole chunk; then the values it writes, any
/// Kani chooses.
#[cfg(kani)]
pub(crate) mod kani_stubs {
    use super::Params;

    unsafe fn partial<const W: usize>(params: *mut Params<W>) {
        // Sound: the wrapper hands its own `Params`, valid for the call.
        let p = unsafe { &mut *params };
        assert!(p.last[0] % 64 == 0 && p.last[0] / 64 <= 15, "partial: the last block 0 to 15");
        for &msg in &p.msg {
            // Sound: a stub's reads, which Kani checks are in bounds.
            let _ = unsafe { (msg.read_volatile(), msg.add(crate::CHUNK_LEN - 1).read_volatile()) };
        }
        p.h = kani::any();
        p.snap = kani::any();
    }

    pub(crate) unsafe extern "sysv64" fn partial4(params: *mut Params<4>) {
        // Sound: the caller's contract is the stub's own, passed on unchanged.
        unsafe { partial(params) }
    }

    pub(crate) unsafe extern "sysv64" fn partial8(params: *mut Params<8>) {
        // Sound: the caller's contract is the stub's own, passed on unchanged.
        unsafe { partial(params) }
    }

    pub(crate) unsafe extern "sysv64" fn partial16(params: *mut Params<16>) {
        // Sound: the caller's contract is the stub's own, passed on unchanged.
        unsafe { partial(params) }
    }
}

unsafe extern "sysv64" {
    fn blake3_servil_partial_sse41(params: *mut Params<4>);
    fn blake3_servil_partial_avx2(params: *mut Params<8>);
    fn blake3_servil_partial_avx512_4(params: *mut Params<4>);
    fn blake3_servil_partial_avx512_8(params: *mut Params<8>);
    fn blake3_servil_partial_avx512_16(params: *mut Params<16>);
}

/// The byte shuffle (pshufb) that rotates each 32-bit word right by `r`
/// bytes, as `W` little-endian words; each 16-byte lane of a ymm register
/// shuffles within itself, so the pattern repeats every four words.
fn rotation<const W: usize>(r: u32) -> [u32; W] {
    core::array::from_fn(|k| {
        let base = 4 * u32::from(u8::try_from(k % 4).expect("k % 4 < 4"));
        (0..4).map(|i| (base + (i + r) % 4) << (8 * i)).fold(0, |a, b| a | b)
    })
}

/// The chaining values of `whole.len()` whole chunks and one partial chunk
/// after them (1 to CHUNK_LEN - 1 bytes), at `counter` and the counters
/// after it, into `out`, `(whole.len() + 1) * OUT_LEN` bytes. Requires 1 to
/// `W - 1` whole chunks. Kept safe (using a non-generic function pointer `run`
/// so only `W` in `{4, 8, 16}` is monomorphized while `cargo-mutants` covers
/// all parameter/flag/output logic).
fn hash_chunks_with_partial<const W: usize>(
    run: fn(&mut Params<W>),
    whole: &[&[u8; CHUNK_LEN]],
    partial: &[u8],
    key: &CVWords,
    counter: u64,
    flags: u8,
    out: &mut [u8],
) {
    let n = whole.len();
    assert!((1..W).contains(&n) && (1..CHUNK_LEN).contains(&partial.len()) && out.len() >= (n + 1) * OUT_LEN);
    // The partial chunk zero-padded to a whole one, so its lane reads
    // within bounds after its last block; the lanes past it read it too.
    let mut padded = [0u8; CHUNK_LEN];
    padded[..partial.len()].copy_from_slice(partial);
    let last = partial.len().div_ceil(64) - 1;
    let last_len = u32::from(u8::try_from(partial.len() - 64 * last).expect("partial tail <= 64"));
    let flags = flags as u32;
    let mut p = Params::<W> {
        msg: [padded.as_ptr(); W],
        key: core::array::from_fn(|i| [key[i]; W]),
        iv: core::array::from_fn(|i| [IV[i]; W]),
        rot16: rotation(2),
        rot8: rotation(1),
        ctr: [
            core::array::from_fn(|j| u32::from_le_bytes((counter + j as u64).to_le_bytes()[..4].try_into().unwrap())),
            core::array::from_fn(|j| u32::from_le_bytes((counter + j as u64).to_le_bytes()[4..].try_into().unwrap())),
        ],
        lens: [[64; W]; 16],
        flags: [[flags; W]; 16],
        last: core::array::from_fn(|i| if i == 0 { 64 * u32::from(u8::try_from(last).expect("last block index < 16")) } else { 0 }),
        h: [[0; W]; 8],
        snap: [[0; W]; 8],
    };
    // Every block is whole and carries `flags`, but for three places: each
    // lane's first block starts a chunk, its sixteenth ends one, and the
    // partial lane's last block holds `last_len` bytes and ends its chunk.
    // Filled whole and patched, not entry by entry: built entry by entry,
    // the 16-by-4 tables unrolled into 20 KB of code that a cold call
    // fetches (#119).
    for lane in 0..W {
        p.flags[0][lane] |= CHUNK_START as u32;
        p.flags[15][lane] |= CHUNK_END as u32;
    }
    p.lens[last][n] = last_len;
    p.flags[last][n] |= CHUNK_END as u32;
    for (lane, chunk) in whole.iter().enumerate() {
        p.msg[lane] = chunk.as_ptr();
    }
    run(&mut p);
    for lane in 0..=n {
        let words = if lane < n { &p.h } else { &p.snap };
        for (i, word) in words.iter().enumerate() {
            out[lane * OUT_LEN + 4 * i..][..4].copy_from_slice(&word[lane].to_le_bytes());
        }
    }
}

/// The lanes of the one pass that hashes `whole` whole chunks with a
/// partial one of `partial` bytes after them, where the pass costs less
/// than the partial chunk's blocks after the whole ones:
/// - 3 whole chunks in 4 lanes on SSE4.1/AVX2, and on AVX-512 horizontal zmm
///   (all partials on wide AVX-512 such as Zen 5, > 1 block on non-wide AVX-512
///   such as Ice Lake and Zen 4);
/// - 2 whole chunks in 4 lanes on AVX-512 horizontal zmm (> 4 blocks so
///   cold-cache 2177..2304 B on Zen 4 and Ryzen 9700X stay regression-free);
/// - 6 or 7 whole chunks (or 5 with > 5 partial blocks) in 8 lanes on AVX2;
///   5..=7 whole chunks (or 4 past 13 blocks so cold-cache 4470 B on Ryzen
///   9700X and Ice Lake stays regression-free) in 8 lanes on AVX-512;
/// - 9..=15 whole chunks (all partials on wide AVX-512, > 9 blocks on non-wide
///   AVX-512) and 8 whole chunks (> 2 blocks on wide AVX-512) in 16 lanes on
///   AVX-512.
/// One whole chunk plus a partial chunk of two blocks or more is handled
/// earlier by `pair::takes`.
#[inline]
pub(crate) fn spare_lane(platform: Platform, whole: usize, partial: usize) -> Option<usize> {
    spare_lane_for(platform, crate::platform::wide_avx512(), whole, partial)
}

#[inline]
pub(crate) fn spare_lane_for(platform: Platform, wide: bool, whole: usize, partial: usize) -> Option<usize> {
    match (platform, whole) {
        (Platform::SSE41 | Platform::AVX2, 3) => Some(4),
        (Platform::AVX2, 6..=7) => Some(8),
        (Platform::AVX2, 5) if partial > 5 * BLOCK_LEN => Some(8),
        (Platform::AVX512, 2) if partial > 4 * BLOCK_LEN => Some(4),
        (Platform::AVX512, 3) if wide || partial > BLOCK_LEN => Some(4),
        (Platform::AVX512, 5..=7) => Some(8),
        (Platform::AVX512, 4) if partial > 13 * BLOCK_LEN => Some(8),
        (Platform::AVX512, 9..=15) if wide || partial > 9 * BLOCK_LEN => Some(16),
        (Platform::AVX512, 8) if wide && partial > 2 * BLOCK_LEN => Some(16),
        _ => None,
    }
}

/// Hash `whole` chunks plus a non-empty `partial` chunk in one spare-lane pass
/// when [`spare_lane`] selects one for `platform`, returning `true` if handled.
#[inline]
pub(crate) fn try_hash_chunks_with_partial(
    platform: Platform,
    whole: &[&[u8; CHUNK_LEN]],
    partial: &[u8],
    key: &CVWords,
    counter: u64,
    flags: u8,
    out: &mut [u8],
) -> bool {
    if partial.is_empty() {
        return false;
    }
    let Some(lanes) = spare_lane(platform, whole.len(), partial.len()) else {
        return false;
    };
    // Sound: `spare_lane` admits each width only on a platform whose CPU
    // supplies the matching SSE4.1, AVX2, or AVX-512F+VL instructions.
    unsafe {
        match (platform, lanes) {
            (Platform::AVX512, 4) => hash_chunks_with_partial_avx512_4(whole, partial, key, counter, flags, out),
            (Platform::AVX512, 8) => hash_chunks_with_partial_avx512_8(whole, partial, key, counter, flags, out),
            (Platform::AVX512, 16) => hash_chunks_with_partial_avx512_16(whole, partial, key, counter, flags, out),
            (Platform::SSE41 | Platform::AVX2, 4) => hash_chunks_with_partial_sse41(whole, partial, key, counter, flags, out),
            (Platform::AVX2, 8) => hash_chunks_with_partial_avx2(whole, partial, key, counter, flags, out),
            _ => unreachable!("spare_lane returned unexpected ({platform:?}, {lanes})"),
        }
    }
    true
}

/// Record and invoke the same partial-chunk assembly kernel pointer so
/// `ran_kernel` cannot drift from the symbol actually executed.
#[inline(always)]
unsafe fn invoke_partial<const W: usize>(kernel: unsafe extern "sysv64" fn(*mut Params<W>), p: &mut Params<W>) {
    crate::ran_kernel(kernel as *const ());
    // Sound: caller guarantees CPU support for `kernel` and initialized `p`.
    unsafe { kernel(p) };
}

/// [`hash_chunks_with_partial`] on four lanes: 1 to 3 whole chunks.
/// Unsafe: the CPU must have SSE4.1.
#[inline(never)]
pub unsafe fn hash_chunks_with_partial_sse41(whole: &[&[u8; CHUNK_LEN]], partial: &[u8], key: &CVWords, counter: u64, flags: u8, out: &mut [u8]) {
    hash_chunks_with_partial::<4>(
        |p| {
            // Sound: caller guarantees SSE4.1 support; `hash_chunks_with_partial` initialized all lane pointers.
            unsafe { invoke_partial(blake3_servil_partial_sse41, p) }
        },
        whole,
        partial,
        key,
        counter,
        flags,
        out,
    )
}

/// [`hash_chunks_with_partial`] on eight lanes: 1 to 7 whole chunks.
/// Unsafe: the CPU must have AVX2.
#[inline(never)]
pub unsafe fn hash_chunks_with_partial_avx2(whole: &[&[u8; CHUNK_LEN]], partial: &[u8], key: &CVWords, counter: u64, flags: u8, out: &mut [u8]) {
    hash_chunks_with_partial::<8>(
        |p| {
            // Sound: caller guarantees AVX2 support; `hash_chunks_with_partial` initialized all lane pointers.
            unsafe { invoke_partial(blake3_servil_partial_avx2, p) }
        },
        whole,
        partial,
        key,
        counter,
        flags,
        out,
    )
}

/// [`hash_chunks_with_partial`] on four EVEX AVX-512VL lanes: 1 to 3 whole chunks.
/// Unsafe: the CPU must have AVX-512F and AVX-512VL.
#[inline(never)]
pub unsafe fn hash_chunks_with_partial_avx512_4(whole: &[&[u8; CHUNK_LEN]], partial: &[u8], key: &CVWords, counter: u64, flags: u8, out: &mut [u8]) {
    hash_chunks_with_partial::<4>(
        |p| {
            // Sound: caller guarantees AVX-512F+VL support; `hash_chunks_with_partial` initialized all lane pointers.
            unsafe { invoke_partial(blake3_servil_partial_avx512_4, p) }
        },
        whole,
        partial,
        key,
        counter,
        flags,
        out,
    )
}

/// [`hash_chunks_with_partial`] on eight EVEX AVX-512VL lanes: 1 to 7 whole chunks.
/// Unsafe: the CPU must have AVX-512F and AVX-512VL.
#[inline(never)]
pub unsafe fn hash_chunks_with_partial_avx512_8(whole: &[&[u8; CHUNK_LEN]], partial: &[u8], key: &CVWords, counter: u64, flags: u8, out: &mut [u8]) {
    hash_chunks_with_partial::<8>(
        |p| {
            // Sound: caller guarantees AVX-512F+VL support; `hash_chunks_with_partial` initialized all lane pointers.
            unsafe { invoke_partial(blake3_servil_partial_avx512_8, p) }
        },
        whole,
        partial,
        key,
        counter,
        flags,
        out,
    )
}

/// [`hash_chunks_with_partial`] on sixteen EVEX AVX-512F lanes: 1 to 15 whole chunks.
/// Unsafe: the CPU must have AVX-512F and AVX-512VL.
#[inline(never)]
pub unsafe fn hash_chunks_with_partial_avx512_16(whole: &[&[u8; CHUNK_LEN]], partial: &[u8], key: &CVWords, counter: u64, flags: u8, out: &mut [u8]) {
    hash_chunks_with_partial::<16>(
        |p| {
            // Sound: caller guarantees AVX-512F+VL support; `hash_chunks_with_partial` initialized all lane pointers.
            unsafe { invoke_partial(blake3_servil_partial_avx512_16, p) }
        },
        whole,
        partial,
        key,
        counter,
        flags,
        out,
    )
}

/// Exported entry point of the 4-lane SSE4.1 partial-chunk kernel for tests
/// checking non-AVX-512 `compress_chunks_parallel` dispatch.
#[cfg(test)]
pub(crate) fn entry_sse41() -> *const () {
    blake3_servil_partial_sse41 as *const ()
}

#[cfg(test)]
pub(crate) fn entries_avx512() -> [(&'static str, *const ()); 3] {
    [
        ("partial_avx512_4", blake3_servil_partial_avx512_4 as *const ()),
        ("partial_avx512_8", blake3_servil_partial_avx512_8 as *const ()),
        ("partial_avx512_16", blake3_servil_partial_avx512_16 as *const ()),
    ]
}

/// Exported entry point of the 8-lane AVX2 partial-chunk kernel for tests
/// checking exact partial-kernel dispatch boundaries (#557).
#[cfg(test)]
pub(crate) fn entry_avx2() -> *const () {
    blake3_servil_partial_avx2 as *const ()
}

/// Compile-time check that `Params<W>` matches `gen_x86.py`'s exact field
/// offsets and alignment for all three instantiated widths (4, 8, 16) so
/// layout drift fails every build before any assembly kernel can run.
macro_rules! assert_params_layout {
    ($w:expr) => {{
        const W: usize = $w;
        const V: usize = 4 * W;
        assert!(core::mem::align_of::<Params<W>>() == 64);
        assert!(core::mem::offset_of!(Params<W>, msg) == 0);
        assert!(core::mem::offset_of!(Params<W>, key) == 8 * W);
        assert!(core::mem::offset_of!(Params<W>, iv) == 8 * W + 8 * V);
        assert!(core::mem::offset_of!(Params<W>, rot16) == 8 * W + 12 * V);
        assert!(core::mem::offset_of!(Params<W>, rot8) == 8 * W + 13 * V);
        assert!(core::mem::offset_of!(Params<W>, ctr) == 8 * W + 14 * V);
        assert!(core::mem::offset_of!(Params<W>, lens) == 8 * W + 16 * V);
        assert!(core::mem::offset_of!(Params<W>, flags) == 8 * W + 32 * V);
        assert!(core::mem::offset_of!(Params<W>, last) == 8 * W + 48 * V);
        assert!(core::mem::offset_of!(Params<W>, h) == 8 * W + 48 * V + 64);
        assert!(core::mem::offset_of!(Params<W>, snap) == 8 * W + 56 * V + 64);
    }};
}

const _: () = {
    assert_params_layout!(4);
    assert_params_layout!(8);
    assert_params_layout!(16);
};

#[cfg(test)]
mod test {
    use super::*;

    /// The compile-time `assert_params_layout!` checks above enforce
    /// `Params<4/8/16>` at every build; keep a unit test exercising them too.
    #[test]
    fn test_params_layout_is_the_generators() {
        assert_params_layout!(4);
        assert_params_layout!(8);
        assert_params_layout!(16);
    }

    /// Every count of whole chunks each kernel takes, with partial chunks
    /// of every block count (one byte and whole) and at a counter whose low
    /// word carries, against the portable chunk values.
    #[test]
    fn test_partial_kernels_against_portable() {
        let mut input = [0u8; 16 * CHUNK_LEN];
        crate::test::paint_test_input(&mut input);
        let kernels: &[(usize, unsafe fn(&[&[u8; CHUNK_LEN]], &[u8], &CVWords, u64, u8, &mut [u8]), bool)] = &[
            (4, hash_chunks_with_partial_sse41, crate::platform::sse41_detected()),
            (8, hash_chunks_with_partial_avx2, crate::platform::avx2_detected()),
            (4, hash_chunks_with_partial_avx512_4, crate::platform::avx512_detected()),
            (8, hash_chunks_with_partial_avx512_8, crate::platform::avx512_detected()),
            (16, hash_chunks_with_partial_avx512_16, crate::platform::avx512_detected()),
        ];
        for &(w, kernel, present) in kernels {
            if !present {
                continue;
            }
            for whole in 1..w {
                for blocks in 1..=16 {
                    for partial in [64 * blocks - 63, 64 * blocks] {
                        if partial >= CHUNK_LEN {
                            continue;
                        }
                        for counter in [0, (1 << 32) - 2] {
                            let chunks: std::vec::Vec<&[u8; CHUNK_LEN]> = input.chunks_exact(CHUNK_LEN).take(whole).map(|c| c.try_into().unwrap()).collect();
                            let rest = &input[whole * CHUNK_LEN..][..partial];
                            let mut out = [0u8; 16 * OUT_LEN];
                            // Sound: the CPU has the kernel's instructions.
                            unsafe { kernel(&chunks, rest, crate::IV, counter, crate::KEYED_HASH, &mut out) };
                            for (i, chunk) in input[..whole * CHUNK_LEN + partial].chunks(CHUNK_LEN).enumerate() {
                                let mut state = crate::ChunkState::new(crate::IV, counter + i as u64, crate::KEYED_HASH, crate::platform::Platform::SSE41);
                                state.update(chunk);
                                assert_eq!(
                                    &out[i * OUT_LEN..][..OUT_LEN],
                                    &state.output().chaining_value(),
                                    "{w} lanes: {whole} whole, {partial} B partial, counter {counter}, chunk {i}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}
