//! `hash_many` for AArch64, built from the kernels in
//! c/blake3_neon_hybrid_aarch64.S: on Apple's cores the table below, on
//! other cores with the SHA-3 extension `OTHER_PLANS`, without it the
//! scalar and quad kernels alone (`PLAIN_PLANS`).
//!
//! Each kernel hashes a fixed number of inputs given as a pointer table. Chunk
//! kernels (`k<n>`) take whole 1024-byte chunks with a counter that
//! increments per chunk; parent kernels (`p<n>`) take 64-byte blocks with
//! one shared counter. This wrapper splits an input count into kernel calls
//! that keep the integer and vector units busy together:
//!
//! | inputs | chunk kernels | parent kernels |
//! |--------|---------------|----------------|
//! | 1      | k1            | k1             |
//! | 2      | k2            | p2             |
//! | 3      | k3            | p3             |
//! | 4      | k4            | p4             |
//! | 5      | k5            | p5             |
//! | 6      | k6            | p3 + p3        |
//! | 7      | k7            | p7             |
//! | 8      | k8            | p8             |
//! | 9      | k9            | p9             |
//! | 10     | k10           | p7 + p3        |
//! | 11     | k8 + k3       | p9 + p2        |
//! | 12     | k9 + k3       | p9 + p3        |
//! | 13     | k10 + k3      | p9 + p4        |
//! | 14     | k10 + k4      | p9 + p5        |
//! | 15     | k10 + k5      | p8 + p7        |
//! | 16     | k10 + k6      | p8 + p8        |
//!
//! Longer input lists are hashed sixteen at a time. k10 is the fastest
//! kernel per chunk (two scalar chunks beside eight NEON ones: 0.21 ns/B
//! on a two-CPU SME2 VM against k8's 0.26 and k4's 0.29), so counts
//! from 13 up lead with it, and `Platform::NEON` reports a degree of 16 so
//! the tree walk hands over sixteen chunks at a time (0.23 ns/B in bulk,
//! against 0.29 at a degree of four).
//!
//! Plans are judged on an M4 Max P-core, its E-core, and the VM together.
//! Seven chunks on k7 and twelve on k9 + k3 beat k4 + k3 and k8 + k4 on all
//! three (cycles per byte P / E: 1.00 / 1.51 against 1.19 / 2.08, and
//! 1.02 / 1.52 against 1.10 / 1.89). E-cores have fewer integer units, so
//! kernels with two scalar chunks (k4, k6, k10) run twice the P-core's
//! cycles there, the others 1.1 to 1.6 times. k8 is two scalar chunks
//! beside a quad and a pair, the user's choice over two quads: 18% fewer
//! cycles on a P-core (7180 against 8718 for eight chunks), 6.5% more on an
//! E-core (14170 against 13310).
//!
//! p4 is two scalar blocks beside a pair, as k4 is for chunks: four
//! one-block messages 20.3 ns/msg against two pairs' 23.2 on an M4 Max
//! P-core (348 cycles per call against 395; jobs 382-389), 14% faster on
//! the VM; 30% more cycles on an E-core (720 per call against 555; jobs
//! 396-399), a cost Zooko accepted for top speed where most work runs.
//! One quad was 14% slower on the VM.
//!
//! The scalar kernel also serves every single-chunk job: `hash_chunk` runs
//! a whole input of one chunk or less, root compression included, in one
//! call; `compress_blocks` is `ChunkState::update`'s inner loop; and
//! `compress_in_place` is one compression of any block length, which the
//! incremental `Hasher` uses for chunk finalization, parent nodes, and the
//! root. Every AArch64 core runs the scalar kernel, so those need no
//! feature check.

use crate::{BLOCK_LEN, CHUNK_LEN, CVWords, IncrementCounter, OUT_LEN};

/// The kernels live in c/blake3_neon_hybrid_aarch64.S. Every one has the
/// signature `(base, blocks, key, counter, packed_flags, out)`; the contract
/// is in that file's header. `packed_flags` is
/// `flags | flags_start << 8 | flags_end << 16 | last_len << 24`.
mod asm {
    unsafe extern "C" {
        /// k1 entered with the input pointer itself in place of a table,
        /// and the address of the last block as a seventh argument: blocks
        /// 0..blocks-1 come from `input`, the last from `last`.
        pub fn blake3_servil_hybrid_c1(input: *const u8, blocks: u64, key: *const u32, counter: u64, packed_flags: u64, out: *mut u8, last: *const u8);
        pub fn blake3_servil_hybrid_k1(inputs: *const *const u8, blocks: u64, key: *const u32, counter: u64, packed_flags: u64, out: *mut u8);
        pub fn blake3_servil_hybrid_k2(inputs: *const *const u8, blocks: u64, key: *const u32, counter: u64, packed_flags: u64, out: *mut u8);
        pub fn blake3_servil_hybrid_k3(inputs: *const *const u8, blocks: u64, key: *const u32, counter: u64, packed_flags: u64, out: *mut u8);
        pub fn blake3_servil_hybrid_k4(inputs: *const *const u8, blocks: u64, key: *const u32, counter: u64, packed_flags: u64, out: *mut u8);
        pub fn blake3_servil_hybrid_k5(inputs: *const *const u8, blocks: u64, key: *const u32, counter: u64, packed_flags: u64, out: *mut u8);
        pub fn blake3_servil_hybrid_k6(inputs: *const *const u8, blocks: u64, key: *const u32, counter: u64, packed_flags: u64, out: *mut u8);
        pub fn blake3_servil_hybrid_k7(inputs: *const *const u8, blocks: u64, key: *const u32, counter: u64, packed_flags: u64, out: *mut u8);
        pub fn blake3_servil_hybrid_k8(inputs: *const *const u8, blocks: u64, key: *const u32, counter: u64, packed_flags: u64, out: *mut u8);
        pub fn blake3_servil_hybrid_k9(inputs: *const *const u8, blocks: u64, key: *const u32, counter: u64, packed_flags: u64, out: *mut u8);
        pub fn blake3_servil_hybrid_k10(inputs: *const *const u8, blocks: u64, key: *const u32, counter: u64, packed_flags: u64, out: *mut u8);
        /// q<n>: n whole chunks and a partial chunk, `n + 1` inputs. The
        /// partial chunk is the last input, read as `blocks` whole blocks
        /// (zero-padded), its final block recording `last_len` bytes;
        /// `partial` is `blocks | last_len << 8`.
        pub fn blake3_servil_hybrid_q1(inputs: *const *const u8, blocks: u64, key: *const u32, counter: u64, packed_flags: u64, out: *mut u8, partial: u64);
        pub fn blake3_servil_hybrid_q2(inputs: *const *const u8, blocks: u64, key: *const u32, counter: u64, packed_flags: u64, out: *mut u8, partial: u64);
        pub fn blake3_servil_hybrid_q3(inputs: *const *const u8, blocks: u64, key: *const u32, counter: u64, packed_flags: u64, out: *mut u8, partial: u64);
        pub fn blake3_servil_hybrid_q4(inputs: *const *const u8, blocks: u64, key: *const u32, counter: u64, packed_flags: u64, out: *mut u8, partial: u64);
        pub fn blake3_servil_hybrid_q7(inputs: *const *const u8, blocks: u64, key: *const u32, counter: u64, packed_flags: u64, out: *mut u8, partial: u64);
        pub fn blake3_servil_hybrid_q5(inputs: *const *const u8, blocks: u64, key: *const u32, counter: u64, packed_flags: u64, out: *mut u8, partial: u64);
        pub fn blake3_servil_hybrid_q6(inputs: *const *const u8, blocks: u64, key: *const u32, counter: u64, packed_flags: u64, out: *mut u8, partial: u64);
        pub fn blake3_servil_hybrid_q8(inputs: *const *const u8, blocks: u64, key: *const u32, counter: u64, packed_flags: u64, out: *mut u8, partial: u64);
        pub fn blake3_servil_hybrid_q9(inputs: *const *const u8, blocks: u64, key: *const u32, counter: u64, packed_flags: u64, out: *mut u8, partial: u64);
        pub fn blake3_servil_hybrid_p2(inputs: *const *const u8, blocks: u64, key: *const u32, counter: u64, packed_flags: u64, out: *mut u8);
        pub fn blake3_servil_hybrid_p3(inputs: *const *const u8, blocks: u64, key: *const u32, counter: u64, packed_flags: u64, out: *mut u8);
        pub fn blake3_servil_hybrid_p5(inputs: *const *const u8, blocks: u64, key: *const u32, counter: u64, packed_flags: u64, out: *mut u8);
        pub fn blake3_servil_hybrid_p7(inputs: *const *const u8, blocks: u64, key: *const u32, counter: u64, packed_flags: u64, out: *mut u8);
        pub fn blake3_servil_hybrid_p9(inputs: *const *const u8, blocks: u64, key: *const u32, counter: u64, packed_flags: u64, out: *mut u8);
        pub fn blake3_servil_hybrid_p4(inputs: *const *const u8, blocks: u64, key: *const u32, counter: u64, packed_flags: u64, out: *mut u8);
        pub fn blake3_servil_hybrid_p8(inputs: *const *const u8, blocks: u64, key: *const u32, counter: u64, packed_flags: u64, out: *mut u8);
    }
    // l<n>: p<n> with each lane's last block read from `lasts[i]` and
    // recording `lens[i]` bytes (0..=64), in place of its input's last
    // block and the packed length (#247). The only production caller of
    // `hash_last_lanes` is the std-only `each` module; its direct lane
    // test also requires `std`.
    #[cfg(feature = "std")]
    unsafe extern "C" {
        pub fn blake3_servil_hybrid_l2(
            inputs: *const *const u8,
            blocks: u64,
            key: *const u32,
            counter: u64,
            packed_flags: u64,
            out: *mut u8,
            lens: *const u32,
            lasts: *const *const u8,
        );
        pub fn blake3_servil_hybrid_l3(
            inputs: *const *const u8,
            blocks: u64,
            key: *const u32,
            counter: u64,
            packed_flags: u64,
            out: *mut u8,
            lens: *const u32,
            lasts: *const *const u8,
        );
        pub fn blake3_servil_hybrid_l4(
            inputs: *const *const u8,
            blocks: u64,
            key: *const u32,
            counter: u64,
            packed_flags: u64,
            out: *mut u8,
            lens: *const u32,
            lasts: *const *const u8,
        );
        pub fn blake3_servil_hybrid_l5(
            inputs: *const *const u8,
            blocks: u64,
            key: *const u32,
            counter: u64,
            packed_flags: u64,
            out: *mut u8,
            lens: *const u32,
            lasts: *const *const u8,
        );
        pub fn blake3_servil_hybrid_l7(
            inputs: *const *const u8,
            blocks: u64,
            key: *const u32,
            counter: u64,
            packed_flags: u64,
            out: *mut u8,
            lens: *const u32,
            lasts: *const *const u8,
        );
        pub fn blake3_servil_hybrid_l8(
            inputs: *const *const u8,
            blocks: u64,
            key: *const u32,
            counter: u64,
            packed_flags: u64,
            out: *mut u8,
            lens: *const u32,
            lasts: *const *const u8,
        );
        pub fn blake3_servil_hybrid_l9(
            inputs: *const *const u8,
            blocks: u64,
            key: *const u32,
            counter: u64,
            packed_flags: u64,
            out: *mut u8,
            lens: *const u32,
            lasts: *const *const u8,
        );
    }
    /// The kernels on scalars and quads alone, which need no SHA-3.
    macro_rules! plain {
        ($($name:ident),*) => {
            unsafe extern "C" {
                $(pub fn $name(inputs: *const *const u8, blocks: u64, key: *const u32, counter: u64, packed_flags: u64, out: *mut u8);)*
            }
        };
    }
    plain!(blake3_servil_hybrid_kn2, blake3_servil_hybrid_kn4, blake3_servil_hybrid_kn5, blake3_servil_hybrid_kn6, blake3_servil_hybrid_kn8);
    plain!(blake3_servil_hybrid_pn2, blake3_servil_hybrid_pn4, blake3_servil_hybrid_pn5, blake3_servil_hybrid_pn6, blake3_servil_hybrid_pn10);
    // Extended output, one, four and eight blocks: (table, 1, cv, counter,
    // packed, out), 64 bytes a block.
    plain!(blake3_servil_hybrid_x1, blake3_servil_hybrid_x4, blake3_servil_hybrid_x8);
}

/// Fill `out`'s whole groups of four 64-byte blocks with extended output
/// (block i: `block` compressed from `cv` at `counter + i` with `flags` and
/// `block_len`, both halves of the state), eight blocks a call where they
/// fit (x8), then four (x4); the bytes filled, a multiple of 256. Every
/// AArch64 CPU runs them (quads, which need no SHA-3).
pub fn xof_many(cv: &CVWords, block: &[u8; BLOCK_LEN], block_len: u8, mut counter: u64, flags: u8, out: &mut [u8]) -> usize {
    let table = [block.as_ptr(); 8];
    let packed = flags as u64 | (block_len as u64) << 24;
    let mut done = 0;
    while out.len() - done >= 4 * BLOCK_LEN {
        let (kernel, blocks): (Kernel, usize) =
            if out.len() - done >= 8 * BLOCK_LEN { (asm::blake3_servil_hybrid_x8, 8) } else { (asm::blake3_servil_hybrid_x4, 4) };
        crate::ran_kernel(kernel as *const ());
        // Sound: every table entry points at the 64-byte block; the kernel
        // writes 64 bytes a block within `out[done..]`.
        unsafe { kernel(table.as_ptr(), 1, cv.as_ptr(), counter, packed, out[done..].as_mut_ptr()) };
        counter = counter.wrapping_add(blocks as u64);
        done += blocks * BLOCK_LEN;
    }
    done
}

/// One block of extended output, block `counter`, on the integer units
/// (x1). The four-lane x4 costs about two compressions on the M4's cores
/// and the VM's: one block of output through it took 2.1 times the
/// portable compression's time, and through x1 0.97 (VM, BLAKE3 #190).
pub fn xof_block(cv: &CVWords, block: &[u8; BLOCK_LEN], block_len: u8, counter: u64, flags: u8) -> [u8; BLOCK_LEN] {
    let mut out = [0u8; BLOCK_LEN];
    let table = [block.as_ptr()];
    let packed = flags as u64 | (block_len as u64) << 24;
    crate::ran_kernel(asm::blake3_servil_hybrid_x1 as *const ());
    // Sound: the table's one entry points at the 64-byte block; the kernel
    // writes the block's 64 bytes of output to `out`.
    unsafe { asm::blake3_servil_hybrid_x1(table.as_ptr(), 1, cv.as_ptr(), counter, packed, out.as_mut_ptr()) };
    out
}

/// The last one to three blocks of extended output into `out`, from block
/// `counter`: one or two blocks on x1, three on x4 (its fourth discarded),
/// which takes about the time of two x1 calls.
pub fn xof_tail(cv: &CVWords, block: &[u8; BLOCK_LEN], block_len: u8, counter: u64, flags: u8, out: &mut [u8]) {
    assert!(out.len() < 4 * BLOCK_LEN && out.len() % BLOCK_LEN == 0, "a tail of one to three blocks");
    if out.len() == 3 * BLOCK_LEN {
        let mut four = [0u8; 4 * BLOCK_LEN];
        xof_many(cv, block, block_len, counter, flags, &mut four);
        out.copy_from_slice(&four[..out.len()]);
        return;
    }
    for (i, out) in out.chunks_exact_mut(BLOCK_LEN).enumerate() {
        out.copy_from_slice(&xof_block(cv, block, block_len, counter.wrapping_add(i as u64), flags));
    }
}

/// Every kernel shares one signature: `(inputs, blocks, key, counter,
/// packed_flags, out)`. See the contract in that file.
type Kernel = unsafe extern "C" fn(*const *const u8, u64, *const u32, u64, u64, *mut u8);

/// Most inputs one `hash_many` call hands to the kernels at once.
const GROUP: usize = 16;

/// Chunk kernel per exact input count.
const CHUNK_KERNELS: [Option<Kernel>; 11] = [
    None,
    Some(asm::blake3_servil_hybrid_k1),
    Some(asm::blake3_servil_hybrid_k2),
    Some(asm::blake3_servil_hybrid_k3),
    Some(asm::blake3_servil_hybrid_k4),
    Some(asm::blake3_servil_hybrid_k5),
    Some(asm::blake3_servil_hybrid_k6),
    Some(asm::blake3_servil_hybrid_k7),
    Some(asm::blake3_servil_hybrid_k8),
    Some(asm::blake3_servil_hybrid_k9),
    Some(asm::blake3_servil_hybrid_k10),
];

/// Kernel sizes per chunk count 1..=16, largest first. Each count's plan is
/// the one with the smallest worst ratio to the best plan across a P-core,
/// an E-core and the VM, except 4 and 8 chunks, where Zooko chose P-core
/// speed (k4, k8, with two scalar lanes). Ten whole chunks keep one k10 call
/// and the partial chunk after it (every split cost more); one whole chunk
/// with a partial one uses q1 from five partial blocks (below that P-cores
/// lost up to 14%).
const CHUNK_PLANS: [&[usize]; 17] =
    [&[], &[1], &[2], &[3], &[4], &[5], &[6], &[7], &[8], &[9], &[10], &[8, 3], &[9, 3], &[10, 3], &[10, 4], &[10, 5], &[10, 6]];

/// Parent kernel per exact input count on SHA-3 cores. Zero-spill sequential
/// scalars (#523) let `pn10` (8+2) win without extra stack spills; 6 single-block
/// messages stay on `[3, 3]` (`p3 + p3` uses SHA-3 `eor3` with independent
/// registers, whereas `pn6` serialized its two scalar lanes on Apple M6 and
/// slowed `ManyMessages|6` by +55.6%). `pn6` stays active in `PLAIN` (no SHA-3).
const PARENT_KERNELS: [Option<Kernel>; 11] = [
    None,
    Some(asm::blake3_servil_hybrid_k1),
    Some(asm::blake3_servil_hybrid_p2),
    Some(asm::blake3_servil_hybrid_p3),
    Some(asm::blake3_servil_hybrid_p4),
    Some(asm::blake3_servil_hybrid_p5),
    None,
    Some(asm::blake3_servil_hybrid_p7),
    Some(asm::blake3_servil_hybrid_p8),
    Some(asm::blake3_servil_hybrid_p9),
    Some(asm::blake3_servil_hybrid_pn10),
];

/// The l kernels (#247), per exact input count, beside the parent plans
/// they share: a lone item runs c1, which takes its last block apart too.
#[cfg(feature = "std")]
type LastKernel = unsafe extern "C" fn(*const *const u8, u64, *const u32, u64, u64, *mut u8, *const u32, *const *const u8);
#[cfg(feature = "std")]
const LAST_KERNELS: [Option<LastKernel>; 10] = [
    None,
    None,
    Some(asm::blake3_servil_hybrid_l2),
    Some(asm::blake3_servil_hybrid_l3),
    Some(asm::blake3_servil_hybrid_l4),
    Some(asm::blake3_servil_hybrid_l5),
    None,
    Some(asm::blake3_servil_hybrid_l7),
    Some(asm::blake3_servil_hybrid_l8),
    Some(asm::blake3_servil_hybrid_l9),
];

/// Kernel sizes per parent count 1..=16 on SHA-3 cores. p3, p5, p7, and p9
/// hash one block on the integer units beside the NEON ones; pn10 (8+2) adds
/// two zero-spill sequential scalar lanes (#523) without extra stack spills,
/// so counts 10 and 12..=16 dispatch pn10 while 6 keeps `[3, 3]` (p3 + p3,
/// SHA-3 `eor3` with independent registers) and 16 uses `[10, 3, 3]`.
const PARENT_PLANS: [&[usize]; 17] =
    [&[], &[1], &[2], &[3], &[4], &[5], &[3, 3], &[7], &[8], &[9], &[10], &[9, 2], &[10, 2], &[10, 3], &[10, 4], &[10, 5], &[10, 3, 3]];

/// Kernel sizes for the `l` kernels (`l2..l9`, which have no `l6` or `l10`).
#[cfg(feature = "std")]
const LAST_PLANS: [&[usize]; 17] =
    [&[], &[1], &[2], &[3], &[4], &[5], &[3, 3], &[7], &[8], &[9], &[7, 3], &[9, 2], &[9, 3], &[9, 4], &[9, 5], &[8, 7], &[8, 8]];

/// The kernels without SHA-3 per exact input count: scalars and quads
/// alone (k1, k9, k10, p8, and p9 among them).
const PLAIN_CHUNK_KERNELS: [Option<Kernel>; 11] = [
    None,
    Some(asm::blake3_servil_hybrid_k1),
    Some(asm::blake3_servil_hybrid_kn2),
    None,
    Some(asm::blake3_servil_hybrid_kn4),
    Some(asm::blake3_servil_hybrid_kn5),
    Some(asm::blake3_servil_hybrid_kn6),
    None,
    Some(asm::blake3_servil_hybrid_kn8),
    Some(asm::blake3_servil_hybrid_k9),
    Some(asm::blake3_servil_hybrid_k10),
];

const PLAIN_PARENT_KERNELS: [Option<Kernel>; 11] = [
    None,
    Some(asm::blake3_servil_hybrid_k1),
    Some(asm::blake3_servil_hybrid_pn2),
    None,
    Some(asm::blake3_servil_hybrid_pn4),
    Some(asm::blake3_servil_hybrid_pn5),
    Some(asm::blake3_servil_hybrid_pn6),
    None,
    Some(asm::blake3_servil_hybrid_p8),
    Some(asm::blake3_servil_hybrid_p9),
    Some(asm::blake3_servil_hybrid_pn10),
];

/// Kernel sizes per count 1..=16 without SHA-3, chunks and parents alike:
/// 3 and 7 run a kernel and k1 after it.
const PLAIN_PLANS: [&[usize]; 17] =
    [&[], &[1], &[2], &[2, 1], &[4], &[5], &[6], &[6, 1], &[8], &[9], &[10], &[10, 1], &[10, 2], &[9, 4], &[10, 4], &[10, 5], &[10, 6]];

/// A set of kernels and the plans that compose them, for chunks and for
/// parents: one with SHA-3, one without.
struct Family {
    chunk_plans: &'static [&'static [usize]; 17],
    chunk_kernels: &'static [Option<Kernel>],
    parent_plans: &'static [&'static [usize]; 17],
    parent_kernels: &'static [Option<Kernel>],
}

static WITH_SHA3: Family = Family { chunk_plans: &CHUNK_PLANS, chunk_kernels: &CHUNK_KERNELS, parent_plans: &PARENT_PLANS, parent_kernels: &PARENT_KERNELS };
static PLAIN: Family =
    Family { chunk_plans: &PLAIN_PLANS, chunk_kernels: &PLAIN_CHUNK_KERNELS, parent_plans: &PLAIN_PLANS, parent_kernels: &PLAIN_PARENT_KERNELS };

/// The kernels of a core with SHA-3 that is not Apple's, per exact input
/// count: the pair alone and beside one scalar, the quad alone and beside
/// one scalar.
const OTHER_CHUNK_KERNELS: [Option<Kernel>; 6] = [
    None,
    Some(asm::blake3_servil_hybrid_k1),
    Some(asm::blake3_servil_hybrid_k2),
    Some(asm::blake3_servil_hybrid_k3),
    Some(asm::blake3_servil_hybrid_kn4),
    Some(asm::blake3_servil_hybrid_kn5),
];

/// Kernel sizes per chunk count 1..=16 on a core with SHA-3 that is not
/// Apple's: measured on an AmpereOne (Ampere-1a, a
/// 4-CPU VM), the one such core we have. It runs about as many
/// instructions a cycle whatever they are, so what counts is instructions
/// a byte: a quad's G is 18 instructions for four chunks, a scalar's 16
/// for one, and one scalar chunk beside a quad is the most that pays
/// (kn5 0.61 ns/B; kn6, with two, 0.75; k10, two scalars and two quads,
/// 0.82). Apple's plans ran there at 0.84 ns/B in bulk, these at 0.61
/// (official BLAKE3's NEON: 0.68); every count's plan is the fastest of
/// all its splits into four kernels or fewer (#395). Parents keep
/// Apple's plans and kernels: in a tree they read level under five plans
/// tried, and a batch of 32 short messages, which is all parent kernels,
/// read 13% slower under these plans than under Apple's (bench-hashes,
/// 64 pairs). Other makers' cores (Arm's Neoverse) are unmeasured and
/// take these plans: they too are narrower than Apple's.
const OTHER_PLANS: [&[usize]; 17] =
    [&[], &[1], &[2], &[3], &[4], &[5], &[3, 3], &[5, 2], &[5, 3], &[5, 4], &[5, 5], &[5, 3, 3], &[5, 5, 2], &[5, 5, 3], &[5, 5, 4], &[5, 5, 5], &[5, 5, 3, 3]];

static OTHER: Family = Family { chunk_plans: &OTHER_PLANS, chunk_kernels: &OTHER_CHUNK_KERNELS, parent_plans: &PARENT_PLANS, parent_kernels: &PARENT_KERNELS };

/// This CPU's family: without SHA-3 the scalars and quads; with it,
/// Apple's cores the plans measured on them, and other cores theirs.
fn family() -> &'static Family {
    if !sha3_detected() {
        &PLAIN
    } else if apple_cores() {
        &WITH_SHA3
    } else {
        &OTHER
    }
}

#[cfg(feature = "std")]
/// Where each kernel's code ends (labels the generator puts after each).
mod ends {
    unsafe extern "C" {
        pub static blake3_servil_hybrid_p2_end: u8;
        pub static blake3_servil_hybrid_p3_end: u8;
        pub static blake3_servil_hybrid_p4_end: u8;
        pub static blake3_servil_hybrid_p5_end: u8;
        pub static blake3_servil_hybrid_p7_end: u8;
        pub static blake3_servil_hybrid_p8_end: u8;
        pub static blake3_servil_hybrid_p9_end: u8;
        pub static blake3_servil_hybrid_pn10_end: u8;
        pub static blake3_servil_hybrid_k1_end: u8;
        pub static blake3_servil_hybrid_k2_end: u8;
        pub static blake3_servil_hybrid_k3_end: u8;
        pub static blake3_servil_hybrid_k4_end: u8;
        pub static blake3_servil_hybrid_k5_end: u8;
        pub static blake3_servil_hybrid_k6_end: u8;
        pub static blake3_servil_hybrid_k7_end: u8;
        pub static blake3_servil_hybrid_k8_end: u8;
        pub static blake3_servil_hybrid_k9_end: u8;
        pub static blake3_servil_hybrid_k10_end: u8;
        pub static blake3_servil_hybrid_kn4_end: u8;
        pub static blake3_servil_hybrid_kn5_end: u8;
        pub static blake3_servil_hybrid_q1_end: u8;
        pub static blake3_servil_hybrid_q2_end: u8;
        pub static blake3_servil_hybrid_q3_end: u8;
        pub static blake3_servil_hybrid_q4_end: u8;
        pub static blake3_servil_hybrid_q5_end: u8;
        pub static blake3_servil_hybrid_q6_end: u8;
        pub static blake3_servil_hybrid_q7_end: u8;
        pub static blake3_servil_hybrid_q8_end: u8;
        pub static blake3_servil_hybrid_q9_end: u8;
    }
}

#[cfg(feature = "std")]
/// The code of the chunk kernel for `n` whole chunks (1 to 10), and of
/// the q kernel for `n` whole chunks and a partial one (1 to 9): start
/// and end addresses.
fn chunk_code(n: usize, partial: bool) -> (usize, usize) {
    if !apple_cores() && !partial && (4..=5).contains(&n) {
        return other_code(n);
    }
    macro_rules! code {
        ($kernel:ident, $end:ident) => {
            (asm::$kernel as *const () as usize, &raw const ends::$end as usize)
        };
    }
    match (n, partial) {
        (1, false) => code!(blake3_servil_hybrid_k1, blake3_servil_hybrid_k1_end),
        (2, false) => code!(blake3_servil_hybrid_k2, blake3_servil_hybrid_k2_end),
        (3, false) => code!(blake3_servil_hybrid_k3, blake3_servil_hybrid_k3_end),
        (4, false) => code!(blake3_servil_hybrid_k4, blake3_servil_hybrid_k4_end),
        (5, false) => code!(blake3_servil_hybrid_k5, blake3_servil_hybrid_k5_end),
        (6, false) => code!(blake3_servil_hybrid_k6, blake3_servil_hybrid_k6_end),
        (7, false) => code!(blake3_servil_hybrid_k7, blake3_servil_hybrid_k7_end),
        (8, false) => code!(blake3_servil_hybrid_k8, blake3_servil_hybrid_k8_end),
        (9, false) => code!(blake3_servil_hybrid_k9, blake3_servil_hybrid_k9_end),
        (10, false) => code!(blake3_servil_hybrid_k10, blake3_servil_hybrid_k10_end),
        (1, true) => code!(blake3_servil_hybrid_q1, blake3_servil_hybrid_q1_end),
        (2, true) => code!(blake3_servil_hybrid_q2, blake3_servil_hybrid_q2_end),
        (3, true) => code!(blake3_servil_hybrid_q3, blake3_servil_hybrid_q3_end),
        (4, true) => code!(blake3_servil_hybrid_q4, blake3_servil_hybrid_q4_end),
        (5, true) => code!(blake3_servil_hybrid_q5, blake3_servil_hybrid_q5_end),
        (6, true) => code!(blake3_servil_hybrid_q6, blake3_servil_hybrid_q6_end),
        (7, true) => code!(blake3_servil_hybrid_q7, blake3_servil_hybrid_q7_end),
        (8, true) => code!(blake3_servil_hybrid_q8, blake3_servil_hybrid_q8_end),
        (9, true) => code!(blake3_servil_hybrid_q9, blake3_servil_hybrid_q9_end),
        _ => unreachable!("no kernel for {n} whole chunks (partial: {partial})"),
    }
}

#[cfg(feature = "std")]
/// The code of the quad kernels that cores not Apple's run for four and
/// five chunks, kn4 and kn5, where Apple's run a hybrid
/// (OTHER_CHUNK_KERNELS; its other sizes are the kernels Apple's run).
fn other_code(n: usize) -> (usize, usize) {
    macro_rules! code {
        ($kernel:ident, $end:ident) => {
            (asm::$kernel as *const () as usize, &raw const ends::$end as usize)
        };
    }
    match n {
        4 => code!(blake3_servil_hybrid_kn4, blake3_servil_hybrid_kn4_end),
        5 => code!(blake3_servil_hybrid_kn5, blake3_servil_hybrid_kn5_end),
        _ => unreachable!("no quad kernel of its own for {n} chunks"),
    }
}

#[cfg(feature = "std")]
/// The code of the parent kernel for `n` parents (PARENT_KERNELS).
fn parent_code(n: usize) -> (usize, usize) {
    macro_rules! code {
        ($kernel:ident, $end:ident) => {
            (asm::$kernel as *const () as usize, &raw const ends::$end as usize)
        };
    }
    match n {
        1 => code!(blake3_servil_hybrid_k1, blake3_servil_hybrid_k1_end),
        2 => code!(blake3_servil_hybrid_p2, blake3_servil_hybrid_p2_end),
        3 => code!(blake3_servil_hybrid_p3, blake3_servil_hybrid_p3_end),
        4 => code!(blake3_servil_hybrid_p4, blake3_servil_hybrid_p4_end),
        5 => code!(blake3_servil_hybrid_p5, blake3_servil_hybrid_p5_end),
        7 => code!(blake3_servil_hybrid_p7, blake3_servil_hybrid_p7_end),
        8 => code!(blake3_servil_hybrid_p8, blake3_servil_hybrid_p8_end),
        9 => code!(blake3_servil_hybrid_p9, blake3_servil_hybrid_p9_end),
        10 => code!(blake3_servil_hybrid_pn10, blake3_servil_hybrid_pn10_end),
        _ => unreachable!("no parent kernel for {n} parents"),
    }
}

#[cfg(feature = "std")]
/// Prefetch the code a tree of `whole` chunks (up to 16) and then `partial`
/// bytes (under a chunk) runs on the hybrids: the chunk kernels
/// (`compress_chunks_parallel` and [`hash_chunks_with_partial`] choose
/// them from the same plans), then [`prefetch_parent_code`] once for
/// `parent_values` chaining values (clamped to `2..=32`).
pub fn prefetch_tree_code(whole: usize, partial: usize, parent_values: usize) {
    if partial > 0 && partial_pays(whole, partial) {
        let lead = whole.saturating_sub(9);
        for &n in family().chunk_plans[lead] {
            crate::platform::prefetch_code(chunk_code(n, false));
        }
        crate::platform::prefetch_code(chunk_code(whole - lead, true));
    } else {
        for &n in family().chunk_plans[whole] {
            crate::platform::prefetch_code(chunk_code(n, false));
        }
    }
    prefetch_parent_code(parent_values.min(32));
}

#[cfg(feature = "std")]
/// Prefetch the code that merges `values` chaining values to the root:
/// each level's parent plan (`compress_parents_parallel`), then the scalar
/// kernel that compresses the root. Requires 2 to 32 values.
pub fn prefetch_parent_code(mut values: usize) {
    while values > 2 {
        for &n in PARENT_PLANS[values / 2] {
            crate::platform::prefetch_code(parent_code(n));
        }
        values = values / 2 + values % 2;
    }
    crate::platform::prefetch_code(parent_code(1));
}

/// Whether this CPU's cores are Apple's: the cores the hybrid kernels
/// were measured on, whose integer units hash two chunks beside eight on
/// NEON at a gain. macOS runs on no other; Linux says by the implementer
/// byte of MIDR_EL1 (0x61), which a program may read where the kernel
/// reports HWCAP_CPUID (it emulates the read; Linux 4.11). Without
/// that, not Apple's.
#[inline]
pub fn apple_cores() -> bool {
    // macOS runs on no other, and its code asks nothing: what Apple's
    // cores run stays what was measured on them.
    #[cfg(target_vendor = "apple")]
    {
        true
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        let detected = crate::platform::DETECTED.load(core::sync::atomic::Ordering::Relaxed);
        if detected & CORES_ASKED == 0 {
            return ask_cores();
        }
        detected & APPLE_CORES != 0
    }
}

/// platform::DETECTED's bits for the cores: Apple's, and asked.
#[cfg(not(target_vendor = "apple"))]
const APPLE_CORES: u16 = 1 << 8;
#[cfg(not(target_vendor = "apple"))]
const CORES_ASKED: u16 = 1 << 9;

#[cfg(not(target_vendor = "apple"))]
#[cold]
#[inline(never)]
fn ask_cores() -> bool {
    let apple = read_apple_cores();
    crate::platform::DETECTED.fetch_or(CORES_ASKED | if apple { APPLE_CORES } else { 0 }, core::sync::atomic::Ordering::Relaxed);
    apple
}

/// [`apple_cores`], read from the system: asked once and kept beside the
/// platform (on Linux the read is a trap the kernel emulates).
#[cfg(not(target_vendor = "apple"))]
fn read_apple_cores() -> bool {
    #[cfg(target_os = "linux")]
    {
        midr_implementer() == Some(0x61)
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

/// The implementer byte of MIDR_EL1 (0x61 Apple, 0x41 Arm, 0xc0 Ampere),
/// where the kernel lets a program read the register.
#[cfg(all(not(target_vendor = "apple"), target_os = "linux"))]
fn midr_implementer() -> Option<u8> {
    use core::ffi::c_ulong;
    #[cfg_attr(all(target_env = "musl", target_feature = "crt-static"), link(name = "c", kind = "static", modifiers = "-bundle"))]
    #[cfg_attr(not(all(target_env = "musl", target_feature = "crt-static")), link(name = "c"))]
    unsafe extern "C" {
        fn getauxval(kind: c_ulong) -> c_ulong;
    }
    {
        // AT_HWCAP from <elf.h>, HWCAP_CPUID from <asm/hwcap.h>.
        const AT_HWCAP: c_ulong = 16;
        const HWCAP_CPUID: c_ulong = 1 << 11;
        // Sound: getauxval reads the process's own vector.
        if unsafe { getauxval(AT_HWCAP) } & HWCAP_CPUID == 0 {
            return None;
        }
        let midr: u64;
        // Sound: with HWCAP_CPUID the kernel answers this read at EL0.
        unsafe { core::arch::asm!("mrs {}, midr_el1", out(reg) midr, options(nomem, nostack, preserves_flags)) };
        Some((midr >> 24) as u8)
    }
}

/// True when the CPU has the SHA-3 extension that provides `xar`. Every
/// Apple M-series core and every Armv8.2+ core with `FEAT_SHA3` does. The
/// pair kernels rotate with `xar`; the scalar and quad kernels need no
/// extension.
pub fn sha3_detected() -> bool {
    #[cfg(feature = "std")]
    {
        std::arch::is_aarch64_feature_detected!("sha3")
    }
    #[cfg(not(feature = "std"))]
    {
        cfg!(target_feature = "sha3")
    }
}

/// Compress `count` whole 64-byte blocks of one chunk into `cv`, all with
/// the same counter: `flags | flags_start` on the first block, `flags` on
/// the rest. This is `ChunkState::update`'s inner loop as one kernel call;
/// the scalar kernel keeps the whole state in registers and runs at 13.3
/// cycles per G-step against the portable compressor's 14.
///
/// The kernel uses only integer instructions. Unsafe because `blocks` must
/// hold `count * 64` readable bytes and `count` must be in 1..=16.
pub unsafe fn compress_blocks(cv: &mut CVWords, blocks: *const u8, count: usize, counter: u64, flags: u8, flags_start: u8) {
    assert!((1..=16).contains(&count), "c1 is proved for 1 to 16 blocks");
    let packed = flags as u64 | (flags_start as u64) << 8 | (BLOCK_LEN as u64) << 24;
    // The kernel reads the whole key in its prologue and stores the output
    // at its end, so `cv` serves as both: the output words land in place,
    // in the little-endian layout CVWords has on this target.
    let cv_ptr = cv.as_mut_ptr();
    // Sound: caller guarantees `count` in 1..=16 and `count * BLOCK_LEN` readable bytes at `blocks`; `cv` is valid for in-place read/write.
    unsafe {
        let last = blocks.add((count - 1) * BLOCK_LEN);
        crate::ran_kernel(asm::blake3_servil_hybrid_c1 as *const ());
        asm::blake3_servil_hybrid_c1(blocks, count as u64, cv_ptr, counter, packed, cv_ptr as *mut u8, last);
    }
}

/// One compression of `block` into `cv`, with every flag in `flags`
/// (start, end, root, and so on are the caller's business) and the given
/// `block_len` recorded in the state. This is `Platform::compress_in_place`
/// on the scalar kernel: the chunk finalizer, the root compression, and
/// every parent node of the incremental `Hasher` go through it. Registers
/// hold the whole state, so it saves the portable compressor's spills.
///
/// The kernel uses only integer instructions and runs on every AArch64
/// core. `block_len` is at most 64; the block is 64 bytes, zero-padded
/// past `block_len` by the caller as the portable compressor requires.
pub fn compress_in_place(cv: &mut CVWords, block: &[u8; BLOCK_LEN], block_len: u8, counter: u64, flags: u8) {
    debug_assert!(block_len as usize <= BLOCK_LEN);
    // The one block is both first and last: the kernel ORs flags_start
    // into the first block and flags_end into the last, so the flags go
    // in as the base and the two per-position fields stay zero.
    let packed = flags as u64 | (block_len as u64) << 24;
    // `cv` is key and output at once; see compress_blocks.
    let cv_ptr = cv.as_mut_ptr();
    // Sound: `block` is 64 readable bytes, count is 1, and `cv` is valid for in-place read/write.
    unsafe {
        let block = block.as_ptr();
        crate::ran_kernel(asm::blake3_servil_hybrid_c1 as *const ());
        asm::blake3_servil_hybrid_c1(block, 1, cv_ptr, counter, packed, cv_ptr as *mut u8, block);
    }
}

/// Hash a whole chunk of `1..=16` blocks in one kernel call and write its
/// 32-byte chaining value (or root hash) to `out`. Blocks `0..blocks - 1`
/// are the first `(blocks - 1) * 64` bytes of `input`; the last block is
/// `last`, zero-padded past `last_len`, so a short final block costs one
/// 64-byte copy. The first block carries `flags | flags_start`, the last
/// `flags | flags_end`, and every block `flags` and `counter`. This is the
/// one-chunk `hash()`: CHUNK_START on the first block, CHUNK_END | ROOT on
/// the last, one kernel call, no chaining value travelling through memory
/// between calls.
///
/// Unsafe because `input` must hold `(blocks - 1) * 64` readable bytes and
/// `blocks` must be in 1..=16.
pub unsafe fn hash_chunk(
    input: *const u8,
    blocks: usize,
    last: &[u8; BLOCK_LEN],
    last_len: u8,
    key: &CVWords,
    counter: u64,
    flags: u8,
    flags_start: u8,
    flags_end: u8,
    out: &mut [u8; OUT_LEN],
) {
    assert!((1..=16).contains(&blocks), "c1 is proved for 1 to 16 blocks");
    debug_assert!(last_len as usize <= BLOCK_LEN);
    let packed = flags as u64 | (flags_start as u64) << 8 | (flags_end as u64) << 16 | (last_len as u64) << 24;
    // Sound: caller guarantees `(blocks - 1) * 64` readable bytes at `input` and `blocks` in 1..=16; `last`, `key`, and `out` are valid references.
    unsafe {
        crate::ran_kernel(asm::blake3_servil_hybrid_c1 as *const ());
        asm::blake3_servil_hybrid_c1(input, blocks as u64, key.as_ptr(), counter, packed, out.as_mut_ptr(), last.as_ptr());
    }
}

/// A kernel for whole chunks plus a partial chunk: the arguments of
/// [`Kernel`] and the partial chunk's `blocks | last_len << 8`.
type PartialKernel = unsafe extern "C" fn(*const *const u8, u64, *const u32, u64, u64, *mut u8, u64);

/// The hybrids' assembly entry points the startup self-test runs, named:
/// from the kernel tables, the q kernels, and the integer kernel (for the
/// self-test's test). The l kernels are left to
/// test_hash_last_lanes_against_hash (self_test.rs has why).
#[cfg(all(test, feature = "std"))]
pub(crate) fn entries() -> std::vec::Vec<(std::string::String, *const ())> {
    let mut out = std::vec::Vec::new();
    let family = family();
    for (size, k) in family.chunk_kernels.iter().enumerate() {
        if let Some(k) = k {
            out.push((std::format!("k{size}"), *k as *const ()));
        }
    }
    for (size, k) in family.parent_kernels.iter().enumerate() {
        if let Some(k) = k {
            out.push((std::format!("p{size}"), *k as *const ()));
        }
    }
    if sha3_detected() {
        for n in 1..=if apple_cores() { 9 } else { 2 } {
            out.push((std::format!("q{n}"), partial_kernel(n) as *const ()));
        }
    }
    out.push(("c1".into(), asm::blake3_servil_hybrid_c1 as *const ()));
    out.push(("x1".into(), asm::blake3_servil_hybrid_x1 as *const ()));
    out.push(("x4".into(), asm::blake3_servil_hybrid_x4 as *const ()));
    out.push(("x8".into(), asm::blake3_servil_hybrid_x8 as *const ()));
    out
}

/// The q kernel for `n` whole chunks plus a partial chunk, `n` in 1..=9.
fn partial_kernel(n: usize) -> PartialKernel {
    match n {
        1 => asm::blake3_servil_hybrid_q1,
        2 => asm::blake3_servil_hybrid_q2,
        3 => asm::blake3_servil_hybrid_q3,
        4 => asm::blake3_servil_hybrid_q4,
        5 => asm::blake3_servil_hybrid_q5,
        6 => asm::blake3_servil_hybrid_q6,
        7 => asm::blake3_servil_hybrid_q7,
        8 => asm::blake3_servil_hybrid_q8,
        9 => asm::blake3_servil_hybrid_q9,
        _ => panic!("no q kernel for {n} whole chunks"),
    }
}

/// Whether [`hash_chunks_with_partial`] takes `n` whole chunks: 1 through
/// 15 but 10 (from 16 the SME2 kernels or a second call take the whole
/// chunks).
fn partial_covers(n: usize) -> bool {
    (1..GROUP).contains(&n) && n != 10
}

/// Whether `n` whole chunks and a partial chunk of `len` bytes hash
/// faster through [`hash_chunks_with_partial`] than the whole chunks and
/// then the partial one. Ten whole chunks are one k10 call, the kernel with
/// the fewest cycles per byte; every split into a lead plan and a q kernel
/// costs more than the partial chunk after it (VM, 10 KiB + 500 B: 3097 ns
/// against 2790), where 11 to 15 gain 1-11%. One whole chunk moves from the
/// scalar kernel to q1's NEON pair, whose time does not grow with the
/// partial chunk: from five blocks on, the M4 Max's P-cores are level or
/// faster and its E-cores faster (1300 B: P level, E -14%; 2000 B: P -32%,
/// E -36%); at two blocks (1100 B) P-cores paid 14%. On other cores only
/// one or two whole chunks, the q kernels that are a pair and the scalar:
/// an AmpereOne hashes 1.5 KiB 7% faster and 2.5 KiB 20% faster so, and
/// 3.5 to 15.5 KiB 4 to 28% faster by its own plans and the partial chunk
/// after them.
pub fn partial_pays(n: usize, len: usize) -> bool {
    partial_covers(n) && (n > 1 || len > 4 * BLOCK_LEN) && (n <= 2 || apple_cores())
}

/// The chaining values of `chunks` (whole, at `counter` on) and of
/// `partial` (1 to 1023 bytes, the chunk after them) into `out`: the last
/// up to nine whole chunks and the partial chunk in one q kernel call, the
/// partial chunk on the scalar units beside them; any whole chunks before
/// those through the usual plans. Requires 1 to 15 whole chunks but 10,
/// room in `out` for `chunks.len() + 1` values, and the SHA-3 extension.
pub unsafe fn hash_chunks_with_partial(
    chunks: &[&[u8; CHUNK_LEN]],
    partial: &[u8],
    key: &CVWords,
    counter: u64,
    flags: u8,
    flags_start: u8,
    flags_end: u8,
    out: &mut [u8],
) {
    assert!(partial_covers(chunks.len()), "1 to 15 whole chunks but 10");
    assert!(!partial.is_empty() && partial.len() < CHUNK_LEN, "a partial chunk holds 1 to 1023 bytes");
    assert!(out.len() >= (chunks.len() + 1) * OUT_LEN);
    // Ten whole chunks and more: the first ones through the usual plans,
    // so the q kernel takes the last nine or fewer.
    let lead = chunks.len().saturating_sub(9);
    if lead > 0 {
        let packed = flags as u64 | (flags_start as u64) << 8 | (flags_end as u64) << 16 | (BLOCK_LEN as u64) << 24;
        // Sound: `lead <= chunks.len()`, each chunk is 1024 readable bytes, and `out` was asserted large enough for `chunks.len() + 1` digests.
        unsafe {
            run_plan(CHUNK_PLANS[lead], &CHUNK_KERNELS, chunks.as_ptr() as *const *const u8, CHUNK_LEN / BLOCK_LEN, key, counter, 1, packed, out);
        }
    }
    let (chunks, counter, out) = (&chunks[lead..], counter + lead as u64, &mut out[lead * OUT_LEN..]);
    let n = chunks.len();
    let kernel = partial_kernel(n);
    crate::ran_kernel(kernel as *const ());
    if n == 1 {
        // q1's pair takes the whole chunk twice (slots 0 and 2); the
        // partial chunk is slot 1; the duplicate's value is dropped.
        let blocks = partial.len().div_ceil(BLOCK_LEN);
        let last_len = partial.len() - (blocks - 1) * BLOCK_LEN;
        let mut padded = [0u8; CHUNK_LEN];
        padded[..partial.len()].copy_from_slice(partial);
        let table = [chunks[0].as_ptr(), padded.as_ptr(), chunks[0].as_ptr()];
        let mut cvs = [0u8; 3 * OUT_LEN];
        let packed = flags as u64 | (flags_start as u64) << 8 | (flags_end as u64) << 16 | (BLOCK_LEN as u64) << 24;
        // Sound: `table` points to 3 valid 1024-byte buffers, `cvs` holds 3 digests, and `q1` was selected after SHA-3 detection.
        unsafe {
            kernel(table.as_ptr(), (CHUNK_LEN / BLOCK_LEN) as u64, key.as_ptr(), counter, packed, cvs.as_mut_ptr(), blocks as u64 | (last_len as u64) << 8);
        }
        out[..2 * OUT_LEN].copy_from_slice(&cvs[..2 * OUT_LEN]);
        return;
    }
    let blocks = partial.len().div_ceil(BLOCK_LEN);
    let last_len = partial.len() - (blocks - 1) * BLOCK_LEN;
    // The partial chunk as whole blocks: its bytes, then zeros to the end
    // of its last block.
    let mut padded = [0u8; CHUNK_LEN];
    padded[..partial.len()].copy_from_slice(partial);
    let mut table = [core::ptr::null::<u8>(); 10];
    for (slot, chunk) in table.iter_mut().zip(chunks) {
        *slot = chunk.as_ptr();
    }
    table[n] = padded.as_ptr();
    let packed = flags as u64 | (flags_start as u64) << 8 | (flags_end as u64) << 16 | (BLOCK_LEN as u64) << 24;
    // Sound: `table[..=n]` holds valid 1024-byte buffers (`n` whole chunks + padded partial) and `out` has room for `n + 1` digests.
    unsafe {
        kernel(table.as_ptr(), (CHUNK_LEN / BLOCK_LEN) as u64, key.as_ptr(), counter, packed, out.as_mut_ptr(), blocks as u64 | (last_len as u64) << 8);
    }
}

/// Run the kernels of `plan` over `inputs`.
unsafe fn run_plan(
    plan: &[usize],
    kernels: &[Option<Kernel>],
    inputs: *const *const u8,
    blocks: usize,
    key: &CVWords,
    counter: u64,
    counter_step: u64,
    packed_flags: u64,
    out: &mut [u8],
) {
    let mut done = 0;
    for &size in plan {
        let kernel = kernels[size].expect("plan names an existing kernel");
        crate::ran_kernel(kernel as *const ());
        // Sound: caller guarantees `inputs` has `plan.sum()` valid `blocks`-block pointers and `out` has matching `OUT_LEN` room.
        unsafe {
            kernel(inputs.add(done), blocks as u64, key.as_ptr(), counter + done as u64 * counter_step, packed_flags, out[done * OUT_LEN..].as_mut_ptr());
        }
        done += size;
    }
}

/// `hash_many` for whole chunks (`N == CHUNK_LEN`, counter incrementing)
/// on the chunk plans, and for inputs of 1 to 16 whole blocks at one
/// counter (parents, separate messages) on the parent plans: the shapes
/// `Platform::hash_many` takes. Another N cannot compile, and incrementing
/// counters on less than a chunk stop.
///
/// Unsafe because the CPU must have NEON.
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
    // Sound: caller verified NEON support; forwarding valid slices with full-block `last_len = BLOCK_LEN`.
    unsafe { hash_many_last_len(inputs, key, counter, increment_counter, flags, flags_start, flags_end, BLOCK_LEN, out) }
}

/// [`hash_many`] with each input's last block `last_len` bytes long (1 to
/// 64; its bytes past that zero): separate messages in slots of whole
/// blocks. Unsafe because the CPU must have NEON.
#[allow(clippy::too_many_arguments)]
pub unsafe fn hash_many_last_len<const N: usize>(
    inputs: &[&[u8; N]],
    key: &CVWords,
    counter: u64,
    increment_counter: IncrementCounter,
    flags: u8,
    flags_start: u8,
    flags_end: u8,
    last_len: usize,
    out: &mut [u8],
) {
    // Sound: caller verified NEON support; `family()` selects only kernels supported by this CPU.
    unsafe { hash_many_in(family(), inputs, key, counter, increment_counter, flags, flags_start, flags_end, last_len, out) }
}

/// [`hash_many_last_len`] on the kernels of `family`.
#[allow(clippy::too_many_arguments)]
unsafe fn hash_many_in<const N: usize>(
    family: &Family,
    inputs: &[&[u8; N]],
    key: &CVWords,
    counter: u64,
    increment_counter: IncrementCounter,
    flags: u8,
    flags_start: u8,
    flags_end: u8,
    last_len: usize,
    out: &mut [u8],
) {
    assert!(inputs.len() <= out.len() / OUT_LEN);
    assert!((1..=BLOCK_LEN).contains(&last_len), "a last block of 1 to 64 bytes");
    const { assert!(N > 0 && N % BLOCK_LEN == 0 && N <= CHUNK_LEN, "1 to 16 whole blocks") };
    let (plans, kernels, counter_step): (&[&[usize]; 17], &[Option<Kernel>], u64) = if increment_counter.yes() {
        assert_eq!(N, CHUNK_LEN, "incrementing counters hash whole chunks");
        (family.chunk_plans, family.chunk_kernels, 1)
    } else {
        (family.parent_plans, family.parent_kernels, 0)
    };
    let packed = flags as u64 | (flags_start as u64) << 8 | (flags_end as u64) << 16 | (last_len as u64) << 24;
    let blocks = N / BLOCK_LEN;
    // `&[&[u8; N]]` is a table of pointers, which is what the kernels take.
    let table = inputs.as_ptr() as *const *const u8;

    let mut done = 0;
    while done < inputs.len() {
        let count = core::cmp::min(GROUP, inputs.len() - done);
        // Sound: `done + count <= inputs.len()`, `inputs` holds valid `N`-byte references, and `out` was asserted to hold `inputs.len() * OUT_LEN` bytes.
        unsafe {
            run_plan(
                plans[count],
                kernels,
                table.add(done),
                blocks,
                key,
                counter + done as u64 * counter_step,
                counter_step,
                packed,
                &mut out[done * OUT_LEN..],
            );
        }
        done += count;
    }
}

/// Separate inputs of `blocks` whole blocks (1 to 16) at one `counter`, the
/// last block `last_len` bytes (1 to 64, zero past it), from a table of
/// `count` pointers (1 to GROUP: its one caller, many.rs's two-chunk
/// messages, hands it a group at a time): the parent plans, as
/// [`hash_many_last_len`] runs them for inputs of a const length, `flags`
/// on every block. Unsafe because the CPU must have NEON and every pointer
/// must reach `blocks` blocks.
#[allow(clippy::too_many_arguments)]
pub unsafe fn hash_messages_raw(
    table: *const *const u8,
    count: usize,
    blocks: usize,
    key: &CVWords,
    counter: u64,
    flags: u8,
    flags_start: u8,
    flags_end: u8,
    last_len: usize,
    out: &mut [u8],
) {
    assert!((1..=GROUP).contains(&count) && count <= out.len() / OUT_LEN, "1 to GROUP inputs, room for every digest");
    assert!((1..=16).contains(&blocks) && (1..=BLOCK_LEN).contains(&last_len), "1 to 16 blocks, the last of 1 to 64 bytes");
    let packed = flags as u64 | (flags_start as u64) << 8 | (flags_end as u64) << 16 | (last_len as u64) << 24;
    let family = family();
    // Sound: caller verified NEON and `count` valid `blocks`-block pointers in `table`; `out` was asserted to hold `count * OUT_LEN` bytes.
    unsafe { run_plan(family.parent_plans[count], family.parent_kernels, table, blocks, key, counter, 0, packed, out) };
}

/// Up to GROUP items of `blocks` blocks each (1 to 16) at `counter`, side
/// by side, each item's last block its own: read from `lasts[i]` (64
/// bytes, zero past `lens[i]`, which is 0 to 64) in place of its input's,
/// and recording `lens[i]` bytes. `flags` on every block, `flags_start` on
/// the first, `flags_end` on the last; each item's 32 bytes to `out` in
/// order. With ROOT in `flags_end`, those are the items' digests (#247:
/// items of up to a chunk grouped by their whole blocks).
///
/// Unsafe because the CPU must have NEON and SHA-3 (`sha3_detected`), each
/// input must reach `blocks - 1` whole blocks, and each last block 64 bytes.
/// The output must be separate from every input prefix and last block.
#[cfg(feature = "std")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn hash_last_lanes(
    inputs: &[*const u8],
    lasts: &[*const u8],
    lens: &[u32],
    blocks: usize,
    key: &CVWords,
    counter: u64,
    flags: u8,
    flags_start: u8,
    flags_end: u8,
    out: &mut [u8],
) {
    let count = inputs.len();
    assert!(count >= 1 && count <= GROUP && lasts.len() == count && lens.len() == count, "1 to GROUP items, a last block and a length each");
    assert!((1..=16).contains(&blocks) && lens.iter().all(|&l| l <= u32::try_from(BLOCK_LEN).unwrap()), "1 to 16 blocks, the last of 0 to 64 bytes");
    assert!(out.len() >= count * OUT_LEN, "room for every digest");
    let packed = flags as u64 | (flags_start as u64) << 8 | (flags_end as u64) << 16;
    if count == 1 {
        // Sound: the caller's contract; c1 reads its last block from `last`.
        unsafe {
            crate::ran_kernel(asm::blake3_servil_hybrid_c1 as *const ());
            asm::blake3_servil_hybrid_c1(inputs[0], blocks as u64, key.as_ptr(), counter, packed | (lens[0] as u64) << 24, out.as_mut_ptr(), lasts[0]);
        }
        return;
    }
    let mut done = 0;
    for &size in LAST_PLANS[count] {
        let kernel = LAST_KERNELS[size].expect("an l kernel for every size a plan of two or more names");
        // Sound: the caller's contract, for items done..done + size.
        unsafe {
            crate::ran_kernel(kernel as *const ());
            kernel(
                inputs.as_ptr().add(done),
                blocks as u64,
                key.as_ptr(),
                counter,
                packed,
                out[done * OUT_LEN..].as_mut_ptr(),
                lens.as_ptr().add(done),
                lasts.as_ptr().add(done),
            )
        };
        done += size;
    }
}

#[cfg(all(test, feature = "std"))]
mod test {
    use super::*;

    /// Every group size 1 to 16 and every block count 1 to 16, each item's
    /// last length its own (empty items too, where there is one block), in
    /// the plain and keyed modes: each lane's output is hash()'s digest.
    #[test]
    fn test_hash_last_lanes_against_hash() {
        if !sha3_detected() {
            return;
        }
        let key_bytes = [7u8; 32];
        let mut x = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for (mode, key) in [(crate::Mode::Plain, *crate::IV), (crate::Mode::Keyed(&key_bytes), crate::platform::words_from_le_bytes_32(&key_bytes))] {
            let mut room = core::mem::MaybeUninit::uninit();
            let (_, flags) = mode.key(&mut room);
            for blocks in 1..=16usize {
                for count in 1..=GROUP {
                    let lens: std::vec::Vec<usize> = (0..count)
                        .map(|_| {
                            let least = if blocks == 1 { 0 } else { 1 };
                            (blocks - 1) * BLOCK_LEN + least + (next() as usize % (BLOCK_LEN + 1 - least))
                        })
                        .collect();
                    let items: std::vec::Vec<std::vec::Vec<u8>> = lens.iter().map(|&n| (0..n).map(|_| next() as u8).collect()).collect();
                    let mut last_blocks = std::vec![[0u8; BLOCK_LEN]; count];
                    for (b, item) in last_blocks.iter_mut().zip(&items) {
                        let tail = &item[(blocks - 1) * BLOCK_LEN..];
                        b[..tail.len()].copy_from_slice(tail);
                    }
                    let inputs: std::vec::Vec<*const u8> = items.iter().map(|i| i.as_ptr()).collect();
                    let lasts: std::vec::Vec<*const u8> = last_blocks.iter().map(|b| b.as_ptr()).collect();
                    let last_lens: std::vec::Vec<u32> = lens.iter().map(|&n| (n - (blocks - 1) * BLOCK_LEN) as u32).collect();
                    let mut out = std::vec![0u8; count * OUT_LEN];
                    let end = crate::CHUNK_END | crate::ROOT;
                    // Sound: SHA-3 is present; each input holds blocks - 1 whole
                    // blocks before its last, and each last block 64 bytes.
                    unsafe { hash_last_lanes(&inputs, &lasts, &last_lens, blocks, &key, 0, flags, crate::CHUNK_START, end, &mut out) };
                    for (i, item) in items.iter().enumerate() {
                        let want = crate::convenience::hash_with(mode, item);
                        assert_eq!(&out[i * OUT_LEN..][..OUT_LEN], want.as_bytes(), "{count} items of {blocks} blocks, item {i} of {} bytes", item.len());
                    }
                    // Also check non-zero 64-bit counter with non-root CHUNK_END (partial last chunks in hash_each).
                    let counter = if blocks % 2 == 0 { 0x0000_0001_ffff_fffeu64 + count as u64 } else { blocks as u64 };
                    // Sound: SHA-3 is present; same validated inputs and outputs.
                    unsafe { hash_last_lanes(&inputs, &lasts, &last_lens, blocks, &key, counter, flags, crate::CHUNK_START, crate::CHUNK_END, &mut out) };
                    for (i, item) in items.iter().enumerate() {
                        let want = crate::hasher::ChunkState::new(&key, counter, flags, crate::platform::Platform::NEON).update(item).output().chaining_value();
                        assert_eq!(
                            &out[i * OUT_LEN..][..OUT_LEN],
                            &want,
                            "counter={counter:#x} {count} items of {blocks} blocks, item {i} of {} bytes",
                            item.len()
                        );
                    }
                }
            }
        }
    }

    /// Every family this CPU can run (with SHA-3 all three, without it
    /// the plain one) hashes 1 to 16 chunks, and 1 to 16 parent blocks, as
    /// the scalar kernel hashes them one at a time. A machine chooses one
    /// family, so its other tests run that one's plans and no other's.
    #[test]
    fn test_every_family_against_the_scalar_kernel() {
        let families: &[(&str, &Family)] =
            if sha3_detected() { &[("Apple's", &WITH_SHA3), ("other", &OTHER), ("plain", &PLAIN)] } else { &[("plain", &PLAIN)] };
        let key: CVWords = core::array::from_fn(|i| 0x9e37_79b9u32.wrapping_mul(i as u32 + 3));
        let mut x = 0x1234_5678_9abc_def1u64;
        let mut chunks = [[0u8; CHUNK_LEN]; 16];
        for b in chunks.iter_mut().flatten() {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            *b = x as u8;
        }
        let blocks: [[u8; BLOCK_LEN]; 16] = core::array::from_fn(|i| chunks[i][..BLOCK_LEN].try_into().unwrap());
        for (name, family) in families {
            for plans in [family.chunk_plans, family.parent_plans] {
                for (n, plan) in plans.iter().enumerate() {
                    assert_eq!(plan.iter().sum::<usize>(), n, "{name}: the plan for {n} is {n} inputs");
                }
            }
            for n in 1..=16 {
                let inputs: [&[u8; CHUNK_LEN]; 16] = core::array::from_fn(|i| &chunks[i]);
                let (mut got, mut want) = ([0u8; 16 * OUT_LEN], [0u8; 16 * OUT_LEN]);
                // Sound: NEON is every AArch64 CPU's, and SHA-3 this one's where a family with pairs runs.
                unsafe {
                    hash_many_in(
                        family,
                        &inputs[..n],
                        &key,
                        7,
                        IncrementCounter::Yes,
                        crate::KEYED_HASH,
                        crate::CHUNK_START,
                        crate::CHUNK_END,
                        BLOCK_LEN,
                        &mut got,
                    )
                };
                for i in 0..n {
                    unsafe {
                        hash_many_in(
                            &PLAIN,
                            &inputs[i..i + 1],
                            &key,
                            7 + i as u64,
                            IncrementCounter::Yes,
                            crate::KEYED_HASH,
                            crate::CHUNK_START,
                            crate::CHUNK_END,
                            BLOCK_LEN,
                            &mut want[i * OUT_LEN..],
                        )
                    };
                }
                assert_eq!(got[..n * OUT_LEN], want[..n * OUT_LEN], "{name}: {n} chunks");
                let inputs: [&[u8; BLOCK_LEN]; 16] = core::array::from_fn(|i| &blocks[i]);
                let (mut got, mut want) = ([0u8; 16 * OUT_LEN], [0u8; 16 * OUT_LEN]);
                unsafe { hash_many_in(family, &inputs[..n], &key, 0, IncrementCounter::No, crate::KEYED_HASH | crate::PARENT, 0, 0, BLOCK_LEN, &mut got) };
                for i in 0..n {
                    unsafe {
                        hash_many_in(
                            &PLAIN,
                            &inputs[i..i + 1],
                            &key,
                            0,
                            IncrementCounter::No,
                            crate::KEYED_HASH | crate::PARENT,
                            0,
                            0,
                            BLOCK_LEN,
                            &mut want[i * OUT_LEN..],
                        )
                    };
                }
                assert_eq!(got[..n * OUT_LEN], want[..n * OUT_LEN], "{name}: {n} parents");
            }
        }
    }

    /// The family is the CPU's, as the system describes it apart from our
    /// reading (/proc/cpuinfo's implementer and features): Apple's cores
    /// their plans, other cores with SHA-3 theirs, and
    /// without SHA-3 the plain ones. Where the system lets a program read
    /// the register (the `cpuid` feature), we read the implementer it
    /// reports, and the answer kept is the same.
    #[test]
    #[cfg(all(target_os = "linux", feature = "std"))]
    fn test_the_family_is_the_cpus_as_cpuinfo_has_it() {
        let info = std::fs::read_to_string("/proc/cpuinfo").expect("/proc/cpuinfo");
        let field =
            |name: &str| -> std::vec::Vec<&str> { info.lines().filter(|l| l.starts_with(name)).filter_map(|l| l.split(':').nth(1)).map(str::trim).collect() };
        let (implementers, features) = (field("CPU implementer"), field("Features"));
        if implementers.is_empty() || features.is_empty() {
            // Not an AArch64 system's file (an emulator shows its host's).
            return;
        }
        let has = |feature: &str| features.iter().all(|f| f.split_whitespace().any(|w| w == feature));
        let apple = implementers.iter().all(|i| i.eq_ignore_ascii_case("0x61"));
        if has("cpuid") {
            assert_eq!(midr_implementer().map(|byte| std::format!("{byte:#04x}")), Some(implementers[0].to_ascii_lowercase()), "the register's byte");
            assert_eq!(read_apple_cores(), apple, "implementers {implementers:?}");
            assert_eq!(apple_cores(), apple, "the answer, asked");
            assert_eq!(apple_cores(), apple, "the answer kept");
        } else {
            assert_eq!((midr_implementer(), read_apple_cores(), apple_cores()), (None, false, false), "no register to read: not Apple's");
        }
        assert_eq!(sha3_detected(), has("sha3"));
        let want: &Family = if !has("sha3") {
            &PLAIN
        } else if apple_cores() {
            &WITH_SHA3
        } else {
            &OTHER
        };
        assert!(core::ptr::eq(family(), want), "the family");
    }

    /// macOS runs on Apple's cores: their plans.
    #[test]
    #[cfg(target_vendor = "apple")]
    fn test_a_mac_runs_apples_plans() {
        assert!(apple_cores());
        assert!(core::ptr::eq(family(), &WITH_SHA3));
    }

    #[test]
    fn test_kernel_code_ranges() {
        // Each kernel's code runs from its symbol to its end label: present,
        // in order, and under a kernel's size (the largest, q6, is 20 KB).
        for partial in [false, true] {
            for n in 1..=if partial { 9 } else { 10 } {
                let (start, end) = chunk_code(n, partial);
                assert!(start < end && end - start < 32 * 1024, "kernel {n} (partial {partial}): {start:#x}..{end:#x}");
            }
        }
        for n in [1, 2, 3, 4, 5, 7, 8, 9] {
            let (start, end) = parent_code(n);
            assert!(start < end && end - start < 32 * 1024, "parent kernel {n}: {start:#x}..{end:#x}");
        }
        for n in [4, 5] {
            let (start, end) = other_code(n);
            assert!(start < end && (1024..32 * 1024).contains(&(end - start)), "the quad kernel for {n} chunks: {start:#x}..{end:#x}");
        }
        // The plans' mirror takes every shape compress_chunks_parallel does
        // (where it runs: the families with SHA-3).
        if sha3_detected() {
            for whole in 1..=16 {
                for partial in [0, 1, 63, 64, 65, 500, 1023] {
                    prefetch_tree_code(whole, if whole == 16 { 0 } else { partial }, whole + usize::from(partial > 0));
                }
            }
        }
    }

    /// The groups of four against fixed values (crate::test::xof_groups_sweep).
    #[test]
    fn test_xof_many_groups() {
        crate::test::xof_groups_sweep(&mut |cv, block, block_len, counter, flags, out| xof_many(cv, block, block_len, counter, flags, out));
    }
}
