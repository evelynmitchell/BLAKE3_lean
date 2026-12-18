//! AArch64 SME2 implementation, 512-bit streaming vector length (Apple M4
//! and later). The kernels live in c/blake3_sme2_aarch64.S.
//!
//! The assembly handles exactly one shape: groups of sixteen whole inputs,
//! either 1024-byte chunks (sixteen blocks each, counter incrementing) or
//! 64-byte parent blocks (one block each, counter fixed). This wrapper feeds
//! it every full group and hands anything else to the NEON backend: a
//! remainder of fewer than sixteen inputs, chunk hashing with
//! `IncrementCounter::No`, or parent hashing with `IncrementCounter::Yes`.
//!
//! The kernels read the calling thread's streaming vector length via `rdsvl`
//! before touching ZA or streaming mode and return it in 32-bit lanes, doing
//! work only when it equals 16. On Linux SVL is per-thread (`PR_SME_SET_VL`),
//! so any non-16 return cleanly falls back to the NEON backend without
//! panicking or clobbering caller ZA state.
//!
//! # The SME unit's slow state
//!
//! The SME unit runs SME2 kernels at full speed back to back. About 0.2 µs
//! of other work on the core between them puts it in a slow state for the
//! next ones (M4 Max P-core, 8 MiB in 64 KiB pieces: 0.152 ns/B back to back
//! and with 0.1 µs of scalar work between pieces, 0.179 at 0.25 µs,
//! 0.195-0.20 from 0.5 µs, about 2.5 µs a piece; the VM alike); streaming
//! sessions back to back cost nothing. The core's cycles per ns show the
//! state (3.93 fast, 3.20-3.30 slow: the difference is time the core waits
//! on the unit), which classifies a measurement better than comparing wall
//! times across runs. So the SME2 paths keep NEON and other work from
//! falling between their kernels: the flat walk, the padded groups, the
//! remainders' placement. Three placements put the unit there as well:
//! 32-byte chaining-value stores off a 32-byte boundary; a deep stack frame,
//! whose page probes land among the buffers the unit is about to use (so
//! the flat walk's scratch is the thread's, not the stack's); and buffers at
//! one address mod 4 KiB (so the scratch sits on a 4 KiB boundary, its
//! buffers at 0, 1 and 3 KiB). The unit writing lines the core has just
//! written costs too (a zeroed scratch output 46 ns a message against 38
//! written in place), so the kernels store only the lanes asked for, and
//! scratch stays uninitialised. Streaming mode also lowers a P-core's
//! clock: the same integer loop ran 13% longer inside it (3.93 cycles per
//! ns against 4.51).
//!
//! What SME2 buys over the NEON hybrids, nonstop on an M4 Max (probe/sme2-worth):
//! one thread 1.5-1.7x (hash of 64 KiB-64 MiB 0.25 -> 0.15-0.17 ns/B),
//! batches 1.9x (18.2 -> 9.4 ns a message), outboards 1.5x, a Hasher fed
//! 64 KiB pieces 1.2x; `hash_multithreaded` on every core level. One
//! thread's energy, the chip's power measured: about 690 pJ a byte at 6.2
//! GB/s against NEON's 1990 at 3.9. Batches lent after other work run about
//! a quarter slower than back to back (the SME unit's slow state, whatever
//! the work); cleaning the copied lines first, or larger tables a call,
//! did not help. Tried and
//! set aside: a padded SME2 group for a batch's remainder (80-290% slower
//! at 24 messages, every variant), and a lone 16 KiB group on the NEON
//! hybrids in place of SME2 (no change).

use crate::{BLOCK_LEN, CHUNK_LEN, CVWords, IncrementCounter, OUT_LEN};

/// Lanes per kernel group: the hardware's real SIMD width.
pub const GROUP: usize = 16;

/// The degree `Platform::SME2` reports. Every `hash_many` call carries up to
/// this many inputs, so the kernel hashes `DEGREE / GROUP` groups per entry
/// into streaming mode. Entering and leaving streaming mode costs about half
/// a microsecond on Apple M4, more than a whole group of parent compressions
/// (~170 ns); eight groups per call amortize it. Measured single-thread
/// `blake3::hash` on a 64 MiB input: degree 16 → 226 ps/B, 64 → 182, 128 → 167
/// (NEON: 424). 128 also keeps the walk's (`tree::wide`) stack arrays at 8 KiB.
pub const DEGREE: usize = 128;

/// Fewest one-block inputs left over after the SME2 groups that go to
/// one more, overlapping, SME2 group rather than the NEON kernels: from 13
/// (p9 + p4 and up), NEON runs past the SME unit's idle threshold. Below it
/// the NEON kernels are cheaper than a second streaming session (M4 Max,
/// probe/neon-cold job 129: 15 left over, overlap -19 to -28% on P-cores;
/// 1 to 12 left over, +2 to +69% where the SME unit stayed fast).
const OVERLAP_MIN: usize = 13;

/// Return the calling thread's streaming vector length in 32-bit lanes without
/// entering streaming mode or touching ZA / `TPIDR2_EL0`.
///
/// # Safety
///
/// The CPU must implement SME2 (`sme2_reported()`).
#[inline]
pub(crate) unsafe fn svl_lanes() -> u64 {
    // Sound: caller verified `sme2_reported()`; `rdsvl` reads SVL without entering streaming mode or touching ZA.
    unsafe { ffi::blake3_servil_sme2_svl_lanes() }
}

/// Whether a kernel's returned SVL lane count matches the 512-bit (16-lane)
/// kernels.
#[inline]
fn svl_ok(lanes: u64) -> bool {
    lanes == GROUP as u64
}

// Unsafe because this may only be called on CPUs that report SME2, and on
// which NEON is also available. If the calling thread's SVL is not 512 bits
// (possible per-thread on Linux), falls back cleanly to NEON.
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
    const { assert!(N > 0 && N % BLOCK_LEN == 0, "hash_many inputs are whole blocks") };
    assert!(inputs.len() <= out.len() / OUT_LEN);

    let full_groups = inputs.len() / GROUP;
    let mut done = 0;
    if full_groups > 0 {
        let blocks = N / BLOCK_LEN;
        if N == CHUNK_LEN && increment_counter.yes() {
            let packed_flags = flags as u32 | (flags_start as u32) << 8 | (flags_end as u32) << 16;
            // Sound: caller verified SME2 support; `inputs` holds `full_groups * GROUP` valid chunk pointers and `out` has matching room.
            let lanes = unsafe {
                ffi::blake3_servil_sme2_hash16_chunks_512(
                    inputs.as_ptr().cast::<*const u8>(),
                    key.as_ptr(),
                    counter,
                    packed_flags,
                    out.as_mut_ptr(),
                    crate::proved_groups(full_groups),
                )
            };
            if svl_ok(lanes) {
                crate::ran_kernel(ffi::blake3_servil_sme2_hash16_chunks_512 as *const ());
                done = full_groups * GROUP;
            }
        } else if N == BLOCK_LEN && !increment_counter.yes() {
            // The parent kernel reads a group's sixteen 64-byte blocks
            // through one pointer, and a table's inputs are sixteen
            // borrows of 64 bytes each: no pointer of theirs may read a
            // neighbour's bytes, wherever in memory the inputs lie. So a
            // table's blocks are copied into one buffer, which the kernel
            // reads. Callers whose blocks lie in one buffer hand that
            // buffer directly to [`hash_block_run`].
            //
            // Gather up to GATHER groups per kernel call, so one entry
            // into streaming mode covers them all.
            crate::ran(crate::Ran::Gathered);
            let packed_flags = (flags | flags_start | flags_end) as u32;
            const GATHER: usize = DEGREE / GROUP;
            let mut buf = [0u8; GATHER * GROUP * BLOCK_LEN];
            let mut group = 0;
            while group < full_groups {
                let groups = (full_groups - group).min(GATHER);
                for (i, input) in inputs[group * GROUP..][..groups * GROUP].iter().enumerate() {
                    buf[i * BLOCK_LEN..][..BLOCK_LEN].copy_from_slice(&input[..]);
                }
                // Sound: caller verified SME2 support; `buf` holds `groups * GROUP` contiguous 64-byte blocks and `out` has room for all groups.
                let lanes = unsafe {
                    ffi::blake3_servil_sme2_hash16_parents_512(
                        buf.as_ptr(),
                        key.as_ptr(),
                        counter,
                        packed_flags,
                        out[group * GROUP * OUT_LEN..].as_mut_ptr(),
                        crate::proved_groups(groups),
                    )
                };
                if !svl_ok(lanes) {
                    break;
                }
                crate::ran_kernel(ffi::blake3_servil_sme2_hash16_parents_512 as *const ());
                group += groups;
            }
            done = group * GROUP;
        } else if (2..=16).contains(&blocks) && !increment_counter.yes() {
            // Separate messages of 2 to 16 whole blocks sharing `counter`.
            // Sound: caller verified SME2 support; `inputs` holds `full_groups * GROUP` valid `N`-byte pointers and `out` was asserted large enough above.
            let lanes = unsafe {
                ffi::blake3_servil_sme2_hash16_messages_512(
                    inputs.as_ptr().cast::<*const u8>(),
                    key.as_ptr(),
                    counter,
                    flags as u64 | (flags_start as u64) << 8 | (flags_end as u64) << 16,
                    out.as_mut_ptr(),
                    crate::proved_groups(full_groups),
                    blocks as u64,
                )
            };
            if svl_ok(lanes) {
                crate::ran_kernel(ffi::blake3_servil_sme2_hash16_messages_512 as *const ());
                done = full_groups * GROUP;
            }
        }
    }

    // One-block inputs after SME2 groups, with OVERLAP_MIN or more left over:
    // the last sixteen as one more group, overlapping the one before, and
    // only the remainder's values kept. The NEON kernels for that many run
    // past the idle time (about a quarter of a microsecond) after which the
    // SME unit drops to a state about 20% slower that lasts tens of
    // microseconds, so the next SME2 work, this call's or the next one's,
    // runs slow (the slow state, in this module's documentation).
    let rest = inputs.len() - done;
    if N == BLOCK_LEN && !increment_counter.yes() && done > 0 && rest >= OVERLAP_MIN && rest < GROUP {
        let mut last = [0u8; GROUP * OUT_LEN];
        // Sound: caller verified SME2 support; `inputs.len() >= done >= GROUP` and `last` holds `GROUP * OUT_LEN` writable bytes.
        unsafe {
            hash_many(&inputs[inputs.len() - GROUP..], key, counter, increment_counter, flags, flags_start, flags_end, &mut last);
        }
        out[done * OUT_LEN..inputs.len() * OUT_LEN].copy_from_slice(&last[(GROUP - rest) * OUT_LEN..]);
        return;
    }

    if done < inputs.len() {
        let rest_counter = if increment_counter.yes() { counter + done as u64 } else { counter };
        // Sound: NEON is baseline on AArch64; `inputs[done..]` and `out[done * OUT_LEN..]` match remaining count.
        unsafe {
            crate::neon_hybrid::hash_many(&inputs[done..], key, rest_counter, increment_counter, flags, flags_start, flags_end, &mut out[done * OUT_LEN..]);
        }
    }
}

/// One-block inputs that lie one after another in `run` (whole 64-byte
/// blocks, nothing between them), each compressed alone at counter zero
/// with `flags`, their values to `out` in order: what [`hash_many`] does
/// for a table of them, without the table. Three callers hold such a run
/// in one buffer and bring it here, where they made a table before: a
/// batch of one-block messages (`many::hash_run`, at the counts it does
/// not pad for the message kernel), a tree's parents
/// (`compress_parents_parallel`), and the parents over hashers fed
/// together (`each::hash_cohort`).
///
/// The parent kernel reads a group's sixteen blocks through one pointer.
/// Here that pointer is the run's own, a borrow of every byte the kernel
/// reads; a table of sixteen separate borrows has no such pointer, which
/// is why `hash_many` copies its blocks first.
///
/// The whole groups go in one kernel call, however many they are
#[cfg(test)]
pub(crate) static PLANTED_SME2_DECLINE: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

/// (`hash_many` copies a table eight groups at a time and calls the
/// kernel for each buffer). What is left over goes as it does in
/// `hash_many`: with OVERLAP_MIN or more blocks after a group, the run's
/// last sixteen as one more group; otherwise on the NEON kernels.
///
/// Returns `true` if at least one full 16-lane SME2 group ran and was accepted
/// by the live SVL/TPIDR2 guard, or `false` if SME2 declined and NEON handled
/// the run.
///
/// Unsafe because this may only be called on CPUs that report SME2, and on
/// which NEON is also available (falls back to NEON if the calling thread's
/// SVL is not 512 bits).
pub unsafe fn hash_block_run(run: &[u8], key: &CVWords, flags: u8, out: &mut [u8]) -> bool {
    let (blocks, beyond) = run.as_chunks::<BLOCK_LEN>();
    assert!(beyond.is_empty() && blocks.len() <= out.len() / OUT_LEN, "whole blocks, and room for the value of each");
    let full_groups = blocks.len() / GROUP;
    let mut done = 0;
    if full_groups > 0 {
        #[cfg(test)]
        let declined = PLANTED_SME2_DECLINE.load(core::sync::atomic::Ordering::Relaxed);
        #[cfg(not(test))]
        let declined = false;
        // Sound: the kernel reads `full_groups * GROUP` blocks from the run's
        // first byte, through the run's own pointer, and writes as many values
        // from `out`'s first byte; the assertion above found both that long.
        let lanes = if declined {
            0
        } else {
            unsafe {
                ffi::blake3_servil_sme2_hash16_parents_512(run.as_ptr(), key.as_ptr(), 0, flags as u32, out.as_mut_ptr(), crate::proved_groups(full_groups))
            }
        };
        if svl_ok(lanes) {
            crate::ran_kernel(ffi::blake3_servil_sme2_hash16_parents_512 as *const ());
            done = full_groups * GROUP;
        }
    }
    let left = blocks.len() - done;
    // The overlapping last group, for the reason `hash_many` gives.
    if done > 0 && left >= OVERLAP_MIN {
        let mut last = [0u8; GROUP * OUT_LEN];
        // Sound: the caller's CPU, as this function requires.
        let _ = unsafe { hash_block_run(&run[(blocks.len() - GROUP) * BLOCK_LEN..], key, flags, &mut last) };
        out[done * OUT_LEN..blocks.len() * OUT_LEN].copy_from_slice(&last[(GROUP - left) * OUT_LEN..]);
        return true;
    }
    if left > 0 {
        for (chunk_idx, group) in blocks[done..].chunks(GROUP).enumerate() {
            let table: crate::stack_vec::StackVec<&[u8; BLOCK_LEN], GROUP> = group.iter().collect();
            // Sound: NEON is available wherever SME2 is, as this function
            // requires; the outputs reach `left` values past `done`.
            unsafe {
                crate::neon_hybrid::hash_many(&table, key, 0, IncrementCounter::No, flags, 0, 0, &mut out[(done + chunk_idx * GROUP) * OUT_LEN..]);
            }
        }
    }
    done > 0
}

/// Messages in slots of `blocks` whole blocks (1 to 16), every one at
/// counter zero and hashed alone (flags_start on its first block,
/// flags_end on its last), its last block `last_len` bytes long (1 to 64;
/// the slot's bytes past it zero): `lanes` holds whole groups of sixteen,
/// of which the first `out.len() / OUT_LEN` are messages whose digests go
/// to `out` and the rest (fewer than sixteen, all in the last group) spare
/// lanes whose values the kernel computes and never stores. One kernel
/// call, so one entry into streaming mode.
///
/// # Safety
/// The CPU must report SME2 (falls back to NEON if the calling thread's SVL is
/// not 512 bits); every pointer in `lanes` must reach `blocks * 64` readable
/// bytes disjoint from `out` for the duration of the call (with bytes past
/// `last_len` in the final block zeroed).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub unsafe fn hash_messages_raw(lanes: &[*const u8], blocks: usize, key: &CVWords, flags: u8, flags_start: u8, flags_end: u8, last_len: usize, out: &mut [u8]) {
    assert!((1..=16).contains(&blocks), "slots of 1 to 16 whole blocks");
    assert!((1..=BLOCK_LEN).contains(&last_len), "a last block of 1 to 64 bytes");
    let count = out.len() / OUT_LEN;
    assert!(
        out.len() % OUT_LEN == 0 && lanes.len() % GROUP == 0 && count <= lanes.len() && lanes.len() - count < GROUP,
        "whole groups of lanes, fewer than sixteen of them spare, all in the last group"
    );
    if count == 0 {
        return;
    }
    let stored = (count % GROUP) as u64;
    // Sound: caller verified SME2 support; `lanes` holds whole groups of `blocks * 64`-byte pointers and `out` holds `count * OUT_LEN` writable bytes.
    let lanes_returned = unsafe {
        ffi::blake3_servil_sme2_hash16_messages_512(
            lanes.as_ptr(),
            key.as_ptr(),
            0,
            flags as u64 | (flags_start as u64) << 8 | (flags_end as u64) << 16 | stored << 24 | ((last_len % BLOCK_LEN) as u64) << 40,
            out.as_mut_ptr(),
            crate::proved_groups(lanes.len() / GROUP),
            blocks as u64,
        )
    };
    if svl_ok(lanes_returned) {
        crate::ran_kernel(ffi::blake3_servil_sme2_hash16_messages_512 as *const ());
        return;
    }
    // Sound: NEON is baseline on AArch64; `lanes[..count]` and `out` hold `count` valid inputs/outputs.
    unsafe { crate::neon_hybrid::hash_many_raw(&lanes[..count], blocks, key, flags, flags_start, flags_end, last_len, out) };
}

/// Groups of sixteen whole chunks, each at its own first counter: group g
/// is `chunks[16 g..16 g + 16]`, chunk i of it at `counters[g] + i`, its
/// sixteen chaining values to `out[512 g..]`. One kernel call, so one
/// entry into streaming mode. Unsafe because the CPU must have SME2.
pub unsafe fn hash_groups_at(chunks: &[&[u8; CHUNK_LEN]], counters: &[u64], key: &CVWords, flags: u8, flags_start: u8, flags_end: u8, out: &mut [u8]) {
    assert!(chunks.len() == GROUP * counters.len() && out.len() == chunks.len() * OUT_LEN, "sixteen chunks and their values for each counter");
    if counters.is_empty() {
        return;
    }
    // Sound: caller verified SME2 support; `chunks`, `counters`, and `out` lengths were asserted to match `GROUP * counters.len()`.
    let lanes = unsafe {
        ffi::blake3_servil_sme2_hash16_chunks_at_512(
            chunks.as_ptr() as *const *const u8,
            key.as_ptr(),
            counters.as_ptr(),
            flags as u32 | (flags_start as u32) << 8 | (flags_end as u32) << 16,
            out.as_mut_ptr(),
            crate::proved_groups(counters.len()),
        )
    };
    if svl_ok(lanes) {
        crate::ran_kernel(ffi::blake3_servil_sme2_hash16_chunks_at_512 as *const ());
        return;
    }
    for (g, (&counter, group)) in counters.iter().zip(chunks.chunks_exact(GROUP)).enumerate() {
        // Sound: NEON is baseline on AArch64; each `group` has `GROUP` chunks and matching output slice.
        unsafe { crate::neon_hybrid::hash_many(group, key, counter, IncrementCounter::Yes, flags, flags_start, flags_end, &mut out[g * GROUP * OUT_LEN..]) };
    }
}

/// Chunks per message that [`hash_chunked_messages`] takes: 2 to 15. From
/// sixteen, one message fills an SME2 group by itself.
pub const MESSAGE_CHUNKS: core::ops::RangeInclusive<usize> = 2..=15;

/// Sixteen messages of `len` bytes each (2 to 15 chunks), hashed side by
/// side: `lanes[i]` points at message i (spare lanes repeat one), which
/// reaches `len` rounded up to whole blocks, its bytes past `len` zero;
/// the first `out.len() / OUT_LEN` lanes' digests go to `out`.
/// Chunk k of every lane goes to the message kernel at counter k (the
/// whole chunks in one call, the last chunk in a second); then each parent
/// level across the lanes, pairs gathered into sixteen contiguous blocks
/// per group, until the root, which takes ROOT. `key` and `flags` give
/// the mode (IV and 0 for plain hashing). Unsafe because the CPU must
/// report SME2 (falls back to NEON if the calling thread's SVL is not 512 bits)
/// and every pointer must reach `len` rounded up to whole blocks.
pub unsafe fn hash_chunked_messages(lanes: &[*const u8; GROUP], len: usize, key: &CVWords, flags: u8, out: &mut [u8]) {
    use crate::{CHUNK_END, CHUNK_START, PARENT, ROOT};
    let chunks = len.div_ceil(CHUNK_LEN);
    assert!(MESSAGE_CHUNKS.contains(&chunks), "messages of 2 to 15 chunks");
    let count = out.len() / OUT_LEN;
    assert!(out.len() % OUT_LEN == 0 && (1..=GROUP).contains(&count), "1 to 16 digests");
    let last_chunk = len - (chunks - 1) * CHUNK_LEN;
    let last_blocks = last_chunk.div_ceil(BLOCK_LEN);
    let last_len = last_chunk - (last_blocks - 1) * BLOCK_LEN;
    // Uninitialised scratch, written by the kernels before any read:
    // zeroing it cost more than the kernels' own stores (the SME unit
    // writing lines the core has just written).
    let mut scratch = core::mem::MaybeUninit::<ChunkedScratch>::uninit();
    let base = scratch.as_mut_ptr();
    // Sound: raw pointers into the scratch, no references to its bytes.
    let (cvs, pairs, table) = unsafe {
        (
            core::ptr::addr_of_mut!((*base).cvs) as *mut u8,
            core::ptr::addr_of_mut!((*base).pairs) as *mut u8,
            core::ptr::addr_of_mut!((*base).table) as *mut *const u8,
        )
    };
    // Sound: `cvs` holds `15 * GROUP` 32-byte slots and callers pass `k < chunks <= 15` and `lane < GROUP`.
    let cv = |k: usize, lane: usize| unsafe { cvs.add((GROUP * k + lane) * OUT_LEN) };
    let chunk_flags = flags as u64 | (CHUNK_START as u64) << 8 | (CHUNK_END as u64) << 16;
    // Sound: caller verified SME2 support and readable block-padded lane buffers; `ChunkedScratch` holds 15 chunk levels, 7 parent groups, and 15*16 pointers.
    unsafe {
        for k in 0..chunks {
            for (i, lane) in lanes.iter().enumerate() {
                table.add(k * GROUP + i).write(lane.add(k * CHUNK_LEN));
            }
        }
        // The whole chunks, one group per chunk index, the counter stepping
        // by one from group to group; then the last chunk.
        let n = ffi::blake3_servil_sme2_hash16_messages_512(table, key.as_ptr(), 0, chunk_flags | 1 << 32, cvs, (chunks - 1) as u64, 16);
        if !svl_ok(n) {
            return hash_chunked_messages_neon(lanes, len, key, flags, out);
        }
        crate::ran_kernel(ffi::blake3_servil_sme2_hash16_messages_512 as *const ());
        let last_flags = chunk_flags | ((last_len % BLOCK_LEN) as u64) << 40;
        let n = ffi::blake3_servil_sme2_hash16_messages_512(
            table.add((chunks - 1) * GROUP),
            key.as_ptr(),
            (chunks - 1) as u64,
            last_flags,
            cv(chunks - 1, 0),
            1,
            last_blocks as u64,
        );
        if !svl_ok(n) {
            return hash_chunked_messages_neon(lanes, len, key, flags, out);
        }
        crate::ran_kernel(ffi::blake3_servil_sme2_hash16_messages_512 as *const ());
        // Parent levels: node j of the next level joins nodes 2j and 2j + 1
        // (gathered into one 64-byte block per lane, sixteen per group); an
        // odd last node carries up. Down to two nodes, then the root.
        let mut nodes = chunks;
        loop {
            let parents = nodes / 2;
            for j in 0..parents {
                for i in 0..GROUP {
                    let pair = pairs.add((GROUP * j + i) * BLOCK_LEN);
                    core::ptr::copy_nonoverlapping(cv(2 * j, i), pair, OUT_LEN);
                    core::ptr::copy_nonoverlapping(cv(2 * j + 1, i), pair.add(OUT_LEN), OUT_LEN);
                }
            }
            if nodes == 2 {
                break;
            }
            if nodes % 2 == 1 {
                core::ptr::copy_nonoverlapping(cv(nodes - 1, 0), cv(parents, 0), GROUP * OUT_LEN);
            }
            let n = ffi::blake3_servil_sme2_hash16_parents_512(pairs, key.as_ptr(), 0, (flags | PARENT) as u32, cvs, crate::proved_groups(parents));
            if !svl_ok(n) {
                return hash_chunked_messages_neon(lanes, len, key, flags, out);
            }
            crate::ran_kernel(ffi::blake3_servil_sme2_hash16_parents_512 as *const ());
            nodes = parents + nodes % 2;
        }
        let n = ffi::blake3_servil_sme2_hash16_parents_512(pairs, key.as_ptr(), 0, (flags | PARENT | ROOT) as u32, cvs, 1);
        if !svl_ok(n) {
            return hash_chunked_messages_neon(lanes, len, key, flags, out);
        }
        crate::ran_kernel(ffi::blake3_servil_sme2_hash16_parents_512 as *const ());
        core::ptr::copy_nonoverlapping(cvs, out.as_mut_ptr(), count * OUT_LEN);
    }
}

/// Acquire a best-effort `Sme2Turn` for `each::hash_each_middle` whenever
/// either the chunk/root rounds (`messages.len() >= 16`) or the first non-root
/// parent round (`sum_{chunks > 2} (chunks / 2) >= 16`) can reach an SME2 group.
/// Subsequent parent rounds strictly shrink pair counts, so no later round can
/// enter SME2 without first consulting the turn.
pub(crate) fn turn_for_each_middle<I: crate::each::Item>(
    platform: crate::platform::Platform,
    items: &[I],
    messages: &[(usize, usize)],
) -> crate::platform::Sme2Turn {
    let mut first_parent_pairs = 0usize;
    for &(i, _) in messages {
        let chunks = items[i].bytes().len().div_ceil(crate::CHUNK_LEN);
        if chunks > 2 {
            first_parent_pairs += chunks / 2;
        }
    }
    crate::platform::Sme2Turn::take(platform, messages.len() >= 16 || first_parent_pairs >= 16)
}

#[cold]
#[inline(never)]
unsafe fn hash_chunked_messages_neon(lanes: &[*const u8; GROUP], len: usize, key: &CVWords, flags: u8, out: &mut [u8]) {
    let count = out.len() / OUT_LEN;
    for (i, &ptr) in lanes.iter().take(count).enumerate() {
        // Sound: caller's contract guarantees `ptr` points to at least `len` readable bytes.
        let message = unsafe { core::slice::from_raw_parts(ptr, len) };
        let digest = crate::hash_serial_on(message, key, flags, crate::platform::Platform::NEON);
        out[i * OUT_LEN..][..OUT_LEN].copy_from_slice(digest.as_bytes());
    }
}

/// [`hash_chunked_messages`]'s scratch: the chaining values of up to 15
/// nodes per lane, the gathered pairs of up to 7 parents, and the chunk
/// pointer table, on 128-byte lines (Apple's).
#[repr(C, align(128))]
struct ChunkedScratch {
    cvs: [[[u8; OUT_LEN]; GROUP]; 15],
    pairs: [[[u8; BLOCK_LEN]; GROUP]; 7],
    table: [*const u8; GROUP * 15],
}

/// Whole subtrees from this many chunks to FLAT_MAX_CHUNKS, powers of two,
/// take the flat walk (`flat_walk` / [`flat_takes`]): 32 chunks are the
/// fewest whose first parent level fills a group of 16.
pub const FLAT_MIN_CHUNKS: usize = 32;
/// The fewest chunks, a power of two, that split exactly into groups of 18
/// (the integer lane's kernel) and 16: 256 = 8 x 18 + 7 x 16. Smaller
/// subtrees take groups of 16 alone. The split's arithmetic (8 lane groups
/// per 144 chunks) makes this boundary; the dispatch test checks it.
#[cfg(test)]
pub const LANE_MIN_CHUNKS: usize = 256;
/// The most chunks the flat walk takes; its chaining values sit in the
/// 64 KiB aligned scratch buffer (`SCRATCH`). Larger subtrees are split by
/// the tree walk above it.
pub const FLAT_MAX_CHUNKS: usize = 1024;

/// Whether [`compress_subtree_flat_to_parent`] and
/// [`compress_subtree_flat_to_cv`] take an input of `len` bytes.
#[inline]
pub fn flat_takes(len: usize) -> bool {
    len.is_power_of_two() && (FLAT_MIN_CHUNKS * CHUNK_LEN..=FLAT_MAX_CHUNKS * CHUNK_LEN).contains(&len)
}

/// Whether [`compress_subtree_flat`] (which keeps `DEGREE` chaining values)
/// takes an input of `len` bytes: a whole subtree of 256, 512, or 1024
/// chunks, strictly larger than `DEGREE` so the flat walk performs at least
/// one reduction layer.
#[inline]
pub fn flat_subtree_takes(len: usize) -> bool {
    flat_takes(len) && len > DEGREE * CHUNK_LEN
}

/*
 * A whole subtree of 256 to 1024 chunks, bottom up, on SME2 alone: what
 * the walk (`tree::wide`) returns for it, its DEGREE chaining values
 * (each covering n / DEGREE chunks). The chunks go to the kernel with an
 * integer lane in groups of 18 (8 of them per 144 chunks), the rest to the
 * plain kernel in groups of 16, with nothing left over (n is a multiple of
 * 16); then each parent level from n / 2 down to DEGREE values goes to the
 * parent kernel, every level a multiple of 16. No NEON work falls between
 * SME2 kernels, so the SME unit never idles on our account (the slow
 * state, in this module's documentation). Out of line so its scratch setup
 * stays off small inputs.
 *
 * # Safety
 *
 * The CPU must support SME2 with 512-bit streaming vectors,
 * `flat_subtree_takes(input.len())` must hold (256, 512, or 1024 chunks),
 * and `out` must have room for `DEGREE * OUT_LEN` bytes.
 */
#[inline(never)]
pub unsafe fn compress_subtree_flat(input: &[u8], ahead: usize, key: &CVWords, chunk_counter: u64, flags: u8, out: &mut [u8]) -> usize {
    assert!(flat_subtree_takes(input.len()), "a whole subtree of 256 to 1024 chunks");
    // Sound: caller verified SME2 support and `out` room for `DEGREE` CVs.
    unsafe { flat_walk(input, ahead, key, chunk_counter, flags, DEGREE, out) }
}

/// The flat walk down to the subtree's two children: what
/// `compress_subtree_to_parent_node` returns for it. The levels below
/// sixteen parents run as one padded SME2 group each (lanes past the
/// level's parents compress bytes nobody reads), so no NEON or scalar work
/// falls between the SME2 kernels: 0.25 µs of other work between them puts
/// the SME unit in its slow state for the next ones (the module's
/// documentation).
///
/// # Safety
///
/// The CPU must support SME2 with 512-bit streaming vectors, and
/// [`flat_takes`]`(input.len())` must hold (32 to 1024 chunks, power of two).
#[inline(never)]
pub unsafe fn compress_subtree_flat_to_parent(input: &[u8], ahead: usize, key: &CVWords, chunk_counter: u64, flags: u8) -> [u8; crate::BLOCK_LEN] {
    let mut out = [0u8; crate::BLOCK_LEN];
    // Sound: caller verified SME2 support; `out` holds 2 CVs (`BLOCK_LEN` bytes).
    unsafe { flat_walk(input, ahead, key, chunk_counter, flags, 2, &mut out) };
    out
}

/// The flat walk down to the subtree's own chaining value, for a subtree
/// that cannot be the root (input comes before it).
///
/// # Safety
///
/// The CPU must support SME2 with 512-bit streaming vectors, and
/// [`flat_takes`]`(input.len())` must hold (32 to 1024 chunks, power of two).
#[inline(never)]
pub unsafe fn compress_subtree_flat_to_cv(input: &[u8], ahead: usize, key: &CVWords, chunk_counter: u64, flags: u8) -> crate::CVBytes {
    let mut out = [0u8; OUT_LEN];
    // Sound: caller verified SME2 support; `out` holds 1 CV (`OUT_LEN` bytes).
    unsafe { flat_walk(input, ahead, key, chunk_counter, flags, 1, &mut out) };
    out
}

/// The flat walk until `keep` chaining values remain (DEGREE, 2, or 1),
/// which it copies into `out`. `ahead` bytes of the caller's input follow
/// `input` in memory: the walk first prefetches as many of them as it
/// hashes, into L2 (the next subtree's), so they arrive while it hashes.
/// The SME unit's loads leave DRAM-resident input to come one stall after
/// another: hash() of 128 MiB not in the caches, VM, 0.188 -> 0.162 ns/B;
/// the same in the caches +0.6% (1 MiB 0.153 -> 0.154). Bytes past the
/// caller's input are never prefetched (a lone 1 MiB from DRAM ran 10%
/// slower so).
#[inline(always)]
unsafe fn flat_walk(input: &[u8], ahead: usize, key: &CVWords, chunk_counter: u64, flags: u8, keep: usize, out: &mut [u8]) -> usize {
    assert!(flat_takes(input.len()), "a whole subtree of 32 to 1024 chunks");
    assert!(keep == DEGREE || keep == 2 || keep == 1, "the flat walk keeps DEGREE, 2, or 1 chaining values");
    assert!(out.len() >= keep * OUT_LEN, "room for the chaining values kept");
    assert!(keep < input.len() / CHUNK_LEN, "the flat walk keeps fewer chaining values than its subtree has chunks");
    let n = input.len() / CHUNK_LEN;
    let mut line = input.as_ptr() as usize + input.len();
    let end = line + ahead.min(input.len());
    while line < end {
        // Sound: a prefetch never faults, whatever the address.
        unsafe { core::arch::asm!("prfm pldl2keep, [{0}]", in(reg) line, options(nostack, readonly, preserves_flags)) };
        line += 128;
    }
    if crate::platform::is_initialized() {
        if let Some(base) = thread_scratch_ptr() {
            // Sound: this thread's mapped block is 4 KiB-aligned (`SCRATCH` bytes),
            // outlives the call, and the walk calls nothing that re-enters it.
            return unsafe { walk_in(input, key, chunk_counter, flags, keep, out, n, base, SCRATCH) };
        }
    }
    // Sound: `Platform::SME2` was selected at process startup, `input`/`out`
    // cover `n` chunks and `keep` digests, and every SME2 assembly entry checks
    // the calling thread's SVL == 16 and `TPIDR2_EL0` before touching ZA (falling
    // back to NEON otherwise); `walk_on_stack` uses a call-local stack scratch
    // during startup self-test (avoiding heap allocation under Once::call_once)
    // or thread teardown after `SCRATCH_BLOCK` is gone.
    unsafe { walk_on_stack(input, key, chunk_counter, flags, keep, out, n) }
}

/// Bytes of the small flat-walk stack scratch (covers `n <= SMALL_SCRATCH_MAX_CHUNKS`
/// = 64 chunks, i.e., up to 64 KiB, saving 56 KiB of stack frame on small
/// stack-backed walks, #509).
const SMALL_SCRATCH: usize = 8 * 1024;
const SMALL_SCRATCH_MAX_CHUNKS: usize = 64;

/// 4 KiB-aligned small scratch block for `walk_on_stack_small`.
#[repr(C, align(4096))]
struct SmallScratch([core::mem::MaybeUninit<u8>; SMALL_SCRATCH]);

#[cfg(test)]
std::thread_local! {
    /// Most recent stack scratch size used by `walk_on_stack` on this thread.
    static LAST_STACK_SCRATCH_BYTES: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}

/// Zero the two CV buffers (`cvs_at` and `half_at`) inside a cold stack-backed
/// `MaybeUninit` scratch frame before calling [`walk_in`], so padded 16-parent
/// SME2 calls (`count < 32`) never read uninitialized spare CV lanes.
#[inline]
unsafe fn zero_stack_cv_scratch(base: *mut u8, n: usize, scratch_len: usize) {
    let (cvs_at, half_at) = scratch_layout(n, scratch_len);
    // Sound: `scratch_layout` proved both CV buffers (`OUT_LEN * n.max(32)` at
    // `cvs_at` and `16 * n.max(64)` at `half_at`) fit inside `base[..scratch_len]`.
    unsafe {
        core::ptr::write_bytes(base.add(cvs_at), 0, OUT_LEN * n.max(32));
        core::ptr::write_bytes(base.add(half_at), 0, 16 * n.max(64));
    }
}

/// [`walk_in`] on an 8 KiB stack scratch for small subtrees (`n <= 64` chunks),
/// out of line so the 64 KiB frame stays off the small-walk path.
#[inline(never)]
unsafe fn walk_on_stack_small(input: &[u8], key: &CVWords, chunk_counter: u64, flags: u8, keep: usize, out: &mut [u8], n: usize) -> usize {
    #[cfg(test)]
    LAST_STACK_SCRATCH_BYTES.with(|b| b.set(SMALL_SCRATCH));
    let mut block = SmallScratch([core::mem::MaybeUninit::<u8>::uninit(); SMALL_SCRATCH]);
    let base = block.0.as_mut_ptr() as *mut u8;
    // Sound: `base` points to `SMALL_SCRATCH` writable bytes; zeroing both CV
    // buffers ensures padded SME2 parent lanes never read uninitialized bytes.
    unsafe {
        zero_stack_cv_scratch(base, n, SMALL_SCRATCH);
        walk_in(input, key, chunk_counter, flags, keep, out, n, base, SMALL_SCRATCH)
    }
}

/// [`walk_in`] on the full 64 KiB stack scratch (`n > 64` chunks), out of line
/// so small subtrees and startup self-test never reserve 64 KiB on the stack.
#[inline(never)]
unsafe fn walk_on_stack_large(input: &[u8], key: &CVWords, chunk_counter: u64, flags: u8, keep: usize, out: &mut [u8], n: usize) -> usize {
    #[cfg(test)]
    LAST_STACK_SCRATCH_BYTES.with(|b| b.set(SCRATCH));
    let mut block = Scratch([core::mem::MaybeUninit::<u8>::uninit(); SCRATCH]);
    let base = block.0.as_mut_ptr() as *mut u8;
    // Sound: `base` points to `SCRATCH` writable bytes; zeroing both CV buffers
    // ensures padded SME2 parent lanes never read uninitialized bytes.
    unsafe {
        zero_stack_cv_scratch(base, n, SCRATCH);
        walk_in(input, key, chunk_counter, flags, keep, out, n, base, SCRATCH)
    }
}

/// [`walk_in`] with the scratch on the stack, selecting the 8 KiB tier for
/// `n <= 64` chunks and the 64 KiB tier for larger subtrees.
unsafe fn walk_on_stack(input: &[u8], key: &CVWords, chunk_counter: u64, flags: u8, keep: usize, out: &mut [u8], n: usize) -> usize {
    if n <= SMALL_SCRATCH_MAX_CHUNKS {
        // Sound: `n <= SMALL_SCRATCH_MAX_CHUNKS` satisfies `walk_on_stack_small`'s contract.
        unsafe { walk_on_stack_small(input, key, chunk_counter, flags, keep, out, n) }
    } else {
        // Sound: caller's contract bounds `n <= FLAT_MAX_CHUNKS` for `walk_on_stack_large`.
        unsafe { walk_on_stack_large(input, key, chunk_counter, flags, keep, out, n) }
    }
}

/// The flat walk's scratch, on a 4 KiB boundary, so the residues mod 4 KiB
/// that [`scratch_layout`] gives its buffers are their addresses' residues.
/// On 128-byte lines alone, malloc chose the residues: VM, hash(32 KiB)
/// 0.18 ns/B with the block at a multiple of 1 KiB mod 4 KiB and 0.22 at
/// 0x680, 0x700, 0xe80, 0xf00, so a process's first spawned thread (its
/// block at 0xd00) ran slow, and its main thread by chance (September 26,
/// 2026).
#[repr(C, align(4096))]
struct Scratch([core::mem::MaybeUninit<u8>; SCRATCH]);

#[cfg(test)]
std::thread_local! {
    static SCRATCH_INITIALIZED: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
}

// Each thread's scratch for the flat walk, prepared by the pool's SME2
// worker at startup or mapped on the thread's first walk. Off the stack: a
// 64 KiB stack frame is probed with a store into each page on every call, and
// those stores, landing among the buffers the SME unit is about to use, put it
// in its slow state at some stack depths (M4 Max, hash(32 KiB) 0.178-0.245
// ns/B by depth with the buffers on the stack, 0.177 at every depth off it;
// probe/stack-map, jobs 169-171). Uses POSIX `mmap` + `pthread_key_*` directly
// so `blake3-servil-core` stays `#![no_std]` with zero heap allocator use and
// kernel-guaranteed page alignment, freeing the mapping on thread exit.
#[cfg(any(target_os = "macos", target_os = "linux"))]
mod tls_scratch {
    use super::SCRATCH;
    use core::ffi::{c_int, c_void};
    use core::sync::atomic::{AtomicU8, Ordering};

    #[cfg(target_os = "macos")]
    type PthreadKey = usize;
    #[cfg(target_os = "macos")]
    type AtomicPthreadKey = core::sync::atomic::AtomicUsize;
    #[cfg(target_os = "linux")]
    type PthreadKey = u32;
    #[cfg(target_os = "linux")]
    type AtomicPthreadKey = core::sync::atomic::AtomicU32;

    const PROT_READ_WRITE: c_int = 0x3;
    #[cfg(target_os = "macos")]
    const MAP_PRIVATE_ANON: c_int = 0x1002;
    #[cfg(target_os = "linux")]
    const MAP_PRIVATE_ANON: c_int = 0x22;
    const MAP_FAILED: *mut c_void = usize::MAX as *mut c_void;

    #[cfg_attr(all(target_os = "linux", target_env = "musl", target_feature = "crt-static"), link(name = "c", kind = "static", modifiers = "-bundle"))]
    #[cfg_attr(not(all(target_os = "linux", target_env = "musl", target_feature = "crt-static")), link(name = "c"))]
    unsafe extern "C" {
        fn mmap(addr: *mut c_void, len: usize, prot: c_int, flags: c_int, fd: c_int, offset: i64) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> c_int;
    }

    #[cfg_attr(all(target_os = "linux", target_env = "musl", target_feature = "crt-static"), link(name = "c", kind = "static", modifiers = "-bundle"))]
    #[cfg_attr(not(all(target_os = "linux", target_env = "musl", target_feature = "crt-static")), link(name = "c"))]
    #[cfg_attr(all(target_os = "linux", target_env = "gnu"), link(name = "pthread"))]
    unsafe extern "C" {
        fn pthread_key_create(key: *mut PthreadKey, destructor: Option<unsafe extern "C" fn(*mut c_void)>) -> c_int;
        fn pthread_getspecific(key: PthreadKey) -> *mut c_void;
        fn pthread_setspecific(key: PthreadKey, value: *const c_void) -> c_int;
    }

    // 0 = uninit, 1 = creating, 2 = ready, 3 = failed.
    static KEY_STATE: AtomicU8 = AtomicU8::new(0);
    static KEY_VAL: AtomicPthreadKey = AtomicPthreadKey::new(0);

    unsafe extern "C" fn destroy_scratch(ptr: *mut c_void) {
        if !ptr.is_null() {
            // Sound: `ptr` was returned by `mmap(null, SCRATCH, ...)` in `get_or_init`.
            unsafe {
                let _ = munmap(ptr, SCRATCH);
            }
        }
    }

    #[inline]
    fn scratch_key() -> Option<PthreadKey> {
        match KEY_STATE.load(Ordering::Acquire) {
            2 => Some(KEY_VAL.load(Ordering::Relaxed)),
            3 => None,
            _ => init_key(),
        }
    }

    #[cold]
    #[inline(never)]
    fn init_key() -> Option<PthreadKey> {
        // Non-blocking: if another thread is currently creating the key (`Err(1)`),
        // return `None` immediately so the caller uses its stack fallback without
        // spinning (prevents priority-inversion stalls under `SCHED_FIFO`).
        match KEY_STATE.compare_exchange(0, 1, Ordering::Acquire, Ordering::Acquire) {
            Ok(_) => {
                let mut key: PthreadKey = 0;
                // Sound: `key` is valid writable storage and `destroy_scratch` has the required C ABI.
                let rc = unsafe { pthread_key_create(&raw mut key, Some(destroy_scratch)) };
                if rc == 0 {
                    KEY_VAL.store(key, Ordering::Relaxed);
                    KEY_STATE.store(2, Ordering::Release);
                    return Some(key);
                }
                KEY_STATE.store(3, Ordering::Release);
                None
            }
            Err(2) => Some(KEY_VAL.load(Ordering::Relaxed)),
            Err(_) => None,
        }
    }

    #[inline]
    pub(super) fn get_or_init() -> Option<*mut u8> {
        let key = scratch_key()?;
        // Sound: `key` was created by `pthread_key_create` and stays valid for the process lifetime.
        let existing = unsafe { pthread_getspecific(key) };
        if !existing.is_null() {
            return Some(existing.cast::<u8>());
        }
        alloc_for_thread(key)
    }

    #[cold]
    #[inline(never)]
    fn alloc_for_thread(key: PthreadKey) -> Option<*mut u8> {
        // Sound: anonymous private mapping of `SCRATCH` bytes (64 KiB, page-aligned).
        let ptr = unsafe { mmap(core::ptr::null_mut(), SCRATCH, PROT_READ_WRITE, MAP_PRIVATE_ANON, -1, 0) };
        if ptr.is_null() || ptr == MAP_FAILED || (ptr as usize) & 4095 != 0 {
            if !ptr.is_null() && ptr != MAP_FAILED {
                // Sound: unmaps the mapping just created above if alignment unexpectedly failed.
                unsafe {
                    let _ = munmap(ptr, SCRATCH);
                }
            }
            return None;
        }
        // Sound: `key` is valid and `ptr` is this thread's exclusive `SCRATCH`-byte mapping.
        if unsafe { pthread_setspecific(key, ptr) } != 0 {
            // Sound: undo mapping on `pthread_setspecific` failure so nothing leaks.
            unsafe {
                let _ = munmap(ptr, SCRATCH);
            }
            return None;
        }
        #[cfg(test)]
        let _ = super::SCRATCH_INITIALIZED.try_with(|flag| flag.set(true));
        Some(ptr.cast::<u8>())
    }
}

#[inline]
fn thread_scratch_ptr() -> Option<*mut u8> {
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    {
        tls_scratch::get_or_init()
    }
    #[cfg(any(target_os = "none", target_os = "windows"))]
    {
        None
    }
}

/// Map the calling thread's SME2 flat-walk scratch before its first task. The
/// pool's SME2 worker does this before it first parks.
pub fn prepare_thread_scratch() {
    let _ = thread_scratch_ptr();
}

/// The flat walk in `block`, SCRATCH bytes on a 4 KiB boundary, which
/// holds the pointer table at its start and the chaining values where
/// [`scratch_layout`] puts them: 1 KiB and 3 KiB mod 4 KiB, so the three
/// buffers never share an address mod 4 KiB. The kernels' 32-byte stores
/// also want 32-byte boundaries (VM, up to 21% slower off them).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn walk_in(
    input: &[u8],
    key: &CVWords,
    chunk_counter: u64,
    flags: u8,
    keep: usize,
    out: &mut [u8],
    n: usize,
    base: *mut u8,
    scratch_len: usize,
) -> usize {
    let (cvs_at, half_at) = scratch_layout(n, scratch_len);
    let table = base as *mut *const u8;
    for i in 0..n {
        // Sound: `scratch_layout` reserves `8 * n` bytes at `base` for the pointer table and `input` holds `n * CHUNK_LEN` bytes.
        unsafe { table.add(i).write(input.as_ptr().add(i * CHUNK_LEN)) };
    }
    let table = table as *const *const u8;
    // Sound: `scratch_layout` asserted `cvs_at` and `half_at` and their working buffers fit inside `scratch_len`.
    let (mut src, mut dst) = unsafe { (base.add(cvs_at), base.add(half_at)) };

    let chunk_flags = flags as u32 | (crate::CHUNK_START as u32) << 8 | (crate::CHUNK_END as u32) << 16;
    let lane_groups = 8 * (n / 144);
    let plain_groups = (n - HYBRID_GROUP * lane_groups) / GROUP;
    assert_eq!(HYBRID_GROUP * lane_groups + GROUP * plain_groups, n, "SME2 flat walk chunk partition");
    // Sound: caller verified SME2 support; `table`, `src`, `dst`, and `out` all satisfy `scratch_layout` bounds and non-overlap.
    unsafe {
        if lane_groups > 0 {
            let lanes = ffi::blake3_servil_sme2x2_hash_chunks_512(table, key.as_ptr(), chunk_counter, chunk_flags, src, crate::proved_groups(lane_groups));
            if !svl_ok(lanes) {
                return walk_in_neon(input, key, chunk_counter, flags, keep, out, n, base, scratch_len);
            }
            crate::ran_kernel(ffi::blake3_servil_sme2x2_hash_chunks_512 as *const ());
        }
        let done = HYBRID_GROUP * lane_groups;
        let lanes = ffi::blake3_servil_sme2_hash16_chunks_512(
            table.add(done),
            key.as_ptr(),
            chunk_counter + done as u64,
            chunk_flags,
            src.add(done * OUT_LEN),
            crate::proved_groups(plain_groups),
        );
        if !svl_ok(lanes) {
            return walk_in_neon(input, key, chunk_counter, flags, keep, out, n, base, scratch_len);
        }
        crate::ran_kernel(ffi::blake3_servil_sme2_hash16_chunks_512 as *const ());
        // Parent levels: pairs of adjacent chaining values, contiguous, from
        // `src` into `dst`, until `keep` values remain. A level of fewer than
        // sixteen parents reads 32 values from `src` and writes 16 into
        // `dst`, within the room scratch_layout leaves. The values past the
        // level's own are whatever the scratch holds there (on a new block,
        // bytes never written): the kernel makes parents of them, in lanes
        // of their own. A later level may hash those in turn, into lanes
        // as spare; no value kept, and no branch or address, depends on
        // one.
        let mut count = n;
        while count > keep {
            let parents = count / 2;
            let groups = parents.div_ceil(GROUP);
            let lanes = ffi::blake3_servil_sme2_hash16_parents_512(src, key.as_ptr(), 0, (flags | crate::PARENT) as u32, dst, crate::proved_groups(groups));
            if !svl_ok(lanes) {
                return walk_in_neon(input, key, chunk_counter, flags, keep, out, n, base, scratch_len);
            }
            crate::ran_kernel(ffi::blake3_servil_sme2_hash16_parents_512 as *const ());
            count = parents;
            core::mem::swap(&mut src, &mut dst);
        }
        core::ptr::copy_nonoverlapping(src, out.as_mut_ptr(), keep * OUT_LEN);
    }
    keep
}

/// Cold NEON fallback for [`walk_in`] when the calling thread's SVL is not
/// 512 bits (possible per-thread on Linux). Reuses `base` (`scratch_len` bytes)
/// with zero additional heap or large stack allocation.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn walk_in_neon(
    input: &[u8],
    key: &CVWords,
    chunk_counter: u64,
    flags: u8,
    keep: usize,
    out: &mut [u8],
    n: usize,
    base: *mut u8,
    scratch_len: usize,
) -> usize {
    let (cvs_at, half_at) = scratch_layout(n, scratch_len);
    // Sound: `scratch_layout` verified `cvs_at` and `half_at` fit in `base[..scratch_len]`.
    let (mut src, mut dst) = unsafe { (base.add(cvs_at), base.add(half_at)) };
    // Sound: `base` backs `MaybeUninit<u8>` scratch; initialize both working ranges
    // through raw pointers before forming `&mut [u8]` slices.
    unsafe {
        core::ptr::write_bytes(src, 0, n * OUT_LEN);
        core::ptr::write_bytes(dst, 0, (n / 2) * OUT_LEN);
    }
    let chunks = input.as_chunks::<CHUNK_LEN>().0;
    // Sound: `src[..n * OUT_LEN]` was just zero-initialized above and is exclusively owned.
    let src_bytes = unsafe { core::slice::from_raw_parts_mut(src, n * OUT_LEN) };
    for (g, group) in chunks.chunks(GROUP).enumerate() {
        let table: crate::stack_vec::StackVec<&[u8; CHUNK_LEN], GROUP> = group.iter().collect();
        // Sound: NEON is baseline on AArch64; `table` and `src_bytes` slice have matching `group.len()` entries.
        unsafe {
            crate::neon_hybrid::hash_many(
                &table,
                key,
                chunk_counter + (g * GROUP) as u64,
                IncrementCounter::Yes,
                flags,
                crate::CHUNK_START,
                crate::CHUNK_END,
                &mut src_bytes[g * GROUP * OUT_LEN..][..group.len() * OUT_LEN],
            );
        }
    }
    let mut count = n;
    while count > keep {
        let parents = count / 2;
        // Sound: `src[..count * OUT_LEN]` and `dst[..parents * OUT_LEN]` are disjoint initialized slices inside `base[..SCRATCH]`.
        let pairs = unsafe { core::slice::from_raw_parts(src, count * OUT_LEN) }.as_chunks::<BLOCK_LEN>().0;
        let dst_bytes = unsafe { core::slice::from_raw_parts_mut(dst, parents * OUT_LEN) };
        for (g, group) in pairs.chunks(GROUP).enumerate() {
            let table: crate::stack_vec::StackVec<&[u8; BLOCK_LEN], GROUP> = group.iter().collect();
            // Sound: NEON is baseline on AArch64; `table` and `dst_bytes` slice have matching `group.len()` entries.
            unsafe {
                crate::neon_hybrid::hash_many(
                    &table,
                    key,
                    0,
                    IncrementCounter::No,
                    flags | crate::PARENT,
                    0,
                    0,
                    &mut dst_bytes[g * GROUP * OUT_LEN..][..group.len() * OUT_LEN],
                );
            }
        }
        count = parents;
        core::mem::swap(&mut src, &mut dst);
    }
    // Sound: `src` holds `keep * OUT_LEN` initialized bytes disjoint from `out`.
    unsafe { core::ptr::copy_nonoverlapping(src, out.as_mut_ptr(), keep * OUT_LEN) };
    keep
}

/// Bytes of the flat walk's scratch: the pointer table, the chaining
/// values, and the level above them for FLAT_MAX_CHUNKS, as
/// [`scratch_layout`] places them.
const SCRATCH: usize = 64 * 1024;

/// Where the flat walk of `n` chunks keeps its chaining values and the
/// level above them, in bytes from the scratch's start (the pointer table
/// sits at 0): at 1 KiB and 3 KiB mod 4 KiB, past the table and the
/// values before them, with room for a padded group of 16 parents' inputs
/// (32 values) at either.
fn scratch_layout(n: usize, limit: usize) -> (usize, usize) {
    let cvs = (8 * n).next_multiple_of(4096) + 1024;
    let half = cvs + (32 * n.max(32)).saturating_sub(2048).next_multiple_of(4096) + 2048;
    // The offsets reserve the table and the first CV level in order.
    // Check the last buffer once against the caller's actual scratch size, before walk_in writes to scratch.
    assert!(half + 16 * n.max(64) <= limit, "the flat walk's scratch holds its buffers");
    (cvs, half)
}

#[cfg(test)]
mod scratch_layout_tests {
    use super::*;

    #[test]
    fn startup_allocates_the_scratch_before_any_walk() {
        // Startup self-test must use stack scratch rather than allocating TLS
        // `SCRATCH_BLOCK` under `Once::call_once`.
        crate::initialize();
        assert!(!SCRATCH_INITIALIZED.with(|flag| flag.get()));
        prepare_thread_scratch();
        assert!(SCRATCH_INITIALIZED.with(|flag| flag.get()));
    }

    #[test]
    #[should_panic(expected = "the flat walk's scratch holds its buffers")]
    fn an_oversize_layout_stops_before_a_kernel_can_use_it() {
        scratch_layout(2 * FLAT_MAX_CHUNKS, SCRATCH);
    }

    #[test]
    #[should_panic(expected = "the flat walk's scratch holds its buffers")]
    fn a_small_scratch_rejects_oversize_layout() {
        scratch_layout(2 * SMALL_SCRATCH_MAX_CHUNKS, SMALL_SCRATCH);
    }

    /// For every size the flat walk takes, its three buffers are where
    /// the comment says: the pointer table from 0, then the chaining
    /// values at 1 KiB mod 4 KiB, then the level above them at 3 KiB mod
    /// 4 KiB, each with the room of a padded group of sixteen parents'
    /// inputs (32 values), and all inside the scratch. A layout that puts
    /// the level above before the scratch's start is otherwise noticed
    /// only where the write faults: on macOS the tests passed with it.
    #[test]
    fn test_scratch_layout_keeps_the_buffers_apart_and_inside() {
        let mut n = FLAT_MIN_CHUNKS;
        while n <= FLAT_MAX_CHUNKS {
            let limit = if n <= SMALL_SCRATCH_MAX_CHUNKS { SMALL_SCRATCH } else { SCRATCH };
            let (cvs, half) = scratch_layout(n, limit);
            let padded = 2 * GROUP;
            assert!(8 * n <= cvs, "{n} chunks: the pointer table runs into the values");
            assert!(cvs + OUT_LEN * n.max(padded) <= half, "{n} chunks: the values run into the level above");
            assert!(half + OUT_LEN * (n / 2).max(padded) <= limit, "{n} chunks: the level above runs past the scratch");
            assert_eq!((cvs % 4096, half % 4096), (1024, 3072), "{n} chunks: the buffers' places mod 4 KiB");
            n *= 2;
        }
    }

    #[test]
    fn test_walk_on_stack_selects_small_tier_up_to_64_chunks() {
        crate::initialize();
        if !matches!(crate::platform::Platform::detect(), crate::platform::Platform::SME2) {
            return;
        }
        let data = std::vec![0x3cu8; 128 * CHUNK_LEN];
        for (chunks, want_scratch) in [(32usize, SMALL_SCRATCH), (64, SMALL_SCRATCH), (128, SCRATCH)] {
            let mut out = [0u8; 2 * OUT_LEN];
            LAST_STACK_SCRATCH_BYTES.with(|b| b.set(0));
            // Sound: SME2 was detected, `chunks` is a valid flat-walk size, and `out` holds 2 CVs.
            let kept = unsafe { walk_on_stack(&data[..chunks * CHUNK_LEN], crate::IV, 0, 0, 2, &mut out, chunks) };
            assert_eq!(kept, 2);
            assert_eq!(LAST_STACK_SCRATCH_BYTES.with(|b| b.get()), want_scratch, "chunks={chunks}");
            let mut block = [0u8; crate::BLOCK_LEN];
            block.copy_from_slice(&out);
            let mut root_cv = *crate::IV;
            crate::platform::Platform::NEON.compress_in_place(&mut root_cv, &block, crate::BLOCK_LEN as u8, 0, crate::PARENT | crate::ROOT);
            assert_eq!(crate::hasher::le_bytes(&root_cv), *blake3::hash(&data[..chunks * CHUNK_LEN]).as_bytes(), "chunks={chunks} digest");
        }
    }
}

/// Chunks per group of the kernel with an integer lane: sixteen on SME2,
/// two on the integer units (c/blake3_sme2_hybrid_aarch64.S).
pub const HYBRID_GROUP: usize = 18;

/// Prefetch the code of c/blake3_sme2_aarch64.S (its chunk, message, and
/// parent kernels, 11 KB), which a call of 16 chunks to 64 KiB runs.
pub fn prefetch_code() {
    crate::platform::prefetch_code((ffi::blake3_servil_sme2_hash16_chunks_512 as *const () as usize, &raw const ffi::blake3_servil_sme2_text_end as usize));
}

/// Fill `out`'s whole groups of sixteen 64-byte blocks with extended
/// output: block i the compression of `block` under `cv` at `counter + i`
/// with `flags` (ROOT among them) and `block_len`, both halves of the
/// state. Returns the bytes filled (a multiple of 1024; the rest is the
/// caller's). Unsafe because the CPU must report SME2 (returns 0 for NEON
/// fallback if the calling thread's SVL is not 512 bits).
pub unsafe fn xof_many(cv: &CVWords, block: &[u8; crate::BLOCK_LEN], block_len: u8, counter: u64, flags: u8, out: &mut [u8]) -> usize {
    let groups = out.len() / (GROUP * crate::BLOCK_LEN);
    if groups == 0 {
        return 0;
    }
    // Sound: `out` holds `groups` groups of sixteen blocks, and the caller
    // found SME2.
    let lanes = unsafe {
        ffi::blake3_servil_sme2_xof16_512(
            cv.as_ptr(),
            block.as_ptr(),
            counter,
            flags as u64 | (block_len as u64) << 8,
            out.as_mut_ptr(),
            crate::proved_groups(groups),
        )
    };
    if svl_ok(lanes) {
        crate::ran_kernel(ffi::blake3_servil_sme2_xof16_512 as *const ());
        groups * GROUP * crate::BLOCK_LEN
    } else {
        0
    }
}

/// Every SME2 assembly entry point, named (for the self-test's test).
#[cfg(test)]
pub(crate) fn entries() -> std::vec::Vec<(&'static str, *const ())> {
    std::vec![
        ("hash16_chunks", ffi::blake3_servil_sme2_hash16_chunks_512 as *const ()),
        ("hash16_chunks_at", ffi::blake3_servil_sme2_hash16_chunks_at_512 as *const ()),
        ("hash16_messages", ffi::blake3_servil_sme2_hash16_messages_512 as *const ()),
        ("hash16_parents", ffi::blake3_servil_sme2_hash16_parents_512 as *const ()),
        ("xof16", ffi::blake3_servil_sme2_xof16_512 as *const ()),
        ("sme2x2_chunks", ffi::blake3_servil_sme2x2_hash_chunks_512 as *const ()),
    ]
}

pub mod ffi {
    unsafe extern "C" {
        /// Return the calling thread's streaming vector length in 32-bit lanes
        /// without entering streaming mode or touching ZA / `TPIDR2_EL0`.
        pub fn blake3_servil_sme2_svl_lanes() -> u64;
        /// `blake3_servil_sme2_hash16_chunks_512` with group g's first counter
        /// `counters[g]`: separate messages' groups of sixteen chunks.
        pub fn blake3_servil_sme2_hash16_chunks_at_512(
            inputs: *const *const u8,
            key: *const u32,
            counters: *const u64,
            flags: u32,
            out: *mut u8,
            groups: u64,
        ) -> u64;
        /// Sixteen extended-output blocks per group (see xof_many).
        pub fn blake3_servil_sme2_xof16_512(cv: *const u32, block: *const u8, counter: u64, flags_len: u64, out: *mut u8, groups: u64) -> u64;
        /// Where c/blake3_sme2_aarch64.S's code ends.
        pub static blake3_servil_sme2_text_end: u8;
        /// Eighteen whole chunks per group, sixteen on the SME2 lanes and
        /// two on the integer units beside them (generated by
        /// tools/gen_sme2_hybrid.py). `inputs` is a table of `18 * groups`
        /// chunk pointers; otherwise as `blake3_servil_sme2_hash16_chunks_512`.
        pub fn blake3_servil_sme2x2_hash_chunks_512(inputs: *const *const u8, key: *const u32, counter: u64, flags: u32, out: *mut u8, groups: u64) -> u64;

        /// Sixteen separate messages of `blocks` whole blocks (1 to 16) per
        /// group, every one at `counter`. `inputs` is a table of
        /// `16 * groups` message pointers; `flags` packs as for
        /// `blake3_servil_sme2_hash16_chunks_512`, flags_end on each message's last
        /// block. Writes `16 * groups` 32-byte chaining values to `out`,
        /// or, when bits 24 to 31 of `flags` hold k (1 to 15), the last
        /// group's first k alone. Bits 32 to 39 of `flags` step the counter
        /// from one group to the next (0: every group at `counter`); bits
        /// 40 to 47 give the last block's length, 1 to 63 (0: 64), its
        /// bytes past that length zero.
        /// Returns the streaming vector length in 32-bit lanes.
        pub fn blake3_servil_sme2_hash16_messages_512(
            inputs: *const *const u8,
            key: *const u32,
            counter: u64,
            flags: u64,
            out: *mut u8,
            groups: u64,
            blocks: u64,
        ) -> u64;

        /// Sixteen whole 1024-byte chunks per group. `inputs` is a table of
        /// `16 * groups` chunk pointers; `counter` applies to the first chunk
        /// and increments per chunk; `flags` packs `flags | flags_start << 8
        /// | flags_end << 16`. Writes `16 * groups` 32-byte chaining values
        /// to `out`. Returns the streaming vector length in 32-bit lanes.
        pub fn blake3_servil_sme2_hash16_chunks_512(inputs: *const *const u8, key: *const u32, counter: u64, flags: u32, out: *mut u8, groups: u64) -> u64;

        /// Sixteen parent compressions per group. `pairs` points at
        /// `16 * groups` adjacent 64-byte parent blocks; `counter` is used
        /// unchanged for every block; `flags` are the parent flags. Writes
        /// `16 * groups` 32-byte chaining values to `out`. Returns the
        /// streaming vector length in 32-bit lanes.
        pub fn blake3_servil_sme2_hash16_parents_512(pairs: *const u8, key: *const u32, counter: u64, flags: u32, out: *mut u8, groups: u64) -> u64;
    }
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn flat_subtree_takes_requires_more_than_degree_chunks() {
        for chunks in [0usize, 1, 16, 32, 64, 128, 129, 255, 257, 2048] {
            assert!(!flat_subtree_takes(chunks * CHUNK_LEN), "{chunks} chunks must not be admitted");
        }
        for chunks in [256usize, 512, 1024] {
            assert!(flat_subtree_takes(chunks * CHUNK_LEN), "{chunks} chunks must be admitted");
        }
    }

    #[test]
    fn svl_ok_accepts_only_sixteen_lanes() {
        assert!(svl_ok(16));
        for lanes in [0, 4, 8, 15, 17, 32, 64] {
            assert!(!svl_ok(lanes), "lanes={lanes}");
        }
    }

    /// The cold NEON fallback helpers used when a Linux thread's SVL is not
    /// 512 bits produce exact BLAKE3 chaining values and digests on every
    /// AArch64 host.
    #[test]
    fn neon_fallbacks_match_blake3_reference() {
        crate::initialize();
        let mut scratch = Scratch([core::mem::MaybeUninit::uninit(); SCRATCH]);
        let base = scratch.0.as_mut_ptr() as *mut u8;
        let mut data = std::vec![0u8; 256 * CHUNK_LEN];
        crate::test::paint_test_input(&mut data);
        for &(chunks, keep) in &[(32usize, 1usize), (32, 2), (64, 2), (256, DEGREE)] {
            let input = &data[..chunks * CHUNK_LEN];
            let mut out = std::vec![0u8; keep * OUT_LEN];
            let got_keep = unsafe { walk_in_neon(input, crate::IV, 0, 0, keep, &mut out, chunks, base, SCRATCH) };
            assert_eq!(got_keep, keep);
            let sub_len = (chunks / keep) * CHUNK_LEN;
            for i in 0..keep {
                let tree = crate::throughput::TreeHasher::new(crate::Mode::Plain).on_this_core();
                let level = (sub_len / CHUNK_LEN).trailing_zeros();
                let cv = tree.subtree_cv(level, i as u64, &input[i * sub_len..][..sub_len]);
                assert_eq!(&out[i * OUT_LEN..][..OUT_LEN], cv.as_bytes(), "chunks={chunks} keep={keep} idx={i}");
            }
        }
        // Chunked-messages NEON fallback across 2, 3, and 15 chunks.
        for len in [2 * CHUNK_LEN, 2 * CHUNK_LEN + 137, 15 * CHUNK_LEN - 19] {
            let slot = len.next_multiple_of(BLOCK_LEN);
            let mut msgs = std::vec![0u8; GROUP * slot];
            for i in 0..GROUP {
                crate::test::paint_test_input(&mut msgs[i * slot..][..len]);
                msgs[i * slot] ^= i as u8;
            }
            let mut ptrs = [core::ptr::null::<u8>(); GROUP];
            for i in 0..GROUP {
                ptrs[i] = msgs[i * slot..].as_ptr();
            }
            let mut out = [[0u8; OUT_LEN]; GROUP];
            unsafe { hash_chunked_messages_neon(&ptrs, len, crate::IV, 0, out.as_flattened_mut()) };
            for i in 0..GROUP {
                assert_eq!(out[i], *blake3::hash(&msgs[i * slot..][..len]).as_bytes(), "len={len} lane={i}");
            }
        }
    }

    /// On SME2 hardware (such as Apple M4/M6), verify the AAPCS64 private-ZA
    /// lazy-save contract on real silicon:
    /// 1. `svl_lanes()` leaves `TPIDR2_EL0` and live ZA untouched.
    /// 2. Nonzero AAPCS64 reserved bytes `[10..15]` cause tested working kernels
    ///    (chunks, x2, packed16/32/64, counter, and keyed chunks) to decline
    ///    (returning 0) with `TPIDR2_EL0` and live ZA untouched.
    /// 3. Every SME2 assembly entry point commits all 64 distinct slices of
    ///    dormant caller ZA into `za_save_buffer` bit-for-bit, clears
    ///    `TPIDR2_EL0`, and computes exact BLAKE3 digests.
    #[test]
    fn dormant_caller_za_is_lazily_saved_by_every_sme2_kernel() {
        crate::initialize();
        if !crate::platform::sme2_detected() {
            return;
        }
        #[repr(C, align(16))]
        struct Tpidr2Block {
            za_save_buffer: *mut u8,
            num_za_save_slices: u16,
            reserved: [u8; 6],
        }
        #[repr(C, align(64))]
        struct ZaBuf([u8; 64 * 64]);

        // 64 distinct 64-byte rows (every row encodes its row index 0..64).
        let mut expected = ZaBuf([0u8; 4096]);
        for row in 0..64usize {
            for col in 0..64usize {
                expected.0[row * 64 + col] = (row as u8).wrapping_mul(17).wrapping_add(col as u8).wrapping_add(0x3D);
            }
        }

        // Load `expected` into ZA slices 0..64, arm TPIDR2_EL0 (with `reserved`),
        // run `op`, disarm TPIDR2_EL0 before any Rust assertion, and verify
        // either lazy-save commit (`expect_saved == true`) or untouched live ZA
        // (`expect_saved == false`).
        let run_with_dormant_za = |reserved: [u8; 6], expect_saved: bool, op: &mut dyn FnMut() -> u64| -> u64 {
            let mut saved = ZaBuf([0u8; 4096]);
            let mut live_after = ZaBuf([0u8; 4096]);
            let mut block = Tpidr2Block { za_save_buffer: saved.0.as_mut_ptr(), num_za_save_slices: 64, reserved };
            let block_ptr = &mut block as *mut Tpidr2Block as u64;
            let after_tpidr2: u64;
            let ret: u64;
            unsafe {
                core::arch::asm!(
                    ".arch_extension sme",
                    "smstart za",
                    "mov w12, #0",
                    "1:",
                    "ldr za[w12, 0], [{src}]",
                    "addsvl {src}, {src}, #1",
                    "add w12, w12, #1",
                    "cmp w12, #64",
                    "b.lo 1b",
                    "msr tpidr2_el0, {blk}",
                    src = inout(reg) expected.0.as_ptr() => _,
                    blk = in(reg) block_ptr,
                    out("w12") _,
                    options(nostack),
                );
                ret = op();
                core::arch::asm!(
                    ".arch_extension sme",
                    "mrs {out}, tpidr2_el0",
                    "msr tpidr2_el0, xzr",
                    out = out(reg) after_tpidr2,
                    options(nostack),
                );
                if !expect_saved {
                    core::arch::asm!(
                        ".arch_extension sme",
                        "mov w12, #0",
                        "1:",
                        "str za[w12, 0], [{dst}]",
                        "addsvl {dst}, {dst}, #1",
                        "add w12, w12, #1",
                        "cmp w12, #64",
                        "b.lo 1b",
                        dst = inout(reg) live_after.0.as_mut_ptr() => _,
                        out("w12") _,
                        options(nostack),
                    );
                }
                core::arch::asm!(".arch_extension sme", "smstop za", options(nostack));
            }
            if expect_saved {
                assert_eq!(after_tpidr2, 0, "kernel must clear TPIDR2_EL0 after saving dormant ZA");
                assert_eq!(saved.0, expected.0, "kernel must preserve every byte of all 64 dormant ZA slices");
            } else {
                assert_eq!(after_tpidr2, block_ptr, "declined/probe call must leave TPIDR2_EL0 intact");
                assert!(saved.0.iter().all(|&b| b == 0), "declined/probe call must not touch za_save_buffer");
                assert_eq!(live_after.0, expected.0, "declined/probe call must leave live ZA bytes intact");
            }
            ret
        };

        // 1. Side-effect-free SVL probe leaves TPIDR2_EL0 and live ZA untouched.
        assert_eq!(run_with_dormant_za([0; 6], false, &mut || unsafe { svl_lanes() }), 16);

        // 2. Every SME2 assembly kernel: first decline on nonzero reserved byte
        //    leaving TPIDR2_EL0 and live ZA untouched; then commit dormant ZA
        //    on a zero-reserved block and produce exact BLAKE3 digests.
        let mut chunks_buf = std::vec![0u8; 18 * CHUNK_LEN];
        crate::test::paint_test_input(&mut chunks_buf);
        let chunk_ptrs: std::vec::Vec<*const u8> = (0..18).map(|i| chunks_buf[i * CHUNK_LEN..].as_ptr()).collect();
        let mut out_18 = [[0u8; OUT_LEN]; 18];
        let counters = [0u64];
        let chunk_flags = (crate::CHUNK_START as u32) << 8 | (crate::CHUNK_END as u32) << 16;

        // Nonzero reserved byte in TPIDR2 block -> return 0, ZA untouched.
        assert_eq!(
            run_with_dormant_za([1, 0, 0, 0, 0, 0], false, &mut || unsafe {
                ffi::blake3_servil_sme2_hash16_chunks_512(chunk_ptrs.as_ptr(), crate::IV.as_ptr(), 0, chunk_flags, out_18.as_flattened_mut().as_mut_ptr(), 1)
            }),
            0
        );
        assert_eq!(
            run_with_dormant_za([0, 0, 0, 0, 0, 1], false, &mut || unsafe {
                ffi::blake3_servil_sme2x2_hash_chunks_512(chunk_ptrs.as_ptr(), crate::IV.as_ptr(), 0, chunk_flags, out_18.as_flattened_mut().as_mut_ptr(), 1)
            }),
            0
        );

        let root_flags = crate::CHUNK_START as u64 | ((crate::CHUNK_END | crate::ROOT) as u64) << 16;
        assert_eq!(
            run_with_dormant_za([0; 6], true, &mut || unsafe {
                ffi::blake3_servil_sme2_hash16_chunks_512(chunk_ptrs.as_ptr(), crate::IV.as_ptr(), 0, chunk_flags, out_18.as_flattened_mut().as_mut_ptr(), 1)
            }),
            16
        );
        assert_eq!(
            run_with_dormant_za([0; 6], true, &mut || unsafe {
                ffi::blake3_servil_sme2_hash16_chunks_at_512(
                    chunk_ptrs.as_ptr(),
                    crate::IV.as_ptr(),
                    counters.as_ptr(),
                    chunk_flags,
                    out_18.as_flattened_mut().as_mut_ptr(),
                    1,
                )
            }),
            16
        );
        assert_eq!(
            run_with_dormant_za([0; 6], true, &mut || unsafe {
                ffi::blake3_servil_sme2_hash16_messages_512(
                    chunk_ptrs.as_ptr(),
                    crate::IV.as_ptr(),
                    0,
                    root_flags,
                    out_18.as_flattened_mut().as_mut_ptr(),
                    1,
                    1,
                )
            }),
            16
        );
        assert_eq!(out_18[0], *blake3::hash(&chunks_buf[..BLOCK_LEN]).as_bytes());
        assert_eq!(
            run_with_dormant_za([0; 6], true, &mut || unsafe {
                ffi::blake3_servil_sme2_hash16_parents_512(
                    chunks_buf.as_ptr(),
                    crate::IV.as_ptr(),
                    0,
                    (crate::PARENT | crate::ROOT) as u32,
                    out_18.as_flattened_mut().as_mut_ptr(),
                    1,
                )
            }),
            16
        );
        let mut xof_out = [0u8; 16 * BLOCK_LEN];
        assert_eq!(
            run_with_dormant_za([0; 6], true, &mut || unsafe {
                ffi::blake3_servil_sme2_xof16_512(
                    crate::IV.as_ptr(),
                    chunks_buf.as_ptr(),
                    0,
                    (crate::CHUNK_START | crate::CHUNK_END | crate::ROOT) as u64 | (64u64 << 8),
                    xof_out.as_mut_ptr(),
                    1,
                )
            }),
            16
        );
        let mut xof_want = [0u8; 16 * BLOCK_LEN];
        blake3::Hasher::new().update(&chunks_buf[..BLOCK_LEN]).finalize_xof().fill(&mut xof_want);
        assert_eq!(xof_out, xof_want);
        assert_eq!(
            run_with_dormant_za([0; 6], true, &mut || unsafe {
                ffi::blake3_servil_sme2x2_hash_chunks_512(chunk_ptrs.as_ptr(), crate::IV.as_ptr(), 0, chunk_flags, out_18.as_flattened_mut().as_mut_ptr(), 1)
            }),
            16
        );
        let packed_flags = (crate::CHUNK_START | crate::CHUNK_END | crate::ROOT) as u32;
        for len in [16usize, 32, 64] {
            assert_eq!(
                run_with_dormant_za([0, 0, 1, 0, 0, 0], false, &mut || unsafe {
                    crate::ffi_packed::call_sme2_packed(len, chunks_buf.as_ptr(), crate::IV.as_ptr(), packed_flags, out_18.as_flattened_mut().as_mut_ptr(), 1)
                }),
                0
            );
            assert_eq!(
                run_with_dormant_za([0; 6], true, &mut || unsafe {
                    crate::ffi_packed::call_sme2_packed(len, chunks_buf.as_ptr(), crate::IV.as_ptr(), packed_flags, out_18.as_flattened_mut().as_mut_ptr(), 1)
                }),
                16
            );
            assert_eq!(out_18[0], *blake3::hash(&chunks_buf[..len]).as_bytes());
            // Also verify 16-byte truncated output mode (`0x100` flag bit) on packed64.
            if len == 64 {
                let mut out_t16 = [[0u8; 16]; 16];
                assert_eq!(
                    run_with_dormant_za([0, 0, 0, 1, 0, 0], false, &mut || unsafe {
                        crate::ffi_packed::call_sme2_packed(
                            len,
                            chunks_buf.as_ptr(),
                            crate::IV.as_ptr(),
                            packed_flags | 0x100,
                            out_t16.as_flattened_mut().as_mut_ptr(),
                            1,
                        )
                    }),
                    0
                );
                assert!(out_t16.iter().all(|s| *s == [0u8; 16]), "declined packed64 trunc16 must leave output untouched");
                assert_eq!(
                    run_with_dormant_za([0; 6], true, &mut || unsafe {
                        crate::ffi_packed::call_sme2_packed(
                            len,
                            chunks_buf.as_ptr(),
                            crate::IV.as_ptr(),
                            packed_flags | 0x100,
                            out_t16.as_flattened_mut().as_mut_ptr(),
                            1,
                        )
                    }),
                    16
                );
                assert_eq!(out_t16[0], blake3::hash(&chunks_buf[..64]).as_bytes()[..16]);
            }
        }

        // Multi-group keyed SME2 chunk kernel (#336): blake3_servil_sme2_chunks_keyed.
        let keyed_keys: [[u32; 8]; 1] = [[0x2468_ace0, 0x1357_9bdf, 0xfedc_ba98, 0x7654_3210, 0x89ab_cdef, 0x0123_4567, 0x55aa_33cc, 0xaa55_cc33]];
        let keyed_flags = [crate::KEYED_HASH];
        let keyed_counters = [0x0000_0001_ffff_fff8u64];
        out_18.fill([0u8; OUT_LEN]);
        assert_eq!(
            run_with_dormant_za([0, 0, 0, 0, 1, 0], false, &mut || unsafe {
                crate::ffi_output::call_sme2_chunks_keyed(
                    chunk_ptrs.as_ptr(),
                    keyed_counters.as_ptr(),
                    keyed_keys.as_ptr(),
                    keyed_flags.as_ptr(),
                    out_18.as_flattened_mut().as_mut_ptr(),
                    1,
                )
            }),
            0
        );
        assert_eq!(
            run_with_dormant_za([0; 6], true, &mut || unsafe {
                crate::ffi_output::call_sme2_chunks_keyed(
                    chunk_ptrs.as_ptr(),
                    keyed_counters.as_ptr(),
                    keyed_keys.as_ptr(),
                    keyed_flags.as_ptr(),
                    out_18.as_flattened_mut().as_mut_ptr(),
                    1,
                )
            }),
            16
        );
        for lane in 0..16 {
            let mut cv = keyed_keys[0];
            let ctr = keyed_counters[0] + lane as u64;
            for blk in 0..16 {
                let f = keyed_flags[0]
                    | if blk == 0 {
                        crate::CHUNK_START
                    } else if blk == 15 {
                        crate::CHUNK_END
                    } else {
                        0
                    };
                let b: &[u8; BLOCK_LEN] = chunks_buf[lane * CHUNK_LEN + blk * BLOCK_LEN..][..BLOCK_LEN].try_into().unwrap();
                crate::platform::Platform::NEON.compress_in_place(&mut cv, b, 64, ctr, f);
            }
            assert_eq!(out_18[lane], crate::hasher::le_bytes(&cv), "chunks_keyed dormant-ZA lane {lane}");
        }
    }
}
