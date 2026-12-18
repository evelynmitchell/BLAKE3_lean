//! Many messages of one length, one digest each: [`crate::hash_many`]
//! and the pool's pieces of it.
//!
//! Each message sits in a slot of whole blocks ([`slot_len`]), zero past
//! its end, so every kernel reads whole blocks in place and records the
//! last block's true length. A message of up to a chunk is one chunk, the
//! shape the kernels hash many lanes at a time: sixteen per group on
//! SME2's 512-bit streaming vectors, several beside the integer units on
//! the NEON hybrids, up to [`TABLE`] per call so one entry into streaming
//! mode covers eight groups. Messages of 2 to 15 chunks go side by side on
//! SME2; others through the same code as [`crate::hash`], one at a time.

use crate::platform::Platform;
use crate::{BLOCK_LEN, CHUNK_END, CHUNK_LEN, CHUNK_START, CVWords, IncrementCounter, OUT_LEN, ROOT};

/// Most messages per platform call: eight SME2 groups per entry into
/// streaming mode, the same as the tree walk's `sme2::DEGREE`. Measured on
/// the 16-vCPU VM at 1024 one-block messages, ns per message: 128 → 9.7,
/// 256 → 10.2, 512 and 1024 → 12.5. The slowdown follows the run length
/// handed to the platform, with the kernel call's own group count, the
/// frame size, the buffers' alignment, and the loops below each ruled out
/// by measurement; what remains is scanning far ahead of the kernel. On an
/// M4 the entry into streaming mode costs about a microsecond, so a longer
/// run may pay there; measure before changing this.
pub(crate) const TABLE: usize = 128;

/// The bytes each message of `len` bytes takes in a batch: `len` rounded up
/// to whole blocks, one block for an empty message.
///
/// Panics if `len` cannot be rounded up to a multiple of [`BLOCK_LEN`] without
/// overflowing `usize`.
#[inline(always)]
pub(crate) fn slot_len(len: usize) -> usize {
    len.checked_next_multiple_of(BLOCK_LEN).expect("batch slot length overflow").max(BLOCK_LEN)
}

/// hash_many's contract on its input: `count` slots of `slot` bytes for
/// messages of `len` bytes (checked in every build: the kernels read
/// them), each slot's bytes past its message zero (checked in debug
/// builds: a Batch keeps them so). A slot is whole blocks (`slot_len`),
/// or a tightly packed sub-block message (16 or 32 bytes). A contiguous
/// 64-byte message already occupies exactly one whole block.
#[inline]
pub fn assert_slots(input: &[u8], len: usize, slot: usize, count: usize) {
    // Checked in every build: the kernels take a slot's size from `len` and
    // read `slot * count` bytes from `input`. A slot of another size, or an
    // input of another length, would read past its end or leave the kernels'
    // table of slots unwritten (BLAKE3 #419: a 2-byte input called a 64-byte
    // message crashed 0.9.0).
    assert!(slot == slot_len(len) || packed(len, slot), "a slot is whole blocks or a packed message");
    assert_eq!(Some(input.len()), slot.checked_mul(count), "input holds one slot per output");
    // Every caller's slots come from a Batch (throughput's calls, the
    // stream's batches) or from the crate's own buffers, which keep them
    // zero past each nonempty message (BLAKE3 #205; empty messages ignore
    // their slot bytes per `Batch::from_blocks`): checked in debug builds.
    // Debug-only: O(count * padding) scan over every batch slot's padding
    // bytes; too expensive per batch call in release, where Batch/Part types
    // guarantee zero padding for safe callers.
    debug_assert!(
        len % BLOCK_LEN == 0 || slot == len || input.chunks_exact(slot).all(|s| s[len..].iter().all(|&b| b == 0)),
        "every slot's bytes past its message are zero"
    );
}

/// Whether messages of `len` bytes at a stride of `slot` are packed: the
/// stride is the message, one of the two sub-block supported packed widths
/// (16 or 32 bytes), so the block's remaining bytes are not in memory
/// (`Packed` or `&[[u8; N]]`).
#[inline]
pub(crate) fn packed(len: usize, slot: usize) -> bool {
    matches!(len, 16 | 32) && slot == len
}

/// `outputs[i] = hash(input[i * slot..][..len])` for every message, with
/// `slot = slot_len(len)`, in the mode of `key` and `flags` (IV and 0 for
/// plain hashing), on `platform`: messages of up to a chunk go to
/// the kernels TABLE at a time, 2 to 15 chunks side by side on SME2, others
/// through the one-message path. Requires `input.len() == slot *
/// outputs.len()` and every slot's bytes past `len` zero (a Batch's, or
/// the crate's own).
pub fn hash_many_on(input: &[u8], len: usize, slot: usize, key: &CVWords, flags: u8, outputs: &mut [[u8; OUT_LEN]], platform: Platform) {
    // One-block messages first, on the path they took before slots (a
    // shared entry cost 64 B x 3 7% in the regression check).
    if len == BLOCK_LEN && outputs.len() >= 2 {
        crate::ran(crate::Ran::BlockRun);
        assert_slots(input, len, slot, outputs.len());
        #[cfg(target_arch = "x86_64")]
        if matches!(platform, Platform::AVX512 { .. }) && outputs.len() >= 16 {
            return hash_run_packed64(input, key, flags, outputs, platform);
        }
        // Non-Apple AArch64 NEON (`!apple_cores()`, e.g. AmpereOne/Neoverse)
        // has no SME2 turn contention and wins cleanly from 11 messages upward
        // (-9.6%..-13.2%). On Apple Silicon (`apple_cores()`), `hash_run`
        // already uses Apple-tuned FEAT_SHA3 `eor3` plans alongside `Sme2Turn`
        // / `Pipeline` (`neon_p11_packed64` caused +17% on `shared-os|LentBatches|64`
        // and +23% on `solo|ContinuousBatches|16384` on Apple M6).
        #[cfg(target_arch = "aarch64")]
        if matches!(platform, Platform::NEON { .. }) && !crate::neon_hybrid::apple_cores() && outputs.len() >= 11 {
            return hash_run_packed64(input, key, flags, outputs, platform);
        }
        for (messages, digests) in input.chunks(BLOCK_LEN * TABLE).zip(outputs.chunks_mut(TABLE)) {
            let _ = hash_run(messages, key, flags, digests, platform);
        }
        return;
    }
    assert_slots(input, len, slot, outputs.len());
    // Empty and single-message batches finish directly without checking packed
    // SIMD group paths, empty-message fill, or out-of-line multi-chunk dispatch.
    if outputs.len() <= 1 {
        if let Some(first) = outputs.first_mut() {
            crate::ran(crate::Ran::MessageAlone);
            *first = *crate::hash_serial_on(&input[..len], key, flags, platform).as_bytes();
        }
        return;
    }
    if packed(len, slot) {
        return hash_packed(input, len, key, flags, outputs, platform);
    }
    // Empty messages: the NEON plans take a last block of 1 to 64 bytes
    // (hash_many_in's contract), so without this arm a batch of them stops
    // there (#251: CI's Cortex-A72, and every NEON machine since the pair
    // kernels left).
    if len == 0 {
        outputs.fill(*crate::hash_serial_on(&[], key, flags, platform).as_bytes());
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if chunked(len) && platform.is_sme2() && outputs.len() >= sme2_chunked_min(len) {
        return hash_chunked(input, len, key, flags, outputs, platform);
    }
    #[cfg(target_arch = "aarch64")]
    if (CHUNK_LEN + 1..=2 * CHUNK_LEN).contains(&len) {
        return hash_two_chunks(input, len, key, flags, outputs);
    }
    if len > CHUNK_LEN {
        #[cfg(target_arch = "x86_64")]
        return hash_long_or_single(input, len, key, flags, outputs, platform);
        #[cfg(not(target_arch = "x86_64"))]
        {
            for (i, output) in outputs.iter_mut().enumerate() {
                *output = *crate::hash_serial_on(&input[i * slot..][..len], key, flags, platform).as_bytes();
            }
            return;
        }
    }
    crate::ran(crate::Ran::ShortRun);
    let last_len = len - (slot - BLOCK_LEN);
    #[cfg(target_arch = "x86_64")]
    if slot > BLOCK_LEN && last_len < BLOCK_LEN && outputs.len() >= crate::ffi_output::X86_PAD8_MIN {
        let width = crate::ffi_output::lanes(platform);
        if width != 0 {
            crate::ffi_output::multi_block_short_last(input, slot, key, flags, last_len, outputs, platform, width);
            return;
        }
    }
    let blocks = slot / BLOCK_LEN;
    for (messages, digests) in input.chunks(slot * TABLE).zip(outputs.chunks_mut(TABLE)) {
        if blocks == 1 {
            hash_run_short(messages, key, flags, digests, platform, last_len);
            continue;
        }
        #[cfg(target_arch = "x86_64")]
        x86_blocks::hash_blocks_x86(messages, blocks, key, flags, digests, platform, last_len);
        #[cfg(target_arch = "aarch64")]
        hash_blocks(messages, blocks, key, flags, digests, platform, last_len);
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        for (j, digest) in digests.iter_mut().enumerate() {
            *digest = *crate::hash_serial_on(&messages[j * slot..][..len], key, flags, platform).as_bytes();
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86_blocks {
    use super::*;

    /// Hash `outputs.len()` equal-length multi-block messages (`2..=16` blocks) on
    /// x86-64: partial final blocks (`last_len < BLOCK_LEN`) hash serially at exact
    /// logical length, whole-chunk (`16`-block) runs delegate to
    /// `hash_many_rounded`, and whole-block `2..=15`-block runs dispatch through
    /// `pair::hash_many_blocks`.
    #[inline(never)]
    pub(crate) fn hash_blocks_x86(
        messages: &[u8],
        blocks: usize,
        key: &CVWords,
        flags: u8,
        outputs: &mut [[u8; OUT_LEN]],
        platform: Platform,
        last_len: usize,
    ) {
        let count = outputs.len();
        assert!((2..=16).contains(&blocks) && (1..=BLOCK_LEN).contains(&last_len), "x86 multi-block shape out of range");
        let slot = blocks * BLOCK_LEN;
        assert_eq!(messages.len(), count.checked_mul(slot).expect("slot byte count fits"), "exact slot bytes for count outputs");
        if count == 0 {
            return;
        }
        if last_len != BLOCK_LEN {
            let len = slot - BLOCK_LEN + last_len;
            for (output, message) in outputs.iter_mut().zip(messages.chunks_exact(slot)) {
                *output = *crate::hash_serial_on(&message[..len], key, flags, platform).as_bytes();
            }
            return;
        }
        let flags_end = CHUNK_END | ROOT;
        if blocks == 16 {
            // Whole-chunk batches delegate to `hash_many_rounded` (preserving
            // Zen 5 `hash32` for 17..=31).
            let mut lanes = crate::stack_vec::StackVec::<&[u8; CHUNK_LEN], TABLE>::new();
            lanes.extend(messages.chunks_exact(CHUNK_LEN).map(|m| m.try_into().expect("CHUNK_LEN chunk")));
            crate::hash_many_rounded(platform, &lanes, key, 0, crate::IncrementCounter::No, flags, CHUNK_START, flags_end, outputs.as_flattened_mut());
            return;
        }
        if count == 3 {
            let last = messages[2 * slot..].as_ptr();
            let spare = [messages.as_ptr(), messages[slot..].as_ptr(), last, last];
            let mut scratch = [[0u8; OUT_LEN]; 4];
            // Sound: every pointer in `spare` reaches `blocks` whole blocks inside `messages`, and `platform` is detected.
            unsafe { crate::pair::hash_many_blocks(platform, &spare, blocks, key, 0, false, flags, CHUNK_START, flags_end, scratch.as_flattened_mut()) };
            outputs.copy_from_slice(&scratch[..3]);
            return;
        }
        let mut ptrs = crate::stack_vec::StackVec::<*const u8, TABLE>::new();
        ptrs.extend(messages.chunks_exact(slot).map(|m| m.as_ptr()));
        assert_eq!(ptrs.len(), count, "one message per output");
        let (full, target) = round_x86_blocks(platform, blocks, count);
        if target == 0 {
            // Sound: every pointer in `ptrs` reaches `blocks` whole blocks inside `messages`, and `platform` is a detected x86-64 ISA.
            unsafe {
                crate::pair::hash_many_blocks(platform, &ptrs, blocks, key, 0, false, flags, CHUNK_START, flags_end, outputs.as_flattened_mut());
            }
            return;
        }
        // Sound: every pointer in `ptrs` reaches `blocks` whole blocks inside `messages`, and `platform` is a detected x86-64 ISA.
        unsafe { hash_blocks_rounded_x86(&ptrs, blocks, full, target, key, flags, flags_end, outputs, platform) };
    }

    /// Compute `(full_prefix_lanes, rounded_tail_width)` once for x86-64 multi-block
    /// (`2..=15` blocks) batches across AVX-512, AVX2, and SSE4.1. Returns `(0, 0)`
    /// when no tail rounding applies (exact widths, `1..=2` remainders, or
    /// `128..192 B` `n = 9..=10` remainders on AVX-512 where `8 + 1/2` avoids
    /// wide-kernel setup overhead).
    pub(crate) fn round_x86_blocks(platform: Platform, blocks: usize, count: usize) -> (usize, usize) {
        let widest = match platform {
            Platform::AVX512 => 16,
            Platform::AVX2 => 8,
            Platform::SSE41 => 4,
        };
        let rem = count % widest;
        let target = match rem {
            3 => 4,
            5..=7 => 8,
            9..=10 if blocks >= 4 => 16,
            11..=15 => 16,
            _ => 0,
        };
        if target == 0 { (0, 0) } else { (count - rem, target) }
    }

    /// Out-of-line x86-64 rounded-tail batch helper (`2..=15` blocks, `target > 0`)
    /// built over `pair::hash_many_blocks` with width-sized stack scratch (`4/8/16`),
    /// entered only when rounding a tail so unrounded calls stay inline in
    /// `hash_blocks_x86`.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn hash_blocks_rounded_x86(
        ptrs: &[*const u8],
        blocks: usize,
        full: usize,
        target: usize,
        key: &CVWords,
        flags: u8,
        flags_end: u8,
        outputs: &mut [[u8; OUT_LEN]],
        platform: Platform,
    ) {
        if full != 0 {
            // Sound: same pointer/platform guarantees on the leading `full` lanes.
            unsafe {
                crate::pair::hash_many_blocks(
                    platform,
                    &ptrs[..full],
                    blocks,
                    key,
                    0,
                    false,
                    flags,
                    CHUNK_START,
                    flags_end,
                    outputs[..full].as_flattened_mut(),
                );
            }
        }
        let tail = &ptrs[full..];
        let tail_out = &mut outputs[full..];
        let last = *tail.last().expect("rounded tail has 3 or more lanes");
        let mut padded = crate::stack_vec::StackVec::<*const u8, 16>::new();
        padded.extend_from_slice(tail);
        padded.extend(core::iter::repeat_n(last, target - tail.len()));
        crate::ran(crate::Ran::RoundedUp);
        let mut run = |scratch: &mut [u8]| {
            // Sound: `padded` holds `target` valid `blocks`-block pointers and `scratch` holds `target` CVs.
            unsafe {
                crate::pair::hash_many_blocks(platform, &padded, blocks, key, 0, false, flags, CHUNK_START, flags_end, scratch);
            }
            tail_out.as_flattened_mut().copy_from_slice(&scratch[..tail.len() * OUT_LEN]);
        };
        match target {
            4 => run(&mut [0u8; 4 * OUT_LEN]),
            8 => run(&mut [0u8; 8 * OUT_LEN]),
            16 => run(&mut [0u8; 16 * OUT_LEN]),
            _ => unreachable!("x86 multi-block target width is 4, 8, or 16"),
        }
    }
}

/// Out-of-line 1 KiB block-expansion fallback for packed remainders smaller
/// than the direct-packed threshold (and SSE4.1), keeping `hash_packed`'s
/// common direct-packed frame small with no 64-byte stack realignment (#589).
#[inline(never)]
fn hash_packed_expand(input: &[u8], len: usize, key: &CVWords, flags: u8, outputs: &mut [[u8; OUT_LEN]], platform: Platform) {
    let mut blocks = [crate::block::Block::ZERO; 16];
    for (messages, digests) in input.chunks(len * 16).zip(outputs.chunks_mut(16)) {
        let bytes = crate::block::Block::bytes_mut(&mut blocks);
        for (i, message) in messages.chunks_exact(len).enumerate() {
            bytes[i * BLOCK_LEN..][..len].copy_from_slice(message);
        }
        hash_run_short(&bytes[..digests.len() * BLOCK_LEN], key, flags, digests, platform, len);
    }
}

#[inline]
fn packed_rem_serial_limit(platform: Platform) -> usize {
    match platform {
        #[cfg(target_arch = "x86_64")]
        Platform::AVX512 { .. } | Platform::AVX2 { .. } => 2,
        #[cfg(target_arch = "aarch64")]
        Platform::NEON { .. } | Platform::SME2 { .. } => 2,
        #[cfg(target_arch = "arm")]
        _ => usize::MAX,
        #[cfg(not(any(target_arch = "aarch64", target_arch = "arm")))]
        _ => 0,
    }
}

/// Packed messages (`len` bytes each, at a stride of `len`): full SIMD
/// groups (and on AArch64 NEON, in-place overlapping or size-matched padded
/// `8..=10`-message remainders; #583) run on the packed kernels in `ffi_packed`
/// (#501) across SME2, AVX-512, AVX2, and NEON `8+3`; any smaller remainder
/// (or SSE4.1 fallback) calls `hash_packed_expand` out of line.
#[inline(never)]
fn hash_packed(input: &[u8], len: usize, key: &CVWords, flags: u8, outputs: &mut [[u8; OUT_LEN]], platform: Platform) {
    // Packed's two sub-block lengths, in every build: a block-length message sent
    // here would hash right and slow (a mutant of `packed` did).
    assert!(matches!(len, 16 | 32), "packed messages are 16 or 32 bytes, not {len}");
    let done = crate::ffi_packed::hash_packed_groups(input, len, key, flags, outputs, platform);
    let rem = outputs.len() - done;
    if rem == 0 {
        return;
    }
    if rem <= packed_rem_serial_limit(platform) {
        for (dst, msg) in outputs[done..].iter_mut().zip(input[done * len..].chunks_exact(len)) {
            *dst = *crate::hash_serial_on(msg, key, flags, platform).as_bytes();
        }
        return;
    }
    hash_packed_expand(&input[done * len..], len, key, flags, &mut outputs[done..], platform);
}

/// Fewest messages of 2 to 16 blocks that go to SME2 as one more group of
/// sixteen, its spare lanes reading the last message again: 10 in a batch
/// of fewer than sixteen, 5 left over after the SME2 groups (where NEON
/// work beside the SME2 kernels pays the SME unit's slow state as well).
/// Fewer run on the integer + NEON parent plans. ns per message, the plans
/// against the extra group: VM 256 B, 9 messages 60 / 69, 10 68 / 62, 12
/// 65 / 52; 128 B and 1 KiB cross at the same counts. Mac P-core (jobs
/// 261-264), 21 x 256 B 67.5 / 58.3, 53 x 256 B 51.1 / 45.5, 37 x 1 KiB
/// 201 / 193; the VM level at 21. With the program's work between calls,
/// 5 after the groups is best or level against 3 and 1 at nearly every
/// count (Mac, 64 B to 1 KiB, 16-129 messages: 1 KiB x 19 345 ns/msg
/// against 430 and 431); 3 and 1 win only back to back.
pub(crate) const SME2_TAIL_MIN: usize = 10;
#[cfg(target_arch = "aarch64")]
pub(crate) const SME2_TAIL_MIN_AFTER_GROUPS: usize = 5;

/// Fewest messages of `len` bytes (whole blocks, 2 to 15 chunks) that SME2
/// hashes side by side as one group of sixteen, padded, by chunk count.
/// Fewer, alone or left over past whole groups, run through hash() one at
/// a time. The count at which a padded group's time equals that many
/// hash() calls, VM: 2 chunks 5.9, 3 8.4, 4 8.1, 6 9.5, 8 10.4, 12 11.4, 15
/// 11.6; Mac P-core (jobs 268-271) about the same or lower. Each entry is
/// the next count up.
const SME2_CHUNKED_MIN: [usize; 16] = [0, 0, 7, 9, 9, 10, 10, 11, 11, 12, 12, 12, 12, 12, 12, 12];
const _: () = {
    let mut i = 2;
    while i < SME2_CHUNKED_MIN.len() {
        assert!(SME2_CHUNKED_MIN[i] > 0 && SME2_CHUNKED_MIN[i] <= 16);
        i += 1;
    }
};

pub(crate) fn sme2_chunked_min(len: usize) -> usize {
    SME2_CHUNKED_MIN[len.div_ceil(CHUNK_LEN)]
}

/// Whether hash_many_on takes messages of `len` bytes side by side on
/// SME2: 2 to 15 chunks.
#[inline(always)]
fn chunked(len: usize) -> bool {
    cfg!(target_arch = "aarch64") && (CHUNK_LEN + 1..=15 * CHUNK_LEN).contains(&len)
}

/// Messages of 2 to 15 chunks on SME2, sixteen side by side per group;
/// messages left over past whole groups make one more group, its spare
/// lanes repeating the last message, when there are sme2_chunked_min of
/// them, and otherwise run through hash() one at a time, first.
#[cfg(target_arch = "aarch64")]
#[inline(never)]
fn hash_chunked(input: &[u8], len: usize, key: &CVWords, flags: u8, outputs: &mut [[u8; OUT_LEN]], platform: Platform) {
    const GROUP: usize = 16;
    let slot = slot_len(len);
    let left = outputs.len() % GROUP;
    // Past whole groups a group pays from two messages sooner: hash() calls
    // beside the SME2 kernels run in their slow state (VM, 22 x 2 KiB: 630
    // ns per message with six alone, 486 with a padded group).
    let min = if outputs.len() > GROUP { sme2_chunked_min(len) - 2 } else { sme2_chunked_min(len) };
    let alone = if left >= min { 0 } else { left };
    let grouped = outputs.len() - alone;
    let (groups, rest) = outputs.split_at_mut(grouped);
    for (i, output) in rest.iter_mut().enumerate() {
        *output = *crate::hash_serial_on(&input[(grouped + i) * slot..][..len], key, flags, platform).as_bytes();
    }
    for (g, digests) in groups.chunks_mut(GROUP).enumerate() {
        let mut lanes = [core::ptr::null::<u8>(); GROUP];
        for (i, lane) in lanes.iter_mut().enumerate() {
            let message = g * GROUP + i.min(digests.len() - 1);
            *lane = input[message * slot..][..slot].as_ptr();
        }
        // Sound: the caller found SME2 (platform_is_sme2), and every lane
        // points at a whole slot inside `input`, zero past its message.
        unsafe { crate::sme2::hash_chunked_messages(&lanes, len, key, flags, digests.as_flattened_mut()) };
    }
}

/// Messages of two chunks (1025 to 2048 bytes) side by side on the integer
/// + NEON parent plans, sixteen at a time: every message's first chunk in
/// one plan call at counter 0, every second chunk in another at counter 1,
/// then every root. hash() gives each message a NEON pair with a spare
/// lane (q1) or a pair alone (k2); side by side the plans fill their
/// lanes with the batch. VM, ns per message, one hash() each / side by
/// side: 2000 B x 2 1018 / 927, x 3 1036 / 653, x 4 1050 / 697, x 8 690
/// (SME2 from 7); 1100 B x 3 442 / 379. Commonware's four NEON lanes: 2000
/// B x 4 824 (Mac P-core 914 against servil's 1050 before, job 283).
#[cfg(target_arch = "aarch64")]
#[inline(never)]
fn hash_two_chunks(input: &[u8], len: usize, key: &CVWords, flags: u8, outputs: &mut [[u8; OUT_LEN]]) {
    use crate::PARENT;
    let slot = slot_len(len);
    let second = len - CHUNK_LEN;
    let second_blocks = second.div_ceil(BLOCK_LEN);
    let last_len = second - (second_blocks - 1) * BLOCK_LEN;
    // Sixteen at a time, as the plans take them: small arrays to zero.
    const GROUP: usize = 16;
    for (messages, digests) in input.chunks(slot * GROUP).zip(outputs.chunks_mut(GROUP)) {
        let count = digests.len();
        let mut firsts = crate::stack_vec::StackVec::<&[u8; CHUNK_LEN], GROUP>::new();
        let mut seconds = crate::stack_vec::StackVec::<*const u8, GROUP>::new();
        firsts.extend(messages.chunks_exact(slot).map(|m| m[..CHUNK_LEN].try_into().expect("a whole first chunk")));
        seconds.extend(messages.chunks_exact(slot).map(|m| m[CHUNK_LEN..].as_ptr()));
        assert_eq!(firsts.len(), count, "one two-chunk slot per output");
        assert_eq!(seconds.len(), count, "one second chunk per output");
        let mut cvs = [[0u8; OUT_LEN]; 2 * GROUP];
        let mut pairs = [[0u8; BLOCK_LEN]; GROUP];
        // Sound: `firsts` and `seconds` hold exactly `count` initialized
        // entries; each second-chunk pointer reaches `second_blocks` whole
        // blocks inside its slot, zero past the message; NEON is mandatory on
        // AArch64 (checked by `Platform::detect` / `build.rs` target gate).
        unsafe {
            crate::neon_hybrid::hash_many_last_len(
                &firsts,
                key,
                0,
                IncrementCounter::No,
                flags,
                CHUNK_START,
                CHUNK_END,
                BLOCK_LEN,
                cvs[..count].as_flattened_mut(),
            );
            crate::neon_hybrid::hash_messages_raw(
                seconds.as_ptr(),
                seconds.len(),
                second_blocks,
                key,
                1,
                flags,
                CHUNK_START,
                CHUNK_END,
                last_len,
                cvs[count..2 * count].as_flattened_mut(),
            );
        }
        for (i, pair) in pairs[..count].iter_mut().enumerate() {
            pair[..OUT_LEN].copy_from_slice(&cvs[i]);
            pair[OUT_LEN..].copy_from_slice(&cvs[count + i]);
        }
        let parents: crate::stack_vec::StackVec<&[u8; BLOCK_LEN], GROUP> = pairs[..count].iter().collect();
        // Sound: as above.
        unsafe {
            crate::neon_hybrid::hash_many_last_len(&parents, key, 0, IncrementCounter::No, flags | PARENT, 0, ROOT, BLOCK_LEN, digests.as_flattened_mut())
        };
    }
}

/// Number of messages to hash across when `count >= least`: whole-chunk
/// AVX-512 batches of 16..=31 (`least == ACROSS_GROUP`) hash their full
/// 16-message prefix across and leave the 0..=15 remainder serial, avoiding
/// the +14% slowdown of running a short tail through `hash_group_across`
/// (e.g. 15 KiB x 17). Larger batches (>= 32) and all other shapes stay
/// all-across.
#[cfg(any(target_arch = "x86_64", test))]
#[inline]
const fn across_prefix(least: usize, count: usize) -> usize {
    if least == ACROSS_GROUP && count < 2 * ACROSS_GROUP { ACROSS_GROUP } else { count }
}

/// Keep long-message tree work outside the short-message dispatcher's frame.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
fn hash_long_or_single(input: &[u8], len: usize, key: &CVWords, flags: u8, outputs: &mut [[u8; OUT_LEN]], platform: Platform) {
    let mut done = 0;
    if let Some(least) = across_from(len, platform) {
        if outputs.len() >= least {
            crate::ran(crate::Ran::Across);
            let across_len = across_prefix(least, outputs.len());
            hash_across(input, len, key, flags, &mut outputs[..across_len], platform);
            done = across_len;
        }
    }
    if done < outputs.len() {
        crate::ran(crate::Ran::MessageAlone);
        let slot = slot_len(len);
        for (i, output) in outputs[done..].iter_mut().enumerate() {
            *output = *crate::hash_serial_on(&input[(done + i) * slot..][..len], key, flags, platform).as_bytes();
        }
    }
}

/// The chunks a message has below which [`hash_across`] takes it: from 16,
/// a message's own chunks fill the widest lanes alone (as each.rs's
/// ALONE_CHUNKS).
#[cfg(target_arch = "x86_64")]
const ACROSS_CHUNKS: usize = 16;

/// The fewest messages of `len` bytes that [`hash_across`] takes on
/// `platform` (AVX2 and AVX-512, messages of 2 to ACROSS_CHUNKS - 1
/// chunks): as many as the across lanes (`platform.simd_degree().min(ACROSS_GROUP)`:
/// 8 on AVX2, 16 on AVX-512 — tied to [`ACROSS_GROUP`], never to AVX-512's
/// 32-lane single-tree degree), or 4 where each message's chunks leave the
/// lanes short and its own tree is a long chain (a partial chunk after its
/// whole ones, or two chunks).
#[cfg(target_arch = "x86_64")]
pub(crate) fn across_from(len: usize, platform: Platform) -> Option<usize> {
    let chunks = len.div_ceil(CHUNK_LEN);
    if !(2..ACROSS_CHUNKS).contains(&chunks) || !crate::pair::takes_platform(platform) {
        return None;
    }
    let lanes = platform.simd_degree().min(ACROSS_GROUP);
    let chain = chunks < lanes && (len % CHUNK_LEN != 0 || chunks == 2);
    Some(if chain { 4 } else { lanes })
}

/// Messages of one length, over a chunk and under ACROSS_CHUNKS chunks,
/// hashed across up to sixteen messages at every step of their tree (all
/// share one shape): each whole chunk index on the platform's hash_many;
/// the partial chunk's blocks but its last likewise, its last block for
/// each message alone (its chaining value so far is that message's own);
/// then each parent node, from the leaves up, across the messages, ROOT on
/// the top one. Every value on the stack: the batch allocates nothing.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
fn hash_across(input: &[u8], len: usize, key: &CVWords, flags: u8, outputs: &mut [[u8; OUT_LEN]], platform: Platform) {
    let slot = slot_len(len);
    for (messages, digests) in input.chunks(slot * ACROSS_GROUP).zip(outputs.chunks_mut(ACROSS_GROUP)) {
        hash_group_across(messages, len, slot, key, flags, digests, platform);
    }
}

/// The most messages [`hash_group_across`] takes at once: the widest lanes.
#[cfg(any(target_arch = "x86_64", test))]
pub(crate) const ACROSS_GROUP: usize = 16;

/// [`hash_across`] for up to `ACROSS_GROUP` contiguous `slot`-byte message
/// slots of `len` bytes each.
#[cfg(target_arch = "x86_64")]
pub(crate) fn hash_group_across(messages: &[u8], len: usize, slot: usize, key: &CVWords, flags: u8, digests: &mut [[u8; OUT_LEN]], platform: Platform) {
    let chunks = len.div_ceil(CHUNK_LEN);
    // Size the stack CV table to the tree's chunk count (2 KiB for <= 4
    // chunks, 4 KiB for <= 8, 8 KiB for 9..15) so stack-backed batches of
    // shorter messages do not reserve 8 KiB on tight worker stacks.
    if chunks <= 4 {
        hash_group_across_tier::<4>(messages, len, slot, key, flags, digests, platform);
    } else if chunks <= 8 {
        hash_group_across_tier::<8>(messages, len, slot, key, flags, digests, platform);
    } else {
        hash_group_across_tier::<ACROSS_CHUNKS>(messages, len, slot, key, flags, digests, platform);
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
fn hash_group_across_tier<const CHUNKS: usize>(
    messages: &[u8],
    len: usize,
    slot: usize,
    key: &CVWords,
    flags: u8,
    digests: &mut [[u8; OUT_LEN]],
    platform: Platform,
) {
    let mut cvs = [[[0u8; OUT_LEN]; ACROSS_GROUP]; CHUNKS];
    hash_group_across_with_cvs(&mut cvs, messages, len, slot, key, flags, digests, platform);
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
fn hash_group_across_with_cvs(
    cvs: &mut [[[u8; OUT_LEN]; ACROSS_GROUP]],
    messages: &[u8],
    len: usize,
    slot: usize,
    key: &CVWords,
    flags: u8,
    digests: &mut [[u8; OUT_LEN]],
    platform: Platform,
) {
    const GROUP: usize = ACROSS_GROUP;
    let (full, chunks) = (len / CHUNK_LEN, len.div_ceil(CHUNK_LEN));
    let count = digests.len();
    assert!(full >= 1 && chunks >= 2 && chunks < ACROSS_CHUNKS, "messages of 2 chunks to under ACROSS_CHUNKS");
    assert!(
        count <= GROUP && slot >= len && messages.len() == count.checked_mul(slot).expect("across group byte length overflow"),
        "up to ACROSS_GROUP contiguous slots of len bytes, a digest each"
    );
    {
        let message = |m: usize| &messages[m * slot..][..len];
        for k in 0..full {
            let refs: crate::stack_vec::StackVec<&[u8; CHUNK_LEN], GROUP> =
                (0..count).map(|m| message(m)[k * CHUNK_LEN..][..CHUNK_LEN].try_into().unwrap()).collect();
            crate::hash_many_rounded(platform, &refs, key, k as u64, IncrementCounter::No, flags, CHUNK_START, CHUNK_END, cvs[k][..count].as_flattened_mut());
        }
        if full < chunks {
            let partial = len - full * CHUNK_LEN;
            let before_last = (partial - 1) / BLOCK_LEN;
            let mut so_far = [[0u8; OUT_LEN]; GROUP];
            if before_last > 0 {
                // Sound: each pointer reaches before_last whole blocks of its message.
                let ptrs: crate::stack_vec::StackVec<*const u8, GROUP> = (0..count).map(|m| message(m)[full * CHUNK_LEN..].as_ptr()).collect();
                unsafe {
                    crate::pair::hash_many_blocks(
                        platform,
                        &ptrs,
                        before_last,
                        key,
                        full as u64,
                        false,
                        flags,
                        CHUNK_START,
                        0,
                        so_far[..count].as_flattened_mut(),
                    )
                };
            }
            for m in 0..count {
                let mut cv = if before_last > 0 { crate::platform::words_from_le_bytes_32(&so_far[m]) } else { *key };
                let last = &message(m)[full * CHUNK_LEN + before_last * BLOCK_LEN..];
                let mut block = [0u8; BLOCK_LEN];
                block[..last.len()].copy_from_slice(last);
                let start = if before_last == 0 { CHUNK_START } else { 0 };
                platform.compress_in_place(&mut cv, &block, u8::try_from(last.len()).expect("last block <= 64"), full as u64, flags | start | CHUNK_END);
                cvs[full][m] = crate::hasher::le_bytes(&cv);
            }
        }
        subtree_across(cvs, 0, chunks, count, key, flags, platform, true);
        digests.copy_from_slice(&cvs[0][..count]);
    }
}

/// The chaining values (at the top, the root hashes) of the subtree of
/// chunks `first..first + n` of every message, into `cvs[first]`, from the
/// chunk values in `cvs` (per chunk, then message), each parent across the
/// messages.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
fn subtree_across(cvs: &mut [[[u8; OUT_LEN]; 16]], first: usize, n: usize, count: usize, key: &CVWords, flags: u8, platform: Platform, top: bool) {
    if n == 1 {
        return;
    }
    let split = crate::tree::left_chunks(n);
    subtree_across(cvs, first, split, count, key, flags, platform, false);
    subtree_across(cvs, first + split, n - split, count, key, flags, platform, false);
    let mut blocks = [[0u8; BLOCK_LEN]; 16];
    for m in 0..count {
        blocks[m][..OUT_LEN].copy_from_slice(&cvs[first][m]);
        blocks[m][OUT_LEN..].copy_from_slice(&cvs[first + split][m]);
    }
    let lanes: crate::stack_vec::StackVec<&[u8; BLOCK_LEN], 16> = blocks[..count].iter().collect();
    let parent_flags = flags | crate::PARENT | if top { ROOT } else { 0 };
    platform.hash_many(&lanes, key, 0, IncrementCounter::No, parent_flags, 0, 0, cvs[first][..count].as_flattened_mut());
}

/// Whether a batch of `count` messages of `len` bytes at stride `slot` runs
/// SME2 kernels (so takes the SME2 turn): never for empty messages or zero
/// outputs; packed `16/32`-byte batches only from 16 messages (fewer run
/// NEON `8+3` + serial tail); padded one-block messages from `ONE_BLOCK_PAD_MIN`;
/// multi-block single-chunk messages from `SME2_TAIL_MIN`; 2 to 15 chunks from
/// `sme2_chunked_min`; and any message long enough for `hash()` to take SME2.
pub(crate) fn sme2_sized(len: usize, slot: usize, count: usize) -> bool {
    if len == 0 || count == 0 {
        return false;
    }
    if packed(len, slot) {
        return count >= crate::SME2_SIZED_BATCH;
    }
    count >= crate::SME2_SIZED_BATCH
        || (len <= BLOCK_LEN && count >= ONE_BLOCK_PAD_MIN)
        || (len > BLOCK_LEN && len <= CHUNK_LEN && count >= SME2_TAIL_MIN)
        || (chunked(len) && count >= sme2_chunked_min(len))
        || len >= crate::SME2_SIZED_LEN
}

/// Direct-load `packed64` path for `OUT == 32` batches (`>= 16` on AVX-512,
/// `>= 11` on NEON), kept out of line so small `hash_run` batches (`64 B x 3`)
/// pay zero prologue or spill overhead (#639).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline(never)]
fn hash_run_packed64(messages: &[u8], key: &CVWords, flags: u8, outputs: &mut [[u8; OUT_LEN]], platform: Platform) {
    let done = crate::ffi_packed::hash_packed_groups(messages, BLOCK_LEN, key, flags, outputs, platform);
    let rem = outputs.len() - done;
    if rem == 0 {
        return;
    }
    let messages = &messages[done * BLOCK_LEN..];
    let outputs = &mut outputs[done..];
    if rem == 1 {
        outputs[0] = *crate::hash_serial_on(messages, key, flags, platform).as_bytes();
        return;
    }
    let _ = hash_run(messages, key, flags, outputs, platform);
}

/// Up to TABLE one-block messages (N = BLOCK_LEN, whole blocks) in
/// `messages`: whole SME2 groups on the message kernel, the last padded,
/// where the count calls for it; otherwise on SME2 as the run of blocks
/// they are (its parent kernel, `sme2::hash_block_run`), and elsewhere
/// the platform's `hash_many` (the parent kernels and the NEON plans).
/// Kept out of line:
/// with all sixteen lengths inlined into hash_many_on, batches of two
/// 64-byte messages took 30% longer (VM, bench-hashes); out of line they
/// cost what they did before.
///
/// Returns `true` on AArch64 SME2 if at least one full 16-lane SME2 group
/// executed and was accepted by the live SVL/TPIDR2 guard (used by
/// `self_test` so a declined SME2 call downgrades publication to verified NEON).
#[inline(never)]
pub(crate) fn hash_run(messages: &[u8], key: &CVWords, flags: u8, outputs: &mut [[u8; OUT_LEN]], platform: Platform) -> bool {
    #[cfg(target_arch = "aarch64")]
    if platform.is_sme2() {
        if outputs.len() % 16 >= if outputs.len() > 16 { ONE_BLOCK_PAD_AFTER_GROUPS } else { ONE_BLOCK_PAD_MIN } {
            hash_run_padded(messages, key, flags, outputs, BLOCK_LEN);
            return false;
        }
        // The messages are one block each and lie one after another: a run of
        // blocks. SME2's parent kernel reads a group of sixteen through one
        // pointer, so they go to it as that run, not as a table of sixteen borrows.
        let run = messages.as_chunks::<BLOCK_LEN>().0[..outputs.len()].as_flattened();
        // Sound: the caller found SME2 (`platform.is_sme2()`).
        return unsafe { crate::sme2::hash_block_run(run, key, flags | CHUNK_START | CHUNK_END | ROOT, outputs.as_flattened_mut()) };
    }
    let mut table = crate::stack_vec::StackVec::<&[u8; BLOCK_LEN], TABLE>::new();
    table.extend(messages.chunks_exact(BLOCK_LEN).map(|message| message.try_into().expect("one-block messages")));
    assert_eq!(table.len(), outputs.len(), "one message per output");
    whole_messages(&table, key, flags, outputs, platform);
    false
}

/// The kernel call for one message of whole blocks in each lane. Both a
/// contiguous batch and a table of separately borrowed messages use it
/// (on SME2 a batch of one-block messages goes another way, padded or
/// as a run: [`hash_run`]).
#[inline(always)]
fn whole_messages<const N: usize>(lanes: &[&[u8; N]], key: &CVWords, flags: u8, out: &mut [[u8; OUT_LEN]], platform: Platform) {
    const { assert!(N >= BLOCK_LEN && N <= CHUNK_LEN && N % BLOCK_LEN == 0) };
    let (flags, start, end) = if N == BLOCK_LEN { (flags | CHUNK_START | CHUNK_END | ROOT, 0, 0) } else { (flags, CHUNK_START, CHUNK_END | ROOT) };
    platform.hash_many(lanes, key, 0, IncrementCounter::No, flags, start, end, out.as_flattened_mut());
}

/// Try the full-block lanes on separately borrowed messages. A mismatch
/// leaves the outputs alone, for the caller's one-message path. Each lane
/// checks its own length as it becomes a reference to a fixed-size array.
pub(crate) fn try_whole_group<'a>(
    count: usize,
    input: impl Fn(usize) -> &'a [u8],
    key: &CVWords,
    flags: u8,
    platform: Platform,
    output: impl FnMut(usize, [u8; OUT_LEN]),
) -> bool {
    fn run<'a, const N: usize>(
        count: usize,
        input: impl Fn(usize) -> &'a [u8],
        key: &CVWords,
        flags: u8,
        platform: Platform,
        mut output: impl FnMut(usize, [u8; OUT_LEN]),
    ) -> bool {
        // The messages up to the first that is not N bytes: all of them, or
        // this group goes the one-message way. The table is filled where it
        // stands. Collected, it was copied whole to its place, a kibibyte
        // whatever the group's size, and a group of two 64-byte messages
        // took half as long again (BLAKE3 PR #484).
        let mut table = crate::stack_vec::StackVec::<&[u8; N], TABLE>::new();
        table.extend((0..count).map_while(|i| input(i).try_into().ok()));
        if table.len() != count {
            return false;
        }
        // Only a group that takes the lanes needs temporary outputs, and only
        // the kernel call itself holds an SME2 turn (never rejected groups or
        // user input/output callbacks).
        let mut digests = crate::stack_vec::StackVec::<[u8; OUT_LEN], TABLE>::new();
        digests.extend(core::iter::repeat_n([0; OUT_LEN], count));
        let turn = crate::platform::Sme2Turn::take(platform, count >= crate::SME2_SIZED_BATCH);
        whole_messages(&table, key, flags, &mut digests, turn.platform());
        drop(turn);
        for (i, &digest) in digests.iter().enumerate() {
            output(i, digest);
        }
        true
    }
    if !(2..=TABLE).contains(&count) {
        return false;
    }
    match input(0).len() {
        BLOCK_LEN => run::<BLOCK_LEN>(count, input, key, flags, platform, output),
        128 => run::<128>(count, input, key, flags, platform, output),
        256 => run::<256>(count, input, key, flags, platform, output),
        512 => run::<512>(count, input, key, flags, platform, output),
        CHUNK_LEN => run::<CHUNK_LEN>(count, input, key, flags, platform, output),
        _ => false,
    }
}

/// One-block messages on SME2, every group on the message kernel, the
/// last one padded, their last block `last_len` bytes.
#[cfg(target_arch = "aarch64")]
#[inline(never)]
fn hash_run_padded(messages: &[u8], key: &CVWords, flags: u8, outputs: &mut [[u8; OUT_LEN]], last_len: usize) {
    let mut slots = crate::stack_vec::StackVec::<*const u8, TABLE>::new();
    let lanes = fill_ptrs(&mut slots, messages, BLOCK_LEN, outputs.len(), outputs.len().next_multiple_of(16));
    // Sound: the caller found SME2 (platform_is_sme2); `fill_ptrs` verified `messages` holds `outputs.len()` blocks.
    unsafe { crate::sme2::hash_messages_raw(lanes, 1, key, flags, CHUNK_START, CHUNK_END | ROOT, last_len, outputs.as_flattened_mut()) };
}

/// [`hash_run`] for messages of 1 to 63 bytes (one short block): on SME2
/// the message kernel from ONE_BLOCK_PAD_MIN messages (the parent kernel
/// records 64 for every block), else the NEON plans, or one call each
/// without them.
#[inline(never)]
fn hash_run_short(messages: &[u8], key: &CVWords, flags: u8, outputs: &mut [[u8; OUT_LEN]], platform: Platform, last_len: usize) {
    // One-block messages on x86-64 with the independent-compression kernels
    // (AVX2's eight lanes, AVX-512's sixteen): whole groups and padded tails
    // (4..=7 on output8, 9..=15 on output16), a batch's and a `Packed`'s alike;
    // trailing 1..=3 messages, and every other platform, run as before.
    #[cfg(target_arch = "x86_64")]
    let done = crate::ffi_output::one_block_groups(messages, outputs, last_len, key, flags, platform);
    #[cfg(target_arch = "riscv64")]
    let done = if matches!(platform, Platform::RiscvZve32x | Platform::RiscvZvkb) {
        // Sound: `Platform::RiscvZve32x`/`RiscvZvkb` verified RVV (+Zvkb) and VLEN >= 128.
        unsafe { crate::riscv::hash_one_block_rvv(messages, outputs, last_len, key, flags, matches!(platform, Platform::RiscvZvkb)) }
    } else {
        0
    };
    #[cfg(all(target_arch = "arm", blake3_cortex_m_mve))]
    let done = crate::cortex_m::hash_one_block_mve(messages, outputs, last_len, key, flags);
    #[cfg(not(any(target_arch = "x86_64", target_arch = "riscv64", all(target_arch = "arm", blake3_cortex_m_mve))))]
    let done = 0;
    let (messages, outputs) = (&messages[done * BLOCK_LEN..], &mut outputs[done..]);
    #[cfg(target_arch = "aarch64")]
    if platform.is_sme2() && outputs.len() >= ONE_BLOCK_PAD_MIN {
        return hash_run_padded(messages, key, flags, outputs, last_len);
    }
    #[cfg(target_arch = "aarch64")]
    {
        let mut slots = crate::stack_vec::StackVec::<*const u8, TABLE>::new();
        let lanes = fill_ptrs(&mut slots, messages, BLOCK_LEN, outputs.len(), outputs.len());
        // Sound: all supported AArch64 targets assume NEON; `fill_ptrs` verified `messages` holds `outputs.len()` blocks.
        unsafe { crate::neon_hybrid::hash_many_one_block_raw(lanes, key, flags, CHUNK_START, CHUNK_END | ROOT, last_len, outputs.as_flattened_mut()) };
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for (output, message) in outputs.iter_mut().zip(messages.chunks_exact(BLOCK_LEN)) {
            *output = *crate::hash_serial_on(&message[..last_len], key, flags, platform).as_bytes();
        }
    }
}

/// Fewest one-block messages that SME2 hashes as whole groups on the
/// message kernel, the last one padded: 11 in a batch of fewer than
/// sixteen (fewer run on the NEON parent plans), 5 left over past whole
/// groups (fewer left over run on the NEON plans). VM, ns per message,
/// before / padded: 10 18.3 / 20.9, 11 19.1 / 15.0, 15 18.2 / 10.8.
/// Past whole groups the padded group replaces the plans and the overlap
/// group. The plans after a group run fast while the SME unit stays in
/// its fast state and 2.5x slower when it sits in its slow one; the
/// padded group runs at one speed. Mac M4 Max P-cores, ns per message,
/// left-overs from 13 / from 5: in a sweep where the unit sat slow at
/// 20 and 22-28 messages (probe onepad-after5, jobs 279-281), 22-28
/// 25.5-31.5 / 11.4-15.7 and 53 18.4 / 12.2; slower at 21 (13.6 / 15.6)
/// and 37-40 (10.1-11.8 / 11.9-13.0). In the benchmark, every sample
/// fast (jobs 291-294), 24 10.6 / 13.3 (official 21.0-21.7). The VM, in
/// the plans' fast state, 22, 24, 26 12-16% slower (their slow state is
/// twice as slow). The worst case halves; the fast case pays up to 25%.
/// Re-probed on Apple M6 after NEON `pn10` (#502, November 24, 2026): raising
/// this threshold from 11 to 16 speeds warm `BriefIdleManyMessages|12` (-43.0%)
/// but regresses cold-cache `ManyMessages|12` (+225.3%, 3.25x) and
/// `IdleManyMessages|12` (+74.1%). Keep 11 as the general default and direct
/// interleaved scalar+batch callers to `TreeHasher::on_this_core()`.
pub(crate) const ONE_BLOCK_PAD_MIN: usize = 11;
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
pub(crate) const ONE_BLOCK_PAD_AFTER_GROUPS: usize = 5;

/// Fill `slots` with pointers to the first `count` slots of `stride` bytes in
/// `messages`, then pad spare lanes repeating the last up to `lanes`; return
/// the filled slice. Statically enforces `TABLE % 16 == 0` so rounding any
/// `<= TABLE` tile up to 16 fits inside `TABLE`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn fill_ptrs<'s>(slots: &'s mut crate::stack_vec::StackVec<*const u8, TABLE>, messages: &[u8], stride: usize, count: usize, lanes: usize) -> &'s [*const u8] {
    const { assert!(TABLE % 16 == 0, "TABLE must be a multiple of the 16-lane SME2 group width") };
    assert!(
        slots.is_empty() && stride > 0 && 0 < count && count <= lanes && lanes <= TABLE && count <= messages.chunks_exact(stride).len(),
        "an empty table of 1 to TABLE lanes over the messages"
    );
    let mut last = messages.as_ptr();
    for message in messages.chunks_exact(stride).take(count) {
        last = message.as_ptr();
        slots.push(last);
    }
    slots.extend(core::iter::repeat_n(last, lanes - count));
    slots.as_slice()
}

/// [`hash_run`] for messages of 2 to 16 whole blocks (`blocks`), the last block
/// `last_len` bytes, on one of three plans:
///
/// - SME2, SME2_TAIL_MIN or more messages in all (below sixteen) or
///   SME2_TAIL_MIN_AFTER_GROUPS or more past the groups of sixteen: whole
///   groups, the last one padded, its spare lanes pointing at the last
///   message again (no bytes move; the kernel computes every lane anyway
///   and stores the real ones alone).
/// - SME2 with fewer left over past the groups: those on the integer +
///   NEON plans first, then the groups (NEON work right after the SME2
///   kernels runs in the SME unit's slow state on the VM: 17 x 256 B, 68
///   ns per message after, 44 before).
/// - The integer + NEON plans (no SME2, or fewer messages): all at once.
#[cfg(target_arch = "aarch64")]
#[inline(never)]
fn hash_blocks(messages: &[u8], blocks: usize, key: &CVWords, flags: u8, outputs: &mut [[u8; OUT_LEN]], platform: Platform, last_len: usize) {
    const GROUP: usize = 16;
    assert!((2..=16).contains(&blocks), "2 to 16 whole blocks");
    let count = outputs.len();
    if count == 0 {
        return;
    }
    let sme2 = platform.is_sme2();
    let left = count % GROUP;
    let padded = sme2 && left >= if count > GROUP { SME2_TAIL_MIN_AFTER_GROUPS } else { SME2_TAIL_MIN };
    // Messages hashed on SME2 (the first `on_sme2`), and the table's lanes.
    let on_sme2 = if padded {
        count
    } else if sme2 {
        count - left
    } else {
        0
    };
    let lanes = if padded { count.next_multiple_of(GROUP) } else { count };
    let mut slots = crate::stack_vec::StackVec::<*const u8, TABLE>::new();
    let table = fill_ptrs(&mut slots, messages, blocks * BLOCK_LEN, count, lanes);
    let (groups, rest) = outputs.split_at_mut(on_sme2);
    if !rest.is_empty() {
        let rest_lanes = &table[on_sme2..count];
        // Sound: all supported AArch64 targets assume NEON; `fill_ptrs` verified `messages` holds `count` slots of `blocks * BLOCK_LEN` bytes.
        unsafe { crate::neon_hybrid::hash_many_raw(rest_lanes, blocks, key, flags, CHUNK_START, CHUNK_END | ROOT, last_len, rest.as_flattened_mut()) };
    }
    if on_sme2 > 0 {
        // Sound: `platform.is_sme2()` means detect() found SME2 with 512-bit
        // streaming vectors; `fill_ptrs` verified every pointer reaches `blocks * BLOCK_LEN` bytes.
        let sme2_lanes = &table[..if padded { lanes } else { on_sme2 }];
        unsafe { crate::sme2::hash_messages_raw(sme2_lanes, blocks, key, flags, CHUNK_START, CHUNK_END | ROOT, last_len, groups.as_flattened_mut()) };
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use std::vec::Vec;

    #[cfg(target_arch = "x86_64")]
    #[test]
    #[should_panic(expected = "an independent short message fits in one block")]
    fn an_independent_batch_refuses_a_multiblock_length() {
        crate::initialize();
        crate::ffi_output::one_block_groups(&[], &mut [], BLOCK_LEN + 1, crate::IV, 0, Platform::detect());
    }

    #[test]
    fn separately_borrowed_whole_blocks_take_the_batch_lanes() {
        crate::initialize();
        let tree = crate::throughput::TreeHasher::new(crate::Mode::Plain);
        let input = [std::vec![9; CHUNK_LEN], std::vec![7; CHUNK_LEN], std::vec![2; CHUNK_LEN]];
        let mut out = [[0; OUT_LEN]; 3];
        let hash_many_calls = || crate::COUNTED.with(|c| c[crate::Counted::HashManyCall as usize].get());
        for len in [64, 65, 128, 192, 256, 512, 1024] {
            let before = out;
            let bytes = |i: usize| &input[i][..len];
            let grouped = matches!(len, 64 | 128 | 256 | 512 | 1024);
            let calls_before = hash_many_calls();
            assert_eq!(tree.try_hash_group(out.len(), bytes, |i, digest| out[i] = digest), grouped, "{len} bytes");
            let calls_delta = hash_many_calls() - calls_before;
            assert_eq!(calls_delta, u64::from(grouped), "HashManyCall delta for {len} bytes");
            if grouped {
                for (i, digest) in out.iter().enumerate() {
                    assert_eq!(digest, blake3::hash(bytes(i)).as_bytes());
                }
            } else {
                assert_eq!(out, before, "a group without a kernel leaves no output");
            }
        }
        let before = out;
        let calls_before = hash_many_calls();
        assert!(!tree.try_hash_group(out.len(), |i| &input[i][..if i == 0 { 64 } else { 63 }], |i, digest| out[i] = digest));
        assert!(!tree.try_hash_group(1, |i| &input[i][..64], |i, digest| out[i] = digest));
        assert_eq!(hash_many_calls(), calls_before, "rejected groups make no HashManyCall");
        assert_eq!(out, before, "a mixed group or one message leaves no output");

        // On SME2 hosts, `try_hash_group` requests an SME2 turn starting at
        // `SME2_SIZED_BATCH` (16), never below and never for a rejected group
        // or across user callbacks (kills boundary mutants on ARM64).
        #[cfg(target_arch = "aarch64")]
        if crate::__private::has_sme2() {
            let blocks = [[0x33u8; BLOCK_LEN]; crate::SME2_SIZED_BATCH + 1];
            let mut digests = [[0u8; OUT_LEN]; crate::SME2_SIZED_BATCH + 1];
            let _held = crate::platform::Sme2Turn::acquire();
            // A refused 1-byte group must not consult the SME2 turn.
            crate::RAN.with(|r| r.set(0));
            assert!(!tree.try_hash_group(crate::SME2_SIZED_BATCH, |_| &[0x55u8], |i, d| digests[i] = d));
            assert_eq!(crate::RAN.with(|r| r.get()) & crate::Ran::TurnTaken as u32, 0, "refused group must not reserve SME2");
            for count in [crate::SME2_SIZED_BATCH - 1, crate::SME2_SIZED_BATCH, crate::SME2_SIZED_BATCH + 1] {
                crate::RAN.with(|r| r.set(0));
                assert!(tree.try_hash_group(count, |i| &blocks[i], |i, d| digests[i] = d));
                let took_turn = crate::RAN.with(|r| r.get()) & crate::Ran::TurnTaken as u32 != 0;
                assert_eq!(took_turn, count >= crate::SME2_SIZED_BATCH, "SME2 turn threshold for count={count}");
            }
        }
    }

    /// `count` deterministic messages of `len` bytes, each in its slot
    /// (slot_len), zero past its end: little-endian 64-bit words `len << 48
    /// | index`, so every block differs and a kernel that mixed up its lanes
    /// would be caught.
    fn messages(len: usize, count: usize) -> Vec<u8> {
        let slot = slot_len(len);
        let mut bytes: Vec<u8> = (0..(slot * count).div_ceil(8) as u64).flat_map(|i| ((len as u64) << 48 | i).to_le_bytes()).collect();
        bytes.truncate(slot * count);
        for message in bytes.chunks_exact_mut(slot) {
            message[len..].fill(0);
        }
        bytes
    }

    /// Message `i` of a batch of `len`-byte messages.
    fn message(input: &[u8], len: usize, i: usize) -> &[u8] {
        &input[i * slot_len(len)..][..len]
    }

    /// sme2_sized(len, count), exactly (BLAKE3 #219; a predicate every
    /// build computes, whose answer only an SME2 machine acts on): sixteen
    /// messages or more; one-block messages from ONE_BLOCK_PAD_MIN (11);
    /// messages over a block up to a chunk from SME2_TAIL_MIN (10); 2 to 15
    /// chunks from sme2_chunked_min, on an SME2 build alone; and one message
    /// or more of SME2_SIZED_LEN (16 chunks) or longer.
    #[test]
    fn test_sme2_sized_exactly() {
        assert!(!sme2_sized(0, BLOCK_LEN, 16) && !sme2_sized(0, BLOCK_LEN, 15), "empty messages replicate one digest and never take SME2");
        assert!(!sme2_sized(32, 32, 15) && sme2_sized(32, 32, 16), "packed 16/32-byte batches take SME2 only from 16");
        assert!(!sme2_sized(16, 16, 11) && sme2_sized(16, 16, 16));
        assert!(sme2_sized(BLOCK_LEN, BLOCK_LEN, 11) && !sme2_sized(BLOCK_LEN, BLOCK_LEN, 10), "one-block messages from eleven");
        assert!(sme2_sized(1, BLOCK_LEN, 11) && !sme2_sized(1, BLOCK_LEN, 10), "a byte is a one-block message");
        assert!(sme2_sized(BLOCK_LEN + 1, 2 * BLOCK_LEN, 10) && !sme2_sized(BLOCK_LEN + 1, 2 * BLOCK_LEN, 9), "over a block, up to a chunk, from ten");
        assert!(sme2_sized(CHUNK_LEN, CHUNK_LEN, 10) && !sme2_sized(CHUNK_LEN, CHUNK_LEN, 9));
        assert!(!sme2_sized(BLOCK_LEN, BLOCK_LEN, 10) && sme2_sized(BLOCK_LEN, BLOCK_LEN, 16), "a block at ten: neither rule; sixteen: the batch rule");
        let two_chunks_min = if cfg!(target_arch = "aarch64") { sme2_chunked_min(2 * CHUNK_LEN) } else { 16 };
        assert!(sme2_sized(2 * CHUNK_LEN, 2 * CHUNK_LEN, two_chunks_min) && !sme2_sized(2 * CHUNK_LEN, 2 * CHUNK_LEN, two_chunks_min - 1));
        assert!(!sme2_sized(15 * CHUNK_LEN, 15 * CHUNK_LEN, 1) && !sme2_sized(CHUNK_LEN + 1, 2 * CHUNK_LEN, 1));
        assert!(
            sme2_sized(16 * CHUNK_LEN, 16 * CHUNK_LEN, 1) && !sme2_sized(16 * CHUNK_LEN - 1, 16 * CHUNK_LEN, 1),
            "sixteen chunks, one message: long enough alone"
        );
        assert!(sme2_sized(1 << 20, 1 << 20, 1) && !sme2_sized(1 << 20, 1 << 20, 0), "a long message, none of them: nothing");
    }

    /// Actual kernel widths dispatched on x86-64 (recorded at `Platform::hash_many`
    /// and `pair::hash_many_blocks`): verifies coalesced full heads + rounded
    /// tails across `128 B`, `256 B`, `1024 B`, the unrounded `64 B` exception,
    /// `128 B` `n = 3, 9, 10` fast paths, and `hash_group_across` full chunks.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn test_hash_blocks_arrangement() {
        let calls = |f: &mut dyn FnMut()| -> Vec<(usize, usize)> {
            crate::KERNEL_HASH_MANY_CALLS.with(|v| v.borrow_mut().clear());
            f();
            crate::KERNEL_HASH_MANY_CALLS.with(|v| v.borrow().clone())
        };
        for platform in crate::test::every_platform() {
            let is_512 = {
                #[cfg(target_arch = "x86_64")]
                {
                    matches!(platform, Platform::AVX512)
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    false
                }
            };
            let is_2 = {
                #[cfg(target_arch = "x86_64")]
                {
                    matches!(platform, Platform::AVX2)
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    false
                }
            };
            let is_sse41 = {
                #[cfg(target_arch = "x86_64")]
                {
                    matches!(platform, Platform::SSE41)
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    false
                }
            };
            if !is_512 && !is_2 && !is_sse41 {
                continue;
            }
            // 1. 64 B stays unrounded (`hash_run::<64>`).
            let m64 = messages(BLOCK_LEN, 6);
            let mut out6 = vec![[0u8; OUT_LEN]; 6];
            assert_eq!(
                calls(&mut || hash_many_on(&m64, BLOCK_LEN, BLOCK_LEN, crate::IV, 0, &mut out6, platform)),
                vec![(1, 6)],
                "64 B unrounded on {platform:?}"
            );

            let want_entry: usize = if is_512 {
                crate::avx512::ffi::blake3_servil_hash_many_avx512 as *const () as usize
            } else if is_2 {
                crate::avx2::ffi::blake3_servil_hash_many_avx2 as *const () as usize
            } else {
                crate::sse41::ffi::blake3_servil_hash_many_sse41 as *const () as usize
            };

            // 2. 128 B (2 blocks) via `hash_many_on` (the public batch dispatcher):
            // `n = 3` uses inline 4-lane scratch (with 0 single-block `CompressInPlace`
            // scalar fallbacks on SSE4.1), `5..=7 -> 8`, `9..=10` stay unrounded on
            // AVX-512, `11..=15 -> 16`, `31 -> 16 + 16`, and `131` crosses `TABLE = 128`.
            let m128 = messages(2 * BLOCK_LEN, TABLE + 3);
            for count in [2usize, 3, 4, 5, 7, 8, 9, 10, 11, 15, 16, 31, TABLE + 3] {
                let mut out = vec![[0u8; OUT_LEN]; count];
                crate::COUNTED.with(|c| c[crate::Counted::CompressInPlace as usize].set(0));
                crate::RAN_ENTRIES.with(|r| r.borrow_mut().clear());
                let got = calls(&mut || hash_many_on(&m128[..count * 2 * BLOCK_LEN], 2 * BLOCK_LEN, 2 * BLOCK_LEN, crate::IV, 0, &mut out, platform));
                let ran_entries: std::collections::BTreeSet<usize> = crate::RAN_ENTRIES.with(|r| r.borrow().clone());
                assert_eq!(
                    ran_entries,
                    std::collections::BTreeSet::from([want_entry]),
                    "128 B count={count} on {platform:?} must call only its own ISA hash_many assembly"
                );
                if !is_512 && !is_2 && count == 3 {
                    let single_compress = crate::COUNTED.with(|c| c[crate::Counted::CompressInPlace as usize].get());
                    assert_eq!(single_compress, 0, "SSE4.1 3x128 B must call SSE4.1 hash_many assembly, not scalar CompressInPlace");
                }
                let want: Vec<(usize, usize)> = if is_512 {
                    match count {
                        3 => vec![(2, 4)],
                        5 | 7 => vec![(2, 8)],
                        11 | 15 => vec![(2, 16)],
                        31 => vec![(2, 16), (2, 16)],
                        131 => vec![(2, 128), (2, 4)],
                        _ => vec![(2, count)],
                    }
                } else if is_2 {
                    match count {
                        3 => vec![(2, 4)],
                        5 | 7 => vec![(2, 8)],
                        11 => vec![(2, 8), (2, 4)],
                        15 => vec![(2, 8), (2, 8)],
                        31 => vec![(2, 24), (2, 8)],
                        131 => vec![(2, 128), (2, 4)],
                        _ => vec![(2, count)],
                    }
                } else {
                    match count {
                        3 => vec![(2, 4)],
                        7 => vec![(2, 4), (2, 4)],
                        11 => vec![(2, 8), (2, 4)],
                        15 => vec![(2, 12), (2, 4)],
                        31 => vec![(2, 28), (2, 4)],
                        131 => vec![(2, 128), (2, 4)],
                        _ => vec![(2, count)],
                    }
                };
                assert_eq!(got, want, "128 B count={count} on {platform:?}");
                for (i, o) in out.iter().enumerate() {
                    assert_eq!(*o, *blake3::hash(&m128[i * 2 * BLOCK_LEN..][..2 * BLOCK_LEN]).as_bytes(), "128 B count={count} msg {i}");
                }
            }

            // 2b. 192 B (3 blocks) via `hash_many_on`: `9..=10` remain unrounded
            // on AVX-512 (`blocks >= 4` boundary).
            let m192 = messages(3 * BLOCK_LEN, 10);
            for count in [9usize, 10] {
                let mut out = vec![[0u8; OUT_LEN]; count];
                crate::RAN_ENTRIES.with(|r| r.borrow_mut().clear());
                let got = calls(&mut || hash_many_on(&m192[..count * 3 * BLOCK_LEN], 3 * BLOCK_LEN, 3 * BLOCK_LEN, crate::IV, 0, &mut out, platform));
                let ran_entries: std::collections::BTreeSet<usize> = crate::RAN_ENTRIES.with(|r| r.borrow().clone());
                assert_eq!(
                    ran_entries,
                    std::collections::BTreeSet::from([want_entry]),
                    "192 B count={count} on {platform:?} must call only its own ISA hash_many assembly"
                );
                assert_eq!(got, vec![(3, count)], "192 B count={count} stays unrounded on {platform:?}");
                for (i, o) in out.iter().enumerate() {
                    assert_eq!(*o, *blake3::hash(&m192[i * 3 * BLOCK_LEN..][..3 * BLOCK_LEN]).as_bytes(), "192 B count={count} msg {i}");
                }
            }

            // 3. 256 B (4 blocks) via `hash_many_on`: full rounding including `9..=10 -> 16` on AVX-512.
            let m256 = messages(4 * BLOCK_LEN, 31);
            for count in [3usize, 5, 9, 10, 15, 16, 19, 31] {
                let mut out = vec![[0u8; OUT_LEN]; count];
                crate::RAN_ENTRIES.with(|r| r.borrow_mut().clear());
                let got = calls(&mut || hash_many_on(&m256[..count * 4 * BLOCK_LEN], 4 * BLOCK_LEN, 4 * BLOCK_LEN, crate::IV, 0, &mut out, platform));
                let ran_entries: std::collections::BTreeSet<usize> = crate::RAN_ENTRIES.with(|r| r.borrow().clone());
                assert_eq!(
                    ran_entries,
                    std::collections::BTreeSet::from([want_entry]),
                    "256 B count={count} on {platform:?} must call only its own ISA hash_many assembly"
                );
                let want: Vec<(usize, usize)> = if is_512 {
                    match count {
                        3 => vec![(4, 4)],
                        5 => vec![(4, 8)],
                        9 | 10 | 15 => vec![(4, 16)],
                        16 => vec![(4, 16)],
                        19 => vec![(4, 16), (4, 4)],
                        31 => vec![(4, 16), (4, 16)],
                        _ => unreachable!(),
                    }
                } else if is_2 {
                    match count {
                        3 => vec![(4, 4)],
                        5 => vec![(4, 8)],
                        9 | 10 | 16 => vec![(4, count)],
                        15 => vec![(4, 8), (4, 8)],
                        19 => vec![(4, 16), (4, 4)],
                        31 => vec![(4, 24), (4, 8)],
                        _ => unreachable!(),
                    }
                } else {
                    match count {
                        3 => vec![(4, 4)],
                        15 => vec![(4, 12), (4, 4)],
                        19 => vec![(4, 16), (4, 4)],
                        31 => vec![(4, 28), (4, 4)],
                        _ => vec![(4, count)],
                    }
                };
                assert_eq!(got, want, "256 B count={count} on {platform:?}");
                for (i, o) in out.iter().enumerate() {
                    assert_eq!(*o, *blake3::hash(&m256[i * 4 * BLOCK_LEN..][..4 * BLOCK_LEN]).as_bytes(), "256 B count={count} msg {i}");
                }
            }

            // 4. 1024 B (16 blocks) via `hash_many_on`: routes through `sse41::hash_blocks_x86` -> `hash_many_rounded` (Zen 5 wide 32 on 19/31).
            let m1k = messages(CHUNK_LEN, 31);
            let wide = is_512 && crate::platform::wide_avx512();
            for count in [9usize, 15, 19, 31] {
                let mut out = vec![[0u8; OUT_LEN]; count];
                let got = calls(&mut || hash_many_on(&m1k[..count * CHUNK_LEN], CHUNK_LEN, CHUNK_LEN, crate::IV, 0, &mut out, platform));
                let want: Vec<(usize, usize)> = if wide {
                    match count {
                        9 | 15 => vec![(16, 16)],
                        19 | 31 => vec![(16, 32)],
                        _ => unreachable!(),
                    }
                } else if is_512 {
                    match count {
                        9 | 15 => vec![(16, 16)],
                        19 => vec![(16, 16), (16, 4)],
                        31 => vec![(16, 16), (16, 16)],
                        _ => unreachable!(),
                    }
                } else if is_2 {
                    match count {
                        9 => vec![(16, 9)],
                        15 => vec![(16, 8), (16, 8)],
                        19 => vec![(16, 8), (16, 8), (16, 4)],
                        31 => vec![(16, 8), (16, 8), (16, 8), (16, 8)],
                        _ => unreachable!(),
                    }
                } else {
                    match count {
                        9 => vec![(16, 9)],
                        15 => vec![(16, 4); 4],
                        19 => vec![(16, 4); 5],
                        31 => vec![(16, 4); 8],
                        _ => unreachable!(),
                    }
                };
                assert_eq!(got, want, "1024 B count={count} on {platform:?}");
                for (i, o) in out.iter().enumerate() {
                    assert_eq!(*o, *blake3::hash(&m1k[i * CHUNK_LEN..][..CHUNK_LEN]).as_bytes(), "1024 B count={count} msg {i}");
                }
            }

            // 5. `hash_group_across` (2048 B) rounds full chunks via `hash_many_rounded`.
            if is_512 || is_2 {
                let m2k = messages(2 * CHUNK_LEN, 15);
                let mut out = vec![[0u8; OUT_LEN]; 15];
                let got = calls(&mut || hash_many_on(&m2k[..7 * 2 * CHUNK_LEN], 2 * CHUNK_LEN, 2 * CHUNK_LEN, crate::IV, 0, &mut out[..7], platform));
                assert_eq!(got, vec![(16, 8), (16, 8), (1, 7)], "2048 B n=7 across on {platform:?}");
                for i in 0..7 {
                    assert_eq!(out[i], *blake3::hash(message(&m2k, 2 * CHUNK_LEN, i)).as_bytes());
                }
                if is_512 {
                    let got15 = calls(&mut || hash_many_on(&m2k, 2 * CHUNK_LEN, 2 * CHUNK_LEN, crate::IV, 0, &mut out, platform));
                    assert_eq!(got15, vec![(16, 16), (16, 16), (1, 15)], "2048 B n=15 across on AVX-512");
                }
            }
        }
        // SSE4.1 rounds remainder-3 tails to 4 lanes through `round_x86_blocks`.
        #[cfg(target_arch = "x86_64")]
        {
            assert_eq!(x86_blocks::round_x86_blocks(Platform::SSE41, 4, 7), (4, 4));
            assert_eq!(x86_blocks::round_x86_blocks(Platform::SSE41, 4, 6), (0, 0));
        }
    }

    /// The paths hash_many_on takes by message count (BLAKE3 #219): one-
    /// block messages run on the kernels' table from two messages, one
    /// alone goes the general way; messages of 2 to 15 chunks run across
    /// messages from across_from's count, and one at a time below it.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn test_hash_many_on_paths_by_count() {
        use crate::{IV, Ran};
        let Some(avx2) = Platform::avx2() else { return };
        let ran = |call: &mut dyn FnMut()| {
            crate::RAN.with(|r| r.set(0));
            call();
            crate::RAN.with(|r| r.get())
        };
        let has = |ran: u32, kind: Ran| ran & kind as u32 != 0;
        let mut out = vec![[0u8; OUT_LEN]; 16];
        let blocks = messages(BLOCK_LEN, 2);
        let r = ran(&mut || hash_many_on(&blocks[..BLOCK_LEN], BLOCK_LEN, BLOCK_LEN, IV, 0, &mut out[..1], avx2));
        assert!(!has(r, Ran::BlockRun), "one block alone: the general way");
        let r = ran(&mut || hash_many_on(&blocks, BLOCK_LEN, BLOCK_LEN, IV, 0, &mut out[..2], avx2));
        assert!(has(r, Ran::BlockRun), "two blocks: the table");
        // Up to a chunk, two messages or more: the short runs; one alone,
        // or longer than a chunk, the one-message way.
        for len in [65, 500, CHUNK_LEN] {
            let two = messages(len, 2);
            let r = ran(&mut || hash_many_on(&two[..slot_len(len)], len, slot_len(len), IV, 0, &mut out[..1], avx2));
            assert!(has(r, Ran::MessageAlone) && !has(r, Ran::ShortRun), "{len} B alone: one message");
            let r = ran(&mut || hash_many_on(&two, len, slot_len(len), IV, 0, &mut out[..2], avx2));
            assert!(has(r, Ran::ShortRun) && !has(r, Ran::MessageAlone), "two of {len} B: a short run");
        }
        let two = messages(CHUNK_LEN + 1, 2);
        let r = ran(&mut || hash_many_on(&two, CHUNK_LEN + 1, slot_len(CHUNK_LEN + 1), IV, 0, &mut out[..2], avx2));
        assert!(!has(r, Ran::ShortRun), "two of a chunk and a byte: past the short runs");
        let check_digests = |buf: &[u8], len: usize, out: &[[u8; OUT_LEN]]| {
            for (i, o) in out.iter().enumerate() {
                assert_eq!(*o, *crate::convenience::hash(message(buf, len, i)).as_bytes());
            }
        };
        // Three whole chunks: across from eight messages on AVX2.
        let len = 3 * CHUNK_LEN;
        assert_eq!(across_from(len, avx2), Some(8));
        let eight = messages(len, 8);
        out.fill([0xAA; OUT_LEN]);
        let r = ran(&mut || hash_many_on(&eight[..7 * slot_len(len)], len, slot_len(len), IV, 0, &mut out[..7], avx2));
        assert!(has(r, Ran::MessageAlone) && !has(r, Ran::Across), "seven: one at a time");
        check_digests(&eight, len, &out[..7]);
        out.fill([0xAA; OUT_LEN]);
        let r = ran(&mut || hash_many_on(&eight, len, slot_len(len), IV, 0, &mut out[..8], avx2));
        assert!(has(r, Ran::Across) && !has(r, Ran::MessageAlone), "eight: across");
        check_digests(&eight, len, &out[..8]);
        if let Some(avx512) = Platform::avx512() {
            // Whole-chunk batches on AVX-512: 15 serial, 16 across, 17..=31 =
            // 16 across + serial tail, 32 = all across.
            let mut out32 = vec![[0u8; OUT_LEN]; 32];
            for chunks in [3usize, 15] {
                let len = chunks * CHUNK_LEN;
                let batch = messages(len, 32);
                out32.fill([0xAA; OUT_LEN]);
                let r = ran(&mut || hash_many_on(&batch[..15 * slot_len(len)], len, slot_len(len), IV, 0, &mut out32[..15], avx512));
                assert!(has(r, Ran::MessageAlone) && !has(r, Ran::Across), "AVX-512 {chunks} KiB x 15: serial");
                check_digests(&batch, len, &out32[..15]);
                out32.fill([0xAA; OUT_LEN]);
                let r = ran(&mut || hash_many_on(&batch[..16 * slot_len(len)], len, slot_len(len), IV, 0, &mut out32[..16], avx512));
                assert!(has(r, Ran::Across) && !has(r, Ran::MessageAlone), "AVX-512 {chunks} KiB x 16: across");
                check_digests(&batch, len, &out32[..16]);
                out32.fill([0xAA; OUT_LEN]);
                let r = ran(&mut || hash_many_on(&batch[..17 * slot_len(len)], len, slot_len(len), IV, 0, &mut out32[..17], avx512));
                assert!(has(r, Ran::Across) && has(r, Ran::MessageAlone), "AVX-512 {chunks} KiB x 17: 16 across + 1 serial");
                check_digests(&batch, len, &out32[..17]);
                out32.fill([0xAA; OUT_LEN]);
                let r = ran(&mut || hash_many_on(&batch[..31 * slot_len(len)], len, slot_len(len), IV, 0, &mut out32[..31], avx512));
                assert!(has(r, Ran::Across) && has(r, Ran::MessageAlone), "AVX-512 {chunks} KiB x 31: 16 across + 15 serial");
                check_digests(&batch, len, &out32[..31]);
                out32.fill([0xAA; OUT_LEN]);
                let r = ran(&mut || hash_many_on(&batch, len, slot_len(len), IV, 0, &mut out32[..32], avx512));
                assert!(has(r, Ran::Across) && !has(r, Ran::MessageAlone), "AVX-512 {chunks} KiB x 32: all across");
                check_digests(&batch, len, &out32[..32]);
            }
            // Partial-chunk chain (least == 4 < ACROSS_GROUP): 17 stays all-across.
            let len_p = 3 * CHUNK_LEN + 1;
            let batch_p = messages(len_p, 17);
            out32.fill([0xAA; OUT_LEN]);
            let r = ran(&mut || hash_many_on(&batch_p, len_p, slot_len(len_p), IV, 0, &mut out32[..17], avx512));
            assert!(has(r, Ran::Across) && !has(r, Ran::MessageAlone), "AVX-512 partial x 17: all across");
            check_digests(&batch_p, len_p, &out32[..17]);
        }
    }

    #[test]
    fn test_across_prefix() {
        assert_eq!(across_prefix(16, 16), 16);
        assert_eq!(across_prefix(16, 17), 16);
        assert_eq!(across_prefix(16, 31), 16);
        assert_eq!(across_prefix(16, 32), 32);
        assert_eq!(across_prefix(8, 17), 17);
        assert_eq!(across_prefix(4, 17), 17);
    }

    /// Stack-backed 16 x 3 KiB batch on a 64 KiB worker stack completes without
    /// stack overflow thanks to tiered CV workspace sizing in `hash_group_across`.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn test_hash_many_stack_backed_64kib_worker() {
        crate::initialize();
        // On Windows, CreateThread counts guard pages and OS thread-init frames
        // (~16 KiB) inside the requested stack reservation, while this test's
        // local `[Block; 768]` input buffer already takes 48 KiB.
        let stack_bytes = if cfg!(target_os = "windows") { 96 * 1024 } else { 64 * 1024 };
        let h = std::thread::Builder::new()
            .stack_size(stack_bytes)
            .spawn(|| {
                let mut blocks = [crate::block::Block::ZERO; 768];
                for (i, b) in crate::block::Block::bytes_mut(&mut blocks).iter_mut().enumerate() {
                    *b = (i.wrapping_mul(17) ^ 0x5a) as u8;
                }
                let batch = crate::throughput::Batch::from_blocks(&blocks, 3 * CHUNK_LEN);
                let mut out = [[0u8; OUT_LEN]; 16];
                crate::throughput::hash_many(crate::Mode::Plain, &batch, &mut out);
                let raw = crate::block::Block::bytes(&blocks);
                for (i, got) in out.iter().enumerate() {
                    assert_eq!(*got, *crate::convenience::hash(&raw[i * 3 * CHUNK_LEN..][..3 * CHUNK_LEN]).as_bytes());
                }
            })
            .expect("spawn 64 KiB worker");
        h.join().expect("64 KiB worker completed without stack overflow");
    }

    /// across_from(len, platform), exactly (BLAKE3 #219): the fewest
    /// messages hash_across takes, for 2 to 15 chunks on AVX2 or AVX-512:
    /// the platform's across lanes (8 on AVX2, 16 on AVX-512), or 4 where the
    /// chunks leave the lanes short and a message's own tree is a long chain
    /// (a partial chunk after its whole ones, or two chunks); none for one
    /// chunk, 16 or more, or SSE4.1.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn test_across_from_exactly() {
        let avx2 = Platform::AVX2;
        assert_eq!(across_from(CHUNK_LEN, avx2), None, "one chunk");
        assert_eq!(across_from(CHUNK_LEN + 1, avx2), Some(4), "two chunks, one partial");
        assert_eq!(across_from(2 * CHUNK_LEN, avx2), Some(4), "two whole chunks");
        assert_eq!(across_from(3 * CHUNK_LEN, avx2), Some(8), "three whole chunks: the lanes");
        assert_eq!(across_from(3 * CHUNK_LEN + 1, avx2), Some(4), "four chunks, one partial");
        assert_eq!(across_from(6 * CHUNK_LEN + 500, avx2), Some(4), "seven chunks, one partial, short of the lanes");
        assert_eq!(across_from(7 * CHUNK_LEN + 500, avx2), Some(8), "eight chunks fill the lanes, partial or not");
        assert_eq!(across_from(8 * CHUNK_LEN, avx2), Some(8), "eight whole chunks");
        assert_eq!(across_from(8 * CHUNK_LEN + 1, avx2), Some(8), "nine chunks: the lanes are full");
        assert_eq!(across_from(15 * CHUNK_LEN, avx2), Some(8), "fifteen chunks");
        assert_eq!(across_from(15 * CHUNK_LEN + 1, avx2), None, "sixteen chunks");
        assert_eq!(across_from(16 * CHUNK_LEN, avx2), None);
        assert_eq!(across_from(3 * CHUNK_LEN, Platform::SSE41), None, "SSE4.1 hashes message by message");
        #[cfg(target_arch = "x86_64")]
        {
            // AVX-512 across lanes are capped at ACROSS_GROUP = 16 (never
            // simd_degree()'s 32 for single-tree dispatch). Pin literals so a
            // future simd_degree() change cannot silently drift the threshold.
            assert_eq!(across_from(2 * CHUNK_LEN, Platform::AVX512), Some(4), "two whole chunks: a long chain");
            assert_eq!(across_from(3 * CHUNK_LEN, Platform::AVX512), Some(16), "three whole chunks: ACROSS_GROUP");
            assert_eq!(across_from(8 * CHUNK_LEN, Platform::AVX512), Some(16), "eight whole chunks: ACROSS_GROUP");
            assert_eq!(across_from(8 * CHUNK_LEN + 1, Platform::AVX512), Some(4), "nine chunks, one partial, short of 16");
            assert_eq!(across_from(15 * CHUNK_LEN, Platform::AVX512), Some(16), "fifteen whole chunks: ACROSS_GROUP");
        }
    }

    /// hash_many of `count` messages of
    /// `len` bytes against hash() one message at a time.
    fn check(len: usize, count: usize) {
        let input = messages(len, count);
        let mut out = vec![[0u8; OUT_LEN]; count];
        crate::throughput::hash_many(crate::Mode::Plain, &crate::throughput::Batch::in_place(&crate::test::blocks(&input), len), &mut out);
        for (i, digest) in out.iter().enumerate() {
            assert_eq!(*digest, *crate::convenience::hash(message(&input, len, i)).as_bytes(), "message {i} of {count}, {len} bytes");
        }
    }

    /// Messages of 2 to 16 whole blocks, at counts that fill SME2 groups
    /// and leave remainders.
    #[test]
    fn test_hash_many_whole_blocks() {
        for blocks in 2..=16 {
            for count in [0, 1, 2, 3, 4, 5, 6, 7, 15, 16, 17, 18, 31, 32, 33, 127, 128, 129, 130, 300] {
                check(blocks * BLOCK_LEN, count);
            }
        }
    }

    /// Whole-block x86 batches on every available SIMD implementation,
    /// including tails and table boundaries, against fixed values (official
    /// BLAKE3's digests) in all three modes, with output sentinels.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_whole_blocks_x86_full_width() {
        #[allow(unused_mut)]
        let mut platforms: Vec<_> = [Platform::sse41(), Platform::avx2()].into_iter().flatten().collect();
        #[cfg(target_arch = "x86_64")]
        platforms.extend(Platform::avx512());
        let key = [0x5Au8; crate::KEY_LEN];
        let context = "Linux whole-block batch dispatch";
        let context_key = crate::throughput::context_key(context);
        let modes = [
            (*crate::IV, 0),
            (crate::platform::words_from_le_bytes_32(&key), crate::KEYED_HASH),
            (crate::platform::words_from_le_bytes_32(context_key.as_bytes()), crate::DERIVE_KEY_MATERIAL),
        ];
        let api_modes = [crate::Mode::Plain, crate::Mode::Keyed(&key), crate::Mode::DeriveKey(context)];
        let mut golden = crate::test::Golden::new("whole_blocks_x86_full_width");
        for len in [128, 256, 512, CHUNK_LEN, 2047, 2048, 2049, 4095, 4096, 4097] {
            for count in (0..=33).chain([63, 64, 127, 128, 129, 255]) {
                let bytes = messages(len, count);
                // The digests, once per mode, one message at a time, against
                // the fixed values: the input's alignment below changes
                // nothing about them.
                let wants: Vec<Vec<[u8; OUT_LEN]>> = api_modes
                    .iter()
                    .map(|&mode| (0..count).map(|i| *crate::convenience::hash_with(mode, message(&bytes, len, i)).as_bytes()).collect())
                    .collect();
                for (&mode, want) in api_modes.iter().zip(&wants) {
                    golden.add(want.as_flattened(), || (0..count).flat_map(|i| crate::test::official::hash(mode, message(&bytes, len, i))).collect());
                }
                // Four alignments of the input (a wrong pointer step shows
                // at any of them): 64 took the suite from 2 s to 16 s.
                for offset in [0, 1, 7, 63] {
                    let mut allocation = vec![0; offset + bytes.len()];
                    allocation[offset..].copy_from_slice(&bytes);
                    let input = &allocation[offset..];
                    for ((key_words, flags), want) in modes.iter().zip(&wants) {
                        for &platform in &platforms {
                            let mut out = vec![[0xAA; OUT_LEN]; count + 1];
                            hash_many_on(input, len, slot_len(len), key_words, *flags, &mut out[..count], platform);
                            assert_eq!(&out[..count], want, "{platform:?}, {count} x {len}, offset {offset}, flags {flags}");
                            assert_eq!(out[count], [0xAA; OUT_LEN]);
                        }
                    }
                }
            }
        }
        golden.check(0xba67a57a036242e7);
    }

    /// hash_across with partial chunks (1025, 3073, 7169 bytes: one whole
    /// chunk and a byte, three and a byte, seven and a byte), on every
    /// platform, against the published vectors
    /// (test_vectors/test_vectors.json, byte i = i % 251), each message in
    /// its zero-padded slot.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn across_partial_chunks_matches_published_vectors() {
        let key = b"whats the Elvish word for friend";
        let context = "BLAKE3 2019-12-27 16:29:52 test vectors context";
        let context_key = crate::throughput::context_key(context);
        let modes = [
            (*crate::IV, 0),
            (crate::platform::words_from_le_bytes_32(key), crate::KEYED_HASH),
            (crate::platform::words_from_le_bytes_32(context_key.as_bytes()), crate::DERIVE_KEY_MATERIAL),
        ];
        let cases = [
            (
                1025,
                [
                    "d00278ae47eb27b34faecf67b4fe263f82d5412916c1ffd97c8cb7fb814b8444",
                    "357dc55de0c7e382c900fd6e320acc04146be01db6a8ce7210b7189bd664ea69",
                    "effaa245f065fbf82ac186839a249707c3bddf6d3fdda22d1b95a3c970379bcb",
                ],
            ),
            (
                3073,
                [
                    "7124b49501012f81cc7f11ca069ec9226cecb8a2c850cfe644e327d22d3e1cd3",
                    "68dede9bef00ba89e43f31a6825f4cf433389fedae75c04ee9f0cf16a427c95a",
                    "72613c9ec9ff7e40f8f5c173784c532ad852e827dba2bf85b2ab4b76f7079081",
                ],
            ),
            (
                7169,
                [
                    "a003fc7a51754a9b3c7fae0367ab3d782dccf28855a03d435f8cfe74605e7817",
                    "ed9b1a922c046fdb3d423ae34e143b05ca1bf28b710432857bf738bcedbfa511",
                    "554b0a5efea9ef183f2f9b931b7497995d9eb26f5c5c6dad2b97d62fc5ac31d9",
                ],
            ),
        ];
        for (len, anchors) in cases {
            let slot = slot_len(len);
            for count in &[4usize, 17] {
                let mut input = vec![0u8; slot * count];
                for m in 0..*count {
                    for (i, b) in input[m * slot..][..len].iter_mut().enumerate() {
                        *b = (i % 251) as u8;
                    }
                }
                for ((words, flags), anchor) in modes.iter().zip(anchors) {
                    let expected: [u8; OUT_LEN] = crate::Hash::from_hex(anchor).unwrap().into();
                    for platform in crate::test::every_platform() {
                        let mut out = vec![[0u8; OUT_LEN]; *count];
                        hash_across(&input, len, words, *flags, &mut out, platform);
                        assert!(out.iter().all(|digest| *digest == expected), "{platform:?}: {count} x {len} B");
                    }
                }
            }
        }
    }

    /// Published anchors exercise the two-chunk helper on every platform.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn two_chunk_batch_matches_published_vectors() {
        let key = b"whats the Elvish word for friend";
        let context = "BLAKE3 2019-12-27 16:29:52 test vectors context";
        let context_key = crate::throughput::context_key(context);
        let modes = [
            (*crate::IV, 0),
            (crate::platform::words_from_le_bytes_32(key), crate::KEYED_HASH),
            (crate::platform::words_from_le_bytes_32(context_key.as_bytes()), crate::DERIVE_KEY_MATERIAL),
        ];
        // test_vectors/test_vectors.json: 2048 bytes, byte i = i % 251.
        let anchors = [
            "e776b6028c7cd22a4d0ba182a8bf62205d2ef576467e838ed6f2529b85fba24a",
            "879cf1fa2ea0e79126cb1063617a05b6ad9d0b696d0d757cf053439f60a99dd1",
            "7b2945cb4fef70885cc5d78a87bf6f6207dd901ff239201351ffac04e1088a23",
        ];
        let message: Vec<u8> = (0..2 * CHUNK_LEN).map(|i| (i % 251) as u8).collect();
        for count in [4, 17] {
            let input = message.repeat(count);
            for ((words, flags), anchor) in modes.iter().zip(anchors) {
                let expected: [u8; OUT_LEN] = crate::Hash::from_hex(anchor).unwrap().into();
                for platform in crate::test::every_platform() {
                    let mut out = vec![[0u8; OUT_LEN]; count];
                    hash_across(&input, 2 * CHUNK_LEN, words, *flags, &mut out, platform);
                    assert!(out.iter().all(|digest| *digest == expected), "{platform:?}");
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn four_chunk_batch_matches_published_vectors() {
        let key = b"whats the Elvish word for friend";
        let context = "BLAKE3 2019-12-27 16:29:52 test vectors context";
        let context_key = crate::throughput::context_key(context);
        let modes = [
            (*crate::IV, 0),
            (crate::platform::words_from_le_bytes_32(key), crate::KEYED_HASH),
            (crate::platform::words_from_le_bytes_32(context_key.as_bytes()), crate::DERIVE_KEY_MATERIAL),
        ];
        // Published test_vectors/test_vectors.json, 4096 bytes, i % 251.
        let anchors = [
            "015094013f57a5277b59d8475c0501042c0b642e531b0a1c8f58d2163229e969",
            "befc660aea2f1718884cd8deb9902811d332f4fc4a38cf7c7300d597a081bfc0",
            "1e0d7f3db8c414c97c6307cbda6cd27ac3b030949da8e23be1a1a924ad2f25b9",
        ];
        let message: Vec<u8> = (0..4 * CHUNK_LEN).map(|i| (i % 251) as u8).collect();
        for count in [4, 17] {
            let input = message.repeat(count);
            for ((words, flags), anchor) in modes.iter().zip(anchors) {
                let expected: [u8; OUT_LEN] = crate::Hash::from_hex(anchor).unwrap().into();
                for platform in crate::test::every_platform() {
                    let mut out = vec![[0u8; OUT_LEN]; count];
                    hash_across(&input, 4 * CHUNK_LEN, words, *flags, &mut out, platform);
                    assert!(out.iter().all(|digest| *digest == expected), "{platform:?}");
                }
            }
        }
    }

    /// Whole-block multi-message batches (`256 B`, 0..=40 outputs) across every
    /// platform this CPU supports (`sse41::hash_blocks_x86` on x86-64, NEON/SME2
    /// `hash_blocks` on AArch64), verifying digests and untouched trailing sentinels.
    #[test]
    fn test_hash_blocks_multi_count_sentinels() {
        let platforms = crate::test::every_platform();
        for count in 0..=40 {
            let input = messages(4 * BLOCK_LEN, count);
            for &platform in &platforms {
                let mut out = vec![[0xAAu8; OUT_LEN]; count + 16];
                #[cfg(target_arch = "x86_64")]
                x86_blocks::hash_blocks_x86(&input, 4, crate::IV, 0, &mut out[..count], platform, BLOCK_LEN);
                #[cfg(target_arch = "aarch64")]
                hash_blocks(&input, 4, crate::IV, 0, &mut out[..count], platform, BLOCK_LEN); // (riscv64 loop follows; kept adjacent so the diff hunk stays anchored)
                #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
                for i in 0..count {
                    out[i] = *crate::hash_serial_on(message(&input, 256, i), crate::IV, 0, platform).as_bytes();
                }
                assert!(out[count..].iter().all(|d| *d == [0xAA; OUT_LEN]), "{platform:?}, {count}: a store past the last output");
                for (i, digest) in out[..count].iter().enumerate() {
                    assert_eq!(*digest, *crate::convenience::hash(message(&input, 256, i)).as_bytes(), "{platform:?}, message {i} of {count}");
                }
            }
        }
    }

    /// The keyed and derive-key modes through every batch path on every
    /// platform this CPU has (one-block runs, short blocks, whole blocks,
    /// two chunks, 2-15 chunks, longer messages),
    /// against keyed_hash() and derive_key() one message at a time.
    #[test]
    fn test_hash_many_modes_every_platform() {
        #[allow(unused_mut)]
        let mut platforms = vec![Platform::detect()];
        #[cfg(target_arch = "aarch64")]
        platforms.push(Platform::neon().expect("NEON on AArch64"));
        let key = [0x5Au8; crate::KEY_LEN];
        let context = "blake3-servil many modes test";
        let context_key = crate::throughput::context_key(context);
        let modes: [(CVWords, u8, &dyn Fn(&[u8]) -> [u8; OUT_LEN]); 2] = [
            (crate::platform::words_from_le_bytes_32(&key), crate::KEYED_HASH, &|m| *crate::convenience::hash_with(crate::Mode::Keyed(&key), m).as_bytes()),
            (crate::platform::words_from_le_bytes_32(context_key.as_bytes()), crate::DERIVE_KEY_MATERIAL, &|m| {
                *crate::convenience::hash_with(crate::Mode::DeriveKey(context), m).as_bytes()
            }),
        ];
        for len in [0, 1, 63, BLOCK_LEN, 100, 256, 1000, CHUNK_LEN, CHUNK_LEN + 1, 2000, 2 * CHUNK_LEN, 4000, 15 * CHUNK_LEN, 16 * CHUNK_LEN + 5] {
            for count in [1, 2, 3, 4, 5, 10, 11, 12, 16, 17, 21, 33, 129] {
                let input = messages(len, count);
                for (key_words, flags, one) in &modes {
                    let want: Vec<[u8; OUT_LEN]> = (0..count).map(|i| one(message(&input, len, i))).collect();
                    for &platform in &platforms {
                        let mut out = vec![[0u8; OUT_LEN]; count];
                        hash_many_on(&input, len, slot_len(len), key_words, *flags, &mut out, platform);
                        assert_eq!(out, want, "{platform:?}, flags {flags}, {count} x {len} B");
                    }
                }
            }
        }
    }

    /// Batches of 1 to 17 messages of up to a block (the pair kernel's path
    /// for 2 to 8, prefetched plans beyond), every mode: each digest matches
    /// `hash_with`.
    #[test]
    fn test_small_batches_after_a_pause() {
        let key = [7u8; 32];
        for mode in [crate::Mode::Plain, crate::Mode::Keyed(&key), crate::Mode::DeriveKey("after a pause")] {
            for len in [0, 1, 31, 63, 64] {
                for count in 1..=17 {
                    let slot = slot_len(len);
                    let mut input = vec![0u8; slot * count];
                    for (k, s) in input.chunks_mut(slot).enumerate() {
                        for (j, b) in s[..len].iter_mut().enumerate() {
                            *b = (k * 31 + j) as u8;
                        }
                    }
                    let mut out = vec![[0u8; OUT_LEN]; count];
                    crate::throughput::hash_many(mode, &crate::throughput::Batch::in_place(&crate::test::blocks(&input), len), &mut out);
                    for (k, digest) in out.iter().enumerate() {
                        assert_eq!(digest, crate::convenience::hash_with(mode, &input[k * slot..][..len]).as_bytes(), "len {len} count {count} message {k}");
                    }
                }
            }
        }
    }

    /// The length check holds in every build, inside the crate too: it
    /// stands before the kernels, which would read a short input past its
    /// end.
    #[test]
    #[should_panic(expected = "input holds one slot per output")]
    fn test_a_short_input_is_refused_before_the_kernels() {
        crate::initialize();
        hash_many_on(&[0u8; 64], 64, 64, crate::IV, 0, &mut [[0u8; OUT_LEN]; 2], crate::platform::Platform::detect());
    }

    /// The slot check too, in every build: this call crashed 0.9.0's
    /// release build, its two bytes named a 64-byte message (BLAKE3 #419).
    #[test]
    #[should_panic(expected = "a slot is whole blocks or a packed message")]
    fn test_a_slot_of_another_size_is_refused_before_the_kernels() {
        crate::initialize();
        hash_many_on(&[0u8; 2], 64, 1, crate::IV, 0, &mut [[0u8; OUT_LEN]; 2], crate::platform::Platform::detect());
    }

    #[test]
    #[should_panic(expected = "input holds one slot per output")]
    fn test_hash_many_needs_the_input_it_names() {
        crate::throughput::hash_many(
            crate::Mode::Plain,
            &crate::throughput::Batch::from_blocks(&[crate::throughput::Block::ZERO], 64),
            &mut [[0u8; OUT_LEN]; 2],
        );
    }

    #[test]
    fn test_assert_slots_and_slot_len_reject_invalid_shapes() {
        // Packed widths are strictly 16 and 32 bytes.
        assert_slots(&[0u8; 16], 16, 16, 1);
        assert_slots(&[0u8; 32], 32, 32, 1);
        assert_slots(&[0u8; 64], 0, 64, 1);
        for (len, slot, count) in [(0, 0, 1), (0, 0, 0), (17, 17, 1), (3, 3, 0), (63, 63, 1)] {
            assert!(
                std::panic::catch_unwind(|| assert_slots(&[0u8; 64][..slot * count], len, slot, count)).is_err(),
                "invalid packed shape ({len}, {slot}, {count}) must panic"
            );
        }
        assert!(std::panic::catch_unwind(|| slot_len(usize::MAX)).is_err(), "slot_len(usize::MAX) must panic instead of wrapping");
        assert!(std::panic::catch_unwind(|| slot_len(usize::MAX - 62)).is_err(), "slot_len near usize::MAX must panic");
    }

    /// Empty and single-message batches (`outputs.len() <= 1`) match official
    /// BLAKE3 across empty, partial, whole-block, full-chunk, multi-chunk, and
    /// packed shapes in every mode.
    #[test]
    fn test_single_message_batch_all_shapes_and_modes() {
        crate::initialize();
        let platform = Platform::detect();
        let key_bytes = [0x5Au8; 32];
        let keyed = crate::platform::words_from_le_bytes_32(&key_bytes);
        let ctx = "single batch";
        let derive_key = crate::throughput::context_key(ctx);
        let derive = crate::platform::words_from_le_bytes_32(derive_key.as_bytes());
        let modes = [
            (crate::Mode::Plain, crate::IV, 0u8),
            (crate::Mode::Keyed(&key_bytes), &keyed, crate::KEYED_HASH),
            (crate::Mode::DeriveKey(ctx), &derive, crate::DERIVE_KEY_MATERIAL),
        ];
        // Empty output slices do no hashing.
        for (len, slot) in [(0usize, BLOCK_LEN), (32, 32), (64, BLOCK_LEN)] {
            crate::RAN.with(|r| r.set(0));
            hash_many_on(&[], len, slot, crate::IV, 0, &mut [], platform);
            assert_eq!(crate::RAN.with(|r| r.get()), 0, "empty batch len={len} slot={slot} should record no path");
        }
        for len in [0usize, 1, 16, 32, 48, 63, 64, 65, 128, 1023, 1024, 1025, 4096] {
            let buf = messages(len, 1);
            let slot = slot_len(len);
            for &(mode, key, flags) in &modes {
                let mut out = [[0u8; OUT_LEN]; 1];
                crate::RAN.with(|r| r.set(0));
                hash_many_on(&buf, len, slot, key, flags, &mut out, platform);
                let ran = crate::RAN.with(|r| r.get());
                assert!(ran & crate::Ran::MessageAlone as u32 != 0, "len={len} should record MessageAlone");
                let expected = crate::test::official::hash(mode, &buf[..len]);
                assert_eq!(out[0], expected, "single batch len={len} flags={flags}");
            }
        }
        // Packed single-message batches (`slot == len` for 16/32 B).
        for len in [16usize, 32] {
            let mut msg = vec![0u8; len];
            crate::test::paint_test_input(&mut msg);
            for &(mode, key, flags) in &modes {
                let mut out = [[0u8; OUT_LEN]; 1];
                crate::RAN.with(|r| r.set(0));
                hash_many_on(&msg, len, len, key, flags, &mut out, platform);
                let ran = crate::RAN.with(|r| r.get());
                assert!(ran & crate::Ran::MessageAlone as u32 != 0, "packed len={len} should record MessageAlone");
                let expected = crate::test::official::hash(mode, &msg);
                assert_eq!(out[0], expected, "packed single batch len={len} flags={flags}");
            }
        }
    }
}
