//! The calls' input: [`Block`]s, 64 bytes each on a 64-byte boundary, and
//! [`Batch`], the batch calls' block-aligned input, which holds messages of one
//! length in them with every byte past each message zero (BLAKE3 #146,
//! BLAKE3 #205). Heap-allocated owning batches (`Batch::new`, `Packed<N>`) live
//! in `blake3-servil`; `blake3-servil-core` stays strictly `#![no_std]` with
//! zero `alloc`.

use crate::BLOCK_LEN;

/// 64 bytes on a 64-byte boundary: the unit the calls read, so every
/// message starts on a cache line. A [`Batch`] holds its messages in
/// blocks, each message starting a block and taking whole blocks (one for
/// an empty message).
///
/// # Trait implementations
///
/// - `Clone` duplicates all 64 bytes in another aligned block.
/// - `Copy` preserves every byte, including any padding of a message within
///   the block.
/// - `Debug` prints every byte in hexadecimal, including message padding.
/// - `Eq` treats blocks as equal exactly when their byte arrays agree.
/// - `PartialEq` compares all contents as ordinary byte arrays, without a
///   constant-time guarantee.
#[repr(C, align(64))]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Block(pub [u8; BLOCK_LEN]);

impl Block {
    /// A block of zeros.
    pub const ZERO: Block = Block([0; BLOCK_LEN]);

    /// The blocks' bytes, in order.
    pub fn bytes(blocks: &[Block]) -> &[u8] {
        // Sound: a Block is 64 bytes with no padding, and u8 needs no alignment.
        unsafe { core::slice::from_raw_parts(blocks.as_ptr().cast(), blocks.len() * BLOCK_LEN) }
    }

    /// The blocks' bytes, in order, for writing.
    pub fn bytes_mut(blocks: &mut [Block]) -> &mut [u8] {
        // Sound: as in bytes, and the borrow is exclusive.
        unsafe { core::slice::from_raw_parts_mut(blocks.as_mut_ptr().cast(), blocks.len() * BLOCK_LEN) }
    }

    /// `bytes` as blocks, without a copy, when they start on a 64-byte
    /// boundary and are whole blocks (bytes already in place, such as a
    /// mapped file's records), or are empty: `None` otherwise.
    pub fn from_bytes(bytes: &[u8]) -> Option<&[Block]> {
        // An empty slice's pointer says nothing of placement.
        if bytes.is_empty() {
            return Some(&[]);
        }
        if bytes.as_ptr().align_offset(BLOCK_LEN) != 0 || bytes.len() % BLOCK_LEN != 0 {
            return None;
        }
        // Sound: aligned and whole blocks, just checked; Block has no padding.
        Some(unsafe { core::slice::from_raw_parts(bytes.as_ptr().cast(), bytes.len() / BLOCK_LEN) })
    }
}

impl core::fmt::Debug for Block {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "Block({:02x?})", &self.0[..])
    }
}

/// The blocks each message of `message_len` bytes takes: its bytes in
/// whole blocks, one for an empty message.
#[inline]
pub(crate) fn blocks_per(message_len: usize) -> usize {
    message_len.div_ceil(BLOCK_LEN).max(1)
}

/// Messages of one length borrowed in [`Block`]s, the batch calls' block-aligned
/// input: each message starts a block, and every byte past each nonempty
/// message's end is zero.
///
/// Construct with [`Batch::from_blocks`] when messages already fill whole
/// 64-byte blocks (such as a Merkle layer's 64-byte parent pairs or fixed-size
/// records), or [`Batch::from_blocks_with`] for arbitrary message lengths in
/// caller-owned mutable `[Block]` storage with zero heap allocation.
///
/// ```
/// # blake3_servil_core::initialize();
/// use blake3_servil_core::{Mode, convenience, throughput::{self, Batch, Block}};
/// let mut storage = [Block::ZERO; 6]; // 3 messages of 100 B (2 blocks each)
/// let batch = Batch::from_blocks_with(&mut storage, 100, |i, msg| msg.fill(i as u8));
/// let mut out = [[0u8; 32]; 3];
/// throughput::hash_many(Mode::Plain, &batch, &mut out);
/// assert_eq!(out[2], *convenience::hash(&[2u8; 100]).as_bytes());
/// ```
///
/// # Trait implementations
///
/// - `Clone` copies the read-only borrow and message length without copying
///   blocks.
/// - `Copy` preserves the read-only borrow and message length.
/// - `Prepared` presents the messages in order in whole-block slots, with
///   at least one block per slot.
#[derive(Clone, Copy)]
pub struct Batch<'a> {
    blocks: &'a [Block],
    message_len: usize,
}

#[inline]
fn batch_slot_bytes(blocks_len: usize, message_len: usize) -> usize {
    let slot = message_len.checked_next_multiple_of(BLOCK_LEN).expect("batch slot overflow").max(BLOCK_LEN);
    let per = slot / BLOCK_LEN;
    assert!(blocks_len % per == 0, "{blocks_len} blocks hold no whole number of {message_len}-byte messages");
    slot
}

impl<'a> Batch<'a> {
    /// The messages of `message_len` bytes that `blocks` holds, borrowed
    /// with no copy, where they fill their blocks: `message_len` a
    /// multiple of 64 (no byte past a message's end to keep zero; an empty
    /// message's block, which hashing ignores, counts as one), and `blocks`
    /// a whole number of messages (checked here in every build).
    #[inline]
    pub fn from_blocks(blocks: &'a [Block], message_len: usize) -> Self {
        assert!(
            message_len % BLOCK_LEN == 0,
            "Batch::from_blocks takes messages that fill their blocks, not {message_len} B (use Batch::from_blocks_with for arbitrary lengths)"
        );
        batch_slot_bytes(blocks.len(), message_len);
        Batch { blocks, message_len }
    }

    /// Initialize `blocks` in place as a batch of `message_len`-byte messages
    /// with zero allocation: zeroes every padding byte past `message_len` in
    /// each slot and calls `write_message(i, msg)` with only message `i`'s
    /// `message_len` bytes so padding bytes can never be left nonzero.
    ///
    /// Panics if `message_len` overflows a whole-block slot length or `blocks`
    /// does not hold a whole number of slots.
    #[inline]
    pub fn from_blocks_with(blocks: &'a mut [Block], message_len: usize, mut write_message: impl FnMut(usize, &mut [u8])) -> Self {
        let slot = batch_slot_bytes(blocks.len(), message_len);
        for (i, slot_bytes) in Block::bytes_mut(blocks).chunks_exact_mut(slot).enumerate() {
            let (msg, pad) = slot_bytes.split_at_mut(message_len);
            if message_len > 0 {
                pad.fill(0);
            }
            write_message(i, msg);
        }
        Batch { blocks, message_len }
    }

    /// For the crate's own tests: `blocks` as a batch of `message_len`-byte
    /// messages in place, checking trailing zero padding.
    #[cfg(test)]
    pub(crate) fn in_place(blocks: &'a [Block], message_len: usize) -> Self {
        let slot = batch_slot_bytes(blocks.len(), message_len);
        assert!(
            Block::bytes(blocks).chunks_exact(slot).all(|s| message_len == 0 || s[message_len..].iter().all(|&b| b == 0)),
            "a test's batch has a nonzero byte past a message"
        );
        Batch { blocks, message_len }
    }

    /// The messages' length.
    #[inline]
    pub fn message_len(&self) -> usize {
        self.message_len
    }

    /// How many whole messages it holds.
    #[inline]
    pub fn len(&self) -> usize {
        self.blocks.len() / blocks_per(self.message_len)
    }

    /// Whether it holds no messages.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }

    /// Its blocks, as the kernels read them: each message at the start of
    /// its blocks, with every byte past a nonempty message's end zero (a
    /// borrowed zero-length batch preserves its caller's original block
    /// bytes, which empty-message hashing ignores).
    #[inline]
    pub fn blocks(&self) -> &'a [Block] {
        self.blocks
    }
}

/// The batch calls' input: messages of one length, prepared so that a
/// call reads them as they are. [`Batch`] holds them in aligned blocks for any
/// length; borrowed `&[[u8; N]]` slices (`N` = 16, 32, or 64) hold
/// fixed-width messages end to end (and `blake3-servil` implements `Prepared`
/// for its owning `OwnedBatch` and `Packed<N>` types). Guarded by an
/// `unsafe` hidden supertrait so safe external code cannot implement it.
pub trait Prepared: crate::__private::PreparedSealed {
    /// The messages' bytes, one every `slot` bytes.
    #[doc(hidden)]
    fn bytes(&self) -> &[u8];
    /// Each message's length.
    #[doc(hidden)]
    fn message_len(&self) -> usize;
    /// The stride from one message to the next.
    #[doc(hidden)]
    fn slot(&self) -> usize;
    /// The messages `messages` of this batch, as a batch: for a program
    /// that hashes a batch in parts (each part on a thread of its own).
    ///
    /// Requires a range within the batch.
    ///
    /// ```
    /// # blake3_servil_core::initialize();
    /// use blake3_servil_core::{Mode, throughput::{self, Batch, Block, Prepared}};
    /// let mut storage = [Block::ZERO; 16];
    /// let batch = Batch::from_blocks_with(&mut storage, 100, |i, msg| msg.fill(i as u8));
    /// let (mut whole, mut parts) = ([[0u8; 32]; 8], [[0u8; 32]; 8]);
    /// throughput::hash_many(Mode::Plain, &batch, &mut whole);
    /// throughput::hash_many(Mode::Plain, &batch.part(0..3), &mut parts[..3]);
    /// throughput::hash_many(Mode::Plain, &batch.part(3..8), &mut parts[3..]);
    /// assert_eq!(whole, parts);
    /// ```
    fn part(&self, messages: core::ops::Range<usize>) -> Part<'_> {
        let slot = self.slot();
        assert!(messages.start <= messages.end && messages.end <= self.bytes().len() / slot, "the part {messages:?} lies within the batch");
        Part { bytes: &self.bytes()[messages.start * slot..messages.end * slot], message_len: self.message_len(), slot }
    }
}

/// Some of a batch's messages, in place: [`Prepared::part`] makes it.
///
/// # Trait implementations
///
/// - `Clone` borrows the same range without copying its messages.
/// - `Copy` preserves the read-only view and its stride.
/// - `Prepared` presents the selected messages in their original order and
///   layout.
#[derive(Clone, Copy)]
pub struct Part<'a> {
    bytes: &'a [u8],
    message_len: usize,
    slot: usize,
}

impl<'a> Part<'a> {
    /// Reconstruct a checked `Part` from raw bytes, message length, and slot
    /// width previously obtained from a validated [`Prepared`] batch (such as
    /// `blake3-servil`'s worker tasks; BLAKE3 #458). Exposed cross-crate only
    /// through `crate::__private::part_from_checked_slots`.
    ///
    /// # Safety
    ///
    /// `bytes`, `message_len`, and `slot` must designate a slot-aligned
    /// subrange (starting on a message boundary, whole `slot` bytes per
    /// message) of a single validated [`Prepared`] batch obeying
    /// [`crate::__private::PreparedSealed`]'s layout contract (block-padded
    /// whole `BLOCK_LEN` slots with zero trailing padding when `message_len > 0`,
    /// or tightly packed 16/32-byte slots).
    #[inline]
    pub(crate) unsafe fn from_checked_slots(bytes: &'a [u8], message_len: usize, slot: usize) -> Self {
        let valid_layout = (slot == blocks_per(message_len) * BLOCK_LEN) || (slot == message_len && matches!(message_len, 16 | 32));
        assert!(slot > 0 && valid_layout && bytes.len() % slot == 0, "checked part must hold whole valid slots");
        Part { bytes, message_len, slot }
    }
}

impl Prepared for Part<'_> {
    #[inline]
    fn bytes(&self) -> &[u8] {
        self.bytes
    }
    #[inline]
    fn message_len(&self) -> usize {
        self.message_len
    }
    #[inline]
    fn slot(&self) -> usize {
        self.slot
    }
}

// Sound: `Batch` enforces whole-block slots and zero padding past `message_len` at construction.
#[doc(hidden)]
unsafe impl crate::__private::PreparedSealed for Batch<'_> {}
// Sound: `Part` is constructed only from slot-aligned subslices of validated `Prepared` batches.
#[doc(hidden)]
unsafe impl crate::__private::PreparedSealed for Part<'_> {}

impl Prepared for Batch<'_> {
    #[inline]
    fn bytes(&self) -> &[u8] {
        Block::bytes(self.blocks())
    }
    #[inline]
    fn message_len(&self) -> usize {
        self.message_len
    }
    #[inline]
    fn slot(&self) -> usize {
        blocks_per(self.message_len) * BLOCK_LEN
    }
}

macro_rules! impl_prepared_slice {
    ($($n:literal),+) => {
        $(
            // Sound: `[[u8; $n]]` has contiguous `$n`-byte slots with `message_len == slot == $n` (no padding bytes).
            #[doc(hidden)]
            unsafe impl crate::__private::PreparedSealed for [[u8; $n]] {}
            impl Prepared for [[u8; $n]] {
                #[inline]
                fn bytes(&self) -> &[u8] {
                    self.as_flattened()
                }
                #[inline]
                fn message_len(&self) -> usize {
                    $n
                }
                #[inline]
                fn slot(&self) -> usize {
                    $n
                }
            }
        )+
    };
}

impl_prepared_slice!(16, 32, 64);

#[cfg(test)]
mod test {
    use super::*;
    use crate::Mode;
    use crate::throughput::hash_many;

    #[test]
    fn test_from_bytes_takes_aligned_whole_blocks_only() {
        let blocks = [Block::ZERO; 3];
        let bytes = Block::bytes(&blocks);
        assert_eq!(Block::from_bytes(bytes).map(<[Block]>::len), Some(3));
        assert_eq!(Block::from_bytes(&bytes[..128]).map(<[Block]>::len), Some(2));
        assert!(Block::from_bytes(&bytes[16..80]).is_none(), "16 bytes into a line");
        assert!(Block::from_bytes(&bytes[..100]).is_none(), "a partial block");
        assert_eq!(Block::from_bytes(&[]).map(<[Block]>::len), Some(0));
    }

    #[test]
    fn test_from_blocks_borrows_messages_that_fill_their_blocks() {
        crate::initialize();
        let blocks: std::vec::Vec<Block> = (0..4).map(|i| Block([i as u8; 64])).collect();
        let batch = Batch::from_blocks(&blocks, 128);
        assert_eq!((batch.len(), batch.is_empty(), batch.blocks().as_ptr()), (2, false, blocks.as_ptr()), "borrowed, not copied");
        let empty = Batch::from_blocks(&[], 128);
        assert_eq!((empty.len(), empty.is_empty()), (0, true));
        let mut out = [[0u8; 32]; 2];
        hash_many(Mode::Plain, &batch, &mut out);
        assert_eq!(out[1], *crate::convenience::hash(Block::bytes(&blocks[2..])).as_bytes());
        assert!(std::panic::catch_unwind(|| Batch::from_blocks(&blocks, 100)).is_err(), "100-byte messages");
        assert!(std::panic::catch_unwind(|| Batch::from_blocks(&blocks[..1], 128)).is_err(), "one block of 128-byte messages");
        assert!(std::panic::catch_unwind(|| Batch::from_blocks(&blocks[..3], 128)).is_err(), "three blocks of 128-byte messages");
    }

    #[test]
    fn test_from_blocks_with_zeroes_padding_and_hashes_all_lengths() {
        crate::initialize();
        for len in [0usize, 1, 32, 63, 64, 65, 100, 1000, 1024, 1025] {
            let per = blocks_per(len);
            // Pre-dirty every byte to prove `from_blocks_with` zeroes padding.
            let mut storage = std::vec![Block([0xEE; 64]); per * 5];
            let batch = Batch::from_blocks_with(&mut storage, len, |i, msg| {
                assert_eq!(msg.len(), len);
                msg.fill(0x20 + i as u8);
            });
            assert_eq!((batch.message_len(), batch.len(), batch.is_empty()), (len, 5, false));
            let slot = per * BLOCK_LEN;
            for (i, s) in Block::bytes(batch.blocks()).chunks_exact(slot).enumerate() {
                if len > 0 {
                    assert!(s[len..].iter().all(|&b| b == 0), "{len} B msg {i}: padding not zeroed");
                }
            }
            let mut out = [[0u8; 32]; 5];
            hash_many(Mode::Plain, &batch, &mut out);
            for (i, d) in out.iter().enumerate() {
                assert_eq!(*d, *crate::convenience::hash(&std::vec![0x20 + i as u8; len]).as_bytes(), "{len} B msg {i}");
            }
        }
        assert!(
            std::panic::catch_unwind(|| {
                let mut b = [Block::ZERO; 1];
                let _ = Batch::from_blocks_with(&mut b, 100, |_, _| {});
            })
            .is_err()
        );
        assert!(
            std::panic::catch_unwind(|| {
                let mut b: [Block; 0] = [];
                let _ = Batch::from_blocks_with(&mut b, usize::MAX, |_, _| {});
            })
            .is_err()
        );
        assert!(std::format!("{:?}", Block::ZERO).starts_with("Block([00, 00"));
    }

    #[test]
    fn borrowed_array_slices_hash_as_packed() {
        crate::initialize();
        let key = [0x42u8; 32];
        for mode in [Mode::Plain, Mode::Keyed(&key), Mode::DeriveKey("slice packed")] {
            for count in [0, 1, 2, 7, 16, 17, 129, 260] {
                let s16: Vec<[u8; 16]> = (0..count).map(|i| [(i as u8).wrapping_mul(3); 16]).collect();
                let mut out16 = vec![[0u8; 32]; count];
                hash_many(mode, s16.as_slice(), &mut out16);
                for (i, m) in s16.iter().enumerate() {
                    assert_eq!(out16[i], *crate::convenience::hash_with(mode, m).as_bytes());
                }

                let s32: Vec<[u8; 32]> = (0..count).map(|i| [(i as u8).wrapping_mul(5); 32]).collect();
                let mut out32 = vec![[0u8; 32]; count];
                hash_many(mode, s32.as_slice(), &mut out32);
                for (i, m) in s32.iter().enumerate() {
                    assert_eq!(out32[i], *crate::convenience::hash_with(mode, m).as_bytes());
                }

                let s64: Vec<[u8; 64]> = (0..count).map(|i| [(i as u8).wrapping_mul(11); 64]).collect();
                let mut out64 = vec![[0u8; 32]; count];
                hash_many(mode, s64.as_slice(), &mut out64);
                for (i, m) in s64.iter().enumerate() {
                    let want = *crate::convenience::hash_with(mode, m).as_bytes();
                    assert_eq!(out64[i], want);
                }
            }
        }
        // Verify odd-byte-aligned `[u8; 64]` slices (alignment 1) work cleanly.
        let count = 17;
        let mut raw = vec![0u8; 1 + count * 64];
        for i in 0..count {
            raw[1 + i * 64..1 + (i + 1) * 64].fill((i as u8).wrapping_mul(29).wrapping_add(3));
        }
        let (chunks, rem) = raw[1..].as_chunks::<64>();
        assert!(rem.is_empty());
        assert_eq!((chunks.as_ptr() as usize) & 1, 1);
        let mut out = vec![[0u8; 32]; count];
        hash_many(Mode::Plain, chunks, &mut out);
        for i in 0..count {
            let want = *crate::convenience::hash(&chunks[i]).as_bytes();
            assert_eq!(out[i], want);
        }
    }
}
