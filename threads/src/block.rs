//! Owning heap-backed batch types for `blake3-servil`: [`OwnedBatch`] and
//! [`Packed`], both implementing `blake3-servil-core`'s single [`Prepared`]
//! trait alongside the re-exported zero-alloc [`Batch`], [`Block`], and [`Part`].

use crate::BLOCK_LEN;
use blake3_servil_core::__private::{PreparedSealed, blocks_per};
pub use blake3_servil_core::throughput::{Batch, Block, Part, Prepared};

/// Heap-backed owning batch of messages of one length in [`Block`]s: each
/// message starts a 64-byte block, and every byte past each message's end is
/// zero. Has no lifetime parameter (`'static`), no copy-on-write branch, and
/// implements [`Prepared`] directly for [`hash_many`](crate::throughput::hash_many),
/// [`hash_many_multithreaded`](crate::throughput::hash_many_multithreaded),
/// and [`Pipeline`](crate::throughput::Pipeline).
///
/// ```
/// # blake3_servil::initialize();
/// use blake3_servil::{Mode, convenience, throughput::{self, OwnedBatch}};
/// let mut batch = OwnedBatch::new(100, 3);
/// for i in 0..3 {
///     batch.set(i, &[i as u8; 100]);
/// }
/// let mut out = [[0u8; 32]; 3];
/// throughput::hash_many(Mode::Plain, &batch, &mut out);
/// assert_eq!(out[2], *convenience::hash(&[2u8; 100]).as_bytes());
/// ```
///
/// # Trait implementations
///
/// - `Clone` copies the owned blocks, keeping the same messages and padding.
/// - `Prepared` presents the messages in order in whole-block slots, with
///   at least one block per slot.
#[derive(Clone)]
pub struct OwnedBatch {
    blocks: Vec<Block>,
    message_len: usize,
}

impl OwnedBatch {
    /// `count` messages of `message_len` bytes, every byte zero. The zeros
    /// are written now, so all of an `OwnedBatch`'s memory is resident from
    /// its making, not as its pages are first touched: make one and refill it.
    #[inline]
    pub fn new(message_len: usize, count: usize) -> Self {
        let slot = message_len.checked_next_multiple_of(BLOCK_LEN);
        let blocks = slot.and_then(|_| blocks_per(message_len).checked_mul(count)).expect("batch capacity overflow");
        OwnedBatch { blocks: std::vec![Block::ZERO; blocks], message_len }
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
    /// its blocks, with every byte past a nonempty message's end zero.
    #[inline]
    pub fn blocks(&self) -> &[Block] {
        &self.blocks
    }

    /// Consume the batch and return its underlying `Vec<Block>`.
    #[inline]
    pub fn into_blocks(self) -> Vec<Block> {
        self.blocks
    }

    /// Message `i`'s bytes, for writing: `message_len` of them, no more.
    #[inline]
    pub fn message_mut(&mut self, i: usize) -> &mut [u8] {
        let per = blocks_per(self.message_len);
        let end = i.checked_add(1).and_then(|next| next.checked_mul(per));
        assert!(end.is_some_and(|end| end <= self.blocks.len()), "message {i} of a batch of {}", self.len());
        let len = self.message_len;
        &mut Block::bytes_mut(&mut self.blocks[i * per..][..per])[..len]
    }

    /// Message `i` becomes `message`, `message_len` bytes.
    #[inline]
    pub fn set(&mut self, i: usize, message: &[u8]) {
        self.message_mut(i).copy_from_slice(message);
    }

    /// Mutable slices of every message's own bytes (`message_len` bytes each).
    #[inline]
    pub fn messages_mut(&mut self) -> impl ExactSizeIterator<Item = &mut [u8]> {
        let len = self.message_len;
        let slot = blocks_per(len) * BLOCK_LEN;
        Block::bytes_mut(&mut self.blocks).chunks_exact_mut(slot).map(move |s| &mut s[..len])
    }

    /// Every byte for writing, where no message has bytes past its end to
    /// keep zero: `message_len` a multiple of 64 and not 0.
    pub fn blocks_mut(&mut self) -> &mut [Block] {
        assert!(self.message_len % BLOCK_LEN == 0 && self.message_len > 0, "a batch whose messages leave no bytes past their ends ({} B)", self.message_len);
        &mut self.blocks
    }

    /// Its 64-byte messages as 32-byte digests, two a message: a Merkle
    /// layer's digests written straight into the next layer, whose
    /// messages are pairs of children.
    pub fn digests_mut(&mut self) -> &mut [[u8; 32]] {
        assert!(self.message_len == 2 * 32, "digests_mut takes a batch of 64-byte messages, two digests each, not {} B", self.message_len);
        // Sound: a [u8; 32] is 32 bytes with alignment 1; two fill a Block.
        unsafe { core::slice::from_raw_parts_mut(self.blocks.as_mut_ptr().cast(), self.blocks.len() * 2) }
    }
}

// Sound: `OwnedBatch` allocates zeroed whole-block slots and only permits writes within `..message_len`
// (or whole-block writes when `message_len` is a nonzero multiple of 64).
#[doc(hidden)]
unsafe impl PreparedSealed for OwnedBatch {}
impl Prepared for OwnedBatch {
    #[inline]
    fn bytes(&self) -> &[u8] {
        Block::bytes(&self.blocks)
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

/// A line of the cache, the unit [`Packed`] storage is allocated in: 128
/// bytes on a 128-byte boundary (Apple silicon's line; two of x86-64's,
/// which its prefetchers fetch as a pair).
#[repr(C, align(128))]
#[derive(Clone, Copy)]
struct Line([u8; 128]);

/// `count` messages of `N` bytes each, packed end to end with nothing
/// between them, on a 128-byte boundary: a compact layout for many
/// short messages of one length (a Merkle layer's leaves or digests)
/// without per-message block padding in caller memory (`N` is 16, 32,
/// or 64; backing storage is `N` bytes per message rounded up once to a
/// 128-byte line). It reads and writes as a `[[u8; N]]`
/// (`leaves[i] = digest`), and the batch calls take it as they take a
/// [`Batch`]. For `Packed<32>` with an even count, the digests can also
/// be borrowed directly as 64-byte parent pairs via [`Packed::as_blocks`]
/// (carry or pad an odd last digest according to your tree).
///
/// # Trait implementations
///
/// - `Deref` borrows exactly the message arrays in order, excluding the
///   allocation's trailing padding.
/// - `DerefMut` lets the caller replace message bytes without changing the
///   count or accessing trailing padding.
/// - `Prepared` lends the contiguous 16-, 32-, or 64-byte messages
///   directly to batch calls.
pub struct Packed<const N: usize> {
    lines: Vec<Line>,
    count: usize,
}

impl<const N: usize> Packed<N> {
    const FITS: () = assert!(N == 16 || N == 32 || N == 64, "Packed holds messages of 16, 32, or 64 bytes");

    /// `count` messages of zeros, resident from the making.
    ///
    /// Invalid widths (including retired `8`/`24`/`40`/`48`) fail at compile time:
    /// ```compile_fail,E0080
    /// use blake3_servil::throughput::Packed;
    /// let _ = Packed::<17>::new(1);
    /// ```
    /// ```compile_fail,E0080
    /// use blake3_servil::throughput::Packed;
    /// let _ = Packed::<8>::new(1);
    /// ```
    /// ```compile_fail,E0080
    /// use blake3_servil::throughput::Packed;
    /// let _ = Packed::<24>::new(1);
    /// ```
    /// ```compile_fail,E0080
    /// use blake3_servil::throughput::Packed;
    /// let _ = Packed::<40>::new(1);
    /// ```
    /// ```compile_fail,E0080
    /// use blake3_servil::throughput::Packed;
    /// let _ = Packed::<48>::new(1);
    /// ```
    pub fn new(count: usize) -> Self {
        let () = Self::FITS;
        let bytes = count.checked_mul(N).expect("Packed byte length overflow");
        let lines = bytes.div_ceil(128);
        Packed { lines: vec![Line([0; 128]); lines], count }
    }

    /// Its bytes: the messages end to end.
    #[inline]
    pub(crate) fn bytes(&self) -> &[u8] {
        self[..].as_flattened()
    }
}

impl Packed<32> {
    /// Its digests two by two as 64-byte blocks: a Merkle layer's parents,
    /// each the pair of its children's digests, borrowed as a
    /// [`Batch`] with [`Batch::from_blocks`]`(.., 64)`. Requires an even
    /// count (a layer of an odd count pads or carries its last digest).
    pub fn as_blocks(&self) -> &[Block] {
        assert!(self.count % 2 == 0, "pairs of digests: an even count, not {}", self.count);
        Block::from_bytes(self.bytes()).expect("128-byte aligned even count of 32-byte digests")
    }
}

impl<const N: usize> core::ops::Deref for Packed<N> {
    type Target = [[u8; N]];
    #[inline]
    fn deref(&self) -> &[[u8; N]] {
        // Sound: `lines` holds at least `count * N` initialized bytes, and
        // `[u8; N]` has alignment 1; using `self.count` directly keeps
        // `Packed::len()` a single load without multiplying/dividing by N (#565).
        unsafe { core::slice::from_raw_parts(self.lines.as_ptr().cast(), self.count) }
    }
}

impl<const N: usize> core::ops::DerefMut for Packed<N> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [[u8; N]] {
        // Sound: as in `deref`, with exclusive access to `self.lines`.
        unsafe { core::slice::from_raw_parts_mut(self.lines.as_mut_ptr().cast(), self.count) }
    }
}

// Sound: `Packed<N>` can only be constructed via `Packed::new`, which enforces
// `const FITS: () = assert!(N == 16 || N == 32 || N == 64)` at
// compile time, and stores `count` contiguous `N`-byte messages with
// `message_len == slot == N`.
#[doc(hidden)]
unsafe impl<const N: usize> PreparedSealed for Packed<N> {}
impl<const N: usize> Prepared for Packed<N> {
    #[inline]
    fn bytes(&self) -> &[u8] {
        Packed::bytes(self)
    }
    #[inline]
    fn message_len(&self) -> usize {
        N
    }
    #[inline]
    fn slot(&self) -> usize {
        N
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::Mode;
    use crate::throughput::hash_many;

    #[test]
    fn message_mut_refuses_an_index_whose_blocks_wrap() {
        for (message_len, i) in [(100, 1usize << 63), (100, (1 << 63) + 1), (1000, 1 << 60), (64, usize::MAX)] {
            let mut batch = OwnedBatch::new(message_len, 4);
            let call = std::panic::catch_unwind(core::panic::AssertUnwindSafe(|| batch.message_mut(i).len()));
            let said = *call.expect_err("an index out of range was accepted").downcast::<String>().unwrap();
            assert_eq!(said, format!("message {i} of a batch of 4"));
        }
    }

    #[test]
    #[should_panic(expected = "batch capacity overflow")]
    fn a_batch_of_no_messages_needs_a_message_length_that_fits() {
        let _ = OwnedBatch::new(usize::MAX, 0);
    }

    #[test]
    fn batch_capacity_rejects_wrapping_block_counts() {
        for message_len in [128, 256] {
            let count = usize::MAX / blocks_per(message_len) + 1;
            assert!(
                std::panic::catch_unwind(|| OwnedBatch::new(message_len, count)).is_err(),
                "Batch rejects {count} messages of {message_len} bytes before constructing a value"
            );
        }
    }

    #[test]
    fn test_a_batch_keeps_the_bytes_past_its_messages_zero() {
        crate::initialize();
        for len in [0, 1, 63, 64, 65, 100, 1000, 1024, 1025] {
            let mut batch = OwnedBatch::new(len, 5);
            for round in 1..=2u8 {
                for i in 0..batch.len() {
                    batch.message_mut(i).fill(round * 16 + i as u8);
                }
                let per = len.div_ceil(BLOCK_LEN).max(1) * BLOCK_LEN;
                for (i, slot) in Block::bytes(batch.blocks()).chunks(per).enumerate() {
                    assert!(slot[len..].iter().all(|&b| b == 0), "{len} B, message {i}: its padding");
                }
                let mut out = [[0u8; 32]; 5];
                hash_many(Mode::Plain, &batch, &mut out);
                for (i, d) in out.iter().enumerate() {
                    assert_eq!(*d, *crate::convenience::hash(&vec![round * 16 + i as u8; len]).as_bytes(), "{len} B, message {i}, round {round}");
                }
            }
        }
    }

    #[test]
    fn test_messages_mut_refills_all_sizes_and_preserves_padding() {
        crate::initialize();
        for len in [0usize, 1, 32, 63, 64, 100] {
            let mut batch = OwnedBatch::new(len, 5);
            let iter = batch.messages_mut();
            assert_eq!(iter.len(), 5);
            for (i, msg) in iter.enumerate() {
                assert_eq!(msg.len(), len);
                msg.fill(0x30 + i as u8);
            }
            let per = blocks_per(len) * BLOCK_LEN;
            for slot in Block::bytes(batch.blocks()).chunks_exact(per) {
                assert!(slot[len..].iter().all(|&b| b == 0), "{len} B padding must remain zero");
            }
            let mut out = [[0u8; 32]; 5];
            hash_many(Mode::Plain, &batch, &mut out);
            for (i, d) in out.iter().enumerate() {
                assert_eq!(*d, *blake3::hash(&vec![0x30 + i as u8; len]).as_bytes());
            }
        }
    }

    #[test]
    #[should_panic(expected = "digests_mut takes a batch of 64-byte messages")]
    fn test_digests_mut_takes_64_byte_messages() {
        OwnedBatch::new(128, 2).digests_mut();
    }

    #[test]
    #[should_panic(expected = "leave no bytes past their ends")]
    fn test_blocks_mut_refuses_messages_with_padding() {
        OwnedBatch::new(100, 2).blocks_mut();
    }

    #[test]
    fn test_a_merkle_layer_lands_in_the_next_layers_blocks() {
        crate::initialize();
        let key = [5u8; 32];
        let mut leaves = OwnedBatch::new(256, 4);
        (0..4).for_each(|i| leaves.set(i, &[i as u8; 256]));
        let mut parents = OwnedBatch::new(64, 2);
        hash_many(Mode::Keyed(&key), &leaves, parents.digests_mut());
        let mut root = [[0u8; 32]; 2];
        hash_many(Mode::Keyed(&key), &parents, &mut root);
        let leaf = |i: u8| *crate::convenience::hash_with(Mode::Keyed(&key), &[i; 256]).as_bytes();
        let parent = |a: [u8; 32], b: [u8; 32]| *crate::convenience::hash_with(Mode::Keyed(&key), &[a, b].concat()).as_bytes();
        assert_eq!(root[0], parent(leaf(0), leaf(1)));
        assert_eq!(root[1], parent(leaf(2), leaf(3)));
    }

    #[test]
    fn packed_capacity_rejects_wrapping_message_counts() {
        fn check<const N: usize>() {
            for count in [usize::MAX / N + 1, usize::MAX / N + 2] {
                assert!(std::panic::catch_unwind(|| Packed::<N>::new(count)).is_err(), "Packed<{N}> rejects {count} messages");
            }
        }
        check::<16>();
        check::<32>();
        check::<64>();
    }

    #[test]
    fn packed_64_matches_hash_many() {
        crate::initialize();
        let key = [0x5au8; 32];
        for mode in [Mode::Plain, Mode::Keyed(&key), Mode::DeriveKey("blake3-servil packed64 test")] {
            for count in [0usize, 1, 2, 3, 8, 9, 11, 16, 17, 32, 43, 64, 104] {
                let mut packed = Packed::<64>::new(count);
                for (i, slot) in packed.iter_mut().enumerate() {
                    for (j, b) in slot.iter_mut().enumerate() {
                        *b = ((i.wrapping_mul(41).wrapping_add(j.wrapping_mul(17))) ^ 0x3c) as u8;
                    }
                }
                let mut out32 = vec![[0u8; 32]; count];
                hash_many(mode, &packed, &mut out32);
                for (i, slot) in packed.iter().enumerate() {
                    let want = *crate::convenience::hash_with(mode, slot).as_bytes();
                    assert_eq!(out32[i], want, "Packed<64> full32 count={count} i={i}");
                }
            }
        }
    }

    #[test]
    fn packed_storage_is_aligned_and_chains_into_a_tree() {
        crate::initialize();
        let mut leaves = Packed::<32>::new(1000);
        for (i, leaf) in leaves.iter_mut().enumerate() {
            for (j, b) in leaf.iter_mut().enumerate() {
                *b = (i as u8).wrapping_mul(31).wrapping_add(j as u8).wrapping_add(7);
            }
        }
        assert_eq!(leaves.as_ptr() as usize % 128, 0);
        assert_eq!(leaves.len(), 1000);
        let mut digests = Packed::<32>::new(1000);
        hash_many(Mode::Plain, &leaves, &mut digests);
        let parents = Batch::from_blocks(digests.as_blocks(), 64);
        let mut next = Packed::<32>::new(500);
        hash_many(Mode::Plain, &parents, &mut next);
        for i in 0..500 {
            let mut pair = [0u8; 64];
            pair[..32].copy_from_slice(crate::convenience::hash(&leaves[2 * i]).as_bytes());
            pair[32..].copy_from_slice(crate::convenience::hash(&leaves[2 * i + 1]).as_bytes());
            assert_eq!(next[i], *crate::convenience::hash(&pair).as_bytes(), "parent {i}");
        }
    }

    #[test]
    fn owned_batch_maintains_padding_and_implements_core_prepared() {
        crate::initialize();
        let mut batch = OwnedBatch::new(100, 6);
        assert_eq!((batch.message_len(), batch.len(), batch.is_empty()), (100, 6, false));
        for (i, msg) in batch.messages_mut().enumerate() {
            assert_eq!(msg.len(), 100);
            msg.fill(0x40 + i as u8);
        }
        batch.set(2, &[0x99u8; 100]);
        let mut out_core = [[0u8; 32]; 6];
        // Passing `&OwnedBatch` straight into `blake3_servil_core::throughput::hash_many`
        // proves `blake3-servil` and `blake3-servil-core` share one unified `Prepared` trait.
        blake3_servil_core::throughput::hash_many(Mode::Plain, &batch, &mut out_core);
        let mut out_parts = [[0u8; 32]; 6];
        hash_many(Mode::Plain, &batch.part(0..2), &mut out_parts[..2]);
        hash_many(Mode::Plain, &batch.part(2..6), &mut out_parts[2..]);
        assert_eq!(out_core, out_parts);
        assert_eq!(out_core[2], *crate::convenience::hash(&[0x99u8; 100]).as_bytes());
        assert_eq!(out_core[5], *crate::convenience::hash(&[0x45u8; 100]).as_bytes());

        // Merkle parent layer via `digests_mut` + `blocks_mut` + `into_blocks`.
        let mut parents = OwnedBatch::new(64, 3);
        hash_many(Mode::Plain, &batch, parents.digests_mut());
        assert_eq!(parents.blocks_mut().len(), 3);
        let raw_blocks = parents.into_blocks();
        assert_eq!(raw_blocks.len(), 3);

        // Overflow, bounds, and wrong-length checks.
        assert!(std::panic::catch_unwind(|| OwnedBatch::new(usize::MAX, 0)).is_err());
        assert!(std::panic::catch_unwind(|| OwnedBatch::new(64, usize::MAX)).is_err());
        assert!(
            std::panic::catch_unwind(|| {
                let _ = OwnedBatch::new(100, 2).blocks_mut();
            })
            .is_err()
        );
        assert!(
            std::panic::catch_unwind(|| {
                let _ = OwnedBatch::new(128, 2).digests_mut();
            })
            .is_err()
        );
        assert!(
            std::panic::catch_unwind(|| {
                let _ = OwnedBatch::new(100, 2).message_mut(2);
            })
            .is_err()
        );
        assert!(std::panic::catch_unwind(|| OwnedBatch::new(100, 2).set(0, &[1u8; 99])).is_err());

        // Edge cases: empty batch, zero-length messages, Clone independence, trunc16, TreeHasher.
        let empty = OwnedBatch::new(64, 0);
        assert_eq!((empty.len(), empty.is_empty()), (0, true));
        let mut zero_len = OwnedBatch::new(0, 3);
        assert_eq!((zero_len.message_len(), zero_len.len(), zero_len.is_empty()), (0, 3, false));
        zero_len.set(1, &[]);
        let mut zero_out = [[0u8; 32]; 3];
        hash_many(Mode::Plain, &zero_len, &mut zero_out);
        assert_eq!(zero_out, [*crate::convenience::hash(b"").as_bytes(); 3]);

        let mut cloned = batch.clone();
        cloned.set(0, &[0xABu8; 100]);
        let (mut orig_out, mut clone_out) = ([[0u8; 32]; 6], [[0u8; 32]; 6]);
        hash_many(Mode::Plain, &batch, &mut orig_out);
        crate::throughput::TreeHasher::new(Mode::Plain).hash_many(&cloned, &mut clone_out);
        assert_ne!(orig_out[0], clone_out[0]);
        assert_eq!(orig_out[2], *crate::convenience::hash(&[0x99u8; 100]).as_bytes());
        assert_eq!(clone_out[0], *crate::convenience::hash(&[0xABu8; 100]).as_bytes());
        let mut tree_out = [[0u8; 32]; 6];
        crate::throughput::TreeHasher::new(Mode::Plain).hash_many(&batch, &mut tree_out);
        assert_eq!(tree_out, out_core);

        // Generic `Packed<N>` callers (e.g. `fn<const N: usize>(leaves: &Packed<N>)`) satisfy `Prepared`.
        fn hash_generic_packed<const N: usize>(leaves: &Packed<N>, out: &mut [[u8; 32]]) {
            hash_many(Mode::Plain, leaves, out);
        }
        let mut p16 = Packed::<16>::new(4);
        p16[2].fill(0x55);
        let mut p16_out = [[0u8; 32]; 4];
        hash_generic_packed(&p16, &mut p16_out);
        assert_eq!(p16_out[2], *crate::convenience::hash(&[0x55u8; 16]).as_bytes());
    }
}
