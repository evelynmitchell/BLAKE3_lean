//! The single-thread tree walk, in safe Rust over its kernels.

use crate::platform::{MAX_SIMD_DEGREE, Platform};
use crate::{CHUNK_LEN, CVWords, OUT_LEN};

/// A chaining value.
pub(crate) type Cv = [u8; OUT_LEN];

/// The most values a walk returns: the largest degree, at least 2.
const MAX: usize = MAX_SIMD_DEGREE;

/// The kernels the walk calls.
pub trait Kernels {
    /// The chunks hashed per call: a power of two, 2 to MAX.
    fn degree(&self) -> usize;
    /// The chaining values of the chunks of `input` (1 to degree() chunks:
    /// whole ones, then perhaps a shorter last one), the first numbered
    /// `counter`, into `out[..n]`; returns n, the number of chunks.
    fn chunks(&self, input: &[u8], counter: u64, out: &mut [Cv]) -> usize;
    /// The parents of the pairs of `children` (2 to 2 MAX of them) into
    /// `out`, an odd last child copied after them; returns their count.
    fn parents(&self, children: &[Cv], out: &mut [Cv]) -> usize;
    /// What `wide` returns for `input`, computed another way where the
    /// kernels have one (None: they have none for it). `ahead` bytes of the
    /// caller's input follow `input`.
    ///
    /// Called only when `input.len() > self.degree() * CHUNK_LEN`. When it
    /// returns `Some(n)`, `n` must be in `1..=self.degree()`, and for a whole
    /// power-of-two subtree (`input.len().is_power_of_two()`) `n` must equal
    /// `self.degree()` so `wide` can join the right subtree directly at
    /// `cvs[self.degree()..]`.
    fn subtree(&self, input: &[u8], ahead: usize, counter: u64, out: &mut [Cv]) -> Option<usize>;
    /// What `root_children` returns for `input`, computed another way where
    /// the kernels have one (None: they have none for it).
    fn children(&self, input: &[u8], ahead: usize, counter: u64) -> Option<[Cv; 2]>;
    /// The root output (32 bytes) of an input of at most CHUNK_LEN bytes:
    /// its only chunk, numbered 0, as the root.
    fn chunk_root(&self, input: &[u8]) -> Cv;
    /// The root output (32 bytes) of the parent of `children`, as the root.
    fn parent_root(&self, children: &[Cv; 2]) -> Cv;
}

/// The largest power of two strictly below `n` (`n >= 2`), in chunks/leaves:
/// the single source of truth shared by `tree::left_len` and `each::subtree`.
#[inline]
pub(crate) const fn left_chunks(n: usize) -> usize {
    assert!(n >= 2, "left_chunks requires at least 2 leaves");
    // Largest power of two at most `n - 1` from its top 1-bit: no doubling
    // loop that a mutant could keep from terminating.
    1usize << (usize::BITS - 1 - (n - 1).leading_zeros())
}

/// The bytes of the left subtree of an input of `len` > CHUNK_LEN bytes:
/// the largest power of two chunks below its chunk count (shared with
/// [`crate::throughput::left_len`]).
#[inline]
pub fn left_len(len: usize) -> usize {
    usize::try_from(crate::throughput::left_len(len as u64)).expect("left subtree fits in usize")
}

/// The chaining values of a cut through the subtree over `input` (at least
/// one byte), its first chunk numbered `counter`, into `out[..n]`; returns
/// n, between 1 and degree. `out` holds at least that many.
/// `ahead` bytes of the caller's input follow `input`.
pub fn wide<K: Kernels>(k: &K, input: &[u8], ahead: usize, counter: u64, out: &mut [Cv]) -> usize {
    let degree = k.degree();
    if input.len() <= degree * CHUNK_LEN {
        return k.chunks(input, counter, out);
    }
    if let Some(n) = k.subtree(input, ahead, counter, out) {
        assert!((1..=degree).contains(&n), "a subtree cut returns 1 to degree values");
        if input.len().is_power_of_two() {
            assert_eq!(n, degree, "a whole subtree cut fills degree values");
        }
        return n;
    }
    let l = left_len(input.len());
    let (a, b) = input.split_at(l);
    // More than degree chunks, so the whole power-of-two left half has at
    // least degree chunks and its canonical cut fills all `degree` slots.
    let mut cvs = [[0u8; OUT_LEN]; 2 * MAX];
    let (lo, hi) = cvs.split_at_mut(degree);
    let ln = wide(k, a, b.len() + ahead, counter, lo);
    assert_eq!(ln, degree, "a whole left subtree cut fills degree values");
    let rn = wide(k, b, ahead, counter + (l / CHUNK_LEN) as u64, hi);
    k.parents(&cvs[..ln + rn], out)
}

/// The chaining values of the root's two children, for `input` of more
/// than one chunk, its first chunk numbered `counter`: the walk's values,
/// condensed a layer of parents at a time. `cvs` holds at least
/// degree values and `next` half that. `ahead` bytes of the
/// caller's input follow `input`.
pub fn children<K: Kernels>(k: &K, input: &[u8], ahead: usize, counter: u64, cvs: &mut [Cv], next: &mut [Cv]) -> [Cv; 2] {
    let mut n = wide(k, input, ahead, counter, cvs);
    while n > 2 {
        n = k.parents(&cvs[..n], next);
        cvs[..n].copy_from_slice(&next[..n]);
    }
    [cvs[0], cvs[1]]
}

/// Inputs of at most this many chunks condense in arrays of this size.
pub const SMALL: usize = 16;

/// Inputs of at most four chunks (4 KiB) condense in minimal stack arrays
/// without zero-initializing 768 bytes of scratch space.
const TINY: usize = 4;

#[inline(always)]
fn root_children_with<const N: usize, const HALF: usize, K: Kernels>(k: &K, input: &[u8], ahead: usize, counter: u64) -> [Cv; 2] {
    let mut cvs = [[0u8; OUT_LEN]; N];
    let mut next = [[0u8; OUT_LEN]; HALF];
    children(k, input, ahead, counter, &mut cvs, &mut next)
}

/// The chaining values of the root's two children, for `input` of more
/// than one chunk, its first chunk numbered `counter`; `ahead` bytes of the
/// caller's input follow it. Out of line: its arrays (6 KiB at a degree of
/// 128) stay out of its callers' frames, and short trees use smaller arrays.
#[inline(never)]
pub fn root_children<K: Kernels>(k: &K, input: &[u8], ahead: usize, counter: u64) -> [Cv; 2] {
    if let Some(c) = k.children(input, ahead, counter) {
        return c;
    }
    if input.len() <= TINY * CHUNK_LEN {
        root_children_with::<TINY, { TINY / 2 }, _>(k, input, ahead, counter)
    } else if input.len() <= SMALL * CHUNK_LEN {
        root_children_with::<SMALL, { SMALL / 2 }, _>(k, input, ahead, counter)
    } else {
        root_children_with::<MAX, { MAX / 2 }, _>(k, input, ahead, counter)
    }
}

/// The hash (the 32-byte root output) of `input`.
#[inline(always)]
pub fn hash<K: Kernels>(k: &K, input: &[u8]) -> Cv {
    if input.len() <= CHUNK_LEN {
        return k.chunk_root(input);
    }
    hash_tree(k, input)
}

/// A tree of two chunks or more, out of line: its frame (the children's
/// chaining values, 64-byte aligned, and the registers it saves) would
/// otherwise be set up on every call, a chunk or less included, whose one
/// kernel call needs none of it.
#[inline(never)]
fn hash_tree<K: Kernels>(k: &K, input: &[u8]) -> Cv {
    k.parent_root(&root_children(k, input, 0, 0))
}

/// The library's kernels for one key and flags on one platform.
pub(crate) struct PlatformKernels<'a> {
    pub key: &'a CVWords,
    pub flags: u8,
    pub platform: Platform,
}

impl Kernels for PlatformKernels<'_> {
    #[inline(always)]
    fn degree(&self) -> usize {
        self.platform.simd_degree()
    }

    #[inline(always)]
    fn chunks(&self, input: &[u8], counter: u64, out: &mut [Cv]) -> usize {
        crate::compress_chunks_parallel(input, self.key, counter, self.flags, self.platform, out.as_flattened_mut())
    }

    #[inline(always)]
    fn parents(&self, children: &[Cv], out: &mut [Cv]) -> usize {
        crate::compress_parents_parallel(children.as_flattened(), self.key, self.flags, self.platform, out.as_flattened_mut())
    }

    #[inline(always)]
    #[allow(unused_variables)]
    fn subtree(&self, input: &[u8], ahead: usize, counter: u64, out: &mut [Cv]) -> Option<usize> {
        // Whole subtrees of 256 KiB to 1 MiB (> DEGREE chunks) on SME2:
        // the flat walk keeps DEGREE chaining values (see
        // sme2::compress_subtree_flat).
        #[cfg(target_arch = "aarch64")]
        if matches!(self.platform, Platform::SME2) && crate::sme2::flat_subtree_takes(input.len()) {
            // Sound: startup verified FEAT_SME2 (assembly checks SVL at entry and falls back to NEON if != 512 bits),
            // and `out` holds `simd_degree()` values (`sme2::DEGREE`).
            return Some(unsafe { crate::sme2::compress_subtree_flat(input, ahead, self.key, counter, self.flags, out.as_flattened_mut()) });
        }
        None
    }

    #[inline(always)]
    #[allow(unused_variables)]
    fn children(&self, input: &[u8], ahead: usize, counter: u64) -> Option<[Cv; 2]> {
        // Whole subtrees of 32 KiB to 1 MiB on SME2: the flat walk down to
        // the two children, SME2 alone (see sme2::compress_subtree_flat_to_parent).
        #[cfg(target_arch = "aarch64")]
        if matches!(self.platform, Platform::SME2) && crate::sme2::flat_takes(input.len()) {
            // Sound: startup verified FEAT_SME2; SME2 assembly checks the calling thread's SVL at entry and falls back to NEON if != 512 bits.
            let block = unsafe { crate::sme2::compress_subtree_flat_to_parent(input, ahead, self.key, counter, self.flags) };
            return Some([block[..OUT_LEN].try_into().unwrap(), block[OUT_LEN..].try_into().unwrap()]);
        }
        None
    }

    #[inline(always)]
    fn chunk_root(&self, input: &[u8]) -> Cv {
        // The scalar kernel on non-x86-64 targets (crate::hash_one_chunk_root).
        #[cfg(not(target_arch = "x86_64"))]
        return crate::hash_one_chunk_root(input, self.key, self.flags).0;
        // One kernel call that keeps off the stack (src/ffi_chunk_root.rs):
        // a caller's just-written message has none of our loads to hold back.
        #[cfg(target_arch = "x86_64")]
        crate::chunk_root::chunk_root(self.platform, input, self.key, self.flags)
    }

    #[inline(always)]
    fn parent_root(&self, children: &[Cv; 2]) -> Cv {
        // `children` is already 64 contiguous bytes (`2 * OUT_LEN == BLOCK_LEN`);
        // compress directly without copying into a temporary `Output` block.
        let mut cv = *self.key;
        let block: &[u8; crate::BLOCK_LEN] = children.as_flattened().try_into().expect("2 * OUT_LEN == BLOCK_LEN");
        self.platform.compress_in_place(&mut cv, block, u8::try_from(crate::BLOCK_LEN).unwrap(), 0, self.flags | crate::PARENT | crate::ROOT);
        crate::hasher::le_bytes(&cv)
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use core::cell::RefCell;
    use std::vec::Vec;

    /// Kernels that hash nothing and record the room each call is handed:
    /// root_children's arrays reach chunks and parents as their `out`.
    struct Rooms {
        chunks: RefCell<Vec<usize>>,
        parents: RefCell<Vec<usize>>,
    }

    impl Kernels for Rooms {
        fn degree(&self) -> usize {
            SMALL
        }
        fn chunks(&self, input: &[u8], _: u64, out: &mut [Cv]) -> usize {
            self.chunks.borrow_mut().push(out.len());
            input.len().div_ceil(CHUNK_LEN)
        }
        fn parents(&self, children: &[Cv], out: &mut [Cv]) -> usize {
            self.parents.borrow_mut().push(out.len());
            children.len().div_ceil(2)
        }
        fn subtree(&self, _: &[u8], _: usize, _: u64, _: &mut [Cv]) -> Option<usize> {
            None
        }
        fn children(&self, _: &[u8], _: usize, _: u64) -> Option<[Cv; 2]> {
            None
        }
        fn chunk_root(&self, _: &[u8]) -> Cv {
            [0; OUT_LEN]
        }
        fn parent_root(&self, _: &[Cv; 2]) -> Cv {
            [0; OUT_LEN]
        }
    }

    /// The rooms root_children hands its walk, exactly: an input of SMALL
    /// chunks or fewer gets arrays of SMALL values and SMALL / 2, a longer
    /// one MAX and MAX / 2, the smallest that hold every value. Larger
    /// arrays give the same digests (only the frame and its zeroing grow),
    /// so only the count tells (BLAKE3 #219). Where MAX is SMALL (NEON
    /// alone), the two kinds of input get the same arrays.
    #[test]
    fn test_root_children_arrays_are_the_smallest_that_hold_the_walk() {
        let input = [0u8; (SMALL + 1) * CHUNK_LEN];
        for (chunks, rooms, parents) in [
            (2, std::vec![TINY], std::vec![]),
            (TINY, std::vec![TINY], std::vec![TINY / 2]),
            (TINY + 1, std::vec![SMALL], std::vec![SMALL / 2; 2]),
            (SMALL, std::vec![SMALL], std::vec![SMALL / 2; 3]),
            // Past SMALL the walk splits: SMALL chunks (the left subtree,
            // in its own room) and one more, then their parents into MAX.
            (SMALL + 1, std::vec![SMALL, 2 * MAX - SMALL], std::vec![MAX, MAX / 2, MAX / 2, MAX / 2]),
        ] {
            let k = Rooms { chunks: RefCell::new(Vec::new()), parents: RefCell::new(Vec::new()) };
            root_children(&k, &input[..chunks * CHUNK_LEN], 0, 0);
            assert_eq!((k.chunks.into_inner(), k.parents.into_inner()), (rooms, parents), "{chunks} chunks");
        }
    }

    #[test]
    #[should_panic(expected = "a whole subtree cut fills degree values")]
    fn wide_rejects_a_short_left_subtree_cut() {
        struct ShortCut;
        impl Kernels for ShortCut {
            fn degree(&self) -> usize {
                4
            }
            fn chunks(&self, input: &[u8], _: u64, _: &mut [Cv]) -> usize {
                input.len().div_ceil(CHUNK_LEN)
            }
            fn parents(&self, children: &[Cv], _: &mut [Cv]) -> usize {
                children.len().div_ceil(2)
            }
            fn subtree(&self, input: &[u8], _: usize, _: u64, _: &mut [Cv]) -> Option<usize> {
                input.len().is_power_of_two().then_some(2)
            }
            fn children(&self, _: &[u8], _: usize, _: u64) -> Option<[Cv; 2]> {
                None
            }
            fn chunk_root(&self, _: &[u8]) -> Cv {
                [0; OUT_LEN]
            }
            fn parent_root(&self, _: &[Cv; 2]) -> Cv {
                [0; OUT_LEN]
            }
        }
        // 8 chunks: top-level whole subtree (> degree 4) returning 2 instead of 4.
        let input = [0u8; 8 * CHUNK_LEN];
        let mut out = [[0u8; OUT_LEN]; 4];
        wide(&ShortCut, &input, 0, 0, &mut out);
    }

    #[test]
    #[should_panic(expected = "a whole left subtree cut fills degree values")]
    fn wide_rejects_a_short_left_join_from_chunks() {
        struct ShortChunks;
        impl Kernels for ShortChunks {
            fn degree(&self) -> usize {
                4
            }
            fn chunks(&self, _: &[u8], _: u64, _: &mut [Cv]) -> usize {
                2
            }
            fn parents(&self, children: &[Cv], _: &mut [Cv]) -> usize {
                children.len().div_ceil(2)
            }
            fn subtree(&self, _: &[u8], _: usize, _: u64, _: &mut [Cv]) -> Option<usize> {
                None
            }
            fn children(&self, _: &[u8], _: usize, _: u64) -> Option<[Cv; 2]> {
                None
            }
            fn chunk_root(&self, _: &[u8]) -> Cv {
                [0; OUT_LEN]
            }
            fn parent_root(&self, _: &[Cv; 2]) -> Cv {
                [0; OUT_LEN]
            }
        }
        // 5 chunks: left half is 4 chunks (base case), returning 2 instead of 4.
        let input = [0u8; 5 * CHUNK_LEN];
        let mut out = [[0u8; OUT_LEN]; 4];
        wide(&ShortChunks, &input, 0, 0, &mut out);
    }

    #[test]
    fn platform_kernels_subtree_declines_inputs_at_or_below_degree() {
        crate::initialize();
        let platform = Platform::detect();
        let k = PlatformKernels { key: crate::IV, flags: 0, platform };
        let mut out = [[0u8; OUT_LEN]; MAX];
        let input = std::vec![0x5au8; 256 * CHUNK_LEN];
        for chunks in [32usize, 64, 128] {
            assert_eq!(k.subtree(&input[..chunks * CHUNK_LEN], 0, 0, &mut out[..k.degree()]), None, "{chunks} chunks");
        }
        let got = k.subtree(&input, 0, 0, &mut out[..k.degree()]);
        #[cfg(target_arch = "aarch64")]
        let expect_some = matches!(platform, Platform::SME2);
        #[cfg(not(target_arch = "aarch64"))]
        let expect_some = false;
        if expect_some {
            let n = got.expect("256-chunk subtree must use SME2 flat shortcut");
            assert_eq!(n, k.degree());
            let mut cvs = out;
            let mut next = [[0u8; OUT_LEN]; MAX / 2];
            let mut cur = n;
            while cur > 2 {
                cur = k.parents(&cvs[..cur], &mut next);
                cvs[..cur].copy_from_slice(&next[..cur]);
            }
            assert_eq!(k.parent_root(&[cvs[0], cvs[1]]), *blake3::hash(&input).as_bytes());
        } else {
            assert_eq!(got, None);
        }
    }
}
