//! Test-only dispatch and work-count instrumentation (no-ops in shipped builds).

/// A kind of kernel or path a call ran, for the tests that check which
/// path a call took. Each build notes the kinds it has.
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub(crate) enum Ran {
    /// The call wanted SME2 and another thread held the turn.
    TurnTaken = 2,
    /// A batch of one-block messages ran on the kernels' table a run at a
    /// time (many::hash_many_on's first path).
    BlockRun = 16,
    /// A batch's messages of 2 to 15 chunks ran across messages
    /// (`many::hash_across`). A batch with a serial tail records both `Across`
    /// and `MessageAlone`.
    Across = 32,
    /// A batch's messages ran one at a time (many::hash_long_or_single).
    MessageAlone = 64,
    /// A batch of messages of up to a chunk, two or more, ran on the
    /// kernels' table a run at a time (many::hash_many_on's short path).
    ShortRun = 128,
    /// Whole chunks, parents, or x86-64 multi-block batches were hashed on a
    /// wider kernel than their count, the spare lanes a copy of the last
    /// (rounded_lanes / round_x86_blocks).
    RoundedUp = 256,
    /// A table's one-block inputs were copied into one buffer for SME2's
    /// parent kernel (sme2::hash_many): a copy of the input that blocks
    /// handed over as the one buffer they lie in do not take
    /// (sme2::hash_block_run).
    Gathered = 512,
}

#[cfg(test)]
std::thread_local! {
    /// The kinds this thread's calls ran since the test last cleared it.
    pub(crate) static RAN: core::cell::Cell<u32> = const { core::cell::Cell::new(0) };
    /// The lanes the rounded-up hash_many calls ran at since the test last
    /// cleared it, as a mask of widths (4 | 8 = 12: both).
    pub(crate) static ROUNDED_WIDTH: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
    /// `(blocks, inputs.len())` recorded at `Platform::hash_many` and
    /// `pair::hash_many_blocks`, for verifying logical dispatch arrangements.
    pub(crate) static KERNEL_HASH_MANY_CALLS: core::cell::RefCell<std::vec::Vec<(usize, usize)>> = const { core::cell::RefCell::new(std::vec::Vec::new()) };
}

#[cfg(test)]
#[inline(always)]
pub(crate) fn record_hash_many_call(blocks: usize, count: usize) {
    let _ = KERNEL_HASH_MANY_CALLS.try_with(|v| v.borrow_mut().push((blocks, count)));
}

/// Note that `kind` happened: in the tests' record, and nothing in any
/// other build (some of which have no kernel to note).
#[inline(always)]
#[allow(dead_code)]
pub(crate) fn ran(kind: Ran) {
    #[cfg(test)]
    let _ = RAN.try_with(|r| r.set(r.get() | kind as u32));
    let _ = kind;
}

/// The work the tests count, for a mutant that only costs work (BLAKE3
/// #219): an exact count on the calling thread, the same on every machine,
/// where the digests are the same either way.
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub(crate) enum Counted {
    /// A round of hash_each_on's shared lanes: one hash_many call over the
    /// k-th chunk of every message that has one.
    EachRound = 0,
    /// One root output block computed alone (Output::root_output_block):
    /// OutputReader::fill's tails, where its whole blocks go to xof_many.
    RootBlock = 1,
    /// One group of short collection items hashed together by blocks.
    ByBlocksCall = 2,
    /// One x86-64 AVX-512/AVX2 finalize_each output dispatch turn (four or
    /// more eligible counter-zero hashers).
    OutputGroupTurn = 3,
    /// One pass of update_each's held groups hashed together.
    HeldPass = 4,
    /// One update of a block or less staged as a padded block
    /// (Hasher::update's path for an empty stage).
    PaddedFirstBlock = 5,
    /// One copy of bytes into a Hasher's stage (Hasher::stage): what an
    /// update's whole groups skip.
    Staged = 6,
    /// One whole subtree cut into a row for the Hasher's stack.
    Row = 7,
    /// One `finalize` that hashed the staged bytes apart and read the
    /// stack, the core not copied.
    TailApart = 8,
    /// One whole subtree a Hasher's update hashed on SME2's flat walk, to
    /// its one chaining value (the Hasher's hook `subtree_cv`).
    Flat = 9,
    /// One multi-lane SIMD `Platform::hash_many` dispatch call (#497).
    HashManyCall = 10,
    /// One single-block compression dispatch (`Platform::compress_in_place`, #219).
    CompressInPlace = 11,
    /// One multi-block compression dispatch (`Platform::compress_blocks`, #219).
    CompressBlocks = 12,
}

#[cfg(test)]
std::thread_local! {
    /// This thread's counts since the test last cleared them, by Counted.
    pub(crate) static COUNTED: [core::cell::Cell<u64>; 13] = const { [const { core::cell::Cell::new(0) }; 13] };
}

/// Count one of `what`: in the tests' record, and nothing in any other
/// build.
#[inline(always)]
#[allow(dead_code)]
pub(crate) fn counted(what: Counted) {
    #[cfg(test)]
    let _ = COUNTED.try_with(|c| c[what as usize].set(c[what as usize].get() + 1));
    let _ = what;
}

#[cfg(test)]
std::thread_local! {
    /// The assembly entry points this thread's calls ran since the test
    /// last cleared it, by address.
    pub(crate) static RAN_ENTRIES: core::cell::RefCell<std::collections::BTreeSet<usize>> = const { core::cell::RefCell::new(std::collections::BTreeSet::new()) };
    /// Number of assembly entry-point invocations recorded by `ran_kernel`
    /// since the test last reset it.
    pub(crate) static RAN_KERNEL_CALLS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
    /// `(entry_address, input_count)` recorded at the final FFI invocation of
    /// multi-lane kernels, pairing the exact executed entry with its width.
    pub(crate) static RAN_KERNEL_WIDTHS: core::cell::RefCell<std::vec::Vec<(usize, usize)>> = const { core::cell::RefCell::new(std::vec::Vec::new()) };
}

/// Note that the assembly entry point at `entry` ran (in the tests'
/// record; nothing in any other build).
#[inline(always)]
#[allow(dead_code)]
pub(crate) fn ran_kernel(entry: *const ()) {
    #[cfg(test)]
    {
        let _ = RAN_ENTRIES.try_with(|r| r.borrow_mut().insert(entry as usize));
        let _ = RAN_KERNEL_CALLS.try_with(|c| c.set(c.get() + 1));
    }
    let _ = entry;
}

/// Note that the assembly entry point at `entry` ran with `width` inputs (in
/// the tests' record; nothing in any other build).
#[inline(always)]
#[allow(dead_code)]
pub(crate) fn ran_kernel_width(entry: *const (), width: usize) {
    ran_kernel(entry);
    #[cfg(test)]
    let _ = RAN_KERNEL_WIDTHS.try_with(|v| v.borrow_mut().push((entry as usize, width)));
    let _ = width;
}
