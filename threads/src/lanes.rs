//! Multithreaded hashing over every CPU, with concurrent callers served
//! across shared sources (lowest-source-first with periodic fair turns).
//!
//! This module is crate-internal. The public entry points are
//! [`crate::throughput::hash_multithreaded`],
//! [`crate::throughput::hash_many_multithreaded`],
//! [`crate::throughput::hash_each_multithreaded`], and
//! [`crate::throughput::Pipeline`], whose contracts speak of threads alone;
//! pieces and the pool are how those contracts are met, and this file is
//! where they are explained.
//!
//! # Pieces
//!
//! The input is cut at chunk boundaries into pieces, each a valid BLAKE3
//! subtree (see `tree::left_len`), from the front: each piece
//! is about a thread's share of what remains ([`next_piece_len`]), a power
//! of two chunks within [`MIN_PIECE_LEN`] and [`MAX_PIECE_LEN`]. Pieces
//! shrink toward the end, so a thread that is slow (an efficiency core, or
//! one sharing its CPU) holds a small piece when the others run out, and
//! the finish waits on little. Each thread hashes whole subtrees directly
//! through the one-shot hashing code, producing one chaining value per
//! piece. The caller merges these values a level at a time through the
//! SIMD parent kernels and finishes with the root compression. Inputs
//! under [`MIN_SPLIT_LEN`] stay on the calling thread.
//!
//! # Sources and the pool
//!
//! All the workers' work comes from *sources* ([`sources`]): a stream's
//! tasks, and each calling thread's one-shot jobs. A source numbers its
//! items; its owner publishes them with one store, and workers claim them
//! in order by compare-and-swap, with no lock and no shared queue. A call
//! publishes its job's pieces at once and hashes pieces itself until none
//! remain, then waits for the last ones in flight. Workers, started once per
//! process ([`crate::initialize_multithreaded`]), by default one per CPU beyond the
//! first, take from every registered source, one item at a time: two callers
//! hashing at once each get about half the workers' time, and a slow
//! thread takes fewer pieces than a fast one; there is nothing to tune for
//! fairness or balance. A call arriving when callers already fill the CPUs
//! hashes its input whole on its own thread. Against one locked task list
//! and one condition variable for every worker (i7-12700K, 19 workers:
//! the producer's hand-over 434 ns), every stream cell ran level or faster
//! (messages 5-49%, batches 3-15%), context switches per run 28.5k ->
//! 10k: a pool built for this job beat the general-purpose one.
//!
//! # Kernels
//!
//! On a CPU with SME2, a call that gets the SME2 turn hashes a prefix of
//! its input itself on SME2, in whole subtrees of up to 1 MiB back to back
//! (the flat walk), sized to its speed: about 1.65 NEON threads' worth
//! ([`sme2_prefix`]). Every other piece, the caller's after its prefix
//! included, runs on the NEON hybrids, which run at full speed on every
//! core at once. Measured on an M4 Max against the pool on NEON alone
//! (probe/sme2-thread, job 187): 1-64 MiB 24-32% faster with two threads,
//! 14-21% with four, 1-6% with sixteen; the VM on it alike. Pieces on
//! SME2 handed out one at a time lost (8-128 KiB, with the caller's
//! bookkeeping between them): the SME unit's slow state follows about
//! 0.2 µs of other work between its kernels (`sme2`'s documentation).
//!
//! # Waiting
//!
//! A worker that finds nothing parks on its own thread's token (no two
//! share a lock or a futex word: nineteen workers sleeping through one
//! mutex and condition variable spent 6-15% of all samples in the kernel's
//! futex-bucket spinlock, i7-12700K). While a stream is open it first looks
//! again for [`SPIN`] (more is coming). A call wakes only as many workers
//! as it can use, waking one itself (a system call) and leaving the rest to
//! the woken: a woken worker arrives 15-45 us later on a core whose clock
//! the idle time lowered, so inputs below [`MIN_SPLIT_LEN`] stay on the
//! caller's thread. A caller waiting for its last pieces polls, then parks
//! after [`SPIN_BEFORE_SLEEP`]; its polls yield the CPU every
//! [`YIELD_EVERY`], so a runnable thread never waits a scheduler quantum
//! behind a poller (two threads spinning without yielding took a 128 KiB
//! split from 29 us to 2 ms on a two-CPU machine). Idle threads cost the
//! busy ones unless they sleep: beside eight hashing threads, eight
//! spinning on loads cost them 18% (VM and Mac), `sched_yield` in a loop
//! 36% on the VM.
//!
//! # Tried and set aside
//!
//! - Wakes: a tree of wakes (each woken worker waking half of those owed),
//!   level; every woken worker draining the owed wakes, the first piece at
//!   about 120 us into a 1 MiB call; the caller waking two, 1-4 MiB 9%
//!   slower; a woken worker prefetching its kernels' code, level (the
//!   wake's 15-70 us dwarfs the fetch).
//! - Waiting: `spin_loop` polls that never yield (a scheduler quantum
//!   lost); spinning 10 ms before sleeping (fifteen spinning vCPUs starve
//!   the callers of host time); WFE in place of spinning (it returns every
//!   1.3 us natively too).
//! - Sharing: a pool per caller (two halve each other); one worker per SME
//!   unit with fair-share admission (lost to one thread from 128 KiB under
//!   two callers); backing off a slow thread (it cannot tell another
//!   process from an unrelated thread of its own).
//! - Cutting: splitting from 32 KiB, smaller minimum pieces, equal pieces,
//!   a longest piece of 64 or 256 KiB: slower or level.
//! - SME2: permits per SME unit, pacing SME2 against NEON (both shared
//!   copies locked into a mode slower than NEON), SME-only workers
//!   (superseded by the NEON pool and the turn); the caller's own pieces on
//!   SME2 and the workers on NEON (Mac 256 KiB +8-10%, shared batches
//!   +35-46%); the first K workers on SME2, one an SME unit (the M4 Max
//!   has three): with every core busy the chip's power sets the pace, and
//!   more units add heat, not throughput (4 MiB 2% less time and 7% less
//!   energy at best).

use crate::Sme2Turn;
use crate::throughput::{Cv as ChainingValue, LastCv, Prepared, TreeHasher, level_of};
use crate::{CHUNK_LEN, Hash};
#[cfg(test)]
use crate::{Hasher, KEY_LEN};
use std::sync::atomic::{AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

/// Inputs below this length are hashed on the calling thread. Every call
/// meets sleeping workers (nothing keeps them awake between calls), and a
/// woken worker arrives 15-45 µs later on a core whose clock the idle time
/// lowered, so a split pays only for inputs that take the caller longer.
/// Measured with 1 ms of sleep before each call, the split came back
/// sooner from 512 KiB on an M4 Max (136 µs against 158; jobs 364-367)
/// and from 768 KiB in the VM (146 against 181; 512 KiB 154 against
/// 130). Zooko chose 512 KiB, where it pays on the Mac (September 28,
/// 2026; native first): after the gap 512 KiB 0.35 -> 0.19-0.24 ns/B and
/// 8192 64-byte messages 22.5 -> 13.3 ns/msg (jobs 538-541), the VM's
/// 512 KiB 20-30% slower than on the caller's thread. Measured again
/// (October 1, 2026, Mac, splits of 32-256 KiB): after other work the
/// length at the split ran slower than on the caller's thread (32 KiB
/// x2.34, 128 KiB x1.25-1.29, 256 KiB x1.08), and gained only nonstop
/// with the workers awake (256 KiB x0.81); a rule splitting from 256 KiB
/// when workers are awake never triggered (calls that do not split wake
/// none), so it went.
pub(crate) const MIN_SPLIT_LEN: usize = 512 * 1024;

/// The shortest piece: eight chunks, a hybrid kernel's worth.
const MIN_PIECE_LEN: usize = 8 * CHUNK_LEN;

/// The longest piece.
const MAX_PIECE_LEN: usize = 128 * CHUNK_LEN;

/// Between polls a thread spins in user space, and every YIELD_EVERY it
/// hands the CPU to any runnable thread (a caller the OS has queued
/// behind a poller then waits this long at most, never a quantum).
const YIELD_EVERY: std::time::Duration = std::time::Duration::from_micros(20);

#[inline]
pub(crate) fn poll_pause(yielded: &mut std::time::Instant) {
    for _ in 0..8 {
        std::hint::spin_loop();
    }
    if now() - *yielded >= YIELD_EVERY {
        noted(Noted::Yield);
        std::thread::yield_now();
        *yielded = now();
    }
}

/// The pool's clock: the standard library's instant, and in production
/// exactly that (the
/// release build is the one before this function existed). Every wait in
/// this file reads time through it (a test keeps it so,
/// test_the_pool_reads_time_through_now), so the tests' clock can stand
/// in: set, it answers a fixed instant plus what the test set, stepping
/// by the test's step at each read, so a wait that polls until time
/// passes ends when the test says (BLAKE3 #219: SPIN, SPIN_BEFORE_SLEEP
/// and YIELD_EVERY stay in microseconds, and their comparisons are
/// counted exactly).
#[inline(always)]
pub(crate) fn now() -> std::time::Instant {
    #[cfg(test)]
    if let Some((base, at, step)) = TEST_CLOCK.with(|c| c.get()) {
        TEST_CLOCK.with(|c| c.set(Some((base, at + step, step))));
        return base + at;
    }
    std::time::Instant::now()
}

#[cfg(test)]
std::thread_local! {
    /// The tests' clock for now(): a fixed instant, the time past it that
    /// now() answers next, and its step at each read (None: the real
    /// clock).
    pub(crate) static TEST_CLOCK: core::cell::Cell<Option<(std::time::Instant, std::time::Duration, std::time::Duration)>> = const { core::cell::Cell::new(None) };
    /// The tests' counts of what the waits did on this thread since the
    /// test last cleared them: polls for work, yields.
    pub(crate) static NOTED: core::cell::Cell<[usize; 3]> = const { core::cell::Cell::new([0; 3]) };
}

/// What a wait did, for the tests' counts.
#[derive(Clone, Copy)]
#[allow(dead_code)]
enum Noted {
    /// spin_for_work looked for work once.
    Poll = 0,
    /// A poller handed the CPU on (poll_pause).
    Yield = 1,
    /// A publisher or a worker tried to wake a worker for a waiting task.
    WakeTry = 2,
}

/// Count `what` (in the tests' record; nothing in any other build).
#[inline(always)]
fn noted(what: Noted) {
    #[cfg(test)]
    NOTED.with(|n| {
        let mut counts = n.get();
        counts[what as usize] += 1;
        n.set(counts);
    });
    let _ = what;
}

/// How long a caller polls for its last pieces before sleeping.
pub(crate) const SPIN_BEFORE_SLEEP: std::time::Duration = std::time::Duration::from_micros(200);

/// The length of the next piece when `remaining` bytes are uncut and
/// `threads` threads may share them: about a thread's share of what is
/// left, rounded down to a power of two chunks within the bounds above.
/// `threads` is positive. Pieces therefore shrink toward the end of the input, and the slowest
/// thread's last piece is a small one.
fn next_piece_len(remaining: usize, threads: usize) -> usize {
    // Debug-only: `remaining / threads` already panics on `threads == 0` in release.
    debug_assert!(threads > 0, "a cut needs at least one thread");
    let want = (remaining / threads).clamp(MIN_PIECE_LEN, MAX_PIECE_LEN);
    1 << (usize::BITS - 1 - want.leading_zeros())
}

/// Which mode a public call was given: with a key and a context string,
/// a [`crate::Mode`] in parts ([`parts`], [`whole`]).
#[derive(Clone, Copy)]
pub(crate) enum Kind {
    Plain,
    Keyed,
    DeriveKey,
    DeriveKeyWith,
}

/// `mode` in parts that travel in registers, for the pool's out-of-line
/// calls. A `Mode` itself is three words and travels by address; given
/// the caller's own, the compiler kept the caller's in memory, and the
/// short path, inlined beside, read it back from there even where it is a
/// constant (a store, a load and two compares on every short call).
#[inline(always)]
pub(crate) fn parts<'a>(mode: crate::Mode<'a>) -> (Kind, Option<&'a [u8; crate::KEY_LEN]>, Option<&'a crate::ContextKey>, &'a str) {
    match mode {
        crate::Mode::Plain => (Kind::Plain, None, None, ""),
        crate::Mode::Keyed(key) => (Kind::Keyed, Some(key), None, ""),
        crate::Mode::DeriveKey(context) => (Kind::DeriveKey, None, None, context),
        crate::Mode::DeriveKeyWith(key) => (Kind::DeriveKeyWith, None, Some(key), ""),
    }
}

/// The mode [`parts`] took apart.
fn whole<'a>(kind: Kind, key: Option<&'a [u8; crate::KEY_LEN]>, ctx_key: Option<&'a crate::ContextKey>, context: &'a str) -> crate::Mode<'a> {
    match kind {
        Kind::Plain => crate::Mode::Plain,
        Kind::Keyed => crate::Mode::Keyed(key.expect("a keyed mode's key")),
        Kind::DeriveKey => crate::Mode::DeriveKey(context),
        Kind::DeriveKeyWith => crate::Mode::DeriveKeyWith(ctx_key.expect("a context key")),
    }
}

/// [`hash_over_pool`] in the mode of these [`parts`]. Out of line, the
/// mode prepared here: the public call's short path, inlined into its
/// caller, holds a call to this and nothing else of the pool's (with
/// `TreeHasher::new` inlined there, hash_multithreaded of 256 B read 6.3%
/// slower on a Ryzen 9700X).
#[inline(never)]
pub(crate) fn hash_in(kind: Kind, key: Option<&[u8; crate::KEY_LEN]>, ctx_key: Option<&crate::ContextKey>, context: &str, input: &[u8]) -> Hash {
    hash_over_pool(&TreeHasher::new(whole(kind, key, ctx_key, context)), input)
}

/// [`hash_many_over_pool`] in the mode of these [`parts`], out of line as
/// [`hash_in`] is.
#[inline(never)]
pub(crate) fn hash_many_in(
    kind: Kind,
    key: Option<&[u8; crate::KEY_LEN]>,
    ctx_key: Option<&crate::ContextKey>,
    context: &str,
    batch: crate::throughput::Part,
    outputs: &mut [[u8; crate::OUT_LEN]],
) {
    hash_many_over_pool(&TreeHasher::new(whole(kind, key, ctx_key, context)), batch, outputs)
}

/// The hash of `input`, of MIN_SPLIT_LEN bytes or more, in `tree`'s mode,
/// over the machine's threads (a shorter input is the caller's, on its
/// own thread: the public calls' short path).
pub(crate) fn hash_over_pool(tree: &TreeHasher, input: &[u8]) -> Hash {
    // Debug-only: `hash_multithreaded` routes shorter inputs directly to `tree.hash`.
    debug_assert!(input.len() >= MIN_SPLIT_LEN);
    let Some((pool, _caller)) = spare_pool() else {
        return tree.hash(input);
    };
    tree_cvs(pool, input, tree, 0, |pieces, cvs, last, own| merge_root(pieces, cvs, last, own, input.len()))
}

/// The pool, this caller counted until the guard drops; or None with no
/// CPU to spare (every one has a caller, or the process has one CPU), when
/// the call hashes on its own thread. The count lets concurrent callers
/// see that this CPU already has work.
/// The wide AVX-512 kernel's budget for whole-message trees (Linux): one
/// maximum-sized piece per participant, at least two participants when
/// available; the same budget cuts the pieces and asks for the wakes.
/// Other kernels and work kinds keep their policy (experiment, #125).
fn tree_threads(len: usize, available: usize, degree: usize) -> usize {
    if cfg!(all(target_arch = "x86_64", any(target_os = "linux", target_os = "windows"))) && degree >= 16 {
        len.div_ceil(MAX_PIECE_LEN).max(2).min(available)
    } else {
        available
    }
}

fn spare_pool() -> Option<(&'static Pool, Caller<'static>)> {
    // During thread-local teardown, if this thread's pool scratch or job source
    // TLS key is already destroyed, decline the pool so callers fall back
    // cleanly to their serial paths instead of panicking inside a destructor.
    if SCRATCH.try_with(|_| ()).is_err() || !sources::job_source_available() {
        return None;
    }
    let pool = pool();
    let callers = pool.callers.fetch_add(1, Ordering::SeqCst) + 1;
    let caller = Caller(&pool.callers);
    (callers < pool.threads).then_some((pool, caller))
}

/// A call's cut and the chaining values its pieces produce, on the
/// calling thread, kept between calls: a job's pieces are read, and its
/// chaining values written, by the workers while the call runs, and the
/// call returns only once every piece is done, so the storage outlives
/// every access. The first call on a thread, or the first longer than
/// the storage holds, grows it; calls after that allocate nothing (#325:
/// repeated work after preparation allocates nothing).
/// [`initialize`] prepares the initializing thread's for
/// [`PREPARED_PIECES`] pieces. One call runs at a time on a thread, so a
/// second borrow is a bug and stops (RefCell).
struct Scratch {
    pieces: Vec<Piece>,
    cvs: Vec<ChainingValue>,
}

/// The pieces a thread's scratch holds after [`initialize`]: a 64 MiB
/// input cut into [`MAX_PIECE_LEN`] pieces, and the shorter tail pieces
/// and prefix beside them (56 KiB of storage: a piece is 16 bytes, and
/// its chaining value, which carries its place, 40).
const PREPARED_PIECES: usize = 1024;
// The crate's "Memory" section gives these 56 bytes.
const _: () = assert!(core::mem::size_of::<Piece>() + core::mem::size_of::<ChainingValue>() == 56);

std::thread_local! {
    static SCRATCH: core::cell::RefCell<Scratch> = const { core::cell::RefCell::new(Scratch { pieces: Vec::new(), cvs: Vec::new() }) };
}

/// This thread's storage for its pool calls, made now: its scratch for
/// [`PREPARED_PIECES`] pieces, its job source (`sources::job_source`,
/// 640 bytes), and its storage for a collection's range
/// (`each::prepare_thread`). After this, its calls on inputs the scratch
/// holds allocate nothing.
pub(crate) fn prepare_thread() {
    let _ = SCRATCH.try_with(|s| {
        let mut s = s.borrow_mut();
        s.pieces.clear();
        s.cvs.clear();
        s.pieces.reserve(PREPARED_PIECES);
        s.cvs.reserve(PREPARED_PIECES);
    });
    let _ = sources::try_job_source();
    #[cfg(target_arch = "aarch64")]
    if crate::has_sme2() {
        blake3_servil_core::__private::prepare_sme2_scratch();
    }
}

/// `cut` fills this thread's scratch with a job's pieces; `job` runs with
/// what `cut` returned, the pieces, and this thread's reusable chaining-value
/// vector (left untouched for non-tree jobs that do not need CVs).
fn with_scratch<C, T>(cut: impl FnOnce(&mut Vec<Piece>) -> C, job: impl FnOnce(C, &[Piece], &mut Vec<ChainingValue>) -> T) -> T {
    SCRATCH.with(|s| {
        let mut s = s.try_borrow_mut().expect("one pool call at a time on a thread");
        let Scratch { pieces, cvs } = &mut *s;
        pieces.clear();
        let c = cut(pieces);
        job(c, pieces, cvs)
    })
}

/// The subtree pieces of `input` at chunk `counter` and their chaining
/// values, hashed over the pool (the SME2 thread's prefix first, where it
/// takes one), handed to `merge`: the whole pieces' values (every piece
/// but the last), then the last piece's.
/// `merge` gets `tree` kept to a core's own kernels too, as the pieces
/// ran: the merges are the pool's work like them.
fn tree_cvs<T>(pool: &Pool, input: &[u8], tree: &TreeHasher, counter: u64, merge: impl FnOnce(&[Piece], &mut [ChainingValue], LastCv, &TreeHasher) -> T) -> T {
    let turn = Sme2Turn::acquire();
    let plan = pool.plan(places::Kind::Tree, input.len());
    let threads = tree_threads(input.len(), plan.threads, turn.simd_degree());
    let prefix = prefix_for(&turn, input.len(), threads);
    with_scratch(
        |pieces| cut_with_prefix(pieces, input.len(), threads, prefix),
        |own, pieces, cvs| {
            cvs.clear();
            cvs.resize(pieces.len(), ChainingValue::unset());
            let own_core = tree.clone().on_this_core();
            let mut last = None;
            let work =
                Work::Tree { input, pieces, cvs: cvs.as_mut_ptr(), last: &mut last, tree: own_core.clone(), own_tree: tree.clone(), own_turn: &turn, counter };
            pool.run_job(work, pieces.len(), own, threads, plan.near());
            plan.done();
            drop(turn);
            let whole = pieces.len() - 1;
            merge(pieces, &mut cvs[..whole], last.expect("the job hashed its last piece"), &own_core)
        },
    )
}

/// The halves of the whole subtree the Hasher asks for (at least
/// MIN_SPLIT_LEN), over the machine's threads. The Hasher checks the
/// returned places before its stack takes the values.
pub(crate) fn subtree_halves(tree: &TreeHasher, level: u32, index: u64, input: &[u8]) -> [ChainingValue; 2] {
    let Some((pool, _caller)) = spare_pool() else {
        let own = tree.clone().on_this_core();
        return blake3_servil_core::__private::tree_subtree_halves(&own, level, index, input);
    };
    tree_cvs(pool, input, tree, index << level, |pieces, cvs, last, own| {
        let (left, right) = merge_to_children(pieces, cvs, last, own);
        // This job ends at the end of a whole subtree. The last value
        // must be whole too. Its size is bounded by the subtree aligned
        // at its first chunk, so a power-of-two size aligns there.
        let right_level = level_of(right.len());
        [left, ChainingValue::at(right_level, right.first_chunk() >> right_level, *right.as_bytes())]
    })
}

enum RangeInput<'a> {
    Messages(crate::throughput::Part<'a>),
    Each(&'a [(&'a [crate::throughput::Block], usize)]),
}

/// Run a range-cut batch job (`Work::Messages` or `Work::Each`) over the pool,
/// hashing serially on the calling thread if the pool is already busy.
fn run_ranges(
    tree: &TreeHasher,
    kind: places::Kind,
    len: usize,
    input: RangeInput<'_>,
    outputs: &mut [[u8; crate::OUT_LEN]],
    cut: impl FnOnce(&mut Vec<Piece>, usize),
) {
    let Some((pool, _caller)) = spare_pool() else {
        return match input {
            RangeInput::Messages(batch) => tree.hash_many(&batch, outputs),
            RangeInput::Each(items) => hash_each_small(tree, items, outputs),
        };
    };
    let plan = pool.plan(kind, len);
    with_scratch(
        |pieces| cut(pieces, plan.threads),
        |(), pieces, _| {
            let tree = tree.clone().on_this_core();
            let outputs = outputs.as_mut_ptr();
            let work = match input {
                RangeInput::Messages(batch) => Work::Messages { batch, tree, pieces, outputs },
                RangeInput::Each(items) => Work::Each { items, tree, pieces, outputs },
            };
            pool.run_job(work, pieces.len(), 0, plan.threads, plan.near());
            plan.done();
        },
    )
}

/// The hashes of `batch`'s messages, two or more in MIN_SPLIT_LEN bytes
/// or more, in `tree`'s mode, over the machine's threads (a smaller batch
/// is the caller's, on its own thread: the public call's short path).
pub(crate) fn hash_many_over_pool(tree: &TreeHasher, batch: crate::throughput::Part, outputs: &mut [[u8; crate::OUT_LEN]]) {
    let (input, slot) = (batch.bytes(), batch.slot());
    assert_eq!(Some(input.len()), slot.checked_mul(outputs.len()), "input holds one slot per output");
    let count = outputs.len();
    run_ranges(tree, places::Kind::Messages, input.len(), RangeInput::Messages(batch), outputs, |pieces, threads| cut_messages(pieces, count, slot, threads));
}

/// [`crate::throughput::hash_each_multithreaded`]'s pool job: the items under
/// MIN_SPLIT_LEN (totaling `small_bytes`), cut into ranges of about
/// [`next_piece_len`] of the bytes that remain, each range hashed by one
/// thread. An item of MIN_SPLIT_LEN or more is skipped here (its output slot
/// left untouched) and hashed by the caller over the whole pool after.
pub(crate) fn hash_each(tree: &TreeHasher, items: &[(&[crate::throughput::Block], usize)], small_bytes: u128, out: &mut [[u8; crate::OUT_LEN]]) {
    run_ranges(tree, places::Kind::Each, usize::try_from(small_bytes).unwrap_or(usize::MAX), RangeInput::Each(items), out, |pieces, threads| {
        cut_items(pieces, items, small_bytes, threads, |item| {
            let n = crate::throughput::Block::bytes(item.0)[..item.1].len();
            if n >= MIN_SPLIT_LEN { 0 } else { n }
        })
    });
}

/// The hashes of a collection's items under MIN_SPLIT_LEN, on this
/// thread, in `tree`'s mode: each run of them between the longer items
/// is a collection of its own. An item of MIN_SPLIT_LEN or more is left
/// as it was: the caller hashes it over the pool after.
pub(crate) fn hash_each_small(tree: &TreeHasher, items: &[(&[crate::throughput::Block], usize)], out: &mut [[u8; crate::OUT_LEN]]) {
    let mut start = 0;
    for run in items.split(|item| item.1 >= MIN_SPLIT_LEN) {
        tree.hash_each(run, &mut out[start..start + run.len()]);
        // Past the run and the longer item that ended it.
        start += run.len() + 1;
    }
}

/// Cut `items` into consecutive ranges for `threads` threads, in order:
/// each range takes items until it holds [`next_piece_len`] of the bytes
/// that remain (one item at least, however long), so ranges shrink toward
/// the end as subtree pieces do. Callers pass the exact pre-computed `u128`
/// sum of `weight(item)` as `remaining` and 0 weight for items of
/// MIN_SPLIT_LEN or more, which are hashed after over the pool.
fn cut_items<I>(pieces: &mut Vec<Piece>, items: &[I], mut remaining: u128, threads: usize, weight: impl Fn(&I) -> usize) {
    let mut start = 0;
    while start < items.len() {
        let want = next_piece_len(usize::try_from(remaining).unwrap_or(usize::MAX), threads) as u128;
        let (mut end, mut bytes) = (start, 0u128);
        while end < items.len() && (bytes < want || end == start) {
            bytes += weight(&items[end]) as u128;
            end += 1;
        }
        remaining -= bytes;
        pieces.push(Piece { offset: start, len: end - start });
        start = end;
    }
}

/// Cut `count` messages in slots of `message_len` bytes into ranges for `threads`
/// threads, in order: each range holds about [`next_piece_len`] of the
/// bytes that remain, at least one message, so ranges shrink toward the
/// end as subtree pieces do.
fn cut_messages(pieces: &mut Vec<Piece>, count: usize, message_len: usize, threads: usize) {
    let mut start = 0;
    while start < count {
        let remaining = (count - start) * message_len.max(1);
        let take = (next_piece_len(remaining, threads) / message_len.max(1)).clamp(1, count - start);
        pieces.push(Piece { offset: start, len: take });
        start += take;
    }
}

/// A pool thread just spawned, or the end of the process: the pool is
/// published by then, and a panic on the spawning worker alone would
/// leave calls waiting on workers that never start.
fn started<T>(spawned: std::io::Result<T>) -> T {
    spawned.unwrap_or_else(|error| stop(&format!("BLAKE3: start a worker thread: {error}\n")))
}

/// Say why, and end the process, from a thread the pool's callers may be
/// waiting on. Delegates to `blake3_servil_core::__private::fail_stop`
/// (see `self_test::fail_stop_bytes` for the best-effort `alarm(1)`/`poll(0)`/
/// `write(2)`/`alarm(0)` + `abort()` sequence and its signal/socket caveats).
///
/// A panic is not this: it goes through the process's panic hook before
/// anything here runs. The standard hook ordinarily writes its message to
/// descriptor 2 without asking first, and a hook of the program's does what it
/// does, for as long as it takes. The stops that follow a panic on a pool
/// thread (`AbortOnUnwind`, a worker's own) say their words that way.
#[cold]
pub(crate) fn stop(why: &str) -> ! {
    blake3_servil_core::__private::fail_stop(why)
}

#[cfg(all(test, unix))]
pub(crate) fn fail_worker_start_for_test() {
    started::<()>(Err(std::io::Error::from(std::io::ErrorKind::WouldBlock)));
}

/// For the tests: descriptor 2 becomes the writing end of a pipe that is
/// full and that nobody reads, as a caller's stderr is while its reader
/// waits for the caller.
#[cfg(all(test, unix))]
pub(crate) fn fill_stderr_for_test() {
    unsafe extern "C" {
        fn pipe(ends: *mut i32) -> i32;
        fn dup2(from: i32, to: i32) -> i32;
        fn fcntl(fd: i32, command: i32, ...) -> i32;
        fn write(fd: i32, bytes: *const core::ffi::c_void, len: usize) -> isize;
    }
    const F_SETFL: i32 = 4;
    #[cfg(target_os = "linux")]
    const O_NONBLOCK: i32 = 0o4000;
    #[cfg(not(target_os = "linux"))]
    const O_NONBLOCK: i32 = 4;
    let mut ends = [0i32; 2];
    let block = [0u8; 4096];
    // Sound: pipe writes two descriptors, which this process then owns;
    // each write reads bytes of `block`.
    unsafe {
        assert_eq!(pipe(ends.as_mut_ptr()), 0);
        assert_eq!(fcntl(ends[1], F_SETFL, O_NONBLOCK), 0);
        // Whole pages, then single bytes, until it takes no more.
        while write(ends[1], block.as_ptr().cast(), block.len()) > 0 {}
        while write(ends[1], block.as_ptr().cast(), 1) > 0 {}
        assert_eq!(fcntl(ends[1], F_SETFL, 0), 0);
        assert_eq!(dup2(ends[1], 2), 2);
    }
}

/// Ends the process if dropped: held while a job is published, or while a
/// stream's body runs, and forgotten once the workers are done, so it drops
/// only when the caller unwinds with workers possibly still reading its
/// memory (the one mechanism for that: crash-only, Zooko, November 2).
struct AbortOnUnwind;

impl Drop for AbortOnUnwind {
    fn drop(&mut self) {
        std::process::abort()
    }
}

#[cfg(all(test, unix))]
pub(crate) fn drop_abort_on_unwind_for_test() {
    let _g = AbortOnUnwind;
}

/// A counted call (spare_pool), until it returns, unwinding too.
struct Caller<'a>(&'a AtomicUsize);

impl Drop for Caller<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

/// One call's work, on the caller's stack, reached by workers through the
/// caller's source ([`sources::job_source`]) while the call runs: a
/// worker that took piece `i` hashes it and counts it finished, and the
/// caller returns only once every piece is, so every worker access falls
/// inside the caller's frame.
pub(crate) struct Job<'a> {
    work: Work<'a>,
}

/// What a job's pieces are. Piece `i` writes output slot `i` (a chaining
/// value, or a range of digests) and nothing else, from the thread that
/// took `i` through the cursor.
enum Work<'a> {
    /// Subtrees of one input, in offset order; one chaining value each.
    Tree {
        input: &'a [u8],
        pieces: &'a [Piece],
        /// A slot a piece: the whole pieces' values (the last piece's
        /// slot stays unset).
        cvs: *mut ChainingValue,
        /// The last piece's value: the message's last subtree's.
        last: *mut Option<LastCv>,
        /// The message's mode, kept to a core's own kernels (as every
        /// kind's `tree` is: the workers' pieces run on those).
        tree: TreeHasher,
        /// The caller's tree for its own prefix pieces (honors `on_this_core()`).
        own_tree: TreeHasher,
        /// The caller's held accelerator turn for its own prefix pieces.
        own_turn: &'a Sme2Turn,
        /// The chunk counter at `input`'s first byte.
        counter: u64,
    },
    /// Ranges of a batch of messages of one length, each in its slot of
    /// whole blocks in `input` (`offset` and `len` count messages); one
    /// digest each.
    Messages { batch: crate::throughput::Part<'a>, tree: TreeHasher, pieces: &'a [Piece], outputs: *mut [u8; crate::OUT_LEN] },
    /// Ranges of a collection's items (`offset` and `len` count items),
    /// each under MIN_SPLIT_LEN; one digest each.
    Each { items: &'a [(&'a [crate::throughput::Block], usize)], tree: TreeHasher, pieces: &'a [Piece], outputs: *mut [u8; crate::OUT_LEN] },
}

use crate::aligned::Aligned128;

impl Job<'_> {
    /// Hash piece `index` into its slot. The caller has taken `index`
    /// through `cursor`. `own` says the piece is one of the caller's own
    /// first (a tree's prefix), which run on the kernels its turn gave it.
    unsafe fn hash_piece(&self, index: usize, own: bool) {
        match &self.work {
            Work::Tree { input, pieces, cvs, last, tree, own_tree, own_turn, counter } => {
                let piece = pieces[index];
                let bytes = &input[piece.offset..][..piece.len];
                let chunk = counter + (piece.offset / CHUNK_LEN) as u64;
                if index + 1 == pieces.len() {
                    // Debug-only: the caller's own first pieces are never the last one.
                    debug_assert!(!own);
                    // Sound: one thread takes the last index, and the caller reads `last` after the job.
                    unsafe { **last = Some(tree.last_cv(chunk, bytes)) };
                    return;
                }
                // A whole piece: a power of two of chunks, at a multiple
                // of its size. The calls take its level and index, and
                // hash at `index << level`: in every build, that is `chunk`.
                let level = level_of(piece.len as u64);
                let place = chunk >> level;
                assert!(place << level == chunk, "a piece of {} bytes at chunk {chunk}", piece.len);
                let cv = if own {
                    blake3_servil_core::__private::tree_subtree_cv_under(&own_tree, own_turn, level, place, bytes)
                } else {
                    tree.subtree_cv(level, place, bytes)
                };
                // Sound: slot `index` is this piece's alone.
                unsafe { *cvs.add(index) = cv };
            }
            Work::Messages { batch, tree, pieces, outputs } => {
                let outputs = *outputs;
                let piece = pieces[index];
                // Sound: this range of outputs belongs to piece `index` alone.
                let digests = unsafe { piece_outputs(outputs, piece) };
                tree.hash_many(&batch.part(piece.offset..piece.offset + piece.len), digests);
            }
            Work::Each { items, tree, pieces, outputs } => {
                let outputs = *outputs;
                let piece = pieces[index];
                // Sound: this range of outputs belongs to piece `index` alone.
                let digests = unsafe { piece_outputs(outputs, piece) };
                hash_each_small(tree, &items[piece.offset..][..piece.len], digests);
            }
        }
    }
}

/// Borrow the exclusive output slice for `piece`.
///
/// # Safety
/// Caller must ensure `outputs` has at least `piece.offset + piece.len` initialized
/// elements and no other thread accesses `[piece.offset..piece.offset + piece.len]`.
#[inline(always)]
unsafe fn piece_outputs<'a>(outputs: *mut [u8; crate::OUT_LEN], piece: Piece) -> &'a mut [[u8; crate::OUT_LEN]] {
    // Sound: caller guarantees non-aliasing ownership of `[piece.offset..piece.offset + piece.len]`.
    unsafe { core::slice::from_raw_parts_mut(outputs.add(piece.offset), piece.len) }
}

/// One piece of the input: a whole subtree (bytes), or for a batch a
/// range of messages (message indices).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Piece {
    offset: usize,
    len: usize,
}

/// Cut `len` bytes into subtrees for `threads` threads, in offset order,
/// after a prefix of about `prefix` bytes for the SME2 thread. Past the
/// prefix, each piece is [`next_piece_len`] of what remains, and the last
/// is whatever is left. The prefix is whole subtrees of up to
/// [`MAX_PREFIX_PIECE_LEN`], rounded down to a multiple of the first piece
/// after it (the piece that follows the prefix as rounded, not as asked
/// for). A piece's length never exceeds the one before it (the
/// prefix's last piece is at least the first after it, and a share only
/// falls as the input shrinks) and every piece starts at a multiple of
/// its own length, so each is a whole subtree at its offset. Fills `pieces` and returns how many form the prefix
/// (none when `prefix` rounds to nothing). `prefix` is below `len`; `len`
/// exceeds [`MIN_PIECE_LEN`] and at least two threads share it, so two or
/// more pieces come back.
fn cut_with_prefix(pieces: &mut Vec<Piece>, len: usize, threads: usize, prefix: usize) -> usize {
    assert!(threads >= 2, "a serial call hashes the input whole");
    assert!(len > MIN_PIECE_LEN, "one piece has no parent to merge; hash it whole instead");
    assert!(prefix < len, "the SME2 thread's prefix leaves the pool some input");
    let mut offset = 0;
    // The first piece after the prefix is a share of what the prefix
    // leaves, and rounding the prefix down leaves more: a larger share,
    // at some lengths twice the size the prefix was rounded to. So the
    // two are settled together: round, look at the piece that follows,
    // and round to that when it is larger (it only grows, to
    // MAX_PIECE_LEN at most).
    let mut first_after = next_piece_len(len - prefix, threads);
    let mut rounded = prefix / first_after * first_after;
    // It only grows, and there are five piece sizes it can be.
    for _ in 0..5 {
        let after = next_piece_len(len - rounded, threads);
        if after == first_after {
            break;
        }
        first_after = after;
        rounded = prefix / first_after * first_after;
    }
    assert!(next_piece_len(len - rounded, threads) == first_after, "the SME2 prefix and the piece after it settle");
    let prefix = rounded;
    while offset < prefix {
        let piece = MAX_PREFIX_PIECE_LEN.min(1 << (usize::BITS - 1 - (prefix - offset).leading_zeros()));
        pieces.push(Piece { offset, len: piece });
        offset += piece;
    }
    let own = pieces.len();
    loop {
        // What is left is the last piece once a share would take it all
        // (a share is MIN_PIECE_LEN at least, so this ends).
        let piece = next_piece_len(len - offset, threads);
        if len - offset <= piece {
            break;
        }
        pieces.push(Piece { offset, len: piece });
        offset += piece;
    }
    pieces.push(Piece { offset, len: len - offset });
    own
}

/// The SME2 thread's prefix for a call holding `turn`: [`sme2_prefix`]
/// when the turn gave it SME2, else nothing.
fn prefix_for(turn: &Sme2Turn, len: usize, threads: usize) -> usize {
    #[cfg(target_arch = "aarch64")]
    if turn.is_sme2() {
        return sme2_prefix(len, threads);
    }
    let _ = (turn, len, threads);
    0
}

/// The longest piece of the SME2 thread's prefix: the flat walk's largest
/// subtree, which it hashes on SME2 alone.
const MAX_PREFIX_PIECE_LEN: usize = 1 << 20;

/// The SME2 thread's share of an input that `threads` threads hash,
/// itself included: its speed over theirs, about 1.65 NEON threads' worth
/// (M4 Max and the VM on it: the best split of 1 to 64 MiB put 62% on SME2
/// beside one NEON thread, 38% beside three, 12% beside fifteen;
/// probe/sme2-thread, job 187).
/// A share below MAX_PIECE_LEN is no prefix: too little SME2 work to pay
/// for the turn and the streaming session (VM, servil mt 256 KiB over
/// sixteen threads, a 24 KiB prefix: +18-20%).
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
fn sme2_prefix(len: usize, threads: usize) -> usize {
    let share = len / (100 + (threads - 1) * 10000 / 165) * 100;
    if share >= MAX_PIECE_LEN { share } else { 0 }
}

/// The hash of the message of `len` bytes that `pieces` tile from zero,
/// from the pieces' values: `cvs` the whole pieces' (non-increasing
/// powers of two, as `cut_subtrees` makes them) and `last` the last
/// piece's. Two or more pieces are required.
fn merge_root(pieces: &[Piece], cvs: &mut [ChainingValue], last: LastCv, tree: &TreeHasher, len: usize) -> Hash {
    let (left, right) = merge_to_children(pieces, cvs, last, tree);
    tree.root_hash(&left, &right, len as u64)
}

/// [`merge_root`] up to the root's two children. `cvs` holds the whole
/// pieces' values (every piece's but the last) and `last` the last
/// piece's.
///
/// At each size the longer pieces are an untouched prefix; the values
/// after it are that size's whole subtrees. They are paired through the
/// kernels, and an odd one out is the last subtree's left sibling. The
/// tree's calls keep each join to siblings, in every build: a cut that
/// was not BLAKE3's would stop here.
fn merge_to_children(pieces: &[Piece], cvs: &mut [ChainingValue], mut last: LastCv, tree: &TreeHasher) -> (ChainingValue, LastCv) {
    let whole = &pieces[..pieces.len() - 1];
    assert_eq!(whole.len(), cvs.len(), "a value for every whole piece");
    assert!(!whole.is_empty(), "two pieces or more");
    let mut count = cvs.len();
    let mut width = MIN_PIECE_LEN;
    const MAX_PARENTS: usize = 32;
    let mut out = [ChainingValue::unset(); MAX_PARENTS];
    while count > 1 {
        let prefix = whole.partition_point(|p| p.len > width);
        // Debug-only: pieces longer than `width` carried forward from earlier rounds always stay within the live `count` entries.
        debug_assert!(prefix <= count);
        let mut read = prefix;
        let mut write = prefix;
        while read + 1 < count {
            // Whole pairs: an odd one out joins the last subtree below.
            let children = (count - read).min(2 * MAX_PARENTS) & !1;
            // The inner loop's variant: each call merges at least one pair.
            assert!(children >= 2, "a parents call with under two children");
            let parents = children / 2;
            tree.parent_cvs(&cvs[read..read + children], &mut out[..parents]);
            cvs[write..write + parents].copy_from_slice(&out[..parents]);
            read += children;
            write += parents;
        }
        if read < count {
            last = tree.last_parent_cv(&cvs[read], &last);
        }
        // The loop's variant: a level merges at least one pair, or joins
        // its one value to the last.
        assert!(write < count, "a level of the tree merged nothing");
        count = write;
        width *= 2;
    }
    (cvs[0], last)
}

/// The tests' way to the pool: the public call, the bytes in blocks.
#[cfg(test)]
fn hash_mt(input: &[u8], mode: crate::Mode) -> Hash {
    let mut blocks = std::vec![crate::throughput::Block([0; 64]); input.len().div_ceil(64)];
    crate::throughput::Block::bytes_mut(&mut blocks)[..input.len()].copy_from_slice(input);
    crate::throughput::hash_multithreaded(mode, &blocks, input.len())
}

/// The tests' way to the pool for a batch: the public call, on `input`'s
/// plain messages of `message_len` bytes in their whole blocks.
#[cfg(test)]
fn hash_many_mt(input: &[u8], message_len: usize, outputs: &mut [[u8; crate::OUT_LEN]]) {
    let mut blocks = crate::test::blocks(input);
    let slot = crate::slot_len(message_len);
    let batch = crate::throughput::Batch::from_blocks_with(&mut blocks, message_len, |i, dst| {
        dst.copy_from_slice(&input[i * slot..][..message_len]);
    });
    crate::throughput::hash_many_multithreaded(crate::Mode::Plain, &batch, outputs);
}

/// [`cut_with_prefix`] with no prefix (the tests').
#[cfg(test)]
fn cut_subtrees(len: usize, threads: usize) -> Vec<Piece> {
    cut_with_prefix_vec(len, threads, 0).0
}

/// The cuts as values (the tests').
#[cfg(test)]
fn cut_with_prefix_vec(len: usize, threads: usize, prefix: usize) -> (Vec<Piece>, usize) {
    let mut pieces = Vec::new();
    let own = cut_with_prefix(&mut pieces, len, threads, prefix);
    (pieces, own)
}
#[cfg(test)]
fn cut_messages_vec(count: usize, message_len: usize, threads: usize) -> Vec<Piece> {
    let mut pieces = Vec::new();
    cut_messages(&mut pieces, count, message_len, threads);
    pieces
}
#[cfg(test)]
fn cut_items_vec(items: &[&[u8]], threads: usize) -> Vec<Piece> {
    let mut pieces = Vec::new();
    let weight = |item: &&[u8]| if item.len() >= MIN_SPLIT_LEN { 0 } else { item.len() };
    let total: u128 = items.iter().map(|item| weight(item) as u128).sum();
    cut_items(&mut pieces, items, total, threads, weight);
    pieces
}

/// The chaining value of the subtree covering `pieces` (in offset order,
/// tiling one subtree): the piece's own value for one piece, else the
/// parent of its two halves, cut at the subtree's left-subtree boundary.
#[cfg(test)]
fn subtree_cv(pieces: &[Piece], cvs: &[[u8; crate::OUT_LEN]], mode: crate::Mode) -> [u8; crate::OUT_LEN] {
    // Debug-only: recursive internal helper; caller allocates one CV per piece.
    debug_assert_eq!(pieces.len(), cvs.len());
    if pieces.len() == 1 {
        return cvs[0];
    }
    let offset = pieces[0].offset;
    let len: usize = pieces.iter().map(|p| p.len).sum();
    let boundary = offset + crate::throughput::left_len(len as u64) as usize;
    let split = pieces.partition_point(|p| p.offset < boundary);
    assert!(split > 0 && split < pieces.len() && pieces[split].offset == boundary, "pieces do not tile the tree");
    let left = subtree_cv(&pieces[..split], &cvs[..split], mode);
    let right = subtree_cv(&pieces[split..], &cvs[split..], mode);
    crate::test::official::parent(mode, &left, &right, false)
}

/// The pool: threads - 1 workers (the calling thread hashes too) taking from the registered sources
/// ([`sources`]), the SME2 thread beside them where the CPU has SME2, and
/// the record of which workers are parked.
struct Pool {
    /// Calls on the pool now ([`spare_pool`]).
    callers: AtomicUsize,
    /// The threads a call hashes on: its caller and the workers.
    threads: usize,
    /// Whether the SME2 thread runs (this CPU has SME2).
    sme2: bool,
    /// Which workers are parked, how one parks without missing work, and
    /// how a publisher wakes one (crate::park, which Shuttle checks).
    park: crate::park::Park,
}

/// Create the pool and start its threads in the background, once per
/// process ([`crate::initialize_multithreaded`] is its public face): this
/// thread starts the SME2 thread and worker 1, and worker 1 the other
/// workers. Calls run on the workers started so far.
pub(crate) fn initialize(requested: Option<core::num::NonZeroUsize>) -> usize {
    #[cfg(target_os = "linux")]
    let node = if requested == Some(core::num::NonZeroUsize::MIN) { None } else { places::Node::current() };
    let threads = requested.map_or_else(
        || {
            let available = std::thread::available_parallelism().map_or(1, |n| n.get());
            #[cfg(target_os = "linux")]
            let available = places::cap_default_threads(available, node.as_ref(), places::allowed_cpu_count);
            available
        },
        |n| n.get(),
    );
    // With one thread, none beside the caller: no SME2 thread either.
    let sme2 = threads > 1 && cfg!(target_arch = "aarch64") && crate::has_sme2();
    let pool = Pool { callers: AtomicUsize::new(0), threads, sme2, park: crate::park::Park::new(Pool::workers_of(threads), crate::park::FANOUT) };
    #[cfg(unix)]
    if threads > 1 {
        // Before any thread starts: a child forked from here on has none
        // of them, and its multithreaded calls stop at `pool` (FORKED).
        // Before the pool is published, too: a refusal here is a panic
        // that leaves no pool behind.
        unsafe extern "C" {
            fn pthread_atfork(prepare: Option<extern "C" fn()>, parent: Option<extern "C" fn()>, child: Option<extern "C" fn()>) -> i32;
        }
        // Sound: the handler only stores to an atomic, which a forked
        // child may do.
        assert_eq!(unsafe { pthread_atfork(None, None, Some(mark_forked)) }, 0, "registering the fork handler");
    }
    assert!(POOL.set(pool).is_ok(), "initialize_multithreaded creates the pool once");
    if threads == 1 {
        return threads;
    }
    // The pool is published and says it has workers: from here a thread
    // that cannot start ends the process (`started`). A panic would leave
    // that pool to a caller that caught it, and to every other thread.
    if sme2 {
        #[cfg(target_os = "linux")]
        let sme2_node = node.clone();
        started(std::thread::Builder::new().name("blake3-sme2".into()).spawn(move || {
            #[cfg(target_os = "linux")]
            if let Some(node) = sme2_node {
                node.bind();
            }
            sme2_main();
        }));
    }
    started(std::thread::Builder::new().name("blake3-worker-1".into()).spawn(move || {
        // Bind before starting the other workers, which inherit this
        // mask. The caller keeps its own affinity.
        #[cfg(target_os = "linux")]
        if let Some(node) = node {
            node.bind();
        }
        // The pool is published, and calls may already wait on these
        // workers: a failure from here on ends the process, as a
        // worker's own panic does (worker_main).
        let _starting = AbortOnUnwind;
        for worker in 2..threads {
            started(std::thread::Builder::new().name(format!("blake3-worker-{worker}")).spawn(move || worker_main(worker - 1)));
        }
        // After the workers have started, never before: reading the
        // machine's caches takes 2 ms on a machine of 96 CPUs, and
        // b3sum has hashed a 16 MiB file by then (read first, it made
        // b3sum's warm 16 MiB 1.4 ms slower on two servers).
        places::settle(Pool::workers_of(threads));
        worker_main(0)
    }));
    threads
}

#[cfg(all(test, not(shuttle)))]
pub(crate) use self::places::test::TempDir;

/// The workers' places. On a machine with more than one last-level cache
/// (several sockets, or an EPYC's cores in groups of six or eight), each
/// worker runs on the CPUs under one of them, its place, and a waker wakes
/// the workers of its own place first, then its socket's, then any.
///
/// Work a caller has just written is in its cache, and a worker under
/// another fetches it line by line across the machine. 2x EPYC 7443 (eight
/// caches of six cores), 64 KiB rooms through a Pipeline: 3.0 us a room
/// with places, 6.4 us (3.7 to 10.7 from run to run) without; a 1 MiB
/// message through `hash_multithreaded`, read into a buffer and hashed:
/// 74 us with places, 437 us without, 236 us on one thread (BLAKE3 #389).
/// Both parts are needed: the wake order alone, with the workers free to
/// move, gained nothing, and neither did the workers held in place and
/// woken in any order.
///
/// With one such cache, or where the system does not say (any system but
/// Linux), nothing is set and the workers run where the system puts
/// them. The workers' CPUs are among those the process may run on, and the
/// calling threads are left alone.
pub(crate) mod places {
    use super::*;
    #[cfg(any(target_os = "linux", test))]
    use std::vec::Vec;

    /// Which workers a job uses: its caller's place's alone, or all.
    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    pub(crate) enum Reach {
        #[default]
        All = 0,
        Near = 1,
    }

    /// A job's kind: one message's tree, a batch of equal messages, a
    /// collection, or a split `Pipeline::batch` submission. A thread learns
    /// for each apart.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub(crate) enum Kind {
        Tree = 0,
        Messages = 1,
        Each = 2,
        PipelineBatch = 3,
    }

    /// What a thread has learned about one kind of job in one size class:
    /// which reach hashes a byte sooner.
    ///
    /// Neither is right for every job, and what decides is nothing a call
    /// can see: whether the caller has just written the data. Written a
    /// moment ago, it is in the caller's cache, and workers under other
    /// caches fetch it line by line and leave the lines where the caller's
    /// next write must call them back; in memory alone, it is every
    /// worker's alike, and the more the sooner. 2x EPYC 7443, a 4 MiB
    /// collection written before each call: 0.31 ms near, 1.5 ms all; the
    /// same left alone between calls: 0.17 ms near, 0.09 ms all; 16 MiB
    /// of it: 1.5 against 5.5 ms written, 0.62 against 0.18 ms left alone
    /// (BLAKE3 #389).
    ///
    /// So each thread tries both and keeps the faster, by the clock from
    /// the end of its last such job to the end of this one where the jobs
    /// follow closely (what the caller does between them is part of the
    /// price: after a job that reached every place, the caller's next
    /// write calls its lines back), else by the job's own time.
    ///
    /// A reach is judged by the fastest of MEASURED jobs on end: one job's
    /// time carries whatever else the caller did before it and whatever
    /// else the machine did during it, all of which only add (judged by
    /// its last job alone, a 1 MiB message hashed between other work ran
    /// 12% slower on 2x Xeon 6330: the thread kept changing its mind). A
    /// trial is one job more, the first, which is not measured: a reach's
    /// first job after the other's pays for the other's leavings (lines
    /// to call back, workers asleep).
    ///
    /// The first TRIAL jobs are all's (a program's only call is then as
    /// it would be without places), the next near's. Then come rounds:
    /// the faster reach's jobs, the last MEASURED of them measured, then
    /// a trial of the other. A round is ROUND jobs, and twice as many
    /// after each round whose trial changed nothing, up to ROUND <<
    /// LONGEST: where the other reach is six times slower, a trial in
    /// every 16 jobs doubled the thread's mean time, and in every 256 it
    /// added a tenth. So a trial also ends at its first measured job
    /// that is hopeless (HOPELESS), and rounds whose trials end so grow
    /// on, up to ROUND << HOPELESS_LONGEST: two such jobs in 4096 add a
    /// four-hundredth. A round whose
    /// trial wins is followed by a round of ROUND again, the other
    /// reach's.
    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    pub(crate) struct Learned {
        /// The next job's number: 0 to 2 TRIAL - 1 for the first trials,
        /// then around the round from 2 TRIAL.
        job: u16,
        /// Each reach's nanoseconds a KiB: the least of its last measured
        /// jobs (while they are being measured, of those so far).
        rate: [u32; 2],
        /// This round's reach: the faster as the round began (unused during
        /// the initial `job < 2 * TRIAL` phase).
        round: Reach,
        /// This round is ROUND << longer jobs.
        longer: u8,
    }

    /// The jobs on end by the fastest of which a reach is judged.
    pub(crate) const MEASURED: u16 = 4;
    /// The jobs on end that try a reach: one unmeasured, then MEASURED.
    pub(crate) const TRIAL: u16 = MEASURED + 1;
    /// The jobs of the shortest round: the faster reach's, then TRIAL of
    /// the other.
    pub(crate) const ROUND: u16 = 16;
    /// The longest round is ROUND << LONGEST jobs: 256.
    pub(crate) const LONGEST: u8 = 4;
    /// A trial's measured job more than this many times as slow as the
    /// round's reach ends the trial. Without it a trial was TRIAL such jobs: on
    /// 2x EPYC 7443 a 64 MiB message lent, where the caller's place alone
    /// is several times slower, read 7 to 11% slower than 0.8 (bench-hashes,
    /// 64 pairs), the tenth the rounds' doc above names.
    pub(crate) const HOPELESS: u32 = 3;
    /// The longest round after a hopeless trial is ROUND <<
    /// HOPELESS_LONGEST jobs: 4096. Ending the trial early left two jobs
    /// in 256 at several times the time: the same cell read 6 to 7%
    /// slower than 0.8 still.
    pub(crate) const HOPELESS_LONGEST: u8 = 8;

    impl Learned {
        fn faster(&self) -> Reach {
            if self.rate[Reach::Near as usize] < self.rate[Reach::All as usize] { Reach::Near } else { Reach::All }
        }

        /// The job number that ends this round.
        fn round_end(&self) -> u16 {
            2 * TRIAL + (ROUND << self.longer) - 1
        }

        /// Where the next job stands: its reach, and whether it is the
        /// first of the measured jobs (the second of a trial, or the
        /// first of a round's last MEASURED of its own reach).
        fn stands(&self) -> (Reach, bool) {
            let other = |reach| match reach {
                Reach::Near => Reach::All,
                Reach::All => Reach::Near,
            };
            // The first trials: all's, then near's.
            if self.job < 2 * TRIAL {
                return (if self.job < TRIAL { Reach::All } else { Reach::Near }, self.job % TRIAL == 1);
            }
            // A round: its reach's jobs, then a trial of the other.
            let round = self.round;
            let left = self.round_end() - self.job;
            if left < TRIAL { (other(round), left == MEASURED - 1) } else { (round, left == TRIAL + MEASURED - 1) }
        }

        /// The reach of the next job.
        pub(crate) fn choose(&self) -> Reach {
            self.stands().0
        }

        /// The job [`Learned::choose`] gave its reach took `nanos` for `len` bytes.
        #[cfg(test)]
        pub(crate) fn record(&mut self, nanos: u64, len: usize) {
            self.record_for(self.stands().0, nanos, len);
        }

        /// Record a completed job that ran with `reach` in `nanos` for `len`
        /// bytes. Under pipelined submission (`Pipeline::batch`), completions
        /// submitted under the previous reach can finish after a phase flip;
        /// ignoring mismatched reaches keeps each reach's measured rate pure.
        pub(crate) fn record_for(&mut self, reach: Reach, nanos: u64, len: usize) {
            let (expected, first) = self.stands();
            if reach != expected {
                return;
            }
            let rate = u32::try_from(nanos.saturating_mul(1024) / len.max(1) as u64).unwrap_or(u32::MAX);
            // The fastest since the first of the measured jobs. (What the
            // jobs before it add is forgotten at that job, before the
            // rates are next compared, at a round's end.)
            // A round's trial ends at a hopeless job: a measured one (not
            // the trial's first, which pays for the other reach's
            // leavings) more than HOPELESS times as slow as the round's
            // reach. The trial is lost, and its other jobs are not spent
            // on learning it again.
            // (The first trials' jobs stand further than that from the
            // first round's end.)
            let measured = self.round_end() - self.job < MEASURED;
            let kept = &mut self.rate[reach as usize];
            *kept = if first { rate } else { rate.min(*kept) };
            let hopeless = measured && rate / HOPELESS > self.rate[self.round as usize];
            if hopeless {
                self.job = self.round_end();
            }
            if self.job == 2 * TRIAL - 1 {
                // The first trials are over: the first round.
                (self.job, self.round) = (2 * TRIAL, self.faster());
            } else if self.job == self.round_end() {
                let faster = self.faster();
                let longest = if hopeless { HOPELESS_LONGEST } else { LONGEST };
                self.longer = if faster == self.round { (self.longer + 1).min(longest) } else { 0 };
                (self.job, self.round) = (2 * TRIAL, faster);
            } else {
                self.job += 1;
            }
        }
    }

    /// The size classes a thread learns in: jobs of 2^16 (64 KiB) to 2^27
    /// bytes and over, by their length's highest bit; shorter jobs with the
    /// first, and jobs of FAR_LEN or more are every thread's unasked.
    const CLASSES: usize = 12;

    /// A job of this many bytes or more is every thread's: 256 MiB, more
    /// than any cache holds, where the caller's place alone was never the
    /// faster (2x EPYC 7443, 256 MiB written and hashed: 25 against 21 ms).
    pub(crate) const FAR_LEN: usize = 1 << 28;

    fn class(len: usize) -> usize {
        ((usize::BITS - 1 - len.max(1).leading_zeros()) as usize).clamp(16, 16 + CLASSES - 1) - 16
    }

    std::thread_local! {
        static LEARNED: [[core::cell::Cell<Learned>; CLASSES]; 4] = const {
            [const { [const { core::cell::Cell::new(Learned { job: 0, rate: [0; 2], round: Reach::All, longer: 0 }) }; CLASSES] }; 4]
        };
        /// The thread's last learning job: its kind and class, and when it ended.
        static LAST: core::cell::Cell<Option<(Kind, usize, std::time::Instant)>> = const { core::cell::Cell::new(None) };
    }

    /// What a job cost, for learning, in nanoseconds: `job` is its own
    /// time and `cycle` the time since the thread's last job of its kind
    /// and class ended, if that was the thread's last learning job. The
    /// cycle, where the jobs follow closely (it is under CLOSE times the
    /// job's own time) and is not a burst drain of already-completed
    /// pipelined batches (`cycle * in_flight * 4 < job`); else the job's own
    /// time.
    fn cost(job: std::time::Duration, cycle: Option<std::time::Duration>, in_flight: usize) -> u64 {
        let nanos = |d: std::time::Duration| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX);
        let job_ns = nanos(job);
        match cycle {
            Some(cycle) => {
                let cycle_ns = nanos(cycle);
                let burst_drain = in_flight > 1 && cycle_ns.saturating_mul(in_flight as u64).saturating_mul(4) < job_ns;
                if !burst_drain && cycle_ns < CLOSE.saturating_mul(job_ns) { cycle_ns } else { job_ns }
            }
            None => job_ns,
        }
    }

    /// Jobs follow closely when one ends within this many times its own
    /// time of the last one's end: 64. (At 8, a 43 MB collection written
    /// in 12 ms and hashed in 1.5 by every thread, 2 by the caller's
    /// place, was costed by its own time with the one and by its cycle
    /// with the other, and the thread kept the slower. Past 64 times
    /// its time, the job is under a sixtieth of what the caller spends.)
    const CLOSE: u64 = 64;

    /// A job's plan, and its clock where the thread is learning.
    #[derive(Clone, Copy)]
    pub(crate) struct Plan {
        /// The threads the job is cut for and wakes, its caller among them.
        pub(crate) threads: usize,
        /// Active batches in flight when this plan was created (`1` for sync calls).
        pub(crate) in_flight: usize,
        learning: Option<(Kind, usize, Reach, std::time::Instant)>,
    }

    impl Plan {
        /// The plan for a job of `len` bytes of `kind` in a pool of `all`
        /// threads: all of them, where the workers have no places, where
        /// the caller's place has none, and from FAR_LEN up.
        pub(crate) fn new(kind: Kind, len: usize, all: usize) -> Plan {
            let Some(near) = near_workers() else { return Plan { threads: all, in_flight: 1, learning: None } };
            if len >= FAR_LEN {
                return Plan { threads: all, in_flight: 1, learning: None };
            }
            let reach = LEARNED.with(|l| l[kind as usize][class(len)].get().choose());
            let threads = if reach == Reach::Near { (near + 1).min(all) } else { all };
            Plan { threads, in_flight: 1, learning: Some((kind, len, reach, now())) }
        }

        /// Whether the job stays with the caller's place.
        pub(crate) fn near(&self) -> bool {
            matches!(self.learning, Some((_, _, Reach::Near, _)))
        }

        /// The job is done: the thread learns from it.
        pub(crate) fn done(&self) {
            if let Some((kind, len, reach, started)) = self.learning {
                let ended = now();
                let cls = class(len);
                let nanos = cost(
                    ended - started,
                    LAST.with(|l| l.replace(Some((kind, cls, ended)))).filter(|&(k, c, _)| k == kind && c == cls).map(|(_, _, last)| ended - last),
                    self.in_flight.max(1),
                );
                LEARNED.with(|l| {
                    let cell = &l[kind as usize][cls];
                    let mut cur = cell.get();
                    cur.record_for(reach, nanos, len);
                    cell.set(cur);
                });
            }
        }
    }

    /// The most CPUs a set names: the most any Linux kernel is built for
    /// (x86-64's 8192). A smaller set fails where the kernel has more
    /// possible CPUs than it names: sched_getaffinity refuses it there,
    /// whichever CPUs the process is allowed.
    const CPUS: usize = 8192;
    type Set = [u64; CPUS / 64];

    /// A CPU the process may run on: its number, its last-level cache
    /// (any number that the CPUs sharing it share), its socket.
    // Linux reads the machine's caches and places its workers; elsewhere
    // only the tests call this (BLAKE3 #428: unused, it failed the Apple
    // build under -D warnings).
    #[cfg(any(target_os = "linux", test))]
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub(crate) struct Cpu {
        pub(crate) cpu: usize,
        pub(crate) cache: usize,
        pub(crate) socket: usize,
    }

    /// The places of a machine and of `workers` workers.
    #[derive(Debug, PartialEq)]
    pub(crate) struct Places {
        /// Each CPU's place (`u16::MAX` outside the worker CPU mask).
        of_cpu: Box<[u16]>,
        /// Each place's CPUs.
        cpus: Box<[Set]>,
        /// Each worker's place.
        of_worker: Box<[u8]>,
        /// Each place's workers, as bits (crate::park's `parked`).
        near: Box<[Box<[u64]>]>,
        /// Each place's socket's workers, as bits.
        beside: Box<[Box<[u64]>]>,
        /// How many workers each place has.
        count: Box<[usize]>,
    }

    impl Places {
        /// The workers of `place`, where it has any.
        fn near_of(&self, place: usize) -> Option<usize> {
            self.count.get(place).copied().filter(|&near| near > 0)
        }
    }

    static PLACES: OnceLock<Places> = OnceLock::new();
    /// Set once `settle` has run, with places or without.
    static SETTLED: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

    /// The places for `cpus` (in any order) and `workers` workers, started
    /// by a thread on CPU `starter`: None with fewer than two caches, or
    /// more than 256. The places are numbered from the starter's, its
    /// socket's first; worker k is of the place of CPU k + 1 in that
    /// order (one CPU of the starter's place is left for the starter),
    /// around again where there are more workers than CPUs.
    #[cfg(any(target_os = "linux", test))]
    pub(crate) fn assign(cpus: &[Cpu], starter: usize, workers: usize) -> Option<Places> {
        let mut caches: Vec<usize> = cpus.iter().map(|c| c.cache).collect();
        caches.sort_unstable();
        caches.dedup();
        if caches.len() < 2 || caches.len() > 256 || cpus.iter().any(|c| c.cpu >= CPUS) {
            return None;
        }
        let first = cpus.iter().find(|c| c.cpu == starter).unwrap_or(&cpus[0]);
        // The caches in order: the starter's, its socket's others, the rest.
        caches.sort_by_key(|&cache| {
            let socket = cpus.iter().find(|c| c.cache == cache).expect("a cache of some CPU").socket;
            (cache != first.cache, socket != first.socket, socket, cache)
        });
        let place = |cache: usize| caches.iter().position(|&c| c == cache).expect("every CPU's cache is listed");
        let mut order: Vec<(usize, Cpu)> = cpus.iter().map(|&c| (place(c.cache), c)).collect();
        order.sort_by_key(|&(place, c)| (place, c.cpu));
        let words = workers.div_ceil(64).max(1);
        let mut places = Places {
            of_cpu: std::vec![u16::MAX; CPUS].into(),
            cpus: std::vec![[0u64; CPUS / 64]; caches.len()].into(),
            of_worker: (0..workers).map(|k| u8::try_from(order[(k + 1) % order.len()].0).expect("place fits u8")).collect(),
            near: std::vec![std::vec![0u64; words].into_boxed_slice(); caches.len()].into(),
            beside: std::vec![std::vec![0u64; words].into_boxed_slice(); caches.len()].into(),
            count: std::vec![0usize; caches.len()].into(),
        };
        let mut socket_of = std::vec![0usize; caches.len()];
        for &(place, c) in &order {
            places.of_cpu[c.cpu] = u16::try_from(place).expect("place fits u16");
            places.cpus[place][c.cpu / 64] |= 1 << (c.cpu % 64);
            socket_of[place] = c.socket;
        }
        for k in 0..workers {
            let place = places.of_worker[k] as usize;
            places.count[place] += 1;
            for q in 0..caches.len() {
                if q == place {
                    places.near[q][k / 64] |= 1 << (k % 64);
                }
                if socket_of[q] == socket_of[place] {
                    places.beside[q][k / 64] |= 1 << (k % 64);
                }
            }
        }
        Some(places)
    }

    #[cfg(target_os = "linux")]
    pub(super) use linux::*;

    #[cfg(target_os = "linux")]
    mod linux {
        use super::*;

        unsafe extern "C" {
            pub(super) fn sched_getcpu() -> i32;
            fn sched_getaffinity(pid: i32, len: usize, set: *mut Set) -> i32;
            pub(super) fn sched_setaffinity(pid: i32, len: usize, set: *const Set) -> i32;
        }

        /// The CPUs this process may run on, as the system describes them:
        /// None where it does not (a file missing, a call refused).
        pub(super) fn read() -> Option<Vec<Cpu>> {
            #[cfg(test)]
            if let Some(pretended) = test::PRETENDED.get() {
                return Some(pretended.clone());
            }
            let number =
                |cpu: usize, file: &str| std::fs::read_to_string(std::format!("/sys/devices/system/cpu/cpu{cpu}/{file}")).ok()?.trim().parse::<usize>().ok();
            allowed()?
                .into_iter()
                .map(|cpu| Some(Cpu { cpu, cache: number(cpu, "cache/index3/id")?, socket: number(cpu, "topology/physical_package_id")? }))
                .collect()
        }

        /// Parse `Cpus_allowed_list:` from Linux `/proc/*/status` text into a `Set`.
        pub(super) fn allowed_from_status(status: &str) -> Option<Set> {
            status.lines().find_map(|line| line.strip_prefix("Cpus_allowed_list:")).and_then(cpu_set)
        }

        /// Read this thread's CPU mask, falling back to `read_status` (Linux
        /// `/proc/thread-self/status`) when `read_affinity` (`sched_getaffinity`)
        /// is refused by a sandbox (#465).
        pub(super) fn affinity_with(
            read_affinity: impl FnOnce() -> std::io::Result<Set>,
            read_status: impl FnOnce() -> std::io::Result<String>,
        ) -> std::io::Result<Set> {
            match read_affinity() {
                Ok(set) => Ok(set),
                Err(err) => read_status().ok().as_deref().and_then(allowed_from_status).ok_or(err),
            }
        }

        /// Read this thread's CPU mask directly via Linux `sched_getaffinity`.
        pub(super) fn affinity_syscall() -> std::io::Result<Set> {
            let mut allowed: Set = [0; CPUS / 64];
            // Sound: the set is `len` writable bytes.
            if unsafe { sched_getaffinity(0, core::mem::size_of::<Set>(), &mut allowed) } != 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(allowed)
        }

        /// The CPU mask of the calling thread. Falls back to
        /// `/proc/thread-self/status` (`Cpus_allowed_list:`) when a sandbox
        /// refuses `sched_getaffinity` (#465).
        pub(super) fn affinity() -> std::io::Result<Set> {
            affinity_with(affinity_syscall, || std::fs::read_to_string("/proc/thread-self/status"))
        }

        /// Count of CPUs this thread may run on, falling back through `affinity()`
        /// to `/proc/thread-self/status` when `sched_getaffinity` is refused (#465).
        pub(in crate::lanes) fn allowed_cpu_count() -> Option<core::num::NonZeroUsize> {
            let set = affinity().ok()?;
            core::num::NonZeroUsize::new(set.iter().map(|word| word.count_ones() as usize).sum())
        }

        /// Cap `initialize(None)`'s default thread count by the chosen node's
        /// allowed CPUs, or by `allowed()` when no single node is chosen
        /// (preventing oversubscription in Linux sandboxes that refuse
        /// `sched_getaffinity` while exposing `/proc/thread-self/status`, #465).
        pub(in crate::lanes) fn cap_default_threads(available: usize, node: Option<&Node>, allowed: impl FnOnce() -> Option<core::num::NonZeroUsize>) -> usize {
            if let Some(node) = node {
                available.min(node.cpu_count())
            } else if let Some(cpus) = allowed() {
                available.min(cpus.get())
            } else {
                available
            }
        }

        /// The CPUs this thread may run on, in order.
        pub(super) fn allowed() -> Option<Vec<usize>> {
            let allowed = affinity().ok()?;
            Some((0..CPUS).filter(|c| allowed[c / 64] >> (c % 64) & 1 == 1).collect())
        }

        /// A number as the kernel writes one (decimal digits, no sign, no
        /// zero before another digit) that a set has a place for: a CPU's, or
        /// a memory node's (Linux numbers its nodes below 1,024).
        pub(super) fn number(text: &str) -> Option<usize> {
            if text.is_empty() || !text.bytes().all(|byte| byte.is_ascii_digit()) || (text.len() > 1 && text.starts_with('0')) {
                return None;
            }
            text.parse::<usize>().ok().filter(|&number| number < CPUS)
        }

        /// Whether `set` holds `member`.
        pub(super) fn has(set: &Set, member: usize) -> bool {
            set.get(member / 64).is_some_and(|word| word & 1u64.rotate_left(u32::try_from(member).expect("member fits u32")) != 0)
        }

        /// A kernel CPU list, such as `0-3,8,10-11`, in the affinity layout:
        /// None for text that is no such list (each range runs from its
        /// lower end), or that names a CPU past the set's last. No part of
        /// such text is used.
        pub(super) fn cpu_set(list: &str) -> Option<Set> {
            let mut set = [0; CPUS / 64];
            for range in list.trim().split(',') {
                let (first, last) = range.split_once('-').unwrap_or((range, range));
                let (first, last) = (number(first)?, number(last)?);
                if first > last {
                    return None;
                }
                for cpu in first..=last {
                    set[cpu / 64] |= 1u64.rotate_left(u32::try_from(cpu).expect("cpu fits u32"));
                }
            }
            Some(set)
        }

        /// The memory nodes the system lists as online, where it lists more
        /// than one (the kernel's list of them has the form of a CPU list).
        /// None where it has no list, keeps the list from the process (a
        /// sandbox), shows text that is no list, or lists one node: there is
        /// nothing to choose among.
        pub(super) fn online_nodes(online: std::io::Result<String>) -> Option<Set> {
            cpu_set(&online.ok()?).filter(|nodes| nodes.iter().map(|word| word.count_ones()).sum::<u32>() > 1)
        }

        /// The node the pool keeps to, intersected with the initiating
        /// thread's allowed CPUs: that thread's own node, or the node that
        /// holds the most of those CPUs where another holds at least twice
        /// what its own does ([`Node::largest`]). None when there is no additional
        /// restriction to apply.
        ///
        /// Keeping to one node is for speed, and nothing else rests on it. So
        /// it is done where the system allows it and tells what it needs, and
        /// left undone anywhere else: a sandbox may show the list of nodes
        /// and hide the rest of the topology, or refuse the binding, and the
        /// pool then runs on the CPUs the process is allowed.
        #[derive(Clone)]
        pub(in crate::lanes) struct Node(pub(super) Set);

        impl Node {
            pub(in crate::lanes) fn current() -> Option<Self> {
                #[cfg(test)]
                if let Some(pretended) = test::PRETENDED_NODE.get() {
                    return Some(pretended.clone());
                }
                let system = std::path::Path::new("/sys/devices/system");
                // One node, or no list of them: nothing more is read, and the
                // system is asked nothing (as before this could be refused).
                let online = online_nodes(std::fs::read_to_string(system.join("node/online")))?;
                // Sound: sched_getcpu takes no arguments and accesses no caller memory.
                let cpu = usize::try_from(unsafe { sched_getcpu() }).ok()?;
                Self::largest(system, &online, cpu, affinity().ok()?)
            }

            /// The node of `cpu` within the `allowed` CPUs, as the topology
            /// under `system` tells it (`/sys/devices/system`, whose `online`
            /// nodes are more than one; the tests give directories of their
            /// own). None unless all of it agrees: the CPU's directory names
            /// one node, by a number as the kernel writes it; that node is
            /// online; its list of CPUs can be read, and holds this CPU.
            /// What a sandbox shows of a machine need not hang together, and
            /// a wrong node is worse than none.
            pub(super) fn find(system: &std::path::Path, online: &Set, cpu: usize, allowed: Set) -> Option<Self> {
                let cpus = Self::listed(system, Self::named(system, online, cpu)?)?;
                if !has(&cpus, cpu) {
                    return None;
                }
                Self::within(allowed, cpus)
            }

            /// The one node that `cpu`'s own directory names, if it is online.
            fn named(system: &std::path::Path, online: &Set, cpu: usize) -> Option<usize> {
                let mut nodes = std::fs::read_dir(system.join(format!("cpu/cpu{cpu}")))
                    .ok()?
                    .filter_map(|entry| number(entry.ok()?.file_name().to_str()?.strip_prefix("node")?));
                let node = nodes.next()?;
                (nodes.next().is_none() && has(online, node)).then_some(node)
            }

            /// The CPUs that `node`'s own list holds.
            fn listed(system: &std::path::Path, node: usize) -> Option<Set> {
                cpu_set(&std::fs::read_to_string(system.join(format!("node/node{node}/cpulist"))).ok()?)
            }

            /// The CPUs a process is allowed need not lie evenly over the
            /// nodes (cores handed out without regard to them, a set widened
            /// by hand), and the thread that starts the pool may be on the
            /// node that has one of them while the next has sixteen: a pool
            /// kept to the first would have no workers. So the pool leaves
            /// the thread's own node for another that holds at least twice
            /// as many of the allowed CPUs (the most, where several do; of
            /// those alike, the one with the lowest CPU). For less it stays:
            /// the thread that starts the pool is most often the one that
            /// hashes, and its data is near it.
            ///
            /// A node counts only where both of the system's tellings agree
            /// on it: the allowed CPUs whose directories name the node are
            /// the allowed CPUs its list holds, no more and no fewer. That
            /// goes for the thread's own node too: where it fails there,
            /// none is kept to.
            pub(super) fn largest(system: &std::path::Path, online: &Set, cpu: usize, allowed: Set) -> Option<Self> {
                let own = Self::find(system, online, cpu, allowed)?;
                let here = Self::named(system, online, cpu)?;
                // Each node with the allowed CPUs that name it, in the order
                // of their lowest CPUs.
                let mut said: Vec<(usize, Set)> = Vec::new();
                for other in (0..CPUS).filter(|&other| has(&allowed, other)) {
                    let Some(node) = Self::named(system, online, other) else { continue };
                    let at = said.iter().position(|(told, _)| *told == node).unwrap_or_else(|| {
                        said.push((node, [0; CPUS / 64]));
                        said.len() - 1
                    });
                    said[at].1[other / 64] |= 1u64.rotate_left(u32::try_from(other).expect("cpu fits u32"));
                }
                if !said.iter().any(|(node, cpus)| *node == here && *cpus == own.0) {
                    return None;
                }
                let mut best = own.clone();
                for (node, cpus) in said.iter().filter(|(node, _)| *node != here) {
                    let Some(share) = Self::listed(system, *node).and_then(|list| Self::within(allowed, list)) else { continue };
                    if share.0 == *cpus && share.cpu_count() >= 2 * own.cpu_count() && share.cpu_count() > best.cpu_count() {
                        best = share;
                    }
                }
                Some(best)
            }

            pub(super) fn within(allowed: Set, node: Set) -> Option<Self> {
                let mask = Self(core::array::from_fn(|i| allowed[i] & node[i]));
                // A node none of whose CPUs the thread may use is no node to
                // keep to (and would make a pool of no threads).
                if mask.cpu_count() == 0 {
                    return None;
                }
                (mask.0 != allowed).then_some(mask)
            }

            pub(in crate::lanes) fn cpu_count(&self) -> usize {
                self.0.iter().map(|word| word.count_ones() as usize).sum()
            }

            /// Keep the calling thread to the node's CPUs. Where the system
            /// refuses (a sandbox's filter), the thread stays on the CPUs it
            /// has, as a worker does that cannot take its place ([`take`]).
            pub(in crate::lanes) fn bind(&self) {
                // Sound: the set is `len` readable bytes.
                unsafe { sched_setaffinity(0, core::mem::size_of::<Set>(), &self.0) };
            }
        }
    }

    /// The calling thread's place, or an out-of-range index when it has none.
    fn here() -> usize {
        #[cfg(target_os = "linux")]
        if let Some(places) = PLACES.get() {
            // Sound: no arguments, no memory.
            let cpu = unsafe { sched_getcpu() };
            return usize::try_from(cpu).ok().and_then(|c| places.of_cpu.get(c)).map_or(usize::MAX, |&p| p as usize);
        }
        0
    }

    /// Read the machine's caches and give each of the `workers` workers
    /// a place: the first worker's work, once it has started the others
    /// (two files a CPU, 2 ms on a machine of 96). Each worker moves to
    /// its place when it next finds nothing to do (`take`), and every
    /// parked worker is woken once so that it does; until the places are
    /// set, wakes and jobs are as on a machine without them.
    pub(crate) fn settle(workers: usize) {
        #[cfg(target_os = "linux")]
        if let Some(cpus) = read()
            // Sound: no arguments, no memory.
            && let Some(places) = assign(&cpus, usize::try_from(unsafe { sched_getcpu() }).unwrap_or(0), workers)
            && PLACES.set(places).is_ok()
        {
            let places = PLACES.get().expect("just set");
            let park = &pool().park;
            park.set_places(places.near.clone(), places.beside.clone(), here);
            SETTLED.store(true, Ordering::SeqCst);
            park.wake_all();
        }
        let _ = workers;
        SETTLED.store(true, Ordering::SeqCst);
    }

    /// The workers of the calling thread's place, where workers have
    /// places and its place has any.
    pub(crate) fn near_workers() -> Option<usize> {
        PLACES.get()?.near_of(here())
    }

    /// Whether `settle` has run.
    pub(crate) fn settled() -> bool {
        SETTLED.load(Ordering::SeqCst)
    }

    /// Whether the places are settled (true too where there will be
    /// none); if they are, worker `me` moves to its place.
    pub(crate) fn take(me: usize) -> bool {
        if !settled() {
            return false;
        }
        #[cfg(target_os = "linux")]
        if let Some(places) = PLACES.get() {
            let set = &places.cpus[places.of_worker[me] as usize];
            // Sound: the set is `len` readable bytes. A failure leaves
            // the worker where the system puts it.
            unsafe { sched_setaffinity(0, core::mem::size_of::<Set>(), set) };
        }
        let _ = me;
        true
    }

    #[cfg(test)]
    pub(crate) mod test {
        use super::*;

        /// The CPUs a test has the pool read in place of the machine's
        /// (set before the test's first pool call: each test is a process
        /// of its own under nextest).
        #[cfg(target_os = "linux")]
        pub(crate) static PRETENDED: OnceLock<Vec<Cpu>> = OnceLock::new();

        /// A memory node a test has `Node::current()` return in place of
        /// `/sys/devices/system/node` so first-worker and CLI node binding are
        /// verified on single-node machines too (#465).
        #[cfg(target_os = "linux")]
        pub(super) static PRETENDED_NODE: OnceLock<Node> = OnceLock::new();

        /// Snapshot of every `(Kind, class)` cell's `job` counter in this
        /// thread's TLS learner table.
        pub(crate) fn learned_jobs() -> [[u16; CLASSES]; 4] {
            LEARNED.with(|t| core::array::from_fn(|k| core::array::from_fn(|c| t[k][c].get().job)))
        }

        /// Size class index of `len` in the TLS learner table.
        pub(crate) fn size_class(len: usize) -> usize {
            class(len)
        }

        /// Set up a deterministic two-place topology (using `PRETENDED` when at
        /// least 4 CPUs are allowed and affinity binding is permitted), wait
        /// for `settled()` under nextest's outer timeout, and pin the calling
        /// thread to a staffed place so `near_workers()` remains `Some(_)`
        /// without migrating to an unstaffed LLC/NUMA node. Distinguishes
        /// genuine prerequisite skips (non-Linux, `< 4` allowed CPUs,
        /// `EPERM`/`EACCES` on affinity, or no pool workers) from setup
        /// failures once the two-place topology is requested, asserting on the
        /// latter.
        pub(crate) fn init_two_places_and_pin() -> bool {
            #[cfg(target_os = "linux")]
            let requested_two_places = {
                match affinity() {
                    Ok(cur) => {
                        // Sound: `cur` is a live `Set` of `size_of::<Set>()` readable bytes.
                        let rc = unsafe { sched_setaffinity(0, core::mem::size_of::<Set>(), &cur) };
                        if rc == 0 {
                            if let Some(cpus) = allowed()
                                && cpus.len() >= 4
                            {
                                let pretended: Vec<Cpu> = cpus.iter().enumerate().map(|(i, &cpu)| Cpu { cpu, cache: i % 2, socket: 0 }).collect();
                                assert!(PRETENDED.set(pretended).is_ok(), "PRETENDED must be unset in a fresh test process before init_two_places_and_pin");
                                true
                            } else {
                                false
                            }
                        } else {
                            let err = std::io::Error::last_os_error();
                            assert!(
                                matches!(err.kind(), std::io::ErrorKind::PermissionDenied),
                                "unexpected sched_setaffinity error probing affinity support: {err}"
                            );
                            false
                        }
                    }
                    Err(_) => false,
                }
            };
            crate::initialize();
            let has_workers = crate::lanes::pool_has_workers();
            if has_workers {
                while !settled() {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
            }
            #[cfg(target_os = "linux")]
            {
                if requested_two_places && has_workers {
                    let places = PLACES.get().expect("PLACES must be initialized after installing two-place PRETENDED topology");
                    let &place = places.of_worker.first().expect("two-place topology must have at least one staffed worker place");
                    let set = &places.cpus[place as usize];
                    // Sound: `set` is a live `Set` of `size_of::<Set>()` readable bytes.
                    let rc = unsafe { sched_setaffinity(0, core::mem::size_of::<Set>(), set) };
                    assert_eq!(rc, 0, "sched_setaffinity to staffed place failed");
                    assert!(near_workers().is_some(), "pinned caller on staffed place must observe near_workers()");
                    return true;
                }
                if let Some(places) = PLACES.get()
                    && let Some(&place) = places.of_worker.first()
                {
                    let set = &places.cpus[place as usize];
                    // Sound: `set` is a live `Set` of `size_of::<Set>()` readable bytes.
                    if unsafe { sched_setaffinity(0, core::mem::size_of::<Set>(), set) } == 0 {
                        return near_workers().is_some();
                    }
                }
            }
            false
        }

        /// A list of CPUs as the system writes one: "0-3,8,10-11".
        #[cfg(target_os = "linux")]
        fn listed(text: &str) -> Vec<usize> {
            text.trim()
                .split(',')
                .flat_map(|range| {
                    let mut ends = range.split('-').map(|n| n.parse::<usize>().unwrap());
                    let first = ends.next().unwrap();
                    first..=ends.next().unwrap_or(first)
                })
                .collect()
        }

        /// The CPUs this thread may run on, as the system's own list of
        /// them says (on every Linux machine, whatever it says of caches).
        #[test]
        #[cfg(target_os = "linux")]
        fn the_allowed_cpus_are_the_systems_list() {
            let status = std::fs::read_to_string("/proc/thread-self/status").unwrap();
            let list = status.lines().find_map(|line| line.strip_prefix("Cpus_allowed_list:")).unwrap();
            assert_eq!(allowed().unwrap(), listed(list));
            assert!(!allowed().unwrap().is_empty());
        }

        #[test]
        #[cfg(target_os = "linux")]
        fn a_node_keeps_only_the_allowed_members() {
            let allowed = cpu_set("1,3,5,60-68").unwrap();
            let node = Node::within(allowed, cpu_set("0-3,5,62-66").unwrap()).unwrap();
            assert_eq!(bits(&node.0), [1, 3, 5, 62, 63, 64, 65, 66]);
            assert_eq!(node.cpu_count(), 8);
            assert!(Node::within(node.0, cpu_set("0-66").unwrap()).is_none());
            // A node with none of the allowed CPUs is no node to keep to:
            // a pool confined to it would have no thread.
            assert!(Node::within(allowed, cpu_set("0,2,4,6-59").unwrap()).is_none());
        }

        /// A set names every CPU a Linux kernel can have, so a node's list
        /// on the largest machine parses, and the kernel takes a set this
        /// long (it refuses one shorter than its own).
        #[test]
        #[cfg(target_os = "linux")]
        fn a_set_names_the_largest_kernels_cpus() {
            assert_eq!(bits(&cpu_set("0,1024,4095-4096,8191").unwrap()), [0, 1024, 4095, 4096, 8191]);
            let allowed = affinity().unwrap();
            assert!(Node::within(allowed, cpu_set("0-8191").unwrap()).is_none(), "every CPU: no further restriction");
        }

        /// Text that is no list of CPUs, or that names a CPU the set has
        /// no place for, is no set: a caller binds to nothing for it.
        #[test]
        #[cfg(target_os = "linux")]
        fn a_list_that_is_none_gives_no_set() {
            assert_eq!(bits(&cpu_set(" 3,5-6,8-8,8191\n").unwrap()), [3, 5, 6, 8, 8191]);
            let none = [
                "",
                "\n",
                "x",
                "3-",
                "-3",
                "1,,2",
                "0-8192",
                "8192",
                "0-18446744073709551615",
                "1 2",
                "7-3",
                "2,8193-8192",
                "2,7-3",
                "+3",
                "3-+4",
                "0x3",
                "03",
                "0-07",
            ];
            for text in none {
                assert!(cpu_set(text).is_none(), "{text:?}");
            }
        }

        #[test]
        #[cfg(target_os = "linux")]
        fn the_online_nodes_report_distinguishes_uma_and_numa() {
            assert!(online_nodes(Ok("0\n".into())).is_none());
            assert!(online_nodes(Ok("3\n".into())).is_none());
            assert!(online_nodes(Err(std::io::ErrorKind::NotFound.into())).is_none());
            assert_eq!(online_nodes(Ok("0-1\n".into())).map(|nodes| bits(&nodes)), Some(vec![0, 1]));
            assert_eq!(online_nodes(Ok("0,3\n".into())).map(|nodes| bits(&nodes)), Some(vec![0, 3]));
            // A list the process may not read (a sandbox's) is no list,
            // nor is text that is none.
            assert!(online_nodes(Err(std::io::ErrorKind::PermissionDenied.into())).is_none());
            assert!(online_nodes(Ok("".into())).is_none());
            assert!(online_nodes(Ok("garbage\n".into())).is_none());
        }

        /// Private temporary directory (0o700 on Unix) with exclusive file
        /// creation and RAII cleanup, shared across crate test modules.
        #[cfg(any(target_os = "linux", not(shuttle)))]
        pub(crate) struct TempDir(std::path::PathBuf);

        #[cfg(any(target_os = "linux", not(shuttle)))]
        impl TempDir {
            pub(crate) fn new(tag: &str) -> Self {
                static NEXT: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);
                let base = std::env::temp_dir();
                let base = if base.is_absolute() { base } else { std::env::current_dir().unwrap().join(base) };
                let pid = std::process::id();
                for _ in 0..1024 {
                    let id = NEXT.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
                    let path = base.join(format!("blake3-servil-{tag}-{pid}-{id}"));
                    #[cfg(unix)]
                    let created = {
                        use std::os::unix::fs::DirBuilderExt;
                        std::fs::DirBuilder::new().mode(0o700).create(&path)
                    };
                    #[cfg(not(unix))]
                    let created = std::fs::DirBuilder::new().create(&path);
                    match created {
                        Ok(()) => return Self(path),
                        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                        Err(e) => panic!("TempDir::new failed for {}: {e}", path.display()),
                    }
                }
                panic!("TempDir::new exhausted unique directory attempts for {tag}");
            }

            #[allow(dead_code)]
            pub(crate) fn path(&self) -> &std::path::Path {
                &self.0
            }

            #[cfg(not(shuttle))]
            pub(crate) fn create_exclusive(&self, name: &str) -> (std::path::PathBuf, std::fs::File) {
                let path = self.0.join(name);
                let file = std::fs::OpenOptions::new().read(true).write(true).create_new(true).open(&path).unwrap();
                (path, file)
            }
        }

        #[cfg(any(target_os = "linux", not(shuttle)))]
        impl Drop for TempDir {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        /// A node is found only where the system tells all of it, and all
        /// it tells agrees: more than one node online, one node for this
        /// CPU, that node online, and its CPUs, this one among them.
        /// Anything less (what a sandbox may show of a machine) gives no
        /// node, so nothing is bound and the pool runs on the allowed
        /// CPUs. Each case is a directory in the shape of
        /// `/sys/devices/system`, read as `Node::current` reads the
        /// machine's: the list of nodes first.
        #[test]
        #[cfg(target_os = "linux")]
        fn a_node_is_found_only_where_the_system_tells_all_of_it() {
            let root = TempDir::new("node-find");
            // A machine of two nodes: CPUs 0-1 on node 0, CPUs 2-3 on node
            // 1, as `find` reads it for CPU 2; `change` then takes
            // something away.
            let case = |name: &str, change: &dyn Fn(&std::path::Path)| {
                let system = root.path().join(name);
                std::fs::create_dir_all(system.join("cpu/cpu2/node1")).unwrap();
                std::fs::create_dir_all(system.join("cpu/cpu2/cache")).unwrap();
                std::fs::create_dir_all(system.join("node/node0")).unwrap();
                std::fs::create_dir_all(system.join("node/node1")).unwrap();
                std::fs::write(system.join("node/online"), "0-1\n").unwrap();
                std::fs::write(system.join("node/node0/cpulist"), "0-1\n").unwrap();
                std::fs::write(system.join("node/node1/cpulist"), "2-3\n").unwrap();
                change(&system);
                let online = online_nodes(std::fs::read_to_string(system.join("node/online")))?;
                Node::find(&system, &online, 2, cpu_set("0-3").unwrap()).map(|node| bits(&node.0))
            };
            let renamed =
                |to: &'static str| move |system: &std::path::Path| std::fs::rename(system.join("cpu/cpu2/node1"), system.join("cpu/cpu2").join(to)).unwrap();
            assert_eq!(case("whole", &|_| ()), Some(vec![2, 3]));
            assert_eq!(case("one-node", &|system| std::fs::write(system.join("node/online"), "1\n").unwrap()), None);
            assert_eq!(case("no-list-of-nodes", &|system| std::fs::remove_file(system.join("node/online")).unwrap()), None);
            assert_eq!(case("node-not-online", &|system| std::fs::write(system.join("node/online"), "0,4-5\n").unwrap()), None);
            assert_eq!(
                case("cpu-on-two-nodes", &|system| {
                    std::fs::create_dir(system.join("cpu/cpu2/node0")).unwrap();
                    std::fs::write(system.join("node/node0/cpulist"), "0-2\n").unwrap();
                }),
                None
            );
            assert_eq!(case("node-written-with-a-sign", &renamed("node+1")), None);
            assert_eq!(case("node-written-with-a-zero", &renamed("node01")), None);
            assert_eq!(case("cpu-on-no-node", &|system| std::fs::remove_dir(system.join("cpu/cpu2/node1")).unwrap()), None);
            assert_eq!(case("cpu-hidden", &|system| std::fs::remove_dir_all(system.join("cpu")).unwrap()), None);
            assert_eq!(case("node-hidden", &|system| std::fs::remove_dir_all(system.join("node/node1")).unwrap()), None);
            assert_eq!(case("node-of-no-cpus", &|system| std::fs::write(system.join("node/node1/cpulist"), "\n").unwrap()), None);
            assert_eq!(case("node-of-other-cpus", &|system| std::fs::write(system.join("node/node1/cpulist"), "8-9\n").unwrap()), None);
            assert_eq!(case("node-of-every-cpu", &|system| std::fs::write(system.join("node/node1/cpulist"), "0-7\n").unwrap()), None);
            assert_eq!(case("node-past-the-set", &|system| std::fs::write(system.join("node/node1/cpulist"), "2-9000\n").unwrap()), None);
            assert_eq!(case("node-without-this-cpu", &|system| std::fs::write(system.join("node/node1/cpulist"), "0-1,3\n").unwrap()), None);
            assert_eq!(case("node-of-a-list-half-wrong", &|system| std::fs::write(system.join("node/node1/cpulist"), "2-3,7-5\n").unwrap()), None);
        }

        /// The pool keeps to the node that holds the most of the allowed
        /// CPUs, and to the starting thread's own where no other holds
        /// twice as many. Each case is a machine of three nodes of four CPUs, in
        /// the shape of `/sys/devices/system`, with a thread on `cpu`
        /// that may run on `allowed`; `change` takes something away.
        /// Another node is taken only where all of it agrees, as the
        /// thread's own is, and it is read through its allowed CPUs.
        #[test]
        #[cfg(target_os = "linux")]
        fn the_node_that_holds_the_most_allowed_cpus_is_kept_to() {
            let root = TempDir::new("node-largest");
            let case = |name: &str, cpu: usize, allowed: &str, change: &dyn Fn(&std::path::Path)| {
                let system = root.path().join(name);
                for cpu in 0..12 {
                    std::fs::create_dir_all(system.join(format!("cpu/cpu{cpu}/node{}", cpu / 4))).unwrap();
                }
                for node in 0..3 {
                    std::fs::create_dir_all(system.join(format!("node/node{node}"))).unwrap();
                    std::fs::write(system.join(format!("node/node{node}/cpulist")), format!("{}-{}\n", 4 * node, 4 * node + 3)).unwrap();
                }
                std::fs::write(system.join("node/online"), "0-2\n").unwrap();
                change(&system);
                let online = online_nodes(std::fs::read_to_string(system.join("node/online")))?;
                Node::largest(&system, &online, cpu, cpu_set(allowed).unwrap()).map(|node| bits(&node.0))
            };
            let hidden = |cpus: &'static [usize]| {
                move |system: &std::path::Path| cpus.iter().for_each(|cpu| std::fs::remove_dir_all(system.join(format!("cpu/cpu{cpu}"))).unwrap())
            };
            // Every CPU allowed, or as many on each node: the thread's own.
            assert_eq!(case("every-cpu-from-node-0", 0, "0-11", &|_| ()), Some(vec![0, 1, 2, 3]));
            assert_eq!(case("every-cpu-from-node-1", 5, "0-11", &|_| ()), Some(vec![4, 5, 6, 7]));
            assert_eq!(case("as-many-on-each", 4, "0-1,4-5", &|_| ()), Some(vec![4, 5]));
            assert_eq!(case("as-many-on-each-from-the-other", 1, "0-1,4-5", &|_| ()), Some(vec![0, 1]));
            // One CPU here and three there: there, from either side.
            assert_eq!(case("more-on-the-next", 0, "0,4-6", &|_| ()), Some(vec![4, 5, 6]));
            assert_eq!(case("more-on-its-own", 5, "0,4-6", &|_| ()), Some(vec![4, 5, 6]));
            assert_eq!(case("more-on-the-one-before", 9, "1-3,9", &|_| ()), Some(vec![1, 2, 3]));
            // Of the other nodes the one with the most; of two alike, the
            // one with the lowest CPU.
            assert_eq!(case("most-of-three", 0, "0,4-5,8-10", &|_| ()), Some(vec![8, 9, 10]));
            assert_eq!(case("most-of-three-in-the-middle", 0, "0,4-6,8-9", &|_| ()), Some(vec![4, 5, 6]));
            assert_eq!(case("two-alike", 0, "0,5-6,9-10", &|_| ()), Some(vec![5, 6]));
            // All the allowed CPUs on one node: nothing to restrict.
            assert_eq!(case("all-on-its-own", 1, "0-3", &|_| ()), None);
            // The thread's own node untold: none, whatever the others show.
            assert_eq!(case("its-own-untold", 0, "0,4-6", &hidden(&[0])), None);
            // Another node that does not all agree is passed over.
            assert_eq!(case("next-not-online", 0, "0,4-6", &|system| std::fs::write(system.join("node/online"), "0,2\n").unwrap()), Some(vec![0]));
            assert_eq!(case("next-without-its-list", 0, "0,4-6", &|system| std::fs::remove_file(system.join("node/node1/cpulist")).unwrap()), Some(vec![0]));
            assert_eq!(
                case("next-claims-a-cpu-of-this", 0, "0,3-6", &|system| std::fs::write(system.join("node/node1/cpulist"), "3-7\n").unwrap()),
                Some(vec![0, 3])
            );
            assert_eq!(case("next-with-a-cpu-untold", 0, "0,4-6", &hidden(&[4])), Some(vec![0]));
            assert_eq!(
                case("next-claims-a-cpu-of-the-one-after", 0, "0,4,8", &|system| std::fs::write(system.join("node/node1/cpulist"), "4-8\n").unwrap()),
                Some(vec![0])
            );
            // Its own node's two tellings differ: none.
            assert_eq!(
                case("its-own-list-claims-a-cpu-of-the-next", 0, "0,4-6", &|system| std::fs::write(system.join("node/node0/cpulist"), "0-4\n").unwrap()),
                None
            );
            assert_eq!(case("its-own-with-a-cpu-untold", 0, "0-1,4-7", &hidden(&[1])), None);
            // Fewer than twice its own: it stays.
            assert_eq!(case("a-little-more-on-the-next", 0, "0-1,4-6", &|_| ()), Some(vec![0, 1]));
            assert_eq!(case("twice-as-many-on-the-next", 0, "0-1,4-7", &|_| ()), Some(vec![4, 5, 6, 7]));
            // CPU numbers past 63 (a second word of the sets): node 1 as
            // CPUs 64-67.
            let far = |system: &std::path::Path| {
                for cpu in 4..8 {
                    std::fs::remove_dir_all(system.join(format!("cpu/cpu{cpu}"))).unwrap();
                    std::fs::create_dir_all(system.join(format!("cpu/cpu{}/node1", cpu + 60))).unwrap();
                }
                std::fs::write(system.join("node/node1/cpulist"), "64-67\n").unwrap();
            };
            assert_eq!(case("cpus-past-the-first-word", 0, "0,64-66", &far), Some(vec![64, 65, 66]));
            assert_eq!(case("from-a-cpu-past-the-first-word", 65, "0,64-66", &far), Some(vec![64, 65, 66]));
            // It is read through the CPUs the thread may use, not another
            // of its CPUs: not at first, and not after a node was taken.
            assert_eq!(case("next-told-by-a-cpu-not-allowed", 0, "0,5-7", &hidden(&[5, 6, 7])), Some(vec![0]));
            assert_eq!(case("one-after-told-by-a-cpu-not-allowed", 0, "0,4-5,9-11", &hidden(&[9, 10, 11])), Some(vec![4, 5]));
            // A node passed over does not hide the one after it.
            assert_eq!(case("next-untold-and-one-after", 0, "0,4-6,8-9", &hidden(&[4, 5, 6])), Some(vec![8, 9]));
        }

        /// The same on this machine, where it has several nodes, as its
        /// own `/sys/devices/system` tells them: a thread allowed one
        /// CPU of one node and every CPU it has of another keeps to the
        /// other, from whichever it starts on; allowed all of both, it
        /// keeps to the one with more, and to its own where they hold
        /// as many.
        #[test]
        #[cfg(target_os = "linux")]
        fn on_a_machine_of_several_nodes_the_larger_share_is_kept_to() {
            let allowed = affinity().unwrap();
            let shares: Vec<Vec<usize>> = node_masks()
                .iter()
                .map(|node| bits(&core::array::from_fn::<u64, { CPUS / 64 }, _>(|i| node[i] & allowed[i])))
                .filter(|cpus| !cpus.is_empty())
                .collect();
            let [a, b, ..] = shares.as_slice() else { return };
            if b.len() < 2 {
                return;
            }
            let system = std::path::Path::new("/sys/devices/system");
            let online = online_nodes(std::fs::read_to_string(system.join("node/online"))).unwrap();
            let kept = |cpu: usize, cpus: &[&[usize]]| {
                let list = cpus.concat().iter().map(|cpu| cpu.to_string()).collect::<Vec<_>>().join(",");
                Node::largest(system, &online, cpu, cpu_set(&list).unwrap()).map(|node| bits(&node.0))
            };
            assert_eq!(kept(a[0], &[&a[..1], b]), Some(b.clone()), "from the node with one CPU");
            assert_eq!(kept(b[0], &[&a[..1], b]), Some(b.clone()), "from the node with the most");
            // All of both: its own, unless the other holds twice as many.
            assert_eq!(kept(a[0], &[a, b]), Some(if b.len() >= 2 * a.len() { b.clone() } else { a.clone() }));
            assert_eq!(kept(b[0], &[a, b]), Some(if a.len() >= 2 * b.len() { a.clone() } else { b.clone() }));
        }

        /// A binding keeps the calling thread to the node's CPUs; one the
        /// system refuses (here a set of no CPUs, which no kernel takes)
        /// leaves the thread on the CPUs it had, and running. (The first
        /// half needs a thread with a CPU to give up, on a system that
        /// takes a binding at all: a sandbox may refuse every one.)
        #[test]
        #[cfg(target_os = "linux")]
        fn a_binding_holds_and_a_refused_one_leaves_the_thread_as_it_was() {
            std::thread::spawn(|| {
                let before = affinity().unwrap();
                Node([0; CPUS / 64]).bind();
                assert_eq!(affinity().unwrap(), before, "a refused binding changes nothing");
                let cpus = bits(&before);
                // Sound: the set is `len` readable bytes.
                if cpus.len() < 2 || unsafe { sched_setaffinity(0, core::mem::size_of::<Set>(), &before) } != 0 {
                    return;
                }
                let one = cpu_set(&cpus[0].to_string()).unwrap();
                Node(one).bind();
                assert_eq!(affinity().unwrap(), one, "the thread is kept to the node's CPUs");
            })
            .join()
            .unwrap();
        }

        /// Inspect all exposed nodes independently of the code that chooses one.
        #[cfg(target_os = "linux")]
        fn node_masks() -> Vec<Set> {
            let root = std::path::Path::new("/sys/devices/system/node");
            if !root.exists() {
                return Vec::new();
            }
            std::fs::read_dir(root)
                .unwrap()
                .map(|entry| entry.unwrap())
                .filter(|entry| entry.file_name().to_str().and_then(|n| n.strip_prefix("node")).is_some_and(|n| n.parse::<usize>().is_ok()))
                .map(|entry| std::fs::read_to_string(entry.path().join("cpulist")).unwrap())
                .filter(|list| !list.trim().is_empty())
                .map(|list| cpu_set(&list).unwrap())
                .collect()
        }

        #[cfg(target_os = "linux")]
        fn allowed_nodes(nodes: &[Set], mask: &Set) -> usize {
            nodes.iter().filter(|node| node.iter().zip(mask).any(|(n, m)| n & m != 0)).count()
        }

        #[test]
        #[cfg(target_os = "linux")]
        fn allowed_reads_single_nonzero_cpu_mask() {
            let status = std::fs::read_to_string("/proc/thread-self/status").unwrap();
            let list = status.lines().find_map(|line| line.strip_prefix("Cpus_allowed_list:")).unwrap();
            let Some(&target) = listed(list).iter().find(|&&c| c % 64 != 0) else { return };
            std::thread::spawn(move || {
                let mut one: Set = [0; CPUS / 64];
                one[target / 64] = 1u64 << (target % 64);
                // Sound: `one` is `size_of::<Set>()` readable bytes on this stack.
                if unsafe { sched_setaffinity(0, core::mem::size_of::<Set>(), &one) } == 0 {
                    assert_eq!(allowed(), Some(vec![target]));
                } else {
                    let err = std::io::Error::last_os_error();
                    assert_eq!(err.raw_os_error(), Some(libc::EPERM), "unexpected sched_setaffinity error: {err}");
                }
            })
            .join()
            .unwrap();
        }

        #[test]
        #[cfg(target_os = "linux")]
        fn the_pool_stays_on_one_node_without_binding_the_caller() {
            let before = affinity().unwrap();
            let nodes = node_masks();
            let max_node_cpus = nodes
                .iter()
                .map(|cpus| cpus.iter().zip(&before).map(|(node, allowed)| (node & allowed).count_ones() as usize).sum::<usize>())
                .max()
                .unwrap_or(0);
            // Skip when no single allowed node has >= 2 CPUs (e.g., 1 CPU on
            // each of two nodes sizes the default pool to 1 thread with 0
            // workers, #465).
            if std::thread::available_parallelism().map_or(1, |n| n.get()) < 2 || allowed_nodes(&nodes, &before) < 2 || max_node_cpus < 2 {
                return;
            }
            crate::initialize_multithreaded(None);
            let workers = pool().workers() + usize::from(pool().sme2);
            let start = now();
            while !(settled() && all_workers_parked()) {
                assert!(now() - start < std::time::Duration::from_secs(10), "workers finish startup and park");
                std::thread::yield_now();
            }
            assert_eq!(affinity().unwrap(), before, "initialization leaves the caller's mask alone");
            let mut all_workers = [0; CPUS / 64];
            let mut seen = 0;
            for task in std::fs::read_dir("/proc/self/task").unwrap() {
                let path = task.unwrap().path();
                let name = std::fs::read_to_string(path.join("comm")).unwrap();
                if !name.starts_with("blake3-worker-") && name.trim_end() != "blake3-sme2" {
                    continue;
                }
                let status = std::fs::read_to_string(path.join("status")).unwrap();
                let mask = cpu_set(status.lines().find_map(|l| l.strip_prefix("Cpus_allowed_list:")).unwrap()).unwrap();
                for (all, current) in all_workers.iter_mut().zip(mask) {
                    *all |= current;
                }
                seen += 1;
            }
            assert_eq!(seen, workers);
            let fits = nodes.iter().any(|cpus| {
                let on_node = cpus.iter().zip(&all_workers).all(|(node, used)| used & !node == 0);
                let capacity = cpus.iter().zip(&before).map(|(node, allowed)| (node & allowed).count_ones() as usize).sum();
                on_node && pool().threads <= capacity
            });
            assert!(seen > 0 && fits, "the default pool fits an allowed node");
        }

        #[test]
        #[cfg(target_os = "linux")]
        fn affinity_falls_back_to_proc_status_and_caps_default_threads() {
            // 1. Direct syscall success skips reading /proc status entirely.
            let sample = cpu_set("0,2-3").unwrap();
            let direct = affinity_with(|| Ok(sample), || panic!("status fallback must not run when sched_getaffinity succeeds")).unwrap();
            assert_eq!(direct, sample);

            // 2. Sandbox refusal (EPERM) falls back to Cpus_allowed_list in status.
            let fake_status = "Name:\tworker\nCpus_allowed:\t0d\nCpus_allowed_list:\t0,2-3\nMems_allowed_list:\t0\n";
            assert_eq!(allowed_from_status(fake_status), Some(sample));
            assert_eq!(allowed_from_status("Name:\tworker\n"), None);
            assert_eq!(allowed_from_status("Cpus_allowed_list:\tbad\n"), None);
            let from_fake = affinity_with(|| Err(std::io::Error::from_raw_os_error(libc::EPERM)), || Ok(fake_status.to_string())).unwrap();
            assert_eq!(from_fake, sample);

            // 3. Direct sched_getaffinity and /proc/thread-self/status agree
            //    (when the host does not itself refuse sched_getaffinity).
            let from_proc =
                affinity_with(|| Err(std::io::Error::from_raw_os_error(libc::EPERM)), || std::fs::read_to_string("/proc/thread-self/status")).unwrap();
            if let Ok(direct) = affinity_syscall() {
                assert_eq!(direct, from_proc);
            }
            assert_eq!(from_proc, affinity().unwrap());
            assert_eq!(allowed_cpu_count(), core::num::NonZeroUsize::new(allowed().unwrap().len()));

            // 4. When both syscall and status fail, preserve the original error.
            let err =
                affinity_with(|| Err(std::io::Error::from_raw_os_error(libc::EPERM)), || Err(std::io::Error::from_raw_os_error(libc::ENOENT))).unwrap_err();
            assert_eq!(err.raw_os_error(), Some(libc::EPERM));
            let err_missing = affinity_with(|| Err(std::io::Error::from_raw_os_error(libc::ENOSYS)), || Ok("Name:\tx\n".to_string())).unwrap_err();
            assert_eq!(err_missing.raw_os_error(), Some(libc::ENOSYS));

            // 5. Default thread count is capped by node or allowed CPUs without
            //    calling allowed() when a node is already chosen.
            let node2 = Node(cpu_set("0-1").unwrap());
            assert_eq!(cap_default_threads(16, Some(&node2), || panic!("allowed() not needed with node")), 2);
            assert_eq!(cap_default_threads(1, Some(&node2), || panic!("allowed() not needed with node")), 1);
            assert_eq!(cap_default_threads(16, None, || core::num::NonZeroUsize::new(1)), 1);
            assert_eq!(cap_default_threads(2, None, || core::num::NonZeroUsize::new(8)), 2);
            assert_eq!(cap_default_threads(16, None, || None), 16);
        }

        #[test]
        #[cfg(target_os = "linux")]
        fn the_first_worker_binds_every_worker_to_a_pretended_node_without_binding_the_caller() {
            let before = affinity().unwrap();
            let cpus = bits(&before);
            let avail = std::thread::available_parallelism().map_or(1, |n| n.get());
            if cpus.len() < 4 || avail < 2 {
                return;
            }
            // Sound: `before` is `len` readable bytes.
            if unsafe { sched_setaffinity(0, core::mem::size_of::<Set>(), &before) } != 0 {
                let err = std::io::Error::last_os_error();
                if matches!(err.raw_os_error(), Some(libc::EPERM | libc::EACCES)) {
                    return;
                }
                panic!("sched_setaffinity failed unexpectedly: {err}");
            }
            // Choose every other allowed CPU and pretend a single shared L3
            // cache so `places::take` never re-binds workers on multi-L3 hosts:
            // every worker's mask must come from inheriting worker 1's node bind (#465).
            let half_cpus: Vec<usize> = cpus.iter().copied().step_by(2).collect();
            let half_list = half_cpus.iter().map(usize::to_string).collect::<Vec<_>>().join(",");
            let half_mask = cpu_set(&half_list).unwrap();
            assert!(PRETENDED.set(half_cpus.iter().map(|&cpu| Cpu { cpu, cache: 0, socket: 0 }).collect()).is_ok());
            assert!(PRETENDED_NODE.set(Node(half_mask)).is_ok());
            crate::initialize_multithreaded(None);
            let expected_threads = avail.min(half_cpus.len());
            assert_eq!(pool().threads, expected_threads);
            let workers = pool().workers() + usize::from(pool().sme2);
            let start = now();
            while !(settled() && all_workers_parked()) {
                assert!(now() - start < std::time::Duration::from_secs(10), "workers finish startup and park");
                std::thread::yield_now();
            }
            assert_eq!(affinity().unwrap(), before, "initialization leaves the caller's mask alone");
            let mut seen = 0;
            for task in std::fs::read_dir("/proc/self/task").unwrap() {
                let path = task.unwrap().path();
                let name = std::fs::read_to_string(path.join("comm")).unwrap();
                if !name.starts_with("blake3-worker-") && name.trim_end() != "blake3-sme2" {
                    continue;
                }
                let status = std::fs::read_to_string(path.join("status")).unwrap();
                let mask = cpu_set(status.lines().find_map(|l| l.strip_prefix("Cpus_allowed_list:")).unwrap()).unwrap();
                assert_eq!(mask, half_mask, "worker {} did not inherit pretended node mask", name.trim_end());
                seen += 1;
            }
            assert_eq!(seen, workers);
            assert!(seen > 0, "expected at least one bound worker");
        }

        /// The machine as the system describes it, read by `read` and read
        /// again here another way: the CPUs are the ones this process may
        /// run on, each once, and two share a cache exactly when the
        /// system lists each among the other's cache's CPUs.
        #[test]
        #[cfg(target_os = "linux")]
        fn the_machine_is_read_as_the_system_describes_it() {
            let Some(cpus) = read() else {
                assert!(!std::path::Path::new("/sys/devices/system/cpu/cpu0/cache/index3/id").exists(), "the files are there: read() reads them");
                return;
            };
            assert_eq!(cpus.iter().map(|c| c.cpu).collect::<Vec<_>>(), allowed().unwrap());
            let listed = |cpu: usize| -> Vec<usize> {
                let text = std::fs::read_to_string(std::format!("/sys/devices/system/cpu/cpu{cpu}/cache/index3/shared_cpu_list")).unwrap();
                text.trim()
                    .split(',')
                    .flat_map(|range| {
                        let mut ends = range.split('-').map(|n| n.parse::<usize>().unwrap());
                        let first = ends.next().unwrap();
                        first..=ends.next().unwrap_or(first)
                    })
                    .collect()
            };
            for a in &cpus {
                let shared = listed(a.cpu);
                for b in &cpus {
                    assert_eq!(a.cache == b.cache, shared.contains(&b.cpu), "CPUs {} and {}", a.cpu, b.cpu);
                }
                let socket = std::fs::read_to_string(std::format!("/sys/devices/system/cpu/cpu{}/topology/physical_package_id", a.cpu)).unwrap();
                assert_eq!(a.socket, socket.trim().parse::<usize>().unwrap());
            }
        }

        /// On a machine pretended to have two caches (this process's CPUs
        /// in turn, one socket), the pool gives its workers places as
        /// `assign` says, each worker's thread is kept to its place's
        /// CPUs once the pool is at rest, a thread's place is its CPU's,
        /// and a thread learns: its first TRIAL jobs of a kind and size
        /// are every thread's, the next TRIAL its place's alone, a job
        /// from FAR_LEN up is every thread's and teaches nothing, and a
        /// job's cost is its cycle after a job of its kind and class and
        /// its own time after any other. The digests are right whatever
        /// the reach.
        #[test]
        #[cfg(target_os = "linux")]
        fn the_workers_take_their_places_and_a_thread_learns() {
            let Ok(cur) = affinity() else {
                return;
            };
            // Sound: `cur` is a live `Set` of `size_of::<Set>()` readable bytes.
            if unsafe { sched_setaffinity(0, core::mem::size_of::<Set>(), &cur) } != 0 {
                let err = std::io::Error::last_os_error();
                if matches!(err.raw_os_error(), Some(libc::EPERM | libc::EACCES)) {
                    return; // Sandbox refuses CPU binding (#465).
                }
                panic!("sched_setaffinity failed unexpectedly: {err}");
            }
            if let Some(node) = Node::current() {
                node.bind();
            }
            let cpus = allowed().unwrap();
            if cpus.len() < 4 {
                return;
            }
            let pretended: Vec<Cpu> = cpus.iter().enumerate().map(|(i, &cpu)| Cpu { cpu, cache: i % 2, socket: 0 }).collect();
            PRETENDED.set(pretended.clone()).unwrap();
            crate::initialize_multithreaded(None);
            let pool = pool();
            let workers = pool.workers();
            // Settled, and every worker in its place and parked.
            let started = now();
            while !(settled() && pool.park.parked_count() == workers) {
                assert!(now() - started < std::time::Duration::from_secs(5), "the pool settles and rests");
                std::thread::yield_now();
            }
            let places = PLACES.get().expect("two caches: places");
            // The starter was worker 1's thread, on some CPU: assign's
            // answer for each CPU it may have been on has the same counts
            // up to which place is first, and the place sets are the
            // pretended caches'.
            assert_eq!(places.cpus.len(), 2);
            let mut sets: Vec<Vec<usize>> = places.cpus.iter().map(|set| bits(set)).collect();
            sets.sort();
            let mut want: Vec<Vec<usize>> = (0..2).map(|c| pretended.iter().filter(|p| p.cache == c).map(|p| p.cpu).collect()).collect();
            want.sort();
            assert_eq!(sets, want);
            assert_eq!(places.count.iter().sum::<usize>(), workers);
            assert_eq!(places.of_worker.len(), workers);
            // Each worker's thread is kept to its place's CPUs, by the
            // system's own word: as many threads kept to each place's CPUs
            // as the place has workers. (A thread's name is cut at 15
            // characters, so worker 10's reads as worker 1's: the threads
            // are counted, not told apart. A worker moves just before it
            // parks, and one that saw the places settle as it parked goes
            // around once more: the count is awaited.)
            let kept_to = || {
                let mut kept_to = [0usize; 3];
                for task in std::fs::read_dir("/proc/self/task").unwrap() {
                    let task = task.unwrap().path();
                    if !std::fs::read_to_string(task.join("comm")).unwrap().starts_with("blake3-worker-") {
                        continue;
                    }
                    let status = std::fs::read_to_string(task.join("status")).unwrap();
                    let list = status.lines().find_map(|line| line.strip_prefix("Cpus_allowed_list:")).unwrap().trim();
                    let kept: Vec<usize> = list
                        .split(',')
                        .flat_map(|range| {
                            let mut ends = range.split('-').map(|n| n.parse::<usize>().unwrap());
                            let first = ends.next().unwrap();
                            first..=ends.next().unwrap_or(first)
                        })
                        .collect();
                    // Index 2: kept to neither place's CPUs.
                    kept_to[(0..2).find(|&p| kept == bits(&places.cpus[p])).unwrap_or(2)] += 1;
                }
                kept_to
            };
            while kept_to() != [places.count[0], places.count[1], 0] {
                assert!(now() - started < std::time::Duration::from_secs(5), "the workers kept to each place: {:?} of {:?}", kept_to(), places.count);
                std::thread::yield_now();
            }
            let place0_cpus = bits(&places.cpus[0]).len();
            for me in 0..workers {
                assert_eq!(
                    places.of_worker[me] as usize,
                    usize::from(me + 1 >= place0_cpus && me + 1 < cpus.len()),
                    "worker {me}: the starter's place ({place0_cpus} CPUs) first, then the other, then around"
                );
            }
            // At rest and settled: a worker in its place parks, and one
            // not yet in its place would stay up.
            assert!(!stays(true) && stays(false));
            // This thread's place is its CPU's: kept to one CPU of each
            // place in turn, it is in that place and counts its workers.
            for place in 0..2 {
                let cpu = bits(&places.cpus[place])[0];
                let mut one: Set = [0; CPUS / 64];
                one[cpu / 64] |= 1 << (cpu % 64);
                // Sound: the set is `len` readable bytes.
                assert_eq!(unsafe { sched_setaffinity(0, core::mem::size_of::<Set>(), &one) }, 0);
                assert_eq!(here(), place);
                assert_eq!(near_workers(), (places.count[place] > 0).then_some(places.count[place]));
            }
            // Learning, from place 1 (this thread stays on its CPU there),
            // on the tests' clock: every read a millisecond after the last.
            let near = places.count[1];
            assert!(near > 0, "four CPUs or more: place 1 has a worker");
            let all = pool.threads;
            let base = now();
            TEST_CLOCK.with(|c| c.set(Some((base, std::time::Duration::ZERO, std::time::Duration::from_millis(1)))));
            let len = 3 << 20;
            let learned = |kind: Kind, len: usize| LEARNED.with(|l| l[kind as usize][class(len)].get());
            let snapshot_learned = || LEARNED.with(|l| l.each_ref().map(|row| row.each_ref().map(|c| c.get())));
            for job in 0..2 * TRIAL {
                let plan = Plan::new(Kind::Tree, len, all);
                let want_near = job >= TRIAL;
                assert_eq!((plan.threads, plan.near()), (if want_near { near + 1 } else { all }, want_near), "job {job}");
                plan.done();
            }
            // Each job's own time is one step of the clock (1 ms); its
            // cycle, from the last job's end, two (the plan's read and
            // the end's): 2 ms for 3 MiB, 651 ns a KiB.
            assert_eq!(learned(Kind::Tree, len).rate, [651, 651]);
            // The round is all's (the rates are level), and its jobs are
            // not measured before its last MEASURED ahead of the trial.
            for job in 0..ROUND - TRIAL - MEASURED {
                let plan = Plan::new(Kind::Tree, len, all);
                assert_eq!((plan.threads, plan.near()), (all, false), "the round's job {job}");
                plan.done();
            }
            // The first measured: its cycle, 2 ms.
            Plan::new(Kind::Tree, len, all).done();
            assert_eq!(learned(Kind::Tree, len).rate, [651, 651]);
            // After another kind's job (which teaches that kind nothing
            // yet: its first is not measured), a job costs its own time,
            // 1 ms, and so after another class's of its own kind.
            Plan::new(Kind::Each, len, all).done();
            assert_eq!(learned(Kind::Each, len).rate, [0, 0]);
            Plan::new(Kind::Tree, len, all).done();
            assert_eq!(learned(Kind::Tree, len).rate, [325, 651]);
            let mut other_class = learned(Kind::Tree, len);
            other_class.rate[Reach::All as usize] = 651;
            LEARNED.with(|l| l[Kind::Tree as usize][class(len)].set(other_class));
            Plan::new(Kind::Tree, len / 4, all).done();
            Plan::new(Kind::Tree, len, all).done();
            assert_eq!(learned(Kind::Tree, len).rate, [325, 651]);
            // From FAR_LEN up: every thread's, and nothing learned.
            let before = snapshot_learned();
            let plan = Plan::new(Kind::Tree, FAR_LEN, all);
            assert_eq!((plan.threads, plan.near(), plan.learning.is_none()), (all, false, true));
            plan.done();
            assert_eq!(snapshot_learned(), before);
            assert!(Plan::new(Kind::Tree, FAR_LEN - 1, all).learning.is_some());
            // Split Pipeline::batch learns its own kind (Kind::PipelineBatch).
            for job in 0..2 * TRIAL {
                let mut bp = Plan::new(Kind::PipelineBatch, len, all);
                bp.in_flight = 2;
                assert_eq!(bp.near(), job >= TRIAL, "PipelineBatch job {job}");
                bp.done();
            }
            assert_eq!(learned(Kind::PipelineBatch, len).rate, [651, 651]);
            assert!(!Plan::new(Kind::PipelineBatch, FAR_LEN, all).near());
            TEST_CLOCK.with(|c| c.set(None));
            // Real jobs, of both reaches: the digests are right, and a
            // near job asks for no more workers than its place has.
            let input: Vec<crate::throughput::Block> = (0..(2 << 20) / 64).map(|i| crate::throughput::Block([(i * 7) as u8; 64])).collect();
            let bytes = crate::throughput::Block::bytes(&input);
            let want = crate::convenience::hash(bytes);
            let mut nears = 0;
            for _ in 0..2 * TRIAL + ROUND {
                let reach = learned(Kind::Tree, bytes.len()).choose();
                assert_eq!(hash_mt(bytes, crate::Mode::Plain), want);
                if reach == Reach::Near {
                    nears += 1;
                    assert!(WAKES_WANTED.with(|w| w.get()).unwrap() <= near, "a near job wakes its place's workers at most");
                }
            }
            assert!(nears >= 2, "a trial tries near: two jobs at the least, where the second finds it hopeless");
            // M6 control: a mixed collection [256 KiB, 512 KiB, 256 KiB] charges
            // Kind::Each for only the 512 KiB of small items (not the 1 MiB total)
            // and hashes the 512 KiB large item separately under Kind::Tree.
            let small_a = &input[..(256 << 10) / 64];
            let big = &input[(256 << 10) / 64..(768 << 10) / 64];
            let small_b = &input[(768 << 10) / 64..(1024 << 10) / 64];
            let each_before_512k = learned(Kind::Each, 512 << 10);
            let each_before_1m = learned(Kind::Each, 1 << 20);
            let tree_before_512k = learned(Kind::Tree, 512 << 10);
            let mut outs = [[0u8; crate::OUT_LEN]; 3];
            crate::throughput::hash_each_multithreaded(crate::Mode::Plain, &[(small_a, 256 << 10), (big, 512 << 10), (small_b, 256 << 10)], &mut outs);
            assert_eq!(outs[0], *crate::convenience::hash(crate::throughput::Block::bytes(small_a)).as_bytes());
            assert_eq!(outs[1], *crate::convenience::hash(crate::throughput::Block::bytes(big)).as_bytes());
            assert_eq!(outs[2], *crate::convenience::hash(crate::throughput::Block::bytes(small_b)).as_bytes());
            assert_ne!(learned(Kind::Each, 512 << 10), each_before_512k, "Each must charge small_bytes (512 KiB)");
            assert_eq!(learned(Kind::Each, 1 << 20), each_before_1m, "Each must not charge total bytes (1 MiB)");
            assert_ne!(learned(Kind::Tree, 512 << 10), tree_before_512k, "large item must charge Tree (512 KiB)");
        }

        /// A machine of `sockets` sockets, each of `caches` caches of
        /// `cores` cores of two CPUs, numbered as Linux numbers them:
        /// every core's first CPU, then every core's second.
        fn machine(sockets: usize, caches: usize, cores: usize) -> Vec<Cpu> {
            let all = sockets * caches * cores;
            (0..2 * all).map(|cpu| Cpu { cpu, cache: 100 + (cpu % all) / cores, socket: (cpu % all) / (caches * cores) }).collect()
        }

        fn bits(words: &[u64]) -> Vec<usize> {
            (0..64 * words.len()).filter(|k| words[k / 64] >> (k % 64) & 1 == 1).collect()
        }

        /// A thread tries all for TRIAL jobs, then near for TRIAL, each
        /// judged by the fastest of its last MEASURED jobs; then it runs
        /// the faster, judged anew by the fastest of its last MEASURED
        /// jobs before the trial, and the other for the last TRIAL jobs
        /// of each round; a round whose trial changes nothing is followed
        /// by one twice as long, up to ROUND << LONGEST; when the trial
        /// is the faster, the thread follows from the next round, a
        /// round of ROUND again.
        #[test]
        fn a_thread_keeps_the_faster_reach_and_tries_the_other_each_round() {
            let mib = 1 << 20;
            let mut l = Learned::default();
            // What a job of a reach takes: its steady time, ten times
            // that for a reach's first job after the other's, and half as
            // much again for every third job (something else the machine
            // did): neither is to count.
            let (mut last, mut jobs) = (None, 0u32);
            let mut run = |l: &mut Learned, near_nanos: u64, all_nanos: u64| {
                let reach = l.choose();
                let steady = if reach == Reach::Near { near_nanos } else { all_nanos };
                jobs += 1;
                l.record(
                    if last != Some(reach) {
                        10 * steady
                    } else if jobs % 3 == 0 {
                        steady + steady / 2
                    } else {
                        steady
                    },
                    mib,
                );
                last = Some(reach);
                reach
            };
            // Near is nearly twice as fast (all is not hopeless, a job
            // half as slow again included).
            let first: Vec<Reach> = (0..2 * TRIAL).map(|_| run(&mut l, 100_000, 190_000)).collect();
            assert_eq!(first[..TRIAL as usize], [Reach::All; TRIAL as usize]);
            assert_eq!(first[TRIAL as usize..], [Reach::Near; TRIAL as usize]);
            // Nanoseconds a KiB, the fastest of each trial's measured jobs.
            assert_eq!(l.rate, [185, 97]);
            // Rounds of 16, 32, 64, 128, 256 and 256 jobs.
            for round in [16, 32, 64, 128, 256, 256] {
                for job in 0..round {
                    let want = if job < round - TRIAL { Reach::Near } else { Reach::All };
                    assert_eq!(run(&mut l, 100_000, 190_000), want, "a round of {round}, job {job}");
                }
                assert_eq!(l.rate, [185, 97], "the fastest of the measured jobs, each round");
            }
            // Near's rate is measured anew each round, by its last
            // MEASURED jobs before the trial: a round of slower near jobs
            // raises it (and all's trial, slower still, changes nothing).
            for _ in 0..256 {
                run(&mut l, 150_000, 190_000);
            }
            assert_eq!(l.rate, [185, 146]);
            // Now all is the faster by far: this round (256 jobs) is still
            // near's, its trial finds all at 9 a KiB, and the next round is
            // all's, of 16 jobs, then 32. Near is now hopeless (ten times
            // as slow): its trial ends at its first measured job, the
            // second, and the round with it.
            for job in 0..256 {
                let want = if job < 256 - TRIAL { Reach::Near } else { Reach::All };
                assert_eq!(run(&mut l, 100_000, 10_000), want, "job {job}");
            }
            assert_eq!(l.rate, [9, 97]);
            for round in [16, 32] {
                for job in 0..round - TRIAL + 2 {
                    let want = if job < round - TRIAL { Reach::All } else { Reach::Near };
                    assert_eq!(run(&mut l, 100_000, 10_000), want, "a round of {round}, job {job}");
                }
                // Near's one measured job: steady, or half as slow again.
                assert!(l.rate == [9, 97] || l.rate == [9, 146], "{:?}", l.rate);
            }
            // A trial twice as slow is not hopeless (nor is its job half
            // as slow again) and runs whole; its first job, ten times as
            // slow, ends nothing.
            for job in 0..64 {
                let want = if job < 64 - TRIAL { Reach::All } else { Reach::Near };
                assert_eq!(run(&mut l, 19_000, 10_000), want, "a round of 64, job {job}");
            }
            assert_eq!(l.rate, [9, 18]);
            // Hopeless again, round after round: the rounds grow on past
            // 256 jobs, to 4096 and no further, each trial two jobs.
            for round in [128, 256, 512, 1024, 2048, 4096, 4096] {
                for job in 0..round - TRIAL + 2 {
                    let want = if job < round - TRIAL { Reach::All } else { Reach::Near };
                    assert_eq!(run(&mut l, 100_000, 10_000), want, "a round of {round}, job {job}");
                }
            }
            // A trial that loses without being hopeless runs whole, and
            // the round after it is the longest of such rounds, 256.
            for round in [4096, 256, 256] {
                for job in 0..round {
                    let want = if job < round - TRIAL { Reach::All } else { Reach::Near };
                    assert_eq!(run(&mut l, 19_000, 10_000), want, "a round of {round}, job {job}");
                }
            }
            // The rates do not wrap: the longest job, the shortest length.
            let mut l = Learned::default();
            for _ in 0..2 * TRIAL + 2 {
                l.record(u64::MAX, 0);
            }
            assert_eq!(l.rate, [u32::MAX, u32::MAX]);
            assert_eq!(l.choose(), Reach::All, "level: all");
        }

        /// Which jobs are measured, exactly: of each first trial's five
        /// jobs the last four; of a round of 16, its jobs 7 to 10 (the
        /// round's reach, the four before the trial) and 12 to 15 (the
        /// trial's last four), and no other. A measured job counts when
        /// it is the fastest of its four, and the first of the four
        /// forgets what was measured before.
        #[test]
        fn the_measured_jobs_exactly() {
            let mib = 1 << 20;
            // Every job takes 1024 ns a KiB but the one numbered `fast`,
            // which takes 1: the rates after `jobs` jobs.
            let rates = |jobs: usize, fast: usize| {
                let mut l = Learned::default();
                for job in 0..jobs {
                    l.record(if job == fast { 1024 } else { mib as u64 }, mib);
                }
                l.rate
            };
            // The first trials: five jobs of all, then five of near.
            let mut l = Learned::default();
            let mut first = Vec::new();
            for _ in 0..10 {
                first.push(l.choose());
                l.record(1, mib);
            }
            assert_eq!(first, [Reach::All, Reach::All, Reach::All, Reach::All, Reach::All, Reach::Near, Reach::Near, Reach::Near, Reach::Near, Reach::Near]);
            for fast in 0..10 {
                let want = match fast {
                    0 | 5 => [1024, 1024],
                    1..=4 => [1, 1024],
                    _ => [1024, 1],
                };
                assert_eq!(rates(10, fast), want, "the fast job is job {fast}");
            }
            // Level rates: the first round is all's, 16 jobs, numbered
            // from 10: its reach's four measured are 17 to 20, its trial
            // (near's) 21 to 25, of which 22 to 25 are measured.
            for fast in 10..26 {
                let want = match fast {
                    17..=20 => [1, 1024],
                    22..=25 => [1024, 1],
                    _ => [1024, 1024],
                };
                assert_eq!(rates(26, fast), want, "the fast job is job {fast}");
            }
            // The first of the measured forgets the old rate: a fast job
            // in the first trial is forgotten once the round's four are
            // measured, and a fast job in the round's four once the next
            // round's are (32 jobs: its reach's four are its jobs 23 to 26).
            assert_eq!(rates(16, 2), [1, 1024]);
            assert_eq!(rates(17, 2), [1, 1024], "job 16 is not measured");
            assert_eq!(rates(18, 2), [1024, 1024], "job 17 is the first of the round's four");
            // A trial's first measured job forgets that reach's last
            // trial. Near takes 10 a KiB and all 1024, but for all's job 2,
            // which takes 512: the rounds are near's, and the first one's
            // trial of all (jobs 21 to 25) forgets the 512 at job 22.
            let rates_near = |jobs: usize| {
                let mut l = Learned::default();
                for job in 0..jobs {
                    let reach = l.choose();
                    l.record(
                        if reach == Reach::Near {
                            10 * 1024
                        } else if job == 2 {
                            mib as u64 / 2
                        } else {
                            mib as u64
                        },
                        mib,
                    );
                }
                l.rate
            };
            assert_eq!(rates_near(22), [512, 10]);
            assert_eq!(rates_near(23), [1024, 10]);
            // (That round's trial is hopeless beside the fast job's rate,
            // and ends at its first measured job, 22: the next round
            // starts at job 23.)
            assert_eq!(rates(23 + 23, 18), [1, 1024]);
            assert_eq!(rates(23 + 24, 18), [1024, 1024]);
            // A fast job in near's trial makes the next round near's, of
            // 16 jobs again, whose own four (26 + 7 to 10) forget it.
            assert_eq!(rates(26 + 7, 23), [1024, 1]);
            assert_eq!(rates(26 + 8, 23), [1024, 1024]);
            let mut l = Learned::default();
            for job in 0..26 + 16 {
                if job >= 26 {
                    assert_eq!(l.choose(), if job < 26 + 11 { Reach::Near } else { Reach::All }, "job {job}");
                }
                l.record(if job == 23 { 1024 } else { mib as u64 }, mib);
            }
        }

        /// A job's cost for learning: the time since the last such job
        /// ended where that is under CLOSE times the job's own, else the
        /// job's own.
        #[test]
        fn a_jobs_cost_is_its_cycle_where_jobs_follow_closely() {
            let us = std::time::Duration::from_micros;
            assert_eq!(cost(us(100), None, 1), 100_000);
            assert_eq!(cost(us(100), Some(us(150)), 1), 150_000);
            assert_eq!(cost(us(100), Some(us(6399)), 1), 6_399_000);
            assert_eq!(cost(us(100), Some(us(6400)), 1), 100_000, "CLOSE times the job: a gap");
            assert_eq!(cost(us(100), Some(us(5_000_000)), 1), 100_000);
            assert_eq!(cost(us(0), Some(us(0)), 1), 0);
        }

        /// On every system the pool settles (with places or without), and
        /// then a worker in its place parks when nothing waits, and one
        /// not yet placed stays up to take its place.
        #[test]
        fn once_settled_a_placed_worker_parks_and_an_unplaced_one_stays_up() {
            crate::initialize_multithreaded(None);
            if pool().threads == 1 {
                return;
            }
            let started = now();
            while !(settled() && pool().park.parked_count() == pool().workers()) {
                assert!(now() - started < std::time::Duration::from_secs(5), "the pool settles and rests");
                std::thread::yield_now();
            }
            assert!(!stays(true) && stays(false));
        }

        /// The size classes: by the length's highest bit from 512 KiB to
        /// 128 MiB, shorter and longer with the first and the last.
        #[test]
        fn the_size_classes() {
            for (len, want) in [
                (0usize, 0),
                (1, 0),
                (1 << 16, 0),
                ((1 << 17) - 1, 0),
                (1 << 17, 1),
                (1 << 18, 2),
                (1 << 19, 3),
                (1 << 20, 4),
                (3 << 20, 5),
                (1 << 26, 10),
                ((1 << 27) - 1, 10),
                (1 << 27, 11),
                (1 << 30, 11),
                (usize::MAX, 11),
            ] {
                assert_eq!(class(len), want, "len={len}");
            }
        }

        #[test]
        fn pipelined_learning_ignores_stale_reach_and_burst_drains() {
            let mut l = Learned::default();
            for _ in 0..TRIAL {
                assert_eq!(l.choose(), Reach::All);
                l.record_for(Reach::All, 200, 1024);
            }
            assert_eq!(l.choose(), Reach::Near);
            // A stale in-flight All completion after flipping to Near must not
            // advance or corrupt Near's measurement.
            l.record_for(Reach::All, 5, 1024);
            assert_eq!(l.choose(), Reach::Near);
            for _ in 0..TRIAL {
                l.record_for(Reach::Near, 100, 1024);
            }
            assert_eq!(l.choose(), Reach::Near, "Near won (100 < 200 ns/KiB)");

            let mut reuse = Learned::default();
            for _ in 0..TRIAL {
                reuse.record_for(Reach::All, 50, 1024);
            }
            for _ in 0..TRIAL {
                reuse.record_for(Reach::Near, 250, 1024);
            }
            assert_eq!(reuse.choose(), Reach::All, "All won (50 < 250 ns/KiB)");

            let job = std::time::Duration::from_micros(800);
            let burst = std::time::Duration::from_nanos(99_999);
            let edge = std::time::Duration::from_micros(100); // 100 * 2 * 4 == 800
            let steady = std::time::Duration::from_micros(400);
            assert_eq!(cost(job, Some(burst), 2), 800_000, "burst drain falls back to job time");
            assert_eq!(cost(job, Some(edge), 2), 100_000, "exact cycle*in_flight*4 == job is kept");
            assert_eq!(cost(job, Some(steady), 2), 400_000, "steady pipelined cycle is kept");
            assert_eq!(cost(job, Some(burst), 1), 99_999, "sequential in_flight=1 preserves cost");
        }

        /// Where the workers have no places (this machine's tests: none
        /// are set under test), a plan is every thread's and learns
        /// nothing.
        #[test]
        fn without_places_a_plan_is_every_threads() {
            if PLACES.get().is_none() {
                let plan = Plan::new(Kind::Tree, 1 << 20, 7);
                assert_eq!((plan.threads, plan.near(), plan.learning.is_none()), (7, false, true));
                plan.done();
            }
        }

        /// One cache, or none described, has no places: the pool is as it
        /// was. Two have.
        #[test]
        fn one_cache_has_no_places() {
            assert_eq!(assign(&machine(1, 1, 8), 0, 15), None);
            assert!(assign(&machine(1, 2, 8), 0, 31).is_some());
            assert!(assign(&machine(2, 1, 8), 0, 31).is_some());
        }

        /// 2x EPYC 7443 (two sockets of four caches of six cores, 96
        /// CPUs), started on CPU 30 (socket 1, its second cache): the
        /// places are numbered from the starter's cache, its socket's
        /// others next, the other socket's last; a place's CPUs are its
        /// cache's twelve; the first eleven workers share the starter's
        /// place and the others fill the places in order, twelve each;
        /// a place's socket holds four places' workers.
        #[test]
        fn the_places_of_two_sockets_of_four_caches() {
            let cpus = machine(2, 4, 6);
            let p = assign(&cpus, 30, 95).unwrap();
            assert_eq!(p.cpus.len(), 8);
            // CPU 30 is of core 30: socket 1, cache 105 (cores 30..36).
            let place_of = |cpu: usize| p.of_cpu[cpu] as usize;
            assert_eq!(place_of(30), 0);
            assert_eq!(place_of(30 + 48), 0, "the core's second CPU");
            assert_eq!((30..36).chain(78..84).filter(|&c| place_of(c) == 0).count(), 12);
            assert_eq!((0..96).filter(|&c| place_of(c) == 0).count(), 12);
            assert_eq!(bits(&p.cpus[0]), (30..36).chain(78..84).collect::<Vec<_>>());
            // Places 1 to 3: socket 1's other caches; 4 to 7: socket 0's.
            for cpu in 24..48 {
                assert!(place_of(cpu) < 4, "socket 1's CPU {cpu}");
            }
            for cpu in 0..24 {
                assert!(place_of(cpu) >= 4, "socket 0's CPU {cpu}");
            }
            assert_eq!(p.count[..], [11, 12, 12, 12, 12, 12, 12, 12]);
            assert_eq!(bits(&p.near[0]), (0..11).collect::<Vec<_>>());
            assert_eq!(bits(&p.near[1]), (11..23).collect::<Vec<_>>());
            assert_eq!(bits(&p.beside[0]), (0..47).collect::<Vec<_>>());
            assert_eq!(bits(&p.beside[3]), (0..47).collect::<Vec<_>>());
            assert_eq!(bits(&p.beside[4]), (47..95).collect::<Vec<_>>());
            assert_eq!(p.of_worker.len(), 95);
            for k in 0..95 {
                assert!(bits(&p.near[p.of_worker[k] as usize]).contains(&k));
            }
        }

        /// Fewer workers than a place has CPUs all share the starter's
        /// place; more workers than CPUs go around again; a process
        /// confined to some CPUs has places among those alone; a starter
        /// on a CPU that is not listed starts from the first.
        #[test]
        fn few_workers_many_workers_and_a_confined_process() {
            let cpus = machine(2, 4, 6);
            let p = assign(&cpus, 0, 3).unwrap();
            assert_eq!(p.count[..], [3, 0, 0, 0, 0, 0, 0, 0]);
            let p = assign(&cpus, 0, 200).unwrap();
            assert_eq!(p.count.iter().sum::<usize>(), 200);
            assert_eq!(p.count[0], 11 + 12 + 9, "the first place again for workers 95 to 106, and for 191 to 199");
            let confined: Vec<Cpu> = cpus.iter().copied().filter(|c| c.cpu < 12).collect();
            let p = assign(&confined, 7, 11).unwrap();
            assert_eq!(p.cpus.len(), 2);
            assert_eq!(bits(&p.cpus[0]), (6..12).collect::<Vec<_>>());
            assert_eq!(p.count[..], [5, 6]);
            assert_eq!(p.of_cpu[12], u16::MAX, "a CPU outside the worker mask has no place");
            let p = assign(&cpus, 500, 95).unwrap();
            assert_eq!(p.of_cpu[0], 0);
            // A place's workers, where it has any.
            let p = assign(&cpus, 0, 3).unwrap();
            assert_eq!((p.near_of(0), p.near_of(1), p.near_of(7), p.near_of(8)), (Some(3), None, None, None));
            // 256 caches have places; 257 have none, nor has a machine
            // with a CPU numbered past the sets' size.
            let many = |caches: usize| -> Vec<Cpu> { (0..caches).map(|cpu| Cpu { cpu, cache: cpu, socket: 0 }).collect() };
            assert!(assign(&many(256), 0, 7).is_some());
            assert_eq!(assign(&many(257), 0, 7), None);
            let mut far = machine(1, 2, 2);
            far[3].cpu = CPUS - 1;
            assert!(assign(&far, 0, 7).is_some());
            far[3].cpu = CPUS;
            assert_eq!(assign(&far, 0, 7), None);
        }
    }
}

/// The contract's check at every multithreaded call and stream: a call
/// before [`crate::initialize_multithreaded`] panics, in every build. It
/// costs one load and a branch the CPU predicts.
#[inline]
pub(crate) fn require() {
    pool();
}

/// The pool, once [`initialize`] has created it.
static POOL: OnceLock<Pool> = OnceLock::new();

/// Set in a child forked after the pool started its threads (the fork
/// handler, `pthread_atfork`'s child): the child has none of them.
static FORKED: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

#[cfg(unix)]
extern "C" fn mark_forked() {
    FORKED.store(true, Ordering::Relaxed);
}

// Thread-local test override so unit tests running in a real multi-worker
// pool process (`threads > 1`) can verify `pool()`'s rejection path on the
// calling thread without setting process-wide `FORKED` under live workers.
#[cfg(test)]
std::thread_local! {
    static TEST_THREAD_FORKED: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
}

/// Whether `mark_forked` has recorded a post-pool `fork()` in this process.
#[inline]
pub(crate) fn is_forked() -> bool {
    #[cfg(test)]
    if TEST_THREAD_FORKED.with(core::cell::Cell::get) {
        return true;
    }
    FORKED.load(Ordering::Relaxed)
}

/// RAII guard that marks the calling thread as forked for unit tests and
/// clears the override on drop so later cleanup (such as `Pipeline::drop`)
/// runs cleanly in a real multi-worker pool process.
#[cfg(test)]
pub(crate) struct ForkedForTestGuard {
    prev: bool,
}

#[cfg(test)]
impl Drop for ForkedForTestGuard {
    fn drop(&mut self) {
        TEST_THREAD_FORKED.with(|f| f.set(self.prev));
    }
}

/// Mark the calling thread as forked in a normal un-forked test subprocess so
/// panic diagnostics and rejection paths can be verified on a real multi-worker
/// pool without running non-async-signal-safe Rust code after `fork()`.
#[cfg(test)]
pub(crate) fn mark_forked_for_test() -> ForkedForTestGuard {
    let prev = TEST_THREAD_FORKED.with(|f| f.replace(true));
    ForkedForTestGuard { prev }
}

/// A multithreaded call or stream in a forked child: the threads it would
/// use stayed in the parent.
#[cold]
#[inline(never)]
fn forked() -> ! {
    panic!(
        "blake3-servil: this process was forked after initialize_multithreaded started its threads, and a forked child has none: \
         fork before starting threads, or exec in the child and initialize in the new process"
    )
}

/// Whether every worker is parked, and the SME2 thread where there is
/// one: false before the pool exists, and until every one of its threads
/// has started and found nothing to do ([`crate::__private::all_workers_parked`],
/// for tests: the SME2 thread's start, its name freed as it begins, fell
/// inside a test's allocation window when only the workers were waited for).
pub(crate) fn all_workers_parked() -> bool {
    POOL.get().is_some_and(|pool| at_rest(pool.park.parked_count(), pool.workers(), pool.sme2, SME2_PARKED.load(Ordering::SeqCst)))
}

/// Every one of the pool's threads parked: its workers, and its SME2
/// thread if it has one.
fn at_rest(parked: usize, workers: usize, sme2: bool, sme2_parked: bool) -> bool {
    parked == workers && (!sme2 || sme2_parked)
}

/// Whether any thread but a caller takes work: false in a pool of one
/// thread, which starts no worker and no SME2 thread.
pub(crate) fn pool_has_workers() -> bool {
    pool().workers() > 0
}

/// The pool. The caller must have called
/// [`crate::initialize_multithreaded`] before; a call before it panics. The
/// check is the load of the pool, which every call makes anyway.
#[inline]
fn pool() -> &'static Pool {
    match POOL.get() {
        Some(_) if is_forked() => forked(),
        Some(pool) => pool,
        None => no_pool(),
    }
}

/// A multithreaded call before `initialize_multithreaded`: the caller broke
/// the contract. The crate's own unit tests, many small programs in one,
/// initialize here instead.
#[cold]
#[inline(never)]
fn no_pool() -> &'static Pool {
    #[cfg(test)]
    {
        crate::initialize_multithreaded(None);
        POOL.get().expect("initialize_multithreaded created the pool")
    }
    #[cfg(not(test))]
    panic!("blake3-servil: call blake3_servil::initialize_multithreaded(None) once, before any multithreaded call or stream: it starts the threads they use")
}

#[cfg(test)]
std::thread_local! {
    /// How many workers the last job this thread ran asked to wake (None:
    /// it asked for none), for the tests of the wake count (BLAKE3 #219).
    pub(crate) static WAKES_WANTED: core::cell::Cell<Option<usize>> = const { core::cell::Cell::new(None) };
}

impl Pool {
    /// Publish `work` of `pieces` pieces as this thread's job source, take
    /// pieces on this thread until none remain, and return once every
    /// piece is finished, on whichever thread took it. The caller first
    /// hashes pieces `0..own` on the kernels its turn gave it, back to back (the SME2
    /// thread's prefix; the workers' pieces start after it). A caller that
    /// finds no source slot free hashes every piece itself.
    fn run_job(&self, work: Work, pieces: usize, own: usize, threads: usize, near: bool) {
        crate::ran(crate::Ran::Pool);
        #[cfg(test)]
        WAKES_WANTED.with(|w| w.set(None));
        let job = Job { work };
        let source = sources::job_source();
        let slot = source.register();
        // Sound: the caller's frame outlives every access: it waits below,
        // and should it unwind before that (a bug in this crate), the
        // process ends rather than leaving workers reading a gone frame and
        // the next call waiting forever (the guard is forgotten once the
        // wait is over: nothing runs on the normal path).
        let ptr = &job as *const Job as *mut Job<'static>;
        let published = AbortOnUnwind;
        // Sound: `job` stays alive on this stack until `source.wait(target)`
        // returns (guaranteed even on unwind by `end_on_unwind`), and `source`
        // is this thread's exclusive one-shot job source.
        let target = unsafe { source.publish_job(ptr, pieces, own, near) };
        if slot.is_some() {
            // A worker for each piece past the caller's first (none for a
            // job of one past its own: a wake for none is nothing); for a
            // tree, within the wide kernel's thread budget.
            let wanted = (pieces - own - 1).min(threads.saturating_sub(1));
            #[cfg(test)]
            WAKES_WANTED.with(|w| w.set(Some(wanted)));
            if near {
                // The first few; each worker that takes a piece wakes the next.
                let _ = (0..wanted.min(crate::park::FANOUT)).take_while(|_| self.park.wake_one_near()).count();
            } else {
                self.wake_for(wanted);
            }
        }
        for index in 0..own {
            // Sound: the workers' pieces start past these.
            unsafe { job.hash_piece(index, true) };
        }
        source.finished(own);
        while let Some(sources::Item::Pieces(_, index, n)) = source.take() {
            // Sound: this thread took these, so it alone writes their slots.
            for i in index..index + n {
                unsafe { job.hash_piece(i, false) };
            }
            source.finished(n);
        }
        source.wait(target);
        core::mem::forget(published);
        if let Some(slot) = slot {
            sources::Source::unregister(slot);
        }
    }

    /// How a job of `len` bytes of `kind` runs: the threads it is cut
    /// for and wakes, its caller among them. Where the workers have places
    /// that is every thread or the caller's place's alone, whichever this
    /// thread has found faster for such jobs (`places::Learned`).
    fn plan(&self, kind: places::Kind, len: usize) -> places::Plan {
        places::Plan::new(kind, len, self.threads)
    }

    /// Wake workers for `wanted` pieces of new work (crate::park).
    pub(crate) fn wake_for(&self, wanted: usize) {
        self.park.wake_for(wanted);
    }

    /// The pool's workers: every thread but the calling one.
    pub(crate) fn workers(&self) -> usize {
        Self::workers_of(self.threads)
    }

    fn workers_of(threads: usize) -> usize {
        threads - 1
    }

    /// Worker `me`'s loop: the sources' tasks and pieces; spinning a while
    /// when a stream is open (more is coming), else parked, whenever it
    /// finds nothing.
    fn serve(&self, me: usize) -> ! {
        let mut placed = false;
        let mut turn = sources::Turn::default();
        loop {
            if sources::run_one(&mut turn) {
                continue;
            }
            if sources::open() && spin_for_work() {
                continue;
            }
            // With nothing to do, and once: the worker moves to its place,
            // if the first worker has settled the places by now.
            if !placed {
                placed = places::take(me);
            }
            // Park unless work shows (crate::park's handshake); woken, pay
            // the wakes owed before working.
            // (A worker not yet in its place does not park once the places
            // are settled: it sets its parked bit, then looks, and `settle`
            // stores, then wakes the parked, both SeqCst: one sees the
            // other, as with work.)
            if self.park.park_unless(me, || stays(placed)) {
                self.park.pay_owed();
            }
        }
    }
}

/// Whether a worker about to park stays up: work waits, or the places
/// are settled and it is not yet in its own.
fn stays(placed: bool) -> bool {
    sources::visible(false) || (!placed && places::settled())
}

/// How long a worker that finds nothing keeps looking while a stream is
/// open (more is coming) before it parks: 5 us. i7-12700K, against the
/// stream on the earlier pool: none cost small messages 9-12% (a park and
/// a wake at every gap); 20 us cost 22% more CPU time a run for no speed;
/// a cap on how many workers spin did not help.
const SPIN: std::time::Duration = std::time::Duration::from_micros(5);

/// Look for work for up to SPIN: whether some appeared.
fn spin_for_work() -> bool {
    let started = now();
    loop {
        for _ in 0..16 {
            noted(Noted::Poll);
            if sources::visible(false) {
                return true;
            }
            core::hint::spin_loop();
        }
        if spin_ends(now() - started, sources::open) {
            return false;
        }
    }
}

/// Whether a worker's look for work ends, `elapsed` into it: once SPIN has
/// passed, or when no stream is open (asked only before SPIN, as the
/// look's own code would). Its own function so a test holds it
/// whatever the machine's load (#202: with `>=` turned to `<`, a worker
/// preempted past SPIN before its first look spun while the stream stayed
/// open, and the mutant timed out only under load).
#[inline(always)]
fn spin_ends(elapsed: std::time::Duration, open: impl FnOnce() -> bool) -> bool {
    elapsed >= SPIN || !open()
}

/// The workers' work: sources, each a numbered sequence of items that its
/// owner publishes and workers claim. One owner writes `published` (one
/// Release store); workers advance `claimed` by compare-and-swap, only
/// below `published`. Both only count up, across everything a source ever
/// carries, so a stale claim is impossible. A stream's source carries its
/// tasks in a ring (a slot written again only after its task was taken,
/// copied out); a calling thread's carries its one-shot jobs' pieces,
/// numbered on from job to job (job k owns [base, base + pieces)). Sources
/// are never freed (recycled), so a worker may read one after its owner is
/// done with it.
pub(crate) mod sources {
    use super::*;

    /// Sources registered at once. A stream or a job that finds none free
    /// is hashed on its own thread.
    pub(super) const SLOTS: usize = 64;

    static REGISTERED: [AtomicPtr<Source>; SLOTS] = [const { AtomicPtr::new(core::ptr::null_mut()) }; SLOTS];
    static ACTIVE: AtomicU64 = AtomicU64::new(0);
    /// Pipelines open: workers spin a while for more work only when some are.
    static OPEN: Aligned128<AtomicUsize> = Aligned128(AtomicUsize::new(0));

    /// Bit 63 of an action's `arg`: whether the SME2 thread runs it under
    /// the SME2 turn (a subtree of 16 KiB or more) rather than on NEON.
    pub(crate) const ACTION_SME2: u64 = 1 << 63;

    use crate::action_ring::Action;

    #[repr(align(128))]
    pub(crate) struct Source {
        claimed: Aligned128<AtomicUsize>,
        /// A pipeline's actions (`with_actions`), publication `p`'s at
        /// `p % len`; empty for a caller's jobs.
        actions: Box<[Action]>,
        /// Typed runner bound once for action sources (`None` for job sources).
        action_run: Option<unsafe fn(*const (), u64, bool)>,
        /// A caller's current job and its first number; the job stays the
        /// claimed numbers' until `finish.finished` passes them.
        job: AtomicPtr<Job<'static>>,
        base: AtomicUsize,
        /// Whether the current job stays with the workers of its caller's
        /// place (a job under FAR_LEN, where workers have places).
        near: core::sync::atomic::AtomicBool,
        /// What is published and what is finished, and the handshake
        /// between the waiting caller and the worker finishing its last
        /// piece (crate::finish, which Loom checks).
        finish: crate::finish::Finish,
    }

    // `Send` and `Sync` are derived automatically by the compiler because every
    // field of `Source` is atomic, a function pointer, or `Finish` (`Send + Sync`).
    #[cfg(test)]
    const _: fn() = || {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Source>();
    };

    /// What a claim takes: a stream's task, a pipeline's action, or a run
    /// of a job's pieces (`n` from `index`, consecutive).
    pub(crate) enum Item {
        Action { run: unsafe fn(*const (), u64, bool), context: *const (), arg: u64 },
        Pieces(*const Job<'static>, usize, usize),
    }

    impl Source {
        /// A source for a calling thread's one-shot jobs.
        pub(crate) fn new() -> Source {
            Source {
                claimed: Aligned128(AtomicUsize::new(0)),
                actions: Box::new([]),
                action_run: None,
                job: AtomicPtr::new(core::ptr::null_mut()),
                base: AtomicUsize::new(0),
                near: core::sync::atomic::AtomicBool::new(false),
                finish: crate::finish::Finish::new(),
            }
        }

        /// A source with `actions` slots and a fixed `run` handler for a pipeline's items.
        pub(crate) fn with_actions(actions: usize, run: unsafe fn(*const (), u64, bool)) -> Source {
            assert!(actions > 0, "an action source has at least one slot");
            Source { actions: (0..actions).map(|_| Action::empty()).collect(), action_run: Some(run), ..Self::new() }
        }

        #[cfg(test)]
        pub(crate) fn actions_len(&self) -> usize {
            self.actions.len()
        }

        fn carries_tasks(&self) -> bool {
            !self.actions.is_empty()
        }

        /// Register for the workers: the slot, or None when all are taken.
        pub(crate) fn register(&'static self) -> Option<usize> {
            let ptr = self as *const Source as *mut Source;
            let slot = (0..SLOTS).find(|&i| REGISTERED[i].compare_exchange(core::ptr::null_mut(), ptr, Ordering::SeqCst, Ordering::Relaxed).is_ok())?;
            ACTIVE.fetch_or(1 << slot, Ordering::SeqCst);
            Some(slot)
        }

        pub(crate) fn unregister(slot: usize) {
            ACTIVE.fetch_and(!(1 << slot), Ordering::SeqCst);
            REGISTERED[slot].store(core::ptr::null_mut(), Ordering::SeqCst);
        }

        /// Publish one or more pipeline actions in order with one Release
        /// store and one fence, then wake parked workers only where awake
        /// workers fall short of the items waiting.
        ///
        /// # Safety
        ///
        /// This source must be an action source with a single publisher at a
        /// time, and every `(context, arg)` pair published must be safe for the
        /// source's bound runner to invoke once with its `use_sme2` flag.
        pub(crate) unsafe fn publish_actions(&self, context: *const (), args: &[u64], near: bool) {
            crate::action_ring::publish_slice(&self.actions, &self.finish.published, &self.claimed, context, args, near);
            core::sync::atomic::fence(Ordering::SeqCst);
            let pool = pool();
            if pool.sme2 {
                wake_sme2();
            }
            wake_on_publish(&pool.park, self);
        }

        /// Whether the action currently at the head of this source's waiting
        /// ring prefers local-cache speculative wakes.
        pub(crate) fn front_action_near(&self) -> bool {
            let c = self.claimed.load(Ordering::Acquire);
            let p = self.finish.published.load(Ordering::Acquire);
            c < p && self.actions[c % self.actions.len()].near.load(Ordering::Relaxed)
        }

        /// Number of action tickets published to this source so far.
        #[cfg(test)]
        pub(crate) fn published_count(&self) -> usize {
            self.finish.published.load(Ordering::Acquire)
        }

        /// The `near` wake hints written into every action ticket published in
        /// `from..self.published_count()` (head through tail), independent of
        /// whether workers already claimed them.
        #[cfg(test)]
        pub(crate) fn published_nears(&self, from: usize) -> Vec<bool> {
            let p = self.finish.published.load(Ordering::Acquire);
            let cap = self.actions.len();
            assert!(p >= from && p - from <= cap, "published action range exceeds ring capacity");
            (from..p).map(|idx| self.actions[idx % cap].near.load(Ordering::Relaxed)).collect()
        }

        /// Run one unclaimed action from this source on the calling thread,
        /// if any remains.
        pub(crate) fn run_waiting_action(&self) -> bool {
            match self.take() {
                Some(Item::Action { run, context, arg }) => {
                    // Sound: `publish_actions` published live `(context, arg)` valid until completion for `self.action_run`.
                    unsafe { run(context, arg & !ACTION_SME2, false) };
                    true
                }
                Some(_) => unreachable!("an action source carries actions"),
                None => false,
            }
        }

        #[cfg(test)]
        pub(super) fn own_for_test(&self) {
            self.finish.own();
        }

        /// Make `job` the caller's current job, its pieces `0..own` the
        /// caller's own: the number `finished` must reach when it is done.
        ///
        /// # Safety
        ///
        /// This source must be a single-publisher job source, `own <= pieces`,
        /// and `job` (along with all buffers its pieces read/write) must stay
        /// valid until `self.wait(target)` returns.
        pub(crate) unsafe fn publish_job(&self, job: *mut Job<'static>, pieces: usize, own: usize, near: bool) -> usize {
            let base = self.finish.published.load(Ordering::Relaxed);
            // Debug-only: `Source` holds exclusive ownership between sequential jobs.
            debug_assert_eq!(self.finish.finished_count(), base, "the last job is finished");
            let target = base.checked_add(pieces).expect("Source job counter overflow");
            assert!(target < crate::finish::SLEEPING, "Source job counter reached Finish::SLEEPING limit");
            self.near.store(near, Ordering::Relaxed);
            self.job.store(job, Ordering::Relaxed);
            self.base.store(base, Ordering::Relaxed);
            // No worker can claim a number yet (claimed == published), so
            // this store alone moves `claimed` past the caller's own pieces.
            self.claimed.store(base + own, Ordering::Relaxed);
            self.finish.published.store(target, Ordering::Release);
            core::sync::atomic::fence(Ordering::SeqCst);
            target
        }

        /// Claim the next published item, if any.
        pub(crate) fn take(&self) -> Option<Item> {
            if let Some(run) = self.action_run {
                let (_, context, arg) = crate::action_ring::take_one(&self.actions, &self.finish.published, &self.claimed)?;
                return Some(Item::Action { run, context, arg });
            }
            let mut c = self.claimed.load(Ordering::Acquire);
            loop {
                let p = self.finish.published.load(Ordering::Acquire);
                if c >= p {
                    return None;
                }
                let n = Self::run_len(p - c, pool().threads);
                match self.claimed.compare_exchange_weak(c, c + n, Ordering::AcqRel, Ordering::Acquire) {
                    Ok(_) => return Some(Item::Pieces(self.job.load(Ordering::Relaxed), c - self.base.load(Ordering::Relaxed), n)),
                    Err(now) => c = now,
                }
            }
        }

        /// Get the number of pieces one claim takes of `waiting` pieces of a
        /// job shared by `threads` threads: a 2 * threads-th of what waits,
        /// one at least, so runs shrink toward the end (guided
        /// self-scheduling).
        fn run_len(waiting: usize, threads: usize) -> usize {
            (waiting / (2 * threads)).max(1)
        }

        #[cfg(test)]
        pub(crate) fn run_len_for_tests(waiting: usize, threads: usize) -> usize {
            Self::run_len(waiting, threads)
        }

        fn waiting(&self) -> usize {
            self.finish.published.load(Ordering::Acquire).saturating_sub(self.claimed.load(Ordering::Acquire))
        }

        /// Wake a parked worker for a task this stream has published that no
        /// thread has taken: `publish` wakes one for the second task in
        /// waiting, expecting the caller to take a lone one, and a caller
        /// that only collects never does (it waited forever, the workers
        /// asleep: the C API's stream test on an i7-12700K and on GitHub's
        /// 4-CPU runners; Devon Jonte, #99). Always calls `wake_one()` (which
        /// tries the caller's place first and still wakes a remote parked
        /// worker if local workers are busy) so sleeping external executors
        /// always make progress.
        pub(crate) fn wake_for_waiting(&self) {
            let pool = pool();
            if self.waiting() > 0 {
                noted(Noted::WakeTry);
                pool.park.wake_one();
            }
        }

        /// Whether `slot`'s bit is set in ACTIVE, the word the workers scan
        /// (tests).
        #[cfg(test)]
        pub(crate) fn active(slot: usize) -> bool {
            ACTIVE.load(Ordering::SeqCst) & (1 << slot) != 0
        }

        /// Whether `slot` holds a source's pointer (tests).
        #[cfg(test)]
        pub(crate) fn registered(slot: usize) -> bool {
            !REGISTERED[slot].load(Ordering::SeqCst).is_null()
        }

        /// Count `n` of the caller's job's pieces finished (their outputs
        /// written before); the last one wakes a caller parked for it.
        pub(crate) fn finished(&self, n: usize) {
            self.finish.finished(n);
        }

        /// Wait until `finished` reaches `target`: polling for
        /// SPIN_BEFORE_SLEEP, then parked until the worker finishing the
        /// last piece unparks this thread.
        pub(crate) fn wait(&self, target: usize) {
            let started = now();
            let mut yielded = started;
            self.finish.wait(target, || keeps_polling(started, &mut yielded));
        }
    }

    /// One poll of a caller waiting for its pieces: a pause (yielding the
    /// CPU every YIELD_EVERY), and whether to poll on, which it does for
    /// SPIN_BEFORE_SLEEP from `started` before it sleeps.
    fn keeps_polling(started: std::time::Instant, yielded: &mut std::time::Instant) -> bool {
        poll_pause(yielded);
        now() - started < SPIN_BEFORE_SLEEP
    }

    #[cfg(test)]
    pub(crate) fn keeps_polling_for_tests(started: std::time::Instant, yielded: &mut std::time::Instant) -> bool {
        keeps_polling(started, yielded)
    }

    /// Callers' job sources no thread holds.
    static FREE_JOBS: Mutex<std::vec::Vec<&'static Source>> = Mutex::new(std::vec::Vec::new());

    struct Held(&'static Source);

    impl Drop for Held {
        /// A thread's exit gives its source back, never freed.
        fn drop(&mut self) {
            FREE_JOBS.lock().unwrap().push(self.0);
        }
    }

    std::thread_local! {
        static MINE: std::cell::OnceCell<Held> = const { std::cell::OnceCell::new() };
    }

    /// Whether this thread's job-source TLS key is still live (false only
    /// during thread-local destruction after `MINE` has been destroyed).
    pub(crate) fn job_source_available() -> bool {
        MINE.try_with(|_| ()).is_ok()
    }

    /// This thread's source for its one-shot jobs, or `None` during TLS teardown.
    pub(crate) fn try_job_source() -> Option<&'static Source> {
        MINE.try_with(|mine| {
            mine.get_or_init(|| {
                let source = FREE_JOBS.lock().unwrap().pop().unwrap_or_else(|| Box::leak(Box::new(Source::new())));
                source.finish.own();
                Held(source)
            })
            .0
        })
        .ok()
    }

    /// This thread's source for its one-shot jobs.
    pub(crate) fn job_source() -> &'static Source {
        try_job_source().expect("job_source called after TLS destruction")
    }

    pub(crate) fn opened() {
        OPEN.fetch_add(1, Ordering::SeqCst);
    }

    pub(crate) fn closed() {
        OPEN.fetch_sub(1, Ordering::SeqCst);
    }

    pub(crate) fn open() -> bool {
        OPEN.load(Ordering::Relaxed) > 0
    }

    /// The first registered source for which `f` says yes.
    fn find(f: impl FnMut(&'static Source) -> bool) -> bool {
        find_from(0, f).is_some()
    }

    /// The slot of the first registered source for which `f` says yes, in
    /// a walk of the slots from `start` up and then of those below it.
    fn find_from(start: usize, mut f: impl FnMut(&'static Source) -> bool) -> Option<usize> {
        let mut active = ACTIVE.load(Ordering::SeqCst).rotate_right(u32::try_from(start).expect("start fits in u32"));
        while active != 0 {
            let slot = (active.trailing_zeros() as usize + start) % SLOTS;
            active &= active - 1;
            let ptr = REGISTERED[slot].load(Ordering::Acquire);
            // Sound: sources are never freed (they are recycled).
            if !ptr.is_null() && f(unsafe { &*ptr }) {
                return Some(slot);
            }
        }
        None
    }

    /// The items a worker takes lowest slot first before it takes one in
    /// turn ([`run_one`]).
    pub(crate) const TURN: u32 = 16;

    /// A worker's count toward its next turn, and where that turn's walk
    /// begins.
    #[derive(Default)]
    pub(crate) struct Turn {
        taken: u32,
        cursor: u32,
    }

    /// Run one item from any source: whether there was one. The walk
    /// begins at slot 0 every time, so a worker serves the lowest
    /// registered source until it holds no item, then the next: each call
    /// gets the whole pool and finishes soon, and its caller submits the
    /// next; the shares two callers get are fair because a job's pieces
    /// are claimed in microseconds and the next job is published later
    /// (pool_fairness: 1.0-1.1, #213, #215). Serving the sources in turn
    /// instead cost the shared cells 6-16% on an i7-12700K (lent 1 MiB
    /// +15.6% in every one of 64 pairs; #241): each call then waits for
    /// the other's pieces before its last one finishes. When two or more
    /// wait and a worker is parked, this one wakes the next first (the
    /// chain).
    ///
    /// That argument is of calls that end. A Pipeline that streams
    /// publishes its next item before its last is taken, so a source in a
    /// higher slot could wait behind it for as long as it streamed (a
    /// 1 MiB message of a second Pipeline, waited for under an executor
    /// that sleeps: from 9 ms to 8 s on a Ryzen 7 7700X, where alone it
    /// took 50 us; an audit's measurement of November 19). So after every [`TURN`] items a worker
    /// takes one in turn: that walk begins where its last such walk ended,
    /// and goes round. One source alone is served as before, and several
    /// each get a share of every worker that their slot does not decide
    /// (the same message then took about 1 ms).
    pub(crate) fn run_one(turn: &mut Turn) -> bool {
        run_one_from(turn, serve)
    }

    /// [`run_one`]'s walk, with `serve` what is done with the item taken
    /// (the test's way in: a recording `serve`).
    fn run_one_from(turn: &mut Turn, mut serve: impl FnMut(&'static Source, Item)) -> bool {
        let in_turn = turn.taken >= TURN;
        let start = if in_turn { turn.cursor as usize } else { 0 };
        let taken_from = find_from(start, |source| {
            let Some(item) = source.take() else { return false };
            serve(source, item);
            true
        });
        let Some(slot) = taken_from else { return false };
        if in_turn {
            // The slot after this one (after the last, the first: the
            // walk takes its start round).
            *turn = Turn { taken: 0, cursor: u32::try_from(slot + 1).expect("slot + 1 fits in u32") };
        } else {
            turn.taken += 1;
        }
        true
    }

    /// Speculative wake on action publication: at 2+ waiting actions, wakes
    /// via `wake_speculative`; at 1 waiting action on a multi-place topology,
    /// wakes one local worker when the caller's own cache place has zero awake
    /// workers so concurrent callers on separate L3 caches do not serialize
    /// behind a remote worker (BLAKE3 #556).
    fn wake_on_publish(park: &crate::park::Park, source: &Source) {
        let waiting = source.waiting();
        if waiting >= 2 {
            wake_speculative(park, source.front_action_near());
        } else if waiting == 1 {
            park.wake_if_place_asleep();
        }
    }

    /// Speculative publication / worker-chain wake: prefers the waker's own
    /// place when `near` is set without spilling to remote caches; spills
    /// across places when `near` is false. Progress waits (`wake_for_waiting`)
    /// never call this and always call `Park::wake_one()`.
    fn wake_speculative(park: &crate::park::Park, near: bool) {
        noted(Noted::WakeTry);
        if near {
            park.wake_one_near();
        } else {
            park.wake_one();
        }
    }

    /// Hash `item` of `source` on this thread, waking the next worker first
    /// when two or more wait and one is parked.
    fn serve(source: &'static Source, item: Item) {
        if source.waiting() >= 2 {
            let near = match item {
                Item::Action { .. } => source.front_action_near(),
                Item::Pieces(..) => source.near.load(Ordering::Relaxed),
            };
            wake_speculative(&pool().park, near);
        }
        match item {
            Item::Action { run, context, arg } => {
                // Sound: `publish_actions` published live `(context, arg)` valid until completion for this source's runner.
                unsafe { run(context, arg & !ACTION_SME2, false) };
            }
            Item::Pieces(job, index, n) => {
                // Sound: the job lives until its pieces are finished,
                // these among them; this thread alone took them.
                for i in index..index + n {
                    unsafe { (*job).hash_piece(i, false) };
                }
                source.finished(n);
            }
        }
    }

    /// An item from any stream or pipeline (the SME2 thread takes these alone).
    pub(crate) fn take_stream_item() -> Option<Item> {
        let mut found = None;
        find(|source| {
            found = if source.carries_tasks() { source.take() } else { None };
            found.is_some()
        });
        found
    }

    /// Whether any source has work waiting (`streams`: any stream or pipeline).
    pub(crate) fn visible(streams: bool) -> bool {
        find(|source| (!streams || source.carries_tasks()) && source.waiting() > 0)
    }

    #[cfg(test)]
    mod test {
        use super::*;

        /// Unregistering takes a source out of the walk: its slot is
        /// given back. (A leaked slot is a slowdown: after enough streams
        /// every stream hashes on its caller alone.)
        #[test]
        fn test_unregister_gives_the_slot_back() {
            let source: &'static Source = &*Box::leak(Box::new(Source::new()));
            let slot = source.register().expect("a free slot");
            assert!(find(|t| core::ptr::eq(t, source)), "a registered source is reached");
            Source::unregister(slot);
            assert!(!find(|t| core::ptr::eq(t, source)), "an unregistered source is still reached");
        }

        #[test]
        fn test_take_stream_item_claims_from_registered_action_source() {
            crate::initialize_multithreaded(core::num::NonZeroUsize::new(1));
            unsafe fn noop(_: *const (), _: u64, _: bool) {}
            let source: &'static Source = &*Box::leak(Box::new(Source::with_actions(4, noop)));
            let slot = source.register().expect("a free slot");
            unsafe { source.publish_actions(core::ptr::null(), &[77], false) };
            let item = take_stream_item();
            Source::unregister(slot);
            assert!(matches!(item, Some(Item::Action { arg: 77, .. })));
        }

        /// What a worker looks for before it parks: a registered source
        /// with an item published and not yet claimed, any source's for a
        /// worker (visible(false)), a stream's alone for the SME2 thread
        /// (visible(true)). The predicate alone, no thread: its four
        /// survivors under the mutation check had stood as scheduling.
        #[test]
        fn test_visible_sees_a_waiting_item_and_its_kind() {
            // Made-up items (no job, an unwritten ring): safe only because
            // nothing here starts the pool, so no worker takes one (see
            // test_a_worker_serves_the_lowest_source_until_it_is_empty).
            unsafe fn noop(_: *const (), _: u64, _: bool) {}
            let job: &'static Source = &*Box::leak(Box::new(Source::new()));
            let stream: &'static Source = &*Box::leak(Box::new(Source::with_actions(4, noop)));
            let slots = [job.register().expect("a free slot"), stream.register().expect("a free slot")];
            assert!(!visible(false) && !visible(true), "nothing published: nothing visible");
            assert!(!stays(true) && !stays(false), "no work, and no places settled (no pool here): a worker parks");
            job.finish.published.store(1, Ordering::SeqCst);
            assert!(visible(false), "a job's piece waits: a worker sees it");
            assert!(stays(true) && stays(false), "work waits: a worker stays up, in its place or not");
            assert!(!visible(true), "the SME2 thread looks at streams alone");
            job.claimed.store(1, Ordering::SeqCst);
            assert!(!visible(false), "the piece was claimed: nothing waits");
            stream.finish.published.store(1, Ordering::SeqCst);
            assert!(visible(false) && visible(true), "a stream's task waits: both see it");
            for slot in slots {
                Source::unregister(slot);
            }
        }

        /// A thread's exit gives its job source back, and the next thread
        /// to need one takes it: none is leaked per thread (a source that
        /// stayed with its finished thread was one more allocation for
        /// every thread a program ever started).
        #[test]
        fn test_a_finished_threads_source_is_the_next_threads() {
            let first = std::thread::spawn(|| job_source() as *const Source as usize).join().unwrap();
            let second = std::thread::spawn(|| job_source() as *const Source as usize).join().unwrap();
            assert_eq!(first, second, "the second thread takes the source the first gave back");
        }

        /// Publishing past `actions_len()` unclaimed items violates `publish_actions`'s
        /// capacity contract and stops in every build before overwriting an unclaimed slot.
        #[test]
        #[should_panic(expected = "a source's actions hold every item not yet taken")]
        fn a_publication_past_actions_capacity_is_stopped() {
            unsafe fn noop(_: *const (), _: u64, _: bool) {}
            crate::initialize_multithreaded(core::num::NonZeroUsize::new(1));
            let source = Source::with_actions(2, noop);
            unsafe {
                source.publish_actions(core::ptr::null(), &[1, 2], false);
                source.publish_actions(core::ptr::null(), &[3], false);
            }
        }

        #[test]
        #[cfg(not(shuttle))]
        fn action_near_hint_is_per_ticket_across_mixed_publications() {
            unsafe fn noop(_: *const (), _: u64, _: bool) {}
            let _ = pool();
            let source = Source::with_actions(8, noop);
            assert!(!source.front_action_near(), "empty source has no front action");

            // Near batch followed by a far room/group action: earlier near
            // items keep near=true until all of them are claimed, then the
            // trailing far item observes near=false.
            unsafe { source.publish_actions(core::ptr::null(), &[101, 102, 103], true) };
            unsafe { source.publish_actions(core::ptr::null(), &[200], false) };
            assert!(source.front_action_near(), "head 101 stays near after trailing far publish");
            assert!(source.take().is_some());
            assert!(source.front_action_near(), "head 102 stays near");
            assert!(source.take().is_some());
            assert!(source.front_action_near(), "head 103 stays near");
            assert!(source.take().is_some());
            assert!(!source.front_action_near(), "head 200 is far");
            assert!(source.take().is_some());
            assert!(!source.front_action_near(), "drained source is false");

            // Far large batch followed by a near batch: earlier far items keep
            // near=false until drained, then the trailing near item sees true.
            unsafe { source.publish_actions(core::ptr::null(), &[301, 302], false) };
            unsafe { source.publish_actions(core::ptr::null(), &[400], true) };
            assert!(!source.front_action_near(), "head 301 stays far after trailing near publish");
            assert!(source.take().is_some());
            assert!(!source.front_action_near(), "head 302 stays far");
            assert!(source.take().is_some());
            assert!(source.front_action_near(), "head 400 is near");
            assert!(source.take().is_some());
            assert!(!source.front_action_near());

            // Fill a full ring of near=true items and drain all of them so
            // slot `claimed % len` still holds `near == true` from the prior
            // lap: an empty source (`c == p`) must still return false.
            unsafe { source.publish_actions(core::ptr::null(), &[1, 2, 3, 4, 5, 6, 7, 8], true) };
            for _ in 0..8 {
                assert!(source.front_action_near());
                assert!(source.take().is_some());
            }
            assert!(!source.front_action_near(), "drained ring with stale near slot returns false");

            // Behavioral wake test on a synthetic two-place Park where the
            // caller's local place (place 0) has NO parked worker (e.g., busy
            // in an application waker callback) while place 1 has parked
            // workers: speculative near wake leaves remote parked, speculative
            // far wake spills to remote, and a progress wake (`wake_one`)
            // always wakes remote even while the front action is near.
            std::thread_local! {
                static PLACE_HERE: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
            }
            let park = crate::park::test::park_with(4, 4, &[2, 3]);
            // Place 0 = workers {0, 1} (busy), Place 1 = workers {2, 3} (parked).
            park.set_places(
                vec![vec![0b0011u64].into_boxed_slice(), vec![0b1100u64].into_boxed_slice()].into_boxed_slice(),
                vec![vec![0b1111u64].into_boxed_slice(), vec![0b1111u64].into_boxed_slice()].into_boxed_slice(),
                || PLACE_HERE.with(|p| p.get()),
            );
            PLACE_HERE.with(|p| p.set(0));
            unsafe { source.publish_actions(core::ptr::null(), &[1, 2], true) };
            unsafe { source.publish_actions(core::ptr::null(), &[3], false) };
            assert_eq!(park.parked_count(), 2);
            wake_speculative(&park, source.front_action_near());
            assert_eq!(park.parked_count(), 2, "speculative near wake keeps remote workers parked");
            // Progress wake (as wake_for_waiting calls) wakes a remote worker
            // even while the front waiting action is near.
            assert!(park.wake_one(), "progress wake reaches remote worker when local place is busy");
            assert_eq!(park.parked_count(), 1);
            // Claim the two near items; head is now the trailing far item.
            assert!(source.take().is_some() && source.take().is_some());
            assert!(!source.front_action_near());
            wake_speculative(&park, source.front_action_near());
            assert_eq!(park.parked_count(), 0, "speculative far wake spills to remote worker");
            assert!(source.take().is_some());
        }

        #[test]
        #[cfg(not(shuttle))]
        fn wake_on_publish_wakes_asleep_place_at_one_waiting_and_never_at_zero() {
            unsafe fn noop(_: *const (), _: u64, _: bool) {}
            std::thread_local! {
                static PLACE_HERE: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
            }
            let source = Source::with_actions(4, noop);
            let park = crate::park::test::park_with(4, 4, &[2, 3]);
            // Place 0 = {0, 1} (awake), Place 1 = {2, 3} (both parked).
            park.set_places(
                vec![vec![0b0011u64].into_boxed_slice(), vec![0b1100u64].into_boxed_slice()].into_boxed_slice(),
                vec![vec![0b1111u64].into_boxed_slice(), vec![0b1111u64].into_boxed_slice()].into_boxed_slice(),
                || PLACE_HERE.with(|p| p.get()),
            );
            PLACE_HERE.with(|p| p.set(1));
            // Zero waiting: wakes nobody even though place 1 is asleep.
            wake_on_publish(&park, &source);
            assert_eq!(park.parked_count(), 2, "zero waiting must not wake an asleep place");

            // One waiting: wakes exactly one local worker in asleep place 1,
            // and leaves the second local worker parked on re-check.
            unsafe { source.publish_actions(core::ptr::null(), &[1], false) };
            wake_on_publish(&park, &source);
            assert_eq!(park.parked_count(), 1, "one waiting wakes one local worker in an asleep place");
            wake_on_publish(&park, &source);
            assert_eq!(park.parked_count(), 1, "once a local worker is awake, one waiting wakes nobody");

            // Two waiting with far hint: wakes the remaining worker via wake_speculative.
            unsafe { source.publish_actions(core::ptr::null(), &[2], false) };
            wake_on_publish(&park, &source);
            assert_eq!(park.parked_count(), 0, "two waiting triggers speculative wake");
            assert!(source.take().is_some() && source.take().is_some());
        }

        #[test]
        fn actions_len_and_run_waiting_action_execute_queued_action() {
            unsafe fn set_val(ctx: *const (), arg: u64, _: bool) {
                unsafe { (*(ctx as *const AtomicU64)).store(arg, Ordering::SeqCst) };
            }
            let _ = pool();
            let source = Source::with_actions(3, set_val);
            assert_eq!(source.actions_len(), 3);
            assert!(!source.run_waiting_action());
            let flag = AtomicU64::new(0);
            unsafe { source.publish_actions((&flag as *const AtomicU64).cast(), &[42 | ACTION_SME2], false) };
            assert!(source.run_waiting_action());
            assert_eq!(flag.load(Ordering::SeqCst), 42, "ACTION_SME2 bit stripped before running");
            assert!(!source.run_waiting_action());
        }

        /// Unregistering one source leaves the others registered: its bit
        /// alone leaves ACTIVE (a change that cleared every other bit
        /// would strand the rest, unseen by a test of one source).
        #[test]
        fn test_unregister_leaves_the_other_sources_registered() {
            let sources: Vec<&'static Source> = (0..3).map(|_| &*Box::leak(Box::new(Source::new()))).collect();
            let slots: Vec<usize> = sources.iter().map(|s| s.register().expect("a free slot")).collect();
            Source::unregister(slots[1]);
            assert!(!find(|t| core::ptr::eq(t, sources[1])), "the unregistered source is still reached");
            for &i in &[0, 2] {
                assert!(find(|t| core::ptr::eq(t, sources[i])), "source {i} lost its registration with another's");
            }
            for &i in &[0, 2] {
                Source::unregister(slots[i]);
            }
        }

        /// A worker serves the lowest registered source until it holds no
        /// item, then the next: two sources with three items each are
        /// served a, a, a, b, b, b (run_one's own walk, its item recorded,
        /// not run). The order is the pool's by choice (run_one's comment:
        /// serving them in turn cost the shared cells 6-16%, #241), and a
        /// test states it so a change to it is a decision. After TURN
        /// items a worker takes one in turn, whichever slot it is in: the
        /// second half.
        /// The turn goes round past slot 63 to slot 0; with all 64 slots
        /// holding work, 64 turns serve each slot once; and a turn that
        /// is due finds work below its cursor. (A reviewer's test,
        /// anthropic/claude-fable-5.2, November 20: a walk that did not
        /// wrap passed the test below.) The interval is part of what the
        /// Pipeline's documents say.
        #[test]
        fn test_the_turn_goes_round_every_slot() {
            assert_eq!(TURN, 16);
            crate::initialize_multithreaded(core::num::NonZeroUsize::new(1));
            let sources: Vec<&'static Source> = (0..SLOTS).map(|_| &*Box::leak(Box::new(Source::new()))).collect();
            let slots: Vec<usize> = sources.iter().map(|s| s.register().expect("a free slot")).collect();
            assert_eq!(slots, (0..SLOTS).collect::<Vec<_>>());
            assert!(Box::leak(Box::new(Source::new())).register().is_none(), "a 65th source finds no slot");
            let slot_of = |source: &Source| sources.iter().position(|s| core::ptr::eq(*s, source)).unwrap();
            let many = 1 << 20;
            // A claim takes half of what waits: refill before every claim.
            let refill = |which: &[usize]| {
                which.iter().for_each(|&at| sources[at].finish.published.store(sources[at].claimed.load(Ordering::SeqCst) + many, Ordering::SeqCst))
            };
            let mut turn = Turn::default();
            let mut served = Vec::new();
            for _ in 0..7 * (TURN as usize + 1) {
                refill(&[3, 5, 63]);
                assert!(run_one_from(&mut turn, |source, _| served.push(slot_of(source))));
            }
            let in_turn: Vec<usize> = served.iter().copied().skip(TURN as usize).step_by(TURN as usize + 1).collect();
            assert_eq!(in_turn, [3, 5, 63, 3, 5, 63, 3]);
            assert!(served.iter().enumerate().all(|(i, &s)| i % (TURN as usize + 1) == TURN as usize || s == 3));
            let lowest_first = |served: &[usize]| served.iter().enumerate().all(|(i, &s)| i % (TURN as usize + 1) == TURN as usize || s == 0);
            // Every slot with work: 64 turns, each slot once, in order from where the last walk ended.
            served.clear();
            let all: Vec<usize> = (0..SLOTS).collect();
            for _ in 0..64 * (TURN as usize + 1) {
                refill(&all);
                assert!(run_one_from(&mut turn, |source, _| served.push(slot_of(source))));
            }
            let in_turn: Vec<usize> = served.iter().copied().skip(TURN as usize).step_by(TURN as usize + 1).collect();
            assert_eq!(in_turn, (4..64).chain(0..4).collect::<Vec<_>>());
            assert!(lowest_first(&served));
            // Nothing anywhere: a turn that is due finds nothing and preserves
            // both `taken` and `cursor` across the empty walk (#465). When both
            // slot 0 and the slot at `cursor` (slot 4) then become nonempty, the
            // due turn must serve slot 4 rather than resetting to slot 0.
            for s in &sources {
                s.claimed.store(s.finish.published.load(Ordering::SeqCst), Ordering::SeqCst);
            }
            turn.taken = TURN;
            assert!(!run_one_from(&mut turn, |_, _| panic!("nothing to serve")));
            sources[0].finish.published.fetch_add(1, Ordering::SeqCst);
            sources[4].finish.published.fetch_add(1, Ordering::SeqCst);
            assert!(
                run_one_from(&mut turn, |source, _| assert_eq!(slot_of(source), 4)),
                "empty walk must preserve due turn and cursor across competing nonempty sources"
            );
            // Drain slot 0, then verify a due turn still wraps below its cursor.
            assert!(run_one_from(&mut turn, |source, _| assert_eq!(slot_of(source), 0)));
            turn.taken = TURN;
            sources[0].finish.published.fetch_add(1, Ordering::SeqCst);
            assert!(run_one_from(&mut turn, |source, _| assert_eq!(slot_of(source), 0)), "a due turn still finds work below its cursor");
            for slot in slots {
                Source::unregister(slot);
            }
        }

        /// The live worker loop (`Pool::serve`) persists its `Turn` across
        /// iterations: a lower-slot source that continuously republishes work
        /// before emptying cannot starve a higher-slot source (#465).
        #[test]
        #[cfg(not(shuttle))]
        fn test_worker_loop_persists_turn_under_continuous_lower_source() {
            use core::sync::atomic::AtomicBool;
            struct State {
                low: &'static Source,
                publish_lock: std::sync::Mutex<()>,
                stop: AtomicBool,
                low_runs: AtomicU64,
                high_ran: AtomicBool,
            }
            unsafe fn run_low(ctx: *const (), _arg: u64, _use_sme2: bool) {
                // Sound: `ctx` points to a leaked `'static State`.
                let st = unsafe { &*(ctx as *const State) };
                st.low_runs.fetch_add(1, Ordering::Relaxed);
                // Serialize republishing: on SME2 CPUs `blake3-sme2` runs beside
                // worker 0, and `Source::publish_actions` is single-publisher.
                let _guard = st.publish_lock.lock().unwrap();
                if !st.stop.load(Ordering::Acquire) {
                    // Sound: serialized by `publish_lock`; `low` has capacity 4
                    // with at most 3 circulating tickets (1..=3 unclaimed).
                    unsafe { st.low.publish_actions(ctx, &[1], false) };
                }
            }
            unsafe fn run_high(ctx: *const (), _arg: u64, _use_sme2: bool) {
                // Sound: `ctx` points to a leaked `'static State`.
                let st = unsafe { &*(ctx as *const State) };
                st.stop.store(true, Ordering::Release);
                st.high_ran.store(true, Ordering::Release);
            }

            // Two threads (1 caller + 1 ordinary worker, plus `blake3-sme2` on
            // SME2 CPUs): `blake3-sme2` scans from slot 0 without a `Turn`, so
            // while `low` stays continuously nonempty only `Pool::serve`'s
            // persistent `Turn` lets the ordinary worker rotate to `high`.
            crate::initialize_multithreaded(core::num::NonZeroUsize::new(2));
            let low: &'static Source = Box::leak(Box::new(Source::with_actions(4, run_low)));
            let high: &'static Source = Box::leak(Box::new(Source::with_actions(2, run_high)));
            let state: &'static State = Box::leak(Box::new(State {
                low,
                publish_lock: std::sync::Mutex::new(()),
                stop: AtomicBool::new(false),
                low_runs: AtomicU64::new(0),
                high_ran: AtomicBool::new(false),
            }));
            let ctx = (state as *const State).cast::<()>();
            // Seed both sources BEFORE registering them so:
            // (a) no worker can scan past an empty `low` slot and hit `high` on
            //     its first walk without taking a fair turn;
            // (b) initial publication completes before any worker callback can
            //     call `low.publish_actions`, satisfying single-publisher
            //     exclusion literally.
            // 3 circulating tickets keep `low` nonempty even when worker 0 and
            // `blake3-sme2` both hold a callback concurrently.
            // Sound: `run_low` / `run_high` match the action ABI and `ctx` is `'static`.
            unsafe {
                low.publish_actions(ctx, &[1, 2, 3], false);
                high.publish_actions(ctx, &[9], false);
            }
            let low_slot = low.register().expect("low slot");
            let high_slot = high.register().expect("high slot");
            assert!(low_slot < high_slot, "low slot ({low_slot}) must precede high slot ({high_slot})");
            pool().park.wake_one();
            let deadline = now() + std::time::Duration::from_secs(5);
            while !state.high_ran.load(Ordering::Acquire) {
                if now() >= deadline {
                    state.stop.store(true, Ordering::Release);
                    panic!("higher-slot source starved after {} lower-slot runs (worker loop failed to persist Turn)", state.low_runs.load(Ordering::Relaxed));
                }
                std::thread::yield_now();
            }
            // Wait for any final in-flight `low` item to be claimed before unregistering.
            let drain_deadline = now() + std::time::Duration::from_secs(2);
            while low.waiting() > 0 && now() < drain_deadline {
                pool().park.wake_one();
                std::thread::yield_now();
            }
            Source::unregister(high_slot);
            Source::unregister(low_slot);
        }

        #[test]
        fn test_a_worker_serves_the_lowest_source_until_it_is_empty() {
            // A pool of one, so no worker starts: the sources below hold
            // made-up items (no job, no ring), and take() asks the pool its
            // size, which in a test starts the whole pool when there is none.
            // A worker that won one of them dereferenced its null job:
            // SIGSEGV, once, under the mutation check's load (November 6).
            crate::initialize_multithreaded(core::num::NonZeroUsize::new(1));
            let sources: Vec<&'static Source> = (0..2).map(|_| &*Box::leak(Box::new(Source::new()))).collect();
            let slots: Vec<usize> = sources.iter().map(|s| s.register().expect("a free slot")).collect();
            for s in &sources {
                s.finish.published.store(3, Ordering::SeqCst);
            }
            let mut served = Vec::new();
            let mut turn = Turn::default();
            while run_one_from(&mut turn, |source, _| served.push(slots[sources.iter().position(|s| core::ptr::eq(*s, source)).unwrap()])) {}
            let (a, b) = (slots[0], slots[1]);
            assert_eq!(served, [a, a, a, b, b, b], "the lower slot whole, then the higher");
            // An item published to the lower slot meanwhile is served before
            // the higher slot's remaining ones.
            sources[0].finish.published.store(4, Ordering::SeqCst);
            sources[1].finish.published.store(5, Ordering::SeqCst);
            served.clear();
            while run_one_from(&mut turn, |source, _| served.push(slots[sources.iter().position(|s| core::ptr::eq(*s, source)).unwrap()])) {}
            assert_eq!(served, [a, b, b]);
            // A lower source that is never empty (it streams) does not keep
            // the higher ones waiting for ever: after every TURN items the
            // worker takes one in turn, round the sources that hold any.
            let third: &'static Source = Box::leak(Box::new(Source::new()));
            let c = third.register().expect("a free slot");
            let all = [sources[0], sources[1], third];
            let slot_of = |source: &Source| [a, b, c][all.iter().position(|s| core::ptr::eq(*s, source)).unwrap()];
            // A claim takes half of what waits (run_len, in a pool of one
            // thread): enough for every claim below to find some.
            let many = 1 << 62;
            for (source, at) in all.iter().zip([4, 5, 0]) {
                source.finish.published.store(at + many, Ordering::SeqCst);
            }
            let mut turn = Turn::default();
            served.clear();
            for _ in 0..3 * (TURN as usize + 1) {
                assert!(run_one_from(&mut turn, |source, _| served.push(slot_of(source))));
            }
            let lowest = a.min(b).min(c);
            let mut in_turn = Vec::new();
            for (i, &slot) in served.iter().enumerate() {
                if i % (TURN as usize + 1) == TURN as usize {
                    in_turn.push(slot);
                } else {
                    assert_eq!(slot, lowest, "item {i} is the lowest slot's");
                }
            }
            let mut each = [a, b, c];
            each.sort_unstable();
            assert_eq!(in_turn, each, "three turns serve the three sources once each, lowest slot first");
            for slot in [a, b, c] {
                Source::unregister(slot);
            }
        }

        /// `find` reaches every registered source, the last of several
        /// included: a test alone in its process registers one source at
        /// a time, so only a test of several sees the walk past the first.
        #[test]
        fn test_find_reaches_every_registered_source() {
            let sources: Vec<&'static Source> = (0..3).map(|_| &*Box::leak(Box::new(Source::new()))).collect();
            // Registered for the rest of the process, which is this test's.
            for s in &sources {
                s.register().expect("a free slot");
            }
            for (i, s) in sources.iter().enumerate() {
                assert!(find(|t| core::ptr::eq(t, *s)), "find reaches registered source {i} of 3");
            }
        }
    }
}

/// The longest part of a stream's input planned as tasks
/// (a stream's piece): a task is a whole subtree within one part.
pub(crate) const TASK_LEN: usize = 64 * CHUNK_LEN;

/// A gathered group of up to [`MEMBERS`] short messages (or small batches of
/// one message length), hashed side by side via [`Task::run_members`].
pub(crate) struct Task {
    pub(crate) batch: Option<(usize, usize)>,
    pub(crate) members: usize,
    pub(crate) member: [Member; MEMBERS],
}

/// The most short messages (or small batches) one task takes.
pub(crate) const MEMBERS: usize = 64;

/// A short message in a task of several ([`Task::members`]).
#[derive(Clone, Copy)]
pub(crate) struct Member {
    pub(crate) input: *const u8,
    pub(crate) len: usize,
    pub(crate) out: *mut u8,
}

const NO_MEMBER: Member = Member { input: core::ptr::null(), len: 0, out: core::ptr::null_mut() };

// Sound: active prefix entries (`0..members`) carry caller-pinned input/output pointers synchronized by the task's claim/completion barrier; inactive trailing slots (`NO_MEMBER`) hold null pointers and are never dereferenced.
unsafe impl Send for Task {}

impl Task {
    /// An empty task of short messages, or batches of one `(message_len, slot)` shape.
    pub(crate) fn members(batch: Option<(usize, usize)>) -> Task {
        Task { batch, members: 0, member: [NO_MEMBER; MEMBERS] }
    }
}

impl Task {
    /// The members' digests: two or more messages of one length side by side on
    /// the multi-lane kernels (`hash_many`'s, from a table of pointers) where
    /// that length is 1, 2, 4, 8, or 16 whole blocks (64 B to 1 KiB) across all
    /// architectures; any others one at a time.
    ///
    /// # Safety
    ///
    /// `self.members <= MEMBERS`, and for every active member `m` in
    /// `self.member[..self.members]`: `m.input` must be valid for reads of
    /// `m.len` initialized bytes (and for `self.batch = Some((message_len, slot))`,
    /// whole slots of a validated `Prepared` batch — including zero-length
    /// messages padded to `slot = BLOCK_LEN` — with trailing slot bytes zeroed),
    /// and `m.out` must point to non-overlapping writable output space for the
    /// member's digest(s) until completion is published.
    pub(crate) unsafe fn run_members(&self, tree: &TreeHasher) {
        let members = &self.member[..self.members];
        if let Some((message_len, slot)) = self.batch {
            for m in members {
                // Sound: the Pipeline keeps each batch's bytes and digest
                // space in place until the group publishes `completed_epoch`.
                let bytes = unsafe { core::slice::from_raw_parts(m.input, m.len) };
                let count = m.len / slot;
                let digests = unsafe { core::slice::from_raw_parts_mut(m.out as *mut [u8; crate::OUT_LEN], count) };
                // Sound: the Pipeline keeps a validated `Prepared` batch's
                // slots alive until the group publishes `completed_epoch`.
                let part = unsafe { blake3_servil_core::__private::part_from_checked_slots(bytes, message_len, slot) };
                tree.hash_many(&part, digests);
            }
            return;
        }
        let input = |i: usize| {
            let m = members[i];
            // Sound: the submission keeps each member's bytes readable
            // until the task publishes completion.
            unsafe { core::slice::from_raw_parts(m.input, m.len) }
        };
        let output = |i: usize, digest| {
            // Sound: each member has its own output, kept until completion.
            unsafe { members[i].out.cast::<[u8; crate::OUT_LEN]>().write(digest) };
        };
        if members.len() >= 2 && blake3_servil_core::__private::tree_try_hash_group(tree, members.len(), input, output) {
            crate::ran(crate::Ran::EqualMembers);
            return;
        }
        crate::ran(crate::Ran::MemberAlone);
        for i in 0..members.len() {
            output(i, *tree.hash(input(i)).as_bytes());
        }
    }
}

/// The SME2 thread, on CPUs with SME2: it hashes tasks only, on SME2 (the
/// SME unit hashes a 64 KiB piece in 14 us where a NEON worker takes 22,
/// Mac, probe/queue-timeline), under the process's turn so that a caller of
/// hash() elsewhere keeps the unit; without the turn, on NEON. It takes
/// streams' tasks while any wait, and parks as soon as none does; every
/// publish wakes it first.
fn sme2_main() {
    // As for a worker: a panic here ends the process rather than hanging
    // the callers waiting on it.
    let _ = std::panic::catch_unwind(sme2_serve);
    std::process::abort()
}

fn sme2_serve() -> ! {
    assert!(SME2_THREAD.set(std::thread::current()).is_ok(), "one SME2 thread");
    // Prepare the flat-walk scratch before reporting parked, so the
    // first task on this worker allocates nothing.
    #[cfg(target_arch = "aarch64")]
    blake3_servil_core::__private::prepare_sme2_scratch();
    loop {
        if let Some(item) = sources::take_stream_item() {
            match item {
                sources::Item::Action { run, context, arg } => {
                    let sme2 = arg & sources::ACTION_SME2 != 0;
                    // Sound: `publish_actions` published live `(context, arg)` valid until completion for this source's runner.
                    unsafe { run(context, arg & !sources::ACTION_SME2, sme2) };
                }
                sources::Item::Pieces(..) => unreachable!("the SME2 thread takes stream and pipeline items alone"),
            }
            continue;
        }
        // Park as a worker does: the flag, one more look, the token.
        SME2_PARKED.store(true, Ordering::SeqCst);
        core::sync::atomic::fence(Ordering::SeqCst);
        if sources::visible(true) {
            SME2_PARKED.store(false, Ordering::SeqCst);
            continue;
        }
        while SME2_PARKED.load(Ordering::SeqCst) {
            std::thread::park();
        }
    }
}

/// The SME2 thread, and whether it is parked: every publish wakes it first.
static SME2_THREAD: OnceLock<std::thread::Thread> = OnceLock::new();
static SME2_PARKED: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

fn wake_sme2() {
    if SME2_PARKED.swap(false, Ordering::SeqCst) {
        if let Some(thread) = SME2_THREAD.get() {
            thread.unpark();
        }
    }
}

/// For tests that must reach the pool: the call this thread made since
/// `RAN` was cleared went to the pool, or the process has one CPU and no
/// pool. (Each test runs alone in its process, so no other caller holds
/// the pool's CPUs.)
#[cfg(test)]
pub(crate) fn assert_past_the_split(what: &str) {
    let kinds = crate::RAN.with(|r| r.get());
    assert!(pool().threads == 1 || kinds & crate::Ran::Pool as u32 != 0, "{what} went to the pool");
}

fn worker_main(me: usize) {
    // A worker that panicked would die quietly while callers wait for its
    // piece forever (their stacks are the work); the process ends instead,
    // the panic's message printed first by the panic hook.
    let _ = std::panic::catch_unwind(move || {
        let pool = pool();
        pool.park.register(me);
        pool.serve(me)
    });
    std::process::abort()
}

#[cfg(test)]
mod test {
    use super::*;
    /// The pool is at rest when every worker is parked and, where it has
    /// one, its SME2 thread too: a test that waits for the pool waits for
    /// that thread's start as well.
    #[test]
    fn the_pool_at_rest_counts_its_sme2_thread() {
        assert!(at_rest(3, 3, false, false), "no SME2 thread: the workers decide");
        assert!(at_rest(3, 3, true, true));
        assert!(!at_rest(3, 3, true, false), "the SME2 thread is still starting, or at work");
        assert!(!at_rest(2, 3, true, true), "a worker is at work");
        assert!(!at_rest(2, 3, false, false));
    }

    /// A call gives its place among the pool's callers back: alone in its
    /// process, as each test is, the count is zero again after one call
    /// that went to the pool (a place kept would leave the pool "busy" for
    /// later calls, which would then hash alone, right and slower).
    /// Arbitrary CVs isolate the merge's tree shape from chunk hashing:
    /// a cut of a few pieces, and one whose first level holds more
    /// children than one parents call takes (2 x MAX_PARENTS),
    /// one left over to carry up.
    #[test]
    fn test_simd_merge_matches_recursive() {
        // The core's own tests initialize on their first call; a test here says so.
        crate::initialize();
        let key = [93u8; KEY_LEN];
        let context_key = crate::throughput::context_key("parallel merge test");
        for (threads, len) in [(3, MIN_SPLIT_LEN + 1025), (2, (64 << 20) + 1)] {
            let pieces = cut_subtrees(len, threads);
            let mut cvs = vec![[0u8; crate::OUT_LEN]; pieces.len()];
            crate::test::paint_test_input(cvs.as_flattened_mut());
            // Each piece's painted bytes, labelled with the piece's place.
            let (end, whole) = pieces.split_last().unwrap();
            let placed: Vec<ChainingValue> =
                whole.iter().zip(&cvs).map(|(p, bytes)| ChainingValue::at(level_of(p.len as u64), (p.offset / p.len) as u64, *bytes)).collect();
            let last = LastCv::at((end.offset / CHUNK_LEN) as u64, end.len as u64, cvs[whole.len()]);
            let split = pieces.partition_point(|p| p.offset < crate::throughput::left_len(len as u64) as usize);
            for mode in [crate::Mode::Plain, crate::Mode::Keyed(&key), crate::Mode::DeriveKeyWith(&context_key)] {
                let left = subtree_cv(&pieces[..split], &cvs[..split], mode);
                let right = subtree_cv(&pieces[split..], &cvs[split..], mode);
                let want = Hash::from_bytes(crate::test::official::parent(mode, &left, &right, true));
                assert_eq!(want, merge_root(&pieces, &mut placed.clone(), last, &TreeHasher::new(mode), len), "len={len}, threads={threads}");
            }
        }
    }

    #[test]
    fn test_a_caller_gives_its_place_back() {
        let pool = pool();
        let input = std::vec![0x3Cu8; MIN_SPLIT_LEN];
        crate::RAN.with(|r| r.set(0));
        assert_eq!(crate::throughput::hash_multithreaded(crate::Mode::Plain, &crate::test::message(&input), input.len()), crate::convenience::hash(&input));
        assert_past_the_split("the call");
        assert_eq!(pool.callers.load(Ordering::SeqCst), 0, "the caller's place given back");
    }

    /// A caller whose last piece outlasts its polling parks, and the
    /// worker finishing that piece wakes it (the pool's pieces shrink
    /// toward the end, so a job's own wait rarely parks; this one must).
    /// Keep: it detects, by hanging, mutants the clock then stops
    /// (tools/mutants/timeouts-x86_64.txt).
    #[test]
    fn test_a_parked_caller_is_woken_by_the_last_piece() {
        // The pool, and with it the startup self-test, on this thread
        // first: a failure there fails the test here, where on the worker
        // thread below it would end that thread alone and leave the wait
        // waiting forever (a broken build's every mutant hung this test).
        let _ = pool();
        let source: &'static sources::Source = Box::leak(Box::new(sources::Source::new()));
        source.own_for_test();
        // Sound: `source` is an isolated test-only Source never registered in
        // the global pool registry; only our spawned worker thread claims it
        // without dereferencing the null job pointer.
        let target = unsafe { source.publish_job(core::ptr::null_mut(), 1, 0, false) };
        // An unpark this thread received earlier would let one park()
        // return at once and hide a missing wake-up.
        std::thread::park_timeout(core::time::Duration::ZERO);
        let started = std::time::Instant::now();
        // A plain thread: a scope's thread unparks the scope's owner as it
        // ends, which would hide a missing wake-up too.
        let worker = std::thread::spawn(move || {
            std::thread::sleep(10 * SPIN_BEFORE_SLEEP);
            let Some(sources::Item::Pieces(_, _, n)) = source.take() else { panic!("the one piece") };
            assert_eq!(n, 1, "the one piece");
            source.finished(n);
        });
        source.wait(target);
        assert!(started.elapsed() >= 10 * SPIN_BEFORE_SLEEP, "the caller waited for the piece");
        worker.join().unwrap();
    }

    /// Members of one length side by side, against fixed values (official
    /// BLAKE3's digests): the machine's detected and own-core platforms (narrower
    /// x86 ISAs are exercised by the cross-CPU/SDE CI jobs), the three modes,
    /// equal and mixed lengths, unaligned inputs; the slots beside the
    /// outputs untouched.
    /// Keep: it detects, by hanging, mutants the clock then stops
    /// (tools/mutants/timeouts-x86_64.txt).
    #[test]
    fn equal_members_match_the_reference() {
        crate::initialize();
        let own_core_variants: &[bool] = if crate::has_sme2() { &[false, true] } else { &[true] };
        let key = [0x5Au8; crate::KEY_LEN];
        let context = "equal queue members";
        let counts: &[usize] = &[2, 3, 4, 7, 8, 15, 16, 17, 63, MEMBERS];
        let offsets: &[usize] = &[0, 1, 7, 63];
        let api_modes = [crate::Mode::Plain, crate::Mode::Keyed(&key), crate::Mode::DeriveKey(context)];
        let mut golden = crate::test::Golden::new("equal_members");
        for len in [64, 128, 192, 256, 512, 1024] {
            for &count in counts {
                for mixed in [false, true] {
                    for &offset in offsets {
                        let inputs: Vec<Vec<u8>> = (0..count)
                            .map(|m| {
                                let length = if mixed && m % 2 == 1 { len + 1 } else { len };
                                (0..offset + length).map(|i| ((m * 1031 + i) % 251) as u8).collect()
                            })
                            .collect();
                        for (mode, api_mode) in api_modes.iter().copied().enumerate() {
                            let base_tree = TreeHasher::new(api_mode);
                            let expected: Vec<[u8; crate::OUT_LEN]> =
                                inputs.iter().map(|input| *crate::convenience::hash_with(api_mode, &input[offset..]).as_bytes()).collect();
                            golden.add(expected.as_flattened(), || {
                                inputs.iter().flat_map(|input| crate::test::official::hash(api_mode, &input[offset..])).collect()
                            });
                            for &on_this_core in own_core_variants {
                                let tree = if on_this_core { base_tree.clone().on_this_core() } else { base_tree.clone() };
                                let mut out = vec![[0xAA; crate::OUT_LEN]; count + 2];
                                let mut task = Task::members(None);
                                task.members = count;
                                // Every destination from one raw base (Stacked Borrows).
                                let base = out.as_mut_ptr();
                                for m in 0..count {
                                    let out = unsafe { base.add(m + 1) }.cast::<u8>();
                                    task.member[m] = Member { input: inputs[m][offset..].as_ptr(), len: inputs[m].len() - offset, out };
                                }
                                crate::RAN.with(|r| r.set(0));
                                unsafe { task.run_members(&tree) };
                                // Which path (BLAKE3 #219): one length, two
                                // members or more, a power-of-two block length
                                // (64 B to 1 KiB): side by side; else one at a time.
                                let side_by_side = !mixed && count >= 2 && matches!(len, 64 | 128 | 256 | 512 | 1024);
                                let ran = crate::RAN.with(|r| r.get());
                                assert_eq!(
                                    ran & crate::Ran::EqualMembers as u32 != 0,
                                    side_by_side,
                                    "on_this_core={on_this_core}, {count} x {len}, mixed {mixed}: side by side"
                                );
                                assert_eq!(
                                    ran & crate::Ran::MemberAlone as u32 != 0,
                                    !side_by_side,
                                    "on_this_core={on_this_core}, {count} x {len}, mixed {mixed}: one at a time"
                                );
                                assert_eq!(
                                    &out[1..count + 1],
                                    &expected[..],
                                    "on_this_core={on_this_core}, {count} x {len}, mixed {mixed}, offset {offset}, mode {mode}"
                                );
                                assert_eq!(out[0], [0xAA; crate::OUT_LEN]);
                                assert_eq!(out[count + 1], [0xAA; crate::OUT_LEN]);
                            }
                        }
                    }
                }
            }
        }
        golden.check(0xd9842e3410d3c4ae);
    }

    #[test]
    fn test_tree_thread_budget() {
        let enabled = cfg!(all(target_arch = "x86_64", any(target_os = "linux", target_os = "windows")));
        for degree in [1, 8, 16, 32] {
            for (len, available, budget) in [
                (512 * CHUNK_LEN, 48, 4),
                (1024 * CHUNK_LEN, 48, 8),
                (8192 * CHUNK_LEN, 48, 48),
                (1024 * CHUNK_LEN, 2, 2),
                (1024 * CHUNK_LEN, 1, 1),
                (1, 48, 2),
                (MAX_PIECE_LEN, 48, 2),
                (MAX_PIECE_LEN + 1, 48, 2),
                (2 * MAX_PIECE_LEN + 1, 48, 3),
            ] {
                assert_eq!(tree_threads(len, available, degree), if enabled && degree >= 16 { budget } else { available });
            }
        }
    }

    #[test]
    fn test_next_piece_len() {
        assert_eq!(next_piece_len(64 * CHUNK_LEN, 16), MIN_PIECE_LEN);
        assert_eq!(next_piece_len(1 << 20, 16), 64 * CHUNK_LEN);
        assert_eq!(next_piece_len(3 << 20, 16), 128 * CHUNK_LEN, "192 KiB caps at the longest piece");
        assert_eq!(next_piece_len(1 << 30, 16), MAX_PIECE_LEN);
        assert_eq!(next_piece_len((3 << 20) / 4, 16), 32 * CHUNK_LEN, "48 KiB rounds down to 32 KiB");
        for remaining in [MIN_PIECE_LEN + 1, 100_000, 1 << 20, (3 << 20) + 5, 1 << 27] {
            for threads in [2, 3, 16, 64] {
                let piece = next_piece_len(remaining, threads);
                assert!(piece.is_power_of_two() && piece >= MIN_PIECE_LEN && piece <= MAX_PIECE_LEN);
            }
        }
    }

    /// Pieces as (offset, len) from runs of equal lengths: `(count, len)`
    /// each, tiling from zero.
    fn tiling(runs: &[(usize, usize)]) -> Vec<Piece> {
        let mut pieces = Vec::new();
        let mut offset = 0;
        for &(count, len) in runs {
            for _ in 0..count {
                pieces.push(Piece { offset, len });
                offset += len;
            }
        }
        pieces
    }

    /// The exact cut of a batch's messages (BLAKE3 #219: a mutant that
    /// moves the cut gives another valid tiling, which the shape tests
    /// above accept; the cut itself is the rule). Each case is derived by
    /// hand from next_piece_len: a piece is the largest power of two at
    /// or below a thread's share of the bytes left, within 8 KiB and
    /// 128 KiB, in messages, one at least.
    #[test]
    fn test_cut_messages_exactly() {
        const K: usize = 1024;
        // 1000 messages of 64 B over 16 threads: 64000 B / 16 = 4000 B,
        // below 8 KiB, so every piece wants 8 KiB = 128 messages; 7 of
        // them take 896, and the 104 left are one piece.
        assert_eq!(cut_messages_vec(1000, 64, 16), tiling(&[(7, 128), (1, 104)]));
        // 16 messages in 4 KiB slots over 2 threads: 64 KiB / 2 = 32 KiB
        // = 8 messages; then 32 KiB / 2 = 16 KiB = 4; then 16 KiB / 2 = 8
        // KiB = 2; then 8 KiB / 2 = 4 KiB, raised to 8 KiB = 2.
        assert_eq!(cut_messages_vec(16, 4 * K, 2), tiling(&[(1, 8), (1, 4), (2, 2)]));
        // 3 messages in 100000 B slots over 4 threads: 300000 / 4 = 75000
        // rounds down to 65536, under one message, so one message a piece.
        assert_eq!(cut_messages_vec(3, 100_000, 4), tiling(&[(3, 1)]));
        // Empty messages take a slot of one byte: 5 B / 16 raised to 8 KiB
        // = 8192 messages, all five in one piece.
        assert_eq!(cut_messages_vec(5, 0, 16), tiling(&[(1, 5)]));
        // 262144 messages of 64 B over 20 threads: 16 MiB / 20 = 838 KiB,
        // capped at 128 KiB = 2048 messages, while a share is 128 KiB or
        // more, so down to 2560 KiB left: 109 pieces (108 take 13824 KiB;
        // 2560 / 20 = 128 KiB is one more); then 2432 KiB / 20 = 121 KiB
        // rounds to 64 KiB = 1024 messages; ...; the last pieces at 8 KiB
        // = 128 messages, until none is left.
        let cut = cut_messages_vec(262_144, 64, 20);
        assert_eq!(cut[0], Piece { offset: 0, len: 2048 });
        assert_eq!(cut[108], Piece { offset: 108 * 2048, len: 2048 });
        assert_eq!(cut[109], Piece { offset: 109 * 2048, len: 1024 });
        assert_eq!(cut.last(), Some(&Piece { offset: 262_144 - 128, len: 128 }));
        assert_eq!(cut.iter().map(|p| p.len).sum::<usize>(), 262_144);
    }

    /// The exact cut of a long input without a prefix (every x86 call; the
    /// turn gives SME2 to none there) and with one (the SME2 thread's
    /// share, computable on every machine): derived by hand as
    /// test_cut_messages_exactly's are, a piece never longer than the one
    /// before it and the last whatever is left.
    #[test]
    fn test_cut_with_prefix_exactly() {
        const K: usize = 1024;
        // 24 KiB over 2 threads: 12 KiB a share rounds to 8 KiB; three
        // pieces, the last the 8 KiB left.
        assert_eq!(cut_with_prefix_vec(24 * K, 2, 0), (tiling(&[(3, 8 * K)]), 0));
        // 1 MiB over 2 threads: 512 KiB a share, capped at 128 KiB, seven
        // times (896 KiB); 128 KiB left: 64 KiB; then 32, 16, 8; 8 KiB
        // left is the last piece.
        assert_eq!(cut_with_prefix_vec(1 << 20, 2, 0), (tiling(&[(7, 128 * K), (1, 64 * K), (1, 32 * K), (1, 16 * K), (2, 8 * K)]), 0));
        // 4 MiB over 4 threads with the SME2 share: sme2_prefix(4 MiB, 4) =
        // 4194304 / 281 * 100 = 1492600 B. The first piece after it would
        // be 128 KiB (2701704 / 4 = 675426, capped), so the prefix rounds
        // down to 11 x 128 KiB = 1441792 B, cut into whole subtrees of at
        // most 1 MiB: 1 MiB, 256 KiB, 128 KiB (own = 3). Then 2752512 B
        // over 4: 128 KiB pieces while a share is 128 KiB or more (18 of
        // them, to 384 KiB left), then 64 KiB x3 (to 192 KiB), 32 KiB x3
        // (to 96 KiB), 16 KiB x3 (to 48 KiB), 8 KiB x5 (to 8 KiB), and
        // the 8 KiB left.
        let prefix = sme2_prefix(4 << 20, 4);
        assert_eq!(prefix, 1_492_600);
        assert_eq!(
            cut_with_prefix_vec(4 << 20, 4, prefix),
            (tiling(&[(1, 1024 * K), (1, 256 * K), (1, 128 * K), (18, 128 * K), (3, 64 * K), (3, 32 * K), (3, 16 * K), (6, 8 * K)]), 3)
        );
        // 2 MiB over 16 threads with the SME2 share, 207800 B: the first
        // piece after it is 64 KiB (1889352 / 16 = 118084), so the prefix
        // rounds down to 3 x 64 KiB = 196608 B, cut 128 KiB and 64 KiB
        // (own = 2). Then 1900544 B over 16: 64 KiB pieces while a share is
        // 64 KiB or more (14, to 960 KiB left), 32 KiB x15 (to 480 KiB),
        // 16 KiB x15 (to 240 KiB), 8 KiB x29 (to 8 KiB), and the 8 KiB left.
        let prefix = sme2_prefix(2 << 20, 16);
        assert_eq!(prefix, 207_800);
        assert_eq!(cut_with_prefix_vec(2 << 20, 16, prefix), (tiling(&[(1, 128 * K), (1, 64 * K), (14, 64 * K), (15, 32 * K), (15, 16 * K), (30, 8 * K)]), 2));
    }

    /// The SME2 thread's share, exactly: len / (100 + (threads - 1) *
    /// 10000 / 165) * 100 in integers, and nothing below 128 KiB.
    #[test]
    fn test_sme2_prefix_exactly() {
        // 64 MiB over 2 threads: 67108864 / 160 = 419430, x100.
        assert_eq!(sme2_prefix(64 << 20, 2), 41_943_000);
        // 4 MiB over 4: 4194304 / 281 = 14926, x100 (test_cut_with_prefix_exactly).
        assert_eq!(sme2_prefix(4 << 20, 4), 1_492_600);
        // 1 MiB over 16: 1048576 / 1009 = 1039, x100 = 103900, under 128 KiB: none.
        assert_eq!(sme2_prefix(1 << 20, 16), 0);
        // 2 MiB over 16: 2097152 / 1009 = 2078, x100 = 207800, over 128 KiB.
        assert_eq!(sme2_prefix(2 << 20, 16), 207_800);
        // 256 KiB over 2: 262144 / 160 = 1638, x100 = 163800, over 128 KiB.
        assert_eq!(sme2_prefix(256 * 1024, 2), 163_800);
    }

    /// The exact cut of a collection's items: each range takes items until
    /// it holds a thread's share of the bytes left (next_piece_len), one
    /// item at least.
    #[test]
    fn test_cut_items_exactly() {
        let item = |n: usize| std::vec![0u8; n];
        // Ten items of 5000 B over 2 threads: 50000 / 2 = 25000 rounds to
        // 16384, four items (20000 B); 30000 left, 15000 rounds to 8192,
        // two items; 20000 left, two; 10000 left, 5000 raised to 8192, two.
        let tens: Vec<Vec<u8>> = (0..10).map(|_| item(5000)).collect();
        let refs: Vec<&[u8]> = tens.iter().map(|v| v.as_slice()).collect();
        assert_eq!(cut_items_vec(&refs, 2), tiling(&[(1, 4), (3, 2)]));
        // One long item then a short one, over 16 threads: 100010 / 16 =
        // 6250 raised to 8192; the first item alone fills its range, the
        // second is one of its own.
        let (long, short) = (item(100_000), item(10));
        assert_eq!(cut_items_vec(&[&long, &short], 16), tiling(&[(2, 1)]));
        // Items of 3000 B, 7 of them, over 3 threads: 21000 / 3 = 7000
        // raised to 8192: three items (9000 B); 12000 left, 4000 raised to
        // 8192: three items; 3000 left: one.
        let sevens: Vec<Vec<u8>> = (0..7).map(|_| item(3000)).collect();
        let refs: Vec<&[u8]> = sevens.iter().map(|v| v.as_slice()).collect();
        assert_eq!(cut_items_vec(&refs, 3), tiling(&[(2, 3), (1, 1)]));
        // Six items of 4 KiB over 2 threads: 24 KiB / 2 = 12 KiB rounds to
        // 8 KiB, which two items fill exactly, so each range is two (a
        // range stops once it holds its share, never one item past it).
        let sixes: Vec<Vec<u8>> = (0..6).map(|_| item(4096)).collect();
        let refs: Vec<&[u8]> = sixes.iter().map(|v| v.as_slice()).collect();
        assert_eq!(cut_items_vec(&refs, 2), tiling(&[(3, 2)]));
        // Sixteen items of 8 KiB over 2 threads: shares of 64, 32, 16 KiB,
        // then 8 KiB twice: ranges of 8, 4, 2, 1 and 1 items.
        let eights: Vec<Vec<u8>> = (0..16).map(|_| item(8192)).collect();
        let refs: Vec<&[u8]> = eights.iter().map(|v| v.as_slice()).collect();
        assert_eq!(cut_items_vec(&refs, 2), tiling(&[(1, 8), (1, 4), (1, 2), (2, 1)]));
        assert_eq!(cut_items_vec(&[], 4), Vec::<Piece>::new());
        // Weighted totals exceeding `usize::MAX` accumulate in `u128` and
        // subtract cleanly back below the word boundary into exact cuts.
        let mut pieces = Vec::new();
        let huge = [usize::MAX / 2, usize::MAX / 2, usize::MAX / 2, 1024, 1024];
        let huge_total: u128 = huge.iter().map(|&w| w as u128).sum();
        cut_items(&mut pieces, &huge, huge_total, 4, |&w| w);
        assert_eq!(pieces, tiling(&[(3, 1), (1, 2)]));
        // Large items (>= MIN_SPLIT_LEN) weigh zero when filtered by the caller
        // and are covered alongside smaller items without overflowing.
        pieces.clear();
        let small_total: u128 = huge.iter().map(|&n| if n >= MIN_SPLIT_LEN { 0 } else { n as u128 }).sum();
        cut_items(&mut pieces, &huge, small_total, 4, |&n| if n >= MIN_SPLIT_LEN { 0 } else { n });
        assert_eq!(pieces, vec![Piece { offset: 0, len: huge.len() }]);
        // The planner's clamped byte sum handles aliased totals past `usize::MAX`.
        let saturated = usize::try_from(huge_total).unwrap_or(usize::MAX);
        assert_eq!(saturated, usize::MAX);
        let plan = pool().plan(places::Kind::Each, saturated);
        assert!(plan.threads >= 1);
        plan.done();
    }

    /// In an ordinary (un-forked) subprocess where the fork flag is marked,
    /// multithreaded calls panic with a diagnostic naming `forked` while
    /// single-threaded hashing still returns the right digest. Combined with
    /// `tests/forked_child.rs` (which observes only the async-signal-safe flag
    /// after a real `fork()`), this verifies the full fork contract without
    /// running non-async-signal-safe code after a multithreaded `fork()`.
    #[test]
    fn marked_forked_state_rejects_multithreaded_and_allows_single_threaded() {
        const ENV: &str = "BLAKE3_LANES_MARKED_FORK_CASE";
        if std::env::var_os(ENV).is_some() {
            // Exercise a real multi-worker pool (`threads == 2`, the configuration
            // that registers `pthread_atfork`) using the calling-thread override so
            // background workers keep running cleanly with zero abort race.
            crate::initialize_multithreaded(core::num::NonZeroUsize::new(2));
            assert!(pool_has_workers(), "expected a multi-worker pool for fork rejection test");
            let blocks = std::vec![crate::throughput::Block([7u8; 64]); (1 << 20) / 64];
            let bytes: std::vec::Vec<u8> = blocks.iter().flat_map(|b| b.0).collect();
            let want = crate::convenience::hash(&bytes);
            assert_eq!(crate::throughput::hash_multithreaded(crate::Mode::Plain, &blocks, bytes.len()), want);
            assert!(!is_forked());
            let _fork_guard = mark_forked_for_test();
            assert!(is_forked());
            assert_eq!(crate::convenience::hash(&bytes), want, "single-threaded hash must work when FORKED is set");
            let err = std::panic::catch_unwind(|| crate::throughput::hash_multithreaded(crate::Mode::Plain, &blocks, bytes.len()))
                .expect_err("multithreaded hash must panic when FORKED is set");
            let msg = err.downcast_ref::<&str>().copied().or_else(|| err.downcast_ref::<std::string::String>().map(|s| s.as_str())).unwrap_or("");
            assert!(msg.contains("forked"), "unexpected fork panic message: {msg}");
            return;
        }
        let exe = std::env::current_exe().unwrap();
        let out = std::process::Command::new(&exe)
            .env(ENV, "1")
            .args(["--exact", "lanes::test::marked_forked_state_rejects_multithreaded_and_allows_single_threaded", "--nocapture"])
            .output()
            .unwrap();
        let stdout = std::string::String::from_utf8_lossy(&out.stdout);
        let stderr = std::string::String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.success() && stdout.contains("1 passed"),
            "marked-forked test failed: status={:?}\nstdout:\n{stdout}\nstderr:\n{stderr}",
            out.status
        );
    }

    /// Where the pool begins (BLAKE3 #219: a threshold between two correct
    /// paths): hash_many goes to the pool from MIN_SPLIT_LEN of input with
    /// two outputs or more, and hashes serially below that or with one
    /// output; hash_with_key goes from MIN_SPLIT_LEN.
    #[test]
    fn test_the_pool_begins_at_min_split_len() {
        let _ = pool();
        if pool().threads == 1 {
            return;
        }
        let input = std::vec![0x5Au8; MIN_SPLIT_LEN + 64];
        let went_to_pool = |call: &mut dyn FnMut()| {
            crate::RAN.with(|r| r.set(0));
            call();
            crate::RAN.with(|r| r.get()) & crate::Ran::Pool as u32 != 0
        };
        let mut out = [[0u8; crate::OUT_LEN]; 2];
        // Two messages in slots of MIN_SPLIT_LEN / 2 (whole blocks), or a
        // block less each.
        let slot = MIN_SPLIT_LEN / 2;
        assert!(!went_to_pool(&mut || hash_many_mt(&input[..MIN_SPLIT_LEN - 128], slot - 64, &mut out)), "under MIN_SPLIT_LEN: serial");
        assert!(went_to_pool(&mut || hash_many_mt(&input[..MIN_SPLIT_LEN], slot, &mut out)), "at MIN_SPLIT_LEN: the pool");
        assert!(!went_to_pool(&mut || hash_many_mt(&input[..MIN_SPLIT_LEN], MIN_SPLIT_LEN, &mut out[..1])), "one output: serial");
        assert!(
            !went_to_pool(&mut || {
                hash_mt(&input[..MIN_SPLIT_LEN - 1], crate::Mode::Plain);
            }),
            "under MIN_SPLIT_LEN: serial"
        );
        assert!(
            went_to_pool(&mut || {
                hash_mt(&input[..MIN_SPLIT_LEN], crate::Mode::Plain);
            }),
            "at MIN_SPLIT_LEN: the pool"
        );
        // Packed<16> and Packed<32> take one 64-byte compression per message,
        // so both cross MIN_SPLIT_LEN at MIN_SPLIT_LEN / BLOCK_LEN messages.
        let min_packed = MIN_SPLIT_LEN / crate::BLOCK_LEN;
        let mut packed_out = std::vec![[0u8; crate::OUT_LEN]; min_packed];
        let p16_under = crate::throughput::Packed::<16>::new(min_packed - 1);
        let p16_at = crate::throughput::Packed::<16>::new(min_packed);
        let p32_under = crate::throughput::Packed::<32>::new(min_packed - 1);
        let p32_at = crate::throughput::Packed::<32>::new(min_packed);
        assert!(
            !went_to_pool(&mut || crate::throughput::hash_many_multithreaded(crate::Mode::Plain, &p16_under, &mut packed_out[..min_packed - 1])),
            "Packed<16> under MIN_SPLIT_LEN compressions: serial"
        );
        assert!(
            went_to_pool(&mut || crate::throughput::hash_many_multithreaded(crate::Mode::Plain, &p16_at, &mut packed_out)),
            "Packed<16> at MIN_SPLIT_LEN compressions: the pool"
        );
        assert!(
            !went_to_pool(&mut || crate::throughput::hash_many_multithreaded(crate::Mode::Plain, &p32_under, &mut packed_out[..min_packed - 1])),
            "Packed<32> under MIN_SPLIT_LEN compressions: serial"
        );
        assert!(
            went_to_pool(&mut || crate::throughput::hash_many_multithreaded(crate::Mode::Plain, &p32_at, &mut packed_out)),
            "Packed<32> at MIN_SPLIT_LEN compressions: the pool"
        );
        // Digest-oracle check in the newly split band with distinct inputs and a non-power-of-two tail.
        let tail_count = min_packed + 37;
        let mut p16_tail = crate::throughput::Packed::<16>::new(tail_count);
        let mut p32_tail = crate::throughput::Packed::<32>::new(tail_count);
        for i in 0..tail_count {
            let b0 = (i & 0xff) as u8;
            let b1 = ((i >> 8) & 0xff) as u8;
            p16_tail[i] = [b0, b1, b0 ^ 0x5A, b1 ^ 0xA5, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
            p32_tail[i][..16].copy_from_slice(&p16_tail[i]);
            p32_tail[i][16..].fill(b0.wrapping_add(b1));
        }
        let mut out16 = std::vec![[0u8; crate::OUT_LEN]; tail_count];
        let mut out32 = std::vec![[0u8; crate::OUT_LEN]; tail_count];
        assert!(went_to_pool(&mut || crate::throughput::hash_many_multithreaded(crate::Mode::Plain, &p16_tail, &mut out16)), "Packed<16> tail batch uses pool");
        assert!(went_to_pool(&mut || crate::throughput::hash_many_multithreaded(crate::Mode::Plain, &p32_tail, &mut out32)), "Packed<32> tail batch uses pool");
        for i in 0..tail_count {
            assert_eq!(out16[i], *blake3_servil_core::convenience::hash(&p16_tail[i]).as_bytes(), "Packed<16> msg {i}");
            assert_eq!(out32[i], *blake3_servil_core::convenience::hash(&p32_tail[i]).as_bytes(), "Packed<32> msg {i}");
        }
    }

    const US: fn(u64) -> std::time::Duration = std::time::Duration::from_micros;

    /// The tests' clock's fixed instant, one a thread.
    fn base() -> std::time::Instant {
        std::thread_local! {
            static BASE: std::time::Instant = std::time::Instant::now();
        }
        BASE.with(|b| *b)
    }

    /// The tests' clock at `at` microseconds past its fixed instant,
    /// stepping `step` a read, on this thread.
    fn clock(at: u64, step: u64) {
        TEST_CLOCK.with(|c| c.set(Some((base(), US(at), US(step)))));
    }

    /// The instant `at` microseconds past the tests' clock's fixed one.
    fn at(us: u64) -> std::time::Instant {
        base() + US(us)
    }

    fn counts() -> [usize; 3] {
        NOTED.with(|n| n.replace([0; 3]))
    }

    /// A claim's run of a job's pieces, exactly (BLAKE3 #219): a 2 x
    /// threads-th of what waits, one at least.
    #[test]
    fn test_a_claim_takes_a_share_of_what_waits() {
        let run = sources::Source::run_len_for_tests;
        assert_eq!(run(100, 20), 2, "100 pieces, 20 threads: 100 / 40");
        assert_eq!(run(400, 20), 10);
        assert_eq!(run(39, 20), 1, "under a share: one");
        assert_eq!(run(40, 20), 1);
        assert_eq!(run(41, 20), 1);
        assert_eq!(run(80, 20), 2);
        assert_eq!(run(1, 2), 1);
        assert_eq!(run(1000, 2), 250);
    }

    /// When a stream's publisher and the workers try a wake (BLAKE3 #219):
    /// a publisher with two or more tasks waiting (the caller takes a lone
    /// one); wake_for_waiting with any; a worker that took one and left
    /// two or more. On a source of the test's own, never registered, so
    /// the workers see none of it.
    #[test]
    fn test_a_wake_is_tried_for_the_second_task_waiting() {
        let _ = pool();
        unsafe fn noop(_: *const (), _: u64, _: bool) {}
        let source: &'static sources::Source = Box::leak(Box::new(sources::Source::with_actions(8, noop)));
        let pub1 = || unsafe { source.publish_actions(core::ptr::null(), &[0], false) };
        counts();
        pub1();
        assert_eq!(counts()[Noted::WakeTry as usize], 0, "one task waiting: the caller's");
        pub1();
        assert_eq!(counts()[Noted::WakeTry as usize], 1, "two waiting: a wake");
        pub1();
        assert_eq!(counts()[Noted::WakeTry as usize], 1, "three waiting: a wake");
        assert!(source.take().is_some());
        assert!(source.take().is_some());
        counts();
        pub1();
        assert_eq!(counts()[Noted::WakeTry as usize], 1, "one waiting, then two: a wake");
        assert!(source.take().is_some() && source.take().is_some() && source.take().is_none());
        counts();
        source.wake_for_waiting();
        assert_eq!(counts()[Noted::WakeTry as usize], 0, "none waiting: no wake");
        pub1();
        counts();
        source.wake_for_waiting();
        assert_eq!(counts()[Noted::WakeTry as usize], 1, "one waiting: a wake");
        assert!(source.take().is_some());
    }

    /// A source registered is active for the workers at its slot, and
    /// unregistered is not (BLAKE3 #219).
    #[test]
    fn test_a_source_unregistered_leaves_its_slot() {
        let source: &'static sources::Source = Box::leak(Box::new(sources::Source::new()));
        let slot = source.register().expect("a slot free");
        assert!(sources::Source::active(slot) && sources::Source::registered(slot));
        sources::Source::unregister(slot);
        assert!(!sources::Source::active(slot) && !sources::Source::registered(slot), "the slot's bit and pointer cleared");
        // A second source takes the next slot; its bit is its own to clear
        // (a shift the wrong way clears slot 0's alone).
        let second: &'static sources::Source = Box::leak(Box::new(sources::Source::new()));
        let first = source.register().expect("a slot free");
        let next = second.register().expect("a slot free");
        assert!(next > first && sources::Source::active(next));
        sources::Source::unregister(next);
        assert!(!sources::Source::active(next) && sources::Source::active(first), "the second's slot alone cleared");
        sources::Source::unregister(first);
    }

    /// An idle worker's look for work lasts SPIN while a stream is open,
    /// and ends at once with none (BLAKE3 #219): on the tests' clock, a
    /// step of 1 us a read, sixteen polls a look, five looks to 5 us; with
    /// a step of 5 us, one look; with 4 us, two. The clock starts at
    /// 1000 us, so an elapsed time that read the clock itself would show.
    #[test]
    fn test_a_worker_spins_for_spin_while_a_stream_is_open() {
        let _ = pool();
        counts();
        clock(1000, 1);
        assert!(!spin_for_work(), "no stream open: no work appears");
        assert_eq!(counts()[Noted::Poll as usize], 16, "no stream open: one look and park");
        sources::opened();
        clock(1000, 1);
        assert!(!spin_for_work());
        assert_eq!(counts()[Noted::Poll as usize], 80, "a stream open: looks until 5 us have passed");
        clock(1000, 5);
        assert!(!spin_for_work());
        assert_eq!(counts()[Noted::Poll as usize], 16, "5 us passed at the first check: one look");
        clock(1000, 4);
        assert!(!spin_for_work());
        assert_eq!(counts()[Noted::Poll as usize], 32, "4 us, then 8: two looks");
        sources::closed();
        TEST_CLOCK.with(|c| c.set(None));
    }

    #[test]
    fn test_non_tree_scratch_cut_does_not_resize_cvs() {
        let cap_before = SCRATCH.with(|s| {
            let mut s = s.borrow_mut();
            s.cvs.clear();
            s.cvs.capacity()
        });
        let want_pieces = cap_before.max(PREPARED_PIECES) + 64;
        with_scratch(
            |pieces| {
                for i in 0..want_pieces {
                    pieces.push(Piece { offset: i, len: 1 });
                }
            },
            |(), pieces, cvs| {
                assert_eq!(pieces.len(), want_pieces);
                assert_eq!(cvs.len(), 0, "non-tree scratch cuts must not populate cvs");
                assert_eq!(cvs.capacity(), cap_before, "non-tree scratch cuts must not grow cvs capacity");
            },
        );
    }

    #[test]
    fn test_unregistered_pipeline_does_not_enable_worker_spin() {
        crate::initialize_multithreaded(core::num::NonZeroUsize::new(1));
        let _pipe = crate::throughput::Pipeline::<(), ()>::new(crate::Mode::Plain, crate::throughput::Limits { messages: 2, rooms: 1 });
        counts();
        clock(1000, 1);
        assert!(!spin_for_work());
        assert_eq!(counts()[Noted::Poll as usize], 16, "unregistered synchronous Pipeline must not keep workers spinning");
        TEST_CLOCK.with(|c| c.set(None));
    }

    /// A poller hands the CPU on every YIELD_EVERY (BLAKE3 #219): with the
    /// clock stepping 20 us a read, every call after the first yields (the
    /// read that resets `yielded` steps too); with 10 us a read, every
    /// third call.
    #[test]
    fn test_a_poller_yields_every_yield_every() {
        counts();
        clock(0, 20);
        let mut yielded = at(0);
        for _ in 0..10 {
            poll_pause(&mut yielded);
        }
        assert_eq!(counts()[Noted::Yield as usize], 9);
        clock(0, 10);
        let mut yielded = at(0);
        // Reads: 0 (no), 10 (no), 20 (yes, yielded = 30), 40 (no), 50
        // (yes, yielded = 60), 70 (no), 80 (yes, yielded = 90), 100 (no), 110
        // (yes), 130 (no): four yields in ten calls.
        for _ in 0..10 {
            poll_pause(&mut yielded);
        }
        assert_eq!(counts()[Noted::Yield as usize], 4);
        TEST_CLOCK.with(|c| c.set(None));
    }

    /// A caller polls for its pieces for SPIN_BEFORE_SLEEP from its start,
    /// then sleeps (BLAKE3 #219): at 199 us it polls on, at 200 it sleeps.
    #[test]
    fn test_a_caller_polls_for_spin_before_sleep_then_sleeps() {
        for (now_us, polls_on) in [(0, true), (199, true), (200, false), (201, false), (1000, false)] {
            clock(now_us, 0);
            let mut yielded = at(0);
            assert_eq!(sources::keeps_polling_for_tests(at(0), &mut yielded), polls_on, "{now_us} us after the start");
        }
        clock(250, 0);
        let mut yielded = at(0);
        counts();
        assert!(sources::keeps_polling_for_tests(at(100), &mut yielded), "150 us after a start at 100");
        assert_eq!((counts()[Noted::Yield as usize], yielded), (1, at(250)), "each poll pauses: 250 us since the last yield is one");
        TEST_CLOCK.with(|c| c.set(None));
    }

    /// The pool reads time through now() alone, so the tests' clock stands
    /// in for every wait: the pool's code (this file before its tests)
    /// reads Instant::now in now() and nowhere else.
    #[test]
    fn test_the_pool_reads_time_through_now() {
        // Read at run time, not embedded (include_str!): an embedded copy put
        // lanes.rs's text in the test binary, so every mutant of the file
        // changed it, and code_hash.py found none of them same code (#219).
        let source =
            std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/src/lanes.rs")).expect("lanes.rs, beside the crate's manifest").replace("\r\n", "\n");
        let (code, _tests) = source.split_once("#[cfg(test)]\nmod test {").expect("the tests' module");
        assert_eq!(code.matches("Instant::now()").count(), 1, "one read of the real clock, in now()");
        assert_eq!(code.matches(".elapsed()").count(), 0, "no elapsed: a wait subtracts now() from its start");
        assert!(code.contains("    std::time::Instant::now()\n}"), "the read is now()'s last line");
    }

    /// Every thread the pool starts goes through `started`, which ends the
    /// process when the thread cannot start: by then the pool is published
    /// and counts that thread, and a panic would leave the pool to whoever
    /// caught it (the 0.10 fixes' own audit, BLAKE3 #461). What can be
    /// refused before the pool is published, the fork handler, is.
    #[test]
    fn every_pool_thread_starts_through_started() {
        let source =
            std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/src/lanes.rs")).expect("lanes.rs, beside the crate's manifest").replace("\r\n", "\n");
        let (code, _tests) = source.split_once("#[cfg(test)]\nmod test {").expect("the tests' module");
        assert_eq!(code.matches(".spawn(").count(), 3, "the SME2 thread, worker 1, and the workers that worker 1 starts");
        assert_eq!(code.matches("started(std::thread::Builder::new()").count(), 3, "each spawn's result goes to `started`");
        let (handler, published) = (code.find("pthread_atfork(None").expect("the fork handler"), code.find("POOL.set(pool)").expect("the pool's publication"));
        assert!(handler < published, "the fork handler is registered before the pool is published");
    }

    /// The pool's workers are every thread but the calling one.
    #[test]
    fn test_the_workers_are_every_thread_but_the_caller() {
        for threads in [1, 2, 16, 20, 112] {
            assert_eq!(Pool::workers_of(threads), threads - 1);
        }
        assert_eq!(pool().workers(), pool().threads - 1);
    }

    /// A Pipeline gives its actions to the pool where the pool has a
    /// worker to take them: in every pool of more than one thread. (In a
    /// pool of one, tests/one_thread_external.rs.)
    #[test]
    fn a_pool_of_more_than_one_thread_has_workers() {
        crate::initialize_multithreaded(None);
        assert_eq!(pool_has_workers(), pool().threads > 1);
    }

    /// A registered stream open is what makes an idle worker spin before it parks
    /// (sources::open, BLAKE3 #219): none open at rest; one open while a
    /// stream runs; none again when it has finished.
    #[test]
    fn test_a_stream_is_what_opens_the_sources() {
        use crate::throughput::{Event, Limits, Pipeline, block_on};
        // Request 2 threads explicitly so this test registers a Pipeline source
        // even when run under a 1-CPU affinity mask (`taskset -c 0`); the
        // 1-thread unregistered case is covered separately by
        // `test_unregistered_pipeline_does_not_enable_worker_spin`.
        crate::initialize_multithreaded(core::num::NonZeroUsize::new(2));
        assert!(!sources::open(), "at rest, nothing is open");
        let digest = {
            let mut pipe: Pipeline<_> = Pipeline::new(crate::Mode::Plain, Limits { messages: 2, rooms: 1 });
            assert!(sources::open(), "a pipeline open");
            block_on(async {
                let mut m = pipe.message((), None).await;
                let mut r = pipe.room().await;
                r.bytes_mut()[..64].fill(7);
                pipe.commit(&mut m, &mut r, 64);
                drop(r);
                pipe.end(m);
                pipe.ready().await;
            });
            assert!(sources::open(), "finished, open until the pipeline is dropped");
            match pipe.next_event() {
                Some(Event::Hashed { hash, .. }) => hash,
                _ => unreachable!(),
            }
        };
        assert!(!sources::open(), "the pipeline dropped: nothing open");
        assert_eq!(digest, crate::convenience::hash(&[7u8; 64]));
    }

    /// Filling all `sources::LIMIT` slots leaves the next Pipeline unregistered
    /// (synchronous): dropping all registered Pipelines clears `sources::open()`
    /// while the unregistered one is still live, and dropping the unregistered
    /// one must not underflow `OPEN` back to non-zero.
    #[test]
    fn test_overflow_unregistered_pipeline_drop_does_not_underflow_sources_open() {
        use crate::throughput::{Limits, Pipeline};
        crate::initialize_multithreaded(core::num::NonZeroUsize::new(2));
        assert!(!sources::open(), "at rest, nothing is open");
        let registered: Vec<_> = (0..sources::SLOTS).map(|_| Pipeline::<()>::new(crate::Mode::Plain, Limits { messages: 1, rooms: 0 })).collect();
        let overflow = Pipeline::<()>::new(crate::Mode::Plain, Limits { messages: 1, rooms: 0 });
        assert!(sources::open(), "registered pipelines keep sources open");
        drop(registered);
        assert!(!sources::open(), "only the unregistered overflow pipeline remains");
        drop(overflow);
        assert!(!sources::open(), "dropping an unregistered pipeline must not decrement OPEN");
    }

    /// A task of one member runs it alone, whatever its length: the
    /// side-by-side kernels are for two or more.
    #[test]
    fn test_one_member_runs_alone() {
        // The core's own tests initialize on their first call; a test here says so.
        crate::initialize();
        for len in [64, 128, 1024, 100] {
            let input: Vec<u8> = (0..len).map(|i| i as u8).collect();
            let mut out = [[0u8; crate::OUT_LEN]; 1];
            let mut task = Task::members(None);
            task.members = 1;
            task.member[0] = Member { input: input.as_ptr(), len, out: out.as_mut_ptr().cast::<u8>() };
            crate::RAN.with(|r| r.set(0));
            unsafe { task.run_members(&TreeHasher::new(crate::Mode::Plain)) };
            let ran = crate::RAN.with(|r| r.get());
            assert!(ran & crate::Ran::MemberAlone as u32 != 0 && ran & crate::Ran::EqualMembers as u32 == 0, "{len} B alone");
            assert_eq!(out[0], *crate::convenience::hash(&input).as_bytes());
        }
    }

    /// How many workers a job asks to wake (BLAKE3 #219): one for each
    /// piece past the caller's first, within the pool's other threads, and
    /// for a tree within the wide kernel's thread budget (tree_threads).
    /// A job of two pieces asks for one; a batch cut into eight asks for
    /// seven; a 1 MiB tree asks for every other thread, or the budget.
    #[test]
    fn test_a_job_wakes_one_worker_a_piece_past_its_own() {
        let pool = pool();
        if pool.threads < 9 {
            return;
        }
        let wanted = || WAKES_WANTED.with(|w| w.get());
        // Two messages in two slots of MIN_SPLIT_LEN / 2: two pieces of
        // one message each (test_cut_messages_exactly's rule: a share
        // under a message is one message).
        let input = std::vec![0x5Au8; 1 << 20];
        let mut out = [[0u8; crate::OUT_LEN]; 1000];
        hash_many_mt(&input[..MIN_SPLIT_LEN], MIN_SPLIT_LEN / 2, &mut out[..2]);
        assert_eq!(wanted(), Some(1), "two pieces: one worker");
        // Eight messages in slots of 64 KiB: a share of 512 KiB / threads
        // is under a message, so a message a piece, eight pieces, seven to
        // wake for.
        assert_eq!(cut_messages_vec(8, 64 * 1024, pool.threads).len(), 8);
        hash_many_mt(&input[..512 * 1024], 64 * 1024, &mut out[..8]);
        assert_eq!(wanted(), Some(7), "eight pieces: seven workers");
        // A 1 MiB tree: dozens of pieces, so every other thread of the
        // pool, within the wide kernel's budget where the kernel is wide.
        let turn = Sme2Turn::acquire();
        let degree = turn.simd_degree();
        let budget = tree_threads(1 << 20, pool.threads, degree) - 1;
        drop(turn);
        hash_mt(&input, crate::Mode::Plain);
        assert_eq!(wanted(), Some((pool.threads - 1).min(budget)), "a 1 MiB tree: every other thread, or the budget");
        // A tree of three pieces (24 KiB cut for two threads, run as a job
        // directly: the calls cut a tree into more pieces than any pool
        // has threads) asks for two, or its budget: one on x86-64 Linux's
        // wide kernel, whose 24 KiB tree is two threads' (tree_threads).
        let (pieces, own) = cut_with_prefix_vec(24 * 1024, 2, 0);
        assert_eq!((pieces.len(), own), (3, 0));
        let mut cvs = std::vec![ChainingValue::unset(); 3];
        let mut last = None;
        let own_turn = Sme2Turn::acquire();
        let work = Work::Tree {
            input: &input[..24 * 1024],
            pieces: &pieces,
            cvs: cvs.as_mut_ptr(),
            last: &mut last,
            tree: TreeHasher::new(crate::Mode::Plain).on_this_core(),
            own_tree: TreeHasher::new(crate::Mode::Plain),
            own_turn: &own_turn,
            counter: 0,
        };
        let budget = tree_threads(24 * 1024, pool.threads, degree) - 1;
        pool.run_job(work, 3, 0, budget + 1, false);
        drop(own_turn);
        assert_eq!(wanted(), Some(2.min(budget)), "three pieces: two workers, or the budget");
        assert_eq!(
            merge_root(&pieces, &mut cvs[..2], last.unwrap(), &TreeHasher::new(crate::Mode::Plain), 24 * 1024),
            crate::convenience::hash(&input[..24 * 1024])
        );
        // A call the pool never sees asks for nothing (run_job clears the
        // record; a serial call leaves it as this sets it).
        WAKES_WANTED.with(|w| w.set(None));
        hash_mt(&input[..MIN_SPLIT_LEN - 1], crate::Mode::Plain);
        assert_eq!(wanted(), None, "a serial call wakes none");
    }

    /// Two pieces' values in each other's slots, as a mistake in the
    /// pool would leave them: the merge stops, where bare values gave a
    /// hash that is not the message's (BLAKE3 #421).
    #[test]
    #[should_panic(expected = "the first child is at an odd index")]
    fn a_merge_of_values_in_each_others_slots_stops() {
        crate::initialize();
        let input = vec![7u8; 64 * CHUNK_LEN + 5];
        let pieces = cut_subtrees(input.len(), 4);
        let tree = TreeHasher::new(crate::Mode::Plain);
        let (end, whole) = pieces.split_last().unwrap();
        assert!(whole.len() >= 4 && whole[1].len == whole[2].len, "two pieces of one size, side by side: {pieces:?}");
        let mut cvs: Vec<ChainingValue> =
            whole.iter().map(|p| tree.subtree_cv(level_of(p.len as u64), (p.offset / p.len) as u64, &input[p.offset..][..p.len])).collect();
        let last = tree.last_cv((end.offset / CHUNK_LEN) as u64, &input[end.offset..][..end.len]);
        cvs.swap(1, 2);
        merge_root(&pieces, &mut cvs, last, &tree, input.len());
    }

    /// Cuts with an SME2 prefix tile the input with non-increasing whole
    /// subtrees, the prefix's pieces first, at every length and share, and
    /// hash to the serial result.
    #[test]
    fn test_cut_with_prefix_shapes_and_hashes() {
        // The core's own tests initialize on their first call; a test here says so.
        crate::initialize();
        let mut input = vec![0u8; 3 * (1 << 20) + 12345];
        crate::test::paint_test_input(&mut input);
        for len in [MIN_PIECE_LEN + 1, 64 * CHUNK_LEN, 100 * CHUNK_LEN + 7, 1 << 20, 3 << 20, input.len()] {
            for threads in [2, 3, 4, 16] {
                let prefix = sme2_prefix(len, threads);
                let (pieces, own) = cut_with_prefix_vec(len, threads, prefix);
                assert!(pieces.len() >= 2 && own < pieces.len());
                assert!(pieces[..own].iter().map(|p| p.len).sum::<usize>() <= prefix);
                let mut offset = 0;
                for (i, p) in pieces.iter().enumerate() {
                    assert_eq!(p.offset, offset);
                    if i + 1 < pieces.len() {
                        assert!(p.len.is_power_of_two() && p.offset % p.len == 0 && p.len >= pieces[i + 1].len, "{len} {threads}: {pieces:?}");
                    }
                    offset += p.len;
                }
                assert_eq!(offset, len);
                let tree = TreeHasher::new(crate::Mode::Plain);
                let (end, whole) = pieces.split_last().unwrap();
                let mut cvs: Vec<ChainingValue> =
                    whole.iter().map(|p| tree.subtree_cv(level_of(p.len as u64), (p.offset / p.len) as u64, &input[p.offset..][..p.len])).collect();
                let last = tree.last_cv((end.offset / CHUNK_LEN) as u64, &input[end.offset..][..end.len]);
                assert_eq!(merge_root(&pieces, &mut cvs, last, &tree, len), crate::convenience::hash(&input[..len]), "{len} {threads}");
            }
        }
    }

    /// Check whole-KiB cuts near the transitions between piece sizes. The
    /// cut is independent of the kernels, so every target can check it.
    /// Each cut is then merged, on values that stand for the pieces': the
    /// merge joins siblings only (the tree's calls stop on any other
    /// pair), finds something to join at every level, and ends at the
    /// root's two children. (The merge needs a value at every size from
    /// the workers' first piece up to the prefix's smallest: true of the
    /// share `sme2_prefix` gives, and this is what would say so if a
    /// change to that share made it false.)
    #[test]
    fn the_prefix_cut_keeps_subtrees_aligned() {
        crate::initialize();
        let tree = TreeHasher::new(crate::Mode::Plain);
        let mut cvs = Vec::new();
        let mut pieces = Vec::new();
        for threads in 2..=64 {
            let limit = threads * MAX_PIECE_LEN + (1 << 20);
            for len in (MIN_SPLIT_LEN..=limit).step_by(CHUNK_LEN) {
                pieces.clear();
                let own = cut_with_prefix(&mut pieces, len, threads, sme2_prefix(len, threads));
                assert!(pieces.len() >= 2 && own < pieces.len());
                assert!(
                    pieces.windows(2).all(|pair| {
                        let [left, right] = [pair[0], pair[1]];
                        left.len.is_power_of_two() && left.offset % left.len == 0 && left.len >= right.len && left.offset + left.len == right.offset
                    }),
                    "{len} bytes, {threads} threads: {pieces:?}"
                );
                let tail = pieces.last().unwrap();
                assert_eq!(tail.offset + tail.len, len);
                let (end, whole) = pieces.split_last().unwrap();
                cvs.clear();
                cvs.extend(whole.iter().map(|p| ChainingValue::at(level_of(p.len as u64), (p.offset / p.len) as u64, [1; 32])));
                let last = LastCv::at((end.offset / CHUNK_LEN) as u64, end.len as u64, [2; 32]);
                let (left, right) = merge_to_children(&pieces, &mut cvs, last, &tree);
                assert_eq!((left.index(), right.first_chunk()), (0, 1 << left.level()), "{len} bytes, {threads} threads: the root's left child");
                assert_eq!(((CHUNK_LEN as u64) << left.level()) + right.len(), len as u64, "{len} bytes, {threads} threads: the root's two children");
            }
        }
    }

    #[test]
    fn the_prefix_cut_keeps_a_prefix_that_already_fits() {
        let len = 2176 * 1024;
        let (pieces, own) = cut_with_prefix_vec(len, 16, sme2_prefix(len, 16));
        assert_eq!(own, 2);
        assert_eq!((pieces[0].len, pieces[1].len), (128 * 1024, 64 * 1024));
    }

    /// The first share rounds down to leave a larger piece. Rounding to
    /// that piece's size must keep the aligned portion of the prefix.
    #[test]
    fn the_prefix_cut_keeps_the_aligned_prefix_after_rounding_again() {
        let (pieces, own) = cut_with_prefix_vec(MIN_SPLIT_LEN, 2, sme2_prefix(MIN_SPLIT_LEN, 2));
        assert_eq!(own, 1);
        assert_eq!(pieces[0].len, 256 * 1024);
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn sme2_prefix_hashes_through_the_public_call() {
        crate::initialize_multithreaded(core::num::NonZeroUsize::new(2));
        if !pool().sme2 {
            return;
        }
        // Let startup finish before using the pool in this check.
        while !all_workers_parked() {
            std::thread::yield_now();
        }
        // Include a length that once crossed the wrong piece boundary.
        let mut input = vec![0u8; 576 * CHUNK_LEN];
        crate::test::paint_test_input(&mut input);
        for len in [MIN_SPLIT_LEN, MIN_SPLIT_LEN + 1, MIN_SPLIT_LEN + CHUNK_LEN + 1, input.len()] {
            let bytes = &input[..len];
            assert_eq!(hash_mt(bytes, crate::Mode::Plain).as_bytes(), blake3::hash(bytes).as_bytes(), "{len} bytes");
        }
    }

    #[test]
    fn test_hash_matches_serial() {
        // The core's own tests initialize on their first call; a test here says so.
        crate::initialize();
        let mut input = vec![0u8; (3 << 20) + 12345];
        crate::test::paint_test_input(&mut input);
        for len in [
            0,
            1,
            MIN_SPLIT_LEN - 1,
            MIN_SPLIT_LEN,
            MIN_SPLIT_LEN + 1,
            MIN_SPLIT_LEN + 64,
            MIN_SPLIT_LEN + 1023,
            MIN_SPLIT_LEN + 1024,
            MIN_SPLIT_LEN + 1025,
            2 * MIN_SPLIT_LEN + 999,
            3 << 20,
            input.len(),
        ] {
            let want = crate::convenience::hash(&input[..len]);
            assert_eq!(want, hash_mt(&input[..len], crate::Mode::Plain), "len = {len}");
            let key = [42u8; KEY_LEN];
            assert_eq!(
                crate::convenience::hash_with(crate::Mode::Keyed(&key), &input[..len]),
                hash_mt(&input[..len], crate::Mode::Keyed(&key)),
                "keyed len = {len}"
            );
            let context_key = crate::throughput::context_key("lanes test");
            assert_eq!(
                *{
                    let mut hasher = Hasher::new(crate::Mode::DeriveKeyWith(&context_key), None);
                    hasher.update(&input[..len]);
                    hasher.finalize()
                }
                .as_bytes(),
                *hash_mt(&input[..len], crate::Mode::DeriveKeyWith(&context_key)).as_bytes(),
                "derive len = {len}"
            );
        }
    }

    /// `throughput::update_multithreaded` against `hash`, fed in pieces of
    /// several sizes after a first piece that leaves the counter unaligned
    /// (so `update` shrinks the subtrees it hands the pool), keyed too.
    #[test]
    fn test_update_multithreaded_matches_hash() {
        // The core's own tests initialize on their first call; a test here says so.
        crate::initialize();
        let mut input = vec![0u8; (5 * MIN_SPLIT_LEN + 1025).max(3 << 20) + 12345];
        crate::test::paint_test_input(&mut input);
        let key = [42u8; KEY_LEN];
        for len in [0, 1, MIN_SPLIT_LEN, MIN_SPLIT_LEN + 1, 5 * MIN_SPLIT_LEN + 1025, 3 << 20, input.len()] {
            for first in [0, 1, 1024, 3000, MIN_SPLIT_LEN] {
                for piece in [1000, MIN_SPLIT_LEN, 4 * MIN_SPLIT_LEN, 1 << 20, usize::MAX] {
                    let first = first.min(len);
                    let mut hasher = Hasher::new(crate::Mode::Plain, None);
                    let mut keyed = Hasher::new(crate::Mode::Keyed(&key), None);
                    crate::throughput::update_multithreaded(&mut hasher, &input[..first]);
                    crate::throughput::update_multithreaded(&mut keyed, &input[..first]);
                    for part in input[first..len].chunks(piece.min(len.max(1))) {
                        crate::throughput::update_multithreaded(&mut hasher, part);
                        crate::throughput::update_multithreaded(&mut keyed, part);
                    }
                    let what = format!("len {len}, first {first}, pieces of {piece}");
                    assert_eq!(hasher.finalize(), crate::convenience::hash(&input[..len]), "{what}");
                    assert_eq!(keyed.finalize(), crate::convenience::hash_with(crate::Mode::Keyed(&key), &input[..len]), "keyed {what}");
                }
            }
        }
    }

    /// Many concurrent callers on one process: every result is right, and
    /// each call waits for its workers and leaves every result complete.
    #[test]
    fn test_concurrent_callers_agree() {
        // The core's own tests initialize on their first call; a test here says so.
        crate::initialize();
        let mut input = vec![0u8; 8 * MIN_SPLIT_LEN + 1];
        crate::test::paint_test_input(&mut input);
        let want = crate::convenience::hash(&input);
        let input = &input[..];
        let barrier = std::sync::Barrier::new(32);
        std::thread::scope(|scope| {
            for _ in 0..32 {
                let barrier = &barrier;
                scope.spawn(move || {
                    barrier.wait();
                    for _ in 0..20 {
                        assert_eq!(want, hash_mt(input, crate::Mode::Plain));
                    }
                });
            }
        });
        // Global pool counters can change as other tests start calls.
        // Each call's digest assertion above checks its own completion.
    }

    /// Message ranges: every message in exactly one range, ranges shrink
    /// toward the end, and a batch that fits one range stays whole.
    #[test]
    fn test_cut_messages_shapes() {
        for message_len in [crate::BLOCK_LEN, 256, 3 * CHUNK_LEN + 5] {
            let count = 40 * MIN_SPLIT_LEN / message_len;
            let pieces = cut_messages_vec(count, message_len, 16);
            assert!(pieces.len() >= 16, "{} ranges of {message_len}-byte messages", pieces.len());
            assert_eq!(pieces[0].offset, 0);
            assert!(pieces.windows(2).all(|w| w[0].offset + w[0].len == w[1].offset && w[0].len >= w[1].len));
            assert_eq!(pieces.last().unwrap().offset + pieces.last().unwrap().len, count);
            let bytes = |p: &Piece| p.len * message_len;
            assert!(pieces[..pieces.len() - 1].iter().all(|p| bytes(p) <= MAX_PIECE_LEN && bytes(p) >= MIN_PIECE_LEN / 2));
        }
        assert_eq!(cut_messages_vec(100, crate::BLOCK_LEN, 16).len(), 1);
    }

    /// The pool gives the single-threaded digests, for one-block
    /// messages, whole-block messages, and messages longer than a chunk.
    /// Keep: it detects, by hanging, mutants the clock then stops
    /// (tools/mutants/timeouts-x86_64.txt).
    #[test]
    fn test_hash_many_pool_agrees() {
        // The core's own tests initialize on their first call; a test here says so.
        crate::initialize();
        let mut buffer = vec![0u8; 4 * MIN_SPLIT_LEN];
        crate::test::paint_test_input(&mut buffer);
        for message_len in [crate::BLOCK_LEN, 256, 100, 3 * CHUNK_LEN + 5] {
            let slot = crate::slot_len(message_len);
            let count = buffer.len() / slot;
            let mut owned = buffer[..count * slot].to_vec();
            for message in owned.chunks_exact_mut(slot) {
                message[message_len..].fill(0);
            }
            let input = &owned[..];
            let mut want = vec![[0u8; crate::OUT_LEN]; count];
            let mut want_blocks = crate::test::blocks(input);
            let want_batch = crate::throughput::Batch::from_blocks_with(&mut want_blocks, message_len, |i, dst| {
                dst.copy_from_slice(&input[i * slot..][..message_len]);
            });
            crate::throughput::hash_many(crate::Mode::Plain, &want_batch, &mut want);
            for (i, digest) in want.iter().enumerate().take(200) {
                assert_eq!(*digest, *crate::convenience::hash(&input[i * slot..][..message_len]).as_bytes(), "message {i}");
            }
            let mut got = vec![[0u8; crate::OUT_LEN]; count];
            hash_many_mt(input, message_len, &mut got);
            assert_eq!(want, got, "{message_len}-byte messages");
        }
    }

    /// Concurrent batch callers beside tree callers: every digest right.
    #[test]
    fn test_concurrent_batch_callers_agree() {
        // The core's own tests initialize on their first call; a test here says so.
        crate::initialize();
        let mut buffer = vec![0u8; 8 * MIN_SPLIT_LEN];
        crate::test::paint_test_input(&mut buffer);
        let count = buffer.len() / crate::BLOCK_LEN;
        let mut want = vec![[0u8; crate::OUT_LEN]; count];
        crate::throughput::hash_many(crate::Mode::Plain, &crate::throughput::Batch::from_blocks(&crate::test::blocks(&buffer), crate::BLOCK_LEN), &mut want);
        let tree_want = crate::convenience::hash(&buffer);
        let (want, buffer) = (&want[..], &buffer[..]);
        let barrier = std::sync::Barrier::new(16);
        std::thread::scope(|scope| {
            for i in 0..16 {
                let barrier = &barrier;
                scope.spawn(move || {
                    barrier.wait();
                    let mut got = vec![[0u8; crate::OUT_LEN]; count];
                    for _ in 0..10 {
                        if i % 2 == 0 {
                            hash_many_mt(buffer, crate::BLOCK_LEN, &mut got);
                            assert_eq!(want, &got[..]);
                        } else {
                            assert_eq!(tree_want, hash_mt(buffer, crate::Mode::Plain));
                        }
                    }
                });
            }
        });
    }

    /// Idle workers park while a stream is open: each one that finds no
    /// work spins at most SPIN, then parks, so an open stream between
    /// submissions costs no CPU. It waits for the moment every worker is
    /// parked; a worker that never parks hangs it, and nextest's one clock
    /// (.config/nextest.toml) kills and names it. (It once waited at most
    /// ten seconds itself, when other tests ran beside it in one process.)
    /// A look for work ends once SPIN has passed, or at once with no
    /// stream open, and goes on otherwise.
    #[test]
    fn test_spin_ends_after_spin_or_with_no_stream_open() {
        let micros = std::time::Duration::from_micros;
        assert!(!spin_ends(micros(0), || true));
        assert!(!spin_ends(SPIN - micros(1), || true));
        assert!(spin_ends(SPIN, || true));
        assert!(spin_ends(SPIN + micros(100), || true));
        assert!(spin_ends(micros(0), || false));
    }

    #[test]
    fn test_idle_workers_park_while_a_stream_is_open() {
        use crate::throughput::{Limits, Pipeline};
        let pool = pool();
        let workers = pool.threads - 1;
        let all_parked = || pool.park.parked_count() == workers;
        let _pipe = Pipeline::<()>::new(crate::Mode::Plain, Limits { messages: 2, rooms: 0 });
        while !all_parked() {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    /// Calling synchronous multithreaded APIs from a thread-local destructor
    /// after `SCRATCH` and `MINE` have already been destroyed must fall back
    /// cleanly to serial hashing without panicking.
    #[test]
    fn pool_calls_inside_tls_destructor_succeed() {
        crate::initialize_multithreaded(std::num::NonZeroUsize::new(2));
        let ran = std::sync::Arc::new(core::sync::atomic::AtomicBool::new(false));
        let ok = std::sync::Arc::new(core::sync::atomic::AtomicBool::new(false));
        struct OnExit {
            ran: std::sync::Arc<core::sync::atomic::AtomicBool>,
            ok: std::sync::Arc<core::sync::atomic::AtomicBool>,
        }
        impl Drop for OnExit {
            fn drop(&mut self) {
                self.ran.store(true, Ordering::SeqCst);
                crate::initialize_multithreaded(None);
                let data = vec![crate::throughput::Block([0x5Au8; 64]); (MIN_SPLIT_LEN + 1024) / 64];
                let bytes = crate::throughput::Block::bytes(&data);
                let expected = *blake3::hash(bytes).as_bytes();
                let got_whole = crate::throughput::hash_multithreaded(crate::Mode::Plain, &data, bytes.len());
                let batch = crate::throughput::Batch::from_blocks(&data, 64);
                let mut batch_out = vec![[0u8; 32]; batch.len()];
                crate::throughput::hash_many_multithreaded(crate::Mode::Plain, &batch, &mut batch_out);
                let expected_block = *blake3::hash(&[0x5Au8; 64]).as_bytes();
                let item_blocks = vec![crate::throughput::Block([0x3Cu8; 64]); 32];
                let items = vec![(&item_blocks[..], 2048); 300];
                let mut each_out = vec![[0u8; 32]; items.len()];
                crate::throughput::hash_each_multithreaded(crate::Mode::Plain, &items, &mut each_out);
                let expected_item = *blake3::hash(&[0x3Cu8; 2048]).as_bytes();
                if *got_whole.as_bytes() == expected && batch_out[0] == expected_block && each_out[0] == expected_item {
                    self.ok.store(true, Ordering::SeqCst);
                }
            }
        }
        std::thread_local! {
            static EARLIER: core::cell::RefCell<Option<OnExit>> = const { core::cell::RefCell::new(None) };
        }
        let ran_c = std::sync::Arc::clone(&ran);
        let ok_c = std::sync::Arc::clone(&ok);
        std::thread::spawn(move || {
            // Initialize EARLIER first so LIFO TLS teardown destroys SCRATCH,
            // MINE, and any SME2 scratch TLS before EARLIER's Drop runs.
            EARLIER.with(|slot| *slot.borrow_mut() = Some(OnExit { ran: ran_c, ok: ok_c }));
            crate::initialize_multithreaded(None);
            let warmup = vec![crate::throughput::Block([0x11u8; 64]); (MIN_SPLIT_LEN + 1024) / 64];
            let _ = crate::throughput::hash_multithreaded(crate::Mode::Plain, &warmup, crate::throughput::Block::bytes(&warmup).len());
        })
        .join()
        .expect("pool calls during TLS teardown must not panic");
        assert!(ran.load(Ordering::SeqCst), "TLS destructor must have run");
        assert!(ok.load(Ordering::SeqCst), "TLS destructor hashes must match reference");

        // Second thread: initialize SCRATCH *before* EARLIER and MINE *after*
        // EARLIER so only MINE is destroyed while SCRATCH is still live when
        // EARLIER's Drop runs.
        ran.store(false, Ordering::SeqCst);
        ok.store(false, Ordering::SeqCst);
        let ran_c = std::sync::Arc::clone(&ran);
        let ok_c = std::sync::Arc::clone(&ok);
        std::thread::spawn(move || {
            SCRATCH.with(|s| s.borrow_mut().pieces.reserve(1));
            EARLIER.with(|slot| *slot.borrow_mut() = Some(OnExit { ran: ran_c, ok: ok_c }));
            let _ = sources::job_source();
        })
        .join()
        .expect("pool calls with only MINE destroyed must not panic");
        assert!(ran.load(Ordering::SeqCst), "second TLS destructor must have run");
        assert!(ok.load(Ordering::SeqCst), "second TLS destructor hashes must match reference");
    }
}
