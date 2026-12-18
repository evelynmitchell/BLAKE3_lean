//! The crate's "Memory" section, held to its word: the single-threaded
//! calls allocate nothing, and the prepared, repeated calls nothing after
//! their preparation. A counting allocator, in a process of its own,
//! counts what each call asks for on its calling thread, and on the
//! library's worker threads where the call uses them.

#![cfg(unix)]

#[path = "../../tools/require_nextest.rs"]
mod require_nextest;

use blake3_servil::convenience::Hasher;
use blake3_servil::throughput::{self, Batch, Block, OwnedBatch};
use blake3_servil::{Mode, convenience};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::os::unix::thread::RawPthread;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

struct Counting;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct Counts {
    allocations: usize,
    failed_allocations: usize,
    reallocations: usize,
    deallocations: usize,
    bytes: usize,
    freed_bytes: usize,
}

impl Counts {
    fn since(self, before: Self) -> Self {
        Self {
            allocations: self.allocations - before.allocations,
            failed_allocations: self.failed_allocations - before.failed_allocations,
            reallocations: self.reallocations - before.reallocations,
            deallocations: self.deallocations - before.deallocations,
            bytes: self.bytes - before.bytes,
            freed_bytes: self.freed_bytes - before.freed_bytes,
        }
    }
    fn plus(self, other: Self) -> Self {
        Self {
            allocations: self.allocations + other.allocations,
            failed_allocations: self.failed_allocations + other.failed_allocations,
            reallocations: self.reallocations + other.reallocations,
            deallocations: self.deallocations + other.deallocations,
            bytes: self.bytes + other.bytes,
            freed_bytes: self.freed_bytes + other.freed_bytes,
        }
    }
}

struct AtomicCounts {
    allocations: AtomicUsize,
    failed_allocations: AtomicUsize,
    reallocations: AtomicUsize,
    deallocations: AtomicUsize,
    bytes: AtomicUsize,
    freed_bytes: AtomicUsize,
}
impl AtomicCounts {
    fn get(&self) -> Counts {
        Counts {
            allocations: self.allocations.load(Ordering::Relaxed),
            failed_allocations: self.failed_allocations.load(Ordering::Relaxed),
            reallocations: self.reallocations.load(Ordering::Relaxed),
            deallocations: self.deallocations.load(Ordering::Relaxed),
            bytes: self.bytes.load(Ordering::Relaxed),
            freed_bytes: self.freed_bytes.load(Ordering::Relaxed),
        }
    }
    fn add(&self, c: Counts) {
        self.allocations.fetch_add(c.allocations, Ordering::Relaxed);
        self.failed_allocations.fetch_add(c.failed_allocations, Ordering::Relaxed);
        self.reallocations.fetch_add(c.reallocations, Ordering::Relaxed);
        self.deallocations.fetch_add(c.deallocations, Ordering::Relaxed);
        self.bytes.fetch_add(c.bytes, Ordering::Relaxed);
        self.freed_bytes.fetch_add(c.freed_bytes, Ordering::Relaxed);
    }
}
static WORKER_COUNTS: AtomicCounts = AtomicCounts {
    allocations: AtomicUsize::new(0),
    failed_allocations: AtomicUsize::new(0),
    reallocations: AtomicUsize::new(0),
    deallocations: AtomicUsize::new(0),
    bytes: AtomicUsize::new(0),
    freed_bytes: AtomicUsize::new(0),
};

unsafe extern "C" {
    fn pthread_self() -> RawPthread;
    fn pthread_getname_np(thread: RawPthread, name: *mut std::ffi::c_char, len: usize) -> std::ffi::c_int;
}

// These are the library's OS-thread names (lanes.rs and gpu.rs). Reading
// them uses no Rust allocation; the harness's threads have other names.
// This observes Rust GlobalAlloc requests, not native allocators/drivers.
fn library_worker() -> bool {
    let mut name = [0u8; 64];
    // Sound: the calling thread is live and name is 64 writable bytes.
    if unsafe { pthread_getname_np(pthread_self(), name.as_mut_ptr().cast(), name.len()) } != 0 {
        std::process::abort();
    }
    name.starts_with(b"blake3-")
}

// Count the calling thread separately from the harness's other threads.
thread_local! {
    static COUNTS: Cell<Counts> = const { Cell::new(Counts {
        allocations: 0, failed_allocations: 0, reallocations: 0, deallocations: 0, bytes: 0, freed_bytes: 0,
    }) };
    // Test hook: when true on the calling thread, the next GlobalAlloc request
    // declines and returns null without calling System (safe under ASan).
    static DECLINE_NEXT: Cell<bool> = const { Cell::new(false) };
}

fn take_decline() -> bool {
    DECLINE_NEXT.try_with(|flag| flag.replace(false)).unwrap_or(false)
}

fn record(change: impl FnOnce(&mut Counts)) {
    // Allocations during thread-local destruction still reach System.
    let _ = COUNTS.try_with(|c| {
        let before = c.get();
        let mut value = before;
        change(&mut value);
        c.set(value);
        if library_worker() {
            WORKER_COUNTS.add(value.since(before));
        }
    });
}

fn account_alloc(out: *mut u8, size: usize) {
    record(|c| {
        if out.is_null() {
            c.failed_allocations += 1;
        } else {
            c.allocations += 1;
            c.bytes += size;
        }
    });
}

fn account_realloc(out: *mut u8, old_size: usize, new_size: usize) {
    record(|c| {
        if out.is_null() {
            c.failed_allocations += 1;
        } else {
            c.reallocations += 1;
            c.bytes += new_size;
            c.freed_bytes += old_size;
        }
    });
}

// Sound: each allocator operation forwards its arguments to System unchanged
// unless the test-only DECLINE_NEXT flag returns null.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let out = if take_decline() { core::ptr::null_mut() } else { unsafe { System.alloc(layout) } };
        account_alloc(out, layout.size());
        out
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let out = if take_decline() { core::ptr::null_mut() } else { unsafe { System.alloc_zeroed(layout) } };
        account_alloc(out, layout.size());
        out
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let out = if take_decline() { core::ptr::null_mut() } else { unsafe { System.realloc(ptr, layout, new_size) } };
        account_realloc(out, layout.size(), new_size);
        out
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        record(|c| {
            c.deallocations += 1;
            c.freed_bytes += layout.size();
        });
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

/// The allocator work `call` requests on this thread.
fn counts(call: impl FnOnce()) -> Counts {
    let before = COUNTS.with(Cell::get);
    call();
    let after = COUNTS.with(Cell::get);
    after.since(before)
}

/// A complete synchronous call, including this process's named library
/// workers. The call waits for all of its work before returning. Each
/// nextest process owns its window; the harness's other threads stay out.
fn counts_with_workers(call: impl FnOnce()) -> Counts {
    let before = WORKER_COUNTS.get();
    let caller = counts(call);
    caller.plus(WORKER_COUNTS.get().since(before))
}

/// The bytes `call` asks the allocator for, on this thread.
fn allocated(call: impl FnOnce()) -> usize {
    counts(call).bytes
}

#[test]
fn allocation_counter_sees_a_callers_allocation() {
    assert_eq!(
        counts(|| drop(std::hint::black_box(vec![0u8; 4096]))),
        Counts { allocations: 1, deallocations: 1, bytes: 4096, freed_bytes: 4096, ..Counts::default() }
    );
    let mut buffer = vec![0u8; 8];
    assert_eq!(counts(|| buffer.reserve_exact(4096)), Counts { reallocations: 1, bytes: 4104, freed_bytes: 8, ..Counts::default() });
    assert_eq!(counts(|| drop(buffer)), Counts { deallocations: 1, freed_bytes: 4104, ..Counts::default() });
}

#[test]
fn worker_counter_sees_an_owned_background_allocation() {
    use std::sync::Arc;
    let flags = Arc::new([AtomicBool::new(false), AtomicBool::new(false), AtomicBool::new(false), AtomicBool::new(false)]);
    let f = flags.clone();
    let worker = std::thread::Builder::new()
        .name("blake3-worker-meter".into())
        .spawn(move || {
            f[0].store(true, Ordering::Release);
            while !f[1].load(Ordering::Acquire) {
                std::thread::yield_now();
            }
            drop(std::hint::black_box(vec![0u8; 4096]));
            f[2].store(true, Ordering::Release);
            while !f[3].load(Ordering::Acquire) {
                std::thread::yield_now();
            }
        })
        .unwrap();
    while !flags[0].load(Ordering::Acquire) {
        std::thread::yield_now();
    }
    let work = counts_with_workers(|| {
        flags[1].store(true, Ordering::Release);
        while !flags[2].load(Ordering::Acquire) {
            std::thread::yield_now();
        }
    });
    flags[3].store(true, Ordering::Release);
    worker.join().unwrap();
    assert_eq!(work, Counts { allocations: 1, deallocations: 1, bytes: 4096, freed_bytes: 4096, ..Counts::default() });
}

/// Only key bytes vary: caller preparation stays outside the allocator
/// counters. Three complete cycles cover first use, reset and storage reuse;
/// each input has two held stages (zero and nonzero chunk counters).
#[test]
fn grouped_cycles_reuse_storage_for_every_key_prefix() {
    blake3_servil::initialize();
    let inputs: Vec<_> = (0..3).map(|i| vec![42u8 + i; 2 * 16 * 1024]).collect();
    for n in [3usize, 8, 16, 17, 33] {
        for flavor in 0..3 {
            for prefix in (0..=8).rev() {
                if flavor == 0 && prefix != 8 {
                    continue;
                }
                let keys: Vec<[u8; 32]> = (0..n)
                    .map(|i| {
                        let mut key = [0x6du8; 32];
                        if prefix < 8 {
                            key[4 * prefix..4 * prefix + 4].copy_from_slice(&(i as u32 + 1).to_le_bytes());
                        }
                        key
                    })
                    .collect();
                let mode = |i: usize| {
                    if flavor == 0 || (flavor == 2 && i % 3 == 0) {
                        Mode::Plain
                    } else if flavor == 1 || i % 3 == 1 {
                        Mode::Keyed(&keys[i])
                    } else {
                        Mode::DeriveKey("held key-prefix regression")
                    }
                };
                let mut hashers: Vec<_> = (0..n).map(|i| Hasher::new(mode(i), None)).collect();
                let mut pieces = Vec::with_capacity(n);
                let which: Vec<_> = (0..n).collect();
                let mut outputs = vec![[0u8; 32]; n * inputs.len()];
                let work = counts(|| {
                    for (input, outputs) in inputs.iter().zip(outputs.chunks_mut(n)) {
                        for piece in input.chunks(4096) {
                            pieces.clear();
                            pieces.extend((0..n).map(|i| (i, piece)));
                            throughput::update_each(&mut hashers, &pieces);
                        }
                        throughput::finalize_each(&mut hashers, &which, outputs);
                    }
                });
                assert_eq!(work, Counts::default(), "prepared grouped cycles: n={n} flavor={flavor} prefix={prefix}");
                for (input, outputs) in inputs.iter().zip(outputs.chunks(n)) {
                    for (i, output) in outputs.iter().enumerate() {
                        let expected = match mode(i) {
                            Mode::Plain => *blake3::hash(input).as_bytes(),
                            Mode::Keyed(key) => *blake3::keyed_hash(key, input).as_bytes(),
                            Mode::DeriveKey(context) => blake3::derive_key(context, input),
                            _ => unreachable!("only plain, keyed and derive-key test modes"),
                        };
                        assert_eq!(*output, expected);
                    }
                }
            }
        }
    }
}

/// Setup precedes the first measured cycle. Whole-message updates through
/// `update_multithreaded` reach the pool as well as the caller (its
/// callback, `lanes::subtree_halves`, has no other allocation test); output consumption and the
/// resets remain inside three complete cycles (#325).
#[test]
fn prepared_multithreaded_cycles_include_the_workers() {
    pool_ready(4);
    let inputs: Vec<_> = (0..3).map(|i| vec![37u8 + i; 4 << 20]).collect();
    let keys = [[19u8; 32], [91u8; 32]];
    for shared in [true, false] {
        let mode = |i| match i {
            0 => Mode::Plain,
            2 => Mode::DeriveKey("prepared worker allocation cycles"),
            _ => Mode::Keyed(&keys[usize::from(!shared && i == 3)]),
        };
        let mut hashers: Vec<_> = (0..4).map(|i| Hasher::new(mode(i), None)).collect();
        let which = [0usize, 1, 2, 3];
        let mut outputs = vec![[0u8; 32]; 3 * 4];
        let work = counts_with_workers(|| {
            for (input, out) in inputs.iter().zip(outputs.chunks_mut(4)) {
                for hasher in hashers.iter_mut() {
                    throughput::update_multithreaded(hasher, input);
                }
                throughput::finalize_each(&mut hashers, &which, out);
                let consumed = out.as_flattened().iter().fold(0usize, |sum, &b| sum.wrapping_add(b as usize));
                std::hint::black_box(consumed);
            }
        });
        assert_eq!(work, Counts::default(), "prepared worker cycles, shared={shared}");
        for (input, out) in inputs.iter().zip(outputs.chunks(4)) {
            for (i, digest) in out.iter().enumerate() {
                let expected = match mode(i) {
                    Mode::Plain => *blake3::hash(input).as_bytes(),
                    Mode::Keyed(k) => *blake3::keyed_hash(k, input).as_bytes(),
                    Mode::DeriveKey(c) => blake3::derive_key(c, input),
                    _ => unreachable!("the test's three modes"),
                };
                assert_eq!(*digest, expected);
            }
        }
    }
}

/// Repeated indices, empty pieces and uneven initial stages around the
/// ready table's boundary, in adjacent and interleaved caller order.
#[test]
fn grouped_fragmentation_reuses_storage_at_table_boundaries() {
    blake3_servil::initialize_multithreaded(None);
    let input: Vec<u8> = (0..3 * 16 * 1024 + 137).map(|i| (i % 251) as u8).collect();
    let key = [93u8; 32];
    let mode = |i| match i % 3 {
        0 => Mode::Plain,
        1 => Mode::Keyed(&key),
        _ => Mode::DeriveKey("bounded grouped storage"),
    };
    let expected = [*blake3::hash(&input).as_bytes(), *blake3::keyed_hash(&key, &input).as_bytes(), blake3::derive_key("bounded grouped storage", &input)];
    for n in [1usize, 127, 128, 129, 257] {
        for interleaved in [false, true] {
            {
                for piece_len in [4093, 4096] {
                    let mut hashers: Vec<_> = (0..n)
                        .map(|i| {
                            let mut h = Hasher::new(mode(i), None);
                            h.update(&input[..i % 3 * 511]);
                            h
                        })
                        .collect();
                    let mut pieces = Vec::new();
                    for i in 0..n {
                        pieces.push((i, &input[..0]));
                        pieces.extend(input[i % 3 * 511..].chunks(piece_len).map(|p| (i, p)));
                    }
                    if interleaved {
                        pieces.sort_by_key(|(i, p)| (p.as_ptr() as usize - input.as_ptr() as usize, *i));
                    }
                    let which: Vec<_> = (0..n).collect();
                    let mut outputs = vec![[0; 32]; n];
                    let work = counts(|| {
                        throughput::update_each(&mut hashers, &pieces);
                        throughput::finalize_each(&mut hashers, &which, &mut outputs);
                    });
                    assert_eq!(work, Counts::default(), "n={n} interleaved={interleaved} piece_len={piece_len}");
                    for (i, output) in outputs.iter().enumerate() {
                        assert_eq!(*output, expected[i % 3]);
                    }
                }
            }
        }
    }
}

/// Messages of up to a chunk, fed in short pieces by turns and finished
/// together (on AArch64 from their stages, side by side: the plain ones):
/// three cycles of each count, length and mode allocate nothing, the
/// first cycle after setup included. Caller preparation stays outside.
#[test]
fn short_messages_fed_by_turns_and_finished_together_allocate_nothing() {
    blake3_servil::initialize();
    let key = [29u8; 32];
    for mode in [Mode::Plain, Mode::Keyed(&key), Mode::DeriveKey("short messages by turns")] {
        for n in [2usize, 16, 100, 128, 300] {
            for len in [1usize, 64, 256, 1000, 1024] {
                let data: Vec<Vec<u8>> = (0..n).map(|i| (0..len).map(|j| (i * 31 + j * 17) as u8).collect()).collect();
                let expected: Vec<[u8; 32]> = data
                    .iter()
                    .map(|d| match mode {
                        Mode::Plain => *blake3::hash(d).as_bytes(),
                        Mode::Keyed(k) => *blake3::keyed_hash(k, d).as_bytes(),
                        Mode::DeriveKey(c) => blake3::derive_key(c, d),
                        _ => unreachable!("the test's three modes"),
                    })
                    .collect();
                let mut hashers: Vec<_> = (0..n).map(|_| Hasher::new(mode, None)).collect();
                let which: Vec<usize> = (0..n).collect();
                let mut pieces: Vec<(usize, &[u8])> = Vec::with_capacity(n);
                let mut out = vec![[0u8; 32]; n];
                let work = counts(|| {
                    for _ in 0..3 {
                        for from in (0..len).step_by(256) {
                            pieces.clear();
                            pieces.extend(data.iter().enumerate().map(|(i, d)| (i, &d[from..(from + 256).min(len)])));
                            throughput::update_each(&mut hashers, &pieces);
                        }
                        throughput::finalize_each(&mut hashers, &which, &mut out);
                        std::hint::black_box(&out);
                    }
                });
                assert_eq!(work, Counts::default(), "{n} messages of {len} B");
                assert_eq!(out, expected, "{n} messages of {len} B");
            }
        }
    }
}

/// The pool of `threads`, started and at rest: the first worker starts
/// the others after `initialize_multithreaded` returns (their thread
/// names are allocations on `blake3-` threads), so a measured window
/// opens once every worker is parked.
fn pool_ready(threads: usize) {
    blake3_servil::initialize_multithreaded(std::num::NonZeroUsize::new(threads));
    while !blake3_servil::__private::all_workers_parked() {
        std::thread::yield_now();
    }
}

/// The other pool calls, after preparation and above the length that
/// reaches the pool (512 KiB): a whole message, a batch of messages, and
/// a collection of items from a chunk to twelve, each three times, on
/// the caller and the workers.
#[test]
fn prepared_pool_calls_allocate_nothing() {
    pool_ready(4);
    let message = blocks(4 << 20, 5);
    let batch = Batch::from_blocks(&message[..(2 << 20) / 64], 16 * 1024);
    let mut digests = vec![[0u8; 32]; batch.len()];
    // Items of 1, 3, 7 and 12 chunks in turn: the small ones go by their
    // blocks and the others share the lanes, on every worker's range.
    let item_chunks = [1usize, 3, 7, 12];
    let mut items: Vec<(&[Block], usize)> = Vec::new();
    let mut at = 0;
    while at + 12 * 16 <= message.len() {
        let chunks = item_chunks[items.len() % item_chunks.len()];
        items.push((&message[at..at + chunks * 16], chunks * 1024));
        at += chunks * 16;
    }
    let mut out = vec![[0u8; 32]; items.len()];
    for round in 0..3 {
        let whole = counts_with_workers(|| {
            std::hint::black_box(throughput::hash_multithreaded(Mode::Plain, &message, 4 << 20));
        });
        assert_eq!(whole, Counts::default(), "a whole message over the pool, round {round}");
        let many = counts_with_workers(|| throughput::hash_many_multithreaded(Mode::Plain, &batch, &mut digests));
        assert_eq!(many, Counts::default(), "a batch over the pool, round {round}");
        let each = counts_with_workers(|| throughput::hash_each_multithreaded(Mode::Plain, &items, &mut out));
        assert_eq!(each, Counts::default(), "a collection over the pool, round {round}");
    }
    assert_eq!(throughput::hash_multithreaded(Mode::Plain, &message, 4 << 20), convenience::hash(Block::bytes(&message)));
    assert_eq!(digests[3], *blake3::hash(&Block::bytes(&message)[3 * 16 * 1024..4 * 16 * 1024]).as_bytes());
    for (item, digest) in items.iter().zip(&out).step_by(97) {
        assert_eq!(*digest, *blake3::hash(&Block::bytes(item.0)[..item.1]).as_bytes());
    }
    // Worst-case CV-per-byte ratio: 127 items of 1,025 bytes (two chunks each)
    // followed by a 15-chunk item (15,360 bytes) = 269 CVs in one 128 KiB piece.
    let mut dense_items: Vec<(&[Block], usize)> = Vec::new();
    let mut off = 0;
    for _ in 0..8 {
        for _ in 0..127 {
            let blks = 1025usize.div_ceil(64);
            dense_items.push((&message[off..off + blks], 1025));
            off += blks;
        }
        let blks = (15 * 1024) / 64;
        dense_items.push((&message[off..off + blks], 15 * 1024));
        off += blks;
    }
    let mut dense_out = vec![[0u8; 32]; dense_items.len()];
    let dense = counts_with_workers(|| throughput::hash_each_multithreaded(Mode::Plain, &dense_items, &mut dense_out));
    assert_eq!(dense, Counts::default(), "worst-case 1,025 B + 15 KiB pooled collection allocates nothing");
    for (idx, (item, digest)) in dense_items.iter().zip(&dense_out).enumerate() {
        if idx % 64 == 0 || idx % 128 == 127 {
            assert_eq!(*digest, *blake3::hash(&Block::bytes(item.0)[..item.1]).as_bytes(), "dense item {idx}");
        }
    }
}

fn blocks(len: usize, seed: u8) -> Vec<Block> {
    let mut blocks = vec![Block::ZERO; len.div_ceil(64).max(1)];
    for (i, b) in Block::bytes_mut(&mut blocks).iter_mut().enumerate() {
        *b = (i as u8).wrapping_mul(31).wrapping_add(seed);
    }
    blocks
}

#[test]
fn single_threaded_calls_allocate_as_the_memory_section_says() {
    assert_eq!(allocated(blake3_servil::initialize), 0, "startup initialize() allocates nothing");
    let input = blocks(64 * 1024, 1);
    let bytes = Block::bytes(&input);
    let mut out = [0u8; 100];
    for len in [0, 1, 64, 1024, 1025, 16 * 1024, 64 * 1024] {
        // Every single-threaded core call allocates zero bytes from the Rust
        // global allocator (on SME2 hosts, the one-time 64 KiB flat-walk
        // scratch is mapped directly via POSIX `mmap`/`pthread_key`).
        let first = allocated(|| {
            std::hint::black_box(convenience::hash(&bytes[..len]));
        });
        assert_eq!(first, 0, "convenience::hash of {len} B");
        assert_eq!(
            allocated(|| {
                std::hint::black_box(convenience::hash(&bytes[..len]));
            }),
            0,
            "repeated convenience::hash of {len} B"
        );
        assert_eq!(
            allocated(|| {
                std::hint::black_box(throughput::hash_blocks(Mode::Plain, &input, len));
            }),
            0,
            "throughput::hash_blocks of {len} B"
        );
        let mut hasher = Hasher::new(Mode::Plain, None);
        assert_eq!(
            allocated(|| {
                hasher.update(&bytes[..len]);
                std::hint::black_box(hasher.clone().finalize());
            }),
            0,
            "Hasher of {len} B"
        );
        assert_eq!(allocated(|| hasher.finalize_xof().fill(&mut out)), 0, "OutputReader after {len} B");
    }
    let batch = Batch::from_blocks(&input[..64], 64);
    let mut digests = vec![[0u8; 32]; batch.len()];
    assert_eq!(allocated(|| throughput::hash_many(Mode::Plain, &batch, &mut digests)), 0, "hash_many");

    // Every collection call — both short items and multi-chunk middle items —
    // uses bounded stack waves and allocates zero bytes on the heap.
    let lens = [0usize, 1, 63, 64, 65, 300, 700, 1000, 1024];
    let small: Vec<Vec<Block>> = (0..100).map(|i| blocks(lens[i % lens.len()], i as u8)).collect();
    let items: Vec<(&[Block], usize)> = small.iter().zip((0..100).map(|i| lens[i % lens.len()])).map(|(b, l)| (&b[..], l)).collect();
    let mut digests = vec![[0u8; 32]; items.len()];
    assert_eq!(allocated(|| throughput::hash_each(Mode::Plain, &items, &mut digests)), 0, "hash_each of 100 items of up to a chunk");
    let long = blocks(20 * 1024, 9);
    let longs: Vec<(&[Block], usize)> = (0..150).map(|i| (&long[..], [2 * 1024, 5 * 1024 + 1, 15 * 1024, 20 * 1024, 1024 + 1][i % 5])).collect();
    let mut digests = vec![[0u8; 32]; longs.len()];
    assert_eq!(
        counts(|| throughput::hash_each(Mode::Plain, &longs, &mut digests)),
        Counts::default(),
        "first collection of 150 messages of 2 to 20 chunks allocates nothing"
    );
    assert_eq!(counts(|| throughput::hash_each(Mode::Plain, &longs, &mut digests)), Counts::default(), "the same collection again");
    let mut mixed = items.clone();
    mixed.push((&long[..5 * 16], 5 * 1024));
    let mut digests_mixed = vec![[0u8; 32]; mixed.len()];
    assert_eq!(counts(|| throughput::hash_each(Mode::Plain, &mixed, &mut digests_mixed)), Counts::default(), "a smaller collection after it");
    for (item, digest) in longs.iter().zip(&digests).take(5) {
        assert_eq!(*digest, *blake3::hash(&Block::bytes(item.0)[..item.1]).as_bytes());
    }
    // Counter-tweaked BLINCS-0x63 primitives allocate nothing across Plain, Keyed, and TreeHasher.
    let t_key = [0x7eu8; 32];
    let t_tree = throughput::TreeHasher::new(Mode::Keyed(&t_key)).on_this_core();
    let chain_in = vec![[0x3au8; 16]; 64];
    let mut chain_out = vec![[0u8; 16]; 64];
    let mut rng_out = vec![[0u8; 32]; 64];
    assert_eq!(
        counts(|| {
            t_tree.compress_chains_16_strided_trunc16(&chain_in, 100, 16, 4, &mut chain_out);
            t_tree.compress_counter_range(&[], 100, &mut rng_out);
        }),
        Counts::default(),
        "counter-tweaked chains and counter range allocate nothing"
    );
}

#[test]
fn pipeline_allocates_nothing_after_creation() {
    use blake3_servil::throughput::{Event, Limits, Pipeline, ROOM_LEN, block_on};

    pool_ready(4);
    let mut pipeline = Pipeline::<usize, Vec<u8>>::new(Mode::Plain, Limits { messages: 8, rooms: 6 });
    let mut owned_bufs: Vec<Vec<u8>> = vec![vec![0x11; 64], vec![0x22; 200_000], vec![0x33; 1 << 20]];
    let lent_short = vec![0x44u8; 512];
    let lent_long = vec![0x55u8; (1 << 20) + 123];
    let custom_key = [0x77u8; 32];
    let custom_dk = blake3_servil::throughput::context_key("allocations custom derive");
    let mut batch_holder = Some((OwnedBatch::new(64, 512), vec![[0u8; 32]; 512].into_boxed_slice()));
    let stream_data = vec![0x66u8; 3 * ROOM_LEN + 700];

    let work = counts_with_workers(|| {
        for round in 0..3 {
            // 1. Multi-room streaming message + shared short rooms + abort
            block_on(async {
                let mut long_m = pipeline.message(100 + round, Some(stream_data.len() as u64)).await;
                for part in stream_data.chunks(ROOM_LEN) {
                    let mut r = pipeline.room().await;
                    r.bytes_mut()[..part.len()].copy_from_slice(part);
                    pipeline.commit(&mut long_m, &mut r, part.len());
                }
                pipeline.end(long_m);

                let mut r = pipeline.room().await;
                for s in 0..4 {
                    let mut m = pipeline.message(s, None).await;
                    r.bytes_mut()[..64].fill(s as u8);
                    pipeline.commit(&mut m, &mut r, 64);
                    if s == 2 {
                        pipeline.abort(m);
                    } else {
                        pipeline.end(m);
                    }
                }
            });

            // 2. Owned messages (Vecs moved in and recovered without reallocation),
            //    exercising both default `message` and per-message `message_with`.
            let mut owned_idx = 0usize;
            while let Some(buf) = owned_bufs.pop() {
                let m = match owned_idx % 3 {
                    0 => block_on(pipeline.message(200, None)),
                    1 => block_on(pipeline.message_with(Mode::Keyed(&custom_key), 200, None)),
                    _ => block_on(pipeline.message_with(Mode::DeriveKeyWith(&custom_dk), 200, None)),
                };
                owned_idx += 1;
                pipeline.owned(m, buf);
            }

            // 3. Batch moved in and recovered without reallocation
            let (b, d) = batch_holder.take().unwrap();
            let bm = block_on(pipeline.message(300, None));
            pipeline.batch(bm, b, d);

            // Drain events so far, recovering owned Vecs and Batch
            let mut got = 0;
            while got < 9 {
                if let Some(ev) = pipeline.next_event() {
                    got += 1;
                    match ev {
                        Event::Hashed { owner: Some(buf), .. } => owned_bufs.push(buf),
                        Event::Batch { batch, digests, .. } => batch_holder = Some((batch, digests)),
                        _ => {}
                    }
                } else {
                    block_on(pipeline.ready());
                }
            }

            // 4. Lent short + multi-piece messages
            for slice in [&lent_short[..], &lent_long[..]] {
                let m = block_on(pipeline.message(400, None));
                let guard = unsafe { pipeline.lent(m, slice) };
                block_on(pipeline.ready());
                drop(guard);
                assert!(matches!(pipeline.next_event(), Some(Event::Hashed { .. })));
            }
        }
    });

    assert_eq!(work, Counts::default(), "Pipeline allocated after creation: {work:?}");
}

/// Preparing a thread after a large `hash_each` collection (and an empty
/// collection) must not reallocate or grow already-sufficient thread-local
/// scratch buffers.
#[test]
fn prepare_after_large_and_empty_collection_allocates_nothing() {
    pool_ready(1);
    let data = blocks(2 * 1024, 9);
    let items: Vec<(&[Block], usize)> = vec![(&data, 2 * 1024); 4096];
    let mut out = vec![[0u8; 32]; 4096];
    throughput::hash_each(Mode::Plain, &items, &mut out);
    assert_eq!(out[0], *blake3::hash(Block::bytes(&data)).as_bytes());
    let mut empty: [[u8; 32]; 0] = [];
    throughput::hash_each(Mode::Plain, &[], &mut empty);
    let prep = counts(|| blake3_servil::initialize_multithreaded(std::num::NonZeroUsize::new(1)));
    assert_eq!(prep, Counts::default(), "already-sufficient TLS scratch must not reallocate: {prep:?}");
}

/// Repeated `initialize_multithreaded` after a real nonempty pooled job must
/// not reallocate or grow already-sufficient pool-piece scratch buffers.
#[test]
fn prepare_after_pooled_job_allocates_nothing() {
    pool_ready(4);
    let data = blocks(1 << 20, 13);
    let got = throughput::hash_multithreaded(Mode::Plain, &data, 1 << 20);
    assert_eq!(got, convenience::hash(Block::bytes(&data)));
    let prep = counts(|| blake3_servil::initialize_multithreaded(std::num::NonZeroUsize::new(4)));
    assert_eq!(prep, Counts::default(), "already-sufficient pool scratch must not reallocate after pooled job: {prep:?}");
}

/// Dropping `Pipeline`s across varied `Limits.rooms`, with pending batches,
/// surviving `Room`s, and surviving `Lent`s, must free every per-Pipeline
/// `PipeStorage` allocation (including `Rooms`, `groups`, `pieces`, `slots`,
/// and pending `Batch`/digest boxes) cleanly with zero leaked allocations
/// beyond the reused `PipeSlot`.
#[test]
fn dropping_pipeline_frees_storage_and_pending_batches_across_varied_limits() {
    use blake3_servil::throughput::{Limits, Pipeline, block_on};
    pool_ready(2);
    // Warm up one reusable PipeSlot (1024-action bucket).
    drop(Pipeline::<u32, [u8; 64]>::new(Mode::Plain, Limits { messages: 4, rooms: 0 }));

    // 1. Pending batch + per-Pipeline storage freed completely across one
    //    whole create -> submit -> drop window, with zero allocations in Drop.
    let mut drop_counts = Counts::default();
    let lifecycle = counts(|| {
        let mut pipe = Pipeline::<u32, [u8; 64]>::new(Mode::Plain, Limits { messages: 4, rooms: 2 });
        let msg = block_on(pipe.message(1, None));
        let (batch, digests) = (OwnedBatch::new(64, 2), vec![[0u8; 32]; 2].into_boxed_slice());
        pipe.batch(msg, batch, digests);
        drop_counts = counts(|| drop(pipe));
    });
    assert!(lifecycle.allocations > 0 && lifecycle.bytes > 0, "expected per-Pipeline + batch allocations: {lifecycle:?}");
    assert_eq!(drop_counts.allocations, 0, "Pipeline::drop must not allocate once PipeSlot is warmed: {drop_counts:?}");
    assert_eq!(drop_counts.reallocations, 0, "Pipeline::drop must not reallocate once PipeSlot is warmed: {drop_counts:?}");
    assert_eq!(lifecycle.deallocations, lifecycle.allocations, "whole create->submit->drop window must balance allocations and deallocations: {lifecycle:?}");
    assert_eq!(lifecycle.freed_bytes, lifecycle.bytes, "whole create->submit->drop window must free every allocated byte: {lifecycle:?}");

    // 2. Varying Limits.rooms (1..=40) reuses the single PipeSlot and frees every
    //    PipeStorage / Rooms allocation immediately on drop (#465). Completed
    //    `Lent` guards outliving their `Pipeline` pin zero `PipeStorage` bytes.
    let loan_buf = [0x3Cu8; 64];
    let mut surviving_lents = Vec::with_capacity(40);
    let varied = counts(|| {
        for rooms in 1..=40 {
            let mut p = Pipeline::<u32>::new(Mode::Plain, Limits { messages: 2, rooms });
            let mut m = block_on(p.message(rooms as u32, None));
            let mut r = block_on(p.room());
            r.bytes_mut()[..64].fill(rooms as u8);
            p.commit(&mut m, &mut r, 64);
            p.end(m);
            let m_lent = block_on(p.message(100 + rooms as u32, None));
            // Sound: `loan_buf` outlives every guard in `surviving_lents`.
            let guard = unsafe { p.lent(m_lent, &loan_buf) };
            let mut seen = 0;
            while seen < 2 {
                match p.next_event() {
                    Some(_) => seen += 1,
                    None => block_on(p.ready()),
                }
            }
            // Let `r` and `guard` outlive `p`; dropping `r` frees `PipeStorage`
            // immediately while `guard` remains alive.
            drop(p);
            drop(r);
            surviving_lents.push(guard);
        }
    });
    drop(surviving_lents);
    assert!(varied.allocations > 0 && varied.bytes > 0, "expected PipeStorage allocations across varied limits");
    assert_eq!(varied.failed_allocations, 0, "varied Limits.rooms should see zero failed allocations: {varied:?}");
    assert_eq!(varied.deallocations, varied.allocations, "varied Limits.rooms must free every PipeStorage allocation cleanly: {varied:?}");
    assert_eq!(varied.freed_bytes, varied.bytes, "varied Limits.rooms must free every PipeStorage byte while Lent guards survive: {varied:?}");
}

#[test]
fn failed_allocator_results_are_not_charged_as_live_memory() {
    // Exercise the GlobalAlloc implementation end-to-end: a declined fallible
    // allocation must still register in `failed_allocations` (so zero-alloc
    // assertions reject it) without charging live `allocations` or `bytes`.
    let mut v: Vec<u8> = Vec::new();
    let fail_alloc = counts(|| {
        DECLINE_NEXT.with(|f| f.set(true));
        assert!(v.try_reserve_exact(4096).is_err(), "declined alloc must fail try_reserve_exact");
    });
    assert_eq!(fail_alloc, Counts { failed_allocations: 1, ..Counts::default() }, "declined alloc must record failed_allocations without charging live memory");

    // Exercise a declined realloc through GlobalAlloc::realloc.
    let mut growing: Vec<u8> = Vec::with_capacity(64);
    let fail_realloc = counts(|| {
        DECLINE_NEXT.with(|f| f.set(true));
        assert!(growing.try_reserve_exact(8192).is_err(), "declined realloc must fail try_reserve_exact");
    });
    assert_eq!(fail_realloc, Counts { failed_allocations: 1, ..Counts::default() }, "declined realloc must record failed_allocations without moving bytes");
    drop(growing);

    let mut sentinel = 0u8;
    let non_null = core::ptr::addr_of_mut!(sentinel);
    let ok_alloc = counts(|| account_alloc(non_null, 4096));
    assert_eq!(ok_alloc, Counts { allocations: 1, bytes: 4096, ..Counts::default() });
    let ok_realloc = counts(|| account_realloc(non_null, 4096, 8192));
    assert_eq!(ok_realloc, Counts { reallocations: 1, bytes: 8192, freed_bytes: 4096, ..Counts::default() });
}
