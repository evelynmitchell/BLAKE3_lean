//! A job's finish line: how many of a source's pieces are published and
//! how many finished, and the handshake between the caller waiting for
//! its last piece and the worker that finishes it. The one place a wake
//! can be lost, so the one place Shuttle checks every schedule it can:
//! `tests/shuttle_finish.rs` compiles this same file beside a `finish_sync`
//! of Shuttle's atomics, mutex and threads, where the library's `finish_sync`
//! is the standard library's. Nothing here names the rest of the crate,
//! so that the two builds see one source.
//!
//! Every atomic operation in this file is SeqCst. (One field,
//! `published`, is also written and read in `lanes.rs`: a Release store
//! before a SeqCst fence, Acquire loads, and its one writer's own
//! Relaxed loads, for the reasons given there.
//! The model stores it SeqCst, as this file's tests do, so those
//! orderings are outside what the model checks.) Shuttle (like a reader) assumes one total
//! order of the operations; a weaker ordering would open a class of bug
//! the model cannot see, and Sam Shackleton found one (October 24): a
//! Relaxed count load let `wait` return on its polling path before the
//! finished pieces' outputs were visible to the caller. One ordering, the
//! one the model checks, and the test below holds the file to it.
//!
//! The handshake lives in one word: the count of pieces finished, and in
//! its top bit whether the caller sleeps. The waiter sets the bit with
//! one read-modify-write and reads the count it came with; the finisher
//! adds its pieces with one and reads the bit it came with. Every
//! read-modify-write on one word sees the one before it, so exactly one
//! of the two sees the other's: the finisher sees the sleeper and
//! unparks, or the sleeper sees the count complete and returns. A word
//! apart for the flag would need the two sides' stores and loads in one
//! total order (SeqCst), which a reader must reason about; one word
//! needs only its own read-modify-writes.
//!
// The primitives come from the including module: the library's
// `finish_sync` is the standard library's, the Shuttle test's is Shuttle's.
use super::aligned::Aligned128 as Line;
use super::finish_sync::{AtomicUsize, Mutex, Ordering, thread};

/// The top bit of `state`: the caller is parked, waiting.
pub(crate) const SLEEPING: usize = 1 << (usize::BITS - 1);

pub(crate) struct Finish {
    /// The number past the last piece or task published.
    pub(crate) published: Line<AtomicUsize>,
    /// The pieces finished, all the source's jobs', and SLEEPING.
    state: Line<AtomicUsize>,
    /// The waiting thread: behind a lock, since the worker finishing the
    /// last piece may read it as the source passes to another thread (an
    /// unpark that reaches the new owner is a harmless spurious wake).
    owner: Mutex<Option<thread::Thread>>,
}

impl Finish {
    pub(crate) fn new() -> Finish {
        Finish { published: Line(AtomicUsize::new(0)), state: Line(AtomicUsize::new(0)), owner: Mutex::new(None) }
    }

    /// The pieces finished so far.
    pub(crate) fn finished_count(&self) -> usize {
        self.state.load(Ordering::SeqCst) & !SLEEPING
    }

    /// The thread that waits on this source from now on.
    pub(crate) fn own(&self) {
        *self.owner.lock().unwrap() = Some(thread::current());
    }

    /// Count `n` pieces finished (their outputs written before); the last
    /// one wakes a caller parked for it.
    pub(crate) fn finished(&self, n: usize) {
        let before = self.state.fetch_add(n, Ordering::SeqCst);
        if before & SLEEPING != 0 && (before & !SLEEPING) + n == self.published.load(Ordering::SeqCst) {
            if let Some(owner) = &*self.owner.lock().unwrap() {
                #[cfg(all(test, not(shuttle)))]
                tests::UNPARKS.with(|u| u.set(u.get() + 1));
                owner.unpark();
            }
        }
    }

    /// Wait until the count reaches `target`: `poll` a while (it returns
    /// false when the while is up), then parked until the worker finishing
    /// the last piece unparks this thread.
    pub(crate) fn wait(&self, target: usize, mut poll: impl FnMut() -> bool) {
        assert!(target < SLEEPING, "Finish target must stay below the SLEEPING flag bit");
        loop {
            if self.finished_count() >= target {
                return;
            }
            if !poll() {
                break;
            }
        }
        // The bit and the count in one read: a finisher after this sees
        // the bit; one before it left its count here.
        let mut count = self.state.fetch_or(SLEEPING, Ordering::SeqCst) & !SLEEPING;
        while count < target {
            thread::park();
            count = self.finished_count();
        }
        self.state.fetch_and(!SLEEPING, Ordering::SeqCst);
    }
}

// The standard library's test alone: under Shuttle (tests/shuttle_finish.rs)
// the file compiles beside Shuttle's primitives, which have no sleep.
#[cfg(all(test, not(shuttle)))]
mod tests {
    use super::*;
    use std::sync::Arc;

    std::thread_local! {
        /// The owner unparks finished() made on this thread.
        pub(super) static UNPARKS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
    }

    /// finished() unparks the owner only when it sleeps and the count is
    /// complete. Any other unpark is a system call a piece for a wake the
    /// owner sleeps through, which no result shows, so only the count tells
    /// (BLAKE3 #219).
    #[test]
    fn finished_unparks_only_a_sleeper_on_the_last_piece() {
        let finish = Finish::new();
        finish.own();
        finish.published.store(3, Ordering::SeqCst);
        UNPARKS.with(|u| u.set(0));
        // No sleeper: the last piece wakes nobody.
        for _ in 0..3 {
            finish.finished(1);
        }
        assert_eq!(UNPARKS.with(|u| u.get()), 0, "no sleeper, no unpark");
        // A sleeper (its bit, as wait() sets it): only the last piece wakes it.
        finish.published.store(6, Ordering::SeqCst);
        finish.state.fetch_or(SLEEPING, Ordering::SeqCst);
        finish.finished(1);
        finish.finished(1);
        assert_eq!(UNPARKS.with(|u| u.get()), 0, "a sleeper is not woken before its count is complete");
        finish.finished(1);
        assert_eq!(UNPARKS.with(|u| u.get()), 1, "the last piece wakes the sleeper once");
        // The token this thread was handed, taken so it outlives no test.
        thread::park();
    }

    /// The handshake files use one ordering, SeqCst, the one the model
    /// checker assumes; this fires on any other, with the reason above.
    #[test]
    fn every_atomic_in_the_handshake_files_is_seqcst() {
        // Check a Rust source text (ignoring `//` line comments, nested `/* */`
        // block comments, string/raw-string literals, and char literals) for
        // any `Ordering :: <Variant>` token whose variant is not `SeqCst`.
        // Kept inside this `#[test]` function so `cargo-mutants` does not
        // mutate test-only parser helpers inside `#[cfg(all(test, not(shuttle)))]`.
        let non_seqcst_lines = |text: &str| -> std::vec::Vec<(usize, std::string::String)> {
            let b = text.as_bytes();
            let n = b.len();
            let mut stripped = std::vec::Vec::with_capacity(n);
            let mut i = 0;
            let mut block_depth = 0usize;
            while i < n {
                if block_depth > 0 {
                    if b[i] == b'/' && i + 1 < n && b[i + 1] == b'*' {
                        block_depth += 1;
                        stripped.extend_from_slice(b"  ");
                        i += 2;
                    } else if b[i] == b'*' && i + 1 < n && b[i + 1] == b'/' {
                        block_depth -= 1;
                        stripped.extend_from_slice(b"  ");
                        i += 2;
                    } else {
                        stripped.push(if b[i] == b'\n' { b'\n' } else { b' ' });
                        i += 1;
                    }
                    continue;
                }
                if b[i] == b'/' && i + 1 < n && b[i + 1] == b'/' {
                    while i < n && b[i] != b'\n' {
                        stripped.push(b' ');
                        i += 1;
                    }
                } else if b[i] == b'/' && i + 1 < n && b[i + 1] == b'*' {
                    block_depth = 1;
                    stripped.extend_from_slice(b"  ");
                    i += 2;
                } else if b[i] == b'r' && i + 1 < n && (b[i + 1] == b'"' || b[i + 1] == b'#') {
                    let mut j = i + 1;
                    while j < n && b[j] == b'#' {
                        j += 1;
                    }
                    if j < n && b[j] == b'"' {
                        let hashes = j - (i + 1);
                        let start = i;
                        i = j + 1;
                        while i < n {
                            if b[i] == b'"' && i + 1 + hashes <= n && b[i + 1..i + 1 + hashes].iter().all(|&c| c == b'#') {
                                i += 1 + hashes;
                                break;
                            }
                            i += 1;
                        }
                        for &ch in &b[start..i] {
                            stripped.push(if ch == b'\n' { b'\n' } else { b' ' });
                        }
                        continue;
                    }
                    stripped.push(b[i]);
                    i += 1;
                } else if b[i] == b'"' {
                    stripped.push(b' ');
                    i += 1;
                    while i < n {
                        if b[i] == b'\\' && i + 1 < n {
                            stripped.push(if b[i] == b'\n' { b'\n' } else { b' ' });
                            stripped.push(if b[i + 1] == b'\n' { b'\n' } else { b' ' });
                            i += 2;
                        } else if b[i] == b'"' {
                            stripped.push(b' ');
                            i += 1;
                            break;
                        } else {
                            stripped.push(if b[i] == b'\n' { b'\n' } else { b' ' });
                            i += 1;
                        }
                    }
                } else if b[i] == b'\'' {
                    // Skip char literal (`'a'`, `'"'`, `'\''`, `'\x7f'`, `'\u{...}'`), not lifetimes (`'a`).
                    let mut j = i + 1;
                    if j < n && b[j] == b'\\' {
                        j += 2;
                        while j < n && b[j] != b'\'' && b[j] != b'\n' {
                            j += 1;
                        }
                        if j < n && b[j] == b'\'' {
                            for _ in i..=j {
                                stripped.push(b' ');
                            }
                            i = j + 1;
                            continue;
                        }
                    } else if j + 1 < n && b[j] != b'\'' && b[j] != b'\n' {
                        let ch_len = text[j..].chars().next().map_or(1, char::len_utf8);
                        if j + ch_len < n && b[j + ch_len] == b'\'' {
                            for _ in i..=(j + ch_len) {
                                stripped.push(b' ');
                            }
                            i = j + ch_len + 1;
                            continue;
                        }
                    }
                    stripped.push(b[i]);
                    i += 1;
                } else {
                    stripped.push(b[i]);
                    i += 1;
                }
            }
            let clean = std::str::from_utf8(&stripped).expect("ASCII-only replacements preserve UTF-8");
            let mut bad = std::vec::Vec::new();
            let orig_lines: std::vec::Vec<&str> = text.lines().collect();
            let mut line_no = 1usize;
            // Use Unicode-aware identifier continuations (including combining
            // marks such as U+0301 in XID_Continue) and Rust Pattern_White_Space
            // boundaries so `const AcquireΔ` and `const Acquire\u{0301}` are
            // single identifiers (not `Acquire`) and U+200E/U+200F between
            // `Ordering` and `as` cannot hide an import alias.
            let is_rust_ws = |ch: char| ch.is_whitespace() || matches!(ch, '\u{200E}' | '\u{200F}');
            let is_ident_char = |ch: char| {
                if ch.is_ascii() { ch.is_ascii_alphanumeric() || ch == '_' } else { !is_rust_ws(ch) }
            };
            let mut k = 0;
            while k < clean.len() {
                let ch = clean[k..].chars().next().unwrap();
                if ch == '\n' {
                    line_no += 1;
                    k += 1;
                    continue;
                }
                if is_ident_char(ch) {
                    let start = k;
                    while k < clean.len() {
                        let c = clean[k..].chars().next().unwrap();
                        if !is_ident_char(c) {
                            break;
                        }
                        k += c.len_utf8();
                    }
                    let ident = &clean[start..k];
                    // Reject any standalone weaker ordering variant identifier
                    // regardless of how `Ordering` was imported (`O::Acquire`,
                    // `use Ordering::Relaxed`, `use Ordering::*`, etc.).
                    if matches!(ident, "Relaxed" | "Acquire" | "Release" | "AcqRel") {
                        bad.push((line_no, orig_lines.get(line_no - 1).copied().unwrap_or("").trim().to_string()));
                        continue;
                    }
                    if ident == "Ordering" {
                        let mut m = k;
                        while m < clean.len() {
                            let c = clean[m..].chars().next().unwrap();
                            if !is_rust_ws(c) {
                                break;
                            }
                            m += c.len_utf8();
                        }
                        // Forbid renaming `Ordering` (`use ...::Ordering as O;`) or
                        // mentioning any `Ordering :: <Variant>` other than `SeqCst`.
                        if clean[m..].starts_with("as") && clean[m + 2..].chars().next().is_none_or(|c| !is_ident_char(c)) {
                            bad.push((line_no, orig_lines.get(line_no - 1).copied().unwrap_or("").trim().to_string()));
                            continue;
                        }
                        if clean[m..].starts_with("::") {
                            m += 2;
                            while m < clean.len() {
                                let c = clean[m..].chars().next().unwrap();
                                if !is_rust_ws(c) {
                                    break;
                                }
                                m += c.len_utf8();
                            }
                            let v_start = m;
                            while m < clean.len() {
                                let c = clean[m..].chars().next().unwrap();
                                if !is_ident_char(c) {
                                    break;
                                }
                                m += c.len_utf8();
                            }
                            if &clean[v_start..m] != "SeqCst" {
                                bad.push((line_no, orig_lines.get(line_no - 1).copied().unwrap_or("").trim().to_string()));
                            }
                            k = m;
                            continue;
                        }
                    }
                    continue;
                }
                k += ch.len_utf8();
            }
            bad
        };

        // Positive and negative controls: mixed CAS, trailing comment spoof,
        // whitespace around `::`, char literal `'"'`, block comments,
        // `Ordering as O` (including Unicode Pattern_White_Space), Unicode
        // identifier boundaries (`AcquireΔ`), and bare/glob-imported weaker variants.
        assert!(non_seqcst_lines("a.compare_exchange(0, 1, Ordering::SeqCst, Ordering::SeqCst);").is_empty());
        assert!(non_seqcst_lines("/* Ordering::Relaxed Acquire */\nlet c = '\"'; a.load(Ordering::SeqCst);").is_empty());
        assert!(non_seqcst_lines("const Acquire\u{0394}: usize = 0; a.load(Ordering::SeqCst);").is_empty());
        assert!(non_seqcst_lines("const Acquire\u{0301}: usize = 0; a.load(Ordering::SeqCst);").is_empty());
        assert_eq!(non_seqcst_lines("a.compare_exchange(0, 1, Ordering::SeqCst, Ordering::Relaxed);").len(), 1);
        assert_eq!(non_seqcst_lines("a.load(Ordering::Acquire); // Ordering::SeqCst").len(), 1);
        assert_eq!(non_seqcst_lines("let c = '\"'; a.load(Ordering :: Relaxed);").len(), 1);
        assert_eq!(non_seqcst_lines("use core::sync::atomic::Ordering as O;\na.load(O::Acquire);").len(), 2);
        assert_eq!(non_seqcst_lines("use core::sync::atomic::Ordering\u{200E}as Dummy;").len(), 1);
        assert_eq!(non_seqcst_lines("a.load(O::Release);").len(), 1);
        assert_eq!(non_seqcst_lines("a.swap(1, AcqRel);").len(), 1);
        assert_eq!(non_seqcst_lines("use core::sync::atomic::Ordering::*;").len(), 1);
        // Read at run time, not embedded (include_str!), so the test binary
        // holds none of the files' text: an embedded copy changed with every
        // mutant of them, and code_hash.py found none same code (#219).
        for name in ["finish.rs", "park.rs", "waker.rs"] {
            let text = std::fs::read_to_string(std::format!("{}/src/{name}", env!("CARGO_MANIFEST_DIR"))).expect("the file, beside the crate's manifest");
            if let Some((line_no, line)) = non_seqcst_lines(&text).into_iter().next() {
                panic!("{name}:{line_no}: {line} (every atomic here is SeqCst: see finish.rs's head)");
            }
        }
    }

    /// A wake with no piece behind it, as the operating system may give
    /// (std::thread::park allows spurious wakeups), sends the waiter back
    /// to sleep: it returns only once the count is complete. Loom's park
    /// has no spurious wakes, so this is the standard library's test.
    #[test]
    fn a_spurious_wake_is_slept_through() {
        let finish = Arc::new(Finish::new());
        finish.published.store(2, Ordering::SeqCst);
        let returned = Arc::new(AtomicUsize::new(0));
        let waiter = {
            let (finish, returned) = (finish.clone(), returned.clone());
            thread::spawn(move || {
                finish.own();
                finish.wait(2, || false);
                returned.store(1, Ordering::SeqCst);
            })
        };
        let handle = waiter.thread().clone();
        // Spurious wakes while one piece is still to come: the waiter
        // must not return.
        finish.finished(1);
        for _ in 0..20 {
            handle.unpark();
            thread::sleep(std::time::Duration::from_millis(1));
            assert_eq!(returned.load(Ordering::SeqCst), 0, "the waiter returned before its count was complete");
        }
        finish.finished(1);
        waiter.join().unwrap();
        assert_eq!(returned.load(Ordering::SeqCst), 1);
        assert_eq!(finish.finished_count(), 2);
    }

    #[test]
    #[should_panic(expected = "SLEEPING")]
    fn wait_rejects_target_reaching_sleeping_bit() {
        let finish = Finish::new();
        finish.wait(SLEEPING, || false);
    }
}
