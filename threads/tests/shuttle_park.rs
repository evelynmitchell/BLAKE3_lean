//! The pool's park and wake under Shuttle (src/park.rs, compiled here
//! beside Shuttle's primitives, so what is checked is the code the pool
//! runs; a copy would drift). Run it so:
//!
//!     RUSTFLAGS="--cfg shuttle" cargo test --release --test shuttle_park
//!
//! Without the cfg it compiles to nothing. Shuttle explores schedules under
//! sequential consistency, which SeqCst gives on every target BLAKE3-Servil
//! builds for, and models park and unpark; a lost wake (a worker parked
//! with work published and no one to wake it) is a deadlock it reports,
//! and a schedule it finds is reproducible from its seed.
//!
//! The model: a source is one counter of tasks published; workers take
//! tasks by decrementing it, and park through `park_unless` when none is
//! left; publishers add tasks and, as the pool's publishers do, wake a
//! parked worker when any is parked. Every published task is taken.
#![cfg(shuttle)]

/// This execution's operations, for trace validation of Park.tla: the
/// parked word and the owed word (park.rs's atomics, in the order Park::new
/// makes them), parks, and the test's `published`. Logged only while
/// `ON` (owed_wakes_cascade), each atomic operation from inside Shuttle's
/// own step (a `fetch_update`): Shuttle switches threads before and after
/// an atomic operation, never within one, so the log's order is theirs.
mod log {
    std::thread_local! {
        pub static ON: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
        static LOG: core::cell::RefCell<Vec<String>> = const { core::cell::RefCell::new(Vec::new()) };
        pub static MADE: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
    }

    pub fn log(what: &str, op: String) {
        if ON.with(|o| o.get()) {
            let id = format!("{:?}", shuttle::thread::current().id());
            LOG.with(|l| l.borrow_mut().push(format!("{id}|{what}|{op}")));
        }
    }

    pub fn start() {
        LOG.with(|l| l.borrow_mut().clear());
        MADE.with(|m| m.set(0));
        ON.with(|o| o.set(true));
    }

    /// The finished execution's log, a line, appended to $PARK_TRACE's
    /// file in one write.
    pub fn write() {
        ON.with(|o| o.set(false));
        let lines = LOG.with(|l| core::mem::take(&mut *l.borrow_mut()));
        if let Some(path) = std::env::var_os("PARK_TRACE") {
            use std::io::Write;
            let mut f = std::fs::OpenOptions::new().create(true).append(true).open(path).unwrap();
            f.write_all(format!("{}\n", lines.join(";")).as_bytes()).unwrap();
        }
    }
}

/// Shuttle's primitives, under the names src/park.rs imports them by.
mod park_sync {
    pub use shuttle::sync::atomic::{Ordering, fence};

    /// park.rs's words, each operation logged (`log`): `word` 0 the
    /// parked bits, 1 the owed wakes.
    pub struct AtomicU64(shuttle::sync::atomic::AtomicU64, usize);

    impl AtomicU64 {
        pub fn new(v: u64) -> Self {
            AtomicU64(shuttle::sync::atomic::AtomicU64::new(v), crate::log::MADE.with(|m| m.replace(m.get() + 1)))
        }
        fn op(&self, o: Ordering, f: impl Fn(u64) -> Option<u64>, what: impl Fn(u64) -> String) -> Result<u64, u64> {
            self.0.fetch_update(o, o, |x| {
                crate::log::log(&format!("word{}", self.1), what(x));
                f(x)
            })
        }
        pub fn load(&self, o: Ordering) -> u64 {
            self.op(o, |_| None, |x| format!("load {x}")).unwrap_or_else(|x| x)
        }
        pub fn fetch_or(&self, v: u64, o: Ordering) -> u64 {
            self.op(o, |x| Some(x | v), |x| format!("or {x} {v}")).unwrap_or_else(|x| x)
        }
        pub fn fetch_and(&self, v: u64, o: Ordering) -> u64 {
            self.op(o, |x| Some(x & v), |x| format!("and {x} {v}")).unwrap_or_else(|x| x)
        }
        pub fn swap(&self, v: u64, o: Ordering) -> u64 {
            self.op(o, |_| Some(v), |x| format!("swap {x} {v}")).unwrap_or_else(|x| x)
        }
        pub fn compare_exchange(&self, current: u64, new: u64, o: Ordering, _f: Ordering) -> Result<u64, u64> {
            self.op(o, |x| (x == current).then_some(new), |x| format!("cas {x} {current} {new}"))
        }
    }

    pub mod thread {
        pub use shuttle::thread::{Thread, current};
        /// Logged as it returns: no switch between.
        pub fn park() {
            shuttle::thread::park();
            crate::log::log("park", String::new());
        }
    }

    /// A once-set cell, as std's OnceLock (which Shuttle lacks): set once,
    /// read many; behind Shuttle's Mutex so the model sees the handoff.
    pub struct OnceLock<T>(shuttle::sync::Mutex<Option<T>>);

    impl<T: Clone> OnceLock<T> {
        pub fn new() -> Self {
            OnceLock(shuttle::sync::Mutex::new(None))
        }
        pub fn set(&self, value: T) -> Result<(), T> {
            let mut slot = self.0.lock().unwrap();
            if slot.is_some() {
                return Err(value);
            }
            *slot = Some(value);
            Ok(())
        }
        pub fn get(&self) -> Option<T> {
            self.0.lock().unwrap().clone()
        }
    }
}

#[path = "../src/aligned.rs"]
#[allow(dead_code)]
mod aligned;

#[path = "../src/park.rs"]
#[allow(dead_code)]
mod park;

use park::{FANOUT, Park};
use shuttle::sync::Arc;
use shuttle::sync::atomic::{AtomicUsize, Ordering};
use shuttle::thread;

/// `workers` workers and `publishers` publishers of `each` tasks: every
/// task is taken, on every schedule Shuttle tries.
fn run(workers: usize, publishers: usize, each: usize) {
    let total = publishers * each;
    shuttle::check_pct(
        move || {
            let park = Arc::new(Park::new(workers, FANOUT));
            let published = Arc::new(AtomicUsize::new(0));
            let taken = Arc::new(AtomicUsize::new(0));
            let mut threads = Vec::new();
            for me in 0..workers {
                let (park, published, taken) = (park.clone(), published.clone(), taken.clone());
                threads.push(thread::spawn(move || {
                    park.register(me);
                    loop {
                        // Take one task if any is published.
                        let p = published.load(Ordering::SeqCst);
                        let t = taken.load(Ordering::SeqCst);
                        if t < p {
                            if taken.compare_exchange(t, t + 1, Ordering::SeqCst, Ordering::SeqCst).is_ok() && t + 1 == total {
                                park.wake_one(); // the last task: let the rest leave too
                            }
                            if t + 1 == total {
                                return;
                            }
                            continue;
                        }
                        if taken.load(Ordering::SeqCst) == total {
                            return;
                        }
                        // None: park unless work shows, as the pool's worker does.
                        let visible = || taken.load(Ordering::SeqCst) < published.load(Ordering::SeqCst) || taken.load(Ordering::SeqCst) == total;
                        if park.park_unless(me, visible) {
                            park.pay_owed();
                        }
                    }
                }));
            }
            for _ in 0..publishers {
                let (park, published) = (park.clone(), published.clone());
                threads.push(thread::spawn(move || {
                    for _ in 0..each {
                        published.fetch_add(1, Ordering::SeqCst);
                        // As the pool's publishers: a wake, if any worker is parked.
                        park.wake_one();
                    }
                }));
            }
            for t in threads {
                t.join().unwrap();
            }
            assert_eq!(taken.load(Ordering::SeqCst), total);
        },
        3000,
        3,
    );
}

#[test]
fn one_worker_one_publisher() {
    run(1, 1, 2);
}

#[test]
fn two_workers_one_publisher() {
    run(2, 1, 3);
}

#[test]
fn two_workers_two_publishers() {
    run(2, 2, 2);
}

/// The test's `published`, its loads and stores logged (`log`).
struct Published(AtomicUsize);

impl Published {
    fn load(&self) -> usize {
        self.0
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |x| {
                log::log("published", format!("load {x}"));
                None
            })
            .unwrap_or_else(|x| x)
    }
    fn store(&self, v: usize) {
        let _ = self.0.fetch_update(Ordering::SeqCst, Ordering::SeqCst, |x| {
            log::log("published", format!("store {x} {v}"));
            Some(v)
        });
    }
}

/// wake_for owes wakes that cascade: with three workers parked, three
/// pieces published at once, and a fan-out of one, the publisher wakes one,
/// each woken worker the next, and every worker is woken. Its schedules are
/// logged and, with `PARK_TRACE` set, written to that file, a line a
/// schedule: tools/verify/tla/check.py checks each is a behavior of
/// Park.tla (trace validation, ParkTrace.tla).
#[test]
fn owed_wakes_cascade() {
    shuttle::check_pct(
        || {
            log::start();
            let park = Arc::new(Park::new(3, 1));
            let published = Arc::new(Published(AtomicUsize::new(0)));
            let woken = Arc::new(AtomicUsize::new(0));
            let mut threads = Vec::new();
            for me in 0..3 {
                let (park, published, woken) = (park.clone(), published.clone(), woken.clone());
                threads.push(thread::spawn(move || {
                    park.register(me);
                    if park.park_unless(me, || published.load() > 0) {
                        park.pay_owed();
                    }
                    woken.fetch_add(1, Ordering::SeqCst);
                }));
            }
            let (p, pub2) = (park.clone(), published.clone());
            threads.push(thread::spawn(move || {
                pub2.store(3);
                p.wake_for(3);
            }));
            for t in threads {
                t.join().unwrap();
            }
            assert_eq!(woken.load(Ordering::SeqCst), 3);
            log::write();
        },
        3000,
        3,
    );
}

/// Two wakers at once, two workers parked: each waker's wake lands on a
/// different worker (a waker that counts a bit another cleared as its own
/// leaves one worker parked, and this deadlocks).
#[test]
fn two_wakers_wake_two_workers() {
    shuttle::check_pct(
        || {
            let park = Arc::new(Park::new(2, FANOUT));
            let go = Arc::new(AtomicUsize::new(0));
            let mut threads = Vec::new();
            for me in 0..2 {
                let (park, go) = (park.clone(), go.clone());
                threads.push(thread::spawn(move || {
                    park.register(me);
                    if park.park_unless(me, || go.load(Ordering::SeqCst) == 2) {
                        park.pay_owed();
                    }
                }));
            }
            for _ in 0..2 {
                let (park, go) = (park.clone(), go.clone());
                threads.push(thread::spawn(move || {
                    go.fetch_add(1, Ordering::SeqCst);
                    while !park.wake_one() {
                        if go.load(Ordering::SeqCst) == 2 && park.parked_count() == 0 {
                            return;
                        }
                        thread::yield_now();
                    }
                }));
            }
            for t in threads {
                t.join().unwrap();
            }
        },
        3000,
        3,
    );
}

/// The wakes spread as a tree: five workers parked, then five pieces
/// published, a fan-out of two. Every worker is woken, no waker (the
/// publisher or a woken worker) makes more than two wakes, and the wakes
/// they report add up to the five made.
#[test]
fn wakes_fan_out_no_waker_makes_more_than_its_share() {
    shuttle::check_pct(
        || {
            let park = Arc::new(Park::new(5, 2));
            let woken = Arc::new(AtomicUsize::new(0));
            let most = Arc::new(AtomicUsize::new(0));
            let made = Arc::new(AtomicUsize::new(0));
            let mut threads = Vec::new();
            for me in 0..5 {
                let (park, woken, most, made) = (park.clone(), woken.clone(), most.clone(), made.clone());
                threads.push(thread::spawn(move || {
                    park.register(me);
                    // Woken, never by finding the work: the handshake that
                    // passes a wake on is the other tests'; here every wake
                    // is one a waker counts.
                    if park.park_unless(me, || false) {
                        let paid = park.pay_owed();
                        most.fetch_max(paid, Ordering::SeqCst);
                        made.fetch_add(paid, Ordering::SeqCst);
                    }
                    woken.fetch_add(1, Ordering::SeqCst);
                }));
            }
            let (p, most2, made2) = (park.clone(), most.clone(), made.clone());
            threads.push(thread::spawn(move || {
                // All five bits set first, so the publisher counts every
                // worker parked and wakes for all five.
                while p.parked_count() < 5 {
                    thread::yield_now();
                }
                let direct = p.wake_for(5);
                most2.fetch_max(direct, Ordering::SeqCst);
                made2.fetch_add(direct, Ordering::SeqCst);
            }));
            for t in threads {
                t.join().unwrap();
            }
            assert_eq!(woken.load(Ordering::SeqCst), 5, "every worker woken");
            assert!(most.load(Ordering::SeqCst) <= 2, "no waker makes more than its fan-out");
            // Each wake counted once, by the waker that made it: the counts
            // the share bound reads are the wakes made.
            assert_eq!(
                made.load(Ordering::SeqCst),
                5,
                "every wake accounted for (most {}, woken {})",
                most.load(Ordering::SeqCst),
                woken.load(Ordering::SeqCst)
            );
        },
        3000,
        3,
    );
}

/// Coincident publishers and payers: two publishers issue fan-out wakes while
/// woken workers pay owed wakes concurrently across two rounds. An empty-scan
/// clear from an earlier round must never ABA-clear freshly published debt.
#[test]
fn coincident_publishers_and_payers_keep_fresh_fanout() {
    shuttle::check_pct(
        || {
            let park = Arc::new(Park::new(4, 1));
            let published = Arc::new(AtomicUsize::new(0));
            let done = Arc::new(AtomicUsize::new(0));
            let mut threads = Vec::new();
            for me in 0..4 {
                let (park, published, done) = (park.clone(), published.clone(), done.clone());
                threads.push(thread::spawn(move || {
                    park.register(me);
                    for round in 1..=2 {
                        if park.park_unless(me, || published.load(Ordering::SeqCst) >= round) {
                            park.pay_owed();
                        }
                        done.fetch_add(1, Ordering::SeqCst);
                    }
                }));
            }
            let mut pubs = Vec::new();
            for round in 1..=2 {
                let (park, published, done) = (park.clone(), published.clone(), done.clone());
                pubs.push(thread::spawn(move || {
                    if round == 2 {
                        while done.load(Ordering::SeqCst) < 4 {
                            thread::yield_now();
                        }
                    }
                    published.store(round, Ordering::SeqCst);
                    park.wake_for(4);
                }));
            }
            for t in pubs {
                t.join().unwrap();
            }
            for t in threads {
                t.join().unwrap();
            }
            assert_eq!(done.load(Ordering::SeqCst), 8);
        },
        3000,
        3,
    );
}
