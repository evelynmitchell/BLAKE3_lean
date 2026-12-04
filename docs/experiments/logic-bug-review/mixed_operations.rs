//! Differential state-machine test of the public Hasher against official BLAKE3.
use blake3_servil_core::convenience::Hasher;
use blake3_servil_core::{Mode, throughput};
use std::io::{Read, Seek, SeekFrom, Write};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn pick<T: Copy>(&mut self, xs: &[T]) -> T {
        xs[self.below(xs.len() as u64) as usize]
    }
}

const G: usize = 16 * 1024;
const KEY: [u8; 32] = *b"0123456789abcdefghijklmnopqrstuv";
const CONTEXT: &str = "logic 2026-12-03 differential test";

#[derive(Clone, Copy, PartialEq, Debug)]
enum M {
    Plain,
    Keyed,
    Derive,
    DeriveWith,
}

fn new_hasher(m: M, ck: &blake3_servil_core::ContextKey) -> Hasher {
    Hasher::new(
        match m {
            M::Plain => Mode::Plain,
            M::Keyed => Mode::Keyed(&KEY),
            M::Derive => Mode::DeriveKey(CONTEXT),
            M::DeriveWith => Mode::DeriveKeyWith(ck),
        },
        None,
    )
}

fn reference(m: M, msg: &[u8]) -> blake3::OutputReader {
    let mut h = match m {
        M::Plain => blake3::Hasher::new(),
        M::Keyed => blake3::Hasher::new_keyed(&KEY),
        M::Derive | M::DeriveWith => blake3::Hasher::new_derive_key(CONTEXT),
    };
    h.update(msg);
    h.finalize_xof()
}

/// A piece length, biased to the boundaries the Hasher treats apart.
fn len(r: &mut Rng, big: bool) -> usize {
    let near = |r: &mut Rng, x: usize| (x as i64 + r.pick(&[-65i64, -64, -1, 0, 0, 1, 63, 64, 65, 1023, 1024, 1025])).max(0) as usize;
    let k = r.below(if big { 12 } else { 8 });
    let x = r.next();
    let y = r.next();
    let base = match k {
        0 => return (x % 66) as usize,
        1 => 1024,
        2 => (x % 17) as usize * 1024,
        3 => G,
        4 => return (x % (3 * G as u64)) as usize,
        5 => (x % 5) as usize * G,
        6 => return [0usize, 1, 64, 1024, G, 2 * G][(x % 6) as usize],
        7 => return (x % 1500) as usize,
        8 => return (x % 40) as usize * G,
        9 => (x % 70) as usize * G,
        10 => return (1usize << (x % 8)) * G,
        _ => ((1usize << (x % 9)) * G).saturating_sub(G * (y % 3) as usize),
    };
    near(r, base)
}

struct S {
    h: Hasher,
    m: M,
    msg: Vec<u8>,
}

static CHECKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MAXLEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
fn check(s: &S, r: &mut Rng, what: &str, seed: u64, step: usize) {
    CHECKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    BYTES.fetch_add(s.msg.len() as u64, std::sync::atomic::Ordering::Relaxed);
    MAXLEN.fetch_max(s.msg.len() as u64, std::sync::atomic::Ordering::Relaxed);
    if std::env::var_os("LOGIC_FAULT").is_some() && s.msg.len() > 40000 {
        let mut bad = s.msg.clone();
        bad[20000] ^= 1;
        let mut want = [0u8; 32];
        reference(s.m, &bad).fill(&mut want);
        assert!(s.h.finalize().as_bytes() == &want, "seed {seed} step {step}: planted fault seen");
    }
    let mut want = [0u8; 32];
    reference(s.m, &s.msg).fill(&mut want);
    assert!(s.h.finalize().as_bytes() == &want, "seed {seed} step {step} {what}: finalize differs, mode {:?} len {}", s.m, s.msg.len());
    if r.below(3) == 0 {
        let mut ours = s.h.finalize_xof();
        let mut theirs = reference(s.m, &s.msg);
        for _ in 0..1 + r.below(4) {
            let pos = match r.below(5) {
                0 => ours.position(),
                1 => r.below(300),
                2 => r.below(1 << 20),
                3 => r.below(64) * 64 + r.pick(&[0u64, 1, 63]),
                _ => (r.next() >> r.below(40)) & !(1 << 63),
            };
            if r.below(2) == 0 {
                ours.set_position(pos);
            } else {
                ours.seek(SeekFrom::Start(pos)).unwrap();
            }
            theirs.set_position(pos);
            let n = r.pick(&[0usize, 1, 31, 32, 63, 64, 65, 127, 128, 129, 1000, 2048, 2049, 4159]);
            let (mut a, mut b) = (vec![0u8; n], vec![0u8; n]);
            if r.below(2) == 0 {
                ours.fill(&mut a);
            } else {
                ours.read_exact(&mut a).unwrap();
            }
            theirs.fill(&mut b);
            assert!(a == b, "seed {seed} step {step} {what}: xof differs at {pos} for {n}, mode {:?} len {}", s.m, s.msg.len());
            assert_eq!(ours.position(), theirs.position());
        }
    }
}

fn run(seed: u64, data: &[u8], ck: &blake3_servil_core::ContextKey) {
    let mut r = Rng(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1);
    let big = seed % 7 == 0;
    let modes = [M::Plain, M::Keyed, M::Derive, M::DeriveWith];
    let n = 1 + r.below(5) as usize;
    let mut ss: Vec<S> = (0..n).map(|_| r.pick(&modes)).map(|m| S { h: new_hasher(m, ck), m, msg: Vec::new() }).collect();
    let cap = if big { 600 * G } else { 12 * G };
    let steps = if big { 30 } else { 60 };
    for step in 0..steps {
        let i = r.below(n as u64) as usize;
        let piece = |r: &mut Rng| {
            let l = len(r, big);
            let at = r.below((data.len() - l) as u64 + 1) as usize;
            &data[at..at + l]
        };
        match r.below(14) {
            0..=4 => {
                let p = piece(&mut r);
                if ss[i].msg.len() + p.len() <= cap {
                    ss[i].h.update(p);
                    ss[i].msg.extend_from_slice(p);
                }
            }
            5 => {
                let p = piece(&mut r);
                if ss[i].msg.len() + p.len() <= cap {
                    let min_len = r.pick(&[0usize, 1, 1024, 2048, G, 2 * G, 4 * G, 64 * G, usize::MAX]);
                    ss[i].h.update_with(p, min_len, &|tree, level, index, input| tree.subtree_halves(level, index, input));
                    ss[i].msg.extend_from_slice(p);
                }
            }
            6 => {
                let p = piece(&mut r);
                if ss[i].msg.len() + p.len() <= cap {
                    if r.below(2) == 0 {
                        ss[i].h.write_all(p).unwrap();
                    } else {
                        ss[i].h.update_reader(p).unwrap();
                    }
                    ss[i].msg.extend_from_slice(p);
                }
            }
            7 => {
                let j = r.below(n as u64) as usize;
                if i != j {
                    let c = ss[i].h.clone();
                    ss[j] = S { h: c, m: ss[i].m, msg: ss[i].msg.clone() };
                }
            }
            8 => {
                let j = r.below(n as u64) as usize;
                if i != j {
                    let (a, b) = if i < j { let (x, y) = ss.split_at_mut(j); (&x[i], &mut y[0]) } else { let (x, y) = ss.split_at_mut(i); (&y[0], &mut x[j]) };
                    b.h.clone_from(&a.h);
                    b.m = a.m;
                    b.msg.clone_from(&a.msg);
                }
            }
            9..=10 => {
                // A turn of update_each over the hashers, several pieces each.
                let mut hs: Vec<Hasher> = ss.iter().map(|s| s.h.clone()).collect();
                let moved = r.below(2) == 0;
                let mut pieces: Vec<(usize, &[u8])> = Vec::new();
                let mut added = vec![0usize; n];
                for _ in 0..r.below(12) {
                    let k = r.below(n as u64) as usize;
                    let p = piece(&mut r);
                    if ss[k].msg.len() + added[k] + p.len() <= cap {
                        added[k] += p.len();
                        pieces.push((k, p));
                    }
                }
                if moved {
                    // On the hashers themselves.
                    let mut own: Vec<Hasher> = ss.iter_mut().map(|s| std::mem::replace(&mut s.h, new_hasher(M::Plain, ck))).collect();
                    throughput::update_each(&mut own, &pieces);
                    for (s, h) in ss.iter_mut().zip(own) {
                        s.h = h;
                    }
                } else {
                    throughput::update_each(&mut hs, &pieces);
                    for (s, h) in ss.iter_mut().zip(hs) {
                        s.h = h;
                    }
                }
                for (k, p) in pieces {
                    ss[k].msg.extend_from_slice(p);
                }
            }
            11 => {
                // finalize_each over a subset: each is then reset.
                let mut which: Vec<usize> = (0..n).filter(|_| r.below(2) == 0).collect();
                if r.below(2) == 0 {
                    which.reverse();
                }
                let mut own: Vec<Hasher> = ss.iter_mut().map(|s| std::mem::replace(&mut s.h, new_hasher(M::Plain, ck))).collect();
                let mut out = vec![[0u8; 32]; which.len()];
                throughput::finalize_each(&mut own, &which, &mut out);
                for (s, h) in ss.iter_mut().zip(own) {
                    s.h = h;
                }
                for (k, &w) in which.iter().enumerate() {
                    let mut want = [0u8; 32];
                    reference(ss[w].m, &ss[w].msg).fill(&mut want);
                    assert!(out[k] == want, "seed {seed} step {step}: finalize_each differs, mode {:?} len {}", ss[w].m, ss[w].msg.len());
                    ss[w].msg.clear();
                }
            }
            _ => {}
        }
        if !big || r.below(4) == 0 {
            let j = r.below(n as u64) as usize;
            check(&ss[j], &mut r, "after", seed, step);
        }
    }
    for s in &ss {
        check(s, &mut r, "end", seed, usize::MAX);
    }
}

fn main() {
    blake3_servil_core::initialize();
    let args: Vec<u64> = std::env::args().skip(1).map(|a| a.parse().unwrap()).collect();
    let (from, to) = (args[0], args[1]);
    let mut data = vec![0u8; 700 * G];
    let mut r = Rng(0x1234_5678_9abc_def1);
    for chunk in data.chunks_mut(8) {
        let v = r.next().to_le_bytes();
        chunk.copy_from_slice(&v[..chunk.len()]);
    }
    let ck = throughput::context_key(CONTEXT);
    for seed in from..to {
        run(seed, &data, &ck);
        if seed % 500 == 0 {
            eprintln!("seed {seed} ok");
        }
    }
    use std::sync::atomic::Ordering::Relaxed;
    println!("seeds {from}..{to} ok: {} checks, {} MiB checked, longest {} bytes", CHECKS.load(Relaxed), BYTES.load(Relaxed) >> 20, MAXLEN.load(Relaxed));
}
