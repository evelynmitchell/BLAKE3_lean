//! Many hashers finished together: finalize_each's batching, against official BLAKE3.
use blake3_servil_core::convenience::Hasher;
use blake3_servil_core::{Mode, throughput};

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
}
const G: usize = 16 * 1024;
const KEYS: [[u8; 32]; 2] = [*b"0123456789abcdefghijklmnopqrstuv", [7; 32]];
const CONTEXT: &str = "logic 2026-12-03 many";

fn reference(m: u64, msg: &[u8]) -> [u8; 32] {
    let mut h = match m {
        0 => blake3::Hasher::new(),
        1 | 2 => blake3::Hasher::new_keyed(&KEYS[m as usize - 1]),
        _ => blake3::Hasher::new_derive_key(CONTEXT),
    };
    h.update(msg);
    *h.finalize().as_bytes()
}

fn main() {
    blake3_servil_core::initialize();
    let mut data = vec![0u8; 8 * G];
    let mut r = Rng(0xabad_1dea_0000_0001);
    for b in data.iter_mut() {
        *b = r.next() as u8;
    }
    let ck = throughput::context_key(CONTEXT);
    let args: Vec<u64> = std::env::args().skip(1).map(|a| a.parse().unwrap()).collect();
    let mut finished = 0u64;
    for seed in args[0]..args[1] {
        let mut r = Rng(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1);
        let n = [2usize, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 127, 128, 129, 130, 200, 300][r.below(20) as usize];
        // How mixed the modes are, and which lengths the hashers lean to.
        let mix = r.below(4);
        let lean = r.below(6);
        let mode_of = |r: &mut Rng| match mix {
            0 => 0,
            1 => 1 + r.below(2),
            2 => r.below(4),
            _ => [0, 0, 0, 1, 3][r.below(5) as usize],
        };
        let new = |m: u64| Hasher::new(match m { 0 => Mode::Plain, 1 => Mode::Keyed(&KEYS[0]), 2 => Mode::Keyed(&KEYS[1]), _ => if seed % 2 == 0 { Mode::DeriveKey(CONTEXT) } else { Mode::DeriveKeyWith(&ck) } }, None);
        let mut modes: Vec<u64> = (0..n).map(|_| mode_of(&mut r)).collect();
        let mut hashers: Vec<Hasher> = modes.iter().map(|&m| new(m)).collect();
        let mut msgs: Vec<Vec<u8>> = vec![Vec::new(); n];
        for _round in 0..3 + r.below(4) {
            // Feed: each hasher a few pieces, by update or in a turn.
            let mut pieces: Vec<(usize, &[u8])> = Vec::new();
            for i in 0..n {
                // Once a piece waits for the turn, the hasher's later ones do too: its bytes keep their order.
                let mut queued = false;
                for _ in 0..r.below(3) {
                    let l = match if r.below(3) == 0 { r.below(6) } else { lean } {
                        0 => r.below(65) as usize,
                        1 => 64 + r.below(961) as usize,
                        2 => [1023usize, 1024, 1024, 1024, 1025][r.below(5) as usize],
                        3 => [0usize, 1, 63, 64, 65, 127, 128, 129, 960, 1023, 1024][r.below(11) as usize],
                        4 => r.below(3 * 1024) as usize,
                        _ => [G - 1, G, G + 1, 2 * G, 1024 * r.below(40) as usize][r.below(5) as usize],
                    };
                    if msgs[i].len() + l > 6 * G {
                        continue;
                    }
                    let at = r.below((data.len() - l) as u64 + 1) as usize;
                    let p = &data[at..at + l];
                    msgs[i].extend_from_slice(p);
                    if !queued && r.below(3) == 0 {
                        hashers[i].update(p);
                    } else {
                        queued = true;
                        pieces.push((i, p));
                    }
                }
            }
            // (A hasher's pieces keep their order; the turn's order is otherwise free.)
            throughput::update_each(&mut hashers, &pieces);
            // Finish a subset, in some order.
            let mut which: Vec<usize> = match r.below(4) {
                0 => (0..n).collect(),
                1 => (0..n).filter(|_| r.below(2) == 0).collect(),
                2 => (0..n).filter(|_| r.below(8) != 0).collect(),
                _ => (0..n).filter(|_| r.below(10) == 0).collect(),
            };
            match r.below(3) {
                0 => which.reverse(),
                1 => {
                    for k in (1..which.len()).rev() {
                        which.swap(k, r.below(k as u64 + 1) as usize);
                    }
                }
                _ => {}
            }
            let mut out = vec![[0xEEu8; 32]; which.len()];
            throughput::finalize_each(&mut hashers, &which, &mut out);
            for (k, &w) in which.iter().enumerate() {
                assert!(out[k] == reference(modes[w], &msgs[w]), "seed {seed}: hasher {w} of {n} (place {k} of {}), mode {} len {}", which.len(), modes[w], msgs[w].len());
                msgs[w].clear();
                finished += 1;
            }
            // The others are as they were, and the finished ones empty.
            for i in 0..n {
                if r.below(4) == 0 {
                    assert!(hashers[i].finalize().as_bytes() == &reference(modes[i], &msgs[i]), "seed {seed}: hasher {i} after a finalize_each, mode {} len {}", modes[i], msgs[i].len());
                }
            }
            // Now and then a hasher changes mode by clone_from.
            if r.below(3) == 0 {
                let (a, b) = (r.below(n as u64) as usize, r.below(n as u64) as usize);
                if a != b {
                    let c = hashers[a].clone();
                    hashers[b].clone_from(&c);
                    modes[b] = modes[a];
                    msgs[b] = msgs[a].clone();
                }
            }
        }
    }
    println!("seeds {}..{} ok, {finished} messages finished together", args[0], args[1]);
}
