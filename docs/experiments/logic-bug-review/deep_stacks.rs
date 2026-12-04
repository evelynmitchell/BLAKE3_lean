//! Deep stacks: messages past 1023 groups, where a row's slot is reused.
use blake3_servil_core::convenience::Hasher;
use blake3_servil_core::Mode;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}
const G: usize = 16 * 1024;
const KEY: [u8; 32] = *b"0123456789abcdefghijklmnopqrstuv";

fn main() {
    blake3_servil_core::initialize();
    let total = 2100 * G;
    let mut data = vec![0u8; total];
    let mut r = Rng(0xfeed_face_cafe_beef);
    for chunk in data.chunks_mut(8) {
        let v = r.next().to_le_bytes();
        chunk.copy_from_slice(&v[..chunk.len()]);
    }
    let seeds: u64 = std::env::args().nth(1).unwrap().parse().unwrap();
    let mut checks = 0u64;
    for seed in 0..seeds {
        let mut r = Rng(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1);
        let keyed = seed % 3 == 1;
        let mut ours = Hasher::new(if keyed { Mode::Keyed(&KEY) } else { Mode::Plain }, None);
        let mut theirs = if keyed { blake3::Hasher::new_keyed(&KEY) } else { blake3::Hasher::new() };
        let mut other = Hasher::new(Mode::Plain, None);
        let style = seed % 6;
        let mut at = 0;
        while at < total {
            let x = r.next();
            let n = match style {
                0 => G,
                1 => [G, 2 * G, 4 * G, 8 * G][(x % 4) as usize],
                2 => G * (1 + (x % 5) as usize),
                3 => [G, G, G, 3 * G, G + 1, G - 1, 2 * G, 1, 100][(x % 9) as usize],
                4 => (G << (x % 9)) + [0usize, 0, 0, 1024, 5][((x >> 8) % 5) as usize],
                _ => 1 + (x % (40 * G as u64)) as usize,
            }
            .min(total - at);
            ours.update(&data[at..at + n]);
            theirs.update(&data[at..at + n]);
            at += n;
            // Around the depths where slots are reused, and now and then.
            let groups = at / G;
            if (x >> 20) % 16 == 0 || groups.count_ones() >= 9 && (x >> 24) % 4 == 0 {
                match (x >> 30) % 4 {
                    0 => {
                        // A clone goes on; the original is checked too.
                        let c = ours.clone();
                        assert!(ours.finalize().as_bytes() == theirs.finalize().as_bytes(), "seed {seed} at {at}: finalize");
                        ours = c;
                    }
                    1 => {
                        other.clone_from(&ours);
                        assert!(other.finalize().as_bytes() == theirs.finalize().as_bytes(), "seed {seed} at {at}: clone_from");
                        std::mem::swap(&mut ours, &mut other);
                    }
                    2 => {
                        let mut a = [0u8; 200];
                        let mut b = [0u8; 200];
                        ours.finalize_xof().fill(&mut a);
                        theirs.finalize_xof().fill(&mut b);
                        assert!(a == b, "seed {seed} at {at}: xof");
                    }
                    _ => assert!(ours.finalize().as_bytes() == theirs.finalize().as_bytes(), "seed {seed} at {at}: finalize"),
                }
                checks += 1;
            }
        }
        assert!(ours.finalize().as_bytes() == theirs.finalize().as_bytes(), "seed {seed}: end");
    }
    use std::sync::atomic::Ordering::Relaxed;
    println!("{seeds} deep messages ok, {checks} checks; slot reuses narrowed {}, unequal-width merges {}, most rows condensed together {}", blake3_servil_core::LOGIC_NARROWED.load(Relaxed), blake3_servil_core::LOGIC_HALVED.load(Relaxed), blake3_servil_core::LOGIC_CONDENSED.load(Relaxed));
}
