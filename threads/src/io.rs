//! Helper functions for efficient `std::io` reading into a [`Hasher`](crate::convenience::Hasher).

use std::io;

const SMALL_STACK_LEN: usize = 8 * 1024;
const MEDIUM_HEAP_LEN: usize = 64 * 1024;
// On AArch64 (Apple M4/M6 SME2), 1 MiB subtrees amortize SME2 streaming-mode
// entry/exit across reads. On other targets (e.g. x86-64 AVX-512 with a
// 16 KiB wide kernel), 64 KiB stays hot in L1/L2 cache and below glibc's
// 128 KiB M_MMAP_THRESHOLD, avoiding per-call mmap/page-fault/munmap storms.
#[cfg(target_arch = "aarch64")]
const MAX_HEAP_LEN: usize = 1 << 20;
#[cfg(not(target_arch = "aarch64"))]
const MAX_HEAP_LEN: usize = 64 * 1024;

pub(crate) fn copy_wide(mut reader: impl io::Read, hasher: &mut crate::convenience::Hasher) -> io::Result<()> {
    // When the caller provided a length hint >= 8 KiB, `hasher.length_hint()`
    // returns the pre-rounded page-multiple heap buffer capacity (12 KiB..1 MiB),
    // so we skip the 8 KiB stack read/copy and intermediate resizes, reading
    // straight into a right-sized heap buffer capped at `MAX_HEAP_LEN`. If a
    // low hint is exceeded, grow progressively up to `MAX_HEAP_LEN` just like
    // the unhinted path.
    if let Some(cap) = hasher.length_hint() {
        let cap = usize::try_from(cap).unwrap_or(MAX_HEAP_LEN).min(MAX_HEAP_LEN);
        let mut buffer = std::vec![0u8; cap];
        return stream_heap(&mut reader, &mut buffer, 0, hasher);
    }

    // Unknown length or `< 8 KiB` hint: zero-allocation 8 KiB stack buffer
    // first (comfortably inside `blake3-servil`'s 16 KiB per-frame stack
    // budget). If the reader fills 8 KiB, grow a heap buffer progressively
    // (`64 KiB`, up to `1 MiB` on AArch64 for SME2) so small and medium
    // streams avoid large allocations while large streams keep wide SIMD busy.
    // Every byte read is hashed before returning an error so a retrying caller
    // loses nothing.
    let mut small = [0u8; SMALL_STACK_LEN];
    let (n, read) = fill(&mut reader, &mut small);
    if n < small.len() || read.is_err() {
        hasher.update(&small[..n]);
        return read;
    }
    let mut buffer = std::vec![0u8; MEDIUM_HEAP_LEN];
    buffer[..n].copy_from_slice(&small);
    stream_heap(&mut reader, &mut buffer, n, hasher)
}

fn stream_heap(reader: &mut impl io::Read, buffer: &mut Vec<u8>, mut start: usize, hasher: &mut crate::convenience::Hasher) -> io::Result<()> {
    loop {
        let (filled, read) = fill(reader, &mut buffer[start..]);
        let n = start + filled;
        hasher.update(&buffer[..n]);
        read?;
        if n < buffer.len() {
            return Ok(());
        }
        // The loop's variant: a pass that goes on filled the buffer, so it
        // read at least one byte; the reader has that many fewer.
        assert!(filled > 0, "a full buffer with nothing read");
        if buffer.len() < MAX_HEAP_LEN {
            buffer.resize((buffer.len() * 4).min(MAX_HEAP_LEN), 0);
        }
        start = 0;
    }
}

/// Read into `buffer` until it is full, the reader ends, or it fails: the
/// bytes read, and the error if it failed.
fn fill(reader: &mut impl io::Read, buffer: &mut [u8]) -> (usize, io::Result<()>) {
    let mut filled = 0;
    while filled < buffer.len() {
        match reader.read(&mut buffer[filled..]) {
            Ok(0) => break,
            Ok(n) => {
                assert!(n <= buffer.len() - filled, "Read returned {n} bytes for a {}-byte slice", buffer.len() - filled);
                filled += n;
            }
            // see test_update_reader_interrupted
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return (filled, Err(e)),
        }
    }
    (filled, Ok(()))
}

#[cfg(test)]
mod test {
    use super::*;

    struct LyingReader {
        calls: usize,
    }
    impl io::Read for LyingReader {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            self.calls += 1;
            match self.calls {
                1 => {
                    buf[0] = b'a';
                    Ok(1)
                }
                2 => Ok(usize::MAX),
                _ => Ok(0),
            }
        }
    }

    #[test]
    #[should_panic(expected = "Read returned")]
    fn fill_refuses_a_read_past_the_buffer() {
        let mut buf = [0u8; 16];
        let _ = fill(&mut LyingReader { calls: 0 }, &mut buf);
    }

    #[test]
    fn test_update_reader_keeps_every_byte_across_errors() {
        crate::initialize();
        let data: Vec<u8> = (0..100_000usize).map(|i| (i * 31) as u8).collect();
        struct FlakyReader<'a> {
            rest: &'a [u8],
            step: usize,
        }
        impl io::Read for FlakyReader<'_> {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                self.step += 1;
                if self.step % 3 == 0 {
                    return Err(io::Error::new(io::ErrorKind::WouldBlock, "try again"));
                }
                let take = self.rest.len().min(buf.len()).min(1500);
                buf[..take].copy_from_slice(&self.rest[..take]);
                self.rest = &self.rest[take..];
                Ok(take)
            }
        }
        let mut reader = FlakyReader { rest: &data, step: 0 };
        let mut hasher = crate::convenience::Hasher::new(crate::Mode::Plain, None);
        while let Err(e) = hasher.update_reader(&mut reader) {
            assert_eq!(e.kind(), io::ErrorKind::WouldBlock);
        }
        assert_eq!(hasher.finalize(), crate::convenience::hash(&data));
    }

    #[test]
    fn test_update_reader_progressive_buffer_tiers_match_hash() {
        crate::initialize();
        for len in [0usize, 1, 8192, 8193, 16_384, 65_536, 65_537, 262_144, 262_145, (1 << 20) + 1234] {
            let data: Vec<u8> = (0..len).map(|i| (i.wrapping_mul(29) ^ (i >> 8)) as u8).collect();
            let mut hasher = crate::convenience::Hasher::new(crate::Mode::Plain, None);
            hasher.update_reader(&data[..]).unwrap();
            assert_eq!(hasher.finalize(), crate::convenience::hash(&data), "len={len}");
        }
    }

    #[test]
    fn test_update_reader_length_hint_right_sizes_buffer_and_handles_lying_hints() {
        crate::initialize();
        struct RecordingReader<'a> {
            rest: &'a [u8],
            read_caps: Vec<usize>,
        }
        impl io::Read for RecordingReader<'_> {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                self.read_caps.push(buf.len());
                let take = self.rest.len().min(buf.len());
                buf[..take].copy_from_slice(&self.rest[..take]);
                self.rest = &self.rest[take..];
                Ok(take)
            }
        }

        // 16 KiB hint reads directly into a 20 KiB page-rounded buffer on read #1 (no 8 KiB stack read or 64 KiB/1 MiB alloc).
        let d16: Vec<u8> = (0..16_384usize).map(|i| (i.wrapping_mul(17) ^ 0x5a) as u8).collect();
        let mut r16 = RecordingReader { rest: &d16, read_caps: Vec::new() };
        let mut h16 = crate::convenience::Hasher::new(crate::Mode::Plain, Some(d16.len() as u64));
        h16.update_reader(&mut r16).unwrap();
        assert_eq!(h16.finalize(), crate::convenience::hash(&d16));
        assert_eq!(r16.read_caps[0], 20_480, "16 KiB hint should request 20 KiB on first read: {:?}", r16.read_caps);

        // 1 MiB hint reads directly into the target's full heap buffer on read #1
        // (64 KiB on non-AArch64 to avoid L2/mmap storms, 1 MiB on AArch64 for SME2).
        let expected_max = if cfg!(target_arch = "aarch64") { 1 << 20 } else { 64 * 1024 };
        let d1m: Vec<u8> = (0usize..(1 << 20)).map(|i| (i.wrapping_mul(13) ^ (i >> 7)) as u8).collect();
        let mut r1m = RecordingReader { rest: &d1m, read_caps: Vec::new() };
        let mut h1m = crate::convenience::Hasher::new(crate::Mode::Plain, Some(d1m.len() as u64));
        h1m.update_reader(&mut r1m).unwrap();
        assert_eq!(h1m.finalize(), crate::convenience::hash(&d1m));
        assert_eq!(r1m.read_caps[0], expected_max, "1 MiB hint should request full heap cap on first read: {:?}", r1m.read_caps);

        // Small hint (< 8 KiB) uses the zero-alloc 8 KiB stack buffer.
        let d100 = vec![0x42u8; 100];
        let mut r100 = RecordingReader { rest: &d100, read_caps: Vec::new() };
        let mut h100 = crate::convenience::Hasher::new(crate::Mode::Plain, Some(100));
        h100.update_reader(&mut r100).unwrap();
        assert_eq!(h100.finalize(), crate::convenience::hash(&d100));
        assert_eq!(r100.read_caps[0], 8192);

        // Lying hints (too low, too high, zero, u64::MAX) always produce the exact digest.
        let d_big: Vec<u8> = (0usize..((1 << 20) + 17_000)).map(|i| (i.wrapping_mul(37) ^ (i >> 9)) as u8).collect();
        for &(actual_len, hint) in &[
            (0usize, Some(10_000_000u64)),
            (100, Some(u64::MAX)),
            (20_000, Some(0)),
            (20_000, Some(10_000_000)),
            (200_000, Some(16_384)),
            (d_big.len(), Some(16_384)),
            (d_big.len(), Some(65_536)),
            (d_big.len(), Some(u64::MAX)),
        ] {
            let slice = &d_big[..actual_len];
            let mut h = crate::convenience::Hasher::new(crate::Mode::Plain, hint);
            h.update_reader(slice).unwrap();
            assert_eq!(h.finalize(), crate::convenience::hash(slice), "actual_len={actual_len} hint={hint:?}");
        }
    }

    #[test]
    fn test_update_reader_interrupted() -> io::Result<()> {
        crate::initialize();
        struct InterruptReader<'a> {
            rest: &'a [u8],
            interrupted: bool,
        }
        impl io::Read for InterruptReader<'_> {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                if !self.interrupted {
                    self.interrupted = true;
                    return Err(io::Error::new(io::ErrorKind::Interrupted, "interrupted"));
                }
                let take = self.rest.len().min(buf.len());
                buf[..take].copy_from_slice(&self.rest[..take]);
                self.rest = &self.rest[take..];
                Ok(take)
            }
        }
        let data = b"interrupted read keeps going";
        let mut reader = InterruptReader { rest: data, interrupted: false };
        let mut hasher = crate::convenience::Hasher::new(crate::Mode::Plain, None);
        hasher.update_reader(&mut reader)?;
        assert_eq!(hasher.finalize(), crate::convenience::hash(data));
        Ok(())
    }
}
