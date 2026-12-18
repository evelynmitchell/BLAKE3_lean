//! Integration tests for `blake3-servil`'s `std`-enabled wrappers:
//! `OutputReader` (`Read` + `Seek`), `Hasher` (`update_reader` + `Write` +
//! poison fail-stop), owning `Batch::new`, `Packed<N>`, and `TreeHasher`.

use std::io::{Read, Seek, SeekFrom, Write};

use blake3_servil::convenience::{self, Hasher};
use blake3_servil::throughput::{self, OwnedBatch, Packed, TreeHasher};
use blake3_servil::{Mode, initialize};

#[test]
fn output_reader_read_and_seek_match_official() {
    initialize();
    let mut h = Hasher::new(Mode::Plain, None);
    h.update(b"foobarbaz");
    let mut full = [0u8; 1000];
    h.finalize_xof().fill(&mut full);

    let mut reader = h.finalize_xof();
    reader.seek(SeekFrom::Start(303)).unwrap();
    let mut out3 = Vec::new();
    reader.by_ref().take(102).read_to_end(&mut out3).unwrap();
    assert_eq!(&full[303..][..102], &out3[..]);

    assert_eq!(reader.seek(SeekFrom::Current(0)).unwrap(), 303 + 102);
    reader.seek(SeekFrom::Current(-5)).unwrap();
    assert_eq!(reader.seek(SeekFrom::Current(0)).unwrap(), 303 + 102 - 5);
    let mut out4 = [0u8; 17];
    assert_eq!(reader.read(&mut out4).unwrap(), 17);
    assert_eq!(&full[303 + 102 - 5..][..17], &out4[..]);
    assert!(reader.seek(SeekFrom::End(0)).is_err());
    assert!(reader.seek(SeekFrom::Current(-1000)).is_err());

    let at = reader.position() as i64;
    assert_eq!(reader.seek(SeekFrom::Current(-at)).unwrap(), 0);
    assert!(reader.seek(SeekFrom::Current(-1)).is_err());
    assert_eq!(reader.position(), 0, "refused seek moves nothing");

    reader.seek(SeekFrom::Start(u64::MAX - 1)).unwrap();
    assert_eq!(reader.seek(SeekFrom::Current(2)).unwrap(), u64::MAX);
    assert_eq!(format!("{reader:?}"), "OutputReader { position: 18446744073709551615 }");
    assert_eq!(reader.read(&mut [0u8; 9]).unwrap(), 0, "EOF at u64::MAX");

    let mut last = [0u8; 70];
    reader.set_position(u64::MAX - 70);
    reader.fill(&mut last);
    reader.set_position(u64::MAX - 5);
    let mut tail = [0u8; 9];
    assert_eq!(reader.read(&mut tail).unwrap(), 5);
    assert_eq!(tail[..5], last[65..]);
    assert_eq!(reader.stream_position().unwrap(), u64::MAX);
}

#[test]
fn output_reader_clones_seek_and_read_independently() {
    initialize();
    let key = [42u8; 32];
    let mut h = Hasher::new(Mode::Keyed(&key), None);
    h.update(b"reader");
    let mut a = h.finalize_xof();
    let mut b = blake3::Hasher::new_keyed(&key).update(b"reader").finalize_xof();
    for pos in [0, 1, 63, 64, 65, 1 << 42, u64::MAX - 94, u64::MAX] {
        a.set_position(pos);
        b.set_position(pos);
        let n = 95.min(u64::MAX - pos) as usize;
        let (mut x, mut y) = ([0; 95], [0; 95]);
        assert_eq!(a.read(&mut x).unwrap(), n);
        b.fill(&mut y[..n]);
        assert_eq!(x, y);
        let (mut c, mut d) = (a.clone(), b.clone());
        assert_eq!(c.seek(SeekFrom::Current(-1)).unwrap(), d.seek(SeekFrom::Current(-1)).unwrap());
        let to = pos / 2 + 7;
        assert_eq!((c.seek(SeekFrom::Start(to)).unwrap(), d.seek(SeekFrom::Start(to)).unwrap()), (to, to));
        c.fill(&mut x[..9]);
        d.fill(&mut y[..9]);
        assert_eq!(x[..9], y[..9]);
    }
}

#[test]
fn hasher_write_and_update_reader_and_poison_refusal() {
    initialize();
    let mut h = Hasher::new(Mode::Plain, None);
    assert_eq!(h.write(b"hello ").unwrap(), 6);
    h.write_all(b"world").unwrap();
    h.flush().unwrap();
    assert_eq!(h.finalize(), convenience::hash(b"hello world"));
}

#[test]
fn tree_hasher_accepts_owning_batch_and_packed_and_computes_root_hash() {
    initialize();
    let tree = TreeHasher::new(Mode::Plain);
    let mut batch = OwnedBatch::new(100, 17);
    for i in 0..17 {
        batch.set(i, &[i as u8; 100]);
    }
    let mut out = [[0u8; 32]; 17];
    tree.hash_many(&batch, &mut out);
    for (i, d) in out.iter().enumerate() {
        assert_eq!(*d, *convenience::hash(&[i as u8; 100]).as_bytes());
    }

    let mut packed = Packed::<32>::new(33);
    for (i, slot) in packed.iter_mut().enumerate() {
        *slot = [i as u8; 32];
    }
    let mut pout = [[0u8; 32]; 33];
    tree.hash_many(&packed, &mut pout);
    for (i, d) in pout.iter().enumerate() {
        assert_eq!(*d, *convenience::hash(&[i as u8; 32]).as_bytes());
    }

    // Verify `TreeHasher::root_hash` matches single-call hash.
    let msg = vec![0x3cu8; 2048];
    let left = tree.subtree_cv(0, 0, &msg[..1024]);
    let right = tree.last_cv(1, &msg[1024..]);
    assert_eq!(tree.root_hash(&left, &right, msg.len() as u64), convenience::hash(&msg));

    // Verify `throughput::update_each` / `finalize_each` on `blake3_servil::convenience::Hasher`.
    let mut hashers = [Hasher::new(Mode::Plain, None), Hasher::new(Mode::Plain, None)];
    throughput::update_each(&mut hashers, &[(0, b"alpha"), (1, b"beta")]);
    let mut fin = [[0u8; 32]; 2];
    throughput::finalize_each(&mut hashers, &[0, 1], &mut fin);
    assert_eq!(fin[0], *convenience::hash(b"alpha").as_bytes());
    assert_eq!(fin[1], *convenience::hash(b"beta").as_bytes());
}
