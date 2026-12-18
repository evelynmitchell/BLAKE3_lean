// Shared Tier 2 scalar backend body included by `src/ffi_riscv.rs` and
// `src/ffi_cortex_m.rs`. Each including module provides `compress_asm` (and on
// Cortex-M Helium MVE builds, `hash4_mve` under `#[cfg(blake3_cortex_m_mve)]`).

pub fn compress_in_place(cv: &mut CVWords, block: &[u8; BLOCK_LEN], block_len: u8, counter: u64, flags: u8) {
    crate::ran_kernel(compress_in_place as *const ());
    compress_in_place_asm(cv, block, block_len, counter, flags);
}

pub fn compress_xof(cv: &CVWords, block: &[u8; BLOCK_LEN], block_len: u8, counter: u64, flags: u8) -> [u8; 64] {
    let out = compress_asm(cv, block, block_len, counter, flags);
    let mut bytes = [0u8; 64];
    for (i, word) in out.iter().enumerate() {
        bytes[i * 4..i * 4 + 4].copy_from_slice(&word.to_le_bytes());
    }
    bytes
}

pub fn hash_many<const N: usize>(
    inputs: &[&[u8; N]],
    key: &CVWords,
    counter: u64,
    increment_counter: IncrementCounter,
    flags: u8,
    flags_start: u8,
    flags_end: u8,
    out: &mut [u8],
) {
    const { assert!(N > 0 && N % BLOCK_LEN == 0, "hash_many inputs are whole blocks") };
    assert!(inputs.len() <= out.len() / OUT_LEN);
    crate::ran_kernel(hash_many::<N> as *const ());

    #[cfg(blake3_cortex_m_mve)]
    let start = {
        let mut start = 0usize;
        while start + 4 <= inputs.len() {
            let batch_counter = if increment_counter.yes() { counter.wrapping_add(start as u64) } else { counter };
            hash4_mve(
                [inputs[start], inputs[start + 1], inputs[start + 2], inputs[start + 3]],
                key,
                batch_counter,
                increment_counter,
                flags,
                flags_start,
                flags_end,
                &mut out[start * OUT_LEN..(start + 4) * OUT_LEN],
            );
            start += 4;
        }
        start
    };
    #[cfg(not(blake3_cortex_m_mve))]
    let start = 0usize;

    let blocks = N / BLOCK_LEN;
    let blen = u8::try_from(BLOCK_LEN).expect("BLOCK_LEN <= 255");
    for (rel, input) in inputs[start..].iter().enumerate() {
        let idx = start + rel;
        let input_counter = if increment_counter.yes() { counter.wrapping_add(idx as u64) } else { counter };
        let mut cv = *key;
        for (j, block) in input.chunks_exact(BLOCK_LEN).enumerate() {
            let mut block_flags = flags;
            if j == 0 {
                block_flags |= flags_start;
            }
            if j + 1 == blocks {
                block_flags |= flags_end;
            }
            compress_in_place(&mut cv, block.try_into().expect("whole block"), blen, input_counter, block_flags);
        }
        let dest = &mut out[idx * OUT_LEN..(idx + 1) * OUT_LEN];
        for (i, word) in cv.iter().enumerate() {
            dest[i * 4..i * 4 + 4].copy_from_slice(&word.to_le_bytes());
        }
    }
}
