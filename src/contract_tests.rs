//! Each kernel wrapper's contract check, called just outside the contract
//! its kernel's proof covers: each call must stop before the kernel runs
//! (#45). `tools/contracts.py` pairs every clause with its check and with
//! the test here that sees the check fail.

use crate::platform::Platform;
use crate::{BLOCK_LEN, IV, OUT_LEN};

#[test]
#[should_panic(expected = "a group loop is proved for up to 2^40")]
fn groups_past_the_proofs_stop() {
    crate::proved_groups((1 << 40) + 1);
}

#[test]
#[should_panic(expected = "messages of 16, 32 or 48 bytes")]
fn a_packed_length_outside_the_kernels_stops() {
    let input = [0u8; 24 * 16];
    let mut out = [[0u8; OUT_LEN]; 16];
    crate::ffi_packed::hash_packed_groups(&input, 24, IV, 0, &mut out, Platform::detect());
}

#[test]
#[should_panic(expected = "messages of 16, 32 or 48 bytes")]
fn a_packed_input_short_of_its_outputs_stops() {
    let input = [0u8; 16 * 15];
    let mut out = [[0u8; OUT_LEN]; 16];
    crate::ffi_packed::hash_packed_groups(&input, 16, IV, 0, &mut out, Platform::detect());
}

#[test]
#[should_panic(expected = "out of bounds")]
fn a_counter_word_past_its_template_stops() {
    crate::ffi_counter::validate_counter_range(&[0u8; BLOCK_LEN], 16);
}

#[cfg(blake3_sse41_ffi)]
mod x86 {
    use super::*;
    use crate::{CHUNK_START, IncrementCounter};

    #[test]
    #[should_panic(expected = "incrementing counters outside the proofs")]
    fn incrementing_one_block_past_two_groups_stops() {
        let data = [[0u8; BLOCK_LEN]; 9];
        let inputs: std::vec::Vec<&[u8; BLOCK_LEN]> = data.iter().collect();
        let mut out = [0u8; 9 * OUT_LEN];
        // Sound: the check stops the call before the kernel runs.
        unsafe { crate::sse41::hash_many(&inputs, IV, 0, IncrementCounter::Yes, 0, 0, 0, &mut out) };
    }

    #[cfg(blake3_avx2_ffi)]
    #[test]
    #[should_panic(expected = "outside the proofs")]
    fn pair_incrementing_three_inputs_of_three_blocks_stops() {
        let data = [0u8; 3 * BLOCK_LEN];
        let ptrs = [data.as_ptr(); 3];
        let mut out = [0u8; 3 * OUT_LEN];
        // Sound: the check stops the call before the kernel runs.
        unsafe { crate::pair::hash_many_blocks(Platform::AVX2, &ptrs, 3, IV, 0, true, 0, 0, 0, &mut out) };
    }

    #[test]
    #[should_panic(expected = "its flags without CHUNK_START")]
    fn a_chunk_root_with_chunk_start_stops() {
        // Sound: the check stops the call before the kernel runs.
        unsafe { crate::chunk_root::chunk_root(false, &[0u8; BLOCK_LEN], IV, CHUNK_START) };
    }

    #[test]
    #[should_panic(expected = "a block or less")]
    fn a_block_root_past_its_block_stops() {
        // Sound: the check stops the call before the kernel runs.
        unsafe { crate::chunk_root::block_root(Platform::detect(), &[0u8; BLOCK_LEN], BLOCK_LEN + 1, IV, 0) };
    }

    #[cfg(all(blake3_avx512_ffi, target_os = "linux"))]
    #[test]
    #[should_panic(expected = "a block at most")]
    fn an_output_descriptor_past_its_block_stops() {
        let _ = crate::ffi_output::packed(&[0u8; BLOCK_LEN], IV, 65, 0);
    }

    #[test]
    #[should_panic(expected = "inputs.len() <= out.len() / OUT_LEN")]
    fn hash_many_without_room_for_its_outputs_stops() {
        let data = [[0u8; BLOCK_LEN]; 2];
        let inputs: std::vec::Vec<&[u8; BLOCK_LEN]> = data.iter().collect();
        let mut out = [0u8; OUT_LEN];
        // Sound: the check stops the call before the kernel runs.
        unsafe { crate::sse41::hash_many(&inputs, IV, 0, IncrementCounter::No, 0, 0, 0, &mut out) };
    }

    #[cfg(blake3_avx2_ffi)]
    #[test]
    #[should_panic(expected = "incrementing counters outside the proofs")]
    fn avx2_incrementing_one_block_past_two_groups_stops() {
        let data = [[0u8; BLOCK_LEN]; 17];
        let inputs: std::vec::Vec<&[u8; BLOCK_LEN]> = data.iter().collect();
        let mut out = [0u8; 17 * OUT_LEN];
        // Sound: the check stops the call before the kernel runs.
        unsafe { crate::avx2::hash_many(&inputs, IV, 0, IncrementCounter::Yes, 0, 0, 0, &mut out) };
    }

    #[cfg(blake3_avx512_ffi)]
    #[test]
    #[should_panic(expected = "incrementing counters outside the proofs")]
    fn avx512_incrementing_one_block_past_two_groups_stops() {
        let data = [[0u8; BLOCK_LEN]; 33];
        let inputs: std::vec::Vec<&[u8; BLOCK_LEN]> = data.iter().collect();
        let mut out = [0u8; 33 * OUT_LEN];
        // Sound: the check stops the call before the kernel runs.
        unsafe { crate::avx512::hash_many(&inputs, IV, 0, IncrementCounter::Yes, 0, 0, 0, &mut out) };
    }

    #[test]
    #[should_panic(expected = "one chunk or less")]
    fn a_chunk_root_past_its_chunk_stops() {
        // Sound: the check stops the call before the kernel runs.
        unsafe { crate::chunk_root::chunk_root(false, &[0u8; crate::CHUNK_LEN + 1], IV, 0) };
    }

    #[test]
    #[should_panic(expected = "(1..CHUNK_LEN).contains(&partial.len())")]
    fn a_partial_pass_without_a_partial_chunk_stops() {
        let chunk = [0u8; crate::CHUNK_LEN];
        let mut out = [0u8; 2 * OUT_LEN];
        // Sound: the check stops the call before the kernel runs.
        unsafe { crate::ffi_partial::hash_chunks_with_partial_sse41(&[&chunk], &[], IV, 0, 0, &mut out) };
    }
}

#[cfg(blake3_neon)]
mod aarch64 {
    use super::*;

    #[test]
    #[should_panic(expected = "c1 is proved for 1 to 16 blocks")]
    fn compress_blocks_past_a_chunk_stops() {
        let data = [0u8; 17 * BLOCK_LEN];
        let mut cv = *IV;
        // Sound: the check stops the call before the kernel runs.
        unsafe { crate::neon_hybrid::compress_blocks(&mut cv, data.as_ptr(), 17, 0, 0, 0) };
    }

    #[test]
    #[should_panic(expected = "c1 is proved for 1 to 16 blocks")]
    fn a_chunk_of_no_blocks_stops() {
        let mut out = [0u8; OUT_LEN];
        // Sound: the check stops the call before the kernel runs.
        unsafe { crate::neon_hybrid::hash_chunk([0u8; 0].as_ptr(), 0, &[0u8; BLOCK_LEN], 0, IV, 0, 0, 0, 0, &mut out) };
    }

    #[test]
    #[should_panic(expected = "output8 is proved for up to 16 groups")]
    fn output8_past_sixteen_groups_stops() {
        let block = [0u8; BLOCK_LEN];
        let inputs = [crate::ffi_output::Input::new(&block, IV, 0, 0); 17 * 8];
        let mut out = [[0u8; OUT_LEN]; 17 * 8];
        crate::ffi_output::hash_groups_arm(&inputs, &mut out);
    }

    #[test]
    #[should_panic(expected = "a block at most")]
    fn an_output_descriptor_past_its_block_stops() {
        let _ = crate::ffi_output::Input::new(&[0u8; BLOCK_LEN], IV, 65, 0);
    }

    #[test]
    #[should_panic(expected = "incrementing counters hash whole chunks")]
    fn neon_incrementing_less_than_a_chunk_stops() {
        let data = [[0u8; BLOCK_LEN]; 2];
        let inputs: std::vec::Vec<&[u8; BLOCK_LEN]> = data.iter().collect();
        let mut out = [0u8; 2 * OUT_LEN];
        // Sound: the check stops the call before the kernel runs.
        unsafe { crate::neon_hybrid::hash_many(&inputs, IV, 0, crate::IncrementCounter::Yes, 0, 0, 0, &mut out) };
    }

    #[test]
    #[should_panic(expected = "1 to 16 blocks, the last of 1 to 64 bytes")]
    fn neon_messages_past_a_chunk_stops() {
        let data = [0u8; BLOCK_LEN];
        let table = [data.as_ptr()];
        let mut out = [0u8; OUT_LEN];
        // Sound: the check stops the call before the kernel runs.
        unsafe { crate::neon_hybrid::hash_messages_raw(table.as_ptr(), 1, 17, IV, 0, 0, 0, 0, BLOCK_LEN, &mut out) };
    }

    #[test]
    #[should_panic(expected = "1 to 16 blocks, the last of 0 to 64 bytes")]
    fn neon_last_lanes_past_a_block_stop() {
        let data = [0u8; BLOCK_LEN];
        let mut out = [0u8; OUT_LEN];
        // Sound: the check stops the call before the kernel runs.
        unsafe { crate::neon_hybrid::hash_last_lanes(&[data.as_ptr()], &[data.as_ptr()], &[65], 1, IV, 0, 0, 0, 0, &mut out) };
    }

    #[test]
    #[should_panic(expected = "a partial chunk holds 1 to 1023 bytes")]
    fn neon_partial_pass_without_a_partial_chunk_stops() {
        let chunk = [0u8; crate::CHUNK_LEN];
        let mut out = [0u8; 2 * OUT_LEN];
        // Sound: the check stops the call before the kernel runs.
        unsafe { crate::neon_hybrid::hash_chunks_with_partial(&[&chunk], &[], IV, 0, 0, 0, 0, &mut out) };
    }

    #[cfg(blake3_sme2)]
    #[test]
    #[should_panic(expected = "sixteen chunks and their values for each counter")]
    fn sme2_chunks_at_short_of_a_group_stop() {
        let chunk = [0u8; crate::CHUNK_LEN];
        let chunks = [&chunk; 15];
        let mut out = [0u8; 15 * OUT_LEN];
        // Sound: the check stops the call before the kernel runs.
        unsafe { crate::sme2::hash_groups_at(&chunks, &[0], IV, 0, 0, 0, &mut out) };
    }

    #[cfg(blake3_sme2)]
    #[test]
    #[should_panic(expected = "messages of 2 to 15 chunks")]
    fn sme2_chunked_messages_of_one_chunk_stop() {
        let data = [0u8; crate::CHUNK_LEN];
        let mut out = [0u8; OUT_LEN];
        // Sound: the check stops the call before the kernel runs.
        unsafe { crate::sme2::hash_chunked_messages(&[data.as_ptr(); 16], crate::CHUNK_LEN, IV, 0, &mut out) };
    }
}
