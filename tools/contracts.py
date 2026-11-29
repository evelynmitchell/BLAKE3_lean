#!/usr/bin/env python3
"""Every kernel's proof contract, clause by clause, beside the wrapper
check that enforces it in every build and the test that sees that check
fail (#45).

    python3 tools/contracts.py

A clause is what a Z3 harness assumes of a kernel's arguments: a range of
block counts, of group counts, of lengths. Each row names the harness text
that states it, the check in `src/` that stops a call outside it before
the kernel runs, and a control: the test in `src/contract_tests.rs` (or
elsewhere) that makes such a call and sees it stop, or how a compile-time
check was seen to fail. The tool fails on a clause whose harness text or
check is missing (the check deleted or reworded), or whose named control
test is gone; it prints each clause and its control.

The calls a check cannot stop (a raw pointer's reach, outputs apart from
inputs) are each wrapper's `unsafe` contract, stated at the wrapper; the
callers' keeping them is #46's to show.
"""

import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V = "tools/verify/"
X86_HASH_MANY = ("src/ffi_sse41.rs", "src/ffi_avx2.rs", "src/ffi_avx512.rs")
COMPILE = "compile: a planted call outside it fails to compile (#45's PR)"


def row(kernel, clause, proof, checks, control):
    """`proof` is (harness, text); `checks` is a list of (file, text) or
    (file, text, count): the check's text, which must appear `count`
    times (default once)."""
    return {"kernel": kernel, "clause": clause, "proof": proof,
            "checks": [c if len(c) == 3 else (c[0], c[1], 1) for c in checks], "control": control}


CLAUSES = [
    # x86-64
    row("hash_many (SSE4.1, AVX2, AVX-512)", "1 to 16 whole blocks", (V + "prove_x86_loop.py", "for blocks in range(1, 17)]"),
        [(f, "N > 0 && N <= CHUNK_LEN && N % BLOCK_LEN == 0") for f in X86_HASH_MANY], COMPILE),
    row("hash_many (SSE4.1, AVX2, AVX-512)", "incrementing counters: whole chunks, 1 or 2 blocks for two groups, or two inputs",
        (V + "prove_x86.py", "for blocks in range(3, 16):"),
        [("src/lib.rs", "blocks == CHUNK_LEN / BLOCK_LEN || (blocks <= 2 && inputs <= 2 * width) || (inputs == 2 && width >= 8)")]
        + [(f, "crate::proved_increment(N / BLOCK_LEN, inputs.len(),") for f in X86_HASH_MANY],
        "incrementing_one_block_past_two_groups_stops"),
    row("hash_many (SSE4.1, AVX2, AVX-512)", "room for every output", (V + "prove_x86.py", "def prove_hash_many"),
        [(f, "assert!(inputs.len() <= out.len() / OUT_LEN);") for f in X86_HASH_MANY],
        "hash_many_without_room_for_its_outputs_stops"),
    row("hash_many (pair.rs, block count at run time)", "1 to 16 blocks, room for every output",
        (V + "prove_x86_loop.py", "for blocks in range(1, 17)]"),
        [("src/pair.rs", "assert!(inputs.len() <= out.len() / OUT_LEN && (1..=CHUNK_LEN / BLOCK_LEN).contains(&blocks));")],
        "hash_many_blocks_checks_output_room_and_block_count"),
    row("hash_many (pair.rs, block count at run time)", "incrementing counters as above",
        (V + "prove_x86.py", "for blocks in range(3, 16):"),
        [("src/pair.rs", "crate::proved_increment(blocks, inputs.len(), width)")],
        "pair_incrementing_three_inputs_of_three_blocks_stops"),
    row("xof_many (AVX-512)", "1 to 32 blocks", (V + "prove_x86.py", "for n in range(1, 33):"),
        [("src/ffi_avx512.rs", "assert!((1..=XOF_PROVED_BLOCKS).contains(&blocks)")],
        "test_wide_dispatch_groups_tails_and_bounds"),
    row("chunk_root", "one chunk or less, no CHUNK_START in the flags", (V + "prove_x86.py", 'u8("flags") & 0xFE'),
        [("src/ffi_chunk_root.rs", 'assert!(input.len() <= CHUNK_LEN && flags & crate::CHUNK_START == 0')],
        "a_chunk_root_with_chunk_start_stops"),
    row("chunk_root (block_root)", "a block or less, no CHUNK_START in the flags", (V + "prove_x86.py", 'u8("flags") & 0xFE'),
        [("src/ffi_chunk_root.rs", "assert!(n <= BLOCK_LEN && flags & crate::CHUNK_START == 0")],
        "a_block_root_past_its_block_stops"),
    row("partial (SSE4.1, AVX2, AVX-512)", "a partial chunk of 1 to 1023 bytes, room for every output",
        (V + "prove_x86.py", "for last in range(16):"),
        [("src/ffi_partial.rs", "(1..CHUNK_LEN).contains(&partial.len()) && out.len() >= (n + 1) * OUT_LEN")],
        "a_partial_pass_without_a_partial_chunk_stops"),
    row("output16, output8 (x86-64)", "each lane 0 to 64 bytes", (V + "prove_output.py", "ULE(length, 64)"),
        [("src/ffi_output.rs", 'assert!(usize::from(len) <= BLOCK_LEN, "a descriptor of {len} bytes: a block at most");')],
        "an_output_descriptor_past_its_block_stops"),
    # Kernels that loop over groups: the inductions hold for up to 2^40.
    row("packed, counter and SME2 group loops", "up to 2^40 groups", (V + "prove_counter_x86.py", "ULE(g, 1 << 40)"),
        [("src/lib.rs", "assert!(groups <= 1 << 40"), ("src/ffi_packed.rs", "crate::proved_groups(", 4),
         ("src/ffi_counter.rs", "crate::proved_groups(", 4), ("src/ffi_sme2.rs", "crate::proved_groups(", 10)],
        "groups_past_the_proofs_stop"),
    row("packed (four ISAs)", "messages of 16, 32 or 48 bytes, the input exactly theirs",
        (V + "prove_packed_x86.py", "for nbytes in (16, 32, 48):"),
        [("src/ffi_packed.rs", "assert!(matches!(len, 16 | 32 | 48) && Some(input.len()) == len.checked_mul(outputs.len())")],
        "a_packed_length_outside_the_kernels_stops"),
    row("counter (four ISAs)", "counter word 0 to 15 inside a template of a block or less",
        (V + "prove_counter_x86.py", "for cw in range(16):"),
        [("src/ffi_counter.rs", "counter_word < 16 && counter_word * 4 + 4 <= template.len()"),
         ("src/ffi_counter.rs", "assert!(template.len() <= BLOCK_LEN")],
        "a_counter_word_past_its_template_stops"),
    # AArch64
    row("NEON c1 (compress_blocks, hash_chunk)", "1 to 16 blocks", (V + "prove_hybrid.py", "for blocks in range(1, 17):"),
        [("src/ffi_neon_hybrid.rs", 'assert!((1..=16).contains(&count), "c1 is proved for 1 to 16 blocks");'),
         ("src/ffi_neon_hybrid.rs", 'assert!((1..=16).contains(&blocks), "c1 is proved for 1 to 16 blocks");')],
        "compress_blocks_past_a_chunk_stops"),
    row("NEON hash_many plans (k, p, kn, pn)", "1 to 16 whole blocks; incrementing counters at whole chunks",
        (V + "prove_hybrid.py", "for blocks in range(1, 17):"),
        [("src/ffi_neon_hybrid.rs", 'const { assert!(N > 0 && N % BLOCK_LEN == 0 && N <= CHUNK_LEN, "1 to 16 whole blocks") };'),
         ("src/ffi_neon_hybrid.rs", 'assert_eq!(N, CHUNK_LEN, "incrementing counters hash whole chunks");')],
        "neon_incrementing_less_than_a_chunk_stops"),
    row("NEON hash_messages_raw", "1 to 16 inputs of 1 to 16 blocks", (V + "prove_hybrid.py", "for blocks in range(1, 17):"),
        [("src/ffi_neon_hybrid.rs", "assert!((1..=16).contains(&blocks) && (1..=BLOCK_LEN).contains(&last_len)")],
        "neon_messages_past_a_chunk_stops"),
    row("NEON l2-l9 (hash_last_lanes)", "1 to 16 blocks, the last of 0 to 64 bytes", (V + "prove_hybrid.py", "for blocks in range(1, 17):"),
        [("src/ffi_neon_hybrid.rs", "assert!((1..=16).contains(&blocks) && lens.iter().all(|&l| l <= u32::try_from(BLOCK_LEN).unwrap())")],
        "neon_last_lanes_past_a_block_stop"),
    row("NEON q1-q9 (hash_chunks_with_partial)", "a partial chunk of 1 to 1023 bytes", (V + "prove_hybrid.py", "for pblocks in range(1, 17):"),
        [("src/ffi_neon_hybrid.rs", 'assert!(!partial.is_empty() && partial.len() < CHUNK_LEN, "a partial chunk holds 1 to 1023 bytes");')],
        "neon_partial_pass_without_a_partial_chunk_stops"),
    row("NEON output8", "up to 16 groups", (V + "prove_output_aarch64.py", "MAX_NEON_GROUPS = 16"),
        [("src/ffi_output_aarch64.rs", 'assert!(groups <= 16, "output8 is proved for up to 16 groups");')],
        "output8_past_sixteen_groups_stops"),
    row("SME2 hash16_messages", "1 to 16 blocks a message", (V + "prove_sme2.py", "for blocks in range(1, 17):"),
        [("src/ffi_sme2.rs", 'assert!(N % BLOCK_LEN == 0 && (1..=16).contains(&blocks), "slots of 1 to 16 whole blocks");')],
        COMPILE + "; the NEON fallback's const check rejects it first"),
    row("SME2 hash16_chunks_at", "sixteen chunks for each counter", (V + "prove_sme2.py", "chunks_at_every"),
        [("src/ffi_sme2.rs", 'assert!(chunks.len() == GROUP * counters.len() && out.len() == chunks.len() * OUT_LEN')],
        "sme2_chunks_at_short_of_a_group_stop"),
    row("SME2 hash16_messages (chunked)", "messages of 2 to 15 chunks, 1 to 16 of them", (V + "prove_sme2.py", "messages_every"),
        [("src/ffi_sme2.rs", 'assert!(MESSAGE_CHUNKS.contains(&chunks), "messages of 2 to 15 chunks");')],
        "sme2_chunked_messages_of_one_chunk_stop"),
]


def tests():
    """The names of every test function in src/."""
    names = set()
    for base, _, files in os.walk(os.path.join(ROOT, "src")):
        for f in files:
            if f.endswith(".rs"):
                with open(os.path.join(base, f)) as h:
                    names.update(re.findall(r"\bfn (\w+)\s*\(", h.read()))
    return names


def problems(clauses, root=ROOT):
    """Each clause's missing piece, as a line: its proof's text, a check, or its named control."""
    known = tests() if root == ROOT else set()
    out = []
    texts = {}

    def text(path):
        if path not in texts:
            full = os.path.join(root, path)
            texts[path] = open(full).read() if os.path.exists(full) else None
        return texts[path]

    for c in clauses:
        where = f"{c['kernel']}: {c['clause']}"
        harness, said = c["proof"]
        if text(harness) is None or said not in text(harness):
            out.append(f"{where}: the proof's text is not in {harness}: {said!r}")
        for path, check, count in c["checks"]:
            found = (text(path) or "").count(check)
            if found < count:
                out.append(f"{where}: {path} has {found} of {count} {check!r}")
        control = c["control"]
        if not control.startswith(("compile:", "none:")) and root == ROOT and control not in known:
            out.append(f"{where}: no test named {control}")
    return out


def main():
    for c in CLAUSES:
        print(f"{c['kernel']}: {c['clause']}\n    proof   {c['proof'][0]}\n    checked {', '.join(sorted({p for p, _, _ in c['checks']}))}\n    control {c['control']}")
    missing = problems(CLAUSES)
    uncontrolled = [c for c in CLAUSES if c["control"].startswith("none:")]
    print(f"contracts: {len(CLAUSES)} clauses, {len(CLAUSES) - len(uncontrolled)} with a control")
    for line in missing:
        print(f"MISSING {line}", file=sys.stderr)
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
