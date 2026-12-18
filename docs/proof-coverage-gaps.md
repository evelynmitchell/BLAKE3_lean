# Calls outside the kernel proofs (stage 6, #45)

The quality manual said, until this note, that "every call the crate makes
into an assembly kernel, on x86-64 and on AArch64, falls within these
cases": the shapes the Z3 proofs cover. That was not true. Working on
stage 6 of the [validation plan](validation-plan.md) (#45), an inventory
of every kernel's proof contract against its callers found six kinds of
call that no proof covers, and #45's inventory of every contract clause
found two more (7 and 8), both at one group. Each is listed here with where it came in, and
what closes it.

No wrong digest is known. The tests and the CPU cross-checks run these
shapes, and the official vectors pass. But a call outside its proof is
checked only by those tests: the proofs' guarantees (the right output for
every input, every access inside its buffers, no branch or address that
depends on the data) do not reach it. The gap is in what is proved, and
in a claim that said otherwise.

## Since the merge with upstream of December 18, 2026

This note describes the tree as it was when stage 6 ran. The merge of
`servil-software-factory/BLAKE3` at `29d47be6` changed what it covers:

- The counter kernels (`hash_counter_range`, `prove_counter_*.py`) are
  gone, and gaps 5 and 7's counter proofs with them. Counter-tweak,
  chain, range and Merkle kernels took their place, with 32-lane packed
  kernels, RISC-V and Cortex-M kernels, and messages of 16, 32 or 64
  bytes where the packed kernels took 16, 32 or 48.
- The plain packed kernels are still proved at every group count: the
  induction of gap 5 passes on the fourteen that remain (AVX-512 at 16
  and 32 lanes and SME2 and NEON at 16, 32 and 64 bytes, AVX2 at 16 and
  32). The kernels added since are proved at 0 to 2 groups.
- No inventory of the added kernels' contracts against their callers
  has been made, and they have no clause in `tools/contracts.py`. What
  this note says is closed is closed for the kernels it names.

## The gaps

| | Kernel | Proved | Called | Call came in | Proof written |
|---|---|---|---|---|---|
| 1 | NEON parent kernels p2-p9, pn2, pn4, pn5 (`c/blake3_neon_hybrid_aarch64.S`) | 1 block | 1 to 16 blocks (`many.rs`: batches of 2-16 blocks, the first chunks of two-chunk messages) | `1ca0b1d0`, 2026-09-26 | `1c5fb27a`, 2026-10-07 |
| 2 | SME2 message kernel (`blake3_servil_sme2_hash16_messages_512`) | 2 to 16 blocks, every group count | 1 block too (`many.rs` `hash_run` through `hash_run_padded::<BLOCK_LEN>`; `hash_chunked_messages`' last chunk) | `ffcef50b`, 2026-09-26 | `285ecf0c`, 2026-10-07 |
| 3 | SME2 message kernel, a last group partly stored | 1 group of 5 blocks storing 1 or 15; 2 groups of 3 storing 7 | any group count and length (`hash_messages`: stored = count % 16) | with gap 2 | `285ecf0c` |
| 4 | SME2 chunk kernel with a counter for each group (`hash16_chunks_at_512`) | 1 and 2 groups | up to 16 groups (`each.rs`, `hash_groups_at`) | `48419267`, 2026-10-05 | `285ecf0c` |
| 5 | The counter kernels (`hash_counter_range`, four ISAs) and packed kernels (`Packed<16/32/48>`, four ISAs) | 0 to 3 groups at listed counter words (counter); 0 to 2 groups (packed) | `out.len() / 16` groups, any count | `846ca533` and `36402294`, 2026-11-24 | the same commits |
| 6 | NEON `k1`: three instructions before it falls into `c1` | not run by any harness (`prove_hybrid.py` starts at `c1`) | every one-lane plan | `3959107e`, 2026-09-21 | `1c5fb27a` |
| 7 | The counter kernels at one group | AVX-512: never; AVX2 at counter words 0, 7, 12, 15; SME2 and NEON at 0, 8, 12, 15 | one group at any word 0 to 15 (`hash_counter_range`: 16 to 31, 11 to 21 or 8 to 15 outputs) | `846ca533`, 2026-11-24 | the same commit |
| 8 | SME2 message kernel, one group partly stored | 5 blocks storing 1 or 15 | 1 to 16 blocks, storing 1 to 15 (`many.rs` `hash_run_padded`'s 11 to 15 one-block messages; its padded tail; `each.rs`) | with gap 2 | `285ecf0c` |

## How they came in

**The case lists followed the kernels' headers, not the calls.** The
NEON kernels' header (`3959107e`, 2026-09-21) says a parent kernel takes
one block ("blocks is in 1..=16 ... (1 for p)"). Five days later
`1ca0b1d0` sent batches of 2 to 16 blocks to the parent plans: its
message says the plans "run any block count at one counter", and they do
(each p kernel has its own block loop), but the header was not changed.
When the proofs were written (`1c5fb27a`, 2026-10-07) their case list
took the header's contract: p at one block. The SME2 proofs
(`285ecf0c`, the same day) proved the message kernel at 2 to 16 blocks,
its range when it was written; `ffcef50b` had already given it one-block
messages. The chunks_at kernel was proved at the two group counts its
neighbour, the chunk kernel, was, and the chunk kernel's later induction
over every group count (`prove_sme2.py every`) was not extended to it.

**Loop kernels proved at small counts.** The counter and packed kernels
(#511, #501) loop over groups of sixteen; their proofs, landed with them,
unroll the loop a fixed number of times. A loop proved at 0 to 3
iterations says nothing about the fourth, as the SME2 kernels' inductions
(`prove_sme2.py every`, `prove_block_loop.py`) recognise.

**The claim was made by reading.** The sentence in the quality manual came
with `3ccc0f10` (2026-10-25), which extended the x86-64 proofs to
`pair.rs`'s shape and checked that path by hand. No tool compares the
calls with the proofs, so nothing failed when a caller left them, or when
a kernel was added with a bounded proof: G3 in the
[audit](validation-audit.md), which is what stage 6 is for.

**Inductions start at two groups.** Every induction over a group loop
assumes at least two groups (`UGE(g, 2)`): it runs one group from the
loop's head back to it, and with one group that run returns instead. One
group is left to the concrete cases, and gaps 3 and 5 were closed by
inductions without checking that the concrete cases cover one group at
every shape. They did not: gaps 7 and 8, which the notes for gaps 3 and
5 called closed.

## What closes them

- **Gap 1, closed:** the p and pn kernels are proved at every block
  count, 1 to 16 (`prove_hybrid.py`; the harness took it unchanged: the
  160 cases prove in 264 s on 4 CPUs), and the kernels' header no longer
  says a parent kernel takes one block.
- **Gap 2, closed:** the message kernel is proved at one block for one
  group (`prove_sme2.py messages`, now 1 to 16 blocks) and at every group
  count (`messages1_every`: `prove_block_loop.prove_every` with the length
  fixed at one, its block loop skipped as the kernel skips it, in 5 s),
  with three mutants rejected: a one-block message without the start
  flag, and the group loop's table and output steps. The kernel's header
  says it takes 1 to 16 blocks.
- **Gap 3, closed:** the message kernel's inductions over group counts
  (`messages_every`, `messages1_every`) run at every stored count, all 16
  and 1 to 15: the last group checked for its first `stored` outputs, and
  no byte past them written (32 inductions, 103 s on 4 CPUs). Two mutants
  of the partial store are rejected (the count read from the wrong bits;
  the store loop's stride).
- **Gap 4, closed:** the chunks_at kernel is proved at every group count
  (`prove_sme2.py chunks_at_every`: the chunk kernel's induction with a
  counter table, each counter's bytes independent, about 6 minutes), its
  last group storing all 16, as `hash_groups_at` always asks. Two mutants
  are rejected: the counter table's step, and its next entry's pointer
  not kept (every group would take the first counter).
- **Gap 5, closed:** the four counter kernels at every group count and
  every counter word 0 to 15 (64 inductions), and the twelve packed
  kernels at every group count (12), by induction over their group loops
  (`prove_counter_*.py`, `prove_packed_*.py`). `induction.py` learned a
  32-bit counter that wraps at its own width, and 4-byte words in memory
  (a spilled 32-bit counter, a spilled vector of them), each seen
  necessary. Eight mutants are rejected, each by its induction alone: a
  counter kernel's group counter step on each ISA, and a packed kernel's
  group input step on each.
- **Gap 7, closed:** each counter kernel is proved at one group at every
  counter word, 0 to 15 (`prove_counter_*.py`, 0.3 to 0.7 s a case). A
  mutant of the AVX-512 kernel that returns at one group with nothing
  written passes every earlier AVX-512 case (0, 2 and 3 groups, and the
  induction) and is rejected by the one-group cases (`mutants.py`).
- **Gap 8, closed:** the message kernel is proved at one group at every
  length, 1 to 16 blocks, and every stored count, 0 to 15 (`prove_sme2.py
  messages`, 256 cases). The two partial-store mutants are rejected at
  one group too.
- **Gap 6, closed:** `k1` is proved from its own entry at every block
  count, 1 to 16 (`prove_hybrid.py`, the k kernels' harness, which took
  it unchanged: 16 cases), and `mutants.py` plants a fault in each of its
  three instructions before `c1`, each rejected.

All eight are closed. Each wrapper now checks its kernel's contract in
every build (#45), so a call outside what is proved stops before the
kernel runs, and `tools/contracts.py` pairs each clause of each proof's
contract with the check that enforces it and the test that sees that
check fail (`src/contract_tests.rs`). It fails when a check or the
proof's statement of its clause is gone, so a caller or a kernel that
leaves the proofs fails a test or the audit, not a reading. Where a
check's clause was looser than its proof, the check now states the
proof's: x86-64 `hash_many` and `pair.rs` increment counters only in the
shapes proved (`proved_increment`), and two tests that made other calls
make only those.
