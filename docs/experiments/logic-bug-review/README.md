# A logic-bug review of the Hasher and the output reader

On December 3, 2026 we ran the method of Anthropic's article
[Finding logic bugs](https://www.anthropic.com/research/finding-logic-bugs)
on the incremental `Hasher` and the `OutputReader`. **It found no logic
bug.** This page records what was done, so the result can be weighed and
the run repeated. The procedure, for the next review, is
[docs/logic-bug-review.md](../../logic-bug-review.md).

A logic bug here is a wrong hash or wrong output bytes with no crash:
what Kani's proofs (`docs/kani-contracts.md`) don't cover, since they
show each call stays in contract and not that its result is right.

## The method

The article's two techniques that worked best, done by one AI agent in
one session:

1. **An informal proof.** The agent reads the code and writes down each
   claim the code relies on. A claim it can't settle from the code
   becomes a concrete input to try.
2. **A concrete input for every doubt.** Each input runs against an
   independent implementation, and a difference is a finding. Ours is
   official BLAKE3 1.8.7, already the tests' reference
   (`Cargo.toml`, dev-dependencies).

## What was read

Every claim below was settled from the code.

| Code | Claims checked |
|---|---|
| `CvStack` (`src/hasher.rs`) | No two live rows share a slot: only `push_row_with` makes a row, and it narrows a lower row in its slot first. Bits of `wide` at the length or above are never read. `condense` never splits a row across a tile, and its scratch holds every layer. |
| `feed`, `fill`, `final_node`, `above` (`src/hasher.rs`) | A merge joins two subtrees of one size. The entries past `ones(counter)` fold from the top into the value the owed merges would give. With an empty chunk the stack holds two entries or more. |
| `Stage` (`src/incremental.rs`) | With bytes staged, the first block is zero past them: after `append`, `pad_first_block` and `clone_from`. |
| `Hasher::update`, `gather_part` (`src/incremental.rs`) | The stage follows the core's bytes and ends on a 16 KiB boundary. With the stage empty the core is at most a chunk off a boundary, so the path for a block or less always has room. |
| `finalize`, `root_output` (`src/incremental.rs`) | With nothing in the core its chaining value is the key. The tail hashed apart is a whole subtree no larger than the stack's last. |
| `OutputReader` (`src/lib.rs`) | A new reader's counter is 0. The cached block is valid only part-way through its block, and a seek drops it. No read moves the position past 2^64 - 1. |
| `update_each`, `finalize_each` (`src/each.rs`, `src/ffi_output.rs`) | A hasher's pieces keep their order through a turn. Neither list overflows. A hasher's final block is taken alone only when it is the whole message. |
| `copy_wide` (`src/io.rs`) | Every byte read is hashed before an error returns. |

## What was run

Three randomized tests drive the public API and compare each result with
official BLAKE3. Their sources are beside this page; nothing builds them.

| Test | What it drives | Clean runs |
|---|---|---|
| `mixed_operations.rs` | 1 to 5 hashers in all four modes, 30 or 60 steps each: `update`, `update_with`, `Write`, `update_reader`, `clone`, `clone_from`, `update_each`, `finalize_each`, then `finalize` and extended output with seeks. Piece lengths lean to the boundaries: a block, a chunk, 16 KiB and its multiples, one byte each side. Messages to 9.8 MB. | 452,000 seeds on narrow AVX-512; 20,000 each on SSE4.1, AVX2 and wide AVX-512 |
| `deep_stacks.rs` | One message of 34 MB (2,100 groups of 16 KiB) in six feeding patterns, checked along the way by `finalize`, a clone, `clone_from` and extended output. | 60 messages on each of the four |
| `many_hashers.rs` | 2 to 300 hashers of mixed modes and lengths, fed by `update` and `update_each`, then finished together by `finalize_each` over a subset in some order, for 3 to 6 rounds. | 40,000 seeds on each of the four: 6.9 million messages each |

All ran on one 4-CPU x86-64 VM with AVX-512, built in release mode with
debug assertions and overflow checks on.

**The other platforms** came from a copy of the library that reads an
environment variable in its CPU detection (`instrumentation.patch`).
SSE4.1 and AVX2 were confirmed by the platform the library then
reported. Narrow and wide AVX-512 report the same platform, so that the
two differed was not confirmed.

**The deep paths were reached.** Counters in the same copy showed, over
60 deep messages:

- a row's slot was reused, and the lower row narrowed first, 265 times;
- two rows of different widths merged 13,326 times on AVX-512, and never
  on SSE4.1 or AVX2, whose rows are all one width;
- eight rows were condensed together.

A slot is reused only once the stack holds ten entries, from 1,023
groups (16.8 MB): past `mixed_operations.rs`'s messages, which is why
`deep_stacks.rs` exists.

## Seen to fail

Each fault was planted alone in the copy of the library, and the tests
run again.

| Fault | Caught by |
|---|---|
| `push_row_with` doesn't narrow the lower row in its slot | `mixed_operations` (seed 2639), `deep_stacks` |
| `Stage::clone_from` copies the staged bytes without the rest of the first block | `many_hashers` (seed 21); in `mixed_operations` the library's own assertion, "a block zero-padded past its 14 bytes" |
| `ffi_output::input` takes a staged block as the whole message whatever the core holds | `many_hashers` (seed 1) |
| `root_output` folds the tail into one stack entry too few | all three |
| `set_position` keeps the cached block | `mixed_operations` (seed 1) |

**One false alarm.** `many_hashers.rs` failed at first: it recorded a
hasher's pieces in the order it drew them, but fed some at once and
queued others for the turn. The test was wrong, not the library.

## What this doesn't show

- **Other targets.** AArch64 and SME2 were read in part and not run.
- **The ends of the range.** Messages near 2^64 bytes and output
  positions past 2^63 were reasoned about and not run.
- **A caller's wrong callback.** `update_with` ran with an honest
  callback only.
- **Other entry points.** `convenience::hash`, `throughput::hash`,
  `hash_many` and `hash_each` appear only where the Hasher calls into
  their code.
- **The article's own ceiling.** Its best model found 15 of 21 known
  bugs unprompted. A clean result from one agent is evidence, not proof.

## Running it again

1. Make a crate from `Cargo.toml.example` with one of the three sources
   as `src/main.rs`, its `path` pointing at this repository.
2. For the forced platforms and the counters, apply
   `instrumentation.patch` to a copy of the repository and point `path`
   there. `deep_stacks.rs` needs it, since it prints the counters. The
   platform is then set by `LOGIC_CPU` (`sse41`, `avx2`, `wide`; empty
   is narrow AVX-512).
3. Build with `cargo build --release`.
   - `mixed_operations` and `many_hashers` take a first seed and the
     seed to stop before.
   - `deep_stacks` takes a count of messages.

On the VM, `mixed_operations` ran about 65 seeds a second for each
process, with six processes on its four CPUs.
