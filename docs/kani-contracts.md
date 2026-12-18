# Kani: no caller breaks a kernel's contract (stage 6B, #46)

Stage 6A (#45) made each kernel wrapper check its proof's contract in
every build, so a call outside what the Z3 proofs cover stops before the
kernel runs. Stage 6B asks the next question: does any caller ever reach
one of those checks? This note records how far that answer has come, and
what it has cost so far.

**So far, on x86-64,** Kani proves that no input within each harness's
bound hands a kernel a call outside its contract, for:

- the kernels the `Platform` methods reach;
- the one-shot tree walk (`tree::hash`), at every SIMD degree;
- each of the walk's steps on the real dispatch (`PlatformKernels`):
  `chunks` at every shape it dispatches on, `parents` at every count the
  walk can pass, and `chunk_root` and `parent_root`;
- the incremental `Hasher`: its chunk state, its output reader at any
  position, its mode flags, and a few piece sequences end to end.

The batch and `throughput` APIs and the AArch64 kernels are next.

## Since the merge with upstream of December 18, 2026

The merge of `servil-software-factory/BLAKE3` at `29d47be6` changed the
code under these harnesses, and this note with it:

- **The `Hasher`'s update loop is no longer proved at every SIMD
  degree.** Upstream deleted the traits it was generic over (`Chunk`,
  `Parent`, `Feed`, `Nodes`), and the stand-in over them (`Steps`,
  `StepChunk`: the 29 `hasher_core_D_S` harnesses, and their control)
  went with them. The loop now takes `Kernels<'_, H>` and a concrete
  `ChunkState`; a stand-in for that has not been written. The nine
  end-to-end piece sequences still drive the loop on each CPU.
- **The output reader is driven through `fill`,** since the core crate
  has no `std` and so no `Read`. `fill` stops a read past the output's
  end in every build, so the reader harnesses assume the length asked
  for is left (`remaining`), from any position.
- **`ChunkState::absorb` is `update`.**
- **AVX2's output has a kernel of its own**
  (`blake3_servil_xof_many_avx2`, groups of 8 blocks), now with a
  stand-in. `avx2_extended_output` runs the wrapper's shapes, and the
  AVX2 reader is driven through `fill` at a concrete offset
  (`avx2_fill_N`), as AVX-512's is. The kernel's proof runs listed
  group counts and its wrapper passes any; nothing here closes that.
- **The zero-block output path is not covered.** From 8 blocks of
  output, an empty root block of zeros takes `xof_many_zero_on` and its
  packed kernels. The output harnesses assume a block length of 1 to
  64, and a stand-in for that function fails any harness that reaches
  it. Left in, CBMC built the path for every reader harness and ran out
  of memory.
- **The wrappers' dispatch changed** (new kernels: counter-tweak, chain,
  range, Merkle, 32-lane packed). The harnesses' bounds below were
  chosen for the dispatch before the merge. A kernel without a stub on
  a reached path fails its harness on the merged code too, but "every count the dispatch tells apart" has not been
  derived again from the new code.
- The times and memory below were measured before the merge.

## How it works

`src/kani_proofs.rs`, compiled only under `cfg(kani)`, holds two things.

**A stub for each kernel.** Kani replaces each `extern "C"` kernel with a
stub (`#[kani::stub]`). The stub does three things:

- it asserts the kernel's contract, with the same predicates its wrapper
  checks (`proved_increment`, `proved_groups`), so each clause is written
  once;
- it reads the first and last byte of every region the kernel reads, so
  Kani checks that each pointer reaches as far as the kernel would;
- it writes nondeterministic bytes over every output, so whatever follows
  the call is explored for every value the kernel could return.

**The CPU each harness names.** The CPUID read (`read_x86_features`) is
stubbed below the real cache, returning the CPU the harness names. The
CPU is one of the five that `features_of` can describe, a chain from no
features to AVX-512 with the wide kernels, each at least the platform's
own (`Platform`'s constructors check it). SSE4.1 and AVX2 harnesses take
any of them. Each AVX-512 harness runs twice, as `::narrow` and
`::wide`, because a concrete CPU keeps the lengths it decides concrete
(see below). A harness that names no CPU fails.

**Harnesses over the real code.** Each harness calls the real `Platform`
method, and through it the real wrapper, with nondeterministic counters,
flags and increments. Kani then proves that no input within the bound
reaches:

- a failing wrapper check;
- a failing stub assertion;
- an access out of bounds;
- an arithmetic overflow.

**The tree in two parts.** The walk is proved over a stand-in for its
kernels (`Terms`). The stand-in asserts what the `Kernels` trait asks of
each call and returns what the trait promises, so the walk is shown to
call only inside those terms. Then `PlatformKernels`' own methods are
proved, on the real dispatch and stubs, for every call inside them. A
few lengths are also run end to end as a cross-check.

**The `Hasher`'s parts.** What its update loop reaches is proved on the
real dispatch: `parents` at every count the stack's rows pass, the chunk
state's `update`, and the output reader. A few piece sequences are also
run end to end, on each CPU. (Before the merge with upstream the loop
itself was proved over a stand-in for its traits; see above.)

**Every harness ends in a cover** (`reached`), and `check.py` passes a
harness only if Kani reports that cover satisfied: its end was reached
on some input, so its assumptions left something to check.

The crate's assembly isn't compiled into the model
(`--ignore-global-asm`), so a kernel without a stub on a reached path
fails the harness.

## The harnesses and their bounds

Each bound is the smallest that reaches every branch the code takes on
that count. A larger one costs time and adds no shape.

| Harness | What it drives | Bound, and why it's enough | Time |
|---|---|---|---|
| `compress` | `compress_in_place`, `compress_xof` on every platform | none needed: one block, any length, counter and flags | under 1 s |
| `sse41_one_block`, `_fifteen_blocks`, `_whole_chunks` | `hash_many` on SSE4.1 | up to 9 inputs: two groups of 4 and one more | 12–13 s each |
| `avx2_one_block`, `_fifteen_blocks`, `_whole_chunks` | `hash_many` on AVX2 | up to 17 inputs: two groups of 8 and one more | 27–32 s each |
| `avx512_one_block`, `_fifteen_blocks`, `_whole_chunks` | `hash_many` on AVX-512 | 0, 1, 15, 16, 17, 31, 32 and 33 inputs: the wrapper branches by the wide kernels' 32 (chunks) and 16 (parents), and by the remainder | narrow 15, 15, 16 s; wide 360, 16, 25 s |
| `sse41_extended_output` | `xof_many` | up to 3 blocks: it compresses one block at a time | 19 s |
| `avx2_extended_output` | `xof_many` on AVX2 | 0, 1, 2, 7, 8, 9, 10, 16 and 17 blocks: its kernel takes groups of 8, and the rest is none, one block, or 2 to 7 through a buffer | 13 s |
| `avx512_extended_output` | `xof_many` on AVX-512 | 0, 1, 31, 32 and 33 blocks: its kernel takes up to 32 a call | 8–9 s on each CPU |
| `walk_degree_2` … `_32` | `tree::hash` over `Terms`, at degrees 2, 4, 8, 16 and 32 | 13 lengths each: none, a byte, a chunk and one more, a degree and one more, two, three and four degrees and one more, and mid-chunk ends | 18, 31, 56, 136, 372 s |
| `sse41_chunks_W_B`, `avx2_…`, `avx512_…` | `PlatformKernels::chunks` | W whole chunks (every count to the degree on SSE4.1 and AVX2; on AVX-512, 0 to 9, 15 to 17, 31 and 32) and a partial chunk of B blocks (none, 1 to 6, 9, 10, 13, 14, 16): every count the dispatch tells apart | 48 SSE4.1, 96 AVX2 and 168 AVX-512 shapes (twice: narrow and wide); 1–9 s each (177 s in all), 1–20 s (720 s) and 1–46 s (3229 s) |
| `sse41_parents_N`, `avx2_…`, `avx512_…` | `PlatformKernels::parents` | every count of children the walk can pass, 2 to twice the degree (an odd one carried up): 2 to 8, 16 and 64 | 7, 15 and 63 counts (twice); 1 s each (7 s in all), 1–3 s (27 s) and 1–12 s (690 s) |
| `sse41_chunk_root`, `avx2_…`, `avx512_…` | `PlatformKernels::chunk_root` | none needed: any length up to a chunk, any mode flags (its padding loop always runs 4 times) | 2–3 s each |
| `sse41_parent_root`, `avx2_…`, `avx512_…` | `PlatformKernels::parent_root` | none needed: any two children | 1 s each |
| `sse41_tree_…`, `avx2_tree_…`, `avx512_tree_…` | `tree::hash` end to end, on the real dispatch | 19 lengths, on each CPU | 1–23 s each (121 s in all), 1–28 s (146 s) and 1–51 s (331 s over both CPUs) |
| `sse41_parents_10` … `_64`, `avx2_parents_18` … `_64` | `PlatformKernels::parents` at the counts the `Hasher`'s rows pass | every even count past 2 × degree, to 64 | 28 and 24 counts; with the walk's counts, 1–6 s each (104 s in all) and 1–7 s (135 s) |
| `sse41_absorb`, `avx2_…`, `avx512_…` | `ChunkState::update`, then the chunk's output, its chaining value and root | two pieces of any length within a chunk's room, any counter and mode flags (three pieces reached 9.4 GB, and add no shape) | 119–136 s each |
| `sse41_reader_N` | `OutputReader::fill`, from any position (`set_position`) that leaves the output the bytes asked for | N = 1, 64 and 191 bytes: a byte, a block, and a block and the most past it | 21–27 s each |
| `avx2_fill_N` | `OutputReader::fill` on AVX2, from any block counter with room, at a concrete offset in the block | 0, 1, 2, 9 and 10 whole blocks to `xof_many` | 3 s or less each |
| `avx512_fill_N` | `OutputReader::fill` on AVX-512, from any block counter with room, at a concrete offset in the block | 0, 1, 2, 32 and 33 whole blocks to `xof_many` | 3 s or less each |
| `domain_flags` | the flags each `Mode` gives the `Hasher` | the plain, keyed and `DeriveKeyWith` modes, any key | 2 s |
| `hasher_S::sse41`, `::sse41_keyed`, `::avx2`, `::avx512_narrow`, `::avx512_wide` | the `Hasher` end to end: `update`, `finalize` after each piece, then 64 bytes of `finalize_xof` | 9 piece sequences S: nothing, a partial block (a byte, and 63), a block and a byte in one piece and two, a chunk and a byte, the stage reaching its boundary from two pieces, a group and a byte, and a byte before a group | 13–123 s each (1808 s in all) |

The `hash_many` harnesses use 1, 15 and 16 blocks: a block, the most
below a chunk, and a whole chunk, which is the only size with
incrementing counters. Each harness assumes only the stated precondition
of the method it calls. Its callers' harnesses must then show they meet
it.

The chunks harnesses' counter is any an input of at most 2^64 bytes can
number (2^54 chunks).

Every harness cuts its inputs and outputs from the end of their buffers,
so an access past a slice's end is reported (see "Found along the way").

The full run (`python3 tools/verify/kani/check.py`) is 853 harnesses,
then the six controls. Before the merge, at 880 harnesses and seven
controls, on a 4-CPU x86-64 VM, two at a time, it took
3.5 hours from an empty cache. The harnesses are 3 hours of CPU time,
so about half that on the clock; the rest is the listing and the
controls, each of which compiles the crate again with its fault in. It
compiles every harness once to list them, then runs each harness in its
own Kani process, two at a time there. Each harness's
time is recorded with `tools/timings.py` as `kani:NAME`, and a run
slower than usual is reported.

## Running it

**The machine.** Any x86-64 Linux machine with `rustup`. Kani checks a
model of the code and doesn't run the kernels, and each harness names
its CPU, so AVX-512 is verified on a machine without it. It needs:

- **Memory:** 6 GB a worker. The most one harness was measured to take
  is 5.2 GB, with Kani's reach checks still on; none has been measured
  since they were turned off, so the true figures are these or less.
- **Disk:** about 9 GB for the target directory where every harness
  is compiled (`target/kani`), under 1 GB a worker (`target/kani-N`),
  and 1.2 GB for Kani and its toolchain.
- **Network, the first time only:**
  - the release bundle, from github.com;
  - `kani-verifier`, from crates.io;
  - the toolchain, through rustup.

**The whole set:**

```bash
python3 tools/verify/kani/check.py
```

The first run installs Kani (see "The tool" below). Every run then does
three things:

1. It compiles every harness once to list them. This took about 12
   minutes on the 4-CPU VM, and 20 from an empty cache.
2. It runs each harness in its own process. It runs as many at once as
   both of these allow:
   - half the CPUs;
   - the available memory at 6 GB each.
3. It runs the six controls.

It reports each harness's time and ends with
`all harnesses verified and every control caught`, exiting 0. Any other
ending exits 1, with the failing harnesses' output on stderr.

**Part of the set.** Each argument limits the run to the harnesses
whose names contain it, so the set can be split across machines. The
controls run every time.

```bash
python3 tools/verify/kani/check.py avx512_chunks
```

Each part's time is the sum of its harnesses, on one CPU. Its memory is
the most one of its harnesses took, from the largest of each kind,
measured with Kani's reach checks still on (see "Most of the memory was
Kani's reports"): an upper bound now, and not measured for the
`Hasher`'s parts. Both were measured on the 4-CPU x86-64 VM.

| Part | Harnesses | Time | Memory |
|---|---|---|---|
| `avx512_chunks` | 336 | 3,229 s | 2.1 GB |
| `avx2_chunks` | 96 | 720 s | 1.2 GB |
| `sse41_chunks` | 48 | 177 s | 0.7 GB |
| `_parents_` | 200 | 929 s | 1.8 GB |
| `_root` | 8 | 13 s | 0.5 GB |
| `_tree_` | 76 | 598 s | 5.2 GB (SSE4.1 and AVX2; AVX-512 3.2 GB) |
| `walk_` | 5 | 613 s | 3.7 GB |
| `hasher_` without `absorb`, `reader`, `fill`, `domain_flags` | 65 | 2,340 s | not measured |
| the rest: `compress`, `hash_many`, extended output | 17 | 633 s | 4.5 GB (`avx512_one_block::wide`; the others 1.1 GB or less) |

So a machine with 8 GB runs the parts with a measured figure one
harness at a time, and everything takes about 3 hours that way plus
the listing. A machine with 4 GB runs the chunks parts.

**One harness, by hand,** from the repository root:

```bash
PATH=$PWD/tmp/kani/driver/bin:$PATH cargo kani --lib -Z stubbing -Z unstable-options --ignore-global-asm --no-assertion-reach-checks --harness kani_proofs::avx512_chunks_15_4::wide --exact
```

The harness needs its full path and `--exact`: a short name matches no
harness.

## Seen to fail

`check.py` plants each fault in a copy of the tree, and Kani must report
the failure it names:

- **The wrapper passes SSE4.1 `hash_many` one block too many** (17 at a
  whole chunk). The stub's contract fails: "hash_many: 1 to 16 blocks".
- **The wrapper claims one more input than the outputs have room for.**
  Kani reports a write outside its object.
- **The tree hands its parents to `hash_many` at incrementing counters.**
  The stub's contract fails: whole chunks only increment.
- **The chunk root's padding reads one byte past its input.** Kani
  reports the copy's source as unreadable. This control fails only
  because the input is cut from the end of its buffer (below).
- **The chunk state compresses one block past its input.** The
  wrapper's check fails: `blocks.len() >= count * BLOCK_LEN`.
- **A harness assumes what can't be** (`assume(false)`), so everything
  after it verifies by checking nothing. Its closing cover is reported
  unreached: "0 of 1 cover properties satisfied". Kani itself still
  says the verification succeeded; `check.py` refuses it.

The checker counts a control as caught only when that exact failure is
reported. Twice that refused a false pass:
- a control named its harness by a short name Kani didn't match, so Kani
  never ran it;
- a control still expected an old stub's message after the stubs were
  merged.

Both were reported as missed, not as caught.

## Found along the way

- **An overflow, outside every caller's range.** The extended-output
  harness, given any counter, found the per-block `counter += 1` in
  `Platform::xof_many` overflowing near `u64::MAX`. Its one caller,
  `OutputReader::fill`, passes a byte position divided by 64, at most
  2^58, and asserts the output fits. The harness now states that bound as
  its assumption, with the reason, and the reader harnesses show it
  holds: from any position, every call keeps it.
- **A trait's doc that said less than the loop asked.** `Feed::subtree_cv`
  said it took a subtree larger than a chunk; `feed` asks it before it
  tells a chunk from a larger subtree. The stand-in, written from the
  doc, failed on it. The doc now says a chunk or more, and every
  implementation already took one.
- **`parents` past twice the degree.** The tree walk passes at most 2 ×
  degree children, but the `Hasher`'s rows pass up to 64 on every
  platform. The `parents` harnesses now cover every even count to 64 on
  SSE4.1 and AVX2, as on AVX-512.
- **A gap in the harnesses: slices cut from the front.** Kani checks an
  access against the whole buffer, not the slice a harness passes. The
  first `chunks` and tree harnesses cut each input from the front of a
  larger buffer, so a read past the input's end stayed inside the buffer
  and wasn't reported. A planted one-byte over-read in the chunk root's
  padding passed that way, and was caught with the input cut from the
  end. Every harness now cuts its inputs and outputs from the end, and
  the outputs give exactly the room the trait promises. Rerun so, every
  harness verifies: the code kept its promise, which the old harnesses
  couldn't have shown.
- **No caller fault found yet.** The SSE4.1, AVX2 and AVX-512 dispatch,
  the tree and the `Hasher` keep every kernel inside its contract at
  every count and size above.

## What the bounds cost, and what was learned

- **A loop without an unwind bound never finishes.** The first harness
  ran 40 minutes without an answer. Each harness now unwinds its loops at
  most 34 times, and the stubs write whole 32- or 64-byte values, not
  bytes.
- **One harness for every platform at the widest bound blew up.** It ran
  42 minutes and reached 7.9 GB on a 15 GB machine, so it was stopped.
  Split by platform, each at its own bound, SSE4.1 and AVX2 verify in
  under a minute.
- **A count left fully open up to 33 is costly on AVX-512.** Extended
  output alone ran more than 30 minutes, and verifies in 13 s at the five
  concrete counts that are every shape.
- **One buffer behind every input**, since the kernels only read them,
  took the slowest harness from 498 s to 400 s.

- **A CPU left open can blow up the model.** The first stub returned
  any feature byte, so on AVX-512 the list of lane widths had 3 or 4
  entries by the wide bit, a symbolic length. Every loop over a slice
  cut from it then unwound to the bound. `hash_many_rounded` at 6 chunks
  ran out of memory after 10 minutes, and so did every chunks shape that
  rounds up. With the CPU concrete it verifies in 6 to 7 s. Moving the
  stub below the real cache alone didn't help; naming the CPU did.
- **One shape a harness.** Several calls in one harness grow
  superlinearly: one `chunks` call took 6.6 s, three 154 s, and twelve
  ran out of memory. A length left open was no better: the walk at
  degree 2 ran past 10 minutes, and verifies in 31 s at 13 concrete
  lengths.
- **One process a harness.** One `cargo kani` for every harness keeps
  each one's CBMC output, and the driver ran out of memory partway
  through.
- **Most of the memory was Kani's reports, not the proofs.** Kani adds
  a check before each assertion that it can be reached, and for each one
  that can, nearly all, CBMC printed a counterexample trace holding the
  whole of every object in it at each step: 43 MB a trace where a
  `Hasher` (24 KiB, its 16 KiB stage inside) is one. Kani's driver held
  them all, then parsed them. On a probe that pads a block in the
  `Hasher` and reads a byte back:

  | | Time | Kani's driver | CBMC |
  |---|---|---|---|
  | reach checks on | 73 s | 5,350 MB | 837 MB |
  | reach checks off (`--no-assertion-reach-checks`) | 28 s | 30 MB | 763 MB |

  `check.py` now runs every harness with them off. With that:
  - a partial block staged in the `Hasher` (a byte, and 63), which ran
    past 14 GB, verifies in 22–30 s;
  - the AVX-512 tree at 5, 7, 9, 15 and 17 chunks and a byte, and at its
    most, which had died without a verdict, verifies in 5–51 s;
  - the `Hasher`'s halving sequence verifies at degree 16 (512 s), and
    at 4 and 8 in a third and under half the time;
  - the whole set's CPU time fell by more than half: the 852 harnesses
    before took 7.3 hours, and the 880 now take 3.

  CBMC's `--compact-trace` changed nothing at Kani 0.68's CBMC 6.11
  (Kani's PR 4680 reports the same traces and needs a newer CBMC). What
  the reach checks guarded against, a harness whose assumptions leave
  nothing to check, each harness's closing cover now does, and that one
  is enforced (below, and "Seen to fail").
- **What is CBMC's own.** The halving sequence at degree 32 takes CBMC
  itself to 13 GB (30 minutes, alone), so it stays out of the set.
  Left open, some inputs still cost: the `Hasher`'s mode (plain or
  keyed) ran past 10 minutes on the empty message where each alone
  takes under one, and on AVX-512 a reader's open position left
  `xof_many`'s count open. Those ran with reach checks on, and weren't
  run again: each harness now fixes them.
- **CBMC's stack.** The stage reaching its boundary from two pieces
  crashed CBMC (status 139) on every CPU at the usual 8 MiB stack, and
  verifies with the stack unlimited. `check.py` now raises the stack to
  its hard limit for each Kani process.
- **Kani's compiled output piles up.** Each harness's run leaves 32 MB
  in its target directory, and each state of the source 9 GB where all
  are compiled to list them. 43 GB of it filled the disk and ended a
  run with its output unwritten. `check.py` now keeps only the newest.

## The tool

Kani 0.68.0 (2026-09-16), pinned three ways, as herd7 and TLC are
(`tools/verify/kani/check.py`):

- **The release bundle,** Kani's compiler and CBMC, by SHA-256
  `32e2b484…43d3` and BLAKE3 `b4d389bb…a372`. These were recorded at
  first download: this session could not read the release's published
  digests to compare. It's fetched once into `tmp/kani/` and set up from
  that file, so setup downloads no bundle.
- **The driver,** `kani-verifier` 0.68.0 from crates.io, installed
  `--locked` into `tmp/kani/driver/`.
- **The toolchain the bundle names,** `nightly-2026-08-21`, installed by
  rustup. Setup also updated rustup itself.

It's a dev-only tool: nothing it builds ships. Its review, under
agent-safe-to-run: a model checker run on this repository's own code, its
bundle and driver from the project's own release and crate at a pinned
version, and no network use beyond those downloads.

**Hours so far:** 10 to 15 hours of agent session time over several
sittings (counted from the session's activity, with gaps over 5 or 10
minutes left out), plus about 4 hours for each full run before the reach checks were
turned off (3.5 since), much of
it waiting on CBMC while learning which bounds it can finish. The earlier
Kani work was set aside for its cost (quality manual, "Formal
verification: what we tried and considered"), so this figure is kept for
that comparison.

## Not yet covered

- **The x86-64 callers above `Platform`:** the batch and `throughput`
  entry points, and with them `Mode::DeriveKey`, which hashes its
  context through `hash_serial` before the `Hasher` starts.
- **The `Hasher`'s update loop at every SIMD degree,** over a stand-in
  for `Kernels<'_, H>`: proved before the merge with upstream over the
  traits upstream then deleted, and not since.
- **The kernels those callers reach, which aren't stubbed yet:** the
  output kernels (`output16`, `output8`), packed, counter-tweak, chain, range and Merkle.
- **AArch64:** NEON and SME2, the same way, once x86-64 is done.
- **The run's place:** `check.py` with the long proofs
  (`tools/verify/long-proofs.sh`), in `tools/audit.py` as a long check,
  and the bounds stated in the quality manual.

**Within its bounds, this does not cover** inputs beyond them, targets
Kani can't build, or the kernels themselves, which are the Z3 proofs'
job.
