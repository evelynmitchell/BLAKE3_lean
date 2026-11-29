# Kani: no caller breaks a kernel's contract (stage 6B, #46)

Stage 6A (#45) made each kernel wrapper check its proof's contract in
every build, so a call outside what the Z3 proofs cover stops before the
kernel runs. Stage 6B asks the next question: does any caller ever reach
one of those checks? This note records how far that answer has come, and
what it has cost so far.

**So far, for the x86-64 kernels the `Platform` methods reach,** Kani
proves that no input within each harness's bound hands a kernel a call
outside its contract. The callers above `Platform` (the tree walk, the
`Hasher`, the batch APIs) and the AArch64 kernels are next.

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

The CPU's features are stubbed too (`x86_features`), with any value Kani
chooses, so one run covers every CPU.

**Harnesses over the real code.** Each harness calls the real `Platform`
method, and through it the real wrapper, with nondeterministic counters,
flags and increments. Kani then proves that no input within the bound
reaches:

- a failing wrapper check;
- a failing stub assertion;
- an access out of bounds;
- an arithmetic overflow.

The crate's assembly isn't compiled into the model
(`--ignore-global-asm`), so a kernel without a stub on a reached path
fails the harness.

## The harnesses and their bounds

Each bound is the smallest that reaches every branch the code takes on
that count. A larger one costs time and adds no shape.

| Harness | What it drives | Bound, and why it's enough | Time |
|---|---|---|---|
| `compress` | `compress_in_place`, `compress_xof` on every platform | none needed: one block, any length, counter and flags | 0.6 s |
| `sse41_one_block`, `_fifteen_blocks`, `_whole_chunks` | `hash_many` on SSE4.1 | up to 9 inputs: two groups of 4 and one more | 23–24 s each |
| `avx2_one_block`, `_fifteen_blocks`, `_whole_chunks` | `hash_many` on AVX2 | up to 17 inputs: two groups of 8 and one more | 36–40 s each |
| `avx512_one_block`, `_fifteen_blocks`, `_whole_chunks` | `hash_many` on AVX-512 | 0, 1, 15, 16, 17, 31, 32 and 33 inputs: the wrapper branches by the wide kernels' 32 (chunks) and 16 (parents), and by the remainder | 400 s, 25 s, 187 s |
| `sse41_extended_output`, `avx2_extended_output` | `xof_many` | up to 3 blocks: these compress one block at a time | 27–28 s each |
| `avx512_extended_output` | `xof_many` on AVX-512 | 0, 1, 31, 32 and 33 blocks: its kernel takes up to 32 a call | 13 s |

The `hash_many` harnesses use 1, 15 and 16 blocks: a block, the most
below a chunk, and a whole chunk, which is the only size with
incrementing counters. Each harness assumes only the stated precondition
of the method it calls. Its callers' harnesses must then show they meet
it.

The full run (`python3 tools/verify/kani/check.py`) takes about 18
minutes on a 4-CPU x86-64 VM. Each harness's time is recorded with
`tools/timings.py` as `kani:NAME`, and a run slower than usual is
reported.

## Seen to fail

`check.py` plants each fault in a copy of the tree, and Kani must report
the failure it names:

- **The wrapper passes SSE4.1 `hash_many` one block too many** (17 at a
  whole chunk). The stub's contract fails: "hash_many: 1 to 16 blocks".
- **The wrapper claims one more input than the outputs have room for.**
  Kani reports a write outside its object.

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
  its assumption, with the reason. When the `Hasher` harnesses come, they
  will check that the bound holds.
- **No caller fault found yet.** The SSE4.1, AVX2 and AVX-512 dispatch
  keeps every kernel inside its contract at every count and size above.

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

**Hours so far:** about 3½ hours of agent time over two sittings, much of
it waiting on CBMC while learning which bounds it can finish. The earlier
Kani work was set aside for its cost (quality manual, "Formal
verification: what we tried and considered"), so this figure is kept for
that comparison.

## Not yet covered

- **The x86-64 callers above `Platform`:**
  - the tree walk (`tree::hash`);
  - the `Hasher`'s `update` and `finalize`;
  - the batch and `throughput` entry points.
- **The kernels those callers reach, which aren't stubbed yet:** the
  partial pass, the output kernels (`output16`, `output8`), packed and
  counter.
- **AArch64:** NEON and SME2, the same way, once x86-64 is done.
- **The run's place:** `check.py` with the long proofs
  (`tools/verify/long-proofs.sh`), in `tools/audit.py` as a long check,
  and the bounds stated in the quality manual.

**Within its bounds, this does not cover** inputs beyond them, targets
Kani can't build, or the kernels themselves, which are the Z3 proofs'
job.
