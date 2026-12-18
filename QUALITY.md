# How BLAKE3-Servil protects your results

BLAKE3-Servil computes official BLAKE3 hashes and stays within your buffers.
When a call breaks a checkable rule (such as bad shape, unaligned or short
buffers, or out-of-range tree coordinates), the call panics before returning a
wrong hash (and startup self-test failure or early drop of an active `Pipeline`
loan aborts the process); properties the library cannot inspect, such as
supplying `Cv`s produced under a mismatched key to `TreeHasher`, remain the
caller's responsibility as documented on `TreeHasher`.

The [quality manual](docs/quality-manual.md) holds BLAKE3-Servil's full
verification contracts and reproduction commands. Organization-wide
engineering and supply-chain standards live in the
[Servil Software Factory Manual](https://github.com/servil-software-factory/.github/blob/main/manual/01-philosophy.md).

## What we check

| Layer | How we check it | What remains outside it |
|---|---|---|
| Assembly kernels | [The Z3 proof suites](tools/verify/README.md) compare assembled machine instructions directly against a Lean specification of BLAKE3 (`c2sp/BLAKE3/`). They check outputs, memory bounds, alignment, calling conventions, and whether branches or memory addresses depend on secrets. Coverage spans 390 x86-64 core + 51 x86-64 induction + 257 x86-64 packed cases and 739 AArch64 NEON hybrid + 36+ SME2 + 178 AArch64 packed cases (including counter tweaks, chains, and Merkle paths), plus separate suites for RISC-V scalar and RVV 1.0 (`Zve32x`/`Zvkb`) and Arm Cortex-M Thumb-2 scalar and Helium MVE. Instruction models are cross-checked against native CPUs or QEMU (and Arm's Isla specification for AArch64). On Tier 1 Windows x86-64 COFF builds, `build.rs` emits Microsoft x64 `.pdata`/`.xdata` SEH unwind tables for all 52 stack-adjusting assembly frames (verified via `llvm-readobj --unwind` and live Windows `RtlLookupFunctionEntry` / `RtlVirtualUnwind` on dedicated Windows 11 hardware). For the kernels `tools/contracts.py` lists (21 clauses), the wrapper stops a call outside the proved shapes in every build, and a test sees each check fail. | Each harness specifies which group counts, step counts, and pointer contracts it proves. On `main`, the proofs do not cover other shapes, erasure of scratch space, the surrounding Rust (see `next` for the Lean 4 Rust API proofs), or defects in the toolchain, hardware, or emulator. Whether any caller reaches a wrapper's failing check ([`docs/proof-coverage-gaps.md`](docs/proof-coverage-gaps.md)): tested, not proved. The counter-tweak, chain, range, Merkle, RISC-V and Cortex-M kernels have no clause in `tools/contracts.py` yet. |
| Tree algorithms | Lean proofs (`tools/verify/lean/Algorithms.lean`) that the algorithms the library builds the tree with give the specification's result for every input: chunks pushed one at a time on a stack of subtrees, the stack's rows (a subtree held as its parts' values, merged a layer at a time), aligned subtrees hashed apart and merged (the pool, the grouped calls), an outboard's parent nodes (built a layer at a time, written in pre-order by index), the `Pipeline`'s lazy fold of its pieces' values (`tools/verify/lean/Pieces.lean`), and extended output (a shorter output is a prefix of a longer one; each block is the root's compression at its own counter). | That the Rust follows these algorithms: the tests compare it with the specification's own outputs. |
| Rust types and invariants | Stateful types hold invariants behind private fields, checked constructors, and RAII guards (`Domain`, `Stage`, `CvStack`, `Block`, `Batch`, `TreeHasher`/`Cv`/`LastCv`, `Loan`), and internal callers go through the same checked APIs as external callers. Cheap, critical invariant checks stay active in release builds; `Pipeline` keeps its worker-facing `PipeSlot` alive for the process, frees per-pipeline storage once the `Pipeline` and last surviving `Room` drop (`Lent` observes the retained slot), and aborts if an active loan guard drops early. | Keeping loaned memory valid until its hash finishes in the `unsafe` lending call. |
| Thread schedules and memory order | [Shuttle](https://github.com/awslabs/shuttle) runs the thread pool's wake-up code and the `Pipeline` across thousands of schedules, and seventeen planted concurrency bugs each fail the `Pipeline` model. For Apple Arm64 weak ordering, `tools/check-waker-order.py` compiles wait-handshake probes (`WakerSlot`, `Park`, and `sme2_serve`'s announcement/fence paired with a synthetic Acquire load) and verifies their binary CFG fences against `RCpc` loads, rejecting unfenced controls, and herd7 decides each wait handshake as a litmus test under RC11, the Arm model and x86-TSO (`tools/verify/herd/`), with sixteen planted faults. TLA+ models of the pool's finish line, waker slot and park, and of the `Pipeline`'s parted messages, loans, groups, slots and short messages (`tools/verify/tla/`), one atomic operation an action, are checked by TLC over every schedule of small instances, with liveness, and planted faults each fail them; the schedules Shuttle records from the code are checked to be behaviors of those models (`tools/verify/tla/check.py`). A room's credit count at its real size (2^30, 64-bit words) is proved in Lean never to wrap, to stay below the closing bit, and to read free exactly when no Room or piece holds the room (`tools/verify/lean/Credits.lean`). | Schedules Shuttle has not tried beyond the TLA+ models' small instances, and weak-memory paths outside those wait handshakes. The TLA+ models of the `Pipeline`'s rooms and storages state the code before its storage was split, and the recorded schedules are not checked against them; the action queue's model is checked alone, against no recorded schedule. |
| Memory bounds | Guard-page tests and custom guard-page allocators (`tests/guard_alloc.rs`, `threads/tests/guard_alloc.rs`) place unreadable guard pages beside input and output buffers on Linux, macOS, and Windows (`VirtualAlloc` + `PAGE_NOACCESS`), so reading or writing one byte too far crashes at once. | Paths no test runs. |
| `unsafe` Rust and `debug_assert!` | Every `unsafe` block across all three shipped crates (`version`, `core`, `threads`) and build scripts carries a `// Sound:` comment, and every shipped `debug_assert!` carries a `// Debug-only:` comment explaining why it cannot run in release builds; both are verified mechanically by `tools/unsafe_reasons.py` (0 undocumented blocks or `debug_assert!`s). | Whether each stated reason holds: people and audits check that. |
| Causal Testing & fault controls | Every path is checked against official BLAKE3 test vectors and outputs from the official `blake3` crate, and every public call (the `Hasher`, the throughput and multithreaded calls, the `Pipeline`) against vectors the Lean specification computes itself (`test_vectors/lean_vectors.json`: 138 lengths to 4 MiB, by `tools/verify/lean/Vectors.lean`), plus arithmetic work-count lifecycle tests (`src/lifecycle_counts.rs`). Following [Manual Chapter 2](https://github.com/servil-software-factory/.github/blob/main/manual/02-causal-testing.md), [`cargo-causal`](https://github.com/servil-software-factory/cargo-causal) splits each commit's tests from its code to verify red→green causality, paired with independent cross-family semantic fault planting and handcrafted planted-fault controls (`pipeline_model_controls.py`, `verify/mutants.py`, `dependency_policy.py controls`). | Bugs outside tested shapes and planted fault classes. |
| Supply chain | Shipped library crates (`blake3-servil-core`, `blake3-servil`) have **zero third-party runtime or build dependencies** on every supported platform (constant-time equality lives in `src/ct.rs`, `libc` is dev-only, and `core::arch::global_asm!` assembles all kernels directly inside `rustc` with no C compiler). Following [Manual Chapter 3](https://github.com/servil-software-factory/.github/blob/main/manual/03-supply-chain.md), every commit carries 256-bit BLAKE3 integrity headers (`git-bolt`), release tags are immutable and digest-bound (`<tag>+blake3-<64-hex>`), CI actions/containers/tools are pinned by full SHA/digest, builds run `--locked`, and `tools/dependency_policy.py` enforces `cargo-deny` and `cargo-vet` with ten planted-fault controls. | Bugs or compromise in the Rust compiler, OS C library, or remaining dev/test dependencies. |
| Startup (`initialize()`) | Runs a unified six-case chained pass (~5.5 KiB total input) exercising the active scalar/SIMD execution units (including SME2 on Apple Silicon) against official BLAKE3 reference answers (plus x86-64 `LZCNT`/`BMI1` compiled-feature checks) and aborts on a mismatch. | Tampered binaries, later hardware faults, and individual unrolled static assembly variants (covered by Z3 proofs and unit tests). |
| Landing & release reviews | Every change to shipped code receives an independent cross-family AI review in a sandbox before landing. Pre-release audits follow our [pre-registered audit protocol](https://github.com/servil-software-factory/.github/blob/main/manual/05-preregistered-audits.md): exact prompts, target commit hash, and model choices across multiple families are committed and archived *before* running any audit model, and complete unedited raw transcripts, wall-clock duration, token counts, and USD cost are published verbatim (eliminating cherry-picking). *(After our stateful-type redesign, 12 blinded before/after audits dropped findings 82.7%, `168 → 29`, with `0` memory-safety findings.)* | Shared AI blind spots: across fourteen audits of an earlier release candidate, only one model caught a wrong hash it held (six of nine caught it when asked to write the type's contract). No independent human security audit has been done. |

We also test the proof tools themselves by planting bugs in kernels (such as a
wrong rotation or an out-of-bounds write) and checking that the tools reject
them.

## Verify a release

The published Rust library crates build reproducibly from the digest-bound
release tag, byte for byte (`sh tools/crates-release.sh` and
`tools/release_artifacts.py`). The `b3sum` CLI lives in
[`servil-software-factory/b3sum`](https://github.com/servil-software-factory/b3sum).
GitHub Actions rebuilds them on each release and compares each builder's output
independently against the published release artifacts and their digest files.
Release tags carry the canonical `git-bolt` 256-bit BLAKE3 commit identity and
are locked against changes.

Releases are not cryptographically signed. Check the SHA-256 and BLAKE3 digests
from a channel you rely on before running or depending on a release artifact.

## Run the tests

Building the shipped library crates requires only Rust (no C compiler).
Running the full test suite also uses [cargo-nextest](https://nexte.st)
and a C compiler (for the official `blake3` test oracle):

```sh
cargo nextest run --release --lib --tests
cargo nextest run --release --manifest-path threads/Cargo.toml --lib --tests
```

The [quality manual](docs/quality-manual.md) gives commands for the Z3 assembly
proofs and the fault controls.
