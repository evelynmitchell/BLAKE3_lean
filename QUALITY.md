# How BLAKE3-Servil protects your results

BLAKE3-Servil computes official BLAKE3 hashes and stays within your buffers.
When a call breaks a rule, the process stops before returning a wrong hash.

The [quality manual](docs/quality-manual.md) holds BLAKE3-Servil's full
verification contracts and reproduction commands. Organization-wide
engineering and supply-chain standards live in the
[Servil Software Factory Manual](https://github.com/servil-software-factory).

## What we check

| Layer | How we check it | What remains outside it |
|---|---|---|
| Assembly kernels | Symbolic proofs check the assembled instructions against a BLAKE3 specification. The proofs check outputs, memory bounds, the calling convention, and secret-independent branches and addresses, at the shapes `tools/verify/README.md` lists, and each kernel's wrapper stops a call outside those shapes in every build (`tools/contracts.py`). | Whether any caller reaches a failing check ([`docs/proof-coverage-gaps.md`](docs/proof-coverage-gaps.md)): tested, not proved. The Rust code around the kernels. Your compiler, assembler, and CPU. |
| Tree algorithms | Lean proofs (`tools/verify/lean/Algorithms.lean`) that the algorithms the library builds the tree with give the specification's result for every input: chunks pushed one at a time on a stack of subtrees, the stack's rows (a subtree held as its parts' values, merged a layer at a time), aligned subtrees hashed apart and merged (the pool, the grouped calls), `b3sum --outboard`'s parent nodes (built a layer at a time, written in pre-order by index), the `Pipeline`'s lazy fold of its pieces' values (`tools/verify/lean/Pieces.lean`), and extended output (a shorter output is a prefix of a longer one; each block is the root's compression at its own counter). | That the Rust follows these algorithms: the tests compare it with the specification's own outputs. |
| Rust types, lints, and calls | Stateful types hold invariants behind private fields, checked constructors, and RAII guards (`Domain`, `Stage`, `CvStack`, `Block`, `Batch`, `TreeHasher`/`Cv`/`LastCv`, `Loan`, `FileEnd`), and internal callers go through the same checked APIs as external callers (`hazmat` is gone). Crate `[lints]` tables deny `unsafe_op_in_unsafe_fn`, `unused_must_use`, `unreachable_patterns`, `clippy::correctness`, and narrowing `as` casts (`clippy::cast_possible_truncation = "deny"`, zero shipped suppressions). Cheap, critical invariants run in every build; `Pipeline` keeps worker state alive for the whole process and aborts if a loan guard drops early; `tools/counts.py` blocks rising counts of undocumented `unsafe`, `debug_assert!`, and truncation allows. | Keeping loaned memory valid until its hash finishes in the `unsafe` lending call. |
| Thread schedules and memory order | [Shuttle](https://github.com/awslabs/shuttle) runs the thread pool's wake-up code and the `Pipeline` across thousands of schedules, and ten planted concurrency bugs each fail the `Pipeline` model. For Apple Arm64 weak ordering, `tools/check-waker-order.py` compiles the production wait paths (`WakerSlot`, `Park`, `sme2_serve`) and verifies their fences against `RCpc` loads, rejecting unfenced controls, and herd7 decides each wait handshake as a litmus test under RC11, the Arm model and x86-TSO (`tools/verify/herd/`), with sixteen planted faults. TLA+ models of the pool's finish line, waker slot and park, and of the `Pipeline`'s rooms and credits, parted messages, loans, groups and storages (`tools/verify/tla/`), one atomic operation an action, are checked by TLC over every schedule of small instances, with liveness (every waiter returns, every piece is taken, every wake reaches a worker, every event is taken, no source starves behind a streaming one), and a room's credit count at its real size (2^30, 64-bit words) is proved in Lean never to wrap, to stay below the closing bit, and to read free exactly when no Room or piece holds the room (`tools/verify/lean/Credits.lean`); eighteen planted faults each fail the models, among them the ten the `Pipeline`'s Shuttle model is held to. | Schedules Shuttle has not tried beyond the TLA+ models' small instances, whether those models match the code, and weak-memory paths outside those wait handshakes. |
| Memory bounds | Guard-page tests and custom guard-page allocators (`tests/guard_alloc.rs`, `threads/tests/guard_alloc.rs`) place unreadable guard pages beside input and output buffers, so reading or writing one byte too far crashes at once. | Paths no test runs. |
| `unsafe` Rust and `debug_assert!` | Every `unsafe` block across all five shipped crates and build scripts carries a `// Sound:` comment verified by `tools/unsafe_reasons.py` (0 undocumented blocks). Every `debug_assert!` in shipped code carries a site comment explaining why it cannot run in release builds. | Whether each stated reason holds: people and audits check that. |
| `b3sum` I/O | `b3sum` hashes the open file handle, checks output writes, rejects empty checkfiles, clamps buffer room before converting to the 32-bit ring read length, and handles short cache-only reads and repeated standard input. On a panic or failed `io_uring` call, it exits at once so the kernel cannot write into freed buffers. | Files modified while `b3sum` reads them (see below). |
| Tests of the tests | Every path is checked against official BLAKE3 test vectors and outputs from the official `blake3` crate, and every public call (the `Hasher`, the throughput and multithreaded calls, the `Pipeline`, the C API, `b3sum`) against vectors the Lean specification computes itself (`test_vectors/lean_vectors.json`: 138 lengths to 4 MiB, by `tools/verify/lean/Vectors.lean`), plus arithmetic work-count lifecycle tests (`src/lifecycle_counts.rs`). Fast native mutation testing (x86-64 Linux and Apple Silicon arm64+SME2) plants small bugs in the library crates one by one and requires a failing test or a written reason. A script removes eleven `b3sum` safety checks one by one and requires a failing test for each. | Bugs outside those mutations and controls. |
| Supply chain | Shipped library crates (`blake3-servil-core`, `blake3-servil`, `blake3-servil-c`) have **zero third-party runtime or build dependencies** on every supported platform (`src/ct.rs` replaces `constant_time_eq`, `libc` is dev-only in `6366776f`, and `core::arch::global_asm!` replaces `cc` in `e36ef4d1` / `#487`), and `b3sum` depends only on `blake3-servil` and `libc`. CI actions, containers, and bootstrap tools are pinned by full SHA/digest; builds run `--locked`; `tools/dependency_policy.py` enforces `cargo-deny` and `cargo-vet` with ten planted-fault controls. | Bugs or compromise in the Rust compiler, OS C library, or remaining dev/test dependencies. |
| Startup (`initialize()`) | Runs the kernels chosen for your CPU against known answers and aborts on a mismatch (`b3sum` calls this at startup). | Tampered binaries, later hardware faults, and one Arm short-message family skipped for startup speed. |
| Landing & release reviews | Every change to shipped code gets a cross-family AI landing review (Rule 2) in a sandbox on our build host (`review-landing`). Before each stable release, multiple separate AI agents using leading-edge models with measured recall on a real defect tree audit the source, stateful types' contracts, and the final version diff. *(After `#499`'s stateful-type rollout, 12 blinded before/after GPT Astra audits dropped findings 82.7%, `168 → 29`, with `0` memory-safety findings.)* | Shared AI blind spots: of fourteen audits of the 0.10 candidate, one model reported the wrong hash it held (six of nine found it when asked to write the type's contract). No independent human security audit has been done. |

We also test the proof tools by planting bugs in kernels (such as a wrong
rotation or an out-of-bounds write) and checking that the tools reject them.

## Verify a release

Linux `b3sum` binaries and the published Rust crates build reproducibly from
the release tag, byte for byte ([how to rebuild and compare](b3sum/README.md)).
GitHub Actions rebuilds them on each release and compares each builder's output
independently against the published release artifacts and their digest files.
Release tags are locked against changes.

Releases are not cryptographically signed. Check the SHA-256 digest from a
channel you trust before running a downloaded binary. Build the C library from
source.

## Use `b3sum` safely

Get your checkfile from a trusted source. `b3sum --check` verifies the files
listed in the checkfile. Extra files in a directory or deleted lines in a
checkfile go unnoticed.

Hash stable files or a filesystem snapshot. Modifying a file while `b3sum`
reads it can produce the hash of mixed bytes without an error
([what each path reads](b3sum/README.md)).

## Run the tests

Building the shipped library crates requires only Rust (no C compiler).
Running the full test suite also uses [cargo-nextest](https://nexte.st)
and a C compiler (for the official `blake3` test oracle and `capi/` tests):

```sh
cargo nextest run --release --lib --tests
cargo nextest run --release --manifest-path threads/Cargo.toml --lib --tests
cargo nextest run --release --manifest-path b3sum/Cargo.toml
```

The [quality manual](docs/quality-manual.md) gives commands for the assembly
proofs and the fault controls.
