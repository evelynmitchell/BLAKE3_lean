# blake3-servil 0.20.0+5d7c17810c5c5d1cd4ccf6d8df2e6f29d504d822, against blake3-servil 0.19.0

No public API changes from `0.19.0`. Drop-in upgrade for callers of `0.19.0`.

## Added

- **Tier 1 Windows x86-64 support (`x86_64-pc-windows-msvc` and `x86_64-pc-windows-gnu`) and Tier 2 Windows AArch64 support (`aarch64-pc-windows-msvc` and `aarch64-pc-windows-gnu`) (`9d5c6957`, `f8c9b910`, `9b4246b0`, `8ea089e7`):**
  - Runs the exact same Z3-proved x86-64 SSE4.1/AVX2/AVX-512 and AArch64 NEON assembly kernels through `core::arch::global_asm!` with **zero C compiler** and **zero third-party runtime or build dependencies** (Windows x86-64 kernels cross the Rust-to-assembly boundary via `extern "sysv64"` so inner loops add no XMM register spills).
  - Emits Microsoft x64 COFF `.pdata`/`.xdata` SEH unwind tables for all 52 stack-adjusting x86-64 assembly frames directly in `build.rs`, verified with `llvm-readobj --unwind` and live Windows `RtlLookupFunctionEntry` / `RtlVirtualUnwind` on Windows 11.
  - Runs the full trailing guard-page `GlobalAlloc` test suites (`VirtualAlloc` + `PAGE_NOACCESS`), detached-stderr startup fail-stop tests, doctests, and `clippy` natively on Windows 11 (`AMD Ryzen 9 3900X`, 451/451 `cargo-nextest` tests passing) alongside full 96-round `bench-hashes` hardware measurements.
  - Uses `Sleep(1)` during startup initialization wait on Windows so lower-priority initializers cannot be starved by a higher-priority waiter.
- **Z3-proved AArch64 unrolled single-block `c1u` kernel (`b0c41a0a`):**
  - Added a Z3-proved unrolled AArch64 NEON single-block compression kernel (`c1u`) for `TreeHasher` and SUPERCOP export, verified with full AArch64 `long-proofs` (`prove_hybrid` 573/573, `cross_check` 89/89, `mutants` 72/72).
- **`git-bolt` digest-bound release tags by default (`d6f26d12`):**
  - `tools/gen-ver.py`, `tools/release_artifacts.py`, and CI create and verify digest-bound `vX.Y.Z+blake3-<64-hex>` tags by default.

## Fixed & Hardened

- **Whole-repository two-family security and correctness audit fixes (`c783b86a`, `#672`):**
  - **Unix post-`fork()` initialization barrier:** tagged the startup initialization sentinel with the active process ID so a child process forked after a parent finished `initialize()` cannot deadlock or skip self-test state on `fork()`.
  - **Windows fail-stop watchdog:** added a 1-second `CreateThread` watchdog and architecture fail-stop instruction path so Windows self-test abort paths cannot hang even if exception handlers interfere.
  - **AArch64 SME2 stack-fallback scratch zeroing:** scrubbed the stack-allocated CV scratch buffer before returning from the SME2 fallback path.
  - **`update_each` preflight and unwind safety:** validated input shapes before dispatching worker chunks and drained in-flight work cleanly if a caller panics during unwind.
  - **FFI and counter hygiene:** added explicit `_pad` bytes on `Input` for zero uninitialized padding across FFI boundaries, switched Tier-2 scalar counter increments to explicit `wrapping_add`, and cleared stale wakers in `Pipeline`'s `WaitFut`.
- **Whole-repository simplicity and consistency pass (`3094a39a`, `#673`):**
  - Replaced scattered object-format booleans in `build.rs` with an explicit `ObjFmt { MachO, Coff, Elf }` enum plus comment stripping, deduplicated `aarch64_parent_compress`, removed `mem::take` from `OutputReader::fill_one_block`, unified `packed_rem_serial_limit` into a single `match`, and removed redundant `is_batch` plumbing in `Pipeline::finish_multi_slot`.
- **Merkle byte-stride guard (`a887a615`):**
  - Guarded an unused byte-stride multiplication when `n < 8` in `compress_merkle_paths_trunc16` and tightened docstrings noted during the `0.19.0` audit.

# blake3-servil 0.19.0+e312713f1377cb7fbcfaa8edfc3a3612133d3bf8, against blake3-servil 0.17.0

If you use `throughput::hash`, change the name to `throughput::hash_blocks`.
The arguments and result are unchanged. `convenience::hash` and
`TreeHasher::hash` still take byte slices.

The notes below cover changes since `0.17.0`. The migration guide distinguishes
changes already present in the `0.18.0` crates from changes in `0.19.0`.

## Added

- **Z3-proved SME2 Merkle-16, SME2 sep-hybrid `h18`/`h19`, and fused Merkle-path Verify walkers (`b7a00d35`, `93c7b764`):**
  - Added single-path (`compress_merkle_path_trunc16`) and 16-lane multi-path
    (`compress_merkle_paths_trunc16`) fused Merkle-climb primitives across
    AVX-512 (zero-spill `zmm16..zmm23` `avx512_tweak_merkle16`, stack frame
    trimmed from `1,472 B` to `960 B`), AVX2, SSE4.1, AArch64 SME2
    (`sme2_tweak_merkle16`, single `smstart`/`smstop` across the full climb),
    AArch64 NEON, and Arm Cortex-M55 Helium MVE.
  - Added Z3-proved AArch64 SME2 + NEON separate-region hybrid kernels
    (`h18`/`h19`, `16` SME2 lanes + `2` or `3` NEON scalar/vector lanes with
    zero cross-region interleaving) for counter-tweak `0`/`16`/`32`/`64`-byte
    compression (`sme2_packed_tweak64_h19` dispatched at `g19 >= 4`),
    `tweak_range0`, and `tweak_seq32`, plus 4-lane Cortex-M55 Helium MVE
    `tweak_range0`.
  - The packed kernel proofs check 248 x86-64 and 172 AArch64 cases against
    the BLAKE3 specification, including bounded group and step counts.
- **Z3-proved 8-lane AVX2 and 4-lane Cortex-M55 Helium MVE `xof_many` kernels (`1e7b5635`, `bb080a9a`):**
  - Added 8-lane AVX2 and 4-lane Cortex-M55 Helium MVE `OutputReader::fill`
    kernels for contiguous multi-block XOF output. Filling the next 4 KiB
    of a continuous output stream was about 3.6× as fast on AMD EPYC 7443
    as in `0.17.0`. On AMD Ryzen 7 9700X the time was unchanged.
- **Deterministic zero-Rust SUPERCOP exporter (`70f96906`) and deterministic Step-9 release publisher (`tools/release_publish.py`):**
  - `tools/supercop_export.py` exports reproducible, zero-Rust SUPERCOP C
    bundles directly from proved repository assembly.
  - `tools/release_publish.py` (`17056e66`) automates Step 9 of `CONTRIBUTING.md`
    (verifying `tools/release-check.py`, `git-bolt` digest-bound tag
    integrity, staged `.git` + `.cargo_vcs_info.json` inside every `.crate`,
    `dist/` SHA-256/BLAKE3 inventory, CHANGELOG hygiene, topological 3-crate
    `cargo publish --locked --no-verify`, immutable GitHub Release publication,
    and post-publish `--published --rebuilt` byte-for-byte verification).
  - The staged checkout for `0.18.0` omitted `.cargo_vcs_info.json` from
    the crates.io archives. The release checks stopped publication of the
    GitHub Release. The publisher now checks this metadata before upload.

## Removed / Breaking (pre-1.0 API pruning for `0.19.0`)

**From `0.18.0` to `0.19.0`** (`98df33a5`, `b90d602d`):

- Both crates now call the aligned-input function `throughput::hash_blocks`.
- `Packed<N>` and borrowed `[[u8; N]]` batches support 16, 32 and 64 bytes.
  For other lengths, including 8, 24, 40 and 48 bytes, use
  `Batch::from_blocks_with` or the owning `OwnedBatch` in `blake3-servil`.
- For truncated ordinary hashes or counter ranges, call `hash_many` or
  `TreeHasher::compress_counter_range` and take the first 16 bytes of each
  result. Removed `TreeHasher::hash_many_trunc16`, `compress_counter_range_trunc16`,
  `compress_chains_24_addr8_trunc16` and `find_counter_range_at`.
- Both crates expose the same `TreeHasher` type. `TreeHasher::root_output`
  is gone. For extended output, feed the message to a `Hasher` and call
  `finalize_xof`. Empty messages retain their specialized SIMD kernels.
- `Hasher::update_with` and `TreeHasher::subtree_halves` are internal.
  For pooled updates, use `blake3_servil::throughput::update_multithreaded`.

**Also changing from `0.17.0`** (`49e7f5f7`): earlier releases exposed
`hash_many_trunc16`, `hash_pairs_16_trunc16`, `hash_merkle_path_16`,
`hash_counter_range`, `hash_counter_range_trunc16`, `find_counter_range`,
`hash_chains_32_trunc16` and `hash_chains_varlen_32_trunc16` as free functions
and methods. Those calls and the full-width `TreeHasher::compress_many_at`
and `compress_many_32_sequential` are gone.

`TreeHasher::compress_merkle_path_trunc16` and `compress_merkle_paths_trunc16`
walk one or several paths using a 32-byte child pair and a separate counter.
They are **not drop-in replacements** for `hash_merkle_path_16`, which hashed
48 bytes per level. To reproduce existing roots, keep the original prefix and
index encoding, hash each 48-byte message in the original mode, and take the
first 16 bytes at each level. See the [current API](docs/core-api.md).

## Faster

- **AVX2 9-lane (`p9`) counter-tweak hybrids & Zen 5 scalar `compress_in_place` (`bb080a9a`, `06050b98`, `b7a00d35`):**
  - Added Z3-proved 9-lane (`8 AVX2 + 1 GPR`) `packed_tweak`, `range0`,
    `seq32`, and strided `chain16` kernels for non-AVX-512 x86-64 CPUs.
  - Kept AMD Zen 5 single-block `compress_in_place` (`block_len <= 32`) on
    register-resident scalar GPR while keeping `block_len > 32` full-block
    chunk tails on `avx512::compress_in_place` (avoiding `+11.0%` Zen 5
    `OneMessage` `3839 B` regression while keeping SSE4.1 on Zen 3 and Ice
    Lake) and trimmed `avx512_tweak_merkle16` register spills completely
    (`93c7b764`).
- **Streaming and Pipeline throughput (`618dd498`, `#660` `0d4fb7c4`):**
  - `Hasher::update_reader` now grows its buffer progressively and uses
    `length_hint` to choose the initial size. Reading 64 KiB from memory
    was about 2.3× as fast on AMD Ryzen 7 9700X and 1.9× as fast on AMD
    EPYC 7443 as in `0.17.0`, with or without a length hint. These tests
    measure hashing and copying, not disk I/O.
  - Added software prefetching on AArch64 and a fast path in `Pipeline`
    for a message that fills one 64 KiB room. Keeping the hint together
    with the pending message tag (`ce6ef5b3`) avoids extra stack traffic
    when opening short messages in the EPYC 7443 benchmark build.
  - Gated AArch64-only `ACTION_SME2` checks in `Pipeline::{push_member, publish_open}`
    under `#[cfg(target_arch = "aarch64")]` (`#660` `0d4fb7c4`), restoring
    zero regression on Intel Ice Lake `ContinuousMessages|256 B` against `0.17.0`
    while keeping AArch64 codegen byte-identical.
- The x86 packed proof harness now runs independent cases in parallel (`93c7b764`).

## Simplified

- **Core simplicity pass & retirement of pre-0x63 BLINCS APIs (`49e7f5f7`, `c05be17b`):**
  - Removed retired pre-0x63 BLINCS kernels, generators, and proofs, and
    unified packed dispatch, `Aligned128`, workspace lints, FFI cohesion, and
    progressive `update_reader` (net `-4,100+` lines removed).
- **Leaner CI (`9958e9c5`):**
  - Dropped the redundant macOS PyPy job and path-scoped heavy ISA emulation
    jobs to core/assembly/threads/CI changes.

# blake3-servil 0.17.0+968b9db7b7d6c46bd3c50d5bea9b2d32b3f27a33, against blake3-servil 0.16.0

What changed since `0.16.0`, each item with its issue or commit. Every
figure names its machine.

## Added

- **Z3-proved 64-bit counter-tweak single-block SIMD primitives (`#651` `6483b1c3`):**
  - Added general-purpose single-block (`<= 64 B`) counter-tweak primitives
    across AVX-512 (x32/x16), AVX2 (x8), AArch64 pure 16-lane SME2, AArch64
    NEON (p11/x4), and Arm Cortex-M33/M55 Helium MVE (plus matching
    `TreeHasher` and `blake3-servil` wrappers and full `docs/core-api.md`
    signatures):
    - `compress_many_{0,16,32,64}_at_trunc16` (`packed_tweak{0,16,32,64}`):
      arbitrary per-lane 64-bit BLAKE3 block counters;
    - `compress_chains_16_strided_trunc16` (`tweak_chain16_strided`):
      strided iterated 16-byte hash chains with per-step counter;
    - `compress_range_{0,16}_at_trunc16` (`tweak_range0`, `tweak_range16`):
      contiguous counter-range 0 B / 16 B generation;
    - `compress_many_32_seq_at_trunc16` (`tweak_seq32`): sequential-counter
      32 B compression for contiguous Merkle folds;
    - `find_counter_range_at` (`tweak_find32`): SIMD search over contiguous
      counters matching a predicate mask.
  - Every generated assembly kernel is proved byte-for-byte against Lean's
    BLAKE3 spec with Z3 (`394/394` cases: `234/234` x86-64 + `160/160`
    AArch64), cross-checked against real x86-64 (`384/384` vector forms) and
    Arm64 (`89/89` vector forms) hardware, and verified across all 26
    `long-proofs.sh` checks.
- **RISC-V Tier 2 RVV 1.0 (`Zve32x` + optional `Zvkb`) multi-lane kernels (`#631` `dbf3b54e`, `d966763e`):**
  - Added `Platform::RiscvZve32x` and `Platform::RiscvZvkb` with Linux
    runtime detection via raw `SYS_riscv_hwprobe` (plus `AT_HWCAP` fallback
    for pre-6.4 kernels) and bare-metal `no_std` compile-time detection
    (zero libc).
  - Accelerated `hash_many`, `hash_chains_32_trunc16`,
    `hash_chains_varlen_32_trunc16`, `hash_pairs_16_trunc16`, `Packed<N>`,
    short `Batch`, and `hash_counter_range_*` with Z3-proved RVV 1.0
    kernels (`44` proof cases across `VLEN=128/256`, zero unresolved ELF
    relocations) and QEMU 11.1.2 cross-checks across `VLEN=64/128/256/512/1024`.

## Faster

- **AVX2 9-lane (`8 AVX2 + 1 GPR scalar`) hybrid `chain32` fixed and varlen kernels (`#644` `e4fe597e`):**
  - Interleaves one Round-0-hoisted GPR scalar lane alongside 8 AVX2 lanes on
    non-AVX-512 x86-64 CPUs, Z3-proved across all 25 fixed-9 and varlen-9
    symbolic cases.
  - Measured native AMD EPYC 7443 (Zen 3) A/B speedups:
    - Fixed `hash_chains_32_trunc16`: `n=9` `-35.1%`, `n=18` `-29.3%`,
      `n=36` `-16.7%`, `n=128 (steps=7)` `-2.1%`, `n=128 (steps=15)` `-3.9%`.
    - Varlen `hash_chains_varlen_32_trunc16`: `n=32` `-1.4%`, `n=64` `-7.2%`,
      `n=128` `-7.7%`.
- **In-register zero-word-pruned Intel AVX-512VL and SSE4.1 `merkle_path` climb (`#645` `cce17cfc`):**
  - Keeps the running 16-byte Merkle node, 4 state rows, and 3 non-zero
    message vectors in XMM registers across all levels on Intel x86-64
    (AMD x86-64 remains on scalar).
  - Measured native Intel Xeon Gold 6330 (Ice Lake, 2.0 GHz, `no_turbo=1`)
    speedups:
    - AVX-512VL: `h=12` `-9.9%`, `h=35` `-9.2%`, `h=42` `-9.2%` (`201.4 -> 183.0 cyc/lvl`).
    - SSE4.1 (non-AVX-512 Intel): `h=12` `-5.0%`, `h=35` `-4.5%`, `h=42` `-4.3%`.
- **SME2 `chain32_varlen` Round-0 `za0h` hoisting (`#643` `96b995b1`):**
  - Hoists loop-invariant Round-0 state into `za0h` inside
    `blake3_servil_sme2_chain32_varlen_trunc16` (saving 20 SME2 vector
    instructions per step across all 16 lanes; 55 Z3 proof cases).

## Fixed and Changed

- **`ContextKey` marked `#[repr(transparent)]` (`#647` `e6afef8b`):**
  - Guarantees `ContextKey` has the exact layout and ABI of `[u8; KEY_LEN]`
    so C-ABI FFI wrappers (such as `blake3-servil-c`) can embed and pass it
    across `extern "C"` boundaries without `improper_ctypes_definitions`,
    while keeping safe-Rust construction opaque.
- **Core simplicity pass (`#354` `81e45df2`):**
  - Removed vestigial chain/Merkle const generics and dead panic tables
    (`-81` shipped LOC, `-40 B` Cortex-M stack) with zero public API or
    algorithmic changes.
- **SUPERCOP `0.16.0` eBASH submission (`dc8ba55f`, `ed424471`):**
  - Pinned `supercop/crypto_hash/blake3/rust_servil` to `0.16.0` (`54849b46`)
    and recorded the eBASH submission hashes and native 5-host cycle counts.

# blake3-servil 0.16.0+5df9c97022e6db0e6704569acae159002db9b052, against blake3-servil 0.15.0

What changed since `0.15.0`, each item with its issue or commit. Every
figure names its machine.

## Added

- **`Prepared` for `&[[u8; 64]]` and `Packed<64>` (`#635`, `#639`):**
  - Added `Prepared` implementation for `[[u8; 64]]` slices and `Packed<64>` (matching `16`, `32`, and `48`) so callers can pass 64-byte single-block batches directly to `hash_many`, `hash_many_trunc16`, and `hash_many_multithreaded`.
- **Zero-`unsafe` Merkle authentication-path climb API (`#627` `b2981f5c`):**
  - Added portable, `#![no_std]`, zero-`unsafe`, zero-allocation
    `throughput::hash_merkle_path_16` (plus matching `TreeHasher` and
    `blake3-servil` wrappers) with `CPUID` leaf-0 `AuthenticAMD` detection
    selecting the zero-word-pruned scalar path on AMD x86-64 / AArch64 /
    RISC-V and in-place platform compression on Intel x86-64 and Cortex-M.
  - Measured 42-level climb speedups vs sequential `TreeHasher::hash`:
    - AMD Ryzen 7 9700X (Zen 5): `-50.9%`.
    - AmpereOne VM (AArch64): `-28.5%`.
    - AMD EPYC 7443 (Zen 3): `-16.0%`.
    - Intel Xeon Gold 6330 (Ice Lake): `-6.8%`.

## Faster

- **Direct-load 64-byte single-block (`packed64`) SIMD fast path (`#639`):**
  - Added formally Z3-proved direct-load 64-byte kernels (`avx512_packed64_x32`,
    `avx512_packed64`, `sme2_packed64`, `neon_p11_packed64`, plus Cortex-M Helium
    MVE `hash_packed_mve`) writing 16-byte truncated or 32-byte full digests
    directly with zero pointer table and zero stack expansion.
  - Routed `hash_many_trunc16` on 64-byte single-block batches through `packed64`
    on AVX-512, SME2, NEON, and MVE (keeping AVX2/SSE4.1 on `output8`/`sse41`
    where Zen 3 and Ice Lake small tails are faster), and routed 32-byte
    `hash_many` 64-byte runs (`>= 16` on AVX-512, `>= 11` on non-Apple NEON)
    through an out-of-line `hash_run_packed64` helper (preserving `64 B x 3`
    latency and Apple Silicon `FEAT_SHA3`/`Sme2Turn` `Pipeline` dispatch).
  - Measured interleaved A/B speedups on 64-byte batches (`trunc16` / `full32`):
    - AMD Ryzen 7 9700X (Zen 5): `n = 32` `-43.1%` / `-34.6%`, `n = 104` `-24.8%` / `-16.5%`, `n = 1024` `-38.2%` / `-33.4%`, `n = 11528` `-36.1%` / `-26.6%`.
    - AMD EPYC 9255 (Zen 5): `n = 32` `-44.6%` / `-35.1%`, `n = 104` `-24.1%` / `-14.7%`, `n = 1024` `-38.9%` / `-33.3%`, `n = 11528` `-36.3%` / `-30.4%`.
    - Intel Xeon Gold 6330 (Ice Lake): `n = 16` `-25.5%` / `0%`, `n = 32` `-17.6%` / `-1.2%`, `n = 104` `-11.1%` / `-2.0%`, `n = 1024` `-10.9%` / `-3.0%`.
    - AmpereOne VM (AArch64 NEON): `n = 32` `-14.1%` / `-9.6%`, `n = 104` `-15.2%` / `-13.1%`, `n = 1024` `-15.5%` / `-12.9%`, `n = 11528` `-13.6%` / `-13.2%`.
- **Pure 16-lane SME2 `counter_w4`, NEON varlen fast-init, and Round-0 chain hoisting (`#636` `b7385c70`, `#638` `701cfbe2`):**
  - Replaced the hybrid `16+2` SME2 `counter_w4` kernel with a pure 16-lane
    register-resident kernel (`-1,249` net LOC, eliminating Apple M6
    CPU↔SME2 store-ordering drains and ZA0 spills), added fast-zero `V_CNT`
    and `max_steps` early-out in NEON varlen chains, and lowered
    `NEON_PAIRS_PAD_MIN` from `7` to `6`.
  - Hoisted loop-invariant Round-0 Col 0 / Half-Col 1 in AArch64 NEON `p11`
    fixed chains (`-1.49%` on AmpereOne), replaced scalar init with NEON 4×4
    `trn1`/`trn2` transpose for `n >= 11` varlen chains, and hoisted Round-0
    Col 0 into unused ZMM registers in AVX-512 `x16` fixed (`-1.30%` on Intel
    Xeon Gold 6330 Ice Lake) and `x32` varlen Phase 2 (`-3.20%` on AMD Ryzen 7
    9700X Zen 5; `-2.27%` on AMD EPYC 9255 Zen 5).
- **Branchless child placement in `hash_merkle_path_16` (`#641`):**
  - Replaced data-dependent `if swap` child placement in both
    `climb_path_scalar` (packing each 16-byte child into two `u64` halves with
    4 `core::hint::select_unpredictable` calls, lowering cleanly to 4 `cmovne`
    on x86-64 and 4 `csel` on AArch64 with zero branches) and
    `climb_path_inplace` (branchless 32-bit `select_unpredictable` keeping
    `cur` in `[u32; 4]` with zero 32->64 store-forwarding stall).
  - Measured interleaved A/B speedups on random-index 35-level / 42-level climbs:
    - AMD EPYC 9255 (Zen 5): `-9.4%` (`1697 -> 1538 ns`) / `-9.1%` (`2035 -> 1849 ns`).
    - AMD Ryzen 7 9700X (Zen 5): `-8.8%` (`1334 -> 1216 ns`) / `-8.8%` (`1597 -> 1457 ns`).
    - AmpereOne VM (AArch64): `-3.9%` (`2564 -> 2465 ns`) / `-3.5%` (`3072 -> 2966 ns`).
    - Intel Xeon Gold 6330 (Ice Lake): `-1.2%` (`3556 -> 3513 ns`) / `-1.2%` (`4261 -> 4210 ns`).
- **Bare-metal Arm Cortex-M33/M4 Thumb-2 and Cortex-M55/M85 Helium MVE footprint, batch, and compression overhaul (`#620` `f7dd5ee9`, `#622` `057a0b29`, `#629` `a4ed04b6`):**
  - Cut Cortex-M `initialize()` peak stack usage by `-87%` (`51.7 KiB -> 6.7 KiB`),
    shrunk `core::mem::size_of::<Hasher>()` by `-87%` on scalar Cortex-M33
    (`27 KiB -> 3.5 KiB`) and `-76%` on Cortex-M55 Helium MVE (`27 KiB -> 6.5 KiB`),
    cut `probe_hasher` stack by `-83%` on M33 (`38.3 -> 6.5 KiB`), and reduced
    `.text` Flash size by `-21.9%` on Cortex-M33 (`36.3 -> 28.4 KiB`) and
    `-24.6%` on Cortex-M55 MVE (`74.4 -> 56.1 KiB`).
  - Added zero-word-pruned 4-lane Armv8.1-M Helium MVE kernels
    (`compress4_w4/w8/w12_mve` and `chain32_trunc16_mve`) and wired 4-lane MVE
    dispatch across `hash_many`, `hash_many_trunc16`, `hash_pairs_16_trunc16`,
    `hash_counter_range`, `hash_counter_range_trunc16`, and fixed/varlen
    32-byte hash chains (`chain32_trunc16_mve` at `348` insns/step/lane,
    `1.97x` fewer insns/step than scalar Thumb-2, with zero-allocation
    64-chain LPT-quad varlen stack waves).
  - Deferred-rotation barrel-shifter fusion (`-220 ror.w`) and `r12`
    column/diagonal handoff shrunk `compress16a_thumbv8m` from `1,216` to `874`
    instructions (`-28.1%`) and added zero-word-pruned scalar Thumb-2 kernels
    (`compress8_w16a`/`w36a`/`w48a`/`w64a`, `chain32_trunc16` at `684`
    insns/step) with strict `CCR.UNALIGN_TRP = 1` safety and untouched
    `CONTROL.FPCA`.
- **AVX-512 32-lane double-pumped varlen chains and Round-0 hoisting (`#623` `a7caed75`, `#626` `3aaa069a`, `#628` `a19b5523`, `#630` `245d6d2c`):**
  - Added Z3-proved 32-lane double-pumped AVX-512 variable-length chain kernels
    with latency-aware dispatch on wide AVX-512 (Zen 5) and Round-0 constant-prefix
    hoisting in `emit_avx512_x32`:
    - AMD EPYC 9255 (Zen 5 AVX-512) vs `73f8ce2f`: `chain32_varlen` 180
      `10,338 -> 7,251 ns` (`-29.9%`); `chain32_fixed` `4608x15` `231.2 -> 228.1 us` (`-1.3%`).
  - Hoisted loop-invariant Round-0 state across AVX2 fixed chains (`-2.3%` cycles
    on Zen 3), SME2 `za0h` fixed chains (`-20` SME2 vector instructions/step,
    zero stack spills), AArch64 NEON 11-lane chains (`-1.1%..-1.5%` on AmpereOne),
    AVX-512 16/32-lane chains (`-0.8%..-2.3%` on Xeon Gold 6330 Ice Lake;
    `-0.5%..-0.8%` on Ryzen 7 9700X Zen 5), and 16-byte `hash_counter_range`
    (`counter_w4` `-6.4%` on AMD EPYC 7443, `-5.6%` on AMD Ryzen 7 9700X,
    `-0.8%` on Intel Xeon Gold 6330; `pairs16` `-1.0%..-2.3%` on EPYC 7443 /
    Xeon 6330).
  - Unified `packed_rem_serial` for AArch64 `rem <= 2` (`-5.3%` on AmpereOne
    small packed batches) and `NEON_PAIRS_PAD_MIN = 7` (`-6.8%` at `n = 7` on
    AmpereOne, removing `NEON_PAIRS_OVERLAP_MIN`).
- **L1I-safe small-batch dispatch and overlapping wide tails (`#621` `f2b14ef7`):**
  - Kept small cold batches inside L1I on x86-64 (AVX-512/AVX2) and AArch64
    (NEON/SME2) while covering post-loop remainders with overlapping wide
    `x32`/`x8`/NEON tails; left `TreeHasher::hash` and `Hasher` untouched.

## Removed (Breaking Pre-1.0 Simplification)

- **Removed unused 20-byte truncated/40-byte XOF APIs and `Packed<56>` (`#607`):**
  - Removed `Packed<56>`, `Prepared` for `&[[u8; 56]]`, `hash_many_trunc20`,
    `hash_many_xof40`, `hash_pairs_20_trunc20`, `hash_chains_36_trunc20`, and
    `hash_chains_varlen_36_trunc20` (and their `TreeHasher` / `blake3-servil`
    wrappers and generated assembly kernels — deleting ~98,000 lines of
    generated assembly and 32 redundant kernels). The standard 32-byte BLAKE3
    and 16-byte truncated/Merkle/chain/counter-range APIs remain in full.

## Simpler, Hardened, and Verified

- **Independent two-family Rule 2 and Simplicity & Consistency audits across every `0.16.0` wave (`73f8ce2f`, `3fb7f938`, `#629`):**
  - Closed a `CCR.UNALIGN_TRP = 1` unaligned-read hazard in Cortex-M
    `hash_chain_one` (using byte-only `read_volatile::<u8>` word assembly and
    saving `128 B` of Cortex-M stack), tightened `aligned_block_words` to return
    `&[u32; 16]` and `hash_chain_one` to require `NonZeroU32` steps, replaced
    silent-skip MVE wave checks with fail-closed `expect()` calls, unified
    Cortex-M kernel dispatch via explicit `const fn` tables, hardened
    `tools/verify/thumb.py` with planted-fault unit tests in `test_thumb.py`,
    and extended QEMU Cortex-M33/M55 cross-checks through `steps = 255` with
    `u32::MAX` counter wraparound.
  - All 12 Arm Cortex-M Thumb-2/MVE kernels (up from 2 in `0.15.0`) and all
    x86-64 / AArch64 / RISC-V kernels are machine-checked in Z3 against the
    BLAKE3 specification and cross-checked against live CPU / QEMU execution.
- **RISC-V Tier 2 verifier & CI hardening (`#633`, `#634`, `021b6e52`):**
  - Replaced assembler-dependent `li` pseudo-ops in `tools/gen_riscv_scalar.py`
    with concrete RV64I `lui` + `addiw` instructions, added `addiw` and live
    `sp` lower-bound stack checks to `tools/verify/riscv64.py`, added four
    RISC-V planted-fault mutants and shared 4-ISA memory-contract tests, wired
    `prove_riscv.py` and `cross_check_riscv.py` into CI on LLVM 18, and closed
    `tools/causal_check.py` exemptions on verifier/gate code.
- **API consistency & type-safety cleanup:**
  - Made `ContextKey` an opaque newtype (`ContextKey([u8; 32])`, secret-safe
    `Debug`, `as_bytes()`, `Clone`/`Copy`/`Eq`/`PartialEq`; breaking vs the
    prior `[u8; 32]` alias, which also implemented `Default`/`Ord`/`Hash`/
    `AsRef<[u8]>`) so `Mode::DeriveKeyWith` refuses raw `[u8; 32]` arrays at
    compile time.
  - Unified `Batch` and `Prepared` across `blake3-servil-core` and
    `blake3-servil`: `blake3_servil::throughput::Batch` is now a direct
    re-export of `blake3_servil_core::throughput::Batch` (borrowed, zero-alloc),
    heap-backed owned batches live on `throughput::OwnedBatch` (`Vec<Block>`,
    `'static`, no `Cow`), `Prepared` is a single `unsafe`-sealed trait shared
    by both crates, `throughput::{hash_many, hash_many_trunc16}` are
    re-exported directly from `core`, `Packed<N>` keeps its generic
    `Prepared` implementation (enforcing `N ∈ {16, 32, 48, 64}` at construction),
    and the duplicate `Prepared` impls on
    `Vec<[u8; N]>` / `Box<[[u8; N]]>` were removed (pass `&vec[..]` /
    `&boxed[..]` to `hash_many*`, or `OwnedBatch` / `Packed<N>` to
    `Pipeline::new`).
  - Collapsed `blake3_servil::throughput::TreeHasher` via `Deref<Target =
    blake3_servil_core::throughput::TreeHasher>` (retaining `new`,
    `on_this_core`, and `root_output` returning `blake3_servil::OutputReader`),
    collapsed `Pipeline`'s four constructors (`new`, `with_batches`,
    `with_owners`, `with_owners_and_batches`) into a single `Pipeline::new`
    with defaults `B = (), P = OwnedBatch` (callers omitting `owned`/`batch`
    calls annotate `let mut p: Pipeline<_> = Pipeline::new(..)` or
    `Pipeline::<Tag>::new(..)`), and consolidated all hidden
    cross-crate hooks (replacing `thread_support`, `throughput::blocks_per`,
    `Batch::in_place`, `Part::from_checked_slots`,
    `TreeHasher::{subtree_cv_under, try_hash_group}`, and root `__*` helpers)
    into `#[doc(hidden)] pub mod __private`.

# blake3-servil 0.15.0+17c33b53947bc29db51a058ec5f9ff304021626b, against blake3-servil 0.14.0

What changed since `0.14.0`, each item with its issue or commit. Every
figure names its machine.

## Added

- **Arm Cortex-M Tier 2 support (`#616`, `afb617f3`, `8b7cb714`):**
  - Added bare-metal `#![no_std]` support for `thumbv8m.main-none-eabi` and
    `thumbv8m.main-none-eabihf`: a formally proved Thumb-2 scalar compression
    kernel (`compress16`, 1,216 proved instructions) for Cortex-M33 and up,
    plus a formally proved 4-lane Helium MVE kernel (`compress4_mve`, 1,589
    proved instructions) enabled with `-C target-cpu=cortex-m55`, `cortex-m85`,
    `cortex-m52`, or `+mve` (supporting both hyphenated and underscore rustc
    codegen spellings; firmware targeting MVE must enable `SCB->CPACR`
    CP10/CP11 before calling `initialize()`).
  - Wired Z3 proofs (`tools/verify/prove_thumb.py`), QEMU execution
    cross-checks (`tools/verify/cross_check_thumb.py`), and Cortex-M33
    (MPS2-AN505) + Cortex-M55 (MPS3-AN547) `cortex_m_tier2` CI builds with
    `CCR.UNALIGN_TRP = 1` alignment verification and anchored C-runtime
    symbol checks.
- **20-byte (`N = 20`) BLINCS-144 SIMD batch, XOF, Merkle-pair, and chain APIs (`#618` `19e85c27`, `#619` `bc7fa8f8`):**
  - Added `Packed<56>` support plus `throughput::hash_many_trunc20`,
    `throughput::hash_xof_40`, `throughput::hash_pairs_20_trunc20`,
    `throughput::hash_chains_36_trunc20`, and
    `throughput::hash_chains_varlen_36_trunc20` (and corresponding
    `TreeHasher` and `blake3-servil` wrappers) across x86-64 AVX-512
    (`x32`/`x16`), x86-64 AVX2 (`x8`), AArch64 SME2 (`19`/`18`-lane), and
    AArch64 NEON (`11`-lane), with 214/214 Z3 assembly proofs and 666/666
    `cross_check_x86.py` forms verified.
  - End-to-end `signet` BLINCS-144 (`PID = 0x57`, `N = 20`) speedups vs
    `0.14.0` baseline across seven measured machines
    (`devonjonte/signet:blincs144-pid57-n20` @ `500b9a669ee9` vs `e2c494f9865b`):
    - AMD Ryzen 7 9700X (Zen 5 AVX-512): KeyGen `145.10 -> 50.78 ms` (`-65.0%`),
      Sign 64 B `9.07 -> 2.35 ms` (`-74.1%`), Verify 64 B `40.9 -> 21.7 µs` (`-46.9%`).
    - AMD EPYC 9255 (Zen 5 AVX-512): KeyGen `181.81 -> 63.23 ms` (`-65.2%`),
      Sign 64 B `11.31 -> 2.93 ms` (`-74.1%`), Verify 64 B `47.8 -> 27.4 µs` (`-42.7%`).
    - Intel Xeon Gold 6330 (Ice Lake AVX-512): KeyGen `528.15 -> 220.49 ms` (`-58.3%`),
      Sign 64 B `27.99 -> 10.14 ms` (`-63.8%`), Verify 64 B `123.2 -> 59.6 µs` (`-51.6%`).
    - 2x AMD EPYC 7443 (Zen 3 AVX2): KeyGen `378.40 -> 226.26 ms` (`-40.2%`),
      Sign 64 B `19.06 -> 10.05 ms` (`-47.3%`), Verify 64 B `77.7 -> 48.7 µs` (`-37.3%`).
    - AmpereOne VM (ARM64 NEON): KeyGen `964.38 -> 606.99 ms` (`-37.1%`),
      Sign 64 B `47.43 -> 26.08 ms` (`-45.0%`), Verify 64 B `176.5 -> 121.0 µs` (`-31.4%`).
    - Apple M6 (SME2+NEON): KeyGen `122.62 ms`, Sign 64 B `6.04 ms`,
      Verify 64 B `40.2 µs`, Sign 16 MiB `12.77 ms`.
    - Apple M4 (SME+NEON): KeyGen `138.52 ms`, Sign 64 B `6.84 ms`,
      Verify 64 B `44.8 µs`, Sign 16 MiB `14.97 ms`.

## Simpler, Hardened, and Verified

- **Whole-crate two-family simplicity passes across core and threads (`4da1770e`, `c0904222`):**
  - Removed 369 net shipped lines and 20 `#[cfg]` conditions across
    `blake3-servil-core` (`FFI` dispatch, counter tiers, Tier 2 scalar, `ct`,
    `many`, `build.rs`) and `blake3-servil` (`Pipeline` waits/futures,
    `Prepared` impls, Linux `lanes` and range helpers) with zero public API
    changes, zero new dependencies, and zero timing regressions on Apple M6.
- **Release and verification hardening (`bba03669`, `d0fb806a`, `c00a41a1`, `61b550dd`):**
  - Hardened `tools/release-check.py`, `tools/release_artifacts.py`, and
    `.github/workflows/release-artifacts.yml` for digest-bound `git-bolt`
    release tags (`vX.Y.Z+blake3-<64 hex>`), version parity across all
    manifests/lockfiles/CHANGELOG, and SHA-256-pinned `git-bolt v1.2.1`
    verification in CI.
  - Updated `tools/causal_check.py` so `refactor`/`perf` commits touching only
    `#[cfg(test)]` helpers do not false-fail red->green causality.
  - Completed a two-family cumulative-diff `0.14.0 -> 0.15.0` RC audit
    (`openai/gpt-6.2-astra` + `anthropic/claude-opus-5.5`, plus
    `anthropic/claude-fable-5.2` on `#619`): `0` cryptographic kernel or ABI
    bugs found. Closed every verified build, Thumb verifier (upward-SP stack
    invalidation, `allow_mve=False` scalar proof guard, `.text` relocation
    rejection, independent `VSLI.32` rotation check), QEMU cache-key, CI
    symbol-allowlist, and 128/130 chain spillover test finding in `61b550dd`.

---

# blake3-servil 0.14.0+e639307ba389f1531b964764405094269eee6373, against blake3-servil 0.13.0

What changed since `0.13.0`, each item with its issue or commit. Every
figure names its machine.

## Added

- **Direct 16-byte truncated batch and Merkle-pair SIMD APIs (`#607`, `#614`, `72ddacd8`):**
  - `throughput::hash_many_trunc16` and `TreeHasher::hash_many_trunc16`
    (plus `blake3-servil` wrappers): direct-load `Packed<16/32/48>` kernels
    across x86-64 AVX-512 (32-lane double-pumped and 16-lane), x86-64 AVX2
    (8-lane), AArch64 SME2 (16-lane), and AArch64 NEON `8+3` (11-lane),
    writing 16-byte digests directly without caller-side 32-to-16 byte scratch
    buffers or copies.
  - `throughput::hash_pairs_16_trunc16` and `TreeHasher::hash_pairs_16_trunc16`:
    direct-load in-place 16-byte Merkle-tree layer folding hashing
    `[prefix(12) || le32(start_u.wrapping_add(i)) || left(16) || right(16)]`
    directly from `&[[u8; 16]]` into `&mut [[u8; 16]]` with zero intermediate
    packing buffer across AVX-512 `x32`/`x16`, AVX2 `x8`, SME2 `x16` (with
    fused `XAR` rotations), and NEON `8+3` (`x11` plus `8..=10` tail).

## Faster

- **Double-pumped 32-lane AVX-512 kernels, x86 variable-length hash chains, and 19-lane SME2 fixed chains (`#612`, `8ab5996d`):**
  - Added 32-lane AVX-512 fixed 32-byte chain, `Packed<16/32/48>`, and
    counter-range (`w4`/`w9`/`w13`/`w16`) kernels with zero state spills and
    L1 memory-folded message adds.
  - Added single-entry AVX-512 (16-lane) and AVX2 (8-lane) variable-length
    32-byte hash chain kernels with in-assembly counting sort
    (`order == NULL`, `n <= 128`, `steps[i] <= 64`), external `order != NULL`
    support, in-place lane refilling, and inline lone-outlier scalar drain.
  - Upgraded AArch64 SME2 fixed 32-byte chain kernel from 18 (`16+2`) to 19
    (`16+3`) lanes (`-3.3%` faster on Apple M6, `-5.3%` on Apple M4).
- **x86-64 small-batch (`N <= 16`) dispatch tuning (`#617`, `0db4d622`):**
  - Routes `N = 1..=2` packed/pair remainders directly through serial
    compression (eliminating 1 KiB `Block::ZERO` staging) and `N = 3..=15`
    remainders through padded or zero-copy overlapping packed/pair SIMD
    kernels (`AVX-512` `x16` on wide Zen 5; `AVX2` `x8` for `3..=8` and
    `AVX-512` `x16` for `9..=15` on `!wide` AVX-512; `AVX2` `x8` for `3..=7`
    on AVX2).
  - Measured silicon speedups vs `72ddacd8` (`0%` regression at exact
    multiples of `8`/`16`/`64`):
    - AMD EPYC 9255 (Zen 5): `Packed<48>` `-10.4%` to `-49.4%` faster;
      `pairs16` `-14.4%` to `-64.3%` faster.
    - Intel Xeon Gold 6330 (Ice Lake): `Packed<48>` `-9.7%` to `-31.8%`
      faster; `pairs16` `-15.6%` to `-58.7%` faster.
    - AMD EPYC 7443 (Zen 3): `Packed<48>` `-5.3%` to `-29.9%` faster;
      `pairs16` `-5.2%` to `-39.0%` faster.
- **SUPERCOP submission updated to `0.13.0` (`#613`, `9f2d6181`):**
  updated `supercop/crypto_hash/blake3/rust_servil` to `f3c1bd7673fa` and
  recorded SUPERCOP 20261018 results (selected on both AMD EPYC 9255 and
  AmpereOne).

## Verification, Hardening, and Interleaved Workloads

- **ISA model cross-checks wired into CI (`#615`, `#617`, `0db4d622`, `b84bc1fb`):**
  - Added `"pairs"` to `tools/verify/cross_check_x86.py` (`601` vector forms
    + `162` memory forms × `200` states + `46` alignment controls on EPYC
    9255 and CI: all agree).
  - Wired `tools/verify/cross_check_sme.py` (`114` streaming instruction
    forms × `40` random states, enforcing runtime `rdsvl == 64` bytes and
    full 5-tuple comparison including scalar `x9`) into CI's QEMU 512-bit
    SVL SME2 job.
- **Cumulative `0.13.0 -> 0.14.0` two-family RC audit (`#615`, `0db4d622`, `b84bc1fb`):**
  - Fresh-context audits across the entire cumulative diff by both
    `anthropic/claude-fable-5.2` (Passes A, B1a/b/c, B2) and
    `openai/gpt-6.2-astra` (3 passes across Rust/CI, x86, AArch64): `0`
    Critical and `0` shipped-runtime High findings.
  - Closed every verifier and Rust-polish catch in `b84bc1fb`: hardware-exact
    immediate shift/rotate count masking and zero-shift flag preservation in
    `tools/verify/x86.py`, two-group aliased in-place (`children == out`) Z3
    proofs across all 5 `pairs16_trunc16` kernels (`prove_pairs_{x86,aarch64}.py`),
    external-order `[0, 2, 0]` and `n=130` (`arg_n=129`) varlen proofs
    (`prove_chain_x86.py`), full interior `cw` coverage for `counter_w*_x32`
    (`prove_counter_x86.py`), and overflow-safe chunk slicing in
    `hash_many_trunc16_on`'s non-packed fallback (`src/many.rs`).
- **Interleaved real-caller workload (`signet` `BLINCS` + mixed-size `TreeHasher::hash` `64 B..1 MiB`, `#615`):**
  `31/31` `signet` tests pass with zero cross-workload mode-switch stalls
  across AMD EPYC 9255 (`Sign` `3.350 -> 3.348 ms`, `Verify` `35.33 -> 35.43 µs`),
  AMD EPYC 7443 (`Sign` `11.855 -> 11.856 ms`, `Verify` `56.61 -> 56.66 µs`),
  Intel Xeon Gold 6330 (`Sign` `11.569 -> 11.575 ms`, `Verify` `77.87 -> 78.07 µs`),
  and AmpereOne VM (`Sign` `31.746 -> 31.887 ms`, `Verify` `138.55 -> 139.63 µs`).

---

# blake3-servil 0.13.0, against blake3-servil 0.12.0

What changed since `0.12.0`, each item with its issue or commit. Every
figure names its machine.

## Breaking changes and migration

- **`blake3-servil-core` is now strictly `#![no_std]` (`#595`, `6c1133eb`):**
  supports bare-metal `x86_64-unknown-none`, `aarch64-unknown-none`, and
  `riscv64gc-unknown-none-elf` with zero `std` or `alloc` dependencies.
  - Owning batch types (`Batch`, `Packed`), `std::io::Write` / `Read`
    adapters, and `Vec`/`Box` `Prepared` implementations moved to
    `blake3-servil` (`threads`). Note that while the same operations remain
    available in `blake3-servil`, their Rust types now live in `blake3-servil`
    rather than `blake3-servil-core`.
  - On bare metal (`target_os = "none"`), callers must invoke `initialize()`
    before enabling preemptive scheduling of other hashing tasks.
- **C API (`capi/`) split out to `servil-software-factory/blake3-servil-c`** (`6bb5fe96`).

## Added

- **RISC-V Tier 2 (`#598`, `31be663a`, `825a80b2`):**
  - Scalar RV64I compression kernel (`tools/gen_riscv_scalar.py`),
    `Platform::RISCV`, QEMU `rv64` + bare-metal `no_std` CI, and machine-checked
    Z3 formal proof (`tools/verify/prove_riscv.py`, `cross_check_riscv.py`).
- **AArch64 SME2 + 11-lane NEON 32-byte hash chains (`#607`, `#608`, `#610`):**
  - Fixed-length (`18-lane` SME2) and variable-length (`18-lane` SME2 +
    single-entry `11-lane` `8 NEON + 3 scalar` continuous-refill NEON) hash
    chains with `SME2_VARLEN_MIN_WORK = 960` tuned for interleaved NEON/SME2
    workloads.
  - 55/55 AArch64 chain cases + 12/12 x86 chain cases formally proved in Z3
    (`prove_chain_aarch64.py`, `prove_chain_x86.py`).
  - End-to-end `BLINCS-BLAKE3-q40-7-7-7-7-14` Verify (1T): Apple M6
    `49.83 -> 48.15 µs` (`-3.4%` faster vs `0.12.0`); Sign `Bulk63x1`
    `6.996 -> 6.771 ms` (`-3.2%`); AmpereOne Verify `149.65 -> 145.96 µs`
    (`-2.5%`).

## Faster

- **AArch64 `k2 + c1` paired prefix (`96e282e8`)**: replaced `q1` with `k2+c1`
  paired prefix and dropped full-chunk partial zero-fill.
- **Core hot-path optimizations (`06e3ffc6`, `2d483ec6`)**: inlined
  `TreeHasher`, `pad_block` in `pair`, `TINY` tree scratch, zero-copy
  `parent_root`, IV hoist, and single-message `hash_many_on` fast path.

## Hardening & Supply Chain

- **Two-family `0.13.0-rc` delta audit (`openai/gpt-6.2-astra` + `google/gemini-4-carbon`):**
  - Bare-metal `fail_stop_bytes` traps now loop back to the trap instruction
    inside the `noreturn` assembly block (`x86_64`, `aarch64`, `riscv64`).
  - Hosted Unix `ensure_slow` parks contending waiters via `usleep(50)` and
    SME2 TLS scratch key creation returns `None` immediately on contention
    (stack fallback), preventing `SCHED_FIFO` priority-inversion deadlocks.
  - Explicit `#[link(name = "pthread")]` on Linux GNU for pre-2.34 glibc
    `no_std` executables using SME2 TLS scratch.
- **Supply-chain trim (`2c4329c7`, `3b456eea`, `e23af9e5`):** `cargo-vet`
  exemptions cut `16 -> 10`; yanked `pin-project-lite 0.2.18` upgraded to
  `0.2.19`; self-contained SUPERCOP/eBASH tarball (`326e87a2`).

---

# blake3-servil 0.12.0, against blake3-servil 0.11.0

What changed since `0.11.0`, each item with its issue or commit. Every
figure names its machine.

## Breaking changes and migration

- **Retired remaining `#[doc(hidden)]` `Platform` and `TreeHasher::*_on`
  worker bridges** (`#460`, `blake3-servil-core` `thread_support` and
  `throughput::TreeHasher`): `Platform` is now crate-private
  (`pub(crate)`); removed `thread_support::{Platform, MAX_SIMD_DEGREE,
  slot_len}` and `TreeHasher::{hash_on, hash_many_on, subtree_cv_on,
  subtree_halves_on, last_cv_on}`, replacing `try_hash_group_on` with
  platform-free `try_hash_group` and `subtree_cv_on` with turn-borrowing
  `subtree_cv_under(&Sme2Turn, ...)`. `Sme2Turn` now exposes opaque
  `acquire()` / `is_sme2()` / `simd_degree()` methods (with zero
  thread-local overhead) so `blake3-servil`'s workers call the same
  checked public `TreeHasher` methods as external callers.

- **`Hasher` is poisoned fail-stop if `update_with` unwinds** (`#465`,
  `blake3-servil-core` `convenience::Hasher`): if `Hasher::update_with`
  unwinds after passing length preflight (for example, a panic in its
  `halves` callback or rejection of returned chaining value positions),
  the `Hasher` is poisoned so every subsequent hashing operation (`update`,
  `update_with`, `update_reader`, `Write::write`, `finalize`,
  `finalize_xof`, `update_each`, `finalize_each`) panics instead of
  silently hashing truncated bytes. `finalize_each` now refuses a poisoned
  `Hasher` rather than resetting it (clones propagate the poisoned state;
  `clone_from` from a healthy source replaces it).

- **Test-only `Platform::{sse41,avx2,avx512,neon,sme2}` constructors gated under
  `#[cfg(test)]`** (`blake3-servil-core` internal `platform::Platform`):
  these test-only per-ISA selectors are no longer exposed in production builds
  (and `Platform` itself is now `pub(crate)` per `#460` above; external callers
  use `TreeHasher::new(..)` and `TreeHasher::on_this_core()`).

- **Removed `cargo::metadata=sme2=1` (`DEP_BLAKE3_SERVIL_CORE_SME2`) build-script
  metadata** (`blake3-servil-core` `build.rs`): `blake3-servil-core` still
  keeps `links = "blake3_servil_core"` so Cargo rejects duplicate unmangled
  assembly symbols in one dependency graph, and still compiles SME2 kernels on
  every supported AArch64 target (Linux and macOS). Downstream build scripts
  that previously read `DEP_BLAKE3_SERVIL_CORE_SME2` should inspect
  `CARGO_CFG_TARGET_ARCH == "aarch64"` for compile-time availability (and
  programs call `initialize()` before hashing and rely on the library's
  checked dispatchers for Linux per-thread SVL verification).

- **`b3sum` split into its own repository (`servil-software-factory/b3sum`)
  and `#[doc(hidden)] blake3_servil::__confine_cli_to_one_node` removed**:
  the `b3sum` CLI (`b3sums` on crates.io) now lives in
  [`servil-software-factory/b3sum`](https://github.com/servil-software-factory/b3sum)
  with its full commit history and self-contained Linux NUMA confinement.
  `blake3-servil` no longer exports the undocumented CLI-only hook
  `__confine_cli_to_one_node`; worker-pool NUMA binding is unchanged.

- **Require `std`; removed `no_std` mode and the `std` Cargo feature**
  (`blake3-servil-core` and `blake3-servil`, `0.12.0+dev`): `build.rs`
  accepts only std-capable 64-bit little-endian x86-64 Linux and AArch64
  Linux/macOS (on targets without an installed `core`, such as
  `x86_64-unknown-linux-none`, if Cargo stops early showing only `E0463`,
  rerun with `--keep-going` to also see the supported-target diagnostic),
  and `blake3-servil` always linked `std`. Callers
  upgrading from `0.11.0` should remove `features = ["std"]` /
  `blake3-servil-core/std` / `blake3-servil/std` from `Cargo.toml`.
  Disabling default features (`default-features = false`) no longer opts
  out of `std`; programs that must not link `std` should use official
  `blake3` with `default-features = false`.

## Faster

- **Minimal "outside-the-box" startup self-test** (`#375`, `blake3-servil-core`
  `self_test`): unified x86-64 and AArch64 onto one 6-case Ferguson-chained
  startup table (~5.5 KiB total input, ~6 KiB of case buffers excluding
  `Hasher` frames, verified inside a 128 KiB thread stack) exercising the
  scalar ALU, `.rodata` IV, active SIMD vector unit (NEON+SHA-3 / SSE4.1 /
  AVX2 / AVX-512), SME2 512-bit streaming matrix unit (`rdsvl` 64 bytes / 16
  `u32` lanes, downgrading publication to verified NEON if SME2 declines), tree
  folding, batch dispatch + tail, `Keyed`/`DeriveKey` domain flags, `Hasher`
  XOF seek/fill, and x86-64 `LZCNT`/`BMI1` compiled-feature guard. Removed the
  44-case AArch64 per-kernel sweep and the 6 redundant per-kernel-family
  startup passes (`ffi_{avx512_32,output,partial,packed,counter,chain}`), which
  are already covered by Z3 machine-code proofs and unit tests (`-1,037` net
  lines, `-14.5 KiB` Rust machine code on x86-64; fresh-process `initialize()`
  dropped `547.8 → 113.8 µs` [`4.81×` faster, `-79.2%`] on AmpereOne `arm-vm`
  and `57.4 → 21.8 µs` [`2.63×` faster, `-62.0%`] with guest `.text` pages
  touched dropping `55 → 18` on AMD Threadripper PRO 7975WX).

- **Apple/AArch64 SME2 full-vector 64-byte output stores across the five SME2
  kernel files updated in `#590`** (`c/blake3_{packed,output,chain}_sme2_aarch64.S`,
  `c/blake3_sme2_aarch64.S`, `c/blake3_sme2_hybrid_aarch64.S`):
  replaced full-group partial-predicate ZA tile stores
  (`st1w { za1h.s[...] }, p2`) with full-vector 64-byte unmasked `st1w { z.s }, p0`
  stores (mirrored `za1v` + `ext #32` for 32-byte outputs; 8-`zip` + 4×64 B
  `st1w p0` for 16-byte chain outputs; `-9` net lines including generators,
  94/94 full-run Z3 proofs across `prove_sme2` 41 + `prove_packed_aarch64` 18 +
  `prove_output_aarch64` 23 + `prove_chain_aarch64` 12).
  Measured natively on Apple M6 (`mac-m6-timing`, job
  `20261128T093101Z-john-check-issue590-b0acf15`, 64-pair confirmation):
  - `blake3-servil-st|solo|ContinuousBatches|16`: `-11.7%` (`-10.8%` cycles, `-0.3%` instructions).
  - `blake3-servil-st|solo|LentBatches|16`: `-11.7%` (`-10.8%` cycles, `-0.3%` instructions).
  - `blake3-servil-mt|solo|LentBatches|16`: `-10.9%` (`-10.8%` cycles, `-0.4%` instructions).

- **Zero-word-pruned 18-lane SME2/NEON/AVX-512/AVX2 counter-range (`32 B`/`16 B`)
  and early-exit `find_counter_range` APIs** (`#585`, `blake3-servil-core`
  `throughput::{hash_counter_range, hash_counter_range_trunc16, find_counter_range}`
  and `TreeHasher` methods): 28 generator-backed, Z3-proved (`187/187` cases in
  `prove_counter_{aarch64,x86}.py`) length-specialized kernels — 18-lane
  (16 SME2 + 2 integer) hybrid `w{4,9,13,16}`, 11-lane NEON 8+3 `w{4,9,16}`,
  16-lane AVX-512 `w{4,9,13,16}`, and 8-lane AVX2 `w{4,9,16}` — skip additions
  of zero trailing message words, use full-line 64-byte unmasked `st1w p0`
  stores on Apple/AArch64 SME2 (8×64 B `za1v` mirror + `ext #32` for 32 B and
  4×64 B `zip1`/`zip2` for 16 B, eliminating 16 partial-predicate ZA stores),
  and evaluate `(word0 & mask) == target` with zero output RAM writes and
  early exit in `find_counter_range`. Measured (`Mode::Keyed`,
  `n = 4096` steady state):
  - Apple M6 (`mac-m6-timing`, `20261128T072401Z-john-example-blincs585-v3`,
    post-250 ms DVFS warmup): 18-lane SME2 `hash_counter_range` =
    `8.42 / 8.89 / 9.24 / 9.50 ns/hash` (`16 / 36 / 52 / 64 B`, `-20%..-26.5%`
    over partial-ZA stores, `-13.6%..-20.4%` faster than NEON `10.58..10.99 ns`);
    `hash_counter_range_trunc16` = `8.39 / 8.86 / 9.20 / 9.46 ns/hash`
    (`119M/s` on 1 core); `find_counter_range` = `7.84 / 8.32 / 8.67 / 8.92 ns/hash`
    (`128M/s` on 1 core; 52 B FewSelect 16-bit grind `114.6 us`, `1.34x` faster
    than new `batch(1024)+scan` at `153.1 us` and `1.60x` faster than prior
    `183.2 us`).
  - AMD Threadripper PRO 7975WX AVX-512 (`x86-workhorse`): `find_counter_range`
    `6.02 ns/hash` (`166M/s` on 1 core) on 16 B, `1.10x` over `batch(1024)+scan`
    on 52 B 16-bit grind.
  - AmpereOne NEON (`arm-vm`): `-15.3%` on 16 B (`36.82 → 31.19 ns`), `1.05x` on
    `find_counter_range`.

- **Fused multi-step 32-byte hash-chain batch APIs across all four SIMD ISAs**
  (`#584`, `blake3-servil-core` `throughput::{hash_chains_32_trunc16, hash_chains_varlen_32_trunc16}`
  and `TreeHasher::{hash_chains_32_trunc16, hash_chains_varlen_32_trunc16}`):
  four generator-backed kernels with bounded Z3 proofs (`prove_chain_{aarch64,x86}.py`,
  24/24 cases including dirty upper-32-bit `u32` ABI arguments) — 18-lane
  (16 SME2 + 2 integer) hybrid (`c/blake3_chain_sme2_aarch64.S`), 11-lane NEON
  8+3 (`c/blake3_chain_neon_aarch64.S`), 16-lane AVX-512 and 8-lane AVX2
  (`c/blake3_chain_x86-64_unix.S`) — advance 16-byte chain state across steps
  inside one kernel call (in registers on AVX-512 and SME2 vector lanes, or L1
  stack slots on AVX2, NEON, and scalar lanes), prune zero message words
  `8..15`, and schedule variable-step chains via an LPT continuous
  lane-refilling queue (stack storage for <= 128 nonzero chains; call-local
  `Vec<usize>` above 128). Measured (`Mode::Keyed`, `steps = 59` fixed;
  `steps[i] = (i*23+7) % 60` varlen):
  - Apple M6 (`mac-m6-timing`, `20261128T053806Z-john-example-blincs584-v2` on
    probe `8313fa7c`, vs per-call allocating `Packed<32>` loop; shipped
    `SME2_VARLEN_MIN_WORK = 18 * 64` routes WOTS+C 21 / U-PORS 27 to the
    measured NEON path): fixed 59-step chains `18 / 126 / 1024 / 15840` =
    `20.9 → 6.9 us` (`3.02x`, `6.52 ns/comp`), `115.6 → 48.5 us` (`2.38x`),
    `564.7 → 401.9 us` (`1.41x`), `7.97 → 6.10 ms` (`1.31x`, `6.53 ns/comp`);
    varlen `21 / 27` chains (`597 / 762` comps) = `21.5 → 6.6 us` (`3.26x`
    NEON), `30.9 → 8.8 us` (`3.51x` NEON), `126` chains (`3,687` comps) =
    `82.5 → 36.3 us` (`2.27x` SME2).
  - AMD Threadripper PRO 7975WX AVX-512 (`x86-workhorse`): vs allocation-free
    per-step `Packed<32>` loop, fixed `18..15840` = `1.20x..1.27x` (`15840`:
    `5.10 ms`, `5.46 ns/comp`), varlen `21 / 27 / 126` = `1.70x / 1.84x / 1.38x`
    (and `1.28x..1.52x` fixed, `2.09x..2.45x` varlen vs the allocating probe
    baseline); `PAD_SIMD_MIN = 2` removes the 2/3-chain serial cliff (`6.37/8.57 → 4.49 us`).
  - AmpereOne NEON VM (`arm-vm`, best-effort, allocating probe baseline):
    fixed `15840×59` = `1.13x`, varlen `21 / 27 / 126` = `1.62x / 1.49x / 1.34x`.

- **AArch64 inline `<= 64`-byte single-block fast path for `TreeHasher::hash`**
  (`#586`, `#589`, `blake3-servil-core` `src/throughput.rs`, `src/lib.rs`): on
  AArch64, `TreeHasher::hash` checks `input.len() <= 64` inline, verifies
  `Platform::detect()`, and dispatches straight to `hash_one_block_root` (with
  lazy zero-padding only on short tails, keeping `> 64`-byte inputs out of line
  and avoiding `Sme2Turn::take` and 64-byte stack realignment; x86-64 already
  dispatches directly through `chunk_root` and is unchanged). Prototype probe
  on Apple M6 (`mac-m6-timing`, `on_this_core()`, `Mode::Keyed`, job
  `20261128T034802Z-john-example-blincs586`, comparing old `hash` against the
  unchecked prototype before adding the `Platform::detect()` check):
  - Fixed-size arrays (`&[u8; 32/36/48/64]`): `47.8/47.7/49.6/43.1 → 41.9/42.3/42.4/41.6 ns` (`-11.3%` to `-14.5%` for `32..48 B`, `-3.5%` for `64 B`).
  - Dynamic slices (`&[u8]`): `48.1/48.3/49.5/43.2 → 42.3/43.0/43.5/41.7 ns` (`-11.0%` to `-12.1%` for `32..48 B`, `-3.5%` for `64 B`).

- **AArch64 NEON padded/in-place tail for `8..=10`-message `Packed<{16,32,48}>` remainders**
  (`#583`, `#589`, `blake3-servil-core` `src/ffi_packed.rs`, `src/many.rs`):
  remainders of `8..=10` messages on AArch64 NEON finish in one 11-lane
  `blake3_servil_neon_p11_packed` call instead of expanding into a 1 KiB block
  buffer for `p8`/`p9`/`pn10` — running in place over the final 11 messages
  without tail scratch when a prior group already ran (`w = 19..=21` and
  post-SME2 remainders), and via an out-of-line size-matched `[[u8; N]; 11]`
  stack scratch (`176`/`352`/`528` B) for a lone `8..=10`-message batch; the
  1 KiB expansion fallback in `many::hash_packed` is also outlined into
  `hash_packed_expand` so direct-packed calls keep a small frame with no
  dynamic 64-byte realignment. Historical expansion-vs-padding probe on Apple M6
  (`mac-m6-timing`, `on_this_core()`, `Mode::Keyed`, jobs
  `20261128T002745Z-john-example-blincs583586-{base3,cand3}`):
  - `w = 8..=10`: `Packed<16>` `139.0..146.1 → 126.0..131.4 ns` (`-6.9%` to `-13.3%`),
    `Packed<32>` `141.4..149.7 → 128.3..130.0 ns` (`-9.3%` to `-13.2%`),
    `Packed<48>` `143.8..155.9 → 135.4..136.2 ns` (`-5.7%` to `-12.6%`).
  - `w = 19..=21`: `Packed<16>` `251.2..265.2 → 244.0..245.1 ns` (`-2.9%` to `-7.6%`),
    `Packed<32>` `258.0..275.5 → 253.4..257.0 ns` (`-1.4%` to `-6.7%`),
    `Packed<48>` `265.4..281.0 → 263.3..264.7 ns` (`-0.8%` to `-5.8%`).
  - `w = 7` and `w = 18` stay unpadded on `p7` (where padding regressed `+5.4%..+8.5%`).

## Memory and lifecycle

- **`Pipeline` frees per-pipeline storage on drop** (`#465`): dropping a
  `Pipeline` (and any surviving `Room`s) now frees its `PipeStorage`
  (64 KiB `Room` buffers, short-message groups, piece nodes, slots, and
  completion buffers) back to the allocator instead of retaining it on a
  room-count-matched process free list. Creating and dropping `Pipeline`s
  across 40 distinct `Limits.rooms` values (`1..=40`) no longer retains
  51.25+ MiB of room buffers, and `PipeStorage` is deallocated immediately
  on drop even while completed `Lent` guards survive (dropping a `Pipeline`
  with dispatched work still unfinished continues to abort, as documented).
  Only the worker-facing `PipeSlot` (power-of-two action ring, waker slot,
  and monotonic completion lines) is retained for reuse in per-tier free
  lists.
- **Slower (short-lived equal-limits `Pipeline` churn):** freeing
  per-pipeline storage on drop means creating and dropping a fresh
  `Pipeline` per short message with identical `Limits` now allocates and
  frees `PipeStorage` each time instead of reusing a cached arena. On
  Ryzen 7 9700X (`x86-9700x`, `Limits { messages: 4, rooms: 8 }`, 64 B
  room hash, 1 thread): creating and dropping a `Pipeline` per message
  takes `2,205–2,256 ns` vs `295–304 ns` previously (~7.4×), whereas
  reusing one `Pipeline` across requests stays unchanged at `165 ns` vs
  `164–167 ns` (and steady-state `bench-hashes --cells all` shows no
  regression on Ryzen 7 9700X or Apple M6). Keep a `Pipeline` alive
  across requests rather than creating and dropping one per short
  message.

## Quality, testing, and proofs

- **Style Audits Rounds 1–3, stricter static safety, and Causal Testing**
  (`#556`–`#592`): replaced `#[doc(hidden)]` worker bridges (`#460`), enabled
  `clippy::cast_possible_truncation = "deny"` with zero shipped suppressions
  (`#592`), enforced `// Sound:` and `// Debug-only:` rationales across all
  shipped crates (`tools/unsafe_reasons.py`, `tools/counts.py`), and retired
  per-landing `tools/mutants/` (`-5,225` lines) in favor of **Causal Testing**
  (`tools/causal_check.py` red→green split verification + cross-family AI
  Rule 2 semantic fault planting + handcrafted concurrency/proof/policy fault
  controls).
- **Pre-release verification:** full `long-proofs` passed `21/21` across all
  x86-64 and AArch64 kernels (including Lean 4 spec + Z3 proofs), four
  independent pre-release delta audits reported `0` Critical / `0` High
  findings in shipped library code (credible Medium/Low items fixed in
  `0d461f17`), and native `0.11.0 → 0.12.0` `--cells all` checks found zero
  confirmed regressions across AMD EPYC 9255 (with `ManyLongMessages|16`
  `-60.4%`, `shared-two-caches|ContinuousMessages|64 B` `-32.8%`,
  `ReceivingMessage|2 µs` `-9.9%`), AMD Ryzen 7 9700X, Intel Xeon Ice Lake,
  and AMD EPYC Zen 3 (and every landing passed Apple M6 `--cells all` with no
  regression; the full `0.11.0 → 0.12.0` Apple M6 check runs on the version
  commit per `tools/release-check.py`).

# blake3-servil 0.11.0+2c43b150bd18c89b6c08a133446c51a3fe6981bc, against blake3-servil 0.10.0

What changed since `0.10.0`, each item with its issue or commit. Every
figure names its machine.

## Breaking changes and migration

- **Removed optional `serde` feature** (`15194e18`, `#479`): `Hash` no
  longer implements `serde::Serialize` / `serde::Deserialize`. Callers
  that previously enabled `features = ["serde"]` can drop the feature
  and serialize `*hash.as_bytes()` (32-byte array) / reconstruct with
  `Hash::from_bytes` in a local adapter to keep the same wire format.
- **Removed `b3sum --sigilcode`** (`2c221200`, `#479`): `--sigilcode`
  was experimental and is no longer shipped in `b3sums`. Existing
  manifests written with `--sigilcode` will need to be re-generated in
  standard hex.
- **Parameterized `Pipeline` / `Event` batch type (`#509`):** `Pipeline<T, B = (), P = Batch<'static>>` and `Event<T, B = (), P = Batch<'static>>` add a third default type parameter `P` so `Pipeline::batch` accepts `Packed<16/32/48>`, `Vec<[u8; N]>`, and `Box<[[u8; N]]>` via `Pipeline::with_batches` / `Pipeline::with_owners_and_batches`. Existing `Pipeline::new` and `Pipeline::with_owners` callers keep `P = Batch<'static>` without change, but standalone `Event::Hashed` / `Event::Aborted` literals constructed outside a `Pipeline` context (e.g. `Event::Aborted { tag: 0, owner: None }`) now need a type annotation such as `Event<u32, ()>` so `P` is constrained.
- **Arm `PSTATE.DIT` for `Hash`/`Cv`/`LastCv` equality** (`6366776f`,
  `#479`): owned branchless integer assembly (`src/ct.rs`) replaces
  `constant_time_eq` and leaves Arm `PSTATE.DIT` as the calling thread
  has it (matching hashing, avoiding the 16–18× per-call `msr dit`
  penalty measured on Apple M6 and AmpereOne). Callers that want Arm's
  hardware DIT guarantee should enable `DIT` in their threads across
  both hashing and digest verification.

## Supply-chain hardening (`#479`, `#487`)

- **Zero third-party runtime or build dependencies in shipped library crates**
  (`blake3-servil-core`, `blake3-servil`, `blake3-servil-c`) on every
  supported platform (`6366776f`, `e36ef4d1`): owned `src/ct.rs` replaces
  `constant_time_eq`, AArch64 `sysctlbyname`/`getauxval` use direct
  `extern "C"` with native `#[link(name = "c")]` directives (`libc` is
  dev-only), and all assembly kernels compile via `core::arch::global_asm!`
  (dropping `cc` and external C-compiler requirements for library builds).
- **`b3sums` trimmed to `blake3-servil` + `libc`** (`2c221200`):
  replaced `memmap2`, `anyhow`, `tempfile`, `duct`, and `hex`, shrinking
  `b3sum/Cargo.lock` from 57 to 26 registry packages.
- **Release workspace trimmed & `cargo-vet` provenance isolated**
  (`15194e18`, `faa2c07b`): `tools/release/Cargo.lock` shrank from 112
  to 61 registry packages and exemptions from 86 to 41, with explicit
  custom `agent-safe-to-deploy` / `agent-safe-to-run` `cargo-vet`
  criteria separating AI-agent audits from human audits.

## Safety and assurance

- **Stateful-type & defense-in-depth rollout (`#499`, `2291a502`–`69dfdccc`):**
  private fields, checked constructors, and RAII guards across `Domain`,
  `Stage`, `CvStack`, `Block`, `Batch`, `TreeHasher`/`Cv`/`LastCv`,
  `Loan`, and `FileEnd`; crate `[lints]` tables denying narrowing `as`
  casts (`clippy::cast_possible_truncation = "deny"`, zero shipped
  suppressions) and `clippy::correctness`; `// Sound:` verified across
  all five shipped crates & build scripts (`tools/unsafe_reasons.py`);
  custom guard-page global allocators (`tests/guard_alloc.rs`,
  `threads/tests/guard_alloc.rs`); arithmetic lifecycle work counts; and
  non-rising `tools/counts.py` ratchet. Validated by 12 blinded
  before/after GPT Astra audits (**−82.7%** findings, `168 → 29`, `0`
  memory-safety findings, `0` Apple M6 regressions).
- **Startup publication & fail-stop (`#514`, `bd18c8c5`):** `self_test::ensure()`
  fast path now uses `Ordering::Acquire` to formally synchronize with
  `DETECTED` publication on weak-memory CPUs, and Unix `stop()` requires
  exact `pfd.revents == POLLOUT` (fixing broken-pipe `SIGPIPE` in C hosts
  and `b3sum`) with an `alarm(1)` guard on raw `write(2)`.
- **Enforced per-function stack budgets & 128 KiB cold `initialize()` safety
  (`#499`, `#509`, `04b9489d`, `89a64fba`):** `tools/stack_budget.py` parses
  ELF `.stack_sizes` in `tools/check-builds.sh` (≤ 128 KiB `core`/`b3sum`,
  ≤ 32 KiB `Hasher` non-update APIs, ≤ 16 KiB `threads`). Cold `self_test`
  frames stay out-of-line with an 8 KiB SME2 stack tier
  (`walk_on_stack_small`) and in-place `chunks_keyed` init, verified on
  128 KiB threads (`tests/initialize_stack.rs`).
- **Per-PR AArch64 Linux SME2 CI execution coverage (`#412`, `7af3b05b`):**
  restored Linux SME2 execution testing via a parallel `AArch64 Linux SME2
  (QEMU 512-bit SVL)` CI job using SHA-256 + BLAKE3 pinned Debian
  `qemu-user 11.1.2`, explicitly verifying `HWCAP2_SME2`, `rdsvl == 64`,
  the core & threads suites, and SME2 fail-stop on every landing.
- **Panic-safe `Pipeline` submission, compact `Rooms::refs`, & `#465`
  tooling hardening (`dec50d97`, `64dc6939`, `4e76366a`, `1b6f3178`,
  `05dc723e`, `4a98640b`, `55de8c84`, `93e3461f`, `ee9ab359`, `80e57abf`,
  `3b66d989`):** panic-safe `Pipeline` submission with fork stop in wait
  loops and `ROOM_CLOSING_BIT` / compact `Rooms::refs` (`#494`);
  independent `.b3` release checksums alongside `.sha256` (`#446`);
  least-privilege automatic GitHub release milestone closure (`05dc723e`);
  deterministic single-CGU `tools/size.py`; `tools/gen-ver.py` atomic
  `update-ref` rollback and `index.lock` guard; and `tools/mutants`
  sibling-shard cleanup and `rc=4` incremental-cache self-healing.
- **`b3sum` OS edge-case hardening, terminal flushing, & lazy NUMA
  (`#515`, `#469`, `#465`, `d8318dc3`, `493ef6f1`, `b49942b2`):** rejects
  `SOCK_SEQPACKET`/`SOCK_DGRAM` inputs across all paths, keeps `pipe2(O_DIRECT)`
  packet reads ≥ `sysconf(_SC_PAGESIZE)` across `fill()`,
  `read_stream_to_end()`, and checkfile `BufReader`, anchors
  `/dev`/`/proc` checks at root and excludes `/dev/ptmx`, isolates
  macOS `/dev/fd/<N>` regular-file offsets via `PreadReader`, shares
  one `ThreadBudget` across `--num-threads`, defers Linux NUMA node
  confinement until threads are actually needed, flushes completed output
  lines immediately on terminals while preserving 32 KiB buffering on pipes,
  and rejects contradictory `--raw --tag`.

## Performance and new APIs (`#336`, `#376`, `#389`, `#398`, `#404`, `#448`, `#501`, `#509`, `#511`, `#512`, `#523`, `#527`)

- **Direct-load SIMD `Packed<16/32/48>` kernels across all 4 ISAs
  (`#501`, `36402294`):** AVX-512 16-way, AVX2 8-way, Apple SME2 16-way,
  and AArch64 NEON `8+3` 11-way (`no_std`, 36/36 Z3 proofs), removing
  the 8 KiB stack expansion on full SIMD groups — up to `2.55×` faster
  `Packed<32>` on Apple M6 (`18.77 → 7.36 ns/h`), `-42.5%` (`1.74×`) on
  Apple M4 `MerkleTree 65536×32 B`, and `-21.1%` on Ryzen 9700X.
- **Single-template `hash_counter_range` across all 4 ISAs (`#511`,
  `846ca533`):** hashes a 4..=64-byte single-block template over a
  consecutive range of one 32-bit counter word in any `Mode` (plain,
  keyed, or derive-key) without caller-side per-message input buffers
  across AVX-512 and Apple SME2 (register-resident template) and AVX2
  and AArch64 NEON (stack template table); `no_std`, 45/45 Z3 proofs.
  Combined with `#509`'s borrowed `&[[u8; N]]`, measured `1.49×`
  end-to-end BLINCS `from_seed` speedup on Apple M6 (`-55%`
  instructions).
- **Zero-copy `Packed<N>` & `Pipeline` ergonomics (`#509`, `#512`,
  `#502`, `d13e5037`, `7b7a4509`, `905e5eba`, `1ecb67ff`, `444e6ef7`):**
  added `Packed<48>`, borrowed `&[[u8; 16/32/48]]` via `Prepared + ?Sized`,
  `Pipeline::message_with` for per-message `Mode`, `Pipeline::with_batches`
  / `with_owners_and_batches` accepting `Packed<16/32/48>`, `Vec<[u8; N]>`,
  and `Box<[[u8; N]]>`, compression-work-based batch admission, and
  measured Apple M4/M6 SME2 crossover guidance on `TreeHasher::on_this_core()`.
- **AArch64 SIMD & SME2 kernels (`#527`, `#523`, `#336`, `172da807`,
  `eb8d7a0e`, `c2fe4ef6`):** enabled `128..1024 B` borrowed-group SIMD
  on AArch64 (`-53.3%` / `2.14×` on Apple M6 `ContinuousMessages | 1 KiB`,
  `-35.7%` on `512 B`), zero-spill sequential scalars in NEON
  `k6`/`k8`/`k10`/`kn6`/`pn6`/`pn10`, per-lane-key SME2 keyed chunks,
  and NEON `output8` kernels.
- **x86-64 EVEX partial-chunk, `hash_each`, & `finalize_each` SIMD wave
  (`#376`, `#398`, `#404`, `#448`, `e60cfd27`, `8030cb39`, `704dcd1c`,
  `c1a91893`, `7ecc8803`, `6348b723`, `c891b2b8`, `5d250f20`):**
  zero-spill EVEX AVX-512F+VL partial-chunk kernels (`4`/`8`/`16` lanes,
  48 AVX-512 proof cases; 80 across all x86 partial kernels); SIMD partial last chunks and in-place Merkle reduction
  in `hash_each` (Apple M6 `Collection | Nix files -10.8%` and `git
  objects -10.2%` instructions); SIMD `output16`/`output8` final blocks
  in `hash_each` (up to `5.3×`) and staged/padded `finalize_each`
  (`5.03×–6.54×` Zen 5, `2.41×–2.97×` Ice Lake); out-of-line slow path
  for `hash_many_rounded` on powers of two (Zen 5 `4 KiB -7.4%`, `8 KiB
  -5.7%`); and 8 dead CV-transpose shuffles dropped from `output16`.
- **Adaptive per-ticket `Pipeline::batch` local-wake learning (`#389`,
  `5d3a9ac5`):** learns per-ticket when waking the pool helps (`EPYC
  9255 -58.9%`, `EPYC 7443 -59.2%`, zero Apple M6 regressions).
- **`b3sum` multi-file Linux `O_DIRECT` (`716c7cee`):** uses direct I/O
  for cold `>= 32 MiB` files in multi-file runs when at least 4 readers
  per file worker are available (skipping warm files via `mincore`).

## Slower

In full native `bench-hashes check --cells all` runs comparing `0.11.0`
against `0.10.0` (alongside 70+ faster cells up to `-83.5%` on x86-64
and `-68.7%` on Apple M6), three small `Pipeline` (`blake3-servil-mt`)
edge cells read slower on x86-64 (tracked for follow-up in `#556`):

- **AMD EPYC 9255 (Zen 5):** `solo | ContinuousBatches | 1024`: `+6.1%`
  (traded in `#389` / `5d3a9ac5` for `-58.2%` on `65536`, `-48.9%`
  `shared-one-cache | 65536`, `-42.8%` `shared-two-caches | 65536`, and
  `-27.2%` `shared-one-cache | 16384`).
- **2× Intel Xeon Gold 6330 (Ice Lake):** `solo | ContinuousMessages |
  4 KiB`: `+5.8%`.
- **2× AMD EPYC 7443 (Zen 3, AVX2):** `shared-two-caches |
  ContinuousMessages | 64 B`: `+15.4%` (wide run-to-run variance,
  `-16.7%..+54.8%`; `solo` and `shared-one-cache` are level, and
  `shared-one-cache | ContinuousBatches | 16384` is `-40.5%`).

---

# blake3-servil 0.10.0+b0b4c80c39ff28c2dbcc2234a6dc17b40911830d, against blake3-servil 0.9.1

What changed since 0.9.1 (0.9.0 with the one fix of GHSA-q4c5-2759-8c8x), each item with where it is described. Every
figure names its machine. bench-hashes' page for this release sets 0.8,
0.9 and 0.10 side by side on every machine of its fleet (BLAKE3 #402).

## New

- **The Pipeline** (`throughput::Pipeline`, #356): the streaming API,
  which 0.9 left out. Messages are written into rooms the Pipeline lends
  or are lent to it in place; results arrive as events, in order; the
  pool hashes them. Dropping a Pipeline or a loan while workers may
  still read its memory stops the process without unwinding; other
  broken preconditions panic on the calling thread.
- **The tree API** (`throughput::TreeHasher`, `Cv`, `LastCv`, `level_of`,
  `left_len`; #378, #421), for programs that build or check a BLAKE3 tree
  themselves (verified streaming, Bao, iroh): a subtree's chaining value,
  a layer of parents, the root. A tree that is not BLAKE3's has no way
  through it. A whole subtree is named by its level and index, so a size
  that is no power of two of chunks cannot be said, and `level_of(5 MiB)`
  in a `const` stops the build. The message's last subtree has its own
  type, `LastCv`, so a short subtree as a left child does not compile.
  Each value carries its place: joining two that are not siblings, or a
  root whose children do not hold the message's length, panics in every
  build. A `TreeHasher` is also a mode prepared once: `hash`, `hash_many`
  and `hash_each` hash whole messages in it, so a key-derivation context
  is hashed once for many messages. `Prepared::part` gives some of a
  batch's messages as a batch, for a pool of the program's own. `b3sum`
  and the library's own pool build their trees with these calls, so a
  mistake in either's cut or merge stops the process where it would have
  given a wrong hash.
- **`b3sum --outboard DIR`** writes each file's bao-tree outboard beside
  its hash, byte for byte bao-tree 0.17.0's
  (`BlockSize::from_chunk_log(4)`). A 1 GiB file from storage: 120 ms,
  where official BLAKE3 with rayon and bao-tree take 222 and 584 (Ryzen
  9700X).

## Safety and assurance

- `b3sum` reports failure on output errors and empty checkfiles.
- `b3sum` hashes the file it opened on every path, including if its
  pathname has been replaced. Hashing still requires stable contents.
- A file that `b3sum` reads is read to where its reads end, whatever
  its size said. (A mapped file is hashed to the size it had when
  opened.) The README says what a file changed during the run gives.
- A panic in `b3sum` stops the process at once, and a ring of reads
  cannot be dropped while the kernel still writes its buffers.
- Where io_uring is unavailable, a small file that grew during the run
  is no longer copied past its buffer.
- `b3sum` no longer closes a descriptor the caller passed
  (`b3sum /dev/fd/255 other`).
- `b3sum --no-mmap` maps no file (it was accepted and ignored). A file
  that another program shortens during the run then cannot stop it.
  `--check` refuses `--seek`.
- `--outboard` writes each outboard under a new name and renames it into
  place: a link at that name is replaced, not followed, and a reader
  never sees a partial outboard. `--keyed --outboard -` is an error.
- `throughput::finalize_each` panics on an index named twice or out of
  range in every build, leaving the hashers unmarked where the call is
  refused. On 0.9's scalar path a repeated index could receive the empty
  message's hash in release builds. `update_each` leaves no hasher's
  stage held if a call unwinds.
- `Batch::new` and `Batch::message_mut` check that their slot and block
  lengths fit in `usize`; `hash_many_multithreaded` checks that a
  borrowed batch's block buffer equals `slot * out.len()` above the
  split as well as below it.
- On Arm64, the Pipeline waiter and worker sleep paths place a barrier
  between storing a waiter's state and checking for work (#463, an
  unbounded stall seen on the Apple M6).
- On Linux, the CPU-affinity mask handles kernels configured for up to
  8,192 CPUs. A worker thread that the
  system refuses to start stops the process rather than leaving callers
  waiting; `blake3-servil`'s "Panics" section lists every condition on
  which the crate ends the process.
- `b3sum`: where repeated standard input is accepted, naming it more
  than once (`b3sum - -`, or by another name of the same pipe under
  `/dev` or `/proc`) reads it once, in order, in the 32-byte, extended
  and outboard paths; 0.9 could split large piped or redirected inputs
  across file threads and print two wrong hashes. Only `-` itself is standard
  input (`-/` was hashed as standard input). `b3sum --check` on a pipe
  that names that pipe fails the entry instead of waiting for ever, and
  a `--tag` line whose filename holds two spaces checks. The output's
  last byte at 2^64 - 2 is printed and requests past 2^64 - 1 (or over
  65,536 bytes with `--sigilcode`) are refused when options are read.
- On SME2, the kernel for parent nodes and one-block messages reads
  sixteen blocks through one pointer. Where the blocks lie in one buffer
  (a batch of one-block messages, a tree's parents, the parents over
  hashers fed together) the pointer is now that buffer's own; a table of
  separately borrowed blocks is copied into one buffer first. 0.9 took a
  table's blocks for one buffer when their addresses followed one
  another, which gives no pointer the right to read them all under
  Rust's rules for pointers. No fault was observed, and the bytes hashed
  were the same.
- `Pipeline::with_owners` and `owned` need an owner that borrows nothing
  (`B: 'static`): a `Vec<u8>`, not a `&[u8]`.
- `b3sum`'s Linux release binaries and the four crates are
  reproducible: anyone can rebuild one from the tag and compare its
  bytes ([how](https://github.com/servil-software-factory/b3sum/blob/main/README.md)). The crates are packed from a
  committed dependency lock. A release's tag names its source by hash
  and cannot be moved. Releases come with SHA-256 files; the `.b3`
  files and the C library's archive are no longer published (build the
  C library from source, `capi/README.md`).
- A failed `io_uring` submission/wait stops the process before pending
  reads' buffers can be released. A completed read error remains a
  file error.
- The build check runs Shuttle's finish, park and wake-up models on each
  candidate, and a model of the whole Pipeline against a stand-in pool:
  ten faults planted in the Pipeline one at a time each make it fail.
  Every `unsafe` block of the Pipeline and of `b3sum` states why it is
  sound, and a check refuses one that does not. The development branch
  requires explicit checks or waivers on the exact commit before it can
  move.
- Before each stable release, separate AI agents using different
  leading-edge models perform deep security audits. Reports and finding
  dispositions accompany the release evidence; this is not a claim of
  an independent human audit. [QUALITY.md](QUALITY.md) and the
  [quality manual](docs/quality-manual.md) describe the protections and
  their limits.

## What a program on 0.9 changes

- **The licence.** From this release BLAKE3-Servil is under any of MIT,
  Apache-2.0, TGPPL-1.0 or BOSL-1.0, at your choice, as smalloc is
  (#450). 0.9.1 and earlier stay under the terms they were published
  with: CC0-1.0, Apache-2.0, or Apache-2.0 with the LLVM exception. A
  program that relied on CC0 has MIT and Apache-2.0 to choose from.
- **`Hasher::finalize` and `finalize_xof` take `&self`** (0.9 took the
  hasher): a hasher can be finalized and fed further, as with official
  BLAKE3.
- **A `Hasher` is 26,624 bytes** (it was 18,432). C callers recompile:
  `B3_HASHER_SIZE` in `capi/b3.h` changed.
- **The `zeroize` feature is gone**, and with it `Zeroize` for `Hasher`,
  `OutputReader` and `Hash`. The crates wipe nothing they held from
  memory; each crate's "Memory" section says where a key and a
  message's bytes stay. A program that must wipe a hasher can use
  official BLAKE3, whose types implement `Zeroize`. ("Safer", below,
  says what went wrong with it.)
- **`b3sum` reads a large file past the page cache** when the cache does
  not hold it (Linux, 4 MiB and more). The file is not in the cache
  afterwards, so a second pass reads the drive again.
- **`b3sum < file`** gives the hash it always gave, sooner (below).
- **One memory node on Linux** (#452, #457): where the system shows
  several memory nodes and allows the binding, `initialize_multithreaded`
  keeps its workers on one node (the starting thread's node, or one with
  at least twice as many allowed CPUs), and `None` bounds the default
  thread count to that node's allowed CPUs. `b3sum` keeps its main thread and workers on
  one node too. Where the system hides the topology or refuses the
  binding, both run on the CPUs they have. A build for a 32-bit-pointer
  target stops with a message pointing to official BLAKE3.

## Faster

Each pair of figures is the commit before the change and the commit
with it (or 0.9.1 against 0.10 where noted), on the machine named.
bench-hashes' page (above) measures 0.9 against 0.10.0 as released.

- **`b3sum`, a file of 4 MiB or more from storage (Linux)**: direct
  reads, several at once, each thread hashing what it read. 1 GiB: 217 to
  100 ms on a Ryzen 9700X, 241 to 140 on 2x EPYC 7443, 203 to 127 on 2x
  Xeon 6330.
- **`b3sum < file`** is hashed as the file is, not as a stream. 1 GiB on
  a Ryzen 9700X: 37.7 to 25.0 ms from the page cache, 418 to 99 from
  storage (official b3sum 1.8.7: 121 and 452).
- **A Hasher fed in pieces**: its stack holds rows of chaining values
  and hashes parents a full layer at a time. One core, 16 KiB pieces:
  10.3 to 12.3 GB/s (Ryzen 9700X), 3.89 to 4.17 (2x EPYC 7443), 3.44 to
  3.72 (2x Xeon 6330).
- **A short message through a Hasher**: 64 bytes, new, update and
  finalize, 197 to 50 ns (Ryzen 9700X; official BLAKE3 53).
- **Multithreaded calls on machines of several last-level caches**
  (several sockets, or an EPYC, #389): each worker keeps to one cache's
  CPUs, and a thread learns whether its own cache's workers or all of
  them serve a kind and size of call sooner. 2x EPYC 7443, a 1 MiB
  message read into a buffer and hashed: 437 to 74 us.
- **One memory node on two-socket Linux** (#457, against 0.9.1): on an
  unbound 2x EPYC 7443 (96 CPUs across two memory nodes),
  `hash_multithreaded` after `initialize_multithreaded(None)` hashes a
  1 GiB buffer in 15.0 to 15.7 ms on one node's 48 threads, where 0.9.1
  took 41.7 to 43.0 ms across all 96 (256 MiB: 4.3 vs 9.4 to 9.7 ms;
  16 MiB: 0.17 to 0.18 vs 0.20 to 0.25 ms).
- **Arm servers** (cores with SHA-3 that are not Apple's; measured on an
  AmpereOne, #395): chunk plans of their own, and a quad kernel that
  takes its four Gs a step at a time. One core, 16 KiB: 0.85 to 0.63 ns
  a byte (official BLAKE3 0.69); 1 MiB: 0.87 to 0.62 (0.71). A chunk or
  less is unchanged there (1 KiB: 1.32, official 1.22).

## Slower

Each is accepted, with its issue.

- **Machines of several caches, a process's first large pool calls and
  64 MiB lent calls** (#401): the pool learns a reach by trying both, so
  a process's first ten pool calls of a size are five on every thread
  and five on the caller's cache's threads, and each later round ends
  with trials on the reach that lost. Against 0.9.1 on EPYC 9255, EPYC
  9275F and 2x EPYC 7443, a benchmark of 24 calls of 32 to 128 MiB reads
  4 to 13% slower and `LentMessages` at 64 MiB reads 10 to 19% slower on
  9255 and 2x 7443; a long-lived caller pays about 1 to 2%.
- **Xeon Gold 6330, a turn of many open messages fed 1 KiB each**
  (#404): 2 to 5% slower than 0.9.0, the price there of the Hasher's
  rows.
- **2x EPYC 7443, a thousand 16 KiB files from storage in one `b3sum`
  run** (#403): level to 5% slower than 0.9.0 (10.4 to 10.9 ms), with a
  third less CPU.
- **A `Hasher` finalized again and again mid-message**: clone and
  finalize after 300,000 bytes, 2.42 to 2.86 us (Ryzen 9700X).
- **Against 0.8's stream, 64-byte messages on 2x EPYC 7443 with two
  caches busy** (#389): the Pipeline reads them 37% slower.
- **One-memory-node rule when a caller asks for more threads than one
  node holds, or starts under a lopsided CPU mask** (#457): an explicit
  `Some(96)` on the 2x EPYC 7443 binds all 95 workers onto one 48-CPU
  node while leaving the calling thread unbound (1 GiB: 19 to 22 ms vs
  15 ms at `None`; 16 MiB: 0.28 to 0.29 ms vs 0.21 to 0.22 ms in 0.9.1).
  And a buffer already resident in caches across the machine can hash
  faster across all workers than within one subset (`lanes.rs`, #389:
  16 MiB untouched between calls took 0.18 ms across all workers vs
  0.62 ms on the caller's last-level cache). With 1 allowed CPU on the
  starting node and 1 on another, the default pool has 1 thread where
  0.9 had 2 (another node is chosen only when it holds at least twice
  the starting node's allowed CPUs).
- **A Pipeline's caller whose SMT sibling runs a worker** (#237): the
  caller's copy into rooms slows, and whether a worker lands there is
  decided when the process starts. EPYC 9255, 1 MiB messages, 8 in
  flight: a process runs at about 42,500 or about 36,800 messages a
  second, 14% apart. The cost is the Pipeline's alone; no call 0.9.0 has
  is known to pay it.

## Safer

- **A wiped `Hasher` cannot change another hasher's hash**
  (GHSA-v237-j9h9-8pf7). In 0.9, `zeroize()` left a `Hasher` with zero
  key words and no mode, which the grouped calls took for a plain
  hasher, and `update_each` hashed a group of plain hashers under the
  key words of its first: where a wiped hasher was the first in a call
  to fill 16 KiB, it gave the plain hashers beside it wrong hashes, and
  nothing reported it.
  0.10 has no `zeroize` feature, and a plain group hashes under
  BLAKE3's constant itself, never under a member's copy of it.
- **On Linux 5.9 and 5.10, `b3sum` cannot end a file early on a
  cache-only read** (GHSA-cgj8-835c-97r2). Given several files, `b3sum`
  0.8.0 to 0.9.1 read each small one with `preadv2(RWF_NOWAIT)` and took
  a 0 return for the end of the file; on Linux 5.9 and 5.10 a kernel bug
  (`preadv2(2)`, BUGS) can return 0 before the end on a partly cached
  file, and `b3sum` printed the hash of the prefix with exit status 0
  (reproduced on Debian 11, kernel 5.10.262: 8 of 17 files after
  `head -c 10`). In 0.10 only a read that may wait can end a file.
- **The Pipeline frees nothing a worker can reach** (#399). Before any
  release held it, a worker could read a Pipeline's memory after the
  Pipeline was dropped: about once in 1,200 runs on a 4-CPU machine,
  seen as one crashed test in CI and not by a check built to find it.
  The shared state now lives as long as the process and serves the next
  Pipeline of its size.

## Checked more

- `next` moves only by `tools/land.py`, to a commit whose every gate is
  a green status on that exact commit: CI's tests workflow, the build
  check and x86-64 mutation check, native tests and mutation checks on
  AArch64 Linux and on macOS Arm64, the `cells` benchmark gate (on the
  timing Mac), and the long proofs where a kernel or its proof changed.
  Branch protection refuses direct pushes.
- The builds' gate runs the three Shuttle models of the pool's waits and
  the Pipeline model with its ten planted-fault controls, checks the
  documented trait implementations against rustdoc JSON, and runs the
  eleven `b3sum` planted-fault controls.
- The long proofs run on a machine with the memory the x86-64 proofs
  need, with the instruction models checked on an Arm CPU; they record
  the solver's version. The one-chunk kernel's table form is proved too.

# blake3-servil 0.9.1+b01b322ad8c411133e9abc49605e65e1a9684924, against blake3-servil 0.8.0

What changed since 0.8.0, each item with where it is described. The
figures come from checks of this code against 0.8.0, on the machines
each names.

## Two crates, and no streaming API in this release

- **`blake3-servil-core`** is BLAKE3-Servil on one thread: every call
  hashes on the thread that makes it, and the crate starts no thread. Its
  assembly kernels are each proved against the BLAKE3 specification.
  Without its `std` feature it needs no allocator.
- **`blake3-servil`** is that crate, whole, with a pool of threads and a
  multithreaded form of each call: `hash_multithreaded`,
  `hash_many_multithreaded`, `hash_each_multithreaded`,
  `update_multithreaded`, `update_each_multithreaded`.
- **0.9 has no streaming API.** 0.8's stream (`performance::stream`) is
  gone, and one streaming API, the Pipeline, is being built to replace it
  after 0.9 (#356). A program that feeds 0.8's stream waits for the
  Pipeline's release and stays on 0.8 until then, knowing the stream's
  two faults there (below, "Safer"). Where a program can do without a
  stream, 0.9's calls take whole inputs: `hash_multithreaded` (one
  message), `hash_many_multithreaded` (a batch), `hash_each_multithreaded`
  (messages of different lengths), `update_multithreaded` (one message
  fed in pieces). Used in a stream's place they are slower ("Slower",
  below).

## What a program on 0.8 changes

- **`performance` is `throughput`**: the module's name; its calls keep
  theirs.
- **The `Hasher` is `convenience::Hasher`** (it was `performance::Hasher`):
  - `Hasher::new(mode)` is `Hasher::new(mode, length_hint)`, the hint an
    `Option<u64>`; `None` is always right;
  - `finalize` and `finalize_xof` take the hasher (`self`, where they
    took `&self`);
  - `count` and `reset` are gone;
  - the method `hasher.update_multithreaded(input)` is the call
    `throughput::update_multithreaded(&mut hasher, input)`.
- **`finalize_each` takes `&mut [Hasher]`** (it took `&[Hasher]`): each
  hasher it finishes starts again.
- **The stream is gone**: `performance::stream`, `Stream` and its seven
  methods.

Unchanged for a caller, though the signature reads differently:
`hash_many` and `hash_many_multithreaded` take any `Prepared` input, and
`&Batch` is one. New: `Packed<16>` and `Packed<32>` (the other `Prepared`
input) and the constant `BUILD_VERSION`. `Hash`, `Mode`, `Block`,
`OutputReader`, the three `convenience` calls, `context_key` and the
other `throughput` calls read the same in both. A program that depends
on `blake3-servil` keeps the crate's name: it re-exports everything the
core documents and adds the multithreaded calls and
`initialize_multithreaded`.

## The API: one call family for a hash now and then, one for call after call

- **`convenience`** is for a hash amid other work: `hash`, `hash_with`,
  `hash_xof`, and now the incremental `Hasher`. Its paths are tuned for
  code that has left the caches (on AArch64, its kernels' code is
  prefetched). The length hint is a scheduling hint and never part of the
  hash.
- **`throughput`** (the `performance` module of 0.8, renamed) is for call
  after call: `hash`, `hash_many`, `hash_each` and their multithreaded
  forms over prepared inputs (`Block`, `Batch`, `Packed`), and grouped
  incremental updates (`update_each`, `finalize_each`). A program chooses
  the pattern by the call it makes; no clock guesses it.
- **The C API is the convenience API**: `b3_hash`, `b3_hasher_*` (with
  the length hint) and the modes.
- **A build names its code** (#328): `BUILD_VERSION`, `b3_version()` and
  `b3sum --version`. A release reads its version; the code after one reads
  `X.Y.Z+dev` with its commit, and a dirty tree adds its Git tree id.

## Slower

**Without a stream: messages hashed one after another on many threads.**
This is what a program would see if it used 0.9's calls where it used
0.8's stream; a program that needs a stream waits for the Pipeline.
0.8's stream hashed on the workers while the program read the next
message, gathered short messages into lanes and spread them over the
cores. A call a message does none of that. Against 0.8's stream, on four
x86-64 machines (a Ryzen 9700X, an EPYC 9275F, an EPYC 9255, two Xeon
Gold 6330), messages one after another through `hash_multithreaded` take
from 1.2 to 25 times the time: the most for messages of 512 B and 1 KiB
on the 16-thread Ryzen, 2 to 3 times for messages of 16 KiB and more
there. Gathering short messages into batches for
`hash_many_multithreaded` recovers most of it: batches one after another
take 1.2 to 2.9 times the stream's time. No other call is slower on
those machines: none of the single-threaded calls, none of the
multithreaded calls made for whole inputs. (Four pairs of runs a cell.)

**On purpose, on AArch64: a `throughput` call made now and then.** 0.8
guessed with a clock whether a call came after a pause, and prefetched
its kernels' code when it did. 0.9 has no such clock (#253): the call
decides. So on AArch64 a `throughput` call made amid other work, where
0.8's clock would have prefetched, is slower than 0.8:

- `hash_multithreaded` of one message of 1.5 to 16 KiB;
- `hash_many` over a batch of 2 to 8 short messages, on one thread or many.

The remedy for one message is the call made for that pattern,
`convenience::hash`, which prefetches on every call of 1 to 64 KiB. A
small batch amid other work has no such call yet. Call after call, both
are as fast as before or faster. On an Apple M6, made amid other work,
the batch takes 37 to 180% more time than 0.8's and the message 28 to
115% more (#364).

**Cause not yet known, on AMD Zen 5: `convenience::hash` of 4 KiB made
after other work** takes 5 to 6% more time than 0.8 on a Ryzen 9700X, an
EPYC 9275F and an EPYC 9255 (#376). The same call on the lengths beside
it is faster than 0.8 there (3 KiB by 28 to 30%).

## Faster

- **On x86-64, whole chunks and parents round up to the lanes** (#248,
  #345): 3 inputs run on 4 lanes, 5 to 7 on 8, 9 to 15 on 16 and 17 to 31
  on 32 where those kernels run, each in one pass where the kernels took
  two or three; the spare lanes hash a copy whose result is dropped. One
  message of 3 KiB to 7935 B takes 24 to 45% less time on a Ryzen 9700X.
- **On x86-64, packed leaves and a batch's messages of 1 to 63 bytes
  run eight at a time on AVX2 and sixteen on AVX-512** (#297), on the
  kernels `finalize_each` uses: a single-threaded Merkle tree over 16- or
  32-byte leaves takes 74 to 78% less time on a Ryzen 9700X and an EPYC
  9275F (sixteen lanes), and 45 to 57% less on two EPYC 7443 (eight). One
  cell pays, on that last machine alone: its multithreaded tree of
  1,048,576 leaves of 32 B, on 96 threads, takes 6% more (#372).
- **`Packed<16>` and `Packed<32>`**: a batch of 16- or 32-byte messages
  (Merkle leaves, digests) hashed without the program writing each into a
  block of its own first (#289).
- **`finalize_each` finishes sixteen hashers at once on AVX-512**, each
  with its own chaining value and flags, on a proved kernel; its indices
  are distinct, a contract a debug build checks (#295).
- **On AArch64, many short messages fed in small pieces finish side by
  side** (#298): 1,024 open messages of 1 KiB arriving in 256-byte pieces
  take 68 to 71% less time a cycle on an M4 Max. Plain messages alone: a
  keyed hasher's key is secret, so it finishes by itself as before.
- **A Hasher's in-place checkpoint copies only the bytes it has staged**
  (`clone_from`), not its whole 16 KiB stage (#283).

## Steadier

- **After preparation, the pool's calls allocate nothing** (#325): a
  whole message, a batch, a collection of chunk-sized items, and repeated
  update-and-finish cycles of 4 MiB messages in every mode, on the calling
  thread and the workers, the first cycle included.
  `initialize_multithreaded` prepares the calling thread's scratch (48 KiB,
  for inputs to 64 MiB).
- **A repeated collection allocates nothing** (#325): `hash_each` keeps
  its messages' places and chunk values on the calling thread between
  calls, where each call took them and freed them.

## Safer

Where an entry says 0.8 has the fault, the remedy for a program on 0.8 is
this release: no 0.8.x follows.

- **0.8's stream has two faults, and 0.9 has no stream.** In 0.8 a worker
  claimed a task in the stream's ring and then copied it, and a worker
  delayed between the two could copy a later task written into the same
  slot (#302). And `performance::Stream::open` is public, safe and hidden
  from the docs: a safe program could open a stream, hand it borrowed
  input, forget it (`mem::forget`) and free the input while the workers
  still read it (#308). The remedy for a program on 0.8's stream is the
  Pipeline's release, which follows this one; 0.9's one-shot calls are a
  remedy today only where the program can do without a stream.
- **The C header says what a finished hasher takes** (#311): after
  `b3_hasher_finalize`, only `b3_hasher_new`. A finished hasher is not
  reset, and an update on it silently continued the old message. Official
  BLAKE3's hasher may be finalized again and updated further; code ported
  from it calls `b3_hasher_new` between messages.
- **`Hash`'s hex is computed, with the same time and memory accesses
  for every hash** (#370). A hash can be a secret (a keyed hash's tag, a
  derived key). 0.8's `to_hex` looked each character up in a table
  indexed by the hash, and its `from_hex` stopped at the first bad
  character. Both now work by arithmetic over all 64 characters. Checked
  on the compiled code: `to_hex` has one path and no leak on x86-64 and
  AArch64; `from_hex`'s accepted path is clean after its first branch on
  AArch64, and on x86-64 the tool's exploration is incomplete, so that
  half rests on a reading of the compiled code.
- **`Batch::new` stops on a count whose blocks overflow** (#320). In 0.8,
  in a release build, a count of 128-byte messages past half of
  `usize::MAX` wrapped to zero blocks and returned an empty batch.
- **`update_each` groups held hashers by public facts alone**, the mode
  and the lengths, never by a key (#312). 0.8 grouped them by key.

## Checked more

- **Mutation testing on a budget**: a change's check covers its own lines
  in about a minute; the whole run, every mutant, gates each release.
- **Every speed-only mutant earns a test that counts its work**, with no
  clock, or its code goes; the pool's clock-bound knobs read a test clock.
- **The tests split in two**: the code's, on fixed inputs and the test
  clock, under two seconds; the machine's (clocks, counters, sleeps) by
  their own profile.

# blake3-servil 0.8.0+b3c5efc7c975d903762dea809066f7c0a0603861, against official BLAKE3 1.8.7

The same digests. Faster than official BLAKE3 1.8.7 on 64-bit Arm and
x86-64. Every kernel is assembly, and every one is proved correct
within its stated contract. Everything else is tested, and the tests
are tested ([QUALITY.md](QUALITY.md)).

## Faster

Each figure is blake3-servil's speed over official BLAKE3 1.8.7's, both
measured in the same run by [bench-hashes](https://github.com/johnservil/bench-hashes)
0.18.1 at this release's commit (one run per machine, October 27).
On the every-core rows each uses its multithreaded function:

| | Intel i7-12700K | AMD EPYC 9255 | Apple M4 Max | Linux VM on the M4 Max |
|---|---|---|---|---|
| One message of 64 B | 0.8× | 1.1× | 1.5× | 1.1× |
| One message of 1 KiB | 1.1× | 1.1× | 1.2× | 1.2× |
| One message of 1 MiB, one thread | 1.0× | 1.2× | 2.5× | 2.5× |
| One message of 128 MiB, every core | 1.1× | 1.0× | 1.3× | 1.3× |
| A stream of 64 KiB messages, every core | 8.0× | 7.2× | 33× | 156× |
| A batch of 1024 messages, 64 B each | 1.1× | 1.1× | 1.9× | 1.8× |
| b3sum over 1000 files of mixed sizes | 3.4× | 5.8× | 4.6× | 26× |

On the M4 Max and in the VM, official's multithreaded call on each 64 KiB
message takes longer than its one-thread call (1.08 and 7.13 ns per byte,
against 0.42 and 0.43), so the stream row's figures there are large.

On 64-bit Arm, new kernels make every size faster: SME2 on the M4 and
later, and kernels that run the integer and NEON units side by side.
On x86-64 with SSE4.1 or AVX2, a single message hashes with official's
own assembly (each proved below), so it runs at official's speed (one
message of 64 B varies from run to run: 0.8× to 1.9× on the i7). On Linux on AMD Zen 5 and later,
new kernels hash 32 whole chunks or 16 parent nodes at once with AVX-512
(proved too): on the EPYC 9255, one thread hashing 32 KiB or more takes
about 20% less time than with upstream's 16-input AVX-512 kernel. Other
AVX-512 CPUs keep the 16-input kernel, which measured faster there (Zen 4:
the wide kernels 4-5% slower from memory; Intel Ice Lake: 3-4.5% slower
throughout). The other gains on x86-64 come
from many messages at once: a stream that hashes on other cores while
the program reads the next input, batches of short messages, and b3sum
over many files.

## Checked more

Beyond official's tests (published test vectors and a reference
implementation), this crate adds:

- **Formal proofs of every assembly kernel**, official's own x86-64
  assembly among them, at every shape this crate calls it: symbolic
  execution against a specification of BLAKE3, with memory accesses,
  the calling convention and secret-dependent branches checked too.
- **Mutation testing**: one small mistake planted at a time, more than
  2,000 in all, and a test must fail for each; every one that survives
  is listed with its reason.
- **A model checker (Shuttle)** for the thread pool's waits, under
  thousands of thread schedules.
- **Guard pages**: tests put an inaccessible page beside every input,
  output, key and context of every public call, in Rust and in C, so
  a call that touches one byte past the caller's memory crashes the
  test.
- **A startup self-test** of the build and the CPU before the first
  hash.

These found eight bugs before release, among them the AVX2 and AVX-512
batch kernels reading past an input's end at shapes this crate's batch
calls use (fixed here; see below). [QUALITY.md](QUALITY.md) says what
each check covers and what remains unproved.

## Before you switch

1. Targets: 64-bit Arm on Linux and macOS, x86-64 on Linux. Latest
   stable Rust and a C compiler, GCC 12 or Clang. Official BLAKE3 keeps
   Windows, 32-bit CPUs, big-endian CPUs, WebAssembly and older compilers;
   a build for any other target stops and names it.
2. Call `blake3_servil::initialize()` once before any other call. A
   program that makes multithreaded calls or uses a stream calls
   `initialize_multithreaded(None)` instead. A call before it panics.
3. Two kinds of call, in two modules. `convenience`: one call per hash,
   every feature, any slice, the result returned: `hash(input)` is now
   `convenience::hash(input)`, `keyed_hash(key, input)` is
   `convenience::hash_with(Mode::Keyed(key), input)`, `derive_key(context,
   material)` is `convenience::hash_with(Mode::DeriveKey(context),
   material)`, and `convenience::hash_xof(mode, input)` gives extended
   output. `performance`, for power users, has every way to hash fast.
   There the program takes on more of the work: inputs as `Block`s (64
   bytes on a 64-byte boundary: a message is blocks and a length, a
   batch messages of one length), digests into its places, and a `Mode`
   in every call. The `Hasher` is there too: `Hasher::new(mode)` replaces
   `Hasher::new()`, `Hasher::new_keyed` and `Hasher::new_derive_key`, the
   plain hash is `Mode::Plain`, and `Hasher` has no `Default`.
4. Threads are the crate's own. `Hasher::update_rayon` is now
   `update_multithreaded`. `performance::hash_multithreaded(mode, input)`
   hashes one message over the threads. There is no `rayon` feature.
5. Removed: `Hasher::update_mmap` and the `mmap` feature (map the file
   yourself, or use `update_reader`), the `traits-preview` feature, the
   `guts`, `hazmat`, and `platform` modules, and the `no_avx2`,
   `no_avx512`, `no_neon`, and `no_sme2` features, and `pure`: this crate
   runs its assembly or not at all. For portable Rust, or an x86-64 CPU
   without SSE4.1 (which stops at `initialize`), use official BLAKE3.
6. b3sum installs from the package `b3sums` (`cargo install b3sums`);
   crates.io's `b3sum` is official BLAKE3's. The program is still `b3sum`.
   `--num-threads N` means at most N threads in all, and 1 means one
   thread. `--no-mmap` does nothing. Every file is read to its end. A
   broken pipe ends b3sum quietly.

## New

- `performance::hash_many` and `hash_many_multithreaded`: a `Batch` of
  messages of one length, each in `Block`s (64 bytes on a 64-byte
  boundary). A `Batch` lets the program write only its messages' bytes,
  so the bytes past each message, which the batch kernels read in place,
  stay zero; a Merkle layer writes its digests straight into the next
  layer's `Batch`.
- `performance::hash_each` and `hash_each_multithreaded`: a collection of
  any lengths.
- `performance::update_each` and `finalize_each`: many messages in
  progress at once, each with its own `Hasher`.
- `performance::stream()`: inputs one after another, hashed behind the
  caller.
- A C API in `capi/b3.h`. The library is `libb3_servil`. C11 and C++11.
- `Mode::DeriveKeyWith` with `performance::context_key`: one context
  hashed once for many derivations.

## Different

- A startup self-test checks the build and the CPU. A wrong digest stops
  the process, uncatchably: with `std` it names the code path and aborts;
  without it, the CPU's trap instruction.
- A panic on one of the crate's threads, or in a caller during a
  multithreaded call, ends the process.
- The threads are the process's: in a child forked after they started,
  every multithreaded call and stream panics, saying so. A program that
  forks calls `initialize_multithreaded` in the process that hashes,
  after any fork; single-threaded calls work anywhere.
- A `Hasher` is about 18 KiB. It gathers short updates and hashes them
  side by side, so a message arriving in small pieces hashes as fast as
  one in a buffer.
- The AVX2 and AVX-512 batch kernels read nothing past an input's end.
- The crate leaves Arm's data-independent timing (DIT) as the calling
  thread has it. A program that wants Arm's promise turns DIT on in its
  own threads before it hashes (the quality manual, "Timing and secrets":
  [docs/quality-manual.md](docs/quality-manual.md)).
- Building the Arm kernels needs an assembler that knows armv8.2-a+sha3,
  GNU as 2.30 or LLVM 7; building the x86-64 kernels needs a C compiler
  that takes the AVX-512 flags, GCC 12 or Clang. Without one, the build
  stops and says so; official BLAKE3 builds without assembly. The SME2 kernels need Clang 17
  or GCC 14 with binutils 2.41; without those the build warns and leaves
  them out.
