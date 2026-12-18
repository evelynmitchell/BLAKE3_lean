# BLAKE3-Servil in SUPERCOP / eBASH

A zero-Rust, pure C99 + GNU assembly SUPERCOP bundle generated deterministically by
`tools/supercop_export.py` from BLAKE3-Servil's Z3-proved assembly kernels (`c/*.S`),
leaving all existing upstream `crypto_hash/blake3/*` implementations untouched.

## Structure (`crypto_core` + `crypto_hash`)

SUPERCOP selects one `crypto_hash/blake3` implementation per host at `TUNE_BYTES = 1536`
(two chunks: 1024 + 512 bytes), where wide and narrow ISAs can otherwise tie unless
the large-message loop is split out into `crypto_core` (the same pattern used by
`crypto_hash/sha3256/oncore64bits` -> `crypto_core/keccakf160064bits`).

The bundle therefore exports:

- **`crypto_core/blake3subtree8`** (`8 KiB` -> `64 B` left||right child CVs, 32 B key, 8 B counter):
  independent 8-chunk selection (e.g., AVX2 over SSE4.1, NEON+SHA3 over plain NEON).
- **`crypto_core/blake3subtree16`** (`16 KiB` -> `64 B` left||right child CVs):
  independent 16-chunk selection (16-way AVX-512, 16-way Apple SME2).
- **`crypto_core/blake3subtree32`** (`32 KiB` -> `64 B` left||right child CVs):
  independent 32-chunk selection (32-way AVX-512 `k32` + 16-way `p16`, 2×16-way SME2).
- **`crypto_hash/blake3/servil_*`** (`servil_avx512`, `servil_avx2`, `servil_sse41`,
  `servil_neon_sha3`, `servil_neon_sha3_wide`, `servil_neon`, `servil_riscv64`, `servil_ref`):
  full BLAKE3-256 calling the selected `crypto_core_blake3subtree{8,16,32}` primitives for
  large subtrees, plus zero-stack `chunk_root`, paired two-chunk (`1089..2047 B`, including
  `TUNE_BYTES = 1536`), and partial-chunk SIMD kernels (`blake3_partial_x86-64_unix.S`,
  AArch64 `k2`/`kn2`+`c1u` and `q2..q7`) for short and non-power-of-two inputs,
  matching `blake3_servil_core::throughput::TreeHasher::hash`.

### Security and binary hygiene

Every exported implementation has:
- Zero Rust and zero Cargo.
- Zero runtime CPU dispatchers and zero IFUNC symbols.
- Zero `.init_array` / `.ctors` / `__mod_init_func` constructors.
- Zero runtime syscalls (verified under Linux `SECCOMP_MODE_STRICT`).
- Full `CRYPTO_NAMESPACE` / `_CRYPTO_NAMESPACE` symbol scoping via `namespace.h`
  (zero compiler warnings and zero SUPERCOP `namespace` warnings).
- Pure `crypto_core/` + `crypto_hash/` tarball root with no extra top-level files.
- License: MIT, Apache-2.0, TGPPL-1.0, or BOSL-1.0, at the user's choice.

## Building and verifying

1. Regenerate the deterministic tarball pinned to a release commit whose `c/*.S` matches `HEAD`:
   ```sh
   sh supercop/make-tarball.sh FULL_RELEASE_COMMIT
   ```
2. Run local binary-hygiene + `SECCOMP_MODE_STRICT` + KAT checks (`gcc` and `clang`):
   ```sh
   python3 tools/supercop_export.py --verify
   python3 -W default -m unittest -v tools/test_supercop_export.py
   ```
3. Run end-to-end verification inside a fresh SUPERCOP tree (`do-part init`,
   `crypto_core blake3subtree{8,16,32}`, and `crypto_hash blake3`):
   ```sh
   sh supercop/check.sh 20261018
   ```

## SUPERCOP `20261018` measurements (BLAKE3-Servil `b0c41a0a`)

Tarball: `supercop/blake3-servil-supercop-b0c41a0.tar.gz`
- SHA-256: `5e2b010b1cf97f1b5adbe91e231e40d7a19d872df5e82a07b092359953e23cc2`
- BLAKE3: `5df1b5067b38488001b1cc2f0659292d374592dd0a194e8356c6df6918057003`

All builds matched `checksumsmall`/`checksumbig` (`ok`, 1 distinct value per primitive) with
zero `servil_*` compiler warnings and zero `servil_*` namespace warnings. Quiet native
`measure.c` median cycles per call (lower is faster; upstream `crypto_hash/blake3` winner
vs. `servil_*` winner selected by SUPERCOP; x86-64 kernels are byte-identical to `5cc7add0`,
AArch64 re-measured at `b0c41a0a` with unrolled `c1u` + NEON zero-pad):

| Machine | Upstream winner | Selected `servil_*` | 64 B | 1536 B (`TUNE_BYTES`) | 8128 B | 16192 B | 32320 B | 64576 B |
|---|---|---|---:|---:|---:|---:|---:|---:|
| AMD EPYC 9255 (Zen 5, quiet native) | `avx512` | `servil_avx512` | 248 → **250** (0.99×) | 8412 → **6001** (1.40×) | 22336 → **7264** (3.07×) | 28069 → **8204** (3.42×) | 33318 → **16236** (2.05×) | 43712 → **27224** (1.61×) |
| Intel Xeon Gold 6330 (Ice Lake, quiet native) | `avx512` | `servil_avx512` | 417 → **400** (1.04×) | 4685 → **3503** (1.34×) | 12143 → **6498** (1.87×) | 17221 → **10613** (1.62×) | 24209 → **18983** (1.28×) | 38268 → **35749** (1.07×) |
| AMD EPYC 7443 (Zen 3 AVX2-only, quiet native) | `avx2` | `servil_avx2` | 217 → **219** (0.99×) | 5727 → **4140** (1.38×) | 15682 → **7090** (2.21×) | 21405 → **13997** (1.53×) | 32536 → **26989** (1.21×) | 54769 → **52019** (1.05×) |
| AmpereOne (`arm-vm`, best-effort VM) | `neon` | `servil_neon_sha3` | 200 → **225*** (1.02× unquantized) | 4668 → **4050** (1.15×) | 18900 → **15200** (1.24×) | 31962 → **27487** (1.16×) | 57987 → **51862** (1.12×) | 109975 → **97912** (1.12×) |

*\*Note on AmpereOne 64 B timer quantization: `arm-vm` `cntvct_el0` ticks in 20 ns (~50-cycle) quanta; unquantized `CLOCK_MONOTONIC` loops on the same host measure `servil_neon_sha3` at 81.0 ns vs. upstream `neon` 82.6 ns (**1.02×**) at 64 B, 82.5 vs. 82.5 ns (**1.00×**) at 0 B, and 1203.9 vs. 1207.2 ns (**1.00×**) at 1024 B.*

*(Apple M6 512-bit SME2 verified via `tools/supercop_export.py --verify --cc clang`: 18/18
targets including `crypto_core/blake3subtree{16,32}/servil_sme2` and cross-ISA
`crypto_hash/blake3/servil_neon_sha3_wide` -> `servil_sme2` link pass all KATs and
overlap checks; on non-SME2 AArch64 `servil_sme2` cleanly SIGILLs so SUPERCOP skips it.)*

## Submissions on record

- December 7, 2026: `blake3-servil-core` 0.16.0 (`rust_servil`, commit `dc8ba55f73cfd455bde8df8bc52a370598590a44`, SHA-256 `4819ed7a1e3bed92523549e97a34d6c96299c47dbaf7460284f2ee2e58bdf9ba`).
