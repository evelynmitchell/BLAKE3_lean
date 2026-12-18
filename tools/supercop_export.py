#!/usr/bin/env python3
"""Deterministic, zero-Rust SUPERCOP exporter for BLAKE3-Servil.

Generates per-ISA pure C99 + GNU assembly SUPERCOP directories split cleanly
across `crypto_core` (fixed-size multi-chunk subtrees so SUPERCOP picks the
fastest wide SIMD ISA independently of small-message selection) and
`crypto_hash/blake3` (fast short/partial-chunk implementations calling the
selected `crypto_core` subtrees):

  crypto_core/blake3subtree8/    (8 KiB -> 64 B left||right subtree CVs)
  crypto_core/blake3subtree16/   (16 KiB -> 64 B left||right subtree CVs)
  crypto_core/blake3subtree32/   (32 KiB -> 64 B left||right subtree CVs)
  crypto_hash/blake3/servil_*/   (full BLAKE3-256 calling the 3 cores above)

Properties enforced by `--verify`:
  - Zero Rust, zero Cargo, zero runtime CPU dispatch
  - Zero IFUNC symbols, zero .init_array / .ctors constructors
  - Zero syscalls at runtime (verified under Linux SECCOMP_MODE_STRICT)
  - Full SUPERCOP CRYPTO_NAMESPACE symbol hygiene (0 namespace collisions)
  - Byte-deterministic tar.gz (ONLY crypto_core/ and crypto_hash/ at root)
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Recorded SUPERCOP 20261018 checksums (small/big) for the three crypto_core
# subtree primitives, cross-verified across x86-64 and AArch64 and independently
# against tools/blake3_ref.py.
CORE_CHECKSUMS: dict[str, tuple[str, str] | None] = {
    "blake3subtree8": (
        "e311e1af2f293c016f47d199c252ef02e21c802946ccac20564b8fa167b29a68",
        "c50e7569a0d3d3c6eca20828739c4d24705b9ebf1ff2aad3ca18e132c43a3c18",
    ),
    "blake3subtree16": (
        "e4e51f2a2d6afcf014280a11f2bdcf0905262939f7a6b5261d494b7747e845c1",
        "ebc170d628681e14cc2d960803a63130fc05ed005bde4c8784a8c5d1b32dd57b",
    ),
    "blake3subtree32": (
        "041d925edda7a590c93371c5680c5541cf89c770aa1b6609b5aa51d197ee34ac",
        "dadde1d59c15aa20c4b71822deed5ac44432aa9b43cf02fd1d839417750f7238",
    ),
}

IMPLEMENTORS_TEXT = "BLAKE3-Servil authors (Servil Software Factory)\n"
DESIGNERS_TEXT = "Jack O'Connor, Jean-Philippe Aumasson, Samuel Neves, Zooko Wilcox-O'Hearn\n"
LICENSE_NOTE = "MIT OR Apache-2.0 OR TGPPL-1.0 OR BOSL-1.0"

# ---------------------------------------------------------------------------
# Shared C99 primitives
# ---------------------------------------------------------------------------

COMMON_BASE = r"""#include <stddef.h>
#include <stdint.h>
#include "namespace.h"

#ifndef CRYPTO_ALIGN
#define CRYPTO_ALIGN(n) __attribute__((aligned(n)))
#endif

#define B3_OUT_LEN 32u
#define B3_BLOCK_LEN 64u
#define B3_CHUNK_LEN 1024u

#define B3_CHUNK_START 1u
#define B3_CHUNK_END 2u
#define B3_PARENT 4u
#define B3_ROOT 8u

#if defined(__GNUC__) || defined(__clang__)
#define B3_INLINE static inline __attribute__((unused))
#else
#define B3_INLINE static inline
#endif

B3_INLINE uint32_t b3_load32(const uint8_t *p) {
    return ((uint32_t)p[0]) | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

B3_INLINE uint64_t b3_load64(const uint8_t *p) {
    return ((uint64_t)b3_load32(p)) | ((uint64_t)b3_load32(p + 4) << 32);
}

B3_INLINE void b3_store32(uint8_t *p, uint32_t w) {
    p[0] = (uint8_t)w;
    p[1] = (uint8_t)(w >> 8);
    p[2] = (uint8_t)(w >> 16);
    p[3] = (uint8_t)(w >> 24);
}

B3_INLINE void b3_store64(uint8_t *p, uint64_t v) {
    b3_store32(p, (uint32_t)v);
    b3_store32(p + 4, (uint32_t)(v >> 32));
}

B3_INLINE void b3_load_key(uint32_t key[8], const uint8_t k[32]) {
    for (size_t i = 0; i < 8; i++) key[i] = b3_load32(k + 4 * i);
}

B3_INLINE void b3_store_cv(uint8_t out[32], const uint32_t cv[8]) {
    for (size_t i = 0; i < 8; i++) b3_store32(out + 4 * i, cv[i]);
}

B3_INLINE void b3_copy(uint8_t *dst, const uint8_t *src, size_t n) {
    for (size_t i = 0; i < n; i++) dst[i] = src[i];
}

B3_INLINE void b3_zero(uint8_t *dst, size_t n) {
    for (size_t i = 0; i < n; i++) dst[i] = 0;
}
"""

# Unused helper silence: only emit `static inline` above (compilers never warn
# on unused `static inline` under -Wall -Wextra -Werror).

X86_PAD_BLOCK = r"""#include <emmintrin.h>

static inline uint64_t b3_load_le_under8(const uint8_t *src, size_t n) {
    uint64_t v = 0;
    for (size_t i = 0; i < n; i++) v |= ((uint64_t)src[i]) << (8u * i);
    return v;
}

/* Write a zero-padded 64-byte block with four 16-byte stores so x86-64
 * vector loads do not stall on narrow-store-to-wide-load forwarding. */
static inline void b3_pad_block_sse2(uint8_t dst[64], const uint8_t *src, size_t n) {
    for (size_t off = 0; off < 64u; off += 16u) {
        __m128i v;
        if (n >= off + 16u) {
            v = _mm_loadu_si128((const __m128i *)(const void *)(src + off));
        } else if (n > off) {
            size_t rem = n - off;
            uint64_t lo = b3_load_le_under8(src + off, rem > 8u ? 8u : rem);
            uint64_t hi = rem > 8u ? b3_load_le_under8(src + off + 8u, rem - 8u) : 0u;
            v = _mm_set_epi64x((long long)hi, (long long)lo);
        } else {
            v = _mm_setzero_si128();
        }
        _mm_storeu_si128((__m128i *)(void *)(dst + off), v);
    }
}
"""

AARCH64_PAD_BLOCK = r"""#include <arm_neon.h>
#include <string.h>

/* Write a zero-padded 64-byte block with four 16-byte NEON zero stores + copy,
 * matching Rust's `[0u8; 64]` stack zero-fill in `throughput::TreeHasher::hash`. */
static inline void b3_pad_block_neon(uint8_t dst[64], const uint8_t *src, size_t n) {
    uint8x16_t z = vdupq_n_u8(0);
    vst1q_u8(dst + 0, z);
    vst1q_u8(dst + 16, z);
    vst1q_u8(dst + 32, z);
    vst1q_u8(dst + 48, z);
    if (n > 0u) memcpy(dst, src, n);
}
"""

# ---------------------------------------------------------------------------
# x86-64 partial-chunk parameter block helper (matches src/ffi_partial.rs)
# ---------------------------------------------------------------------------

X86_PARTIAL_HELPERS = r"""
#define B3_DEFINE_PARTIAL(W, FN_SYM, HELPER_NAME) \
typedef struct { \
    const uint8_t *msg[W]; \
    uint32_t key[8][W]; \
    uint32_t iv[4][W]; \
    uint32_t rot16[W]; \
    uint32_t rot8[W]; \
    uint32_t ctr[2][W]; \
    uint32_t lens[16][W]; \
    uint32_t flags[16][W]; \
    uint32_t last[16]; \
    uint32_t h[8][W]; \
    uint32_t snap[8][W]; \
} CRYPTO_ALIGN(64) b3_partial_params_##W; \
typedef char b3_partial_layout_ok_##W[(offsetof(b3_partial_params_##W, snap) == (8u * (size_t)(W) + 56u * (4u * (size_t)(W)) + 64u)) ? 1 : -1]; \
extern void FN_SYM(b3_partial_params_##W *p); \
static void HELPER_NAME(const uint8_t *in, size_t whole, size_t part_len, uint64_t counter, uint8_t *out) { \
    CRYPTO_ALIGN(64) uint8_t padded[B3_CHUNK_LEN]; \
    CRYPTO_ALIGN(64) b3_partial_params_##W p; \
    size_t last_blk = (part_len - 1u) / B3_BLOCK_LEN; \
    uint32_t last_len = (uint32_t)(part_len - last_blk * B3_BLOCK_LEN); \
    const uint8_t *part_src = in + whole * B3_CHUNK_LEN; \
    b3_copy(padded, part_src, part_len); \
    b3_zero(padded + part_len, B3_CHUNK_LEN - part_len); \
    for (size_t lane = 0; lane < (size_t)(W); lane++) { \
        uint64_t c = counter + (uint64_t)lane; \
        uint32_t base = (uint32_t)(4u * (lane % 4u)); \
        uint32_t r16 = 0, r8 = 0; \
        for (uint32_t b = 0; b < 4u; b++) { \
            r16 |= (base + ((b + 2u) & 3u)) << (8u * b); \
            r8  |= (base + ((b + 1u) & 3u)) << (8u * b); \
        } \
        p.msg[lane] = lane < whole ? (in + lane * B3_CHUNK_LEN) : padded; \
        for (size_t i = 0; i < 8u; i++) p.key[i][lane] = B3_IV[i]; \
        for (size_t i = 0; i < 4u; i++) p.iv[i][lane] = B3_IV[i]; \
        p.rot16[lane] = r16; \
        p.rot8[lane] = r8; \
        p.ctr[0][lane] = (uint32_t)c; \
        p.ctr[1][lane] = (uint32_t)(c >> 32); \
        for (size_t blk = 0; blk < 16u; blk++) { \
            p.lens[blk][lane] = B3_BLOCK_LEN; \
            p.flags[blk][lane] = 0u; \
        } \
        p.flags[0][lane] = B3_CHUNK_START; \
        p.flags[15][lane] = B3_CHUNK_END; \
    } \
    p.lens[last_blk][whole] = last_len; \
    p.flags[last_blk][whole] |= B3_CHUNK_END; \
    p.last[0] = (uint32_t)(64u * last_blk); \
    for (size_t i = 1u; i < 16u; i++) p.last[i] = 0u; \
    FN_SYM(&p); \
    for (size_t lane = 0; lane < whole; lane++) { \
        for (size_t i = 0; i < 8u; i++) b3_store32(out + lane * B3_OUT_LEN + 4u * i, p.h[i][lane]); \
    } \
    for (size_t i = 0; i < 8u; i++) b3_store32(out + whole * B3_OUT_LEN + 4u * i, p.snap[i][whole]); \
}
"""

# ---------------------------------------------------------------------------
# Portable C99 compression (used by servil_ref in both crypto_core & crypto_hash)
# ---------------------------------------------------------------------------

REF_COMPRESS = r"""
static inline uint32_t b3_rotr32(uint32_t x, unsigned n) {
    return (x >> n) | (x << (32u - n));
}

static inline void b3_g(uint32_t s[16], size_t a, size_t b, size_t c, size_t d, uint32_t mx, uint32_t my) {
    s[a] = s[a] + s[b] + mx; s[d] = b3_rotr32(s[d] ^ s[a], 16u);
    s[c] = s[c] + s[d];      s[b] = b3_rotr32(s[b] ^ s[c], 12u);
    s[a] = s[a] + s[b] + my; s[d] = b3_rotr32(s[d] ^ s[a], 8u);
    s[c] = s[c] + s[d];      s[b] = b3_rotr32(s[b] ^ s[c], 7u);
}

static void b3_ref_compress_cv(uint32_t cv[8], const uint8_t block[64], uint8_t block_len, uint64_t counter, uint8_t flags) {
    static const uint8_t perm[16] = {2,6,3,10,7,0,4,13,1,11,12,5,9,14,15,8};
    uint32_t m[16], s[16], tmp[16];
    for (size_t i = 0; i < 16u; i++) m[i] = b3_load32(block + 4u * i);
    for (size_t i = 0; i < 8u; i++) s[i] = cv[i];
    s[8]  = B3_IV[0]; s[9]  = B3_IV[1]; s[10] = B3_IV[2]; s[11] = B3_IV[3];
    s[12] = (uint32_t)counter;
    s[13] = (uint32_t)(counter >> 32);
    s[14] = (uint32_t)block_len;
    s[15] = (uint32_t)flags;
    for (int r = 0; r < 7; r++) {
        b3_g(s,0,4, 8,12,m[0],m[1]);   b3_g(s,1,5, 9,13,m[2],m[3]);
        b3_g(s,2,6,10,14,m[4],m[5]);   b3_g(s,3,7,11,15,m[6],m[7]);
        b3_g(s,0,5,10,15,m[8],m[9]);   b3_g(s,1,6,11,12,m[10],m[11]);
        b3_g(s,2,7, 8,13,m[12],m[13]); b3_g(s,3,4, 9,14,m[14],m[15]);
        if (r < 6) {
            for (size_t i = 0; i < 16u; i++) tmp[i] = m[perm[i]];
            for (size_t i = 0; i < 16u; i++) m[i] = tmp[i];
        }
    }
    for (size_t i = 0; i < 8u; i++) cv[i] = s[i] ^ s[i + 8u];
}

static void b3_ref_chunk(const uint8_t *in, size_t len, const uint32_t key[8], uint64_t counter, uint8_t end_flags, uint8_t out[32]) {
    uint32_t cv[8];
    for (size_t i = 0; i < 8u; i++) cv[i] = key[i];
    size_t pos = 0;
    uint8_t start_flag = B3_CHUNK_START;
    while (len - pos > B3_BLOCK_LEN) {
        b3_ref_compress_cv(cv, in + pos, (uint8_t)B3_BLOCK_LEN, counter, start_flag);
        start_flag = 0;
        pos += B3_BLOCK_LEN;
    }
    uint8_t last[64];
    size_t rem = len - pos;
    b3_zero(last, 64u);
    b3_copy(last, in + pos, rem);
    b3_ref_compress_cv(cv, last, (uint8_t)rem, counter, (uint8_t)(start_flag | end_flags));
    b3_store_cv(out, cv);
}
"""

# ---------------------------------------------------------------------------
# crypto_core/blake3subtree{8,16,32} implementations
#
# Spec:
#   CRYPTO_INPUTBYTES  = N * 1024  (N in {8, 16, 32})
#   CRYPTO_OUTPUTBYTES = 64        (left N/2-chunk CV || right N/2-chunk CV)
#   CRYPTO_KEYBYTES    = 32        (8 little-endian uint32_t key words)
#   CRYPTO_CONSTBYTES  = 8         (little-endian uint64_t starting counter)
# Base flags = 0. Overlap safe (out may alias in, k, or c).
# ---------------------------------------------------------------------------

CORE_WRAPPER = r"""
int crypto_core(unsigned char *out, const unsigned char *in, const unsigned char *k, const unsigned char *c) {
    uint32_t key[8];
    uint64_t counter = b3_load64(c);
    uint8_t cvs[CORE_CHUNKS * B3_OUT_LEN];
    uint8_t next[(CORE_CHUNKS / 2u) * B3_OUT_LEN];
    b3_load_key(key, k);
    core_hash_chunks(in, key, counter, cvs);
    size_t n = CORE_CHUNKS;
    const uint8_t *src = cvs;
    uint8_t *dst = next;
    while (n > 2u) {
        size_t pairs = n / 2u;
        core_hash_parents(src, pairs, key, dst);
        n = pairs;
        if (src == cvs) {
            src = next;
            dst = cvs;
        } else {
            src = cvs;
            dst = next;
        }
    }
    b3_copy(out, src, 64u);
    return 0;
}
"""


def make_core_avx512(n_chunks: int) -> str:
    extra_decl = ""
    if n_chunks == 32:
        extra_decl = """
extern void blake3_servil_avx512_k32(const uint8_t *const *inputs, uint64_t blocks, const uint32_t key[8], uint64_t counter, uint64_t packed_flags, uint8_t *out);
extern void blake3_servil_avx512_p16(const uint8_t *const *inputs, uint64_t blocks, const uint32_t key[8], uint64_t counter, uint64_t packed_flags, uint8_t *out);
"""
        chunk_body = """
    const uint8_t *ptrs[32];
    for (size_t i = 0; i < 32u; i++) ptrs[i] = in + i * B3_CHUNK_LEN;
    uint64_t packed = ((uint64_t)B3_CHUNK_START << 8) | ((uint64_t)B3_CHUNK_END << 16) | ((uint64_t)B3_BLOCK_LEN << 24);
    blake3_servil_avx512_k32(ptrs, 16u, key, counter, packed, out);
"""
        parent_body = """
    const uint8_t *ptrs[16];
    for (size_t i = 0; i < pairs; i++) ptrs[i] = in + i * B3_BLOCK_LEN;
    if (pairs == 16u) {
        uint64_t packed = (uint64_t)B3_PARENT | ((uint64_t)B3_BLOCK_LEN << 24);
        blake3_servil_avx512_p16(ptrs, 1u, key, 0u, packed, out);
        return;
    }
    blake3_servil_hash_many_avx512(ptrs, pairs, 1u, key, 0u, 0, (uint8_t)B3_PARENT, 0u, 0u, out);
"""
    else:
        chunk_body = f"""
    const uint8_t *ptrs[{n_chunks}];
    for (size_t i = 0; i < {n_chunks}u; i++) ptrs[i] = in + i * B3_CHUNK_LEN;
    blake3_servil_hash_many_avx512(ptrs, {n_chunks}u, 16u, key, counter, 1, 0u, (uint8_t)B3_CHUNK_START, (uint8_t)B3_CHUNK_END, out);
"""
        parent_body = f"""
    const uint8_t *ptrs[{n_chunks // 2}];
    for (size_t i = 0; i < pairs; i++) ptrs[i] = in + i * B3_BLOCK_LEN;
    blake3_servil_hash_many_avx512(ptrs, pairs, 1u, key, 0u, 0, (uint8_t)B3_PARENT, 0u, 0u, out);
"""
    return f"""#include "crypto_core.h"
{COMMON_BASE}
#define CORE_CHUNKS {n_chunks}u
extern void blake3_servil_hash_many_avx512(const uint8_t *const *inputs, size_t num_inputs, size_t blocks, const uint32_t key[8], uint64_t counter, int increment_counter, uint8_t flags, uint8_t flags_start, uint8_t flags_end, uint8_t *out);
{extra_decl}
static void core_hash_chunks(const uint8_t *in, const uint32_t key[8], uint64_t counter, uint8_t *out) {{{chunk_body}}}
static void core_hash_parents(const uint8_t *in, size_t pairs, const uint32_t key[8], uint8_t *out) {{{parent_body}}}
{CORE_WRAPPER}"""


def make_core_x86_many(n_chunks: int, isa_sym: str) -> str:
    return f"""#include "crypto_core.h"
{COMMON_BASE}
#define CORE_CHUNKS {n_chunks}u
extern void {isa_sym}(const uint8_t *const *inputs, size_t num_inputs, size_t blocks, const uint32_t key[8], uint64_t counter, int increment_counter, uint8_t flags, uint8_t flags_start, uint8_t flags_end, uint8_t *out);

static void core_hash_chunks(const uint8_t *in, const uint32_t key[8], uint64_t counter, uint8_t *out) {{
    const uint8_t *ptrs[{n_chunks}];
    for (size_t i = 0; i < {n_chunks}u; i++) ptrs[i] = in + i * B3_CHUNK_LEN;
    {isa_sym}(ptrs, {n_chunks}u, 16u, key, counter, 1, 0u, (uint8_t)B3_CHUNK_START, (uint8_t)B3_CHUNK_END, out);
}}

static void core_hash_parents(const uint8_t *in, size_t pairs, const uint32_t key[8], uint8_t *out) {{
    const uint8_t *ptrs[{n_chunks // 2}];
    for (size_t i = 0; i < pairs; i++) ptrs[i] = in + i * B3_BLOCK_LEN;
    {isa_sym}(ptrs, pairs, 1u, key, 0u, 0, (uint8_t)B3_PARENT, 0u, 0u, out);
}}
{CORE_WRAPPER}"""


def make_core_aarch64(n_chunks: int, variant: str) -> str:
    # variant: "neon" (plain, no SHA-3), "neon_sha3" (AmpereOne/Neoverse),
    #          "neon_sha3_wide" (Apple M-series), "sme2" (SME2 + plain NEON fallback)
    decls = [
        "typedef void (*b3_hyb_fn)(const uint8_t *const *, uint64_t, const uint32_t *, uint64_t, uint64_t, uint8_t *);",
    ]
    if variant == "neon":
        syms = [
            "blake3_servil_hybrid_kn2", "blake3_servil_hybrid_kn6", "blake3_servil_hybrid_kn8",
            "blake3_servil_hybrid_k10",
            "blake3_servil_hybrid_pn2", "blake3_servil_hybrid_pn4", "blake3_servil_hybrid_pn6",
            "blake3_servil_hybrid_p8", "blake3_servil_hybrid_pn10",
        ]
        c_plan = {8: [("kn8", 8)], 16: [("k10", 10), ("kn6", 6)], 32: [("k10", 10), ("k10", 10), ("k10", 10), ("kn2", 2)]}[n_chunks]
        p_plan = {
            2: [("pn2", 2)],
            4: [("pn4", 4)],
            8: [("p8", 8)],
            16: [("pn10", 10), ("pn6", 6)],
        }
    elif variant == "neon_sha3":
        syms = [
            "blake3_servil_hybrid_k2", "blake3_servil_hybrid_k3", "blake3_servil_hybrid_kn5",
            "blake3_servil_hybrid_p2", "blake3_servil_hybrid_p3", "blake3_servil_hybrid_p4",
            "blake3_servil_hybrid_p8", "blake3_servil_hybrid_pn10",
        ]
        c_plan = {
            8: [("kn5", 5), ("k3", 3)],
            16: [("kn5", 5), ("kn5", 5), ("k3", 3), ("k3", 3)],
            32: [("kn5", 5), ("kn5", 5), ("kn5", 5), ("kn5", 5), ("kn5", 5), ("kn5", 5), ("k2", 2)],
        }[n_chunks]
        p_plan = {
            2: [("p2", 2)],
            4: [("p4", 4)],
            8: [("p8", 8)],
            16: [("pn10", 10), ("p3", 3), ("p3", 3)],
        }
    elif variant == "neon_sha3_wide":
        syms = [
            "blake3_servil_hybrid_k2", "blake3_servil_hybrid_k6", "blake3_servil_hybrid_k8",
            "blake3_servil_hybrid_k10",
            "blake3_servil_hybrid_p2", "blake3_servil_hybrid_p3", "blake3_servil_hybrid_p4",
            "blake3_servil_hybrid_p8", "blake3_servil_hybrid_pn10",
        ]
        c_plan = {
            8: [("k8", 8)],
            16: [("k10", 10), ("k6", 6)],
            32: [("k10", 10), ("k10", 10), ("k10", 10), ("k2", 2)],
        }[n_chunks]
        p_plan = {
            2: [("p2", 2)],
            4: [("p4", 4)],
            8: [("p8", 8)],
            16: [("pn10", 10), ("p3", 3), ("p3", 3)],
        }
    elif variant == "sme2":
        assert n_chunks in (16, 32)
        syms = [
            "blake3_servil_hybrid_kn2", "blake3_servil_hybrid_kn6", "blake3_servil_hybrid_k10",
            "blake3_servil_hybrid_pn2", "blake3_servil_hybrid_pn4", "blake3_servil_hybrid_pn6",
            "blake3_servil_hybrid_p8", "blake3_servil_hybrid_pn10",
        ]
        c_plan = {16: [("k10", 10), ("kn6", 6)], 32: [("k10", 10), ("k10", 10), ("k10", 10), ("kn2", 2)]}[n_chunks]
        p_plan = {
            2: [("pn2", 2)],
            4: [("pn4", 4)],
            8: [("p8", 8)],
            16: [("pn10", 10), ("pn6", 6)],
        }
    else:
        raise ValueError(variant)

    for s in syms:
        decls.append(f"extern void {s}(const uint8_t *const *, uint64_t, const uint32_t *, uint64_t, uint64_t, uint8_t *);")
    if variant == "sme2":
        decls.append("extern uint64_t blake3_servil_sme2_hash16_chunks_512(const uint8_t *const *inputs, const uint32_t key[8], uint64_t counter, uint32_t flags, uint8_t *out, uint64_t groups);")
        if n_chunks == 32:
            decls.append("extern uint64_t blake3_servil_sme2_hash16_parents_512(const uint8_t *pairs, const uint32_t key[8], uint64_t counter, uint32_t flags, uint8_t *out, uint64_t groups);")

    c_calls = []
    done = 0
    for fn, step in c_plan:
        c_calls.append(f"    blake3_servil_hybrid_{fn}(ptrs + {done}u, 16u, key, counter + {done}u, packed, out + {done * 32}u);")
        done += step
    c_fallback = "\n".join(c_calls)

    if variant == "sme2":
        groups = n_chunks // 16
        chunk_body = f"""
    const uint8_t *ptrs[{n_chunks}];
    for (size_t i = 0; i < {n_chunks}u; i++) ptrs[i] = in + i * B3_CHUNK_LEN;
    uint32_t sme_flags = ((uint32_t)B3_CHUNK_START << 8) | ((uint32_t)B3_CHUNK_END << 16);
    if (blake3_servil_sme2_hash16_chunks_512(ptrs, key, counter, sme_flags, out, {groups}u) == 16u) return;
    uint64_t packed = ((uint64_t)B3_CHUNK_START << 8) | ((uint64_t)B3_CHUNK_END << 16) | ((uint64_t)B3_BLOCK_LEN << 24);
{c_fallback}
"""
    else:
        chunk_body = f"""
    const uint8_t *ptrs[{n_chunks}];
    for (size_t i = 0; i < {n_chunks}u; i++) ptrs[i] = in + i * B3_CHUNK_LEN;
    uint64_t packed = ((uint64_t)B3_CHUNK_START << 8) | ((uint64_t)B3_CHUNK_END << 16) | ((uint64_t)B3_BLOCK_LEN << 24);
{c_fallback}
"""

    p_branches = []
    for cnt in (16, 8, 4, 2):
        if cnt > n_chunks // 2:
            continue
        lines = []
        if variant == "sme2" and cnt == 16:
            lines.append("        if (blake3_servil_sme2_hash16_parents_512(in, key, 0u, (uint32_t)B3_PARENT, out, 1u) == 16u) return;")
        pdone = 0
        for fn, step in p_plan[cnt]:
            lines.append(f"        blake3_servil_hybrid_{fn}(ptrs + {pdone}u, 1u, key, 0u, packed, out + {pdone * 32}u);")
            pdone += step
        p_branches.append(f"    if (pairs == {cnt}u) {{\n" + "\n".join(lines) + "\n        return;\n    }")

    parent_body = f"""
    const uint8_t *ptrs[{n_chunks // 2}];
    for (size_t i = 0; i < pairs; i++) ptrs[i] = in + i * B3_BLOCK_LEN;
    uint64_t packed = (uint64_t)B3_PARENT | ((uint64_t)B3_BLOCK_LEN << 24);
""" + "\n".join(p_branches) + "\n"

    return f"""#include "crypto_core.h"
{COMMON_BASE}
#define CORE_CHUNKS {n_chunks}u
""" + "\n".join(decls) + f"""
static void core_hash_chunks(const uint8_t *in, const uint32_t key[8], uint64_t counter, uint8_t *out) {{{chunk_body}}}
static void core_hash_parents(const uint8_t *in, size_t pairs, const uint32_t key[8], uint8_t *out) {{{parent_body}}}
{CORE_WRAPPER}"""


def make_core_riscv64(n_chunks: int) -> str:
    return f"""#include "crypto_core.h"
{COMMON_BASE}
#define CORE_CHUNKS {n_chunks}u
extern void blake3_servil_compress16_riscv64(const uint32_t cv[8], const uint8_t block[64], uint8_t block_len, uint64_t counter, uint8_t flags, uint32_t out[16]);

static void rv_compress_cv(uint32_t cv[8], const uint8_t block[64], uint8_t block_len, uint64_t counter, uint8_t flags) {{
    uint32_t st[16];
    blake3_servil_compress16_riscv64(cv, block, block_len, counter, flags, st);
    for (size_t i = 0; i < 8u; i++) cv[i] = st[i];
}}

static void core_hash_chunks(const uint8_t *in, const uint32_t key[8], uint64_t counter, uint8_t *out) {{
    for (size_t c = 0; c < {n_chunks}u; c++) {{
        uint32_t cv[8];
        for (size_t i = 0; i < 8u; i++) cv[i] = key[i];
        const uint8_t *chunk = in + c * B3_CHUNK_LEN;
        uint64_t ctr = counter + (uint64_t)c;
        for (size_t b = 0; b < 16u; b++) {{
            uint8_t fl = (b == 0u ? (uint8_t)B3_CHUNK_START : 0u) | (b == 15u ? (uint8_t)B3_CHUNK_END : 0u);
            rv_compress_cv(cv, chunk + b * B3_BLOCK_LEN, (uint8_t)B3_BLOCK_LEN, ctr, fl);
        }}
        b3_store_cv(out + c * B3_OUT_LEN, cv);
    }}
}}

static void core_hash_parents(const uint8_t *in, size_t pairs, const uint32_t key[8], uint8_t *out) {{
    for (size_t i = 0; i < pairs; i++) {{
        uint32_t cv[8];
        for (size_t j = 0; j < 8u; j++) cv[j] = key[j];
        rv_compress_cv(cv, in + i * B3_BLOCK_LEN, (uint8_t)B3_BLOCK_LEN, 0u, (uint8_t)B3_PARENT);
        b3_store_cv(out + i * B3_OUT_LEN, cv);
    }}
}}
{CORE_WRAPPER}"""


def make_core_ref(n_chunks: int) -> str:
    return f"""#include "crypto_core.h"
{COMMON_BASE}
static const uint32_t B3_IV[8] = {{
    0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
    0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u,
}};
{REF_COMPRESS}
#define CORE_CHUNKS {n_chunks}u

static void core_hash_chunks(const uint8_t *in, const uint32_t key[8], uint64_t counter, uint8_t *out) {{
    for (size_t c = 0; c < {n_chunks}u; c++) {{
        b3_ref_chunk(in + c * B3_CHUNK_LEN, B3_CHUNK_LEN, key, counter + (uint64_t)c, (uint8_t)B3_CHUNK_END, out + c * B3_OUT_LEN);
    }}
}}

static void core_hash_parents(const uint8_t *in, size_t pairs, const uint32_t key[8], uint8_t *out) {{
    for (size_t i = 0; i < pairs; i++) {{
        uint32_t cv[8];
        for (size_t j = 0; j < 8u; j++) cv[j] = key[j];
        b3_ref_compress_cv(cv, in + i * B3_BLOCK_LEN, (uint8_t)B3_BLOCK_LEN, 0u, (uint8_t)B3_PARENT);
        b3_store_cv(out + i * B3_OUT_LEN, cv);
    }}
}}
{CORE_WRAPPER}"""


# ---------------------------------------------------------------------------
# crypto_hash/blake3/servil_* implementations (calling crypto_core subtrees)
# ---------------------------------------------------------------------------

HASH_HEADER = r"""#include "crypto_hash.h"
#include "crypto_core_blake3subtree8.h"
#include "crypto_core_blake3subtree16.h"
#include "crypto_core_blake3subtree32.h"
""" + COMMON_BASE + r"""
static const uint32_t B3_IV[8] = {
    0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
    0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u,
};

static const uint8_t B3_IV_BYTES[32] = {
    0x67, 0xE6, 0x09, 0x6A, 0x85, 0xAE, 0x67, 0xBB,
    0x72, 0xF3, 0x6E, 0x3C, 0x3A, 0xF5, 0x4F, 0xA5,
    0x7F, 0x52, 0x0E, 0x51, 0x8C, 0x68, 0x05, 0x9B,
    0xAB, 0xD9, 0x83, 0x1F, 0x19, 0xCD, 0xE0, 0x5B,
};
"""

HASH_TREE_TAIL = r"""
static void b3_reduce_cvs(uint8_t *cvs, size_t n_cvs, uint8_t pair_out[64]) {
    uint8_t next[ISA_MAX_CVS * B3_OUT_LEN];
    const uint8_t *ptrs[ISA_MAX_CVS / 2u];
    while (n_cvs > 2u) {
        size_t pairs = n_cvs / 2u;
        for (size_t i = 0; i < pairs; i++) ptrs[i] = cvs + i * B3_BLOCK_LEN;
        isa_hash_parents(ptrs, pairs, next);
        size_t out_n = pairs;
        if (n_cvs & 1u) {
            b3_copy(next + pairs * B3_OUT_LEN, cvs + 2u * pairs * B3_OUT_LEN, B3_OUT_LEN);
            out_n++;
        }
        b3_copy(cvs, next, out_n * B3_OUT_LEN);
        n_cvs = out_n;
    }
    b3_copy(pair_out, cvs, 64u);
}

static size_t b3_left_len(size_t len) {
    size_t full_chunks = (len - 1u) / B3_CHUNK_LEN;
    size_t p = 1u;
    while ((p << 1) <= full_chunks) p <<= 1;
    return p * B3_CHUNK_LEN;
}

static void b3_subtree_cv(const uint8_t *in, size_t len, uint64_t counter, uint8_t out[32]) {
    if (len <= B3_CHUNK_LEN) {
        isa_chunk_cv(in, len, counter, out);
        return;
    }
    uint8_t pair[64];
    if (len == 32u * B3_CHUNK_LEN) {
        uint8_t ctr[8];
        b3_store64(ctr, counter);
        crypto_core_blake3subtree32(pair, in, B3_IV_BYTES, ctr);
        isa_parent_cv(pair, out);
        return;
    }
    if (len == 16u * B3_CHUNK_LEN) {
        uint8_t ctr[8];
        b3_store64(ctr, counter);
        crypto_core_blake3subtree16(pair, in, B3_IV_BYTES, ctr);
        isa_parent_cv(pair, out);
        return;
    }
    if (len == 8u * B3_CHUNK_LEN) {
        uint8_t ctr[8];
        b3_store64(ctr, counter);
        crypto_core_blake3subtree8(pair, in, B3_IV_BYTES, ctr);
        isa_parent_cv(pair, out);
        return;
    }
    if (len <= ISA_LEAF_MAX_BYTES) {
        isa_leaf_pair(in, len, counter, pair);
        isa_parent_cv(pair, out);
        return;
    }
    size_t l = b3_left_len(len);
    b3_subtree_cv(in, l, counter, pair);
    b3_subtree_cv(in + l, len - l, counter + (uint64_t)(l / B3_CHUNK_LEN), pair + 32);
    isa_parent_cv(pair, out);
}

static void b3_root_children(const uint8_t *in, size_t len, uint8_t pair[64]) {
    static const uint8_t zero8[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (len == 32u * B3_CHUNK_LEN) {
        crypto_core_blake3subtree32(pair, in, B3_IV_BYTES, zero8);
        return;
    }
    if (len == 16u * B3_CHUNK_LEN) {
        crypto_core_blake3subtree16(pair, in, B3_IV_BYTES, zero8);
        return;
    }
    if (len == 8u * B3_CHUNK_LEN) {
        crypto_core_blake3subtree8(pair, in, B3_IV_BYTES, zero8);
        return;
    }
    if (len <= ISA_LEAF_MAX_BYTES) {
        isa_leaf_pair(in, len, 0u, pair);
        return;
    }
    size_t l = b3_left_len(len);
    b3_subtree_cv(in, l, 0u, pair);
    b3_subtree_cv(in + l, len - l, (uint64_t)(l / B3_CHUNK_LEN), pair + 32);
}

int crypto_hash(unsigned char *out, const unsigned char *in, unsigned long long inlen) {
    size_t len = (size_t)inlen;
    if (len <= B3_CHUNK_LEN) {
        isa_chunk_root(in, len, out);
        return 0;
    }
    uint8_t pair[64];
    b3_root_children(in, len, pair);
    isa_parent_root(pair, out);
    return 0;
}
"""

HASH_X86_CHUNK_ROOT_TEMPLATE = r"""
static void isa_chunk_root(const uint8_t *in, size_t len, uint8_t out[32]) {
    if (len > 0u && (len % B3_BLOCK_LEN) == 0u) {
        size_t full = len / B3_BLOCK_LEN;
        uint64_t packed = ((uint64_t)B3_BLOCK_LEN << 8) | ((uint64_t)(full - 1u) << 16);
        CHUNK_ROOT_FN(in, B3_IV, in + (full - 1u) * B3_BLOCK_LEN, packed, out);
    } else {
        uint8_t last[64];
        size_t full = len / B3_BLOCK_LEN;
        size_t tail = len % B3_BLOCK_LEN;
        b3_pad_block_sse2(last, in + full * B3_BLOCK_LEN, tail);
        uint64_t packed = ((uint64_t)tail << 8) | ((uint64_t)full << 16);
        CHUNK_ROOT_FN(full ? in : last, B3_IV, last, packed, out);
    }
}

static void isa_chunk_cv(const uint8_t *in, size_t len, uint64_t counter, uint8_t out[32]) {
    uint32_t cv[8];
    for (size_t i = 0; i < 8u; i++) cv[i] = B3_IV[i];
    size_t pos = 0;
    uint8_t start_flag = B3_CHUNK_START;
    while (len - pos > B3_BLOCK_LEN) {
        COMPRESS_FN(cv, in + pos, (uint8_t)B3_BLOCK_LEN, counter, start_flag);
        start_flag = 0;
        pos += B3_BLOCK_LEN;
    }
    uint8_t last[64];
    size_t rem = len - pos;
    b3_pad_block_sse2(last, in + pos, rem);
    COMPRESS_FN(cv, last, (uint8_t)rem, counter, (uint8_t)(start_flag | B3_CHUNK_END));
    b3_store_cv(out, cv);
}

static void isa_parent_cv(const uint8_t block[64], uint8_t out[32]) {
    uint32_t cv[8];
    for (size_t i = 0; i < 8u; i++) cv[i] = B3_IV[i];
    COMPRESS_FN(cv, block, (uint8_t)B3_BLOCK_LEN, 0u, (uint8_t)B3_PARENT);
    b3_store_cv(out, cv);
}

static void isa_parent_root(const uint8_t block[64], uint8_t out[32]) {
    uint32_t cv[8];
    for (size_t i = 0; i < 8u; i++) cv[i] = B3_IV[i];
    COMPRESS_FN(cv, block, (uint8_t)B3_BLOCK_LEN, 0u, (uint8_t)(B3_PARENT | B3_ROOT));
    b3_store_cv(out, cv);
}
"""

HASH_X86_PAIR_HELPER = r"""
/* 1 whole chunk + partial chunk (> 64 B, i.e., 1089..2047 B, including
 * SUPERCOP TUNE_BYTES = 1536): hash the first `paired` blocks of both chunks
 * side by side in 2 SIMD lanes, then finish each chunk's tail. */
static void x86_pair_two_chunks(const uint8_t *in, size_t part_len, uint64_t counter, uint8_t pair_out[64]) {
    size_t paired = (part_len - 1u) / B3_BLOCK_LEN;
    const uint8_t *ptrs[2];
    uint8_t halfway[64];
    ptrs[0] = in;
    ptrs[1] = in + B3_CHUNK_LEN;
    HASH_MANY_FN(ptrs, 2u, paired, B3_IV, counter, 1, 0u, (uint8_t)B3_CHUNK_START, 0u, halfway);

    uint32_t cv0[8];
    b3_load_key(cv0, halfway);
    const uint8_t *rest_ptr[1];
    rest_ptr[0] = in + paired * B3_BLOCK_LEN;
    HASH_MANY_FN(rest_ptr, 1u, 16u - paired, cv0, counter, 0, 0u, 0u, (uint8_t)B3_CHUNK_END, pair_out);

    uint32_t cv1[8];
    b3_load_key(cv1, halfway + 32);
    size_t last_len = part_len - paired * B3_BLOCK_LEN;
    CRYPTO_ALIGN(64) uint8_t last[64];
    b3_pad_block_sse2(last, in + B3_CHUNK_LEN + paired * B3_BLOCK_LEN, last_len);
    COMPRESS_FN(cv1, last, (uint8_t)last_len, counter + 1u, (uint8_t)B3_CHUNK_END);
    b3_store_cv(pair_out + 32, cv1);
}
"""

HASH_BODY_AVX512 = (
    X86_PAD_BLOCK
    + X86_PARTIAL_HELPERS
    + r"""
#define ISA_MAX_CVS 16u
#define ISA_LEAF_MAX_BYTES (16u * B3_CHUNK_LEN)

extern void blake3_servil_avx512_chunk_root(const uint8_t *input, const uint32_t key[8], const uint8_t last[64], uint64_t packed, uint8_t out[32]);
extern void blake3_servil_compress_in_place_avx512(uint32_t cv[8], const uint8_t block[64], uint8_t block_len, uint64_t counter, uint8_t flags);
extern void blake3_servil_hash_many_avx512(const uint8_t *const *inputs, size_t num_inputs, size_t blocks, const uint32_t key[8], uint64_t counter, int increment_counter, uint8_t flags, uint8_t flags_start, uint8_t flags_end, uint8_t *out);

B3_DEFINE_PARTIAL(4, blake3_servil_partial_avx512_4, avx512_partial4)
B3_DEFINE_PARTIAL(8, blake3_servil_partial_avx512_8, avx512_partial8)
B3_DEFINE_PARTIAL(16, blake3_servil_partial_avx512_16, avx512_partial16)

#define CHUNK_ROOT_FN blake3_servil_avx512_chunk_root
#define COMPRESS_FN blake3_servil_compress_in_place_avx512
#define HASH_MANY_FN blake3_servil_hash_many_avx512
"""
    + HASH_X86_CHUNK_ROOT_TEMPLATE
    + HASH_X86_PAIR_HELPER
    + r"""
static void isa_hash_parents(const uint8_t *const *ptrs, size_t n, uint8_t *out) {
    blake3_servil_hash_many_avx512(ptrs, n, 1u, B3_IV, 0u, 0, (uint8_t)B3_PARENT, 0u, 0u, out);
}

static void b3_reduce_cvs(uint8_t *cvs, size_t n_cvs, uint8_t pair_out[64]);

static void isa_leaf_pair(const uint8_t *in, size_t len, uint64_t counter, uint8_t pair_out[64]) {
    size_t full = len / B3_CHUNK_LEN;
    size_t rem = len % B3_CHUNK_LEN;
    if (full == 1u && rem > B3_BLOCK_LEN) {
        x86_pair_two_chunks(in, rem, counter, pair_out);
        return;
    }
    uint8_t cvs[ISA_MAX_CVS * B3_OUT_LEN];
    size_t n_cvs = full + (rem > 0u ? 1u : 0u);
    if (rem > 0u && ((full == 2u && rem > 4u * B3_BLOCK_LEN) || full == 3u)) {
        avx512_partial4(in, full, rem, counter, cvs);
    } else if (rem > 0u && ((full >= 5u && full <= 7u) || (full == 4u && rem > 13u * B3_BLOCK_LEN))) {
        avx512_partial8(in, full, rem, counter, cvs);
    } else if (rem > 0u && ((full >= 9u && full <= 15u) || (full == 8u && rem > 2u * B3_BLOCK_LEN))) {
        avx512_partial16(in, full, rem, counter, cvs);
    } else {
        const uint8_t *ptrs[ISA_MAX_CVS] = {0};
        for (size_t i = 0; i < full; i++) ptrs[i] = in + i * B3_CHUNK_LEN;
        blake3_servil_hash_many_avx512(ptrs, full, 16u, B3_IV, counter, 1, 0u, (uint8_t)B3_CHUNK_START, (uint8_t)B3_CHUNK_END, cvs);
        if (rem > 0u) {
            isa_chunk_cv(in + full * B3_CHUNK_LEN, rem, counter + (uint64_t)full, cvs + full * B3_OUT_LEN);
        }
    }
    b3_reduce_cvs(cvs, n_cvs, pair_out);
}
"""
)

HASH_BODY_AVX2 = (
    X86_PAD_BLOCK
    + X86_PARTIAL_HELPERS
    + r"""
#define ISA_MAX_CVS 8u
#define ISA_LEAF_MAX_BYTES (8u * B3_CHUNK_LEN)

extern void blake3_servil_sse41_chunk_root(const uint8_t *input, const uint32_t key[8], const uint8_t last[64], uint64_t packed, uint8_t out[32]);
extern void blake3_servil_compress_in_place_sse41(uint32_t cv[8], const uint8_t block[64], uint8_t block_len, uint64_t counter, uint8_t flags);
extern void blake3_servil_hash_many_avx2(const uint8_t *const *inputs, size_t num_inputs, size_t blocks, const uint32_t key[8], uint64_t counter, int increment_counter, uint8_t flags, uint8_t flags_start, uint8_t flags_end, uint8_t *out);

B3_DEFINE_PARTIAL(4, blake3_servil_partial_sse41, avx2_partial4)
B3_DEFINE_PARTIAL(8, blake3_servil_partial_avx2, avx2_partial8)

#define CHUNK_ROOT_FN blake3_servil_sse41_chunk_root
#define COMPRESS_FN blake3_servil_compress_in_place_sse41
#define HASH_MANY_FN blake3_servil_hash_many_avx2
"""
    + HASH_X86_CHUNK_ROOT_TEMPLATE
    + HASH_X86_PAIR_HELPER
    + r"""
static void isa_hash_parents(const uint8_t *const *ptrs, size_t n, uint8_t *out) {
    blake3_servil_hash_many_avx2(ptrs, n, 1u, B3_IV, 0u, 0, (uint8_t)B3_PARENT, 0u, 0u, out);
}

static void b3_reduce_cvs(uint8_t *cvs, size_t n_cvs, uint8_t pair_out[64]);

static void isa_leaf_pair(const uint8_t *in, size_t len, uint64_t counter, uint8_t pair_out[64]) {
    size_t full = len / B3_CHUNK_LEN;
    size_t rem = len % B3_CHUNK_LEN;
    if (full == 1u && rem > B3_BLOCK_LEN) {
        x86_pair_two_chunks(in, rem, counter, pair_out);
        return;
    }
    uint8_t cvs[ISA_MAX_CVS * B3_OUT_LEN];
    size_t n_cvs = full + (rem > 0u ? 1u : 0u);
    if (rem > 0u && full == 3u) {
        avx2_partial4(in, full, rem, counter, cvs);
    } else if (rem > 0u && (full == 6u || full == 7u || (full == 5u && rem > 5u * B3_BLOCK_LEN))) {
        avx2_partial8(in, full, rem, counter, cvs);
    } else {
        const uint8_t *ptrs[ISA_MAX_CVS] = {0};
        for (size_t i = 0; i < full; i++) ptrs[i] = in + i * B3_CHUNK_LEN;
        blake3_servil_hash_many_avx2(ptrs, full, 16u, B3_IV, counter, 1, 0u, (uint8_t)B3_CHUNK_START, (uint8_t)B3_CHUNK_END, cvs);
        if (rem > 0u) {
            isa_chunk_cv(in + full * B3_CHUNK_LEN, rem, counter + (uint64_t)full, cvs + full * B3_OUT_LEN);
        }
    }
    b3_reduce_cvs(cvs, n_cvs, pair_out);
}
"""
)

HASH_BODY_SSE41 = (
    X86_PAD_BLOCK
    + X86_PARTIAL_HELPERS
    + r"""
#define ISA_MAX_CVS 8u
#define ISA_LEAF_MAX_BYTES (8u * B3_CHUNK_LEN)

extern void blake3_servil_sse41_chunk_root(const uint8_t *input, const uint32_t key[8], const uint8_t last[64], uint64_t packed, uint8_t out[32]);
extern void blake3_servil_compress_in_place_sse41(uint32_t cv[8], const uint8_t block[64], uint8_t block_len, uint64_t counter, uint8_t flags);
extern void blake3_servil_hash_many_sse41(const uint8_t *const *inputs, size_t num_inputs, size_t blocks, const uint32_t key[8], uint64_t counter, int increment_counter, uint8_t flags, uint8_t flags_start, uint8_t flags_end, uint8_t *out);

B3_DEFINE_PARTIAL(4, blake3_servil_partial_sse41, sse41_partial4)

#define CHUNK_ROOT_FN blake3_servil_sse41_chunk_root
#define COMPRESS_FN blake3_servil_compress_in_place_sse41
"""
    + HASH_X86_CHUNK_ROOT_TEMPLATE
    + r"""
static void isa_hash_parents(const uint8_t *const *ptrs, size_t n, uint8_t *out) {
    blake3_servil_hash_many_sse41(ptrs, n, 1u, B3_IV, 0u, 0, (uint8_t)B3_PARENT, 0u, 0u, out);
}

static void b3_reduce_cvs(uint8_t *cvs, size_t n_cvs, uint8_t pair_out[64]);

static void isa_leaf_pair(const uint8_t *in, size_t len, uint64_t counter, uint8_t pair_out[64]) {
    size_t full = len / B3_CHUNK_LEN;
    size_t rem = len % B3_CHUNK_LEN;
    uint8_t cvs[ISA_MAX_CVS * B3_OUT_LEN];
    size_t n_cvs = full + (rem > 0u ? 1u : 0u);
    if (rem > 0u && (full == 3u || (full == 1u && rem > 4u * B3_BLOCK_LEN) || (full == 2u && rem > 2u * B3_BLOCK_LEN))) {
        sse41_partial4(in, full, rem, counter, cvs);
    } else {
        const uint8_t *ptrs[ISA_MAX_CVS] = {0};
        for (size_t i = 0; i < full; i++) ptrs[i] = in + i * B3_CHUNK_LEN;
        blake3_servil_hash_many_sse41(ptrs, full, 16u, B3_IV, counter, 1, 0u, (uint8_t)B3_CHUNK_START, (uint8_t)B3_CHUNK_END, cvs);
        if (rem > 0u) {
            isa_chunk_cv(in + full * B3_CHUNK_LEN, rem, counter + (uint64_t)full, cvs + full * B3_OUT_LEN);
        }
    }
    b3_reduce_cvs(cvs, n_cvs, pair_out);
}
"""
)


AARCH64_HASH_BASE = AARCH64_PAD_BLOCK + r"""
typedef void (*b3_hyb_fn)(const uint8_t *const *, uint64_t, const uint32_t *, uint64_t, uint64_t, uint8_t *);
extern void blake3_servil_hybrid_c1u(const uint8_t *input, uint64_t blocks, const uint32_t key[8], uint64_t counter, uint64_t packed_flags, uint8_t out[32], const uint8_t last[64]);
extern void blake3_servil_hybrid_k1u(const uint8_t *const *inputs, uint64_t blocks, const uint32_t key[8], uint64_t counter, uint64_t packed_flags, uint8_t *out);

static inline void aarch64_single_chunk(const uint8_t *in, size_t len, uint64_t counter, uint8_t end_flags, uint8_t out[32]) {
    if (len > 0u && (len % B3_BLOCK_LEN) == 0u) {
        uint64_t blocks = (uint64_t)(len / B3_BLOCK_LEN);
        uint64_t packed = ((uint64_t)B3_CHUNK_START << 8) | ((uint64_t)end_flags << 16) | ((uint64_t)B3_BLOCK_LEN << 24);
        blake3_servil_hybrid_c1u(in, blocks, B3_IV, counter, packed, out, in + (blocks - 1u) * B3_BLOCK_LEN);
    } else {
        CRYPTO_ALIGN(16) uint8_t last[64];
        size_t full = len / B3_BLOCK_LEN;
        size_t tail = len % B3_BLOCK_LEN;
        b3_pad_block_neon(last, in + full * B3_BLOCK_LEN, tail);
        uint64_t blocks = (uint64_t)(full + 1u);
        uint64_t packed = ((uint64_t)B3_CHUNK_START << 8) | ((uint64_t)end_flags << 16) | ((uint64_t)tail << 24);
        blake3_servil_hybrid_c1u(full ? in : last, blocks, B3_IV, counter, packed, out, last);
    }
}

static inline void isa_chunk_root(const uint8_t *in, size_t len, uint8_t out[32]) {
    aarch64_single_chunk(in, len, 0u, (uint8_t)(B3_CHUNK_END | B3_ROOT), out);
}

static void isa_chunk_cv(const uint8_t *in, size_t len, uint64_t counter, uint8_t out[32]) {
    aarch64_single_chunk(in, len, counter, (uint8_t)B3_CHUNK_END, out);
}

static void isa_parent_cv(const uint8_t block[64], uint8_t out[32]) {
    uint64_t packed = (uint64_t)B3_PARENT | ((uint64_t)B3_BLOCK_LEN << 24);
    blake3_servil_hybrid_c1u(block, 1u, B3_IV, 0u, packed, out, block);
}

static void isa_parent_root(const uint8_t block[64], uint8_t out[32]) {
    uint64_t packed = (uint64_t)(B3_PARENT | B3_ROOT) | ((uint64_t)B3_BLOCK_LEN << 24);
    blake3_servil_hybrid_c1u(block, 1u, B3_IV, 0u, packed, out, block);
}

static void aarch64_pair_two_chunks(b3_hyb_fn k2_fn, const uint8_t *in, size_t part_len, uint64_t counter, uint8_t pair_out[64]) {
    size_t paired = (part_len - 1u) / B3_BLOCK_LEN;
    const uint8_t *ptrs[2];
    uint8_t halfway[64];
    ptrs[0] = in;
    ptrs[1] = in + B3_CHUNK_LEN;
    uint64_t packed_pair = ((uint64_t)B3_CHUNK_START << 8) | ((uint64_t)B3_BLOCK_LEN << 24);
    k2_fn(ptrs, (uint64_t)paired, B3_IV, counter, packed_pair, halfway);

    uint32_t cv0[8];
    b3_load_key(cv0, halfway);
    uint64_t packed_rest = ((uint64_t)B3_CHUNK_END << 16) | ((uint64_t)B3_BLOCK_LEN << 24);
    blake3_servil_hybrid_c1u(in + paired * B3_BLOCK_LEN, (uint64_t)(16u - paired), cv0, counter, packed_rest, pair_out, in + B3_CHUNK_LEN - B3_BLOCK_LEN);

    uint32_t cv1[8];
    b3_load_key(cv1, halfway + 32);
    size_t last_len = part_len - paired * B3_BLOCK_LEN;
    const uint8_t *last_src = in + B3_CHUNK_LEN + paired * B3_BLOCK_LEN;
    CRYPTO_ALIGN(16) uint8_t last_buf[64];
    const uint8_t *last_ptr = last_src;
    if (last_len < B3_BLOCK_LEN) {
        b3_pad_block_neon(last_buf, last_src, last_len);
        last_ptr = last_buf;
    }
    uint64_t packed_last = ((uint64_t)B3_CHUNK_END << 16) | ((uint64_t)last_len << 24);
    blake3_servil_hybrid_c1u(last_ptr, 1u, cv1, counter + 1u, packed_last, pair_out + 32, last_ptr);
}
"""

HASH_BODY_NEON = AARCH64_HASH_BASE + r"""
#define ISA_MAX_CVS 8u
#define ISA_LEAF_MAX_BYTES (8u * B3_CHUNK_LEN)

extern void blake3_servil_hybrid_kn2(const uint8_t *const *, uint64_t, const uint32_t *, uint64_t, uint64_t, uint8_t *);
extern void blake3_servil_hybrid_kn4(const uint8_t *const *, uint64_t, const uint32_t *, uint64_t, uint64_t, uint8_t *);
extern void blake3_servil_hybrid_kn5(const uint8_t *const *, uint64_t, const uint32_t *, uint64_t, uint64_t, uint8_t *);
extern void blake3_servil_hybrid_kn6(const uint8_t *const *, uint64_t, const uint32_t *, uint64_t, uint64_t, uint8_t *);
extern void blake3_servil_hybrid_pn2(const uint8_t *const *, uint64_t, const uint32_t *, uint64_t, uint64_t, uint8_t *);
extern void blake3_servil_hybrid_pn4(const uint8_t *const *, uint64_t, const uint32_t *, uint64_t, uint64_t, uint8_t *);

static void neon_run_plan(const uint8_t *const *ptrs, size_t n, uint64_t blocks, uint64_t counter, int inc, uint64_t packed, uint8_t *out, b3_hyb_fn const table[7]) {
    static const uint8_t plans[8][2] = {
        {0,0},{1,0},{2,0},{2,1},{4,0},{5,0},{6,0},{6,1}
    };
    size_t done = 0;
    for (int s = 0; s < 2 && plans[n][s] != 0u; s++) {
        size_t k = plans[n][s];
        table[k](ptrs + done, blocks, B3_IV, inc ? (counter + done) : counter, packed, out + done * B3_OUT_LEN);
        done += k;
    }
}

static void isa_hash_parents(const uint8_t *const *ptrs, size_t n, uint8_t *out) {
    static const b3_hyb_fn pk[7] = {
        0, blake3_servil_hybrid_k1u, blake3_servil_hybrid_pn2, 0, blake3_servil_hybrid_pn4, 0, 0
    };
    uint64_t packed = (uint64_t)B3_PARENT | ((uint64_t)B3_BLOCK_LEN << 24);
    neon_run_plan(ptrs, n, 1u, 0u, 0, packed, out, pk);
}

static void b3_reduce_cvs(uint8_t *cvs, size_t n_cvs, uint8_t pair_out[64]);

static void isa_leaf_pair(const uint8_t *in, size_t len, uint64_t counter, uint8_t pair_out[64]) {
    size_t full = len / B3_CHUNK_LEN;
    size_t rem = len % B3_CHUNK_LEN;
    if (full == 1u && rem > B3_BLOCK_LEN) {
        aarch64_pair_two_chunks(blake3_servil_hybrid_kn2, in, rem, counter, pair_out);
        return;
    }
    static const b3_hyb_fn ck[7] = {
        0, blake3_servil_hybrid_k1u, blake3_servil_hybrid_kn2, 0, blake3_servil_hybrid_kn4,
        blake3_servil_hybrid_kn5, blake3_servil_hybrid_kn6
    };
    uint8_t cvs[ISA_MAX_CVS * B3_OUT_LEN];
    const uint8_t *ptrs[ISA_MAX_CVS] = {0};
    for (size_t i = 0; i < full; i++) ptrs[i] = in + i * B3_CHUNK_LEN;
    uint64_t packed = ((uint64_t)B3_CHUNK_START << 8) | ((uint64_t)B3_CHUNK_END << 16) | ((uint64_t)B3_BLOCK_LEN << 24);
    neon_run_plan(ptrs, full, 16u, counter, 1, packed, cvs, ck);
    size_t n_cvs = full;
    if (rem > 0u) {
        isa_chunk_cv(in + full * B3_CHUNK_LEN, rem, counter + (uint64_t)full, cvs + full * B3_OUT_LEN);
        n_cvs++;
    }
    b3_reduce_cvs(cvs, n_cvs, pair_out);
}
"""

HASH_BODY_NEON_SHA3 = AARCH64_HASH_BASE + r"""
#define ISA_MAX_CVS 8u
#define ISA_LEAF_MAX_BYTES (8u * B3_CHUNK_LEN)

typedef void (*b3_hyb_qfn)(const uint8_t *const *, uint64_t, const uint32_t *, uint64_t, uint64_t, uint8_t *, uint64_t);
extern void blake3_servil_hybrid_k2(const uint8_t *const *, uint64_t, const uint32_t *, uint64_t, uint64_t, uint8_t *);
extern void blake3_servil_hybrid_k3(const uint8_t *const *, uint64_t, const uint32_t *, uint64_t, uint64_t, uint8_t *);
extern void blake3_servil_hybrid_kn4(const uint8_t *const *, uint64_t, const uint32_t *, uint64_t, uint64_t, uint8_t *);
extern void blake3_servil_hybrid_kn5(const uint8_t *const *, uint64_t, const uint32_t *, uint64_t, uint64_t, uint8_t *);
extern void blake3_servil_hybrid_q2(const uint8_t *const *, uint64_t, const uint32_t *, uint64_t, uint64_t, uint8_t *, uint64_t);
extern void blake3_servil_hybrid_p2(const uint8_t *const *, uint64_t, const uint32_t *, uint64_t, uint64_t, uint8_t *);
extern void blake3_servil_hybrid_p3(const uint8_t *const *, uint64_t, const uint32_t *, uint64_t, uint64_t, uint8_t *);
extern void blake3_servil_hybrid_p4(const uint8_t *const *, uint64_t, const uint32_t *, uint64_t, uint64_t, uint8_t *);

static void aarch64_run_q(b3_hyb_qfn qfn, const uint8_t *in, size_t whole, size_t rem, uint64_t counter, uint8_t *out) {
    size_t blocks = (rem + B3_BLOCK_LEN - 1u) / B3_BLOCK_LEN;
    size_t last_len = rem - (blocks - 1u) * B3_BLOCK_LEN;
    uint8_t padded[B3_CHUNK_LEN];
    const uint8_t *part_src = in + whole * B3_CHUNK_LEN;
    const uint8_t *part_ptr = part_src;
    if (last_len < B3_BLOCK_LEN) {
        b3_copy(padded, part_src, rem);
        b3_zero(padded + rem, blocks * B3_BLOCK_LEN - rem);
        part_ptr = padded;
    }
    const uint8_t *ptrs[8];
    for (size_t i = 0; i < whole; i++) ptrs[i] = in + i * B3_CHUNK_LEN;
    ptrs[whole] = part_ptr;
    uint64_t packed = ((uint64_t)B3_CHUNK_START << 8) | ((uint64_t)B3_CHUNK_END << 16) | ((uint64_t)B3_BLOCK_LEN << 24);
    uint64_t partial_arg = (uint64_t)blocks | ((uint64_t)last_len << 8);
    qfn(ptrs, 16u, B3_IV, counter, packed, out, partial_arg);
}

static void isa_hash_parents(const uint8_t *const *ptrs, size_t n, uint8_t *out) {
    static const b3_hyb_fn pk[5] = {
        0, blake3_servil_hybrid_k1u, blake3_servil_hybrid_p2, blake3_servil_hybrid_p3, blake3_servil_hybrid_p4
    };
    uint64_t packed = (uint64_t)B3_PARENT | ((uint64_t)B3_BLOCK_LEN << 24);
    pk[n](ptrs, 1u, B3_IV, 0u, packed, out);
}

static void b3_reduce_cvs(uint8_t *cvs, size_t n_cvs, uint8_t pair_out[64]);

static void isa_leaf_pair(const uint8_t *in, size_t len, uint64_t counter, uint8_t pair_out[64]) {
    size_t full = len / B3_CHUNK_LEN;
    size_t rem = len % B3_CHUNK_LEN;
    if (full == 1u && rem > B3_BLOCK_LEN) {
        aarch64_pair_two_chunks(blake3_servil_hybrid_k2, in, rem, counter, pair_out);
        return;
    }
    uint8_t cvs[ISA_MAX_CVS * B3_OUT_LEN];
    size_t n_cvs = full + (rem > 0u ? 1u : 0u);
    if (rem > 0u && full == 2u) {
        aarch64_run_q(blake3_servil_hybrid_q2, in, 2u, rem, counter, cvs);
    } else {
        static const b3_hyb_fn ck[6] = {
            0, blake3_servil_hybrid_k1u, blake3_servil_hybrid_k2, blake3_servil_hybrid_k3,
            blake3_servil_hybrid_kn4, blake3_servil_hybrid_kn5
        };
        static const uint8_t plans[8][2] = {
            {0,0},{1,0},{2,0},{3,0},{4,0},{5,0},{3,3},{5,2}
        };
        const uint8_t *ptrs[ISA_MAX_CVS] = {0};
        for (size_t i = 0; i < full; i++) ptrs[i] = in + i * B3_CHUNK_LEN;
        uint64_t packed = ((uint64_t)B3_CHUNK_START << 8) | ((uint64_t)B3_CHUNK_END << 16) | ((uint64_t)B3_BLOCK_LEN << 24);
        size_t done = 0;
        for (int s = 0; s < 2 && plans[full][s] != 0u; s++) {
            size_t k = plans[full][s];
            ck[k](ptrs + done, 16u, B3_IV, counter + done, packed, cvs + done * B3_OUT_LEN);
            done += k;
        }
        if (rem > 0u) {
            isa_chunk_cv(in + full * B3_CHUNK_LEN, rem, counter + (uint64_t)full, cvs + full * B3_OUT_LEN);
        }
    }
    b3_reduce_cvs(cvs, n_cvs, pair_out);
}
"""

HASH_BODY_NEON_SHA3_WIDE = AARCH64_HASH_BASE + r"""
#define ISA_MAX_CVS 8u
#define ISA_LEAF_MAX_BYTES (8u * B3_CHUNK_LEN)

typedef void (*b3_hyb_qfn)(const uint8_t *const *, uint64_t, const uint32_t *, uint64_t, uint64_t, uint8_t *, uint64_t);
extern void blake3_servil_hybrid_k2(const uint8_t *const *, uint64_t, const uint32_t *, uint64_t, uint64_t, uint8_t *);
extern void blake3_servil_hybrid_k3(const uint8_t *const *, uint64_t, const uint32_t *, uint64_t, uint64_t, uint8_t *);
extern void blake3_servil_hybrid_k4(const uint8_t *const *, uint64_t, const uint32_t *, uint64_t, uint64_t, uint8_t *);
extern void blake3_servil_hybrid_k5(const uint8_t *const *, uint64_t, const uint32_t *, uint64_t, uint64_t, uint8_t *);
extern void blake3_servil_hybrid_k6(const uint8_t *const *, uint64_t, const uint32_t *, uint64_t, uint64_t, uint8_t *);
extern void blake3_servil_hybrid_k7(const uint8_t *const *, uint64_t, const uint32_t *, uint64_t, uint64_t, uint8_t *);
extern void blake3_servil_hybrid_q2(const uint8_t *const *, uint64_t, const uint32_t *, uint64_t, uint64_t, uint8_t *, uint64_t);
extern void blake3_servil_hybrid_q3(const uint8_t *const *, uint64_t, const uint32_t *, uint64_t, uint64_t, uint8_t *, uint64_t);
extern void blake3_servil_hybrid_q4(const uint8_t *const *, uint64_t, const uint32_t *, uint64_t, uint64_t, uint8_t *, uint64_t);
extern void blake3_servil_hybrid_q5(const uint8_t *const *, uint64_t, const uint32_t *, uint64_t, uint64_t, uint8_t *, uint64_t);
extern void blake3_servil_hybrid_q6(const uint8_t *const *, uint64_t, const uint32_t *, uint64_t, uint64_t, uint8_t *, uint64_t);
extern void blake3_servil_hybrid_q7(const uint8_t *const *, uint64_t, const uint32_t *, uint64_t, uint64_t, uint8_t *, uint64_t);
extern void blake3_servil_hybrid_p2(const uint8_t *const *, uint64_t, const uint32_t *, uint64_t, uint64_t, uint8_t *);
extern void blake3_servil_hybrid_p3(const uint8_t *const *, uint64_t, const uint32_t *, uint64_t, uint64_t, uint8_t *);
extern void blake3_servil_hybrid_p4(const uint8_t *const *, uint64_t, const uint32_t *, uint64_t, uint64_t, uint8_t *);

static void aarch64_run_q(b3_hyb_qfn qfn, const uint8_t *in, size_t whole, size_t rem, uint64_t counter, uint8_t *out) {
    size_t blocks = (rem + B3_BLOCK_LEN - 1u) / B3_BLOCK_LEN;
    size_t last_len = rem - (blocks - 1u) * B3_BLOCK_LEN;
    uint8_t padded[B3_CHUNK_LEN];
    const uint8_t *part_src = in + whole * B3_CHUNK_LEN;
    const uint8_t *part_ptr = part_src;
    if (last_len < B3_BLOCK_LEN) {
        b3_copy(padded, part_src, rem);
        b3_zero(padded + rem, blocks * B3_BLOCK_LEN - rem);
        part_ptr = padded;
    }
    const uint8_t *ptrs[8];
    for (size_t i = 0; i < whole; i++) ptrs[i] = in + i * B3_CHUNK_LEN;
    ptrs[whole] = part_ptr;
    uint64_t packed = ((uint64_t)B3_CHUNK_START << 8) | ((uint64_t)B3_CHUNK_END << 16) | ((uint64_t)B3_BLOCK_LEN << 24);
    uint64_t partial_arg = (uint64_t)blocks | ((uint64_t)last_len << 8);
    qfn(ptrs, 16u, B3_IV, counter, packed, out, partial_arg);
}

static void isa_hash_parents(const uint8_t *const *ptrs, size_t n, uint8_t *out) {
    static const b3_hyb_fn pk[5] = {
        0, blake3_servil_hybrid_k1u, blake3_servil_hybrid_p2, blake3_servil_hybrid_p3, blake3_servil_hybrid_p4
    };
    uint64_t packed = (uint64_t)B3_PARENT | ((uint64_t)B3_BLOCK_LEN << 24);
    pk[n](ptrs, 1u, B3_IV, 0u, packed, out);
}

static void b3_reduce_cvs(uint8_t *cvs, size_t n_cvs, uint8_t pair_out[64]);

static void isa_leaf_pair(const uint8_t *in, size_t len, uint64_t counter, uint8_t pair_out[64]) {
    size_t full = len / B3_CHUNK_LEN;
    size_t rem = len % B3_CHUNK_LEN;
    if (full == 1u && rem > B3_BLOCK_LEN) {
        aarch64_pair_two_chunks(blake3_servil_hybrid_k2, in, rem, counter, pair_out);
        return;
    }
    uint8_t cvs[ISA_MAX_CVS * B3_OUT_LEN];
    size_t n_cvs = full + (rem > 0u ? 1u : 0u);
    if (rem > 0u && full >= 2u && full <= 7u) {
        static const b3_hyb_qfn qk[8] = {
            0, 0, blake3_servil_hybrid_q2, blake3_servil_hybrid_q3, blake3_servil_hybrid_q4,
            blake3_servil_hybrid_q5, blake3_servil_hybrid_q6, blake3_servil_hybrid_q7
        };
        aarch64_run_q(qk[full], in, full, rem, counter, cvs);
    } else {
        static const b3_hyb_fn ck[8] = {
            0, blake3_servil_hybrid_k1u, blake3_servil_hybrid_k2, blake3_servil_hybrid_k3,
            blake3_servil_hybrid_k4, blake3_servil_hybrid_k5, blake3_servil_hybrid_k6,
            blake3_servil_hybrid_k7
        };
        const uint8_t *ptrs[ISA_MAX_CVS] = {0};
        for (size_t i = 0; i < full; i++) ptrs[i] = in + i * B3_CHUNK_LEN;
        uint64_t packed = ((uint64_t)B3_CHUNK_START << 8) | ((uint64_t)B3_CHUNK_END << 16) | ((uint64_t)B3_BLOCK_LEN << 24);
        ck[full](ptrs, 16u, B3_IV, counter, packed, cvs);
        if (rem > 0u) {
            isa_chunk_cv(in + full * B3_CHUNK_LEN, rem, counter + (uint64_t)full, cvs + full * B3_OUT_LEN);
        }
    }
    b3_reduce_cvs(cvs, n_cvs, pair_out);
}
"""

HASH_BODY_RISCV64 = r"""
#define ISA_MAX_CVS 8u
#define ISA_LEAF_MAX_BYTES (8u * B3_CHUNK_LEN)

extern void blake3_servil_compress16_riscv64(const uint32_t cv[8], const uint8_t block[64], uint8_t block_len, uint64_t counter, uint8_t flags, uint32_t out[16]);

static void rv_compress_cv(uint32_t cv[8], const uint8_t block[64], uint8_t block_len, uint64_t counter, uint8_t flags) {
    uint32_t state[16];
    blake3_servil_compress16_riscv64(cv, block, block_len, counter, flags, state);
    for (size_t i = 0; i < 8u; i++) cv[i] = state[i];
}

static void rv_chunk(const uint8_t *in, size_t len, uint64_t counter, uint8_t end_flags, uint8_t out[32]) {
    uint32_t cv[8];
    for (size_t i = 0; i < 8u; i++) cv[i] = B3_IV[i];
    size_t pos = 0;
    uint8_t start_flag = B3_CHUNK_START;
    while (len - pos > B3_BLOCK_LEN) {
        rv_compress_cv(cv, in + pos, (uint8_t)B3_BLOCK_LEN, counter, start_flag);
        start_flag = 0;
        pos += B3_BLOCK_LEN;
    }
    uint8_t last[64];
    size_t rem = len - pos;
    b3_zero(last, 64u);
    b3_copy(last, in + pos, rem);
    rv_compress_cv(cv, last, (uint8_t)rem, counter, (uint8_t)(start_flag | end_flags));
    b3_store_cv(out, cv);
}

static void isa_chunk_root(const uint8_t *in, size_t len, uint8_t out[32]) {
    rv_chunk(in, len, 0u, (uint8_t)(B3_CHUNK_END | B3_ROOT), out);
}

static void isa_chunk_cv(const uint8_t *in, size_t len, uint64_t counter, uint8_t out[32]) {
    rv_chunk(in, len, counter, (uint8_t)B3_CHUNK_END, out);
}

static void isa_parent_cv(const uint8_t block[64], uint8_t out[32]) {
    uint32_t cv[8];
    for (size_t j = 0; j < 8u; j++) cv[j] = B3_IV[j];
    rv_compress_cv(cv, block, (uint8_t)B3_BLOCK_LEN, 0u, (uint8_t)B3_PARENT);
    b3_store_cv(out, cv);
}

static void isa_parent_root(const uint8_t block[64], uint8_t out[32]) {
    uint32_t cv[8];
    for (size_t j = 0; j < 8u; j++) cv[j] = B3_IV[j];
    rv_compress_cv(cv, block, (uint8_t)B3_BLOCK_LEN, 0u, (uint8_t)(B3_PARENT | B3_ROOT));
    b3_store_cv(out, cv);
}

static void isa_hash_parents(const uint8_t *const *ptrs, size_t n, uint8_t *out) {
    for (size_t i = 0; i < n; i++) isa_parent_cv(ptrs[i], out + i * B3_OUT_LEN);
}

static void b3_reduce_cvs(uint8_t *cvs, size_t n_cvs, uint8_t pair_out[64]);

static void isa_leaf_pair(const uint8_t *in, size_t len, uint64_t counter, uint8_t pair_out[64]) {
    size_t full = len / B3_CHUNK_LEN;
    size_t rem = len % B3_CHUNK_LEN;
    uint8_t cvs[ISA_MAX_CVS * B3_OUT_LEN];
    for (size_t i = 0; i < full; i++) isa_chunk_cv(in + i * B3_CHUNK_LEN, B3_CHUNK_LEN, counter + (uint64_t)i, cvs + i * B3_OUT_LEN);
    size_t n_cvs = full;
    if (rem > 0u) {
        isa_chunk_cv(in + full * B3_CHUNK_LEN, rem, counter + (uint64_t)full, cvs + full * B3_OUT_LEN);
        n_cvs++;
    }
    b3_reduce_cvs(cvs, n_cvs, pair_out);
}
"""

HASH_BODY_REF = REF_COMPRESS + r"""
#define ISA_MAX_CVS 8u
#define ISA_LEAF_MAX_BYTES (8u * B3_CHUNK_LEN)

static void isa_chunk_root(const uint8_t *in, size_t len, uint8_t out[32]) {
    b3_ref_chunk(in, len, B3_IV, 0u, (uint8_t)(B3_CHUNK_END | B3_ROOT), out);
}

static void isa_chunk_cv(const uint8_t *in, size_t len, uint64_t counter, uint8_t out[32]) {
    b3_ref_chunk(in, len, B3_IV, counter, (uint8_t)B3_CHUNK_END, out);
}

static void isa_parent_cv(const uint8_t block[64], uint8_t out[32]) {
    uint32_t cv[8];
    for (size_t j = 0; j < 8u; j++) cv[j] = B3_IV[j];
    b3_ref_compress_cv(cv, block, (uint8_t)B3_BLOCK_LEN, 0u, (uint8_t)B3_PARENT);
    b3_store_cv(out, cv);
}

static void isa_parent_root(const uint8_t block[64], uint8_t out[32]) {
    uint32_t cv[8];
    for (size_t j = 0; j < 8u; j++) cv[j] = B3_IV[j];
    b3_ref_compress_cv(cv, block, (uint8_t)B3_BLOCK_LEN, 0u, (uint8_t)(B3_PARENT | B3_ROOT));
    b3_store_cv(out, cv);
}

static void isa_hash_parents(const uint8_t *const *ptrs, size_t n, uint8_t *out) {
    for (size_t i = 0; i < n; i++) isa_parent_cv(ptrs[i], out + i * B3_OUT_LEN);
}

static void b3_reduce_cvs(uint8_t *cvs, size_t n_cvs, uint8_t pair_out[64]);

static void isa_leaf_pair(const uint8_t *in, size_t len, uint64_t counter, uint8_t pair_out[64]) {
    size_t full = len / B3_CHUNK_LEN;
    size_t rem = len % B3_CHUNK_LEN;
    uint8_t cvs[ISA_MAX_CVS * B3_OUT_LEN];
    for (size_t i = 0; i < full; i++) isa_chunk_cv(in + i * B3_CHUNK_LEN, B3_CHUNK_LEN, counter + (uint64_t)i, cvs + i * B3_OUT_LEN);
    size_t n_cvs = full;
    if (rem > 0u) {
        isa_chunk_cv(in + full * B3_CHUNK_LEN, rem, counter + (uint64_t)full, cvs + full * B3_OUT_LEN);
        n_cvs++;
    }
    b3_reduce_cvs(cvs, n_cvs, pair_out);
}
"""


# ---------------------------------------------------------------------------
# Target definitions & exporter
# ---------------------------------------------------------------------------

CORE_PRIMITIVES: list[tuple[str, int]] = [
    ("blake3subtree8", 8),
    ("blake3subtree16", 16),
    ("blake3subtree32", 32),
]

CORE_IMPLS = {
    "servil_avx512": {
        "arch": "amd64",
        "sizes": (8, 16, 32),
        "desc": "BLAKE3-Servil subtree core, x86-64 AVX-512F+VL (32-way k32 + 16-way p16 / 16-way / 8-way)",
        "asm": lambda n: (
            ["c/blake3_avx512_x86-64_unix.S", "c/blake3_avx512_32.S"]
            if n == 32
            else ["c/blake3_avx512_x86-64_unix.S"]
        ),
        "body": make_core_avx512,
    },
    "servil_avx2": {
        "arch": "amd64",
        "sizes": (8, 16, 32),
        "desc": "BLAKE3-Servil subtree core, x86-64 AVX2 (8-way)",
        "asm": lambda _n: ["c/blake3_avx2_x86-64_unix.S"],
        "body": lambda n: make_core_x86_many(n, "blake3_servil_hash_many_avx2"),
    },
    "servil_sse41": {
        "arch": "amd64",
        "sizes": (8, 16, 32),
        "desc": "BLAKE3-Servil subtree core, x86-64 SSE4.1 (4-way)",
        "asm": lambda _n: ["c/blake3_sse41_x86-64_unix.S"],
        "body": lambda n: make_core_x86_many(n, "blake3_servil_hash_many_sse41"),
    },
    "servil_sme2": {
        "arch": "aarch64",
        "sizes": (16, 32),
        "desc": "BLAKE3-Servil subtree core, AArch64 FEAT_SME2 (512-bit SVL 16-way chunks & parents)",
        "asm": lambda _n: ["c/blake3_sme2_aarch64.S", "c/blake3_neon_hybrid_aarch64.S"],
        "body": lambda n: make_core_aarch64(n, "sme2"),
    },
    "servil_neon_sha3_wide": {
        "arch": "aarch64",
        "sizes": (8, 16, 32),
        "desc": "BLAKE3-Servil subtree core, AArch64 NEON + FEAT_SHA3 wide hybrid plans (k8/k10)",
        "asm": lambda _n: ["c/blake3_neon_hybrid_aarch64.S"],
        "body": lambda n: make_core_aarch64(n, "neon_sha3_wide"),
    },
    "servil_neon_sha3": {
        "arch": "aarch64",
        "sizes": (8, 16, 32),
        "desc": "BLAKE3-Servil subtree core, AArch64 NEON + FEAT_SHA3 quad+pair hybrid plans (kn5/k3)",
        "asm": lambda _n: ["c/blake3_neon_hybrid_aarch64.S"],
        "body": lambda n: make_core_aarch64(n, "neon_sha3"),
    },
    "servil_neon": {
        "arch": "aarch64",
        "sizes": (8, 16, 32),
        "desc": "BLAKE3-Servil subtree core, AArch64 plain NEON (no FEAT_SHA3 required)",
        "asm": lambda _n: ["c/blake3_neon_hybrid_aarch64.S"],
        "body": lambda n: make_core_aarch64(n, "neon"),
    },
    "servil_riscv64": {
        "arch": "riscv64",
        "sizes": (8, 16, 32),
        "desc": "BLAKE3-Servil subtree core, RISC-V 64-bit RV64I scalar assembly",
        "asm": lambda _n: ["c/blake3_scalar_riscv64.S"],
        "body": make_core_riscv64,
    },
    "servil_ref": {
        "arch": None,
        "sizes": (8, 16, 32),
        "desc": "BLAKE3-Servil subtree core, portable C99 reference",
        "asm": lambda _n: [],
        "body": make_core_ref,
    },
}

HASH_IMPLS = {
    "servil_avx512": {
        "arch": "amd64",
        "desc": "BLAKE3-Servil, x86-64 AVX-512F+VL (zero-stack chunk_root, pair & partial kernels, crypto_core subtrees)",
        "asm": [
            "c/blake3_avx512_x86-64_unix.S",
            "c/blake3_chunk_root_x86-64_unix.S",
            "c/blake3_partial_x86-64_unix.S",
        ],
        "body": HASH_BODY_AVX512,
    },
    "servil_avx2": {
        "arch": "amd64",
        "desc": "BLAKE3-Servil, x86-64 AVX2 + SSE4.1 (zero-stack chunk_root, pair & partial kernels, crypto_core subtrees)",
        "asm": [
            "c/blake3_avx2_x86-64_unix.S",
            "c/blake3_sse41_x86-64_unix.S",
            "c/blake3_chunk_root_x86-64_unix.S",
            "c/blake3_partial_x86-64_unix.S",
        ],
        "body": HASH_BODY_AVX2,
    },
    "servil_sse41": {
        "arch": "amd64",
        "desc": "BLAKE3-Servil, x86-64 SSE4.1 (zero-stack chunk_root, 4-lane partial kernel, crypto_core subtrees)",
        "asm": [
            "c/blake3_sse41_x86-64_unix.S",
            "c/blake3_chunk_root_x86-64_unix.S",
            "c/blake3_partial_x86-64_unix.S",
        ],
        "body": HASH_BODY_SSE41,
    },
    "servil_neon_sha3_wide": {
        "arch": "aarch64",
        "desc": "BLAKE3-Servil, AArch64 NEON + FEAT_SHA3 wide hybrid plans (k2+c1, q2..q7, crypto_core subtrees)",
        "asm": ["c/blake3_neon_hybrid_aarch64.S"],
        "body": HASH_BODY_NEON_SHA3_WIDE,
    },
    "servil_neon_sha3": {
        "arch": "aarch64",
        "desc": "BLAKE3-Servil, AArch64 NEON + FEAT_SHA3 (k2+c1, q2, kn5/k3, crypto_core subtrees)",
        "asm": ["c/blake3_neon_hybrid_aarch64.S"],
        "body": HASH_BODY_NEON_SHA3,
    },
    "servil_neon": {
        "arch": "aarch64",
        "desc": "BLAKE3-Servil, AArch64 plain NEON without FEAT_SHA3 (kn2+c1, crypto_core subtrees)",
        "asm": ["c/blake3_neon_hybrid_aarch64.S"],
        "body": HASH_BODY_NEON,
    },
    "servil_riscv64": {
        "arch": "riscv64",
        "desc": "BLAKE3-Servil, RISC-V 64-bit RV64I scalar assembly + crypto_core subtrees",
        "asm": ["c/blake3_scalar_riscv64.S"],
        "body": HASH_BODY_RISCV64,
    },
    "servil_ref": {
        "arch": None,
        "desc": "BLAKE3-Servil, portable C99 reference + crypto_core subtrees",
        "asm": [],
        "body": HASH_BODY_REF,
    },
}

GLOBAL_SYM_RE = re.compile(r"^\s*\.(?:globl|global)\s+(_?blake3_servil_[A-Za-z0-9_]+)\s*$", re.MULTILINE)


def git_rev() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def write_namespaced_asm(dst_dir: Path, asm_rels: list[str]) -> None:
    base_syms: set[str] = set()
    asm_texts: list[tuple[str, str]] = []
    for rel in asm_rels:
        src = ROOT / rel
        if not src.is_file():
            raise FileNotFoundError(f"Missing assembly kernel: {src}")
        text = src.read_text(encoding="utf-8")
        for m in GLOBAL_SYM_RE.finditer(text):
            sym = m.group(1)
            base_syms.add(sym[1:] if sym.startswith("_") else sym)
        asm_texts.append((src.name, text))

    ns_lines = [
        "#ifndef B3_SUPERCOP_NAMESPACE_H",
        "#define B3_SUPERCOP_NAMESPACE_H",
        "#ifdef SUPERCOP",
    ]
    for sym in sorted(base_syms):
        ns_lines.append(f"#define {sym} CRYPTO_NAMESPACE({sym})")
        ns_lines.append(f"#define _{sym} _CRYPTO_NAMESPACE({sym})")
    ns_lines.extend(["#endif", "#endif", ""])
    (dst_dir / "namespace.h").write_text("\n".join(ns_lines), encoding="utf-8")

    for name, text in asm_texts:
        (dst_dir / name).write_text('#include "namespace.h"\n' + text, encoding="utf-8")


def write_impl_metadata(dst: Path, desc: str, arch: str | None, rev: str, kind: str, name: str) -> None:
    if arch:
        (dst / "architectures").write_text(arch + "\n", encoding="utf-8")
    (dst / "description").write_text(desc + "\n", encoding="utf-8")
    (dst / "implementors").write_text(IMPLEMENTORS_TEXT, encoding="utf-8")
    readme = (
        f"BLAKE3-Servil SUPERCOP {kind}: {name}\n"
        f"Description: {desc}\n"
        f"Source: https://github.com/servil-software-factory/BLAKE3 @ {rev}\n"
        f"Properties: pure C99 + Z3-proved GNU assembly; zero Rust, zero Cargo, zero dispatchers, zero IFUNC, zero constructors, zero syscalls (SECCOMP_MODE_STRICT safe).\n"
        f"License: {LICENSE_NOTE}\n"
    )
    (dst / "README").write_text(readme, encoding="utf-8")


def export_all(out_dir: Path, selected: list[str] | None = None, rev: str | None = None) -> None:
    rev = rev or git_rev()
    for top in ("crypto_core", "crypto_hash"):
        p = out_dir / top
        if p.exists():
            shutil.rmtree(p)

    core_names = selected or list(CORE_IMPLS.keys())
    hash_names = [n for n in (selected or list(HASH_IMPLS.keys())) if n in HASH_IMPLS]

    for prim, n_chunks in CORE_PRIMITIVES:
        pdir = out_dir / "crypto_core" / prim
        pdir.mkdir(parents=True, exist_ok=True)
        (pdir / "description").write_text(
            f"BLAKE3 {n_chunks}-chunk ({n_chunks} KiB) Merkle subtree core returning left||right 64-byte parent block\n",
            encoding="utf-8",
        )
        (pdir / "designers").write_text(DESIGNERS_TEXT, encoding="utf-8")
        (pdir / "used").write_text("", encoding="utf-8")
        cs = CORE_CHECKSUMS.get(prim)
        if cs is not None:
            (pdir / "checksumsmall").write_text(cs[0] + "\n", encoding="utf-8")
            (pdir / "checksumbig").write_text(cs[1] + "\n", encoding="utf-8")

        for name in core_names:
            cfg = CORE_IMPLS[name]
            if n_chunks not in cfg["sizes"]:
                continue
            dst = pdir / name
            dst.mkdir(parents=True, exist_ok=True)
            (dst / "api.h").write_text(
                f"#define CRYPTO_OUTPUTBYTES 64\n"
                f"#define CRYPTO_INPUTBYTES {n_chunks * 1024}\n"
                f"#define CRYPTO_KEYBYTES 32\n"
                f"#define CRYPTO_CONSTBYTES 8\n",
                encoding="utf-8",
            )
            (dst / "core.c").write_text(cfg["body"](n_chunks), encoding="utf-8")
            write_namespaced_asm(dst, cfg["asm"](n_chunks))
            write_impl_metadata(dst, cfg["desc"], cfg["arch"], rev, f"crypto_core/{prim}", name)

    hbase = out_dir / "crypto_hash" / "blake3"
    hbase.mkdir(parents=True, exist_ok=True)
    for name in hash_names:
        cfg = HASH_IMPLS[name]
        dst = hbase / name
        dst.mkdir(parents=True, exist_ok=True)
        (dst / "api.h").write_text("#define CRYPTO_BYTES 32\n", encoding="utf-8")
        (dst / "hash.c").write_text(HASH_HEADER + cfg["body"] + HASH_TREE_TAIL, encoding="utf-8")
        write_namespaced_asm(dst, cfg["asm"])
        write_impl_metadata(dst, cfg["desc"], cfg["arch"], rev, "crypto_hash/blake3", name)

    print(
        f"Exported 3 crypto_core primitives ({len(core_names)} impl families) + "
        f"{len(hash_names)} crypto_hash/blake3 impls from BLAKE3@{rev[:12]} -> {out_dir}"
    )


def write_reproducible_tarball(out_dir: Path, tar_path: Path) -> str:
    """Write a deterministic USTAR tar.gz containing ONLY crypto_core/ and crypto_hash/."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.USTAR_FORMAT) as tf:
        files: list[Path] = []
        for top in ("crypto_core", "crypto_hash"):
            root_sub = out_dir / top
            if root_sub.exists():
                files.extend(p for p in root_sub.rglob("*") if p.is_file())
        for f in sorted(files):
            rel = f.relative_to(out_dir).as_posix()
            data = f.read_bytes()
            ti = tarfile.TarInfo(name=rel)
            ti.size = len(data)
            ti.mtime = 0
            ti.uid = 0
            ti.gid = 0
            ti.uname = ""
            ti.gname = ""
            ti.mode = 0o644
            tf.addfile(ti, io.BytesIO(data))
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    with tar_path.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
            gz.write(buf.getvalue())
    sha = hashlib.sha256(tar_path.read_bytes()).hexdigest()
    print(f"Wrote deterministic SUPERCOP tarball -> {tar_path} (SHA-256 {sha})")
    return sha


# ---------------------------------------------------------------------------
# Verification harness (binary hygiene + SECCOMP_MODE_STRICT + reference KATs)
# ---------------------------------------------------------------------------

CORE_HARNESS_C = r"""
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include "crypto_core.h"
#if defined(__linux__)
#include <sys/prctl.h>
#include <linux/seccomp.h>
#include <unistd.h>
#include <sys/syscall.h>
#endif

static void write_hex(const uint8_t *buf, size_t n) {
    static const char hex[] = "0123456789abcdef";
    char line[140];
    int p = 0;
    for (size_t i = 0; i < n; i++) {
        line[p++] = hex[buf[i] >> 4];
        line[p++] = hex[buf[i] & 0xF];
    }
    line[p++] = '\n';
#if defined(__linux__)
    if (write(1, line, (size_t)p) != p) syscall(SYS_exit, 5);
#else
    fwrite(line, 1, (size_t)p, stdout);
#endif
}

int main(void) {
    const size_t nlen = CRYPTO_INPUTBYTES;
    uint8_t *in = (uint8_t *)malloc(nlen);
    uint8_t *in2 = (uint8_t *)malloc(nlen);
    if (!in || !in2) return 2;
    for (size_t i = 0; i < nlen; i++) in[i] = (uint8_t)((i * 37u + 13u) % 251u);

    uint8_t keys[2][32];
    static const uint8_t iv_bytes[32] = {
        0x67,0xE6,0x09,0x6A,0x85,0xAE,0x67,0xBB,0x72,0xF3,0x6E,0x3C,0x3A,0xF5,0x4F,0xA5,
        0x7F,0x52,0x0E,0x51,0x8C,0x68,0x05,0x9B,0xAB,0xD9,0x83,0x1F,0x19,0xCD,0xE0,0x5B
    };
    memcpy(keys[0], iv_bytes, 32);
    for (int i = 0; i < 32; i++) keys[1][i] = (uint8_t)(0xA5 ^ (i * 11));

    /* Test 0, u32::MAX wrap, 1<<32, and u64::MAX wrap */
    static const uint64_t counters[4] = {
        0ULL, 0x00000000FFFFFFF0ULL, 0x0000000100000005ULL, 0xFFFFFFFFFFFFFFF0ULL
    };

#if defined(__linux__)
    if (prctl(PR_SET_SECCOMP, SECCOMP_MODE_STRICT) != 0) return 3;
#endif

    for (int ki = 0; ki < 2; ki++) {
        for (int ci = 0; ci < 4; ci++) {
            uint8_t cbytes[8], out[64], kbuf[64], cbuf[64];
            uint64_t ctr = counters[ci];
            for (int b = 0; b < 8; b++) cbytes[b] = (uint8_t)(ctr >> (8 * b));
            if (crypto_core(out, in, keys[ki], cbytes) != 0) {
#if defined(__linux__)
                syscall(SYS_exit, 4);
#endif
                return 4;
            }
            /* Check overlap: out == in, out == k, out == c */
            memcpy(in2, in, nlen);
            if (crypto_core(in2, in2, keys[ki], cbytes) != 0 || memcmp(in2, out, 64) != 0) {
#if defined(__linux__)
                syscall(SYS_exit, 6);
#endif
                return 6;
            }
            memcpy(kbuf, keys[ki], 32);
            if (crypto_core(kbuf, in, kbuf, cbytes) != 0 || memcmp(kbuf, out, 64) != 0) {
#if defined(__linux__)
                syscall(SYS_exit, 7);
#endif
                return 7;
            }
            memcpy(cbuf, cbytes, 8);
            if (crypto_core(cbuf, in, keys[ki], cbuf) != 0 || memcmp(cbuf, out, 64) != 0) {
#if defined(__linux__)
                syscall(SYS_exit, 8);
#endif
                return 8;
            }
            write_hex(out, 64);
        }
    }

#if defined(__linux__)
    syscall(SYS_exit, 0);
#endif
    free(in);
    free(in2);
    return 0;
}
"""

HASH_HARNESS_C = r"""
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include "crypto_hash.h"
#if defined(__linux__)
#include <sys/prctl.h>
#include <linux/seccomp.h>
#include <unistd.h>
#include <sys/syscall.h>
#endif

static void write_hex_line(size_t len, const uint8_t digest[32]) {
    static const char hex[] = "0123456789abcdef";
    char line[96];
    int p = 0;
    size_t v = len;
    char rev[24];
    int r = 0;
    if (v == 0) rev[r++] = '0';
    while (v > 0) { rev[r++] = (char)('0' + (v % 10)); v /= 10; }
    while (r > 0) line[p++] = rev[--r];
    line[p++] = ' ';
    for (int i = 0; i < 32; i++) {
        line[p++] = hex[digest[i] >> 4];
        line[p++] = hex[digest[i] & 0xF];
    }
    line[p++] = '\n';
#if defined(__linux__)
    if (write(1, line, (size_t)p) != p) syscall(SYS_exit, 5);
#else
    fwrite(line, 1, (size_t)p, stdout);
#endif
}

int main(void) {
    static const size_t lens[] = {
        0, 1, 2, 3, 7, 15, 16, 31, 32, 63, 64, 65, 127, 128, 129, 512,
        1023, 1024, 1025, 1088, 1089, 1536, 2047, 2048, 2049, 2304, 2560,
        3072, 3073, 3584, 4096, 4097, 4928, 5104, 5120, 5632, 6112, 6144,
        7120, 7168, 7744, 8128, 8192, 8193, 8448, 9216, 9728, 10240,
        15360, 15424, 16192, 16384, 16385, 24576, 31744, 32320, 32768,
        32769, 64576, 65536, 65537, 102400, 131072
    };
    const size_t max_len = 131072;
    uint8_t *buf = (uint8_t *)malloc(max_len);
    uint8_t *ov = (uint8_t *)malloc(max_len + 64);
    if (!buf || !ov) return 2;
    for (size_t i = 0; i < max_len; i++) buf[i] = (uint8_t)(i % 251u);

#if defined(__linux__)
    if (prctl(PR_SET_SECCOMP, SECCOMP_MODE_STRICT) != 0) return 3;
#endif

    for (size_t i = 0; i < sizeof(lens) / sizeof(lens[0]); i++) {
        uint8_t out[32];
        if (crypto_hash(out, buf, (unsigned long long)lens[i]) != 0) {
#if defined(__linux__)
            syscall(SYS_exit, 4);
#endif
            return 4;
        }
        /* Verify out == in overlap on every size */
        memcpy(ov, buf, lens[i]);
        if (crypto_hash(ov, ov, (unsigned long long)lens[i]) != 0 || memcmp(ov, out, 32) != 0) {
#if defined(__linux__)
            syscall(SYS_exit, 6);
#endif
            return 6;
        }
        write_hex_line(lens[i], out);
    }

#if defined(__linux__)
    syscall(SYS_exit, 0);
#endif
    free(buf);
    free(ov);
    return 0;
}
"""


def detect_host_targets() -> list[str]:
    m = platform.machine().lower()
    out = ["servil_ref"]
    if m in ("x86_64", "amd64"):
        flags = Path("/proc/cpuinfo").read_text(errors="ignore").lower() if Path("/proc/cpuinfo").exists() else ""
        out.append("servil_sse41")
        if "avx2" in flags:
            out.append("servil_avx2")
        if "avx512f" in flags and "avx512vl" in flags:
            out.append("servil_avx512")
    elif m in ("aarch64", "arm64"):
        out.append("servil_neon")
        flags = Path("/proc/cpuinfo").read_text(errors="ignore").lower() if Path("/proc/cpuinfo").exists() else ""
        if "sha3" in flags or platform.system() == "Darwin":
            out.append("servil_neon_sha3")
            out.append("servil_neon_sha3_wide")
        if platform.system() == "Darwin":
            try:
                has_sme2 = subprocess.check_output(["sysctl", "-n", "hw.optional.arm.FEAT_SME2"], text=True).strip() == "1"
            except Exception:
                has_sme2 = False
            if has_sme2:
                out.append("servil_sme2")
        elif "sme2" in flags:
            out.append("servil_sme2")
    elif m == "riscv64":
        out.append("servil_riscv64")
    return out


def check_binary_hygiene(label: str, objs: list[Path], td_p: Path, opi_prefix: str) -> None:
    if shutil.which("readelf"):
        re_sym = subprocess.check_output(["readelf", "-sW", *[str(o) for o in objs]], text=True)
        if "IFUNC" in re_sym:
            raise RuntimeError(f"{label}: forbidden IFUNC symbol found!")
        re_sec = subprocess.check_output(["readelf", "-SW", *[str(o) for o in objs]], text=True)
        for bad_sec in (".init_array", ".ctors", ".preinit_array"):
            if bad_sec in re_sec:
                raise RuntimeError(f"{label}: forbidden constructor section {bad_sec} found!")
    if shutil.which("nm") and platform.system() == "Linux":
        # Check defined global symbols obey SUPERCOP namespace
        for o in objs:
            for ln in subprocess.check_output(["nm", "-pP", "--defined-only", str(o)], text=True).splitlines():
                parts = ln.split()
                if len(parts) < 2:
                    continue
                sym, kind = parts[0], parts[1]
                if kind[0] in ("b", "d", "r", "t"):
                    continue
                if sym in (opi_prefix, f"_{opi_prefix}") or sym.startswith((f"{opi_prefix}_", f"_{opi_prefix}_", "__x86.get_pc_thunk.")):
                    continue
                raise RuntimeError(f"{label}: global symbol {sym} ({kind}) in {o.name} escapes SUPERCOP namespace {opi_prefix}!")
        merged = td_p / f"merged_{label.replace('/', '_')}.o"
        subprocess.run(["ld", "-r", *[str(o) for o in objs], "-o", str(merged)], check=True)
        undef = [ln.strip() for ln in subprocess.check_output(["nm", "-u", str(merged)], text=True).splitlines() if ln.strip()]
        allowed = (
            "memcpy", "memset", "memmove", "__stack_chk_fail", "__stack_chk_guard",
            "_GLOBAL_OFFSET_TABLE_", "crypto_core_blake3subtree8", "crypto_core_blake3subtree16", "crypto_core_blake3subtree32",
        )
        disallowed = [u for u in undef if not any(ok in u for ok in allowed)]
        if disallowed:
            raise RuntimeError(f"{label}: unexpected external symbols: {disallowed}")


def ref_subtree_pair(data: bytes, n_chunks: int, key_bytes: bytes, counter: int) -> bytes:
    sys.path.insert(0, str(ROOT / "tools"))
    import blake3_ref

    key = [int.from_bytes(key_bytes[4 * i : 4 * i + 4], "little") for i in range(8)]
    cvs = []
    for c in range(n_chunks):
        chunk = data[c * 1024 : (c + 1) * 1024]
        ctr = (counter + c) & 0xFFFFFFFFFFFFFFFF
        cv = list(key)
        for b in range(16):
            fl = (blake3_ref.CHUNK_START if b == 0 else 0) | (blake3_ref.CHUNK_END if b == 15 else 0)
            cv = blake3_ref._compress(cv, chunk[b * 64 : (b + 1) * 64], 64, ctr, fl)
        cvs.append(b"".join(w.to_bytes(4, "little") for w in cv))
    while len(cvs) > 2:
        nxt = []
        for i in range(0, len(cvs), 2):
            block = cvs[i] + cvs[i + 1]
            out8 = blake3_ref._compress(key, block, 64, 0, blake3_ref.PARENT)
            nxt.append(b"".join(w.to_bytes(4, "little") for w in out8))
        cvs = nxt
    return cvs[0] + cvs[1]


def compile_unit(cc: str, impl_dir: Path, src_name: str, td_p: Path, opi: str, hdr_inc: Path) -> list[Path]:
    objs: list[Path] = []
    for src in [impl_dir / src_name, *sorted(impl_dir.glob("*.S"))]:
        obj = td_p / f"{opi}_{src.name}.o"
        subprocess.run(
            [
                cc, "-O3", "-fPIC", "-Wall", "-Wextra", "-Werror",
                "-DSUPERCOP",
                f"-DCRYPTO_NAMESPACETOP={opi}",
                f"-D_CRYPTO_NAMESPACETOP=_{opi}",
                f"-DCRYPTO_NAMESPACE(name)={opi}_##name",
                f"-D_CRYPTO_NAMESPACE(name)=_{opi}_##name",
                "-DCRYPTO_ALIGN(n)=__attribute__((aligned(n)))",
                "-I", str(hdr_inc), "-I", str(impl_dir),
                "-c", str(src), "-o", str(obj),
            ],
            check=True,
        )
        objs.append(obj)
    return objs


def verify_all(out_dir: Path, targets: list[str], cc: str) -> None:
    sys.path.insert(0, str(ROOT / "tools"))
    import blake3_ref

    seccomp_note = " + SECCOMP_MODE_STRICT" if platform.system() == "Linux" else ""
    with tempfile.TemporaryDirectory(prefix="supercop-verify-") as td:
        td_p = Path(td)
        inc = td_p / "inc"
        inc.mkdir()

        # 1. Verify every selected crypto_core/blake3subtree{8,16,32} target
        core_objs_by_size: dict[int, dict[str, list[Path]]] = {8: {}, 16: {}, 32: {}}
        for prim, n_chunks in CORE_PRIMITIVES:
            in_data = bytes((i * 37 + 13) % 251 for i in range(n_chunks * 1024))
            iv_bytes = bytes([
                0x67,0xE6,0x09,0x6A,0x85,0xAE,0x67,0xBB,0x72,0xF3,0x6E,0x3C,0x3A,0xF5,0x4F,0xA5,
                0x7F,0x52,0x0E,0x51,0x8C,0x68,0x05,0x9B,0xAB,0xD9,0x83,0x1F,0x19,0xCD,0xE0,0x5B,
            ])
            alt_key = bytes((0xA5 ^ (i * 11)) & 0xFF for i in range(32))
            counters = [0, 0x00000000FFFFFFF0, 0x0000000100000005, 0xFFFFFFFFFFFFFFF0]
            expected = [
                ref_subtree_pair(in_data, n_chunks, kb, ctr).hex()
                for kb in (iv_bytes, alt_key)
                for ctr in counters
            ]

            for name in targets:
                if name not in CORE_IMPLS or n_chunks not in CORE_IMPLS[name]["sizes"]:
                    continue
                impl_dir = out_dir / "crypto_core" / prim / name
                opi = f"crypto_core_{prim}_{name}"
                sub_inc = td_p / f"inc_{opi}"
                sub_inc.mkdir(exist_ok=True)
                (sub_inc / "crypto_core.h").write_text(
                    '#include "api.h"\n'
                    f"#define crypto_core {opi}\n"
                    f"int {opi}(unsigned char *out, const unsigned char *in, const unsigned char *k, const unsigned char *c);\n",
                    encoding="utf-8",
                )
                objs = compile_unit(cc, impl_dir, "core.c", td_p, opi, sub_inc)
                check_binary_hygiene(f"crypto_core/{prim}/{name}", objs, td_p, opi)
                core_objs_by_size[n_chunks][name] = objs

                harness = td_p / f"h_{opi}.c"
                harness.write_text(CORE_HARNESS_C, encoding="utf-8")
                exe = td_p / f"bin_{opi}"
                subprocess.run([cc, "-O3", "-I", str(sub_inc), "-I", str(impl_dir), str(harness), *[str(o) for o in objs], "-o", str(exe)], check=True)
                got = [ln.strip() for ln in subprocess.check_output([str(exe)], text=True).splitlines() if ln.strip()]
                if got != expected:
                    raise RuntimeError(f"crypto_core/{prim}/{name}: KAT mismatch! got={got[:2]} exp={expected[:2]}")
                print(f"  [PASS] crypto_core/{prim:<16}/{name:<21} (8 key/wraparound+overlap KATs, 0 IFUNC, 0 init_array, 0 ns-leaks{seccomp_note})")

        # 2. Verify every selected crypto_hash/blake3 target linked with crypto_core
        for name in targets:
            if name not in HASH_IMPLS:
                continue
            impl_dir = out_dir / "crypto_hash" / "blake3" / name
            opi = f"crypto_hash_blake3_{name}"
            sub_inc = td_p / f"inc_{opi}"
            sub_inc.mkdir(exist_ok=True)
            link_core_objs: list[Path] = []
            for prim, n_chunks in CORE_PRIMITIVES:
                # On SME2 hosts, verify the exact SUPERCOP cross-ISA link path
                # (crypto_hash/blake3/servil_neon_sha3_wide -> crypto_core/*/servil_sme2).
                if name == "servil_neon_sha3_wide" and "servil_sme2" in core_objs_by_size[n_chunks]:
                    core_name = "servil_sme2"
                elif name in core_objs_by_size[n_chunks]:
                    core_name = name
                else:
                    core_name = next(iter(core_objs_by_size[n_chunks]))
                core_opi = f"crypto_core_{prim}_{core_name}"
                (sub_inc / f"crypto_core_{prim}.h").write_text(
                    f"#define crypto_core_{prim} {core_opi}\n"
                    f"int {core_opi}(unsigned char *out, const unsigned char *in, const unsigned char *k, const unsigned char *c);\n",
                    encoding="utf-8",
                )
                link_core_objs.extend(core_objs_by_size[n_chunks][core_name])

            (sub_inc / "crypto_hash.h").write_text(
                '#include "api.h"\n'
                f"#define crypto_hash {opi}\n"
                f"int {opi}(unsigned char *out, const unsigned char *in, unsigned long long inlen);\n",
                encoding="utf-8",
            )
            objs = compile_unit(cc, impl_dir, "hash.c", td_p, opi, sub_inc)
            check_binary_hygiene(f"crypto_hash/blake3/{name}", objs, td_p, opi)

            harness = td_p / f"h_{opi}.c"
            harness.write_text(HASH_HARNESS_C, encoding="utf-8")
            exe = td_p / f"bin_{opi}"
            subprocess.run(
                [cc, "-O3", "-I", str(sub_inc), "-I", str(impl_dir), str(harness), *[str(o) for o in objs], *[str(o) for o in link_core_objs], "-o", str(exe)],
                check=True,
            )
            lines = [ln.strip() for ln in subprocess.check_output([str(exe)], text=True).splitlines() if ln.strip()]
            if len(lines) != 63:
                raise RuntimeError(f"crypto_hash/blake3/{name}: expected 63 vectors, got {len(lines)}")
            for ln in lines:
                len_s, got_hex = ln.split()
                n = int(len_s)
                h = blake3_ref.Hasher()
                h.update(bytes(i % 251 for i in range(n)))
                exp_hex = h.hexdigest()
                if got_hex != exp_hex:
                    raise RuntimeError(f"crypto_hash/blake3/{name}: MISMATCH at len={n}: got {got_hex}, exp {exp_hex}")
            print(f"  [PASS] crypto_hash/blake3/{name:<22} (63 vectors+overlap 0..131072 B, 0 IFUNC, 0 init_array, 0 ns-leaks{seccomp_note})")


def main() -> None:
    ap = argparse.ArgumentParser(description="Deterministic zero-Rust SUPERCOP exporter (crypto_core + crypto_hash) for BLAKE3-Servil")
    ap.add_argument("--out", type=Path, default=ROOT / "tmp" / "supercop", help="Output directory")
    ap.add_argument("--only", nargs="+", choices=list(CORE_IMPLS.keys()), help="Export/verify subset of target families")
    ap.add_argument("--rev", default=None, help="Source commit hash recorded in exported README files (default: HEAD)")
    ap.add_argument("--tarball", type=Path, default=None, help="Optional deterministic .tar.gz output path")
    ap.add_argument("--verify", action="store_true", help="Compile, check binary/namespace hygiene, and verify host-compatible targets")
    ap.add_argument("--cc", default=os.environ.get("CC", "cc"), help="C compiler for --verify")
    args = ap.parse_args()

    export_all(args.out, args.only, rev=args.rev)
    if args.tarball:
        write_reproducible_tarball(args.out, args.tarball)
    if args.verify:
        targets = args.only or detect_host_targets()
        print(f"Verifying {len(targets)} host-compatible target families with {args.cc}:")
        verify_all(args.out, targets, args.cc)


if __name__ == "__main__":
    main()
