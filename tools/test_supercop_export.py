#!/usr/bin/env python3
"""Causal / planted-fault self-tests for tools/supercop_export.py."""
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import supercop_export as se


class TestSupercopExport(unittest.TestCase):
    def test_deterministic_export_tarball_and_layout(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            se.export_all(td_p / "a", rev="0000000000000000000000000000000000000000")
            se.export_all(td_p / "b", rev="0000000000000000000000000000000000000000")
            sha_a = se.write_reproducible_tarball(td_p / "a", td_p / "a.tar.gz")
            sha_b = se.write_reproducible_tarball(td_p / "b", td_p / "b.tar.gz")
            self.assertEqual(sha_a, sha_b)
            self.assertEqual((td_p / "a.tar.gz").read_bytes(), (td_p / "b.tar.gz").read_bytes())

            with tarfile.open(td_p / "a.tar.gz", "r:gz") as tf:
                names = tf.getnames()
            self.assertTrue(names, "tarball must not be empty")
            for n in names:
                self.assertTrue(
                    n.startswith("crypto_core/") or n.startswith("crypto_hash/"),
                    f"unexpected top-level tarball entry: {n}",
                )
                self.assertFalse(n.endswith(".rs") or n.endswith("Cargo.toml") or n.endswith("Cargo.lock"), f"Rust artifact leaked into tarball: {n}")

            for prim, _n in se.CORE_PRIMITIVES:
                for meta in ("description", "designers", "used", "checksumsmall", "checksumbig"):
                    self.assertIn(f"crypto_core/{prim}/{meta}", names)
                self.assertIn(f"crypto_core/{prim}/servil_ref/api.h", names)
                self.assertIn(f"crypto_core/{prim}/servil_ref/implementors", names)
            self.assertIn("crypto_hash/blake3/servil_avx512/namespace.h", names)
            self.assertIn("crypto_hash/blake3/servil_avx512/blake3_partial_x86-64_unix.S", names)
            self.assertIn("crypto_core/blake3subtree32/servil_sme2/blake3_sme2_aarch64.S", names)

    def test_verify_passes_and_planted_faults_fail(self):
        cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
        if not cc:
            self.skipTest("no C compiler available")
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out"
            se.export_all(out, ["servil_ref"])
            # 1. Clean baseline passes (crypto_core + crypto_hash + SECCOMP_MODE_STRICT + namespace hygiene)
            se.verify_all(out, ["servil_ref"], cc)

            core_c = out / "crypto_core" / "blake3subtree8" / "servil_ref" / "core.c"
            core_orig = core_c.read_text()
            hash_c = out / "crypto_hash" / "blake3" / "servil_ref" / "hash.c"
            hash_orig = hash_c.read_text()

            # 2. Planted digest bug in crypto_core must fail KAT verification
            core_c.write_text(core_orig.replace("return 0;\n}", "out[0] ^= 1u;\n    return 0;\n}"))
            with self.assertRaisesRegex(RuntimeError, "KAT mismatch"):
                se.verify_all(out, ["servil_ref"], cc)
            core_c.write_text(core_orig)

            # 3. Planted digest bug in crypto_hash must fail vector verification
            hash_c.write_text(hash_orig.replace("isa_parent_root(pair, out);\n    return 0;", "isa_parent_root(pair, out);\n    out[0] ^= 1u;\n    return 0;"))
            with self.assertRaisesRegex(RuntimeError, "MISMATCH"):
                se.verify_all(out, ["servil_ref"], cc)
            hash_c.write_text(hash_orig)

            # 4. Planted constructor (.init_array) must fail readelf hygiene check on Linux
            if platform.system() == "Linux" and shutil.which("readelf"):
                hash_c.write_text(hash_orig + "\nstatic volatile int bad_x; __attribute__((constructor)) static void bad_ctor(void) { bad_x = 1; }\n")
                with self.assertRaisesRegex(RuntimeError, "forbidden constructor section"):
                    se.verify_all(out, ["servil_ref"], cc)
                hash_c.write_text(hash_orig)

            # 5. Planted namespace-escaping global symbol must fail nm namespace check on Linux
            if platform.system() == "Linux" and shutil.which("nm"):
                hash_c.write_text(hash_orig + "\nint leaked_global_symbol = 42;\n")
                with self.assertRaisesRegex(RuntimeError, "escapes SUPERCOP namespace"):
                    se.verify_all(out, ["servil_ref"], cc)
                hash_c.write_text(hash_orig)

            # 6. Planted libc syscall (getpid) must fail nm external-symbol hygiene on Linux
            if platform.system() == "Linux" and shutil.which("nm"):
                hash_c.write_text(
                    "#include <unistd.h>\n"
                    + hash_orig.replace(
                        "size_t len = (size_t)inlen;",
                        "size_t len = (size_t)inlen;\n    if (getpid() < 0) return -1;",
                    )
                )
                with self.assertRaisesRegex(RuntimeError, "unexpected external symbols"):
                    se.verify_all(out, ["servil_ref"], cc)
                hash_c.write_text(hash_orig)

            # 7. Planted raw inline getpid syscall (zero external symbols!) must be SIGKILLed by SECCOMP_MODE_STRICT on Linux
            mach = platform.machine().lower()
            if platform.system() == "Linux" and mach in ("x86_64", "amd64", "aarch64", "arm64"):
                if mach in ("x86_64", "amd64"):
                    raw_sys = 'long r; __asm__ volatile("syscall" : "=a"(r) : "a"(39) : "rcx", "r11", "memory"); if (r < 0) return -1;'
                else:
                    raw_sys = 'register long x8 __asm__("x8") = 172; register long x0 __asm__("x0"); __asm__ volatile("svc #0" : "=r"(x0) : "r"(x8) : "memory"); if (x0 < 0) return -1;'
                hash_c.write_text(
                    hash_orig.replace(
                        "size_t len = (size_t)inlen;",
                        f"size_t len = (size_t)inlen;\n    {{ {raw_sys} }}",
                    )
                )
                with self.assertRaises(subprocess.CalledProcessError) as ctx:
                    se.verify_all(out, ["servil_ref"], cc)
                self.assertEqual(ctx.exception.returncode, -9, f"expected SIGKILL (-9) from SECCOMP_MODE_STRICT, got {ctx.exception.returncode}")
                hash_c.write_text(hash_orig)

    def test_aarch64_export_uses_unrolled_c1u_and_neon_pad(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out"
            se.export_all(out, rev="0" * 40)
            for impl in ("servil_neon", "servil_neon_sha3", "servil_neon_sha3_wide"):
                txt = (out / "crypto_hash" / "blake3" / impl / "hash.c").read_text()
                self.assertIn("blake3_servil_hybrid_c1u(", txt)
                self.assertIn("blake3_servil_hybrid_k1u", txt)
                self.assertIn("b3_pad_block_neon(", txt)
                self.assertNotIn("blake3_servil_hybrid_c1(", txt)
                self.assertNotIn("b3_pad_block_64(", txt)


if __name__ == "__main__":
    unittest.main()
