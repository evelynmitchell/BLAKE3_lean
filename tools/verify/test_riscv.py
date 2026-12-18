"""Unit and planted-fault tests for the RISC-V Tier 2 symbolic verifier
(tools/verify/riscv64.py) and shared memory-contract invariants across
every ISA verifier (aarch64, x86, riscv64, thumb) (#633, #634).

    python3 -m unittest discover -s tools/verify -t tools/verify -p test_riscv.py
"""

from pathlib import Path
import unittest

from z3 import BitVec, BitVecVal, simplify

import aarch64
import riscv64
import thumb
import x86


def _rv_machine(code):
    regions = {
        "cv": riscv64.Region("cv", 32, False, lambda o: BitVecVal(o, 8)),
        "out": riscv64.Region("out", 64, True, None),
        "stack": riscv64.Region("stack", 4096, True, None),
        "return": riscv64.Region("return", 0, False, None),
    }
    return riscv64.Machine(code, regions)


class RiscvModelTests(unittest.TestCase):
    def test_addiw_sign_extends_and_wraps_32bit(self):
        # LLVM 18/19 expands `li` for 32-bit IV constants into `lui` + `addiw` (#633).
        code = {
            0: ("lui", ["s10", "0xbb67b"]),
            4: ("addiw", ["s10", "s10", "-0x17b"]),
            8: ("lui", ["s9", "0x6a09e"]),
            12: ("addiw", ["s9", "s9", "0x667"]),
            16: ("ret", []),
        }
        m = _rv_machine(code)
        riscv64.run(m, 0)
        self.assertEqual(simplify(m.x["s10"]).as_long(), 0xFFFFFFFFBB67AE85)
        self.assertEqual(simplify(m.x["s9"]).as_long(), 0x000000006A09E667)

    def test_addiw_overflow_wraps_low_32_and_sign_extends(self):
        # 0x7fffffff + 1 == 0x80000000 -> sign-extended 0xffffffff80000000.
        code = {
            0: ("lui", ["t0", "0x80000"]),
            4: ("addiw", ["t0", "t0", "-1"]),
            8: ("addiw", ["t0", "t0", "1"]),
            12: ("ret", []),
        }
        m = _rv_machine(code)
        riscv64.run(m, 0)
        self.assertEqual(simplify(m.x["t0"]).as_long(), 0xFFFFFFFF80000000)

    def test_emit_const32_loads_exact_iv_and_boundary_values(self):
        import sys
        tools_dir = str(Path(__file__).resolve().parents[1])
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        import gen_riscv_scalar

        cases = [0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x00001000, 0x7FFFF800, 0x00000800, 0xFFFFF800, 0x00000000]
        for val in cases:
            lines = []
            gen_riscv_scalar.emit_const32(lines, "t0", val)
            code = {}
            pc = 0
            for line in lines:
                parts = line.strip().split(None, 1)
                mnem = parts[0]
                ops = [o.strip() for o in parts[1].split(",")]
                code[pc] = (mnem, ops)
                pc += 4
            code[pc] = ("ret", [])
            m = _rv_machine(code)
            riscv64.run(m, 0)
            want = val | 0xFFFFFFFF00000000 if (val & 0x80000000) else val
            self.assertEqual(simplify(m.x["t0"]).as_long(), want, f"emit_const32 failed for {val:#010x}")

    def test_shipped_riscv_kernel_avoids_li_pseudo_instruction(self):
        asm = (Path(__file__).resolve().parents[2] / "c" / "blake3_scalar_riscv64.S").read_text()
        for lineno, line in enumerate(asm.splitlines(), 1):
            stripped = line.split("//", 1)[0].strip()
            if not stripped:
                continue
            self.assertFalse(
                stripped.startswith("li ") or stripped.startswith("li\t"),
                f"c/blake3_scalar_riscv64.S:{lineno} uses assembler-dependent pseudo-op `li`: {line}",
            )

    def test_rejects_store_and_load_below_live_sp(self):
        # RISC-V has no red zone; any access below live sp must fail (#634).
        bad_store = {
            0: ("addi", ["sp", "sp", "-160"]),
            4: ("sd", ["s1", "-8(sp)"]),
            8: ("addi", ["sp", "sp", "160"]),
            12: ("ret", []),
        }
        with self.assertRaisesRegex(riscv64.Unproved, "below live stack pointer"):
            riscv64.run(_rv_machine(bad_store), 0)

        bad_load = {
            0: ("addi", ["sp", "sp", "-160"]),
            4: ("sd", ["s1", "0(sp)"]),
            8: ("addi", ["sp", "sp", "160"]),
            12: ("ld", ["s1", "-160(sp)"]),
            16: ("ret", []),
        }
        with self.assertRaisesRegex(riscv64.Unproved, "below live stack pointer"):
            riscv64.run(_rv_machine(bad_load), 0)

    def test_rejects_non_stack_sp_and_readonly_and_oob_and_symbolic_offset(self):
        m = _rv_machine({0: ("ret", [])})
        m.x["sp"] = riscv64.Ptr("out", 32)
        with self.assertRaisesRegex(riscv64.Unproved, "non-stack sp"):
            m.access(riscv64.Ptr("stack", 64), 8, True)

        m2 = _rv_machine({0: ("ret", [])})
        with self.assertRaisesRegex(riscv64.Unproved, "read-only"):
            m2.access(riscv64.Ptr("cv", 0), 4, True)

        with self.assertRaisesRegex(riscv64.Unproved, "outside"):
            m2.access(riscv64.Ptr("out", 61), 4, True)

        with self.assertRaisesRegex(riscv64.Unproved, "symbolic offset"):
            m2.access(riscv64.Ptr("out", BitVec("off", 64)), 4, True)


class UniversalMemoryContractTests(unittest.TestCase):
    """Every ISA verifier Machine in tools/verify must enforce the same core
    memory-safety invariants: no stack access below live sp/rsp (red_zone=0),
    no writes to read-only regions, and no out-of-bounds accesses."""

    def test_all_four_isa_machines_reject_stack_access_below_live_sp(self):
        # 1. AArch64: accepts access at sp, rejects below sp with exact reason.
        m_arm = aarch64.Machine(
            {},
            {"stack": aarch64.Region("stack", 4096, True, None)},
        )
        m_arm.x["sp"] = aarch64.Ptr("stack", 2048)
        self.assertIs(m_arm.access(aarch64.Ptr("stack", 2048), 8, True), m_arm.regions["stack"])
        with self.assertRaisesRegex(aarch64.Unproved, "below live stack pointer"):
            m_arm.access(aarch64.Ptr("stack", 2040), 8, True)

        # 2. x86-64: accepts access at rsp, rejects below rsp (red_zone=0),
        #    and honors configured red_zone (accepts inside, rejects below).
        m_x86 = x86.Machine(
            {},
            {"stack": aarch64.Region("stack", 4096, True, None)},
        )
        m_x86.x["rsp"] = aarch64.Ptr("stack", 2048)
        self.assertIs(m_x86.access(aarch64.Ptr("stack", 2048), 8, True), m_x86.regions["stack"])
        with self.assertRaisesRegex(aarch64.Unproved, "below live stack pointer"):
            m_x86.access(aarch64.Ptr("stack", 2040), 8, True)
        m_x86.red_zone = 128
        self.assertIs(m_x86.access(aarch64.Ptr("stack", 2040), 8, True), m_x86.regions["stack"])
        with self.assertRaisesRegex(aarch64.Unproved, "below live stack pointer"):
            m_x86.access(aarch64.Ptr("stack", 2048 - 136), 8, True)

        # 3. RISC-V (RV64I): accepts access at sp, rejects below sp with exact reason.
        m_rv = _rv_machine({})
        m_rv.x["sp"] = riscv64.Ptr("stack", 2048)
        self.assertIs(m_rv.access(riscv64.Ptr("stack", 2048), 8, True), m_rv.regions["stack"])
        with self.assertRaisesRegex(riscv64.Unproved, "below live stack pointer"):
            m_rv.access(riscv64.Ptr("stack", 2040), 8, True)

        # 4. Arm Cortex-M (Thumb-2 / MVE): accepts access at sp, rejects below sp.
        m_th = thumb.Machine(
            {},
            {
                "stack": thumb.Region("stack", 4096, True, None, align=8),
                "return": thumb.Region("return", 0, False, None, align=4),
            },
        )
        m_th.r["sp"] = thumb.Ptr("stack", 2048)
        self.assertIs(m_th.access(thumb.Ptr("stack", 2048), 4, True), m_th.regions["stack"])
        with self.assertRaisesRegex(thumb.Unproved, "below live stack pointer"):
            m_th.access(thumb.Ptr("stack", 2040), 4, True)

    def test_all_four_isa_machines_reject_readonly_write_and_oob(self):
        # Direct contract tests for shared mem_contract.check_memory_access.
        import mem_contract

        class _P:
            def __init__(self, r, o):
                self.region, self.offset = r, o

        class _R:
            def __init__(self, name, size, writable, lo=0, align=1):
                self.name, self.size, self.writable, self.lo, self.align = name, size, writable, lo, align

        class _E(Exception):
            pass

        regs = {"stack": _R("stack", 64, True, align=8), "ro": _R("ro", 32, False, lo=4, align=4), "rw": _R("rw", 32, True, lo=4, align=4)}
        sp = _P("stack", 32)
        self.assertIs(mem_contract.check_memory_access(regs, sp, _P("stack", 32), 8, True, ptr_cls=_P, err_cls=_E, req_align=8), regs["stack"])
        for bad_call in (
            lambda: mem_contract.check_memory_access(regs, sp, _P("stack", 24), 8, True, ptr_cls=_P, err_cls=_E),
            lambda: mem_contract.check_memory_access(regs, _P("rw", 0), _P("stack", 32), 8, True, ptr_cls=_P, err_cls=_E),
            lambda: mem_contract.check_memory_access(regs, sp, _P("ro", 4), 4, True, ptr_cls=_P, err_cls=_E),
            lambda: mem_contract.check_memory_access(regs, sp, _P("rw", 0), 4, False, ptr_cls=_P, err_cls=_E),
            lambda: mem_contract.check_memory_access(regs, sp, _P("rw", 30), 4, False, ptr_cls=_P, err_cls=_E),
            lambda: mem_contract.check_memory_access(regs, sp, _P("rw", 6), 4, False, ptr_cls=_P, err_cls=_E, req_align=4),
            lambda: mem_contract.check_memory_access(regs, sp, _P("rw", "sym"), 4, False, ptr_cls=_P, err_cls=_E, require_concrete_offset=False, req_align=4),
        ):
            with self.assertRaises(_E):
                bad_call()

        m_arm = aarch64.Machine({}, {"ro": aarch64.Region("ro", 32, False, None), "stack": aarch64.Region("stack", 64, True, None)})
        with self.assertRaises(aarch64.Unproved):
            m_arm.access(aarch64.Ptr("ro", 0), 4, True)
        with self.assertRaises(aarch64.Unproved):
            m_arm.access(aarch64.Ptr("ro", 30), 4, False)

        m_x86 = x86.Machine({}, {"ro": aarch64.Region("ro", 32, False, None), "stack": aarch64.Region("stack", 64, True, None)})
        m_x86.x["rsp"] = aarch64.Ptr("stack", 64)
        with self.assertRaises(aarch64.Unproved):
            m_x86.access(aarch64.Ptr("ro", 0), 4, True)
        with self.assertRaises(aarch64.Unproved):
            m_x86.access(aarch64.Ptr("ro", 30), 4, False)

        m_rv = _rv_machine({})
        with self.assertRaises(riscv64.Unproved):
            m_rv.access(riscv64.Ptr("cv", 0), 4, True)
        with self.assertRaises(riscv64.Unproved):
            m_rv.access(riscv64.Ptr("cv", 30), 4, False)

        m_th = thumb.Machine(
            {},
            {
                "ro": thumb.Region("ro", 32, False, None, align=4),
                "stack": thumb.Region("stack", 64, True, None, align=8),
                "return": thumb.Region("return", 0, False, None, align=4),
            },
        )
        with self.assertRaises(thumb.Unproved):
            m_th.access(thumb.Ptr("ro", 0), 4, True)
        with self.assertRaises(thumb.Unproved):
            m_th.access(thumb.Ptr("ro", 30), 4, False)


class RiscvRvvModelTests(unittest.TestCase):
    def test_shipped_rvv_kernel_avoids_li_pseudo_instruction(self):
        asm = (Path(__file__).resolve().parents[2] / "c" / "blake3_rvv_riscv64.S").read_text()
        for lineno, line in enumerate(asm.splitlines(), 1):
            stripped = line.split("//", 1)[0].strip()
            if not stripped:
                continue
            self.assertFalse(
                stripped.startswith("li ") or stripped.startswith("li\t"),
                f"c/blake3_rvv_riscv64.S:{lineno} uses assembler-dependent pseudo-op `li`: {line}",
            )

    def test_rvv_rejects_vector_op_before_vsetvli(self):
        code = {
            0: ("vadd.vv", ["v0", "v0", "v1"]),
            4: ("ret", []),
        }
        m = _rv_machine(code)
        with self.assertRaisesRegex(riscv64.Unproved, "before vsetvli"):
            riscv64.run(m, 0)

    def test_rvv_rejects_oob_vector_load_store_and_readonly_store(self):
        # vl=4 loads 16 bytes; base at offset 20 in 32-byte cv overflows [20, 36).
        oob_load = {
            0: ("vsetvli", ["t0", "a3", "e32", "m1", "ta", "ma"]),
            4: ("vle32.v", ["v0", "(a0)"]),
            8: ("ret", []),
        }
        m = _rv_machine(oob_load)
        m.x["a0"] = riscv64.Ptr("cv", 20)
        m.x["a3"] = BitVecVal(4, 64)
        with self.assertRaises(riscv64.Unproved):
            riscv64.run(m, 0)

        # Storing to read-only cv must raise Unproved.
        ro_store = {
            0: ("vsetvli", ["t0", "a3", "e32", "m1", "ta", "ma"]),
            4: ("vse32.v", ["v0", "(a0)"]),
            8: ("ret", []),
        }
        m2 = _rv_machine(ro_store)
        m2.x["a0"] = riscv64.Ptr("cv", 0)
        m2.x["a3"] = BitVecVal(4, 64)
        with self.assertRaisesRegex(riscv64.Unproved, "read-only"):
            riscv64.run(m2, 0)

    def test_rvv_tail_agnostic_lanes_are_poisoned(self):
        # Load 4 lanes, shrink vl to 2 and overwrite v0 (tail lanes 2..3 become
        # fresh symbolic tail-agnostic poison), then widen vl back to 4 and store.
        # Lane 2 must NOT equal the original loaded value!
        import prove_riscv

        code = {
            0: ("vsetvli", ["t0", "a3", "e32", "m1", "ta", "ma"]),
            4: ("vle32.v", ["v0", "(a0)"]),
            8: ("vsetvli", ["t0", "a4", "e32", "m1", "ta", "ma"]),
            12: ("vadd.vi", ["v0", "v0", "1"]),
            16: ("vsetvli", ["t0", "a3", "e32", "m1", "ta", "ma"]),
            20: ("vse32.v", ["v0", "(a1)"]),
            24: ("ret", []),
        }
        m = _rv_machine(code)
        m.x["a0"] = riscv64.Ptr("cv", 0)
        m.x["a1"] = riscv64.Ptr("out", 0)
        m.x["a3"] = BitVecVal(4, 64)
        m.x["a4"] = BitVecVal(2, 64)
        riscv64.run(m, 0)
        lane0 = prove_riscv._read_u32_le(m.regions["out"], 0)
        lane2 = prove_riscv._read_u32_le(m.regions["out"], 8)
        orig0 = BitVecVal(0x03020100, 32)
        orig2 = BitVecVal(0x0B0A0908, 32)
        self.assertTrue(prove_riscv.same(lane0, orig0 + BitVecVal(1, 32)))
        self.assertFalse(prove_riscv.same(lane2, orig2))

    def test_rvv_symbolic_planted_faults_rejected(self):
        # Pure Python + Z3 planted-fault tests (no clang/llvm-objdump required,
        # so every python_tools CI job on Linux/macOS CPython/PyPy3 executes them):
        # (a) vror.vi rotation mismatch (16 vs 15) rejected by Z3,
        # (b) vror.vi agrees identically with vsrl.vi + vsll.vi + vor.vv for {16,12,8,7},
        # (c) vl > VLMAX clamping (vsetvli returns 4 < a3=5) caught by beq guard.
        import prove_riscv

        for rot in (16, 12, 8, 7):
            x = BitVec(f"x_{rot}", 32)
            # Compare vror.vi vs (vsrl.vi + vsll.vi + vor.vv) on symbolic input.
            prog_zvkb = {
                0: ("vsetvli", ["t0", "a3", "e32", "m1", "ta", "ma"]),
                4: ("vle32.v", ["v0", "(a0)"]),
                8: ("vror.vi", ["v0", "v0", str(rot)]),
                12: ("vse32.v", ["v0", "(a1)"]),
                16: ("ret", []),
            }
            prog_zve = {
                0: ("vsetvli", ["t0", "a3", "e32", "m1", "ta", "ma"]),
                4: ("vle32.v", ["v0", "(a0)"]),
                8: ("vsrl.vi", ["v31", "v0", str(rot)]),
                12: ("vsll.vi", ["v0", "v0", str(32 - rot)]),
                16: ("vor.vv", ["v0", "v0", "v31"]),
                20: ("vse32.v", ["v0", "(a1)"]),
                24: ("ret", []),
            }
            prog_bad = dict(prog_zvkb)
            prog_bad[8] = ("vror.vi", ["v0", "v0", str(rot - 1)])

            def run_prog(code):
                in_bytes = [BitVec(f"in_{i}", 8) for i in range(16)]
                regs = {
                    "cv": riscv64.Region("cv", 32, False, lambda o: in_bytes[o]),
                    "out": riscv64.Region("out", 64, True, None),
                    "stack": riscv64.Region("stack", 4096, True, None),
                    "return": riscv64.Region("return", 0, False, None),
                }
                m = riscv64.Machine(code, regs, vlen=128)
                m.x["a0"] = riscv64.Ptr("cv", 0)
                m.x["a1"] = riscv64.Ptr("out", 0)
                m.x["a3"] = BitVecVal(4, 64)
                riscv64.run(m, 0)
                return [prove_riscv._read_u32_le(regs["out"], 4 * l) for l in range(4)]

            w_zvkb = run_prog(prog_zvkb)
            w_zve = run_prog(prog_zve)
            w_bad = run_prog(prog_bad)
            for l in range(4):
                self.assertTrue(prove_riscv.same(w_zvkb[l], w_zve[l]))
                self.assertFalse(prove_riscv.same(w_bad[l], w_zve[l]))

        # Check vsetvli clamps a3=5 to VLMAX=4 at VLEN=128 so fail-closed guard triggers.
        guard_prog = {
            0: ("vsetvli", ["t0", "a3", "e32", "m1", "ta", "ma"]),
            4: ("beqz", ["t0", "0xc"]),
            8: ("beq", ["t0", "a3", "0x14"]),
            12: ("addi", ["a0", "zero", "0"]),
            16: ("ret", []),
            20: ("mv", ["a0", "t0"]),
            24: ("ret", []),
        }
        m_ok = _rv_machine(guard_prog)
        m_ok.x["a3"] = BitVecVal(4, 64)
        riscv64.run(m_ok, 0)
        self.assertEqual(simplify(m_ok.x["a0"]).as_long(), 4)
        for bad_vl in (0, 5):
            m_bad = _rv_machine(guard_prog)
            m_bad.x["a3"] = BitVecVal(bad_vl, 64)
            riscv64.run(m_bad, 0)
            self.assertEqual(simplify(m_bad.x["a0"]).as_long(), 0)

    def test_rvv_assembled_kernel_planted_faults_rejected(self):
        # Full-file assembled c/blake3_rvv_riscv64.S planted-fault tests (always
        # required when RISCV_REQUIRE_ASM_TESTS=1, as in riscv64_tier2 CI and
        # long-proofs.sh; skipped on python_tools runners without riscv64 clang/objdump).
        import os
        import shutil
        import subprocess
        import tempfile
        import prove_riscv

        require = os.environ.get("RISCV_REQUIRE_ASM_TESTS") == "1"
        has_tools = shutil.which(riscv64.CC) is not None and shutil.which("llvm-objdump") is not None
        if has_tools:
            probe = subprocess.run(
                [riscv64.CC, "--target=riscv64-linux-gnu", "-march=rv64i", "-x", "assembler", "-c", "-", "-o", os.devnull],
                input=".text\nret\n",
                text=True,
                capture_output=True,
            )
            has_tools = probe.returncode == 0
        if not has_tools:
            if require:
                self.fail("RISCV_REQUIRE_ASM_TESTS=1 but riscv64 clang/llvm-objdump unavailable")
            self.skipTest("riscv64 clang/llvm-objdump not installed on this runner")

        asm_path = Path(__file__).resolve().parents[2] / "c" / "blake3_rvv_riscv64.S"
        src = asm_path.read_text()

        # Fault (a): mutate one vror.vi 16 -> 15 inside blake3_servil_compress_rvv_zvkb.
        self.assertIn("vror.vi v12, v12, 16", src)
        bad_rot = src.replace("vror.vi v12, v12, 16", "vror.vi v12, v12, 15", 1)
        with tempfile.NamedTemporaryFile("w", suffix=".S", delete=False) as tf:
            tf.write(bad_rot)
            bad_rot_path = tf.name
        try:
            obj = riscv64.assemble(bad_rot_path)
            with self.assertRaises(riscv64.Unproved):
                prove_riscv.prove_compress_rvv(obj, "blake3_servil_compress_rvv_zvkb", vlen=128, vl=1, timeout_ms=500)
        finally:
            Path(bad_rot_path).unlink(missing_ok=True)

        # Fault (b): mutate final output fold `vxor.vv v0, v0, v8` -> `vxor.vv v0, v0, v9`.
        fold_line = "        vxor.vv v0, v0, v8\n        vse32.v v0, (t1)"
        self.assertIn(fold_line, src)
        bad_fold = src.replace(fold_line, "        vxor.vv v0, v0, v9\n        vse32.v v0, (t1)", 1)
        with tempfile.NamedTemporaryFile("w", suffix=".S", delete=False) as tf:
            tf.write(bad_fold)
            bad_fold_path = tf.name
        try:
            obj = riscv64.assemble(bad_fold_path)
            with self.assertRaises(riscv64.Unproved):
                prove_riscv.prove_compress_rvv(obj, "blake3_servil_compress_rvv_zve32x", vlen=128, vl=1, timeout_ms=500)
        finally:
            Path(bad_fold_path).unlink(missing_ok=True)

        # Fault (c): bypass `beq t0, a3, .L_..._ok` fail-closed guard by branching unconditionally.
        guard = "beq t0, a3, .L_blake3_servil_compress_rvv_zve32x_ok"
        self.assertIn(guard, src)
        bad_guard = src.replace(guard, "jal zero, .L_blake3_servil_compress_rvv_zve32x_ok", 1)
        with tempfile.NamedTemporaryFile("w", suffix=".S", delete=False) as tf:
            tf.write(bad_guard)
            bad_guard_path = tf.name
        try:
            obj = riscv64.assemble(bad_guard_path)
            with self.assertRaises(riscv64.Unproved):
                prove_riscv.prove_compress_rvv(obj, "blake3_servil_compress_rvv_zve32x", vlen=128, vl=5)
        finally:
            Path(bad_guard_path).unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
