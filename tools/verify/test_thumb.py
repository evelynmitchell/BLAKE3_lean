"""Unit tests & planted-fault controls for tools/verify/thumb.py (#616)."""

import unittest
from z3 import BitVec, BitVecVal, Concat, Extract, LShR, RotateRight, Solver, simplify, unsat

import thumb
from thumb import Machine, Ptr, Region, Unproved


def _machine():
    regions = {
        "cv": Region("cv", 32, False, lambda o: BitVecVal((o + 1) & 0xFF, 8), align=4),
        "block": Region("block", 64, False, lambda o: BitVecVal((o * 7 + 3) & 0xFF, 8), align=1),
        "out": Region("out", 64, True, None, align=4),
        "stack": Region("stack", 256, True, None, align=8),
        "return": Region("return", 0, False, None, align=4),
    }
    return Machine({}, regions)


class ThumbVerifierTests(unittest.TestCase):
    def test_unaligned_word_load_from_byte_aligned_block_rejected(self):
        m = _machine()
        m.r["r1"] = Ptr("block", 0)
        with self.assertRaisesRegex(Unproved, "unaligned 4-byte read"):
            thumb.step(m, 0, 4, "ldr.w", ["r0", "[r1, #0]"])

    def test_unaligned_offset_word_load_rejected(self):
        m = _machine()
        m.r["r0"] = Ptr("cv", 0)
        with self.assertRaisesRegex(Unproved, "unaligned 4-byte read"):
            thumb.step(m, 0, 4, "ldr.w", ["r2", "[r0, #2]"])

    def test_byte_load_from_block_allowed(self):
        m = _machine()
        m.r["r1"] = Ptr("block", 0)
        thumb.step(m, 0, 4, "ldrb.w", ["r4", "[r1, #3]"])
        self.assertEqual(simplify(m.r["r4"]).as_long(), (3 * 7 + 3) & 0xFF)

    def test_oob_write_rejected(self):
        m = _machine()
        m.r["r3"] = Ptr("out", 0)
        m.r["r0"] = BitVecVal(0x12345678, 32)
        with self.assertRaisesRegex(Unproved, "outside out"):
            thumb.step(m, 0, 4, "str.w", ["r0", "[r3, #64]"])

    def test_read_only_write_rejected(self):
        m = _machine()
        m.r["r0"] = Ptr("cv", 0)
        m.r["r1"] = BitVecVal(0, 32)
        with self.assertRaisesRegex(Unproved, "read-only"):
            thumb.step(m, 0, 4, "str.w", ["r1", "[r0, #0]"])

    def test_movw_movt_ror_orr_lsl_semantics(self):
        m = _machine()
        thumb.step(m, 0, 4, "movw", ["r8", "#0xe667"])
        thumb.step(m, 4, 4, "movt", ["r8", "#0x6a09"])
        self.assertEqual(simplify(m.r["r8"]).as_long(), 0x6A09E667)

        thumb.step(m, 8, 4, "ror.w", ["r8", "r8", "#16"])
        self.assertEqual(simplify(m.r["r8"]).as_long(), 0xE6676A09)

        m.r["r4"] = BitVecVal(0x12, 32)
        m.r["r5"] = BitVecVal(0x34, 32)
        thumb.step(m, 12, 4, "orr.w", ["r4", "r4", "r5", "lsl #8"])
        self.assertEqual(simplify(m.r["r4"]).as_long(), 0x3412)

    def test_pop_pc_requires_return_ptr(self):
        m = _machine()
        m.r["lr"] = BitVecVal(0xdeadbeef, 32)
        thumb.step(m, 0, 4, "push.w", ["{r4, lr}"])
        with self.assertRaisesRegex(Unproved, "non-return target"):
            thumb.step(m, 4, 4, "pop.w", ["{r4, pc}"])

    def test_unmodelled_instruction_rejected(self):
        m = _machine()
        with self.assertRaisesRegex(Unproved, "unmodelled instruction"):
            thumb.step(m, 0, 4, "mul.w", ["r0", "r1", "r2"])

    def test_ldr_pc_control_transfer_rejected(self):
        m = _machine()
        m.r["r0"] = Ptr("cv", 0)
        with self.assertRaisesRegex(Unproved, "disallowed special register"):
            thumb.step(m, 0, 4, "ldr.w", ["pc", "[r0, #0]"])

    def test_access_below_active_sp_rejected(self):
        m = _machine()
        m.r["r4"] = BitVecVal(0x11223344, 32)
        with self.assertRaisesRegex(Unproved, "below live stack pointer"):
            thumb.step(m, 0, 4, "str.w", ["r4", "[sp, #-4]"])

    def test_disassembly_halfword_gap_rejected(self):
        # 16-bit instruction at 0x0 (width 2) followed by a skipped halfword at 0x2
        # before the next instruction at 0x4 must fail exact width verification.
        bad_mid = "   0: bf00          nop\n   4: e92d 4ff0     push.w {r4, r5}\n"
        with self.assertRaisesRegex(Unproved, "disassembly gap"):
            thumb.parse_disassembly(bad_mid, 0, 8)
        bad_end = "   0: bf00          nop\n"
        with self.assertRaisesRegex(Unproved, "disassembly ended at"):
            thumb.parse_disassembly(bad_end, 0, 4)

    def test_mve_vsli_rotation_identity_and_general_insert(self):
        # Verify symbolically that VSHR.U32 + VSLI.32 equals an independently
        # constructed bit-insertion formula (Concat(src[31-shl_k:0], LShR(x, ror_k)[shl_k-1:0]))
        # as well as RotateRight for every BLAKE3 rotation amount (12, 8, 7),
        # and that general VSLI.32 preserves the low `cnt` bits of the destination vector.
        x = BitVec("x", 32)
        for ror_k in (12, 8, 7):
            shl_k = 32 - ror_k
            m = _machine()
            m.set_q("q1", [x, x, x, x])
            thumb.step(m, 0, 4, "vshr.u32", ["q5", "q1", f"#{ror_k}"])
            thumb.step(m, 4, 4, "vsli.32", ["q5", "q1", f"#{shl_k}"])
            indep_vsli = Concat(Extract(31 - shl_k, 0, x), Extract(shl_k - 1, 0, LShR(x, ror_k)))
            s = Solver()
            s.add(m.qreg("q5")[0] != indep_vsli)
            self.assertEqual(s.check(), unsat)
            s2 = Solver()
            s2.add(m.qreg("q5")[0] != RotateRight(x, ror_k))
            self.assertEqual(s2.check(), unsat)

        m = _machine()
        m.set_q("q5", [BitVecVal(0x0000_00AA, 32)] * 4)
        m.set_q("q1", [BitVecVal(0x1234_5678, 32)] * 4)
        thumb.step(m, 0, 4, "vsli.32", ["q5", "q1", "#8"])
        # Low 8 bits preserved (0xAA), top 24 bits = (0x1234_5678 << 8)[31:8] = 0x345678.
        self.assertEqual(simplify(m.qreg("q5")[0]).as_long(), 0x345678AA)

    def test_mve_vrev32_16_and_vdup_vadd_veor(self):
        m = _machine()
        m.r["r3"] = BitVecVal(0x11223344, 32)
        thumb.step(m, 0, 4, "vdup.32", ["q0", "r3"])
        thumb.step(m, 4, 4, "vrev32.16", ["q1", "q0"])
        self.assertEqual(simplify(m.qreg("q1")[2]).as_long(), 0x33441122)
        thumb.step(m, 8, 4, "vadd.i32", ["q2", "q0", "q1"])
        self.assertEqual(simplify(m.qreg("q2")[0]).as_long(), (0x11223344 + 0x33441122) & 0xFFFF_FFFF)
        thumb.step(m, 12, 4, "veor", ["q2", "q2", "q0"])
        self.assertEqual(simplify(m.qreg("q2")[0]).as_long(), ((0x11223344 + 0x33441122) ^ 0x11223344) & 0xFFFF_FFFF)

    def test_mve_vpush_vpop_roundtrip_and_noncontiguous_rejected(self):
        m = _machine()
        orig_q4 = [BitVecVal(0x100 + i, 32) for i in range(4)]
        orig_q5 = [BitVecVal(0x200 + i, 32) for i in range(4)]
        m.set_q("q4", orig_q4)
        m.set_q("q5", orig_q5)
        sp0 = m.r["sp"]
        thumb.step(m, 0, 4, "vpush", ["{d8, d9, d10, d11}"])
        self.assertEqual(m.r["sp"], sp0 - 32)
        m.set_q("q4", [BitVecVal(0, 32)] * 4)
        m.set_q("q5", [BitVecVal(0, 32)] * 4)
        thumb.step(m, 4, 4, "vpop", ["{d8-d11}"])
        self.assertEqual(m.r["sp"], sp0)
        self.assertEqual([simplify(v).as_long() for v in m.qreg("q4")], [0x100, 0x101, 0x102, 0x103])
        self.assertEqual([simplify(v).as_long() for v in m.qreg("q5")], [0x200, 0x201, 0x202, 0x203])
        with self.assertRaisesRegex(Unproved, "non-contiguous"):
            thumb.step(m, 8, 4, "vpush", ["{d8, d10}"])

    def test_mve_vldrw_alignment_oob_and_bx_return_guard(self):
        m = _machine()
        m.r["r0"] = Ptr("cv", 0)
        with self.assertRaisesRegex(Unproved, "unaligned 16-byte read"):
            thumb.step(m, 0, 4, "vldrw.u32", ["q0", "[r0, #2]"])
        with self.assertRaisesRegex(Unproved, "outside cv"):
            thumb.step(m, 0, 4, "vldrw.u32", ["q0", "[r0, #20]"])
        m.r["r0"] = BitVecVal(0xdeadbeef, 32)
        with self.assertRaisesRegex(Unproved, "non-return address"):
            thumb.step(m, 0, 2, "bx", ["r0"])
        self.assertEqual(thumb.step(m, 0, 2, "bx", ["lr"]), "ret")

    def test_mve_symbolic_caller_saved_q_catches_uninit_read(self):
        # Planted fault: reading caller-saved q1 before defining it must NOT
        # look like zero; with symbolic incoming q1, `veor q0, q0, q1` differs
        # from `q0` (satisfiable counterexample).
        m = _machine()
        cv_in = [BitVec(f"cv_{i}", 32) for i in range(4)]
        q1_in = [BitVec(f"q1_{i}", 32) for i in range(4)]
        m.set_q("q0", cv_in)
        m.set_q("q1", q1_in)
        thumb.step(m, 0, 4, "veor", ["q0", "q0", "q1"])
        s = Solver()
        s.add(m.qreg("q0")[0] != cv_in[0])
        self.assertNotEqual(s.check(), unsat)

    def test_upward_sp_invalidates_released_stack_slots(self):
        # On Cortex-M an exception taken after `add sp, sp, #4` can clobber
        # the released word; re-allocating and popping it must fail as unwritten.
        m = _machine()
        m.r["r4"] = BitVecVal(0x11223344, 32)
        thumb.step(m, 0, 4, "push.w", ["{r4}"])
        thumb.step(m, 4, 4, "add.w", ["sp", "sp", "#4"])
        thumb.step(m, 8, 4, "sub.w", ["sp", "sp", "#4"])
        with self.assertRaisesRegex(Unproved, "read of unwritten stack"):
            thumb.step(m, 12, 4, "pop.w", ["{r4}"])

    def test_scalar_only_machine_rejects_fp_mve_instructions(self):
        regions = {
            "cv": Region("cv", 32, False, lambda o: BitVecVal(0, 8), align=4),
            "stack": Region("stack", 1024, True, None, align=8),
            "return": Region("return", 0, False, None, align=4),
        }
        m = Machine({}, regions, allow_mve=False)
        with self.assertRaisesRegex(Unproved, "disallowed in scalar-only proof"):
            thumb.step(m, 0, 4, "vpush", ["{d8}"])

    def test_relocation_in_proved_interval_rejected(self):
        reloc_txt = (
            "RELOCATION RECORDS FOR [.debug_info]:\n"
            "00000014 R_ARM_ABS32  .text\n"
            "RELOCATION RECORDS FOR [.text]:\n"
            "00000014 R_ARM_THM_MOVW_ABS_NC  some_sym\n"
        )
        with self.assertRaisesRegex(Unproved, "unlinked relocation"):
            thumb.parse_relocations(reloc_txt, 0x0, 0x40, ".text")
        # Patch straddling entry (at 0x14, touching [0x14, 0x18)) intersects [0x16, 0x40).
        with self.assertRaisesRegex(Unproved, "unlinked relocation"):
            thumb.parse_relocations(reloc_txt, 0x16, 0x40, ".text")
        # Relocations in `.debug_info` or strictly outside [entry, stop) in `.text` are ignored.
        thumb.parse_relocations(reloc_txt, 0x40, 0x80, ".text")
        debug_only = "RELOCATION RECORDS FOR [.debug_info]:\n00000014 R_ARM_ABS32  .text\n"
        thumb.parse_relocations(debug_only, 0x0, 0x40, ".text")

    def test_shifted_ror_add_eor_and_invalid_shift_rejected(self):
        a = BitVec("a", 32)
        b = BitVec("b", 32)
        m = _machine()
        m.r["r0"] = a
        m.r["r1"] = b
        thumb.step(m, 0, 4, "add.w", ["r2", "r0", "r1", "ror #7"])
        thumb.step(m, 4, 4, "eor.w", ["r3", "r0", "r1", "ror #8"])
        s = Solver()
        s.add(m.r["r2"] != a + RotateRight(b, 7))
        self.assertEqual(s.check(), unsat)
        s2 = Solver()
        s2.add(m.r["r3"] != (a ^ RotateRight(b, 8)))
        self.assertEqual(s2.check(), unsat)
        with self.assertRaisesRegex(Unproved, "unmodelled add shift"):
            thumb.step(m, 8, 4, "add.w", ["r2", "r0", "r1", "lsl #1"])

    def test_subs_bne_flag_loop_and_stale_flag_invalidation(self):
        m = _machine()
        m.r["r3"] = BitVecVal(2, 32)
        thumb.step(m, 0, 4, "subs.w", ["r3", "r3", "#1"])
        self.assertEqual(thumb.step(m, 4, 4, "bne.w", ["0x20"]), 0x20)
        thumb.step(m, 8, 4, "subs.w", ["r3", "r3", "#1"])
        self.assertEqual(thumb.step(m, 12, 4, "bne.w", ["0x20"]), 16)
        # Non-flag-preserving instruction clears Z so a subsequent bne fails closed.
        thumb.step(m, 16, 4, "subs.w", ["r3", "r3", "#1"])
        thumb.step(m, 20, 4, "add.w", ["r0", "r3", "#1"])
        with self.assertRaisesRegex(Unproved, "unknown Z flag"):
            thumb.step(m, 24, 4, "bne.w", ["0x20"])
        # Symbolic subs result must be rejected.
        m.r["r4"] = BitVec("sym_steps", 32)
        with self.assertRaisesRegex(Unproved, "symbolic subs flag"):
            thumb.step(m, 28, 4, "subs.w", ["r4", "r4", "#1"])

    def test_adds_rejects_symbolic_flag(self):
        m = _machine()
        m.r["r4"] = BitVec("sym_steps", 32)
        with self.assertRaisesRegex(Unproved, "symbolic adds flag"):
            thumb.step(m, 0, 4, "adds.w", ["r4", "r4", "#1"])

    def test_bne_rejects_out_of_range_target(self):
        code = {
            0x0: (4, "subs.w", ["r0", "r0", "#1"]),
            0x4: (2, "bne", ["0x100"]),
            0x6: (2, "bx", ["lr"]),
        }
        regions = {
            "stack": Region("stack", 1024, True, None, align=8),
            "return": Region("return", 0, False, None, align=4),
        }
        m = Machine(code, regions, allow_mve=False)
        m.r["r0"] = BitVecVal(2, 32)
        with self.assertRaisesRegex(Unproved, "outside disassembled kernel"):
            thumb.run(m, 0x0)

    def test_subs_bne_loop_preserves_flag_across_str_and_counts_exact(self):
        code = {
            0x0: (4, "add.w", ["r1", "r1", "#7"]),
            0x4: (4, "subs.w", ["r3", "r3", "#1"]),
            0x8: (4, "str.w", ["r1", "[r2, #0]"]),
            0xC: (2, "bne", ["0x0"]),
            0xE: (2, "bx", ["lr"]),
        }
        regions = {
            "scratch": Region("scratch", 4, True, None, align=4),
            "stack": Region("stack", 1024, True, None, align=8),
            "return": Region("return", 0, False, None, align=4),
        }
        m = Machine(code, regions, allow_mve=False)
        m.r["r1"] = BitVecVal(0, 32)
        m.r["r2"] = Ptr("scratch", 0)
        m.r["r3"] = BitVecVal(5, 32)
        thumb.run(m, 0x0)
        s = Solver()
        s.add(m.r["r1"] != BitVecVal(35, 32))
        self.assertEqual(s.check(), unsat)

    def test_w36_bounds_and_unpack16_align1_reject_faults(self):
        msg_bytes = [BitVec(f"m{i}", 8) for i in range(36)]
        code_oob = {0x0: (4, "ldr.w", ["r0", "[r1, #36]"]), 0x4: (2, "bx", ["lr"])}
        m_oob = Machine(
            code_oob,
            {
                "msg9": Region("msg9", 36, False, lambda o: msg_bytes[o], align=4),
                "stack": Region("stack", 1024, True, None, align=8),
                "return": Region("return", 0, False, None, align=4),
            },
            allow_mve=False,
        )
        m_oob.r["r1"] = Ptr("msg9", 0)
        with self.assertRaises(Unproved):
            thumb.run(m_oob, 0x0)

        src_bytes = [BitVec(f"s{i}", 8) for i in range(64)]
        code_unalign = {0x0: (4, "ldr.w", ["r2", "[r0, #0]"]), 0x4: (2, "bx", ["lr"])}
        m_unalign = Machine(
            code_unalign,
            {
                "src": Region("src", 64, False, lambda o: src_bytes[o], align=1),
                "stack": Region("stack", 1024, True, None, align=8),
                "return": Region("return", 0, False, None, align=4),
            },
            allow_mve=False,
        )
        m_unalign.r["r0"] = Ptr("src", 0)
        with self.assertRaises(Unproved):
            thumb.run(m_unalign, 0x0)

    def test_per_function_section_disassemble_and_relocation_check(self):
        import inspect
        from pathlib import Path

        sig = inspect.signature(thumb.disassemble)
        self.assertIn("section", sig.parameters)
        self.assertIs(sig.parameters["section"].default, inspect.Parameter.empty)
        reloc_txt = (
            "RELOCATION RECORDS FOR [.text.other]:\n"
            "00000004 R_ARM_THM_MOVW_ABS_NC  foo\n"
            "RELOCATION RECORDS FOR [.text.blake3_servil_chain32_trunc16_thumbv8m]:\n"
            "00000008 R_ARM_THM_MOVW_ABS_NC  bar\n"
        )
        thumb.parse_relocations(reloc_txt, 0x0, 0x20, section=".text.unrelated")
        with self.assertRaisesRegex(Unproved, "unlinked relocation"):
            thumb.parse_relocations(
                reloc_txt,
                0x0,
                0x20,
                section=".text.blake3_servil_chain32_trunc16_thumbv8m",
            )
        repo_root = Path(__file__).resolve().parents[2]
        obj = thumb.assemble(str(repo_root / "c" / "blake3_scalar_thumbv8m.S"))
        with self.assertRaisesRegex(Unproved, "not found"):
            thumb.disassemble(obj, 0, 4, section=".text.does_not_exist")
        for s_file, syms in [
            (
                "c/blake3_scalar_thumbv8m.S",
                [
                    "blake3_servil_compress16a_thumbv8m",
                    "blake3_servil_compress8_w16a_thumbv8m",
                    "blake3_servil_compress8_w36a_thumbv8m",
                    "blake3_servil_compress8_w48a_thumbv8m",
                    "blake3_servil_compress8_w64a_thumbv8m",
                    "blake3_servil_unpack16_thumbv8m",
                ],
            ),
            (
                "c/blake3_mve_thumbv8m.S",
                [
                    "blake3_servil_compress4_mve",
                    "blake3_servil_compress4_xof_mve",
                    "blake3_servil_compress4_w4_mve",
                    "blake3_servil_compress4_w8_mve",
                    "blake3_servil_compress4_w12_mve",
                ],
            ),
        ]:
            text = (repo_root / s_file).read_text()
            for sym in syms:
                self.assertIn(f'.section .text.{sym},"ax",%progbits', text)


if __name__ == "__main__":
    unittest.main()
