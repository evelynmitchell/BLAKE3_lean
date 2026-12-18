"""Completeness gate for tools/verify (#633, #634): ensures no new assembly
generator, proved ISA, or Tier 2 verifier can land half-wired.

Checks automatically from the repository tree (no hardcoded allowlist of
generators or proof drivers to forget):
1. Every generated assembly file in `c/*.S` has its `tools/gen_*.py`
   script in both `long-proofs.sh`'s `inputs=$(...)` cache key and its
   `run generated` byte-match command.
2. Every `tools/verify/prove_*.py` driver is invoked by `long-proofs.sh`.
3. Every ISA verifier machine (`aarch64.py`, `x86.py`, `riscv64.py`,
   `thumb.py` — or any new `prove_<isa>.py` family) has:
   - a matching `cross_check*.py` instruction-model cross-checker,
   - planted-fault coverage (`mutants.py` or a `test_<isa>.py` unit suite),
   - and every Tier 2 proof + cross-checker (`prove_riscv.py`,
     `prove_thumb.py`) is executed in `.github/workflows/ci.yml`.
"""

from pathlib import Path
import re
import unittest

REPO = Path(__file__).resolve().parents[2]
VERIFY = REPO / "tools" / "verify"


class VerifyCompletenessTests(unittest.TestCase):
    def setUp(self):
        self.long_proofs = (VERIFY / "long-proofs.sh").read_text()
        self.ci = (REPO / ".github" / "workflows" / "ci.yml").read_text()
        self.mutants = (VERIFY / "mutants.py").read_text()

    def test_every_generated_asm_file_is_in_long_proofs_inputs_and_cmp(self):
        inputs_lines = [l for l in self.long_proofs.splitlines() if l.startswith("inputs=")]
        self.assertEqual(len(inputs_lines), 1)
        inputs_line = inputs_lines[0]
        gen_lines = [l for l in self.long_proofs.splitlines() if l.startswith("run generated ")]
        self.assertEqual(len(gen_lines), 1)
        gen_line = gen_lines[0]

        gen_re = re.compile(r"tools/(gen_[a-zA-Z0-9_]+\.py)")
        checked = 0
        for asm in sorted((REPO / "c").glob("*.S")):
            head = "\n".join(asm.read_text().splitlines()[:10])
            m = gen_re.search(head)
            if not m:
                continue
            gen_script = f"tools/{m.group(1)}"
            checked += 1
            self.assertTrue((REPO / gen_script).exists(), f"{asm.name} names missing {gen_script}")
            self.assertIn(gen_script, inputs_line, f"{gen_script} missing from long-proofs.sh inputs=")
            self.assertIn(f"{gen_script} | cmp - c/{asm.name}", gen_line, f"{asm.name} missing from long-proofs.sh run generated")
        self.assertGreaterEqual(checked, 15, "expected at least 15 generated assembly files")

    def test_every_prove_driver_is_in_long_proofs(self):
        drivers = sorted(p.name for p in VERIFY.glob("prove_*.py"))
        self.assertTrue(drivers)
        direct = {d for d in drivers if d in self.long_proofs}
        for drv in drivers:
            if drv in direct:
                continue
            mod = drv.removesuffix(".py")
            imported_by_direct = any(
                f"import {mod}" in (VERIFY / parent).read_text()
                for parent in direct
            )
            self.assertTrue(
                imported_by_direct,
                f"tools/verify/{drv} is neither invoked by long-proofs.sh nor imported by a proved driver",
            )

    def test_every_isa_family_has_cross_checker_and_planted_fault_coverage(self):
        # Discover ISA families from machine/prover files: any prove_<isa>.py
        # or cross_check_<isa>.py identifies a target family.
        families = {
            "aarch64": ("cross_check.py", "mutants.py"),
            "x86": ("cross_check_x86.py", "mutants.py"),
            "riscv": ("cross_check_riscv.py", "mutants.py"),
            "thumb": ("cross_check_thumb.py", "test_thumb.py"),
        }
        # Fail closed if a brand-new prove_<family>.py appears outside known families.
        known_tokens = {"aarch64", "x86", "riscv", "thumb", "hybrid", "sme2", "block", "output", "output8", "packed"}
        for drv in VERIFY.glob("prove_*.py"):
            stem = drv.stem.removeprefix("prove_")
            head = stem.split("_")[0]
            self.assertIn(
                head,
                known_tokens,
                f"new proof driver {drv.name} introduced an unregistered ISA family {head!r}: "
                "register its cross-checker, planted-fault controls, and CI job in test_verify_completeness.py",
            )
        combined = self.long_proofs + "\n" + self.ci
        for fam, (cc_file, fault_file) in families.items():
            self.assertTrue((VERIFY / cc_file).exists(), f"{fam} missing cross-checker {cc_file}")
            self.assertRegex(combined, rf"tools/verify/{re.escape(cc_file)}(?!\w)", f"{cc_file} not wired into long-proofs.sh or ci.yml")
            self.assertTrue((VERIFY / fault_file).exists(), f"{fam} missing planted-fault file {fault_file}")
            if fault_file == "mutants.py":
                self.assertIn(f"{fam}_mutant_jobs" if fam != "aarch64" else "def mutants(", self.mutants, f"{fam} missing mutant controls in mutants.py")

    def test_tier2_proofs_and_cross_checks_run_in_ci(self):
        for required in (
            "tools/verify/prove_riscv.py",
            "tools/verify/cross_check_riscv.py",
            "tools/gen_riscv_scalar.py | cmp - c/blake3_scalar_riscv64.S",
            "tools/gen_riscv_rvv.py | cmp - c/blake3_rvv_riscv64.S",
            "tools/verify/prove_thumb.py",
            "tools/verify/cross_check_thumb.py",
            "tools/gen_thumb_scalar.py | cmp - c/blake3_scalar_thumbv8m.S",
            "tools/gen_mve.py | cmp - c/blake3_mve_thumbv8m.S",
        ):
            self.assertIn(required, self.ci, f"{required!r} must run in .github/workflows/ci.yml")


    def test_every_isa_verifier_uses_shared_mem_contract(self):
        """Every ISA machine model must delegate memory-access safety to mem_contract.check_memory_access
        (or inherit aarch64.Machine, as x86.py does) so #634-class omissions cannot recur."""
        for fname in ("aarch64.py", "thumb.py", "riscv64.py"):
            txt = (VERIFY / fname).read_text()
            self.assertIn("mem_contract.check_memory_access", txt, f"{fname} must use shared mem_contract.check_memory_access")
        x86_txt = (VERIFY / "x86.py").read_text()
        self.assertIn("super().access(", x86_txt, "x86.py must delegate access() to aarch64.Machine")

    def test_land_proof_inputs_cover_all_check_builds_generators(self):
        import sys
        tools_dir = str(REPO / "tools")
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        import land
        cb = (REPO / "tools" / "check-builds.sh").read_text()
        gens = sorted(set(re.findall(r"tools/gen_[A-Za-z0-9_]+\.py", cb)))
        self.assertTrue(gens, "check-builds.sh should list generators")
        for g in gens:
            self.assertIn(g, land.PROOF_INPUTS, f"{g} missing from land.PROOF_INPUTS")


if __name__ == "__main__":
    unittest.main()
