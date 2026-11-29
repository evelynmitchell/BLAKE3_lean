#!/usr/bin/env python3
"""tools/contracts.py fails when a clause's check, its proof's text, or its control is gone."""
import os
import shutil
import tempfile
import unittest

import contracts


class Contracts(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.root = self.dir.name
        for c in contracts.CLAUSES:
            for path in [c["proof"][0]] + [p for p, _, _ in c["checks"]]:
                os.makedirs(os.path.join(self.root, os.path.dirname(path)), exist_ok=True)
                shutil.copy(os.path.join(contracts.ROOT, path), os.path.join(self.root, path))

    def tearDown(self):
        self.dir.cleanup()

    def edit(self, path, old, new):
        full = os.path.join(self.root, path)
        with open(full) as f:
            text = f.read()
        self.assertIn(old, text)
        with open(full, "w") as f:
            f.write(text.replace(old, new, 1))

    def test_the_tree_meets_every_clause(self):
        self.assertEqual(contracts.problems(contracts.CLAUSES), [])

    def test_a_deleted_check_fails(self):
        self.edit("src/ffi_output_aarch64.rs", 'assert!(groups <= 16, "output8 is proved for up to 16 groups");', "")
        (line,) = contracts.problems(contracts.CLAUSES, self.root)
        self.assertIn("NEON output8", line)

    def test_one_group_loop_left_unchecked_fails(self):
        self.edit("src/ffi_packed.rs", "crate::proved_groups(groups)", "groups as u64")
        self.assertTrue(any("3 of 4" in line for line in contracts.problems(contracts.CLAUSES, self.root)))

    def test_a_proof_clause_reworded_fails(self):
        self.edit("tools/verify/prove_output_aarch64.py", "MAX_NEON_GROUPS = 16", "MAX_NEON_GROUPS = 8")
        self.assertTrue(any("the proof's text" in line for line in contracts.problems(contracts.CLAUSES, self.root)))

    def test_a_missing_control_fails(self):
        clause = dict(contracts.CLAUSES[0], control="no_such_test_anywhere")
        self.assertTrue(any("no test named" in line for line in contracts.problems([clause])))


if __name__ == "__main__":
    unittest.main()
