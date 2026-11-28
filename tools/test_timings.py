#!/usr/bin/env python3
"""tools/timings.py's verdicts: a slower run shows, a usual one does not, and failures and other machines never set the usual time."""
import os
import subprocess
import sys
import tempfile
import unittest

import timings


class Verdicts(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.dir.name, "timings.tsv")
        os.environ["BLAKE3_MACHINE"] = "test-machine"

    def tearDown(self):
        del os.environ["BLAKE3_MACHINE"]
        self.dir.cleanup()

    def runs(self, name, seconds, passed=True):
        for s in seconds:
            timings.record(name, s, passed, self.path)

    def test_a_first_run_has_no_usual_time(self):
        self.assertEqual(timings.record("p", 10, True, self.path), (None, False))

    def test_a_run_well_past_the_median_is_slower(self):
        self.runs("p", [10, 11, 9, 10, 10])
        usual, slower = timings.record("p", 20, True, self.path)
        self.assertEqual(usual, 10)
        self.assertTrue(slower)

    def test_a_run_within_the_margin_is_not(self):
        self.runs("p", [10, 11, 9, 10, 10])
        self.assertEqual(timings.record("p", 16, True, self.path), (10, False))

    def test_only_the_last_five_passing_runs_set_the_usual_time(self):
        self.runs("p", [100, 100, 10, 10, 10, 10, 10])
        self.assertEqual(timings.record("p", 10, True, self.path)[0], 10)

    def test_a_failed_run_neither_sets_the_usual_time_nor_is_compared(self):
        self.runs("p", [10] * 5)
        self.runs("p", [1000], passed=False)
        self.assertEqual(timings.record("p", 1000, False, self.path), (None, False))
        self.assertEqual(timings.record("p", 10, True, self.path), (10, False))

    def test_another_machines_times_are_not_this_ones(self):
        self.runs("p", [10] * 5)
        os.environ["BLAKE3_MACHINE"] = "other-machine"
        self.assertEqual(timings.record("p", 100, True, self.path), (None, False))

    def test_run_exits_as_its_command_does_and_records_it(self):
        env = dict(os.environ, BLAKE3_TIMINGS=self.path)
        tool = os.path.join(os.path.dirname(os.path.abspath(__file__)), "timings.py")
        code = subprocess.run([sys.executable, tool, "run", "x", "--", "sh", "-c", "exit 7"], env=env, capture_output=True).returncode
        self.assertEqual(code, 7)
        (_, name, where, _, _, passed), = timings.history(self.path)
        self.assertEqual((name, where, passed), ("x", "test-machine", False))


if __name__ == "__main__":
    unittest.main()
