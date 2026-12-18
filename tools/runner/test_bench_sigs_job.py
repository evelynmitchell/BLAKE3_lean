"""Tests for runner.bench_sigs (`devonjonte/bench-sigs`, ops #51)."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runner


class FakeRun:
    def __init__(self):
        self.synced = []
        self.commands = []

    def sync(self, url, dest, commit):
        dest.mkdir(parents=True, exist_ok=True)
        self.synced.append((url, dest, commit))

    def run(self, cmd, cwd=None, capture=False, extra_env=None):
        self.commands.append((list(cmd), Path(cwd) if cwd else None, dict(extra_env or {})))
        if "--contender" in cmd:
            c = cmd[cmd.index("--contender") + 1]
            pad = cmd[cmd.index("--layout-pad") + 1]
            return f"row\t{c}\t{pad}\n"
        return "" if capture else None


class BenchSigsJobTests(unittest.TestCase):
    def test_default_schema_builds_self_tests_and_writes_results_tsv(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = FakeRun()
            out = root / "out"
            out.mkdir()
            job = {
                "type": "bench-sigs",
                "repo": "https://github.com/devonjonte/bench-sigs",
                "commit": "a" * 40,
                "rounds": 2,
                "time_limit_seconds": 1800,
            }
            with patch.object(runner, "CHECKOUTS", root / "checkouts"):
                verdict = runner.bench_sigs(job, run, root / "work", out)
            self.assertEqual(verdict, "ok")
            self.assertEqual(len(run.synced), 1)
            self.assertEqual(run.synced[0][0], runner.BENCH_SIGS_URL)
            self.assertEqual(run.synced[0][2], "a" * 40)

            build_cmd, _, build_env = next(x for x in run.commands if x[0][:2] == ["cargo", "build"])
            self.assertEqual(build_cmd, ["cargo", "build", "--release"])
            self.assertEqual(build_env["BENCH_SIGS_DEPS"], str(root / "checkouts" / "bench-sigs-deps"))
            self.assertTrue(build_env["PATH"].startswith(str(Path(sys.executable).parent) + ":"))

            self.assertTrue(any(cmd[-1] == "--self-test" for cmd, _, _ in run.commands))
            tsv = (out / "results.tsv").read_text()
            self.assertIn("=== BEGIN_RUN round=0 contender=signet ===", tsv)
            self.assertIn("row\tsignet\t0\n", tsv)
            self.assertIn("=== END_RUN round=0 contender=signet ===", tsv)
            self.assertIn("=== BEGIN_RUN round=1 contender=faest_em_128s ===", tsv)
            self.assertIn("row\tfaest_em_128s\t512\n", tsv)
            self.assertIn("=== END_RUN round=1 contender=faest_em_128s ===", tsv)

    def test_rejects_unlisted_repo_and_invalid_rounds(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            out.mkdir()
            with patch.object(runner, "CHECKOUTS", root / "checkouts"):
                with self.assertRaises(AssertionError):
                    runner.bench_sigs({"type": "bench-sigs", "repo": "https://example.com/evil.git", "commit": "a" * 40}, FakeRun(), root, out)
                with self.assertRaises(AssertionError):
                    runner.bench_sigs({"type": "bench-sigs", "commit": "a" * 40, "rounds": 0}, FakeRun(), root, out)
                with self.assertRaises(AssertionError):
                    runner.bench_sigs({"type": "bench-sigs", "commit": "a" * 40, "rounds": True}, FakeRun(), root, out)

    def test_registered_as_timed_handler(self):
        self.assertIn("bench-sigs", runner.TIMED)
        self.assertIs(runner.HANDLERS["bench-sigs"], runner.bench_sigs)


if __name__ == "__main__":
    unittest.main()
