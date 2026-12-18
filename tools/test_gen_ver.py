"""Version stamping in disposable repositories: no release or registry upload.

Cargo resolves four tiny path packages and writes their real lockfile. The
fixtures have no registry dependencies and never compile code.
"""
from pathlib import Path
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).with_name("gen-ver.py")
DEV = "0.8.0+dev"
MANIFESTS = {
    "version/Cargo.toml": ("blake3-servil-version", ""),
    "Cargo.toml": ("blake3-servil-core", 'blake3-servil-version = { version = "=0.8.0+dev", path = "version" }'),
    "threads/Cargo.toml": ("blake3-servil", 'blake3-servil-core = { version = "=0.8.0+dev", path = ".." }'),
}


class Versions(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir="/dev/shm" if Path("/dev/shm").is_dir() else None)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for path, (name, dependency) in MANIFESTS.items():
            manifest = self.root / path
            manifest.parent.mkdir(parents=True, exist_ok=True)
            # The core crate's manifest names the repository, as the real one does.
            repository = 'repository = "https://example.invalid/repo"\n' if path == "Cargo.toml" else ""
            manifest.write_text(f'[package]\nname = "{name}"\nversion = "{DEV}"\nedition = "2024"\n{repository}[dependencies]\n{dependency}\n')
            src = manifest.parent / "src"
            src.mkdir()
            (src / "lib.rs").write_text("")
        (self.root / "tools").mkdir()
        shutil.copyfile(SCRIPT, self.root / "tools/gen-ver.py")
        # The stamp reads its own commit as the release check will.
        shutil.copyfile(SCRIPT.with_name("release_artifacts.py"), self.root / "tools/release_artifacts.py")
        shutil.copyfile(SCRIPT.with_name("blake3_ref.py"), self.root / "tools/blake3_ref.py")
        (self.root / "CHANGELOG.md").write_text("# blake3-servil 0.8.0+" + "a" * 40 + ", against official BLAKE3\n")
        (self.root / "tools/release").mkdir()
        (self.root / "tools/release/Cargo.lock").write_text(
            f'version = 4\n'
            f'\n[[package]]\nname = "blake3-servil-version"\nversion = "{DEV}"\n'
            f'\n[[package]]\nname = "blake3-servil-core"\nversion = "{DEV}"\ndependencies = [\n "blake3-servil-version",\n]\n'
            f'\n[[package]]\nname = "blake3-servil"\nversion = "{DEV}"\ndependencies = [\n "blake3-servil-core",\n]\n'
        )
        support = tempfile.TemporaryDirectory(dir="/dev/shm" if Path("/dev/shm").is_dir() else None)
        self.addCleanup(support.cleanup)
        support_dir = Path(support.name)
        # Install a self-contained deterministic git-bolt stub + post-commit
        # hook outside self.root so fixture repos stay clean while exercising
        # the real digest-bound +blake3-<64-hex> default path even on CI
        # runners without git-bolt preinstalled.
        self.bolt_bin = support_dir / "bin"
        self.bolt_bin.mkdir()
        self.stub_bolt = self.bolt_bin / "git-bolt"
        self.stub_bolt.write_text(
            f"#!{sys.executable}\n"
            "import hashlib, subprocess, sys\n"
            "args = sys.argv[1:]\n"
            "cmd, rev = args[0], args[1]\n"
            'sha = subprocess.check_output(["git", "rev-parse", "--verify", rev + "^{commit}"], text=True).strip()\n'
            'raw = subprocess.check_output(["git", "cat-file", "-p", sha], text=True)\n'
            'if "bolt-tree blake3 " not in raw.split("\\n\\n", 1)[0]:\n'
            '    sys.stderr.write("error: unstamped commit\\n")\n'
            "    sys.exit(1)\n"
            'bid = hashlib.sha256(("bolt:" + sha).encode()).hexdigest()\n'
            'if cmd == "id": print(bid); sys.exit(0)\n'
            'if cmd in ("check", "verify"): print("OK", rev, bid); sys.exit(0)\n'
            "sys.exit(2)\n"
        )
        self.stub_bolt.chmod(0o755)
        hooks = support_dir / "hooks"
        hooks.mkdir()
        post_commit = hooks / "post-commit"
        post_commit.write_text(
            f"#!{sys.executable}\n"
            "import hashlib, subprocess\n"
            'sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()\n'
            'raw = subprocess.check_output(["git", "cat-file", "-p", sha], text=True)\n'
            'hdr, body = raw.split("\\n\\n", 1)\n'
            'if "bolt-tree blake3 " in hdr: raise SystemExit(0)\n'
            "lines = hdr.splitlines()\n"
            'tree = next(l.split()[1] for l in lines if l.startswith("tree "))\n'
            'parents = [l.split()[1] for l in lines if l.startswith("parent ")]\n'
            'tb3 = hashlib.sha256(("tree:" + tree).encode()).hexdigest()\n'
            'extra = [f"bolt-tree blake3 {tree} {tb3}"] + [f"bolt-parent blake3 " + hashlib.sha256(("p:" + p).encode()).hexdigest() for p in parents]\n'
            'new_raw = "\\n".join(lines + extra) + "\\n\\n" + body\n'
            'new_sha = subprocess.run(["git", "hash-object", "-t", "commit", "-w", "--stdin"], input=new_raw, text=True, check=True, capture_output=True).stdout.strip()\n'
            'ref = subprocess.run(["git", "symbolic-ref", "-q", "HEAD"], text=True, capture_output=True).stdout.strip() or "HEAD"\n'
            'subprocess.run(["git", "update-ref", ref, new_sha, sha], check=True)\n'
        )
        post_commit.chmod(0o755)
        self.git("init", "-q")
        self.git("config", "user.name", "Version test")
        self.git("config", "user.email", "version-test@example.invalid")
        self.git("config", "core.hooksPath", str(hooks))
        self.git("config", "commit.gpgsign", "false")
        # A clone's remote can hold a credential: nothing the stamp prints may show it.
        self.git("remote", "add", "origin", "https://someone:a-secret-token@example.invalid/a-clone")
        self.git("add", ".")
        self.git("commit", "-qm", "fixture")

    def _base_env(self, path=None, include_bolt=True):
        env = dict(os.environ, CARGO_NET_OFFLINE="true", GIT_CONFIG_GLOBAL="/dev/null", GIT_CONFIG_NOSYSTEM="1")
        parts = []
        if path:
            parts.append(str(path))
        if include_bolt:
            parts.append(str(self.bolt_bin))
        if parts:
            env["PATH"] = os.pathsep.join(parts + [env["PATH"]])
        return env

    def run_command(self, *args):
        return subprocess.run(args, cwd=self.root, text=True, capture_output=True, check=True,
                              env=self._base_env()).stdout.strip()

    def git(self, *args):
        return self.run_command("git", *args)

    def stamp(self, *args, succeeds=True, path=None, include_bolt=True):
        """Run the tool; `path`: a folder searched for programs before the others."""
        env = self._base_env(path=path, include_bolt=include_bolt)
        result = subprocess.run(["python3", "tools/gen-ver.py", *args], cwd=self.root,
                                text=True, capture_output=True, env=env)
        self.assertEqual(result.returncode == 0, succeeds, result.stdout + result.stderr)
        return result.stdout + result.stderr

    def test_release_and_dev_update_every_copy_and_lock(self):
        self.stamp("--check")
        parent = self.git("rev-parse", "HEAD")
        full = "99.1.2+" + parent
        output = self.stamp("99.1.2")
        version_commit = self.git("rev-parse", "HEAD")
        expected_bid = hashlib.sha256(("bolt:" + version_commit).encode()).hexdigest()
        expected_tag = f"v99.1.2+blake3-{expected_bid}"
        self.assertEqual(self.git("rev-parse", "HEAD^"), parent)
        self.assertEqual(self.git("rev-parse", expected_tag + "^{commit}"), version_commit)
        self.assertEqual(self.git("cat-file", "-t", "refs/tags/" + expected_tag), "tag")
        self.assertIn(expected_tag, output)
        self.assertIn(f'blake3-servil-core = {{ git = "https://example.invalid/repo", rev = "{version_commit}", version = "={full}" }}', output)
        self.assertIn(f'blake3-servil = {{ git = "https://example.invalid/repo", rev = "{version_commit}", version = "={full}" }}', output)
        self.assertNotIn("a-secret-token", output)
        self.assertNotIn("a-clone", output)
        for path in MANIFESTS:
            self.assertIn(f'version = "{full}"', (self.root / path).read_text())
        self.assertEqual((self.root / "tools/release/Cargo.lock").read_text().count(f'version = "{full}"'), 3)
        notes = (self.root / "CHANGELOG.md").read_text()
        self.assertTrue(notes.startswith(f"# blake3-servil {full},"))
        self.assertEqual(self.git("status", "--porcelain"), "")
        self.stamp("--check")
        self.git("commit", "--allow-empty", "-qm", "after the release")
        self.assertIn("past that release", self.stamp("--check", succeeds=False))
        self.stamp("--dev")
        self.stamp("--check")
        for path in MANIFESTS:
            self.assertIn('version = "99.1.2+dev"', (self.root / path).read_text())
        self.assertEqual((self.root / "CHANGELOG.md").read_text(), notes)
        self.assertEqual(self.git("status", "--porcelain"), "")

    def test_the_release_check_takes_the_version_commit_gen_ver_makes(self):
        # The two tools agree on what a version commit is: the stamp
        # check of the release's artifacts finds nothing in the commit
        # gen-ver makes, from a title in either form it can replace.
        import importlib.util

        spec = importlib.util.spec_from_file_location("release_artifacts", SCRIPT.with_name("release_artifacts.py"))
        release_artifacts = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(release_artifacts)
        for title in ("0.8.0+dev", "0.8.0+" + "a" * 40):
            with self.subTest(title=title):
                (self.root / "CHANGELOG.md").write_text(f"# blake3-servil {title}, against official BLAKE3\n")
                self.git("commit", "-qam", "the notes' title", "--allow-empty")
                code = self.git("rev-parse", "HEAD")
                number = "99.1." + str(len(title))
                out = self.stamp(number)
                tag = out.splitlines()[0].strip()
                self.assertRegex(tag, rf"^v{number}\+blake3-[0-9a-f]{{64}}$")
                orig_path = os.environ["PATH"]
                os.environ["PATH"] = f"{self.bolt_bin}{os.pathsep}{orig_path}"
                try:
                    release = release_artifacts.Release(tag, repo=str(self.root))
                finally:
                    os.environ["PATH"] = orig_path
                self.assertEqual(release.stamp_problems(code), [])
                self.stamp("--dev")

    def test_check_rejects_a_title_no_release_can_stamp(self):
        # The 0.10.0 candidate's: "+SHA" where the commit or "dev" goes.
        notes = self.root / "CHANGELOG.md"
        notes.write_text("# blake3-servil 0.8.0+SHA, against official BLAKE3\n")
        self.assertIn("CHANGELOG.md: its title must name a version", self.stamp("--check", succeeds=False))
        # The stamp replaces the whole token up to a space or a comma, so
        # the version must be that whole token: more after it would be lost.
        for more in ("dev-preview", "devx", "dev.1", "a" * 41, "a" * 40 + "-dirty"):
            with self.subTest(more=more):
                notes.write_text(f"# blake3-servil 0.8.0+{more}, against official BLAKE3\n")
                self.assertIn("CHANGELOG.md: its title must name a version", self.stamp("--check", succeeds=False))
        # Digits and spaces of other scripts are no part of a version: the
        # release check reads the title's bytes.
        for title in ("\uff10.\uff18.\uff10+dev, against official BLAKE3", "0.8.0+dev\u00a0against official BLAKE3"):
            with self.subTest(title=title):
                notes.write_text(f"# blake3-servil {title}\n")
                self.assertIn("CHANGELOG.md: its title must name a version", self.stamp("--check", succeeds=False))
        # A stamp refuses such a title too, before it replaces it: after,
        # the title would be the stamp's own, and look right.
        notes.write_text("# blake3-servil 0.8.0+dev-preview, against official BLAKE3\n")
        self.git("commit", "-qam", "a title no stamp may replace")
        before = {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file() and ".git" not in p.parts}
        self.assertIn("before a stamp replaces it", self.stamp("0.9.0", succeeds=False))
        self.assertEqual({p: p.read_bytes() for p in self.root.rglob("*") if p.is_file() and ".git" not in p.parts}, before, "a refused stamp writes nothing")
        for title in ("0.8.0+dev, against official BLAKE3", "0.8.0+dev against official BLAKE3", "0.8.0+dev", "0.8.0+" + "a" * 40 + ", against official BLAKE3"):
            with self.subTest(title=title):
                notes.write_text(f"# blake3-servil {title}\n")
                self.stamp("--check")

    def test_a_stamp_replaces_the_title_alone(self):
        # The title's version runs to a space, a comma or the line's end: a
        # title with nothing after its version once let the stamp run on
        # into the lines below it, up to their first space or comma.
        notes = self.root / "CHANGELOG.md"
        notes.write_text("# blake3-servil 0.8.0+dev\n\nFaster,\nand the same hashes.\n")
        self.git("commit", "-qam", "a title that ends with its version")
        self.stamp("0.9.0")
        title, rest = notes.read_text().split("\n", 1)
        self.assertRegex(title, r"^# blake3-servil 0\.9\.0\+[0-9a-f]{40}$")
        self.assertEqual(rest, "\nFaster,\nand the same hashes.\n")

    def test_the_check_and_the_stamp_end_the_title_where_a_line_feed_does(self):
        # Python's splitlines ends a line at a form feed, a next-line
        # character and others, and the stamp's pattern read through them:
        # the check saw "0.8.0+dev", and the stamp replaced "-preview" too.
        notes = self.root / "CHANGELOG.md"
        for end in ("\x0c", "\x1c", "\x85", "\u2028"):
            with self.subTest(end=repr(end)):
                notes.write_text(f"# blake3-servil 0.8.0+dev{end}-preview, against official BLAKE3\n")
                self.assertIn("CHANGELOG.md: its title must name a version", self.stamp("--check", succeeds=False))
        self.git("commit", "-qam", "a title that ends at a line separator no file ends a line with")
        before = {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file() and ".git" not in p.parts}
        self.assertIn("before a stamp replaces it", self.stamp("0.9.0", succeeds=False))
        self.assertEqual({p: p.read_bytes() for p in self.root.rglob("*") if p.is_file() and ".git" not in p.parts}, before, "a refused stamp writes nothing")

    def test_a_stamp_keeps_the_notes_line_ends(self):
        # A carriage return before each line feed stays: read as text and
        # written back, the notes lost them all, a change to every line.
        notes = self.root / "CHANGELOG.md"
        notes.write_bytes(b"# blake3-servil 0.8.0+dev, against official BLAKE3\r\n\r\nFaster.\r\n")
        self.git("commit", "-qam", "notes with carriage returns")
        self.stamp("0.9.0")
        title, rest = notes.read_bytes().split(b"\n", 1)
        self.assertRegex(title, rb"^# blake3-servil 0\.9\.0\+[0-9a-f]{40}, against official BLAKE3\r$")
        self.assertEqual(rest, b"\r\nFaster.\r\n")
        # With nothing after the version but the carriage return, the title
        # is not one the pattern knows, and nothing is stamped.
        notes.write_bytes(b"# blake3-servil 0.8.0+dev\r\n\r\nFaster.\r\n")
        self.assertIn("CHANGELOG.md: its title must name a version", self.stamp("--check", succeeds=False))

    def files(self):
        return {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file() and ".git" not in p.parts and "__pycache__" not in p.parts}

    def stand_in(self, bin, program, script):
        """A program of that name in `bin` (a folder to search first):
        `script` is its shell, in which $real is the program it stands for."""
        path = Path(bin) / program
        path.write_text(f"#!/bin/sh\nreal={shutil.which(program)}\n{script}\n")
        path.chmod(0o755)

    def test_a_stamp_that_stops_touches_nothing_but_its_own_files(self):
        # Someone saves a file of theirs while the stamp runs, and the
        # stamp then stops. It must put only its own stamped files back,
        # leaving their work intact.
        theirs = self.root / "threads/src/lib.rs"
        saves = "echo '// their work' >> threads/src/lib.rs"
        with tempfile.TemporaryDirectory() as bin:
            self.stand_in(bin, "git", f'[ "$1" = commit ] && {{ {saves}; echo "git: no commit today" >&2; exit 1; }}\nexec $real "$@"')
            head, before = self.git("rev-parse", "HEAD"), self.files()
            out = self.stamp("0.9.0", succeeds=False, path=bin)
            self.assertIn("no commit today", out)
            self.assertEqual(self.git("rev-parse", "HEAD"), head)
            self.assertEqual(self.git("tag", "-l"), "")
            self.assertEqual(theirs.read_text(), "// their work\n", "their work is as they saved it")
            self.assertEqual(self.git("status", "--porcelain", "--untracked-files=no"), "M threads/src/lib.rs")
            theirs.write_text("")
            self.assertEqual(self.files(), before)

    def test_a_stamp_whose_commit_or_tag_git_refuses_is_undone(self):
        # The commit can be refused (no identity, a lock on the index) and
        # so can the tag (one of that name stands, a lock on the refs): the
        # one left the files stamped with no commit, the other a commit no
        # tag names.
        for refused in ("commit", "tag"):
            with self.subTest(refused=refused), tempfile.TemporaryDirectory() as bin:
                # (`git tag -l` lists the tags, and is let through.)
                self.stand_in(bin, "git", f'[ "$1" = {refused} ] && [ "$2" != -l ] && {{ echo "git: no {refused} today" >&2; exit 1; }}\nexec $real "$@"')
                head, before = self.git("rev-parse", "HEAD"), self.files()
                out = self.stamp("0.9.0", succeeds=False, path=bin)
                self.assertIn(f"no {refused} today", out)
                self.assertEqual(self.git("rev-parse", "HEAD"), head)
                self.assertEqual(self.git("tag", "-l"), "")
                self.assertEqual(self.git("status", "--porcelain", "--untracked-files=no"), "")
                self.assertEqual(self.files(), before)

    def test_a_refused_stamp_is_left_where_the_branch_has_moved_on(self):
        # Another commit lands on the stamp's before its tag is refused:
        # taking the stamp back would take that commit with it. Nothing is
        # moved, and the stamp says what it left.
        with tempfile.TemporaryDirectory() as bin:
            self.stand_in(bin, "git", '[ "$1" = tag ] && [ "$2" != -l ] && { $real commit -q --allow-empty -m "their commit"; echo "git: no tag today" >&2; exit 1; }\nexec $real "$@"')
            head = self.git("rev-parse", "HEAD")
            out = self.stamp("0.9.0", succeeds=False, path=bin)
            self.assertIn("is left where it is: the branch has moved on", out)
            self.assertEqual(self.git("log", "-1", "--format=%s"), "their commit")
            self.assertEqual(self.git("log", "-1", "--format=%s", "HEAD^"), f"Version 0.9.0+{head}")
            self.assertEqual(self.git("rev-parse", "HEAD^^"), head)
            self.assertEqual(self.git("tag", "-l"), "")
            self.assertEqual(self.git("status", "--porcelain", "--untracked-files=no"), "")

    def test_a_stamp_writes_nothing_where_a_line_to_replace_is_missing(self):
        # A manifest's line is not as the stamp expects (carriage returns):
        # a stamp refuses it without writing anything.
        raw = (self.root / "threads/Cargo.toml").read_bytes().replace(b"\n", b"\r\n")
        (self.root / "threads/Cargo.toml").write_bytes(raw)
        self.git("commit", "-qam", "a manifest with carriage returns")
        before = self.files()
        said = self.stamp("0.9.0", succeeds=False)
        self.assertIn("threads/Cargo.toml: no line matches", said)
        self.assertIn("nothing is written", said)
        self.assertEqual(self.files(), before)
        self.assertEqual(self.git("tag", "-l"), "")

    def test_stale_or_concurrent_index_lock_never_leaves_tree_stamped(self):
        # 1. Pre-existing .git/index.lock stops before any file is written.
        lock = self.root / ".git/index.lock"
        head, before = self.git("rev-parse", "HEAD"), self.files()
        lock.write_bytes(b"")
        try:
            said = self.stamp("0.9.0", succeeds=False)
            self.assertIn("git index is locked", said)
            self.assertIn("nothing is written", said)
            self.assertEqual(self.files(), before)
            self.assertEqual(self.git("rev-parse", "HEAD"), head)
        finally:
            lock.unlink(missing_ok=True)
        # 2. A lock appearing mid-stamp (when git commit runs) causes git
        # checkout in put_back to fail too; byte-snapshot fallback still
        # restores every stamped file on disk (#465).
        with tempfile.TemporaryDirectory() as bin:
            self.stand_in(bin, "git", f'[ "$1" = commit ] && : > "{lock}"\nexec $real "$@"')
            try:
                self.stamp("0.9.0", succeeds=False, path=bin)
            finally:
                lock.unlink(missing_ok=True)
            self.assertEqual(self.files(), before)
            self.assertEqual(self.git("rev-parse", "HEAD"), head)
            self.assertEqual(self.git("tag", "-l"), "")

    def test_interrupt_after_tag_creation_removes_dangling_tag_and_undoes_stamp(self):
        # Simulate an interrupt / failure immediately after `git tag` writes
        # the tag: rollback must delete the tag it created and undo the commit
        # atomically (#465).
        with tempfile.TemporaryDirectory() as bin:
            self.stand_in(bin, "git", '[ "$1" = tag ] && [ "$2" != -l ] && { $real "$@"; echo "interrupted after tag" >&2; exit 130; }\nexec $real "$@"')
            head, before = self.git("rev-parse", "HEAD"), self.files()
            out = self.stamp("0.9.0", succeeds=False, path=bin)
            self.assertIn("the stamp is undone: no tag is made", out)
            self.assertEqual(self.git("rev-parse", "HEAD"), head)
            self.assertEqual(self.git("tag", "-l"), "", "dangling tag must be removed on rollback")
            self.assertEqual(self.files(), before)

    def test_atomic_rollback_preserves_concurrent_commit_on_update_ref(self):
        # A concurrent commit lands right as rollback invokes `git update-ref`:
        # update-ref's <oldvalue> CAS must reject the rollback without touching
        # the concurrent commit (#465).
        with tempfile.TemporaryDirectory() as bin:
            self.stand_in(
                bin,
                "git",
                '[ "$1" = tag ] && [ "$2" != -l ] && { echo "tag refused" >&2; exit 1; }\n'
                '[ "$1" = update-ref ] && [ "$2" != -d ] && { $real commit -q --allow-empty -m "raced commit"; }\n'
                'exec $real "$@"',
            )
            head = self.git("rev-parse", "HEAD")
            out = self.stamp("0.9.0", succeeds=False, path=bin)
            self.assertIn("is left where it is: the branch has moved on", out)
            self.assertEqual(self.git("log", "-1", "--format=%s"), "raced commit")
            self.assertEqual(self.git("rev-parse", "HEAD^^"), head)
            self.assertEqual(self.git("tag", "-l"), "")

    def test_check_holds_a_version_commits_title_to_its_release(self):
        self.stamp("99.2.0")
        self.stamp("--check")
        notes = self.root / "CHANGELOG.md"
        stamped = notes.read_text()
        for title in ("0.8.0+dev", "0.8.0+" + "a" * 40, "99.2.0+dev"):
            with self.subTest(title=title):
                notes.write_text(f"# blake3-servil {title}, against official BLAKE3\n")
                self.assertIn("CHANGELOG.md: its title names the release 99.2.0+", self.stamp("--check", succeeds=False))
        notes.write_text(stamped)
        self.stamp("--check")

    def test_check_rejects_each_stale_copy(self):
        cases = [(path, f'version = "{DEV}"') for path in MANIFESTS if path != "Cargo.toml"]
        cases += [(path, f'version = "={DEV}"') for path in ("Cargo.toml", "threads/Cargo.toml")]
        cases += [("tools/release/Cargo.lock", DEV)]
        for path, old in cases:
            with self.subTest(path=path, old=old):
                file = self.root / path
                original = file.read_text()
                file.write_text(original.replace(old, old.replace(DEV, "0.7.0+dev"), 1))
                self.assertIn(path, self.stamp("--check", succeeds=False))
                file.write_text(original)
        self.stamp("--check")

    def test_dirty_tree_is_unchanged(self):
        file = self.root / "threads/src/lib.rs"
        file.write_text("// unfinished work\n")
        before = self.git("diff", "HEAD")
        self.assertIn("tree must be clean", self.stamp("99.1.2", succeeds=False))
        self.assertEqual(self.git("diff", "HEAD"), before)
        self.assertEqual(self.git("tag", "-l"), "")

    def test_a_version_is_three_numbers_in_ascii_digits(self):
        """Python's \\d takes every script's digits, and int() reads them:
        a version typed in another script's passed the argument's check and
        was written into the manifests, for Cargo to refuse."""
        head = self.git("rev-parse", "HEAD")
        for version in ("\u0669\u0669.\u0661.\u0662", "99.1", "99.1.2.3", "v99.1.2", "99.1.x", "", "01.2.3", "1.02.3"):
            self.assertIn("usage: python3 tools/gen-ver.py", self.stamp(version, succeeds=False), version)
            self.assertEqual((self.git("rev-parse", "HEAD"), self.git("status", "--porcelain")), (head, ""), version)
        # Numeric components past u64::MAX must be rejected before any write.
        overflow = f"1.0.{1 << 64}"
        self.assertIn("u64", self.stamp(overflow, succeeds=False))
        self.assertEqual((self.git("rev-parse", "HEAD"), self.git("status", "--porcelain")), (head, ""))
        self.assertEqual(self.git("tag", "-l"), "")

    def test_a_manifest_without_its_repository_still_stamps(self):
        manifest = self.root / "Cargo.toml"
        manifest.write_text(manifest.read_text().replace('repository = "https://example.invalid/repo"\n', ""))
        self.git("commit", "-qam", "no repository in the manifest")
        output = self.stamp("99.1.2")
        self.assertIn("blake3-servil-core = { git = \"<this repository's URL>\", rev = ", output)
        self.assertNotIn("a-secret-token", output)

    def test_a_repository_taken_from_the_workspace_is_no_address_to_print(self):
        manifest = self.root / "Cargo.toml"
        others = sorted(str(m.parent.relative_to(self.root)) for m in self.root.rglob("Cargo.toml") if m.parent != self.root)
        workspace = f'[workspace]\nexclude = {others!r}\n[workspace.package]\nrepository = "https://example.invalid/public"\n'.replace("'", '"')
        manifest.write_text(workspace + manifest.read_text().replace('repository = "https://example.invalid/repo"\n', "repository.workspace = true\n"))
        self.git("commit", "-qam", "the repository from the workspace")
        output = self.stamp("99.1.2")
        self.assertIn("blake3-servil-core = { git = \"<this repository's URL>\", rev = ", output)
        self.assertNotIn("workspace", output)

    def test_a_tag_that_is_no_release_does_not_stop_a_stamp(self):
        self.git("tag", "vpreview")
        self.git("tag", "v999-draft")
        self.stamp("99.1.2")

    def test_version_must_advance(self):
        self.git("tag", "v99.1.2+blake3-" + "a" * 64)
        before = self.git("rev-parse", "HEAD")
        self.assertIn("not newer", self.stamp("99.1.2", succeeds=False))
        self.assertEqual(self.git("rev-parse", "HEAD"), before)
        self.assertEqual(self.git("status", "--porcelain"), "")

    def test_missing_or_failing_git_bolt_fails_closed_and_rolls_back(self):
        head, before = self.git("rev-parse", "HEAD"), self.files()
        with tempfile.TemporaryDirectory() as bin:
            bad_bolt = Path(bin) / "git-bolt"
            bad_bolt.write_text("#!/bin/sh\necho 'git-bolt: check failed' >&2\nexit 1\n")
            bad_bolt.chmod(0o755)
            out = self.stamp("99.3.0", succeeds=False, path=bin)
            self.assertIn("the stamp is undone: no tag is made", out)
            self.assertIn("git-bolt check failed", out)
            self.assertEqual(self.git("rev-parse", "HEAD"), head)
            self.assertEqual(self.git("tag", "-l"), "")
            self.assertEqual(self.files(), before)

    def test_allow_sha1_tag_explicit_opt_in(self):
        parent = self.git("rev-parse", "HEAD")
        out = self.stamp("99.4.0", "--allow-sha1-tag")
        version_commit = self.git("rev-parse", "HEAD")
        legacy_tag = f"v99.4.0+{parent}"
        self.assertEqual(out.splitlines()[0].strip(), legacy_tag)
        self.assertEqual(self.git("rev-parse", legacy_tag + "^{commit}"), version_commit)


if __name__ == "__main__":
    unittest.main()
