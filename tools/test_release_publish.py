"""Unit tests and planted-fault controls for tools/release_publish.py."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import blake3_ref  # noqa: E402
import release_publish  # noqa: E402


class TestReleasePublish(unittest.TestCase):
    def test_verify_manifest_versions_enforces_all_three_and_parent(self) -> None:
        sha = "a" * 40
        full = f"0.18.0+{sha}"
        good = {m: f'[package]\nversion = "{full}"\n' for m in release_publish.MANIFESTS}
        self.assertEqual(release_publish.verify_manifest_versions(good, sha), ("0.18.0", full))

        # Planted fault: +dev rejected
        bad_dev = dict(good)
        bad_dev["Cargo.toml"] = '[package]\nversion = "0.18.0+dev"\n'
        with self.assertRaises(ValueError):
            release_publish.verify_manifest_versions(bad_dev, sha)

        # Planted fault: version/Cargo.toml skew rejected
        bad_skew = dict(good)
        bad_skew["version/Cargo.toml"] = f'[package]\nversion = "0.17.0+{sha}"\n'
        with self.assertRaises(ValueError):
            release_publish.verify_manifest_versions(bad_skew, sha)

        # Planted fault: parent SHA mismatch rejected
        with self.assertRaises(ValueError):
            release_publish.verify_manifest_versions(good, "b" * 40)

    def test_digest_bound_tag_and_url_encoding(self) -> None:
        tag = release_publish.digest_bound_tag("0.18.0", "f" * 64)
        self.assertEqual(tag, "v0.18.0+blake3-" + ("f" * 64))
        url = release_publish.release_tag_url("servil-software-factory", "BLAKE3", tag)
        self.assertEqual(
            url,
            "https://github.com/servil-software-factory/BLAKE3/releases/tag/v0.18.0%2Bblake3-" + ("f" * 64),
        )
        with self.assertRaises(ValueError):
            release_publish.digest_bound_tag("0.18.0", "not-64-hex")

    def test_sparse_index_url_and_exact_plus_sha_version_matching(self) -> None:
        self.assertEqual(
            release_publish.sparse_index_url("blake3-servil-version"),
            "https://index.crates.io/bl/ak/blake3-servil-version",
        )
        full = "0.18.0+" + ("c" * 40)
        body = (
            '{"name":"blake3-servil-core","vers":"0.18.0","yanked":false}\n'
            f'{{"name":"blake3-servil-core","vers":"{full}","yanked":true}}\n'
        )
        # Yanked exact version or bare 0.18.0 must NOT match full_ver
        self.assertFalse(release_publish.sparse_index_has_version(body, full))
        body += f'{{"name":"blake3-servil-core","vers":"{full}","yanked":false}}\n'
        self.assertTrue(release_publish.sparse_index_has_version(body, full))

    def test_extract_changelog_section_and_hygiene(self) -> None:
        sha1 = "a" * 40
        sha2 = "b" * 40
        cl = (
            f"# blake3-servil 0.18.0+{sha2}, against blake3-servil 0.17.0\n\n"
            "## Added\n\n- Respin B with Z3-proved SME2 Merkle16 kernel.\n\n"
            f"# blake3-servil 0.18.0+{sha1}, against blake3-servil 0.17.0\n\n"
            "## Added\n\n- Respin A old notes.\n\n"
            "# blake3-servil 0.17.0\n\nOlder release.\n"
        )
        sec = release_publish.extract_changelog_section(cl, f"0.18.0+{sha1}")
        self.assertIn("Respin A", sec)
        self.assertNotIn("Respin B", sec)
        self.assertNotIn("Older release", sec)
        with self.assertRaises(ValueError):
            release_publish.extract_changelog_section(cl, "0.18.0+" + ("c" * 40))
        release_publish.check_notes_hygiene(sec)

        for bad in ("trusted build", "untrusted input", "trustworthy crate", "__trusted__"):
            with self.assertRaises(ValueError):
                release_publish.check_notes_hygiene(f"Release note with {bad}.")

    def test_verify_dist_inventory_checks_sha256_b3_filenames_png_and_staged_parity(self) -> None:
        full_ver = "0.18.0+" + ("b" * 40)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dist = root / "dist"
            staged = root / "staged"
            dist.mkdir()
            staged.mkdir()
            for crate in release_publish.CRATES_ORDER:
                cname = f"{crate}-{full_ver}.crate"
                raw = f"archive:{crate}".encode()
                (dist / cname).write_bytes(raw)
                (staged / cname).write_bytes(raw)
                (dist / f"{cname}.sha256").write_text(
                    f"{hashlib.sha256(raw).hexdigest()}  {cname}\n", encoding="utf-8"
                )
                (dist / f"{cname}.b3").write_text(
                    f"{blake3_ref.blake3_hex(raw)}  {cname}\n", encoding="utf-8"
                )
            self.assertEqual(len(release_publish.verify_dist_inventory(dist, full_ver, staged)), 9)

            # Planted fault 1: corrupted sha256 sidecar
            bad_sha = dist / f"blake3-servil-core-{full_ver}.crate.sha256"
            orig_sha = bad_sha.read_text(encoding="utf-8")
            bad_sha.write_text(("e" * 64) + f"  blake3-servil-core-{full_ver}.crate\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                release_publish.verify_dist_inventory(dist, full_ver, staged)
            bad_sha.write_text(orig_sha, encoding="utf-8")

            # Planted fault 2: corrupted .b3 sidecar
            bad_b3 = dist / f"blake3-servil-core-{full_ver}.crate.b3"
            orig_b3 = bad_b3.read_text(encoding="utf-8")
            bad_b3.write_text(("e" * 64) + f"  blake3-servil-core-{full_ver}.crate\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                release_publish.verify_dist_inventory(dist, full_ver, staged)
            bad_b3.write_text(orig_b3, encoding="utf-8")

            # Planted fault 3: filename mismatch in sidecar
            bad_sha.write_text(orig_sha.replace("blake3-servil-core", "other-crate"), encoding="utf-8")
            with self.assertRaises(ValueError):
                release_publish.verify_dist_inventory(dist, full_ver, staged)
            bad_sha.write_text(orig_sha, encoding="utf-8")

            # Planted fault 4: staged crate bytes differ from dist/
            staged_crate = staged / f"blake3-servil-{full_ver}.crate"
            orig_bytes = staged_crate.read_bytes()
            staged_crate.write_bytes(b"stale")
            with self.assertRaises(ValueError):
                release_publish.verify_dist_inventory(dist, full_ver, staged)
            staged_crate.write_bytes(orig_bytes)

            # Planted fault 5: forbidden .png asset
            png = dist / "bench.png"
            png.write_bytes(b"\x89PNG\r\n\x1a\n")
            with self.assertRaises(ValueError):
                release_publish.verify_dist_inventory(dist, full_ver, staged)
            png.unlink()

            # Planted fault 6: unexpected extra file in dist/
            extra = dist / "stale-0.17.0.crate"
            extra.write_bytes(b"old")
            with self.assertRaises(ValueError):
                release_publish.verify_dist_inventory(dist, full_ver, staged)
            extra.unlink()

            # Planted fault 7: missing crate archive
            (dist / f"blake3-servil-{full_ver}.crate").unlink()
            with self.assertRaises(ValueError):
                release_publish.verify_dist_inventory(dist, full_ver, staged)

    def test_ensure_local_tag_rejects_mispointed_existing_tag(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            env = {
                **os.environ,
                "GIT_AUTHOR_NAME": "Test",
                "GIT_AUTHOR_EMAIL": "test@example.com",
                "GIT_COMMITTER_NAME": "Test",
                "GIT_COMMITTER_EMAIL": "test@example.com",
            }
            subprocess.run(["git", "init", "-q"], cwd=repo, check=True, env=env)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
            subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
            (repo / "a.txt").write_text("one\n", encoding="utf-8")
            subprocess.run(["git", "add", "a.txt"], cwd=repo, check=True, env=env)
            subprocess.run(["git", "commit", "-q", "--no-verify", "-m", "c1"], cwd=repo, check=True, env=env)
            c1 = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()
            (repo / "a.txt").write_text("two\n", encoding="utf-8")
            subprocess.run(["git", "add", "a.txt"], cwd=repo, check=True, env=env)
            subprocess.run(["git", "commit", "-q", "--no-verify", "-m", "c2"], cwd=repo, check=True, env=env)
            c2 = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()

            tag = "v0.18.0-test-tag"
            release_publish.ensure_local_tag_points_to(repo, tag, c1, "0.18.0+" + c1)
            # Re-checking same annotated target succeeds
            release_publish.ensure_local_tag_points_to(repo, tag, c1, "0.18.0+" + c1)
            # Mispointed existing tag MUST fail closed
            with self.assertRaises(ValueError):
                release_publish.ensure_local_tag_points_to(repo, tag, c2, "0.18.0+" + c2)
            # Lightweight existing tag MUST fail closed
            lw_tag = "v0.18.0-lightweight"
            subprocess.run(["git", "tag", lw_tag, c2], cwd=repo, check=True)
            with self.assertRaises(ValueError):
                release_publish.ensure_local_tag_points_to(repo, lw_tag, c2, "0.18.0+" + c2)
            # Rollback guard MUST reject c1 when origin/main is already at c2
            with self.assertRaises(ValueError):
                release_publish.check_not_rollback(repo, c2, c1)
            # Advancing c1 -> c2 is allowed
            release_publish.check_not_rollback(repo, c1, c2)

    def test_verify_crate_vcs_info_and_staged_git_checkout(self) -> None:
        def make_crate(pkg_dir: str, vcs_sha: str | None) -> bytes:
            buf = io.BytesIO()
            with tarfile.open(fileobj=buf, mode="w") as tf:
                info = tarfile.TarInfo(f"{pkg_dir}/Cargo.toml")
                data = b'[package]\nname = "demo"\n'
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
                if vcs_sha is not None:
                    vdata = json.dumps({"git": {"sha1": vcs_sha}}).encode()
                    vinfo = tarfile.TarInfo(f"{pkg_dir}/.cargo_vcs_info.json")
                    vinfo.size = len(vdata)
                    tf.addfile(vinfo, io.BytesIO(vdata))
            return gzip.compress(buf.getvalue())

        commit = "a" * 40
        good_crate = make_crate("demo-0.18.0", commit)
        release_publish.verify_crate_vcs_info(good_crate, "demo-0.18.0.crate", commit)

        # Planted fault: missing .cargo_vcs_info.json (caught 0.18.0 rsync --exclude=.git bug!)
        no_vcs = make_crate("demo-0.18.0", None)
        with self.assertRaises(ValueError):
            release_publish.verify_crate_vcs_info(no_vcs, "demo-0.18.0.crate", commit)

        # Planted fault: wrong commit inside .cargo_vcs_info.json
        wrong_vcs = make_crate("demo-0.18.0", "b" * 40)
        with self.assertRaises(ValueError):
            release_publish.verify_crate_vcs_info(wrong_vcs, "demo-0.18.0.crate", commit)

        # Staged checkout without .git MUST fail closed before cargo publish
        with tempfile.TemporaryDirectory() as td:
            no_git = Path(td) / "checkout"
            no_git.mkdir()
            (no_git / "Cargo.toml").write_text("[package]\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                release_publish.verify_staged_git_checkout(no_git, commit)

            # Real clean git checkout at expected HEAD passes; dirty tree or wrong HEAD fails
            env = {
                **os.environ,
                "GIT_AUTHOR_NAME": "Test",
                "GIT_AUTHOR_EMAIL": "test@example.com",
                "GIT_COMMITTER_NAME": "Test",
                "GIT_COMMITTER_EMAIL": "test@example.com",
            }
            subprocess.run(["git", "init", "-q"], cwd=no_git, check=True, env=env)
            subprocess.run(["git", "add", "Cargo.toml"], cwd=no_git, check=True, env=env)
            subprocess.run(["git", "commit", "-q", "--no-verify", "-m", "init"], cwd=no_git, check=True, env=env)
            head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=no_git, check=True, capture_output=True, text=True).stdout.strip()
            release_publish.verify_staged_git_checkout(no_git, head)
            with self.assertRaises(ValueError):
                release_publish.verify_staged_git_checkout(no_git, "0" * 40)
            (no_git / "dirty.txt").write_text("x\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                release_publish.verify_staged_git_checkout(no_git, head)

    def test_dry_run_flag_and_mutual_exclusion(self) -> None:
        # --dry-run is documented and accepted as explicit default alongside --self-test
        self.assertEqual(release_publish.main(["--dry-run", "--self-test"]), 0)
        # Planted fault: --dry-run and --execute together must be refused
        with self.assertRaises(SystemExit) as ctx:
            release_publish.main(["--dry-run", "--execute", "--self-test"])
        self.assertNotEqual(ctx.exception.code, 0)

    def test_assemble_release_notes_lead_hygiene_and_pin(self) -> None:
        section = "# blake3-servil 0.19.0+" + ("a" * 40) + "\n\n## Added\n\n- Faster reader path.\n"
        url = "https://github.com/servil-software-factory/BLAKE3/releases/tag/v0.19.0%2Bblake3-" + ("f" * 64)
        plain, plain_sha = release_publish.assemble_release_notes(section, url)
        self.assertEqual(plain, f"{section}\nDigest-bound tag: {url}\n")
        self.assertEqual(plain_sha, hashlib.sha256(plain.encode("utf-8")).hexdigest())

        with tempfile.TemporaryDirectory() as td:
            lead = Path(td) / "lead.md"
            lead.write_text("Reviewed release-day summary.\n", encoding="utf-8")
            body, sha = release_publish.assemble_release_notes(section, url, notes_lead=lead)
            self.assertTrue(body.startswith("Reviewed release-day summary.\n\n# blake3-servil 0.19.0+"))
            self.assertTrue(body.endswith(f"\nDigest-bound tag: {url}\n"))
            # Exact SHA-256 pin succeeds
            self.assertEqual(
                release_publish.assemble_release_notes(section, url, notes_lead=lead, expected_sha256=sha),
                (body, sha),
            )
            # Planted fault 1: altered lead breaks SHA-256 pin
            lead.write_text("Reviewed release-day summary.\nUnreviewed edit.\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                release_publish.assemble_release_notes(section, url, notes_lead=lead, expected_sha256=sha)
            # Planted fault 2: malformed pin rejected
            with self.assertRaises(ValueError):
                release_publish.assemble_release_notes(section, url, notes_lead=lead, expected_sha256="not-hex")
            # Planted fault 3: forbidden terminology in lead rejected
            lead.write_text("A trusted release.\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                release_publish.assemble_release_notes(section, url, notes_lead=lead)
            # Planted fault 4: empty or missing lead rejected
            lead.write_text("   \n", encoding="utf-8")
            with self.assertRaises(ValueError):
                release_publish.assemble_release_notes(section, url, notes_lead=lead)
            with self.assertRaises(ValueError):
                release_publish.assemble_release_notes(section, url, notes_lead=Path(td) / "missing.md")

    def test_self_test_entrypoint(self) -> None:
        self.assertEqual(release_publish.run_self_test(), 0)


if __name__ == "__main__":
    unittest.main()
