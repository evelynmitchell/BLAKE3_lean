#!/usr/bin/env python3
"""Deterministic Step-9 release publisher for BLAKE3-Servil.

Replaces the manual multi-command checklist in CONTRIBUTING.md ("Releases", step 9)
with one fail-closed Python program:
  1. Verifies `python3 tools/release-check.py COMMIT` passes (exit 0).
  2. Verifies `Cargo.toml`, `version/Cargo.toml`, `threads/Cargo.toml` share exact
     `X.Y.Z+<parent-sha>` version and `COMMIT`'s canonical `git-bolt` digest-bound
     tag `vX.Y.Z+blake3-<64-hex>` matches `git bolt id COMMIT`.
  3. Verifies `dist/` holds all three `.crate` archives plus `.sha256` and `.b3`
     sidecars (and ZERO `.png` assets), matching `target/crates-release/target/package/`.
  4. Extracts the exact `CHANGELOG.md` section for `X.Y.Z` and verifies release-notes
     hygiene (zero forbidden terminology, exact digest-bound tag URL).
  5. With `--execute` (refuses without it; default is `--dry-run`):
     a. Fast-forwards `origin/main` to `COMMIT` and pushes the digest-bound tag.
     b. Publishes `blake3-servil-version`, `blake3-servil-core`, `blake3-servil`
        in exact topological order using `cargo publish --locked --no-verify` from
        `target/crates-release`, polling crates.io index availability between crates.
     c. Runs `python3 tools/release_artifacts.py TAG --published` to verify crates.io
        serves the exact bit-for-bit archives.
     d. Creates a draft GitHub Release, attaches every `.crate`/`.sha256`/`.b3`
        file, and publishes the immutable release.
     e. Prints the exact percent-encoded digest-bound tag URL.

Usage:
    python3 tools/release_publish.py [COMMIT] [--previous TAG] [--notes-lead FILE] [--notes-sha256 HEX] [--dry-run]
    python3 tools/release_publish.py [COMMIT] [--previous TAG] [--notes-lead FILE] [--notes-sha256 HEX] --execute
    python3 tools/release_publish.py --self-test
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import blake3_ref  # noqa: E402

CRATES_ORDER = ("blake3-servil-version", "blake3-servil-core", "blake3-servil")
MANIFESTS = ("Cargo.toml", "version/Cargo.toml", "threads/Cargo.toml")
VERSION_RE = re.compile(r'^version\s*=\s*"(\d+\.\d+\.\d+)\+([0-9a-f]{40})"\s*$', re.M)
FORBIDDEN_TRUST_RE = re.compile(r"(?<![A-Za-z])(?:trust|trusted|untrusted|trustworthy)(?![A-Za-z])", re.IGNORECASE)
BOLT_ID_RE = re.compile(r"^[0-9a-f]{64}$")
SIDECAR_LINE_RE = re.compile(r"^([0-9a-f]{64})  ([^\n]+)$")


def run(cmd: list[str], *, cwd: Path | None = None, check: bool = True, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=cwd, check=check, capture_output=True, text=True, env=env)


def parse_version_commit(cargo_toml: str) -> tuple[str, str]:
    """Return `(base_xyz, parent_sha)` from a stamped version commit's Cargo.toml."""
    m = VERSION_RE.search(cargo_toml)
    if not m:
        raise ValueError("Cargo.toml does not hold a stamped release version X.Y.Z+<40-hex>")
    return m.group(1), m.group(2)


def verify_manifest_versions(manifests: dict[str, str], expected_parent: str) -> tuple[str, str]:
    """Verify all three published manifests agree on `X.Y.Z+<expected_parent>`."""
    expected_full = None
    expected_base = None
    for path in MANIFESTS:
        if path not in manifests:
            raise ValueError(f"missing manifest: {path}")
        base, sha = parse_version_commit(manifests[path])
        if sha != expected_parent:
            raise ValueError(f"{path} parent {sha} != git parent {expected_parent}")
        full = f"{base}+{sha}"
        if expected_full is None:
            expected_full, expected_base = full, base
        elif full != expected_full:
            raise ValueError(f"{path} version {full} != {expected_full}")
    assert expected_base is not None and expected_full is not None
    return expected_base, expected_full


def extract_changelog_section(changelog: str, full_ver: str) -> str:
    """Extract the `# blake3-servil <full_ver>` release notes block from CHANGELOG.md."""
    lines = changelog.splitlines()
    start = None
    pat = re.compile(rf"^#\s+blake3-servil\s+{re.escape(full_ver)}(?:[ \t,]|$)")
    for idx, line in enumerate(lines):
        if pat.match(line):
            start = idx
            break
    if start is None:
        raise ValueError(f"CHANGELOG.md has no section heading for {full_ver}")
    end = len(lines)
    for idx in range(start + 1, len(lines)):
        if lines[idx].startswith("# "):
            end = idx
            break
    body = "\n".join(lines[start:end]).strip()
    if len(body) < 40:
        raise ValueError(f"CHANGELOG.md section for {full_ver} is unexpectedly short")
    return body + "\n"


def digest_bound_tag(base_ver: str, bolt_id: str) -> str:
    if not BOLT_ID_RE.match(bolt_id):
        raise ValueError(f"invalid 64-hex git-bolt ID: {bolt_id!r}")
    return f"v{base_ver}+blake3-{bolt_id}"


def release_tag_url(org: str, repo: str, tag: str) -> str:
    return f"https://github.com/{org}/{repo}/releases/tag/{urllib.parse.quote(tag, safe='')}"


def parse_sidecar_line(text: str, expected_filename: str, kind: str) -> str:
    """Parse a single `HASH  FILENAME` sidecar line and enforce exact filename match."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if len(lines) != 1:
        raise ValueError(f"{expected_filename}.{kind}: expected 1 line, got {len(lines)}")
    m = SIDECAR_LINE_RE.match(lines[0])
    if not m:
        raise ValueError(f"{expected_filename}.{kind}: malformed sidecar line")
    digest, fname = m.group(1), m.group(2)
    if fname != expected_filename:
        raise ValueError(f"{expected_filename}.{kind}: filename {fname!r} != {expected_filename!r}")
    return digest


def verify_crate_vcs_info(raw_crate: bytes, cname: str, expected_commit: str) -> None:
    """Verify `.crate` tarball includes `.cargo_vcs_info.json` naming `expected_commit`."""
    try:
        with tarfile.open(fileobj=io.BytesIO(gzip.decompress(raw_crate)), mode="r:") as tf:
            vcs_member = next((m for m in tf.getmembers() if m.isfile() and m.name.endswith("/.cargo_vcs_info.json")), None)
            if vcs_member is None:
                raise ValueError(f"{cname}: missing .cargo_vcs_info.json inside archive")
            f = tf.extractfile(vcs_member)
            assert f is not None
            info = json.loads(f.read().decode("utf-8"))
    except (OSError, tarfile.TarError, json.JSONDecodeError) as e:
        raise ValueError(f"{cname}: invalid .crate archive or .cargo_vcs_info.json ({e})") from e
    got_sha = (info.get("git") or {}).get("sha1")
    if got_sha != expected_commit:
        raise ValueError(f"{cname}: .cargo_vcs_info.json git.sha1={got_sha!r} != {expected_commit!r}")


def verify_staged_git_checkout(stage_checkout: Path, expected_commit: str) -> None:
    """Fail closed unless `target/crates-release/checkout` is a clean git checkout at
    `expected_commit` (with `.git` intact so `cargo publish` emits `.cargo_vcs_info.json`)."""
    if not (stage_checkout / ".git").exists():
        raise ValueError(
            f"staged checkout {stage_checkout} is missing .git; cargo publish would omit .cargo_vcs_info.json "
            "(run `sh tools/crates-release.sh` locally instead of copying without .git)"
        )
    got_head = run(["git", "rev-parse", "HEAD"], cwd=stage_checkout).stdout.strip()
    if got_head != expected_commit:
        raise ValueError(f"staged checkout HEAD {got_head} != {expected_commit}")
    dirty = run(["git", "status", "--porcelain"], cwd=stage_checkout).stdout.strip()
    if dirty:
        raise ValueError(f"staged checkout {stage_checkout} is dirty")


def verify_dist_inventory(
    dist_dir: Path,
    full_version: str,
    staged_pkg_dir: Path | None = None,
    expected_commit: str | None = None,
) -> list[Path]:
    """Verify all 3 crates + .sha256 + .b3 exist in dist/, match SHA-256 and
    BLAKE3 digests AND exact filenames, contain zero .png assets, and (when
    `staged_pkg_dir` is given) match `target/crates-release/target/package/`
    byte-for-byte."""
    if not dist_dir.is_dir():
        raise ValueError(f"dist directory missing: {dist_dir}")
    for entry in dist_dir.iterdir():
        if entry.name.lower().endswith(".png"):
            raise ValueError(f"forbidden .png asset in dist/: {entry.name}")

    expected: list[Path] = []
    expected_names: set[str] = set()
    for crate in CRATES_ORDER:
        cname = f"{crate}-{full_version}.crate"
        cpath = dist_dir / cname
        spath = dist_dir / f"{cname}.sha256"
        bpath = dist_dir / f"{cname}.b3"
        expected_names.update((cname, f"{cname}.sha256", f"{cname}.b3"))
        for p in (cpath, spath, bpath):
            if not p.is_file():
                raise ValueError(f"missing release artifact: {p.name}")
        raw = cpath.read_bytes()
        want_sha = parse_sidecar_line(spath.read_text(encoding="utf-8"), cname, "sha256")
        got_sha = hashlib.sha256(raw).hexdigest()
        if got_sha != want_sha:
            raise ValueError(f"SHA-256 mismatch for {cname}: sidecar {want_sha} != actual {got_sha}")
        want_b3 = parse_sidecar_line(bpath.read_text(encoding="utf-8"), cname, "b3")
        got_b3 = blake3_ref.blake3_hex(raw)
        if got_b3 != want_b3:
            raise ValueError(f"BLAKE3 mismatch for {cname}: sidecar {want_b3} != actual {got_b3}")
        if staged_pkg_dir is not None:
            staged_crate = staged_pkg_dir / cname
            if not staged_crate.is_file():
                raise ValueError(f"missing staged crate archive: {staged_crate}")
            if staged_crate.read_bytes() != raw:
                raise ValueError(f"dist/{cname} differs byte-for-byte from staged {staged_crate}")
        if expected_commit is not None:
            verify_crate_vcs_info(raw, cname, expected_commit)
        expected.extend([cpath, spath, bpath])
    extras = sorted(entry.name for entry in dist_dir.iterdir() if entry.name not in expected_names)
    if extras:
        raise ValueError(f"unexpected extra files in dist/: {', '.join(extras)}")
    return expected


def check_notes_hygiene(notes: str) -> None:
    m = FORBIDDEN_TRUST_RE.search(notes)
    if m:
        raise ValueError(f"forbidden terminology {m.group(0)!r} in release notes")


def assemble_release_notes(
    changelog_section: str,
    tag_url: str,
    *,
    notes_lead: Path | None = None,
    expected_sha256: str | None = None,
) -> tuple[str, str]:
    """Assemble the GitHub Release body (optional reviewed lead + CHANGELOG section + tag URL),
    verify terminology hygiene and optional SHA-256 pin, and return `(body, sha256_hex)`."""
    if notes_lead is not None:
        if not notes_lead.is_file():
            raise ValueError(f"release notes lead file not found: {notes_lead}")
        lead = notes_lead.read_text(encoding="utf-8").strip()
        if not lead:
            raise ValueError(f"release notes lead file is empty: {notes_lead}")
        body = f"{lead}\n\n{changelog_section}\nDigest-bound tag: {tag_url}\n"
    else:
        body = f"{changelog_section}\nDigest-bound tag: {tag_url}\n"
    check_notes_hygiene(body)
    digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
    if expected_sha256 is not None:
        want = expected_sha256.strip().lower()
        if not BOLT_ID_RE.fullmatch(want):
            raise ValueError(f"invalid --notes-sha256 (expected 64 hex chars): {expected_sha256!r}")
        if digest != want:
            raise ValueError(f"assembled release notes SHA-256 {digest} != expected {want}")
    return body, digest


def sparse_index_url(crate: str) -> str:
    """Return the official crates.io sparse-index URL for `crate`."""
    low = crate.lower()
    if len(low) == 1:
        prefix = "1"
    elif len(low) == 2:
        prefix = "2"
    elif len(low) == 3:
        prefix = f"3/{low[0]}"
    else:
        prefix = f"{low[:2]}/{low[2:4]}"
    return f"https://index.crates.io/{prefix}/{low}"


def sparse_index_has_version(index_body: str, full_ver: str) -> bool:
    """Return True iff the crates.io sparse-index JSONL lists `full_ver` (non-yanked)."""
    for line in index_body.splitlines():
        line = line.strip()
        if not line:
            continue
        entry = json.loads(line)
        if entry.get("vers") == full_ver and not entry.get("yanked", False):
            return True
    return False


def wait_for_crates_io(crate: str, full_ver: str, timeout_s: int = 240) -> None:
    """Poll crates.io's sparse index until exact `full_ver` is visible so the
    downstream `cargo publish --locked` resolves it cleanly. Retries 404/429/5xx."""
    url = sparse_index_url(crate)
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "blake3-servil-release-publish/1.0",
                "Cache-Control": "no-cache",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                if resp.status == 200:
                    body = resp.read().decode("utf-8")
                    if sparse_index_has_version(body, full_ver):
                        return
        except urllib.error.HTTPError as e:
            if e.code not in (404, 429) and not (500 <= e.code < 600):
                raise
        except (urllib.error.URLError, TimeoutError):
            pass
        time.sleep(5)
    raise TimeoutError(f"crates.io sparse index did not expose {crate} {full_ver} within {timeout_s}s")


def ensure_local_tag_points_to(root: Path, tag: str, commit: str, full_ver: str) -> None:
    """Create annotated `tag` on `commit`, or fail closed if an existing local tag
    is lightweight or points to any other commit."""
    existing = run(["git", "tag", "--list", tag], cwd=root).stdout.strip()
    if existing:
        obj_type = run(["git", "cat-file", "-t", f"refs/tags/{tag}"], cwd=root).stdout.strip()
        if obj_type != "tag":
            raise ValueError(f"existing local tag {tag} is {obj_type}, expected annotated tag")
        target = run(["git", "rev-parse", f"refs/tags/{tag}^{{commit}}"], cwd=root).stdout.strip()
        if target != commit:
            raise ValueError(f"existing local tag {tag} points to {target}, expected {commit}")
        return
    run(["git", "tag", "-a", tag, commit, "-m", f"Release {full_ver}"], cwd=root)


def check_not_rollback(root: Path, origin_main: str, commit: str) -> None:
    """Refuse to update `main` to a commit that is already an ancestor of `origin/main`."""
    if commit == origin_main:
        return
    is_behind = subprocess.run(
        ["git", "merge-base", "--is-ancestor", commit, origin_main],
        cwd=root,
    ).returncode == 0
    if is_behind:
        raise ValueError(f"commit {commit} is behind origin/main ({origin_main}); refusing rollback")


def run_self_test() -> int:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        base, sha = parse_version_commit('[package]\nversion = "0.18.0+' + ("a" * 40) + '"\n')
        assert base == "0.18.0" and sha == "a" * 40

        try:
            parse_version_commit('[package]\nversion = "0.18.0+dev"\n')
            raise AssertionError("failed to reject +dev version")
        except ValueError:
            pass

        tag = digest_bound_tag("0.18.0", "b" * 64)
        assert tag == "v0.18.0+blake3-" + ("b" * 64)
        assert "%2Bblake3-" in release_tag_url("servil-software-factory", "BLAKE3", tag)

        try:
            digest_bound_tag("0.18.0", "short")
            raise AssertionError("failed to reject short bolt ID")
        except ValueError:
            pass

        cl = (
            "# blake3-servil 0.18.0+" + ("a" * 40) + ", against 0.17.0\n\n"
            "- Added Z3-proved SME2 Merkle16 kernel for single-threaded speed.\n\n"
            "# blake3-servil 0.17.0\n\nOld.\n"
        )
        sec = extract_changelog_section(cl, "0.18.0+" + ("a" * 40))
        assert "SME2 Merkle16" in sec and "Old." not in sec
        check_notes_hygiene(sec)

        try:
            check_notes_hygiene("A trusted release.")
            raise AssertionError("failed to reject forbidden 'trusted'")
        except ValueError:
            pass

        full_ver = "0.18.0+" + ("a" * 40)
        dist = root / "dist"
        dist.mkdir()
        for c in CRATES_ORDER:
            cname = f"{c}-{full_ver}.crate"
            data = f"crate:{c}".encode()
            (dist / cname).write_bytes(data)
            (dist / f"{cname}.sha256").write_text(f"{hashlib.sha256(data).hexdigest()}  {cname}\n")
            (dist / f"{cname}.b3").write_text(f"{blake3_ref.blake3_hex(data)}  {cname}\n")
        files = verify_dist_inventory(dist, full_ver)
        assert len(files) == 9

        # Planted fault 1: corrupted sha256 sidecar
        (dist / f"blake3-servil-core-{full_ver}.crate.sha256").write_text(("f" * 64) + f"  blake3-servil-core-{full_ver}.crate\n")
        try:
            verify_dist_inventory(dist, full_ver)
            raise AssertionError("failed to reject corrupted sha256 sidecar")
        except ValueError:
            pass
        data = b"crate:blake3-servil-core"
        (dist / f"blake3-servil-core-{full_ver}.crate.sha256").write_text(f"{hashlib.sha256(data).hexdigest()}  blake3-servil-core-{full_ver}.crate\n")

        # Planted fault 2: forbidden .png asset in dist/
        (dist / "chart.png").write_bytes(b"\x89PNG\r\n\x1a\n")
        try:
            verify_dist_inventory(dist, full_ver)
            raise AssertionError("failed to reject .png asset in dist/")
        except ValueError:
            pass

    print("release_publish.py --self-test: PASS (all planted faults rejected)")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Deterministic Step-9 release publisher for BLAKE3-Servil.")
    ap.add_argument("commit", nargs="?", default="HEAD")
    ap.add_argument("--previous", help="Previous release tag for tools/release-check.py")
    ap.add_argument("--org", default="servil-software-factory")
    ap.add_argument("--repo", default="BLAKE3")
    ap.add_argument("--notes-lead", type=Path, help="Optional Markdown lead prepended before the CHANGELOG section")
    ap.add_argument("--notes-sha256", help="Optional 64-hex SHA-256 pin required on the assembled GitHub Release body")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Verify checks and print release plan without publishing (default)")
    mode.add_argument("--execute", action="store_true", help="Actually push main/tag, cargo publish, and publish GitHub Release")
    ap.add_argument("--skip-release-check", action="store_true", help="Skip re-running tools/release-check.py (not recommended)")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()

    root = Path(run(["git", "rev-parse", "--show-toplevel"]).stdout.strip())
    commit = run(["git", "rev-parse", f"{args.commit}^{{commit}}"], cwd=root).stdout.strip()
    parent = run(["git", "rev-parse", f"{commit}^"], cwd=root).stdout.strip()

    manifests = {m: run(["git", "show", f"{commit}:{m}"], cwd=root).stdout for m in MANIFESTS}
    base_ver, full_ver = verify_manifest_versions(manifests, parent)

    bolt_id = run(["git", "bolt", "id", commit], cwd=root).stdout.strip().splitlines()[-1].strip()
    tag = digest_bound_tag(base_ver, bolt_id)
    tag_url = release_tag_url(args.org, args.repo, tag)

    changelog = run(["git", "show", f"{commit}:CHANGELOG.md"], cwd=root).stdout
    section = extract_changelog_section(changelog, full_ver)
    notes, notes_sha256 = assemble_release_notes(
        section,
        tag_url,
        notes_lead=args.notes_lead,
        expected_sha256=args.notes_sha256,
    )

    stage_checkout = root / "target/crates-release/checkout"
    stage_manifest = stage_checkout / "Cargo.toml"
    stage_target = root / "target/crates-release/target"
    stage_pkg_dir = stage_target / "package"
    if not stage_manifest.is_file():
        sys.exit(f"release_publish: missing staged checkout at {stage_manifest}; run `sh tools/crates-release.sh` first")
    verify_staged_git_checkout(stage_checkout, commit)
    dist_files = verify_dist_inventory(root / "dist", full_ver, staged_pkg_dir=stage_pkg_dir, expected_commit=commit)

    if not args.skip_release_check:
        rc_cmd = [sys.executable, str(root / "tools/release-check.py"), commit]
        if args.previous:
            rc_cmd.extend(["--previous", args.previous])
        rc = subprocess.run(rc_cmd, cwd=root)
        if rc.returncode != 0:
            sys.exit(f"release_publish: tools/release-check.py failed (exit {rc.returncode}); refusing to publish")

    print(f"Release plan verified for {args.org}/{args.repo}:")
    print(f"  commit:      {commit}")
    print(f"  version:     {full_ver}")
    print(f"  bolt tag:    {tag}")
    print(f"  tag URL:     {tag_url}")
    print(f"  notes SHA:   {notes_sha256}")
    print(f"  dist assets: {len(dist_files)} files (SHA-256 + BLAKE3 + staged parity verified, 0 .png)")
    print(f"  crate order: {' -> '.join(CRATES_ORDER)}")

    if not args.execute:
        print("DRY-RUN COMPLETE (pass --execute to push main/tag, cargo publish, and publish GitHub Release).")
        return 0

    # 1. Verify/create annotated tag pointing to COMMIT, update main (fast-forward
    #    if possible, else a git-bolt-carrying merge whose tree equals COMMIT),
    #    and push both refs atomically.
    ensure_local_tag_points_to(root, tag, commit, full_ver)
    run(["git", "fetch", "origin", "main"], cwd=root)
    origin_main = run(["git", "rev-parse", "origin/main^{commit}"], cwd=root).stdout.strip()
    check_not_rollback(root, origin_main, commit)
    is_ff = subprocess.run(
        ["git", "merge-base", "--is-ancestor", origin_main, commit],
        cwd=root,
    ).returncode == 0
    if is_ff:
        run(["git", "push", "--atomic", "origin", f"{commit}:refs/heads/main", f"refs/tags/{tag}"], cwd=root)
    else:
        with tempfile.TemporaryDirectory() as wt_dir:
            run(["git", "worktree", "add", "--detach", wt_dir, origin_main], cwd=root)
            try:
                wt = Path(wt_dir)
                run(["git", "merge", "--no-ff", "--no-commit", "-s", "ours", commit], cwd=wt)
                run(["git", "read-tree", "--reset", "-u", commit], cwd=wt)
                run(["git", "commit", "--no-verify", "-m", f"Release {base_ver} ({tag})"], cwd=wt)
                merge_sha = run(["git", "rev-parse", "HEAD"], cwd=wt).stdout.strip()
                run(["git", "push", "--atomic", "origin", f"{merge_sha}:refs/heads/main", f"refs/tags/{tag}"], cwd=wt)
            finally:
                run(["git", "worktree", "remove", "--force", wt_dir], cwd=root, check=True)

    # 2. Publish 3 crates in strict topological order, polling sparse index for exact
    #    full_ver after EVERY crate (including the final crate before --published).
    for crate in CRATES_ORDER:
        print(f"Publishing {crate} {full_ver} ...")
        pub = subprocess.run(
            [
                "cargo", "publish", "--locked", "--no-verify",
                "--manifest-path", str(stage_manifest),
                "--target-dir", str(stage_target),
                "-p", crate,
            ],
            cwd=root,
        )
        if pub.returncode != 0:
            sys.exit(f"release_publish: cargo publish -p {crate} failed (exit {pub.returncode})")
        wait_for_crates_io(crate, full_ver)

    # 3. Create draft GitHub Release (--verify-tag), attach all 9 assets, then publish immutable release.
    with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False, encoding="utf-8") as nf:
        nf.write(notes)
        notes_path = Path(nf.name)
    try:
        subprocess.run(
            [
                "gh", "release", "create", tag,
                "--repo", f"{args.org}/{args.repo}",
                "--verify-tag",
                "--draft",
                "--title", f"BLAKE3-Servil {base_ver}",
                "--notes-file", str(notes_path),
                *[str(p) for p in dist_files],
            ],
            cwd=root,
            check=True,
        )
        subprocess.run(
            ["gh", "release", "edit", tag, "--repo", f"{args.org}/{args.repo}", "--draft=false"],
            cwd=root,
            check=True,
        )
    finally:
        notes_path.unlink(missing_ok=True)

    # 4. Verify BOTH crates.io and the GitHub Release serve exact bit-for-bit clean archives.
    subprocess.run([sys.executable, str(root / "tools/release_artifacts.py"), tag, "--published"], cwd=root, check=True)

    print(f"PUBLISHED: {tag_url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
