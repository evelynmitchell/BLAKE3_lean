#!/usr/bin/env python3
"""Prove with Kani that no caller hands an assembly kernel a call outside
its proof's contract, and that each harness fails for its planted faults
(#46).

    python3 tools/verify/kani/check.py [PART ...]

Each PART limits the run to the harnesses whose names contain it (say
`avx512_`, or `tree`), so the set can be split across machines; the
controls run every time. docs/kani-contracts.md, "Running it", gives
each part's time and memory.

The harnesses are src/kani_proofs.rs (compiled only under `cfg(kani)`).
Each kernel there is a stub that asserts its proof's contract, with the
predicates its wrapper checks, and writes nondeterministic outputs; each
harness drives real callers over nondeterministic inputs up to a stated
bound, and Kani (CBMC) proves no input within it reaches a failing check,
a failing stub, an access out of bounds, or an overflow. The crate's
assembly is not compiled into the model (`--ignore-global-asm`): a
kernel without a stub on a path a harness reaches fails it.

A harness that passes proves nothing until it is seen to fail: each
control plants one fault in a copy of the tree (in a temporary directory)
and Kani must report the failure named. The tree is never edited.

Kani is 0.68.0 (2026-09-16), pinned three ways, as herd7 and TLC are:
- its release bundle (Kani's compiler and CBMC), by the SHA-256 and
  BLAKE3 (tools/blake3_ref.py) recorded at first download, fetched once
  into tmp/kani/ (or named by $KANI_BUNDLE) and set up from that file
  (`cargo kani setup --use-local-bundle`), so setup downloads no bundle;
- its driver, the crate kani-verifier at exactly that version from
  crates.io (`cargo install --locked`), into tmp/kani/driver/;
- the nightly toolchain the bundle names (nightly-2026-08-21), which
  setup installs with rustup.
A dev-only tool: nothing it builds ships. Its review (agent-safe-to-run):
a model checker run on this repository's own code in the session's
container, its bundle and driver from the project's own release and
crate, at a pinned version, and no network use but those downloads.
"""

import concurrent.futures
import glob
import hashlib
import json
import os
import queue
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import blake3_ref  # noqa: E402
import timings  # noqa: E402

VERSION = "0.68.0"
BUNDLE = f"kani-{VERSION}-x86_64-unknown-linux-gnu.tar.gz"
BUNDLE_URL = f"https://github.com/model-checking/kani/releases/download/kani-{VERSION}/{BUNDLE}"
BUNDLE_SHA256 = "32e2b484d73ede0bbf64a2cf0879c4259422497d8aec4ee67d448de9ae7843d3"
BUNDLE_BLAKE3 = "b4d389bb73f91044916ee983bfbc5b0a5fd79c395f62f4210d4c224bdf19a372"
TOOLCHAIN = "nightly-2026-08-21"
# Kani's check of each assertion's reach is off. For each one reached,
# which is nearly all, CBMC printed a counterexample trace with the whole
# of every object in it (43 MB each where a Hasher is one), and Kani's
# driver held them all to parse: 5.3 GB and 73 s on a harness CBMC itself
# checks in 28 s at 0.8 GB, and past 14 GB on a Hasher with a partial
# block. Nothing here read those verdicts. What they guarded against, a
# harness whose assumptions leave nothing to check, REACHED does.
FLAGS = ["--lib", "-Z", "stubbing", "-Z", "unstable-options", "--ignore-global-asm", "--no-assertion-reach-checks"]
# Every harness ends in one cover (kani_proofs.rs, `reached`), and its run
# must report it satisfied.
REACHED = " ** 1 of 1 cover properties satisfied"

# The programs whose memory is reported for each harness: Kani's driver,
# which holds CBMC's output, and CBMC.
PROGRAMS = ["kani-driver", "cbmc"]

# Each planted fault: (what, the file, the text there, its replacement,
# the harness, the failure Kani must report). Each replacement is applied
# at the text's first place after `after` (the call it belongs to).
CONTROLS = [
    ("SSE4.1 hash_many handed one block too many (17 at a whole chunk)", "src/ffi_sse41.rs",
     "ffi::blake3_servil_hash_many_sse41(", "N / BLOCK_LEN,", "N / BLOCK_LEN + 1,",
     "kani_proofs::sse41_whole_chunks", 'Failed Checks: "hash_many: 1 to 16 blocks"'),
    ("SSE4.1 hash_many handed one input more than its outputs' room", "src/ffi_sse41.rs",
     "ffi::blake3_servil_hash_many_sse41(", "inputs.len(),", "inputs.len() + 1,",
     "kani_proofs::sse41_whole_chunks", "pointer outside object bounds"),
    ("the tree's parents handed to hash_many at incrementing counters", "src/lib.rs",
     "// Parents always use counter 0.", "IncrementCounter::No,", "IncrementCounter::Yes,",
     "kani_proofs::sse41_parents_8",
     'Failed Checks: "hash_many takes whole chunks at incrementing counters, or 1 to 16 blocks at one counter"'),
    ("the chunk root's padding reads one byte past the input", "src/ffi_chunk_root.rs",
     "let v = if", "n >= piece + 16", "n + 1 >= piece + 16",
     "kani_proofs::sse41_chunk_root", "Failed Checks: memcpy source region readable"),
    ("the Hasher's row narrowing hands parents an odd count of children", "src/hasher.rs",
     "for _ in 0..n.trailing_zeros() - 1 {", "p.parents(&a[..n],", "p.parents(&a[..n - 1],",
     "kani_proofs::hasher_core_4_groups", 'Failed Checks: "parents: an even count of children"'),
    ("the chunk state compresses one block past its input", "src/hasher.rs",
     "if input.len() > BLOCK_LEN {", "(input.len() - 1) / BLOCK_LEN;", "(input.len() - 1) / BLOCK_LEN + 1;",
     "kani_proofs::sse41_absorb", "Failed Checks: assertion failed: blocks.len() >= count * BLOCK_LEN"),
    ("a harness whose assumptions leave nothing to check", "src/kani_proofs.rs",
     "fn domain_flags() {", "on_cpu(Platform::SSE41, None);", "on_cpu(Platform::SSE41, None);\n    kani::assume(false);",
     "kani_proofs::domain_flags", " ** 0 of 1 cover properties satisfied"),
]


def bundle():
    """The pinned release bundle's path, fetched once and checked every run."""
    path = os.environ.get("KANI_BUNDLE") or os.path.join(ROOT, "tmp", "kani", BUNDLE)
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with urllib.request.urlopen(BUNDLE_URL, timeout=600) as r, open(path + ".part", "wb") as f:
            shutil.copyfileobj(r, f)
        os.replace(path + ".part", path)
    with open(path, "rb") as f:
        data = f.read()
    sha, b3 = hashlib.sha256(data).hexdigest(), blake3_ref.blake3_hex(data)
    if (sha, b3) != (BUNDLE_SHA256, BUNDLE_BLAKE3):
        sys.exit(f"check.py: {path} is not Kani {VERSION}'s pinned bundle (SHA-256 {sha}, BLAKE3 {b3})")
    return path


def environment():
    """The environment `cargo kani` runs in: the pinned driver on PATH, set up from the pinned bundle."""
    driver = os.path.join(ROOT, "tmp", "kani", "driver")
    env = dict(os.environ, PATH=os.path.join(driver, "bin") + os.pathsep + os.environ["PATH"],
               CARGO_TARGET_DIR=os.path.join(ROOT, "target", "kani"))
    kani = os.path.join(driver, "bin", "cargo-kani")
    version = subprocess.run([kani, "kani", "--version"], capture_output=True, text=True, env=env).stdout if os.path.exists(kani) else ""
    if VERSION not in version:
        subprocess.run(["cargo", "install", "--locked", "kani-verifier", "--version", VERSION, "--root", driver], check=True)
    home = os.path.join(os.path.expanduser("~"), ".kani", f"kani-{VERSION}")
    path = bundle()
    if not os.path.isdir(home):
        subprocess.run([kani, "kani", "setup", "--use-local-bundle", path], check=True, env=env)
    toolchains = subprocess.run(["rustup", "toolchain", "list"], capture_output=True, text=True).stdout
    if TOOLCHAIN not in toolchains:
        sys.exit(f"check.py: Kani's toolchain {TOOLCHAIN} is not installed (rustup toolchain list)")
    return env


def whole_stack():
    """The stack as large as the hard limit allows, for CBMC: at the usual
    8 MiB it overflowed (status 139) on the Hasher's stage reaching its
    boundary from two pieces, which verifies in 156 s with it unlimited."""
    resource.setrlimit(resource.RLIMIT_STACK, (resource.getrlimit(resource.RLIMIT_STACK)[1],) * 2)


def peaks(root, found):
    """Raise `found`, {program: MB}, to the most memory each program
    among `root`'s descendants has held (VmHWM, the kernel's own peak, so
    one look late in a process's life has it)."""
    parents, held = {}, {}
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            with open(f"/proc/{pid}/status") as f:
                fields = dict(line.split(":\t", 1) for line in f)
            parents[int(pid)] = int(fields["PPid"])
            held[int(pid)] = (fields["Name"].strip(), int(fields["VmHWM"].split()[0]) >> 10)
        except (OSError, KeyError):  # It ended as we looked, or is a kernel thread.
            continue
    for pid, (program, mb) in held.items():
        up = pid
        while up in parents and up != root:
            up = parents[up]
        if up == root:
            found[program] = max(found.get(program, 0), mb)


def kani(env, tree, harness):
    """`cargo kani` in `tree` on one harness: (passed, its output, the
    most memory each of its programs held, in MB). The memory is watched
    by program because Kani's own message can't be trusted for it: it
    reported "CBMC appears to have run out of memory" where CBMC held
    0.8 GB and Kani's driver 5.3 (FLAGS)."""
    command = ["cargo", "kani"] + FLAGS + ["--harness", harness, "--exact"]
    found = {}
    with subprocess.Popen(command, cwd=tree, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          preexec_fn=whole_stack) as p:
        while True:
            try:
                out, _ = p.communicate(timeout=0.5)
                break
            except subprocess.TimeoutExpired:
                peaks(p.pid, found)
    return p.returncode == 0 and REACHED in out, out, found


def prune(env):
    """Keep only the newest of Kani's compiled output in `env`'s target
    directory. Each harness's run leaves its own there, 32 MB, and each
    state of the source 9 GB where they are all compiled to list them;
    nothing else removes one. 43 GB of them filled the disk and ended a
    run with its output unwritten. Only directories with Kani's metadata
    go: the build script's own output is among them, and without its
    assembly files nothing compiles again."""
    outs = os.path.join(env["CARGO_TARGET_DIR"], "kani", "*", "debug", "build", "blake3-servil-core", "*", "out")
    sets = {os.path.dirname(path) for path in glob.glob(os.path.join(outs, "*.kani-metadata.json"))}
    for stale in sorted(sets, key=os.path.getmtime)[:-1]:
        shutil.rmtree(stale)


def harnesses(env):
    """Every harness's full name, from the metadata Kani writes when it
    compiles them all (`--only-codegen`)."""
    subprocess.run(["cargo", "kani"] + FLAGS + ["--only-codegen"], cwd=ROOT, env=env, check=True, capture_output=True)
    prune(env)
    pattern = os.path.join(env["CARGO_TARGET_DIR"], "kani", "*", "debug", "build", "blake3-servil-core", "*", "out", "*.kani-metadata.json")
    newest = max(glob.glob(pattern), key=os.path.getmtime)
    with open(newest) as f:
        return sorted(h["pretty_name"] for h in json.load(f)["proof_harnesses"])


def harness_times(out):
    """Each harness's verification time and verdict from Kani's output:
    [(name, seconds, passed)], in the order Kani checked them."""
    found = []
    for block in re.split(r"^Checking harness ", out, flags=re.M)[1:]:
        name = block.split("...", 1)[0].strip()
        seconds = re.search(r"^Verification Time: ([0-9.]+)s", block, re.M)
        if seconds:
            found.append((name, float(seconds.group(1)), "VERIFICATION:- SUCCESSFUL" in block))
    return found


def copy_tree(to):
    """The repository's tracked files and its lockfile, as the working tree has them, into `to`."""
    files = subprocess.run(["git", "-C", ROOT, "ls-files", "-z"], capture_output=True, check=True).stdout.split(b"\0")
    for name in [f.decode() for f in files if f] + ["Cargo.lock"]:
        src = os.path.join(ROOT, name)
        if os.path.isfile(src):
            os.makedirs(os.path.dirname(os.path.join(to, name)), exist_ok=True)
            shutil.copy2(src, os.path.join(to, name))


def plant(tree, path, after, old, new):
    full = os.path.join(tree, path)
    with open(full) as f:
        text = f.read()
    at = text.index(old, text.index(after))
    with open(full, "w") as f:
        f.write(text[:at] + new + text[at + len(old):])


# The most one harness was measured to take (the end-to-end tree at 15
# chunks and a byte, and at its most lengths: 5.2 GB), with room to spare.
WORKER_MEMORY = 6 << 30


def worker_count():
    """How many harnesses to run at once: half the CPUs (CBMC is
    single-threaded, and Kani's compiler and driver share the rest), and
    no more than the available memory holds at WORKER_MEMORY each."""
    with open("/proc/meminfo") as f:
        available = next(int(line.split()[1]) << 10 for line in f if line.startswith("MemAvailable:"))
    return max(1, min((os.cpu_count() or 2) // 2, available // WORKER_MEMORY))


def main(parts):
    env = environment()
    names = [n for n in harnesses(env) if not parts or any(p in n for p in parts)]
    if not names:
        sys.exit(f"check.py: no harness's name contains any of {parts}")
    # One `cargo kani` a harness: one process for them all keeps every
    # harness's CBMC output and ran out of memory partway through. Each
    # worker has its own target directory.
    workers = min(worker_count(), len(names))
    print(f"check.py: {len(names)} harness(es), {workers} at a time")
    free = queue.Queue()
    for i in range(workers):
        free.put(dict(env, CARGO_TARGET_DIR=f"{env['CARGO_TARGET_DIR']}-{i}"))

    def run(name):
        # A target directory no other worker is using, returned after.
        own = free.get()
        try:
            return name, kani(own, ROOT, name)
        finally:
            prune(own)
            free.put(own)

    failed, most = 0, {program: (0, "") for program in PROGRAMS}
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        for name, (passed, out, memory) in pool.map(run, names):
            # Each harness's own time, kept and compared as every check's is
            # (tools/timings.py): a harness that slows is said, not hidden in a total.
            for _, seconds, ok in harness_times(out):
                key = "kani:" + name.removeprefix("kani_proofs::")
                usual, slower = timings.record(key, seconds, ok)
                print(timings.verdict(key, seconds, usual, slower))
            # A program too brief to be seen is left out (it is looked for twice a second).
            print(f"check.py: {name} memory: " + (", ".join(f"{program} {memory[program]} MB" for program in PROGRAMS if program in memory) or "not seen"))
            for program in PROGRAMS:
                most[program] = max(most[program], (memory.get(program, 0), name))
            if not passed:
                failed += 1
                print(f"check.py: {name} FAILED", file=sys.stderr)
                print(out[-4000:], file=sys.stderr)
    print(f"check.py: {len(names) - failed} of {len(names)} harnesses verified")
    for program, (mb, name) in most.items():
        print(f"check.py: the most memory in {program}: {mb} MB ({name})")
    for what, path, after, old, new, harness, want in CONTROLS:
        with tempfile.TemporaryDirectory(prefix="kani-control-") as tree:
            copy_tree(tree)
            plant(tree, path, after, old, new)
            ok, out, _ = kani(env, tree, harness)
        caught = not ok and want in out
        print(f"check.py: control, {what}: {'caught' if caught else 'MISSED'}")
        failed += not caught
    print(f"check.py: {'all harnesses verified and every control caught' if not failed else f'{failed} FAILED'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
