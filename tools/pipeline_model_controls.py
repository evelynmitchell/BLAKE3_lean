#!/usr/bin/env python3
"""The Pipeline's Shuttle model fails for each of these planted faults.

    python3 tools/pipeline_model_controls.py

Each fault is one edit of threads/src/pipeline.rs that breaks a handing-
over between the caller and the workers. The model
(threads/tests/shuttle_pipeline.rs) is run on the edited file and must
fail. A fault the model passes is a hole in the model, and this exits 1
naming it. The model must also pass on the file as it is.

Takes a build of the model per fault (about half a minute each).

The faults are planted in a copy of the tree, never in the tree. (Until
November 19, 2026 they were planted in the file where it lies. A run
that was stopped half-way left its fault there, and the next check of
that tree failed in the model and looked like a fault of the Pipeline;
a run that put the file back wrote over what had been saved to it
meanwhile; and any build of the tree during a run could compile a
fault.)

The copy holds the files Git knows or would add, and the lock files, as
they are in the working tree when the run begins: what is saved to the
tree during a run is neither tested nor touched. (The tree is read
while others may write it. A run that finds a file changed under its
reading stops and says so.) It lies in the build directory
(pipeline-model-controls/ in CARGO_TARGET_DIR, or in target/ here),
which Git ignores, with a build directory of its own beside it, so that
no build of the tree can take a build of the copy for its own. Each run
makes the copy anew. Between runs it holds the last fault planted;
nothing but this script builds from it. Each fault's run is kept whole
beside the copy (logs/NN.log): the line this prints for a fault is a
reading of it. A run counts only where Cargo compiled the Pipeline's
package for it and the model's test ran. One run at a time uses it: a
second run waits for the first, and a run ends what an earlier run that
was killed outright left running (its build, its model).
"""

from dataclasses import dataclass
import fcntl
import os
import re
import shutil
import signal
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE = os.path.join("threads", "src", "pipeline.rs")
# Git ignores them, and a build with --locked needs them.
LOCK_FILES = ("Cargo.lock", os.path.join("threads", "Cargo.lock"))

@dataclass(frozen=True)
class Failure:
    """Typed classification of a model failure (`kind` separates scheduler
    deadlocks from raw panic payloads, Pipeline stops, allocator aborts, and
    unexplained signals so arbitrary panic text cannot spoof a deadlock)."""

    kind: str
    detail: str


@dataclass(frozen=True)
class Expect:
    """Admissible failure kind (and optional anchored regex on `detail`)."""

    kind: str
    pattern: str | None = None


# Anchored regex matching Shuttle's exact labelled digest-comparison assertion
# failure lines alone (rejecting bare unlabelled `assert_eq!` failures such as
# batch-shape checks as well as unrelated `assert_eq!` messages).
DIGEST_MISMATCH_RE = (
    r"^assertion `left == right` failed: "
    r"(?:message \d+'s digest|batch \d+'s digest \d+|tail message digest|"
    r"second Plain message digest|reused-slot distinct-key override digest)$"
)
BATCH_DIGEST_MISMATCH_RE = r"^assertion `left == right` failed: batch \d+'s digest \d+$"
STORAGE_UAF_RE = r"^PipeStorage used after release$"
# Match Rust panic headers including empty thread names, apostrophes, and
# multiline thread names, separating the thread name from the panic location.
PANIC_HEADER_RE = re.compile(r"^thread '.*'(?: \(\d+\))? panicked at (.+)$")
PANIC_CONTINUATION_RE = re.compile(r"^.*'(?: \(\d+\))? panicked at (.+)$")
# Match Shuttle's runtime source path (either `shuttle/src/runtime/` or a
# versioned crate `shuttle-<major>.<minor>.<patch>.../src/runtime/`), rejecting
# unrelated crates like `shuttle-adapter/src/runtime/`.
SHUTTLE_LOC_RE = re.compile(r"(?:^|[/\\])shuttle(?:-\d+\.\d+\.\d+[^/\\\s]*)?[/\\]src[/\\]runtime[/\\]")
SHUTTLE_DEADLOCK_RE = re.compile(r"^deadlock! blocked tasks:\s*\[(.*)\]$")

EXPECT_DEADLOCK = (Expect("deadlock"),)
EXPECT_DIGEST_MISMATCH = (Expect("panic", DIGEST_MISMATCH_RE),)
EXPECT_STORAGE_UAF = (Expect("panic", STORAGE_UAF_RE),)

# (name, the text to find once, what replaces it, admissible Expect entries)
FAULTS = [
    (
        "a group is published done before its members are hashed",
        "        unsafe { task.run_members(&tree) };\n",
        "        self.slot.get().group_completed[group_idx].swap(epoch, Ordering::SeqCst);\n        unsafe { task.run_members(&tree) };\n",
        EXPECT_DIGEST_MISMATCH,
    ),
    (
        "a finished task wakes no one",
        "    publish();\n    waker.notify_after_seqcst();\n",
        "    publish();\n",
        EXPECT_DEADLOCK,
    ),
    (
        "a room piece is published done before it is hashed",
        "        let slot = unsafe { *pnode.slot.get() } as usize;",
        "        pnode.done.swap(true, Ordering::SeqCst);\n        let slot = unsafe { *pnode.slot.get() } as usize;",
        (Expect("panic", r"^a chaining value that was never set$"), Expect("panic", DIGEST_MISMATCH_RE)),
    ),
    (
        "a room piece gives its room back before it has read it",
        "        let ptr = unsafe { rooms.room_ptr(room_idx as usize).add(offset) };\n        let bytes = unsafe { core::slice::from_raw_parts(ptr, len) };\n        let tree = self.tree_for_worker(slot, custom, use_sme2);\n        let value = if index == 0 {\n            RoomValue::First(blake3_servil_core::__private::tree_subtree_halves(&tree, ROOM_LEVEL, index, bytes))\n        } else if len == ROOM_LEN {\n            RoomValue::Whole(tree.subtree_cv(ROOM_LEVEL, index, bytes))\n        } else {\n            RoomValue::Last(tree.last_cv(index << ROOM_LEVEL, bytes))\n        };\n        // Sound: this piece's output is its worker's alone until `done`.\n        unsafe { *pnode.out.0.get() = value };\n        self.rooms.release_n(room_idx, 1);",
        "        self.rooms.release_n(room_idx, 1);\n        let ptr = unsafe { rooms.room_ptr(room_idx as usize).add(offset) };\n        let bytes = unsafe { core::slice::from_raw_parts(ptr, len) };\n        let tree = self.tree_for_worker(slot, custom, use_sme2);\n        let value = if index == 0 {\n            RoomValue::First(blake3_servil_core::__private::tree_subtree_halves(&tree, ROOM_LEVEL, index, bytes))\n        } else if len == ROOM_LEN {\n            RoomValue::Whole(tree.subtree_cv(ROOM_LEVEL, index, bytes))\n        } else {\n            RoomValue::Last(tree.last_cv(index << ROOM_LEVEL, bytes))\n        };\n        unsafe { *pnode.out.0.get() = value };",
        EXPECT_DIGEST_MISMATCH,
    ),
    (
        "a message's pieces are published done before the last is hashed",
        "                if unsafe { (*tasks_left_ptr).fetch_sub(1, Ordering::AcqRel) } == 1 {",
        "                if unsafe { (*tasks_left_ptr).fetch_sub(1, Ordering::AcqRel) } != 0 {",
        (Expect("panic", r"^the last piece supplied its value$"), Expect("panic", DIGEST_MISMATCH_RE)),
    ),
    (
        "a storage is freed while a Room still holds it",
        "        if unsafe { (*st).holders.fetch_sub(n, Ordering::AcqRel) } == n {",
        "        if unsafe { (*st).holders.fetch_sub(n, Ordering::AcqRel) } >= n {",
        EXPECT_STORAGE_UAF,
    ),
    (
        "a Room's drop gives back one credit more than it has",
        "        let unused = ROOM_CREDITS - (self.commits as usize);",
        "        let unused = ROOM_CREDITS - (self.commits as usize) + (self.commits != 0) as usize;",
        EXPECT_DIGEST_MISMATCH,
    ),
    (
        "a Room's drop wakes no one",
        "        } else if prev == unused {\n            // Even if `Pipeline::drop` raced right after `fetch_sub` and freed\n            // `PipeStorage`, `waker` lives in `&'static PipeSlot` and waking it\n            // is benign.\n            waker.notify_after_seqcst();\n        }",
        "        }",
        EXPECT_DEADLOCK,
    ),
    (
        "a loan's event comes before the loan is marked complete",
        "                    let (waker, done_ptr, loan_mark) = unsafe { &*st }.finish_multi_slot(slot, custom);\n                    if let Some((loan_completed, epoch)) = loan_mark {\n                        loan_completed.store(epoch, Ordering::Release);\n                    }\n                    finished(waker, || {\n                        // Sound: `done_ptr` points to `slot_done[slot]` inside `*st`,\n                        // live until this `SeqCst` swap completes.\n                        unsafe { (*done_ptr).swap(true, Ordering::SeqCst) };\n                    });",
        "                    let (waker, done_ptr, loan_mark) = unsafe { &*st }.finish_multi_slot(slot, custom);\n                    finished(waker, || {\n                        unsafe { (*done_ptr).swap(true, Ordering::SeqCst) };\n                    });\n                    if let Some((loan_completed, epoch)) = loan_mark {\n                        loan_completed.store(epoch, Ordering::Release);\n                    }",
        (Expect("stop", r"^a Pipeline Lent guard was dropped before its message finished hashing"),),
    ),
    (
        "a batch's tasks are published done before the last has hashed",
        "                let tasks_left_ptr = unsafe { &*st }.run_multi_piece(slot, piece as usize, custom, use_sme2);",
        "                let tasks_left_ptr = unsafe { &*st }.run_multi_piece(slot, piece as usize, custom, use_sme2);\n                let is_batch = matches!(unsafe { (*(&*st).multi[slot].get()).kind }, MultiKind::Batch { .. });\n                if is_batch && unsafe { (&*(&*st).multi[slot].get()).pieces } >= 2 {\n                    if unsafe { (*tasks_left_ptr).fetch_sub(1, Ordering::AcqRel) } == 2 {\n                        let (waker, done_ptr, _) = unsafe { &*st }.finish_multi_slot(slot, custom);\n                        finished(waker, || { unsafe { (*done_ptr).swap(true, Ordering::SeqCst) }; });\n                    }\n                    return;\n                }",
        (Expect("panic", BATCH_DIGEST_MISMATCH_RE),),
    ),
    (
        "a storage retirement is omitted when its last holder drops",
        "            crate::pipeline_sync::retire_storage!(st);",
        "            let _ = st;",
        (Expect("panic", r"^assertion `left == right` failed: all allocated PipeStorages retired before run end$"),),
    ),
    (
        "a worker reads PipeSlot from storage after publishing completion",
        "                let (waker, completed, epoch) = unsafe { &*st }.run_group(group as usize, custom_slot, use_sme2);\n                finished(waker, || {\n                    completed.swap(epoch, Ordering::SeqCst);\n                });",
        "                let (_, completed, epoch) = unsafe { &*st }.run_group(group as usize, custom_slot, use_sme2);\n                completed.swap(epoch, Ordering::SeqCst);\n                unsafe { &*st }.slot.get().waker.notify_after_seqcst();",
        EXPECT_STORAGE_UAF,
    ),
    (
        "a worker loads a storage atomic after publishing completion",
        "                let (waker, done_ptr) = unsafe { &*st }.run_room_piece(pnode as usize, custom, use_sme2);\n                finished(waker, || {\n                    // Sound: `done_ptr` points to `pieces[pnode].done` inside `*st`,\n                    // live until this `SeqCst` swap completes.\n                    unsafe { (*done_ptr).swap(true, Ordering::SeqCst) };\n                });",
        "                let (waker, done_ptr) = unsafe { &*st }.run_room_piece(pnode as usize, custom, use_sme2);\n                finished(waker, || {\n                    unsafe { (*done_ptr).swap(true, Ordering::SeqCst) };\n                    let _ = unsafe { (*done_ptr).load(Ordering::Acquire) };\n                });",
        EXPECT_STORAGE_UAF,
    ),
    (
        "Room::drop reads storage after releasing its credits",
        "        let (waker, ref_ptr) = {\n            let st = self.storage();\n            (&st.slot.get().waker, core::ptr::addr_of!(st.rooms.refs[self.index as usize]))\n        };\n        // Sound: `ref_ptr` points to `rooms.refs[self.index]` inside `*self.storage`,\n        // which stays live until this `SeqCst` subtraction completes.\n        let prev = unsafe { (*ref_ptr).fetch_sub(unused, Ordering::SeqCst) };",
        "        let ref_ptr = core::ptr::addr_of!(self.storage().rooms.refs[self.index as usize]);\n        let prev = unsafe { (*ref_ptr).fetch_sub(unused, Ordering::SeqCst) };\n        let waker = &self.storage().slot.get().waker;",
        EXPECT_STORAGE_UAF,
    ),
    (
        "a reused PipeSlot drops its saved group epoch",
        "push(FreeSlot { slot, next_group_epoch,",
        "push(FreeSlot { slot, next_group_epoch: 1,",
        (Expect("panic", r"^saved next_group_epoch must exceed completed group epoch$"),),
    ),
    (
        "a reused PipeSlot drops its saved loan epoch",
        "next_loan_epoch });",
        "next_loan_epoch: 1 });",
        (
            Expect("panic", r"^reused PipeSlot must advance loan_completed epoch: prev=\d+ (?:next|got)=\d+$"),
            Expect("panic", r"^saved next_loan_epoch must exceed completed loan epoch$"),
        ),
    ),
    (
        "a non-last multi-piece worker reads storage after tasks_left decrement",
        "                    });\n                }\n            }\n        }\n    }",
        "                    });\n                } else {\n                    let _ = unsafe { (*tasks_left_ptr).load(Ordering::Acquire) };\n                }\n            }\n        }\n    }",
        EXPECT_STORAGE_UAF,
    ),
]


def home():
    """Where the copy and its builds go: in the build directory in use."""
    return os.path.join(os.path.abspath(os.environ.get("CARGO_TARGET_DIR") or os.path.join(ROOT, "target")), "pipeline-model-controls")


# The Pipeline's package, as Cargo names what it compiles.
PACKAGE = "blake3-servil"

# Upper bound (seconds) on one build+model run so a fault that loops
# without deadlocking cannot hang indefinitely (BLAKE3 #465).
DEFAULT_MODEL_TIMEOUT = 600.0


def model_timeout():
    raw = os.environ.get("PIPELINE_MODEL_CONTROLS_TIMEOUT")
    if raw is None:
        return DEFAULT_MODEL_TIMEOUT
    try:
        secs = float(raw)
    except ValueError:
        sys.exit(f"pipeline_model_controls: invalid PIPELINE_MODEL_CONTROLS_TIMEOUT: {raw!r}")
    if secs <= 0:
        sys.exit(f"pipeline_model_controls: PIPELINE_MODEL_CONTROLS_TIMEOUT must be positive, got {raw!r}")
    return secs


def _proc_start_ticks(pid):
    try:
        with open(f"/proc/{pid}/stat", "rb") as f:
            rest = f.read().rsplit(b")", 1)[1].split()
        # Field 22 (1-indexed) is starttime; field 3 is index 0 after ')'.
        return rest[19].decode()
    except (OSError, IndexError, UnicodeDecodeError):
        return None


def _active_run_path():
    return os.path.join(home(), "active-run")


def _record_active_run(pid):
    ticks = _proc_start_ticks(pid)
    if ticks is None:
        return
    path = _active_run_path()
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(f"{pid} {ticks}\n")
    os.replace(tmp, path)


def _clear_active_run():
    try:
        os.remove(_active_run_path())
    except FileNotFoundError:
        pass


def model_passes(copy, timeout=None):
    """Whether the model passes on the copy as it is now, and what it
    said. The copy's source was written since its last build (the copy
    made anew, or a fault planted), so Cargo must compile the Pipeline's
    package for this run, and say so: a run for which it compiled
    nothing ran an earlier build (Cargo takes a source no newer than its
    last build for unchanged, and a clock or a file system can make a
    new file no newer), and is no verdict on this source. A run that
    passes ran the model's one test."""
    if timeout is None:
        timeout = model_timeout()
    # Force plain Cargo diagnostics so CARGO_TERM_COLOR=always cannot wrap
    # `Compiling` in ANSI escape sequences and break the compile check (#465).
    env = {
        **os.environ,
        "RUSTFLAGS": "--cfg shuttle",
        "CARGO_TARGET_DIR": os.path.join(home(), "target"),
        "CARGO_TERM_COLOR": "never",
    }
    run = None
    timed_out = False
    try:
        # In a process group of its own: a stop or timeout stops the
        # build and the model with it.
        # --nocapture: the model names each scenario as it begins, and a
        # process that the Pipeline stops takes what was captured with it.
        run = subprocess.Popen(
            ["cargo", "test", "--locked", "--release", "--test", "shuttle_pipeline", "--", "--nocapture"],
            cwd=os.path.join(copy, "threads"), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
        _record_active_run(run.pid)
        try:
            stdout, stderr = run.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(run.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            stdout, stderr = run.communicate()
    except BaseException:
        # Stopped (a signal's exception) while the model ran: the whole
        # group, whether or not Cargo itself has ended by now.
        if run is not None:
            try:
                os.killpg(run.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            run.wait()
        raise
    finally:
        _clear_active_run()
    if timed_out:
        sys.exit(f"pipeline_model_controls: the model timed out after {timeout:g} s:\n{stdout[-2000:]}\n{stderr[-2000:]}")
    # A fault may show as a failed comparison, a deadlock Shuttle reports,
    # or the Pipeline's own stop of the process: each is a panic or a
    # signal after the test began. Anything else is no verdict.
    began = "running 1 test" in stdout
    if run.returncode != 0 and not began:
        sys.exit(f"pipeline_model_controls: the model did not build or run:\n{stdout[-2000:]}\n{stderr[-2000:]}")
    if not re.search(rf"^\s*Compiling {re.escape(PACKAGE)} v", stderr, re.M):
        sys.exit(f"pipeline_model_controls: Cargo compiled nothing of {PACKAGE} for this run, whose source was just written: "
                 f"it ran an earlier build, which says nothing of this source\n{stderr[-2000:]}")
    if run.returncode == 0 and not re.search(r"^test result: ok\. 1 passed", stdout, re.M):
        sys.exit(f"pipeline_model_controls: the run ended well and the model's one test did not run:\n{stdout[-2000:]}\n{stderr[-2000:]}")
    return run.returncode == 0, stdout + stderr


def _is_nonempty_deadlock_payload(payload):
    m = SHUTTLE_DEADLOCK_RE.match(payload)
    if not m:
        return False
    inner = m.group(1).strip()
    return bool(inner) and any(ch not in " \t]" for ch in inner)


def _find_first_panic(lines):
    """Return `(location, payload_line)` for the first Rust panic in `lines`,
    including empty or multiline thread names, stopping on line `i` when
    `PANIC_HEADER_RE` matches there (so a later assertion line containing
    `' panicked at ` can never override the first panic), and never crossing
    a second `thread '` header."""
    for i, line in enumerate(lines):
        if not line.startswith("thread '"):
            continue
        m0 = PANIC_HEADER_RE.match(line)
        if m0:
            payload = lines[i + 1].strip() if i + 1 < len(lines) else ""
            return m0.group(1), payload
        for j in range(i + 1, len(lines)):
            if lines[j].startswith("thread '"):
                return "", ""
            mc = PANIC_CONTINUATION_RE.match(lines[j])
            if mc:
                payload = lines[j + 1].strip() if j + 1 < len(lines) else ""
                return mc.group(1), payload
        return "", ""
    return None, None


def how_it_failed_parts(said):
    """Where and how a run of the model failed: `(scenario, Failure(kind, detail))`
    where `scenario` is the last model scenario begun and `Failure.kind`
    separates Shuttle scheduler deadlocks (`"deadlock"`) from raw panic
    payloads (`"panic"`), Pipeline stops (`"stop"`), and unexplained signals
    (`"signal"`)."""
    scenarios = [line.split(": ", 1)[1].strip() for line in said.splitlines() if line.startswith("shuttle_pipeline: ")]
    lines = said.splitlines()
    panic_loc, payload = _find_first_panic(lines)
    stops = [line.strip() for line in lines if line.startswith("blake3-servil: ")]
    if panic_loc is not None:
        if SHUTTLE_LOC_RE.search(panic_loc) and _is_nonempty_deadlock_payload(payload):
            failure = Failure("deadlock", "a deadlock")
        else:
            failure = Failure("panic", payload)
    elif stops:
        failure = Failure("stop", stops[-1][len("blake3-servil: "):])
    else:
        # Cargo's line for a test process that a signal ended.
        signalled = re.search(r"\(signal: [^)]*\)", said)
        failure = Failure("signal", "the process ended with no word of the model's" + (f" {signalled[0]}" if signalled else ""))
    return (scenarios[-1] if scenarios else "no scenario"), failure


def matches_expected(failure, expected):
    for exp in expected:
        if failure.kind != exp.kind:
            continue
        if exp.pattern is None or re.search(exp.pattern, failure.detail):
            return True
    return False


def format_failure(failure):
    if failure.kind == "stop":
        return f"the Pipeline stopped the process: {failure.detail}"
    return failure.detail


def how_it_failed(said):
    scenario, failure = how_it_failed_parts(said)
    return f"in {scenario}: {format_failure(failure)[:140]}"


def tree_files():
    """The tree's files and symbolic links, as paths from its root: what
    Git knows or would add, and the lock files; those that are there now.
    Nothing of the build directory's, should it lie in the tree under a
    name Git does not ignore: the copy would hold a copy of itself."""
    listed = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=ROOT, check=True, stdout=subprocess.PIPE).stdout
    names = {os.fsdecode(name) for name in listed.split(b"\0") if name} | set(LOCK_FILES)
    builds = os.path.dirname(home()) + os.sep
    there = lambda path: os.path.islink(path) or os.path.isfile(path)
    return sorted(name for name in names if there(os.path.join(ROOT, name)) and not os.path.join(ROOT, name).startswith(builds))


def end_earlier_runs():
    """End what a run that was killed outright left running (its build,
    its model): they would read the copy while this run makes it anew,
    and their builds would land among this run's. If an active-run record
    names a previous session leader whose start time and target env still
    match, end its whole process group first; then sweep any remaining
    descendants carrying the copy's private CARGO_TARGET_DIR. Where the
    system has no /proc to ask, nothing is looked for."""
    if not os.path.isdir("/proc"):
        return
    mark = os.fsencode("CARGO_TARGET_DIR=" + os.path.join(home(), "target"))
    rec = _active_run_path()
    if os.path.isfile(rec):
        try:
            with open(rec) as f:
                parts = f.read().split()
            if len(parts) == 2:
                pgid, recorded_ticks = int(parts[0]), parts[1]
                if pgid != os.getpid() and _proc_start_ticks(pgid) == recorded_ticks:
                    with open(f"/proc/{pgid}/environ", "rb") as ef:
                        if mark in ef.read().split(b"\0"):
                            os.killpg(pgid, signal.SIGKILL)
        except (OSError, ValueError):
            pass
        _clear_active_run()
    for _ in range(100):
        found = False
        for entry in os.listdir("/proc"):
            if not entry.isdigit() or int(entry) == os.getpid():
                continue
            try:
                with open(f"/proc/{entry}/environ", "rb") as f:
                    theirs = f.read().split(b"\0")
            except OSError:
                continue
            if mark in theirs:
                found = True
                try:
                    os.kill(int(entry), signal.SIGKILL)
                except OSError:
                    pass
        if not found:
            return
        time.sleep(0.05)
    sys.exit(f"pipeline_model_controls: processes of an earlier run are still at work for {home()}")


def make_copy(copy, read=None):
    """Make the copy anew: the tree's files, byte for byte, with their
    modes, and its symbolic links as links. Anew, not brought up to date:
    whatever an earlier run or an earlier tree left there is gone, and
    every file is newer than every build made from the copy before
    (Cargo takes a source no newer than its last build for unchanged).
    `read` is called with each file's name after it is read (the tests'
    way of saving a file while the copy is made)."""
    if os.path.lexists(copy):
        shutil.rmtree(copy)
    names = tree_files()
    seen = {}
    for name in names:
        source, path = os.path.join(ROOT, name), os.path.join(copy, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if os.path.islink(source):
            target = os.readlink(source)
            if read:
                read(name)
            os.symlink(target, path)
            seen[name] = ("link", target)
            continue
        was = os.stat(source)
        with open(source, "rb") as f:
            data = f.read()
        if read:
            read(name)
        with open(path, "wb") as f:
            f.write(data)
        os.chmod(path, was.st_mode & 0o777)
        seen[name] = ("file", was.st_dev, was.st_ino, was.st_mtime_ns, was.st_size)
    # The tree is not held still while it is read. A file written or link
    # retargeted meanwhile may have been taken half-written, or beside
    # files of an earlier moment: no tree that ever was.
    now = {}
    for name in seen:
        src = os.path.join(ROOT, name)
        try:
            if os.path.islink(src):
                now[name] = ("link", os.readlink(src))
            else:
                is_now = os.stat(src)
                now[name] = ("file", is_now.st_dev, is_now.st_ino, is_now.st_mtime_ns, is_now.st_size)
        except OSError:
            now[name] = None
    changed = sorted(name for name in seen if now[name] != seen[name])
    if changed or tree_files() != names:
        sys.exit("pipeline_model_controls: the tree changed while it was copied" + (f" ({', '.join(changed[:3])})" if changed else "") + ": nothing was built; run this again")


def stopped(signum, _frame):
    # As an exception: the model's build and the model stop with the run.
    sys.exit(f"pipeline_model_controls: stopped by signal {signum}")


def main():
    if sys.argv[1:]:
        sys.exit("pipeline_model_controls: takes no argument")
    for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(signum, stopped)
    copy = os.path.join(home(), "tree")
    os.makedirs(home(), exist_ok=True)
    # One run at a time plants faults in the copy. The lock ends with the
    # process, however it ends.
    with open(os.path.join(home(), "lock"), "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            print(f"pipeline_model_controls: another run is using {copy}: waiting for it", flush=True)
            fcntl.flock(lock, fcntl.LOCK_EX)
        controls(copy)


def controls(copy):
    end_earlier_runs()
    make_copy(copy)
    source = os.path.join(copy, SOURCE)
    # Never write a fault through a symbolic link into the working tree (#465).
    if os.path.islink(source) or not os.path.isfile(source):
        sys.exit(f"pipeline_model_controls: {SOURCE} must be a regular file, not a symbolic link")
    with open(source, "rb") as f:
        original = f.read().decode()
    for name, find, _, expected in FAULTS:
        if original.count(find) != 1:
            sys.exit(f"pipeline_model_controls: the place of the fault '{name}' is not there once: update this script")
        if not expected:
            sys.exit(f"pipeline_model_controls: fault '{name}' declares no admissible failure class")
    passes, said = model_passes(copy)
    if not passes:
        sys.exit(f"pipeline_model_controls: the model fails on the Pipeline as it is:\n{said[-6000:]}")
    # Each fault's run, as it said it: this run's alone.
    shutil.rmtree(os.path.join(home(), "logs"), ignore_errors=True)
    os.makedirs(os.path.join(home(), "logs"))
    missed = []
    unattributed = []
    for name, find, replace, expected in FAULTS:
        if os.path.islink(source):
            sys.exit(f"pipeline_model_controls: {SOURCE} became a symbolic link before fault '{name}'")
        with open(source, "wb") as f:
            f.write(original.replace(find, replace).encode())
        passes, said = model_passes(copy)
        # What the run said, whole, beside the copy: the line below is a
        # reading of it.
        with open(os.path.join(home(), "logs", f"{len(os.listdir(os.path.join(home(), 'logs'))):02}.log"), "w") as f:
            f.write(f"{name}\n\n{said}")
        if passes:
            print(f"MISSED  {name}", flush=True)
            missed.append(name)
            continue
        scenario, failure = how_it_failed_parts(said)
        reason = f"in {scenario}: {format_failure(failure)}"
        if matches_expected(failure, expected):
            print(f"caught  {name} ({reason})", flush=True)
        else:
            print(f"NO VERDICT  {name} (unrelated failure: {reason})", flush=True)
            unattributed.append(name)
    if missed or unattributed:
        parts = []
        if missed:
            parts.append(f"passes {len(missed)} planted faults")
        if unattributed:
            parts.append(f"no verdict on {len(unattributed)} planted faults (unrelated failure)")
        sys.exit(f"pipeline_model_controls: {'; '.join(parts)}")
    print(f"pipeline_model_controls: the model fails for each of {len(FAULTS)} planted faults")


if __name__ == "__main__":
    main()
