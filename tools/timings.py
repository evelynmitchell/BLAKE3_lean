#!/usr/bin/env python3
"""Time each check, keep the times, and say when one runs slower than it did.

    python3 tools/timings.py run NAME -- COMMAND...   run COMMAND, record its time, compare
    python3 tools/timings.py show [NAME]              the recorded times, newest last

Every run appends a line to tmp/timings.tsv, or to $BLAKE3_TIMINGS
(untracked: the times are this machine's): when it ended, NAME, the machine's label, the commit, the
seconds it took, and whether it passed. A run is compared with the
median of the last five passing runs of NAME on the same label; past
1.2 times that median and 5 seconds more, it is reported as slower, on
stderr and in its result. Only passing runs are compared, and nothing
fails for it: a proof that takes longer is no wrong answer, and the
times of one machine say nothing of another's. `run` exits as COMMAND
does.

The label is $BLAKE3_MACHINE, or the CPU's architecture and count (never
the host's name: AGENTS.md, Privacy). tools/verify/long-proofs.sh and
tools/audit.py time their checks through this; a long job started with
tools/jobs.py runs its command through `run` to be timed.
"""

import os
import platform
import statistics
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HISTORY = os.environ.get("BLAKE3_TIMINGS") or os.path.join(ROOT, "tmp", "timings.tsv")
RUNS, RATIO, MARGIN = 5, 1.2, 5


def label():
    return os.environ.get("BLAKE3_MACHINE") or f"{platform.machine()}-{os.cpu_count()}cpu"


def commit():
    r = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short=12", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() or "unknown"


def history(path=HISTORY):
    """The recorded runs, oldest first: (ended, name, label, commit, seconds, passed)."""
    if not os.path.exists(path):
        return []
    rows = []
    with open(path) as f:
        for line in f:
            ended, name, where, rev, seconds, verdict = line.rstrip("\n").split("\t")
            rows.append((ended, name, where, rev, float(seconds), verdict == "pass"))
    return rows


def compare(name, seconds, where, rows):
    """The usual time of `name` on `where` (the median of its last RUNS
    passing runs), and whether `seconds` is slower than it: (median or
    None, slower)."""
    past = [s for _, n, w, _, s, ok in rows if n == name and w == where and ok][-RUNS:]
    if not past:
        return None, False
    usual = statistics.median(past)
    return usual, seconds > usual * RATIO + MARGIN


def record(name, seconds, passed, path=HISTORY):
    """Append one run, and compare it with the runs before it: (median or None, slower)."""
    where = label()
    usual, slower = compare(name, seconds, where, history(path)) if passed else (None, False)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a") as f:
        f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')}\t{name}\t{where}\t{commit()}\t{seconds:.1f}\t{'pass' if passed else 'fail'}\n")
    return usual, slower


def verdict(name, seconds, usual, slower):
    """One line saying how long `name` took, against its usual time."""
    if usual is None:
        return f"timings: {name} took {seconds:.0f} s (no earlier passing run on {label()})"
    return f"timings: {name} took {seconds:.0f} s, usually {usual:.0f} s on {label()}" + (" (SLOWER)" if slower else "")


def main(argv):
    if len(argv) >= 4 and argv[1] == "run" and argv[3] == "--":
        name, command = argv[2], argv[4:]
        start = time.monotonic()
        code = subprocess.call(command)
        seconds = time.monotonic() - start
        usual, slower = record(name, seconds, code == 0)
        print(verdict(name, seconds, usual, slower), file=sys.stderr, flush=True)
        return code
    if len(argv) in (2, 3) and argv[1] == "show":
        for ended, name, where, rev, seconds, passed in history():
            if len(argv) == 2 or name == argv[2]:
                print(f"{ended}  {name:28s} {where:16s} {rev}  {seconds:8.1f} s  {'pass' if passed else 'FAIL'}")
        return 0
    sys.exit(__doc__.split("\n\n")[1])


if __name__ == "__main__":
    sys.exit(main(sys.argv))
