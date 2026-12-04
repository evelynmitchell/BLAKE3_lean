# How to review code for logic bugs

A logic bug is a wrong result with no crash: the code breaks a rule it
was meant to keep, and no sanitizer, assertion or proof of memory safety
notices. This page is the procedure for hunting them, for a person or an
AI agent. It follows Anthropic's article
[Finding logic bugs](https://www.anthropic.com/research/finding-logic-bugs),
with what the first run here taught
([experiments/logic-bug-review](experiments/logic-bug-review/README.md)).

The whole of it: **read the code as a proof, and turn every doubt into
an input you run against something independent.**

## 1. Fix the scope and the oracle

- **Pick one part with a clear job**, a few thousand lines: a type and
  the calls that drive it. State what a right answer is.
- **Find an independent implementation** to compare with: a reference
  library, a slower path through other code, a specification you can
  run. Without one a test can only compare the code with itself.
- **Say what is out of scope** before starting, and keep the list for
  the record.

## 2. Read the code as an informal proof

Rigor isn't the aim. The proof is a way to make doubts surface.

- For each piece, **write the claims it relies on**, one sentence each:
  what a field always holds, what a caller always passes, why an index
  is in range, why two things never share a place.
- **Settle each claim from the code**, naming the lines that make it
  true. Follow every writer of a field, not only the obvious one.
- **Look hardest where state outlives a call:** caches, lazily deferred
  work, storage reused by index, flags left set, counters near a limit,
  copies that take part of a value.
- **Look at every pair of features**, since most logic bugs live between
  two that are each right alone: clone then continue, finish then reuse,
  seek then read, one path's leftovers met by another path.
- A claim you can't settle is not yet a bug. It is an input to run
  (step 3). Keep a table of claims: it becomes the record.

## 3. Turn doubts into inputs

- **For a specific doubt, write the one input** that would show it, and
  run it against the oracle.
- **For the rest, write a randomized state-machine test** over the
  public API:
  - keep a simple model beside each object (for a hasher, the bytes fed
    so far);
  - at each step pick an operation at random, apply it to the object
    and the model, then compare with the oracle;
  - include every public operation, and several objects that interact;
  - draw sizes from the boundaries the code treats apart, with one less
    and one more of each, and zero;
  - print the seed and step on a failure, so it replays.
- **Run it on every configuration you can reach:** each mode, and each
  platform's code path. A copy of the library that reads an environment
  variable in its CPU detection reaches the narrower ones on one machine.

## 4. Ask what the random test can't reach

A clean random run proves little about states it never entered.

- **From the proof, list the states that need a long or exact
  approach:** a deep stack, a full table, a counter near its limit.
  Work out the smallest input that enters each.
- **Write a targeted test for each**, when the random one's sizes fall
  short.
- **Confirm the state was entered.** Put a counter on the branch in a
  throwaway copy of the code and print it. Without this, "it passed"
  may mean "it never got there".

## 5. See every test fail

A test counts only once it has been seen to fail (AGENTS.md, guideline
4).

- **Plant one fault at a time** in a copy of the code: break a claim
  from step 2, such as dropping a guard, copying one byte too few or
  keeping a stale value.
- **Run every test against it** and record which caught it.
- **A fault no test catches is a finding about the tests.** Extend them
  until one does, or record the gap.

## 6. Triage a failure

- **Suspect the test first.** Check that the model matches what was
  really fed, in order. The first failure of the first run here was the
  test's own: it recorded pieces in the order it drew them and fed them
  in another.
- **Then reduce:** replay the seed, shorten the steps, and find the one
  operation that matters.
- **Check it is still present** on the current code and not already
  known, before reporting.
- **Report with the input**, the expected and actual results, and the
  claim it breaks.

## 7. Record the result, a clean one too

Put the record where the next reviewer will find it. It holds:

- the scope and the oracle;
- the table of claims;
- each test, what it drives, and its clean runs by configuration;
- the planted faults and what caught each;
- any false alarm, and why;
- **what the review doesn't show:** targets not run, ranges reasoned
  about and not tested, entry points left out.

Keep the test sources with it. A clean result is evidence, not proof:
the article's best model found 15 of its 21 known bugs unprompted.

## Working rules

- **Instrument a copy, never the tree.** Counters and forced platforms
  go in a worktree under `tmp/wt-*`; save them as a patch for the
  record, and don't commit them to shipped code.
- **Build as users do, with the checks on:** release mode with debug
  assertions and overflow checks. A library's own assertion firing is a
  finding too.
- **Run the long tests in the background** and keep reading meanwhile.
- **If stuck, ask a person for the rule.** The article's agents found
  20 or 21 of 21 bugs once told which rule to check, against 11 without.

## What it cost here

The first run covered about 3,000 lines in one agent session of a few
hours: most of it reading, about an hour writing the three tests, and
under an hour of machine time on a 4-CPU VM for the runs.
