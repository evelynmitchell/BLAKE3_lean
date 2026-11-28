---- MODULE RingReads ----
\* One b3sum reading thread's io_uring (b3sum/src/uring.rs) and the buffers
\* its reads write (b3sum/src/linux_pipe.rs): the small files' slots
\* (ColdRingState) and, for one cold large file, a window of Rooms
\* (stream_fd_into_rooms), on one ring. The kernel takes a queued read when
\* the thread enters (io_uring_enter, in Uring::submit_and_wait), and with
\* IORING_SETUP_DEFER_TASKRUN completes reads only while the thread enters
\* to wait for them; a read's completion (CQE) says the kernel is done with
\* its buffer. A panic may come at any step: a shipped build (panic =
\* "abort") stops the process there; a test build unwinds, and each frame
\* drops its values in Rust's order. Safe: while the process runs, every
\* buffer the kernel may still write is held, never freed or handed back.
EXTENDS Integers, FiniteSets, Sequences

CONSTANTS Slots,    \* small files' slots
          Rooms,    \* the large file's window
          Budget    \* reads in all (the files end)

Small == 1..Slots
Room == (Slots + 1)..(Slots + Rooms)
Buf == Small \cup Room
Results == {"bytes", "zero", "eintr", "eio"}

VARIABLES kst,      \* the ring's view of each buffer: none, queued, sub (the kernel has it), done (its CQE waits)
          res,      \* a done read's result
          own,      \* the thread's: free, held (a read or its CQE outstanding), ready (a Room with bytes)
          deferred, \* small slots whose CQE the large file's loop set aside (deferred_cqes)
          phase, eof, err, larges, pushes, unwinds, drops

vars == <<kst, res, own, deferred, phase, eof, err, larges, pushes, unwinds, drops>>

InFlight == {b \in Buf : kst[b] # "none"}             \* Uring.in_flight: pushed, not yet popped
LargeInFlight == {b \in Room : kst[b] # "none"}       \* stream_fd_into_rooms's in_flight_uring
Unsubmitted == {b \in Buf : kst[b] = "queued"}
Running == {"small", "large", "waitout", "finish"}

Init == /\ kst = [b \in Buf |-> "none"] /\ res = [b \in Buf |-> "zero"]
        /\ own = [b \in Buf |-> "free"] /\ deferred = {}
        /\ phase = "small" /\ eof = FALSE /\ err = FALSE /\ larges = 0 /\ pushes = 0
        /\ unwinds \in BOOLEAN /\ drops = <<>>

\* push_read: the read is queued on the buffer, held until its CQE is popped.
Push(b) == /\ kst' = [kst EXCEPT ![b] = "queued"] /\ own' = [own EXCEPT ![b] = "held"]

\* submit_and_wait(min): io_uring_enter takes every queued read, and
\* returns with at least `min` CQEs; a completion with more to read
\* (bytes, or EINTR) reserves its next read from the budget. A failed
\* enter (not EINTR, which loops) stops the process: some reads may
\* already be the kernel's (enter, uring.rs).
Enter(min) ==
    \/ \E C \in SUBSET {b \in Buf : kst[b] \in {"queued", "sub"}}:
       \E r \in [C -> Results]:
          LET more == {b \in C : r[b] \in {"bytes", "eintr"}} IN
          /\ Cardinality(C) + Cardinality({b \in Buf : kst[b] = "done"}) >= min
          /\ pushes + Cardinality(more) <= Budget
          /\ kst' = [b \in Buf |-> IF b \in C THEN "done" ELSE IF kst[b] = "queued" THEN "sub" ELSE kst[b]]
          /\ res' = [b \in Buf |-> IF b \in C THEN r[b] ELSE res[b]]
          /\ pushes' = pushes + Cardinality(more)
          /\ UNCHANGED phase
    \/ phase' = "aborted" /\ UNCHANGED <<kst, res, pushes>>

\* ColdRingState::queue_file: a free slot, its file's read queued.
QueueFile == /\ phase = "small" /\ pushes < Budget
             /\ \E b \in Small : own[b] = "free" /\ kst[b] = "none" /\ Push(b)
             /\ pushes' = pushes + 1
             /\ UNCHANGED <<res, deferred, phase, eof, err, larges, unwinds, drops>>

\* step_ring: with no CQE set aside, enter (waiting for one if any read
\* is in flight and the caller waits; else only to submit).
StepEnter == /\ phase \in {"small", "finish"} /\ deferred = {}
             /\ \/ InFlight # {} /\ Enter(1)
                \/ phase = "small" /\ Unsubmitted # {} /\ Enter(0)
             /\ UNCHANGED <<own, deferred, eof, err, larges, unwinds, drops>>

\* step_ring's CQEs (set-aside ones first, then the ring's): EINTR reads
\* again; bytes read on (or the slot streams the rest and is free: past
\* SMALL_MEM_CAP); 0 (the file's end) or a failure frees the slot.
SmallPop == /\ phase \in {"small", "finish"}
            /\ \E b \in Small :
               /\ kst[b] = "done" \/ b \in deferred
               /\ deferred' = deferred \ {b}
               /\ \/ res[b] \in {"eintr", "bytes"} /\ Push(b)
                  \/ res[b] # "eintr" /\ kst' = [kst EXCEPT ![b] = "none"] /\ own' = [own EXCEPT ![b] = "free"]
            /\ UNCHANGED <<res, phase, eof, err, larges, pushes, unwinds, drops>>

\* A cold large file: stream_fd_into_rooms, on the same ring.
StartLarge == /\ phase = "small" /\ larges < 1
              /\ phase' = "large" /\ eof' = FALSE /\ err' = FALSE /\ larges' = larges + 1
              /\ UNCHANGED <<kst, res, own, deferred, pushes, unwinds, drops>>

CommitReady == eof \/ \E r \in Room : own[r] = "ready"

\* A Room from the Pipeline, its read queued, while no error or end is seen.
Issue == /\ phase = "large" /\ ~eof /\ ~err /\ pushes < Budget
         /\ \E r \in Room : own[r] = "free" /\ kst[r] = "none" /\ Push(r)
         /\ pushes' = pushes + 1
         /\ UNCHANGED <<res, deferred, phase, eof, err, larges, unwinds, drops>>

LargeEnter == /\ phase = "large"
              /\ Unsubmitted # {} \/ (~CommitReady /\ LargeInFlight # {})
              /\ Enter(IF CommitReady \/ LargeInFlight = {} THEN 0 ELSE 1)
              /\ UNCHANGED <<own, deferred, eof, err, larges, unwinds, drops>>

\* The large loop's CQEs: a small slot's is set aside for step_ring; a
\* Room's EINTR reads again (no error yet), a failure is the first error
\* and drops its Room, 0 is the end, bytes make the Room ready to commit.
LargePop == /\ phase = "large"
            /\ \E b \in Buf : kst[b] = "done" /\
               IF b \in Small
               THEN /\ deferred' = deferred \cup {b} /\ kst' = [kst EXCEPT ![b] = "none"]
                    /\ UNCHANGED <<own, eof, err>>
               ELSE /\ UNCHANGED deferred
                    /\ CASE res[b] = "eintr" /\ ~err -> Push(b) /\ UNCHANGED <<eof, err>>
                         [] res[b] \in {"eintr", "eio"} -> /\ err' = TRUE /\ UNCHANGED eof
                                                         /\ kst' = [kst EXCEPT ![b] = "none"] /\ own' = [own EXCEPT ![b] = "free"]
                         [] res[b] = "zero" -> /\ eof' = TRUE /\ UNCHANGED err
                                               /\ kst' = [kst EXCEPT ![b] = "none"] /\ own' = [own EXCEPT ![b] = "free"]
                         [] OTHER -> /\ kst' = [kst EXCEPT ![b] = "none"] /\ own' = [own EXCEPT ![b] = "ready"]
                                     /\ UNCHANGED <<eof, err>>
            /\ UNCHANGED <<res, phase, larges, pushes, unwinds, drops>>

\* pipe.commit: the Room's bytes go to the Pipeline, the Room back to it.
Commit == /\ phase = "large"
          /\ \E r \in Room : own[r] = "ready" /\ own' = [own EXCEPT ![r] = "free"]
          /\ UNCHANGED <<kst, res, deferred, phase, eof, err, larges, pushes, unwinds, drops>>

\* The loop's way out, at the end or an error (or where the budget, the
\* file, ends): wait_out_large_reads.
LargeEnd == /\ phase = "large"
            /\ \/ err
               \/ (eof \/ (pushes = Budget /\ LargeInFlight = {})) /\ ~\E r \in Room : own[r] = "ready"
            /\ phase' = "waitout"
            /\ UNCHANGED <<kst, res, own, deferred, eof, err, larges, pushes, unwinds, drops>>

\* wait_out_large_reads: while a Room's read is in flight, enter and wait
\* for one, and pop: a Room's CQE lets its Room go, a small one is set aside.
WaitEnter == /\ phase = "waitout" /\ LargeInFlight # {}
             /\ Enter(1)
             /\ UNCHANGED <<own, deferred, eof, err, larges, unwinds, drops>>
WaitPop == /\ phase = "waitout"
           /\ \E b \in Buf : kst[b] = "done" /\ kst' = [kst EXCEPT ![b] = "none"] /\
              IF b \in Small THEN deferred' = deferred \cup {b} /\ UNCHANGED own
              ELSE own' = [own EXCEPT ![b] = "free"] /\ UNCHANGED deferred
           /\ UNCHANGED <<res, phase, eof, err, larges, pushes, unwinds, drops>>
\* With no Room's read in flight, the window is cleared and the loop returns.
WaitDone == /\ phase = "waitout" /\ LargeInFlight = {}
            /\ own' = [b \in Buf |-> IF b \in Room THEN "free" ELSE own[b]]
            /\ phase' = "small"
            /\ UNCHANGED <<kst, res, deferred, eof, err, larges, pushes, unwinds, drops>>

\* The files are all taken: ColdRingState::finish steps the ring until
\* no read is in flight and none set aside, then Uring::release (which
\* asserts none is in flight) keeps the ring for the thread.
GoFinish == /\ phase = "small" /\ phase' = "finish"
            /\ UNCHANGED <<kst, res, own, deferred, eof, err, larges, pushes, unwinds, drops>>
FinishDone == /\ phase = "finish" /\ InFlight = {} /\ deferred = {}
              /\ phase' = "done"
              /\ UNCHANGED <<kst, res, own, deferred, eof, err, larges, pushes, unwinds, drops>>

\* A panic, anywhere. Unwinding drops the large loop's locals in reverse
\* order of declaration (its AbortIfInFlight guard, declared after the
\* window, first), then the ColdRingState's fields in order of declaration
\* (its ring, then its slots).
Panic == /\ phase \in Running
         /\ IF unwinds
            THEN /\ phase' = "unwinding"
                 /\ drops' = (IF phase \in {"large", "waitout"} THEN <<"guard", "window">> ELSE <<>>) \o <<"ring", "slots">>
            ELSE phase' = "aborted" /\ UNCHANGED drops
         /\ UNCHANGED <<kst, res, own, deferred, eof, err, larges, pushes, unwinds>>

\* AbortIfInFlight and Drop for Uring stop the process if a read is in
\* flight; the window and the slots free their buffers.
Drop == /\ phase = "unwinding" /\ drops # <<>>
        /\ CASE Head(drops) = "guard" ->
                  IF LargeInFlight # {} THEN phase' = "aborted" /\ UNCHANGED <<own, drops>>
                  ELSE drops' = Tail(drops) /\ UNCHANGED <<own, phase>>
             [] Head(drops) = "window" ->
                  /\ own' = [b \in Buf |-> IF b \in Room THEN "free" ELSE own[b]]
                  /\ drops' = Tail(drops) /\ UNCHANGED phase
             [] Head(drops) = "ring" ->
                  IF InFlight # {} THEN phase' = "aborted" /\ UNCHANGED <<own, drops>>
                  ELSE drops' = Tail(drops) /\ UNCHANGED <<own, phase>>
             [] Head(drops) = "slots" ->
                  /\ own' = [b \in Buf |-> IF b \in Small THEN "free" ELSE own[b]]
                  /\ drops' = Tail(drops) /\ UNCHANGED phase
        /\ UNCHANGED <<kst, res, deferred, eof, err, larges, pushes, unwinds>>
Unwound == /\ phase = "unwinding" /\ drops = <<>> /\ phase' = "unwound"
           /\ UNCHANGED <<kst, res, own, deferred, eof, err, larges, pushes, unwinds, drops>>

Steps == QueueFile \/ StepEnter \/ SmallPop \/ StartLarge \/ Issue \/ LargeEnter \/ LargePop
         \/ Commit \/ LargeEnd \/ WaitEnter \/ WaitPop \/ WaitDone \/ GoFinish \/ FinishDone
         \/ Drop \/ Unwound

Next == Steps \/ Panic

Spec == Init /\ [][Next]_vars /\ WF_vars(Steps)

\* The kernel never holds a buffer the process has let go: while the
\* process runs, a read queued or taken by the kernel has its buffer held.
Safe == phase = "aborted" \/ \A b \in Buf : kst[b] \in {"queued", "sub"} => own[b] = "held"

\* The ring is kept (release) with no read in flight.
Released == phase = "done" => InFlight = {}

\* When the thread is done, every slot and Room is free: each file read on
\* this ring had its CQE handled, and its result went to the sink.
Delivered == phase = "done" => \A b \in Buf : own[b] = "free"

\* Every thread ends: its reads all done, or the process stopped.
Ends == <>(phase \in {"done", "aborted", "unwound"})
====
