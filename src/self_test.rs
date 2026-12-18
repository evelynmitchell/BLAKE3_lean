//! Minimal "outside-the-box" startup self-test (#375): before a process first
//! hashes, one tiny Ferguson-chained pass of six cases (~5.5 KiB total input,
//! shared identically across x86-64 and AArch64) verifies every active
//! hardware ISA execution unit and the Rust glue around it against reference
//! values from official BLAKE3 1.8.7 (checked by `self_test_matches_official_blake3`).
//!
//! What this guards against (failures outside what Z3 machine-code proofs, CI,
//! and Causal Testing already establish):
//! - a hardware execution-unit fault, microcode erratum, or broken CPU feature
//!   detection (scalar ALU, active vector unit [NEON+SHA-3 / SSE4.1 / AVX2 /
//!   AVX-512], and on SME2 hosts the streaming matrix unit where `rdsvl`
//!   reports 64 bytes, i.e. 16 `u32` lanes);
//! - an OS / hypervisor / VM / emulator vector or ZA state-save bug (which
//!   this pass may observe, though it does not force a context switch);
//! - a wrong compilation target causing silent misexecution (`LZCNT`/`BMI1` ->
//!   `BSR`/`BSF` on pre-Haswell x86, caught by `compiled_features_present()`);
//! - a Rust/LLVM miscompilation, Rust↔`global_asm!` ABI mismatch, corrupted
//!   `.rodata` IV/constants, or link-time tampering that does not also disable
//!   this check.
//!
//! Individual unrolled static `global_asm!` lane-count variants (`k2..k10`,
//! `q2..q9`, `p2..p9`, `packed`, `counter`, `chain`, `output`, `partial`,
//! `avx512_32`) are formally proved by Z3 and verified by unit tests rather
//! than faulted into `.text` on every process start (#375).
//!
//! As Niels Ferguson suggested, the six cases chain: each writes the first 32
//! bytes of its output over the start of the next case's input (and keys the
//! keyed case), so any fault in those 32 bytes changes every subsequent value,
//! while faults in later bytes of a multi-output case are caught directly by
//! that case's fold; unusual alignments and lengths catch alignment/padding
//! faults.
//!
//! `initialize()` runs it once per process through `std::sync::Once` and
//! allocates nothing: its case buffers (~6 KiB total, excluding the `Hasher`
//! and kernel call frames; tested inside a 128 KiB thread stack) live on the
//! calling thread's stack while it runs.

use crate::platform::Platform;

/// One case: an input shape and the entry point that hashes it. Every
/// case reads its input from the start of the shared buffer, `offset`
/// bytes in where it has one.
#[derive(Clone, Copy)]
pub(crate) enum Case {
    /// hash() of `len` bytes starting `offset` bytes into the input.
    Hash { offset: usize, len: usize },
    /// hash_many() of `count` messages of `len` bytes, in slots of whole
    /// blocks, zero between messages, the batch's base `offset` bytes past
    /// an allocation's start.
    Many { offset: usize, len: usize, count: usize },
    /// keyed_hash() of `len` bytes, keyed by the previous case's output.
    Keyed { len: usize },
    /// derive_key() over `len` bytes.
    Derive { len: usize },
    /// `out` bytes of extended output from hashing `len` bytes, read
    /// from output position `skip`.
    Xof { len: usize, skip: u64, out: usize },
}

use Case::*;

const KIB: usize = 1024;

/// Unified six-case startup table shared across x86-64 and AArch64 (#375):
/// exercises scalar ALU, `.rodata` IV, active SIMD vector unit (NEON+SHA-3 /
/// SSE4.1 / AVX2 / AVX-512), SME2 streaming matrix unit where `rdsvl` reports
/// 64 bytes / 16 `u32` lanes (on SME2 hosts via the 17×64 B batch), tree
/// parent folding, batch dispatch + tail, `Keyed`/`DeriveKey` domain
/// separation, and `Hasher` + XOF seek/fill.
pub(crate) const CASES: &[(Case, &str)] = &[
    (Hash { offset: 1, len: 65 }, "a block and a byte, unaligned: scalar path and IV"),
    (Hash { offset: 3, len: 4 * KIB + 65 }, "four chunks and a block, unaligned: active vector unit and tree fold"),
    (Many { offset: 1, len: 64, count: 17 }, "seventeen 64-byte messages, unaligned: batch dispatch, vector/SME2 unit and tail"),
    (Keyed { len: 100 }, "keyed hashing: domain flags and key loading"),
    (Derive { len: 64 }, "key derivation: context hashing and material flags"),
    (Xof { len: 100, skip: 37, out: 300 }, "extended output from an unaligned position"),
];

/// The largest input any case reads, offset included.
pub(crate) const INPUT_LEN: usize = 4 * KIB + 128;

/// The most output any case writes (`17 × 32 B` for `Many`, `300 B` for `Xof`).
pub(crate) const OUTPUT_LEN: usize = 17 * crate::OUT_LEN;

/// The largest batch a Many case lays out, offset included (`17 × 64 + 1`).
const BATCH_LEN: usize = 17 * 64 + 1;

/// The most messages a Many case holds.
const BATCH_COUNT: usize = 17;

/// Fill `input` with the starting bytes: little-endian words i * 0x9E3779B97F4A7C15.
#[cold]
pub(crate) fn fill(input: &mut [u8]) {
    for (i, word) in input.chunks_mut(8).enumerate() {
        let bytes = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).to_le_bytes();
        word.copy_from_slice(&bytes[..word.len()]);
    }
}

/// The context derive_key uses.
pub(crate) const CONTEXT: &str = "blake3-servil self-test";

/// A case's outputs as one 64-bit word: FNV-1a over their bytes. It needs
/// no hash of its own; a wrong output changes it but for a 2^-64 chance.
#[cold]
pub(crate) fn fold(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3))
}

/// Run the cases in order, chained: before each, the first 32 bytes of the
/// previous case's output (zeros before the first) overwrite the start of
/// its input (of every message, in a batch), as much as it reads, and are
/// the key a keyed case takes; so every output depends on every earlier
/// one. `outputs` hashes one case into its buffer and returns how many
/// bytes it wrote; `check` sees each case's fold as it comes.
#[cold]
#[inline(never)]
pub(crate) fn chain(mut outputs: impl FnMut(Case, &[u8], &[u8; 32], &mut [u8]) -> usize, mut check: impl FnMut(usize, u64)) {
    let mut input = [0u8; INPUT_LEN];
    fill(&mut input);
    let mut out = [0u8; OUTPUT_LEN];
    let mut previous = [0u8; 32];
    for (index, &(case, _)) in CASES.iter().enumerate() {
        let (start, len, count) = match case {
            Hash { offset, len } => (offset, len, 1),
            Many { len, count, .. } => (0, len, count),
            Keyed { len } | Derive { len } | Xof { len, .. } => (0, len, 1),
        };
        let n = len.min(32);
        for message in 0..count {
            input[start + message * len..][..n].copy_from_slice(&previous[..n]);
        }
        let written = outputs(case, &input, &previous, &mut out);
        let output = &out[..written];
        check(index, fold(output));
        previous.copy_from_slice(&output[..32]);
    }
}

/// Each case's fold, from official BLAKE3 1.8.7 (the unit test
/// `self_test_matches_official_blake3` checks them, and prints this table
/// when it differs).
const EXPECTED: [u64; 6] = [0x64e806087be9bc85, 0xf457a07b621c80bd, 0xfbcd1940ee3fef65, 0x87d8b40e9f0d1f2a, 0xbfb199958d9d891c, 0x4046600f843ad985];

/// A case's outputs from this build, into `out`, through the entry points'
/// bodies from `platform`; returns `(written_len, sme2_verified)` where
/// `sme2_verified` is `true` only when a full 16-lane SME2 kernel actually
/// executed and was accepted by the live SVL/TPIDR2 guard.
#[cold]
pub(crate) fn outputs(platform: Platform, case: Case, input: &[u8], previous: &[u8; 32], out: &mut [u8]) -> (usize, bool) {
    let words = |key: &[u8; 32]| crate::platform::words_from_le_bytes_32(key);
    let mut digest = |hash: crate::Hash| {
        out[..32].copy_from_slice(hash.as_bytes());
        (32, false)
    };
    match case {
        Hash { offset, len } => digest(crate::hash_serial_from(platform, &input[offset..][..len], crate::IV, 0, false)),
        Many { offset, len, count } => many(platform, &input[..len * count], offset, len, &mut out[..count * crate::OUT_LEN]),
        Keyed { len } => digest(crate::hash_serial_from(platform, &input[..len], &words(previous), crate::KEYED_HASH, false)),
        Derive { len } => {
            let context = crate::hash_serial_from(platform, CONTEXT.as_bytes(), crate::IV, crate::DERIVE_KEY_CONTEXT, false);
            digest(crate::hash_serial_from(platform, &input[..len], &words(context.as_bytes()), crate::DERIVE_KEY_MATERIAL, false))
        }
        Xof { len, skip, out: n } => (xof(platform, &input[..len], skip, &mut out[..n]), false),
    }
}

/// Extended output of `input` from position `skip`, into `out`.
///
/// On 64-bit targets this exercises `Hasher` (staging + `CvStack`) as well as
/// `OutputReader`. On Arm Cortex-M (`target_arch = "arm"`), the single-chunk
/// self-test case runs through `ChunkState` directly so `initialize()` avoids
/// allocating `Hasher`/`CvStack` on the stack and lets `--gc-sections` drop
/// `Hasher` in one-shot / `TreeHasher` binaries.
#[cold]
#[inline(never)]
fn xof(platform: Platform, input: &[u8], skip: u64, out: &mut [u8]) -> usize {
    #[cfg(target_arch = "arm")]
    let mut reader = {
        assert!(input.len() <= crate::CHUNK_LEN, "self-test XOF case fits in one chunk");
        let mut chunk = crate::ChunkState::new(crate::IV, 0, 0, platform);
        chunk.update(input);
        crate::OutputReader::new(chunk.output())
    };
    #[cfg(not(target_arch = "arm"))]
    let mut reader = {
        let mut hasher = crate::incremental::Hasher::from_core(crate::incremental::HasherCore::new_from(crate::Domain::plain(), platform));
        hasher.update(input);
        hasher.finalize_xof()
    };
    reader.set_position(skip);
    reader.fill(out);
    out.len()
}

/// hash_many() of `messages`, `len` bytes each, laid out in slots `offset`
/// bytes into a buffer of its own; the digests in `out`. Returns
/// `(out.len(), sme2_verified)`.
#[cold]
#[inline(never)]
fn many(platform: Platform, messages: &[u8], offset: usize, len: usize, out: &mut [u8]) -> (usize, bool) {
    let slot = crate::many::slot_len(len);
    let count = out.len() / crate::OUT_LEN;
    let mut buffer = [0u8; BATCH_LEN];
    let batch = &mut buffer[offset..][..slot * count];
    for (message, bytes) in batch.chunks_mut(slot).zip(messages.chunks(len.max(1))) {
        message[..len].copy_from_slice(&bytes[..len]);
    }
    let mut digests = [[0u8; crate::OUT_LEN]; BATCH_COUNT];
    #[cfg(target_arch = "aarch64")]
    let sme2_verified = if matches!(platform, Platform::SME2) && len == crate::BLOCK_LEN && count >= 2 {
        let turn = crate::platform::Sme2Turn::take(platform, true);
        crate::many::hash_run(batch, crate::IV, 0, &mut digests[..count], turn.platform())
    } else {
        crate::hash_many_serial_from(platform, batch, len, slot, crate::IV, 0, &mut digests[..count]);
        false
    };
    #[cfg(not(target_arch = "aarch64"))]
    let sme2_verified = {
        crate::hash_many_serial_from(platform, batch, len, slot, crate::IV, 0, &mut digests[..count]);
        false
    };
    for (to, digest) in out.chunks_mut(crate::OUT_LEN).zip(&digests) {
        to.copy_from_slice(digest);
    }
    (out.len(), sme2_verified)
}

/// Run every startup self-test case and stop on the first that differs
/// from the reference, returning `(verified_platform, checked)` without
/// publishing. Separating verification from `platform.record()` guarantees
/// verification completes before publication, and on AArch64 ensures
/// `Platform::SME2` is published only if the SME2 matrix unit actually ran
/// and matched (falling back to verified `Platform::NEON` if SME2 declined).
#[cold]
fn run_checks() -> (Platform, usize) {
    // A kernel's panic, as a test plants it: the guard in ensure_slow
    // stops the process for it.
    #[cfg(test)]
    if PLANTED_FAILURE.load(core::sync::atomic::Ordering::Relaxed) {
        panic!("a kernel's panic, planted by a test");
    }
    compiled_features_present();
    let platform = Platform::detect_unchecked();
    let mut checked = 0;
    #[cfg(target_arch = "aarch64")]
    let mut sme2_verified = false;
    #[cfg(test)]
    let mut index = 0;
    chain(
        |case, input, previous, out| {
            let (written, ran_sme2) = outputs(platform, case, input, previous, out);
            #[cfg(target_arch = "aarch64")]
            {
                sme2_verified |= ran_sme2;
            }
            #[cfg(not(target_arch = "aarch64"))]
            let _ = ran_sme2;
            // A wrong digest a test plants in one case, as a CPU or build
            // that computes one would give.
            #[cfg(test)]
            {
                if index == PLANTED_WRONG_CASE.load(core::sync::atomic::Ordering::Relaxed) {
                    out[written - 1] ^= 1;
                }
                index += 1;
            }
            written
        },
        |index, folded| {
            checked += 1;
            if folded != EXPECTED[index] {
                stop(format_args!(
                    "blake3-servil startup self-test failed: case {index}, {} (platform {}): this build or this CPU \
                     computes wrong BLAKE3 digests on that path",
                    CASES[index].1,
                    platform.name(),
                ));
            }
        },
    );
    #[cfg(target_arch = "aarch64")]
    let platform = if matches!(platform, Platform::SME2) && !sme2_verified { Platform::NEON } else { platform };
    #[cfg(test)]
    if HOLD_RUN.load(core::sync::atomic::Ordering::Relaxed) {
        IN_RUN.store(true, core::sync::atomic::Ordering::Release);
        while HOLD_RUN.load(core::sync::atomic::Ordering::Acquire) {
            std::thread::yield_now();
        }
    }
    (platform, checked)
}

/// Run every startup self-test case and publish the verified platform once.
fn run() -> usize {
    let (platform, checked) = run_checks();
    platform.record();
    checked
}

/// Stop when this binary was compiled to assume an instruction that this
/// CPU runs as another one instead of trapping: x86's LZCNT and TZCNT
/// (BMI1) run as BSR and BSF on CPUs without them (Intel before Haswell),
/// silently giving other values (QEMU's Ivy Bridge: leading_zeros(1 << 20)
/// is 20, not 43). Every other instruction the compiler could assume traps
/// on a CPU without it (SIGILL), which already stops the program. The
/// check reads the CPU (CPUID) only in a build that assumes them.
fn compiled_features_present() {
    #[cfg(target_arch = "x86_64")]
    {
        use core::arch::x86_64::__cpuid_count;
        let cpuid = |leaf, sub| __cpuid_count(leaf, sub);
        let lacks = |feature: &str| -> ! {
            stop(format_args!(
                "blake3-servil: this binary was compiled for CPUs with {feature}, which this CPU lacks, and here it would compute wrong digests; build it for this CPU"
            ))
        };
        if cfg!(target_feature = "lzcnt")
            && (!crate::platform::cpuid_has_leaf(cpuid(0x8000_0000, 0).eax, 0x8000_0001) || cpuid(0x8000_0001, 0).ecx & (1 << 5) == 0)
        {
            lacks("LZCNT");
        }
        if cfg!(target_feature = "bmi1") && (!crate::platform::cpuid_has_leaf(cpuid(0, 0).eax, 7) || cpuid(7, 0).ebx & (1 << 3) == 0) {
            lacks("BMI1 (TZCNT)");
        }
    }
}

/// Stop the process: this build or this CPU computes wrong digests, and
/// nothing may hash on. No caller can catch it; a panic can be caught
/// (catch_unwind, a thread's join, an FFI boundary), and the program
/// would go on hashing wrong digests (Zooko, October 24). Writes a
/// best-effort reason to fd 2 (guarded by `poll` and `alarm(1)` under
/// default `SIGALRM` handling), then calls `std::process::abort` (SIGABRT).
/// The stop for a CPU this crate does not support: the same as a failed
/// self-test's, uncatchable, the reason first.
#[cfg(target_arch = "x86_64")]
#[cold]
pub(crate) fn unsupported(why: core::fmt::Arguments) -> ! {
    stop(why)
}

/// Best-effort diagnostic directly to fd 2, then `std::process::abort()` (`SIGABRT`).
///
/// Bypasses Rust's stderr mutex, allocates nothing, starts no threads, and
/// mutates no shared descriptor flags:
/// - Arming `alarm(1)` before `poll` and `write` — and disarming it via
///   `alarm(0)` right before `abort()` — provides a best-effort process-wide
///   watchdog against a stalled `FUSE_POLL`, a blocking stderr pipe filled by
///   another writer after `poll`, or stalled storage (NFS/FUSE) when `SIGALRM`
///   is default and unblocked, without leaving a pending 1 s timer to cut off
///   a host's `SIGABRT` handler after `write` returns (if the host ignores,
///   catches, masks, or reschedules `SIGALRM`, `abort` can still wait on fd 2;
///   if `SIGALRM` fires during `poll`/`write`, termination is via `SIGALRM`).
/// - `poll(&mut pfd, 1, 0)` with exact `(ready, pfd.revents) == (1, POLLOUT)`
///   skips already-full pipes (avoiding deadlock with a caller waiting on
///   this thread) and already-closed pipes. It reduces rather than
///   unconditionally ruling out `SIGPIPE`: if the last pipe reader closes
///   between `poll` and `write`, or fd 2 is a stream socket whose peer shut
///   down only its read half, default unblocked `SIGPIPE` can still terminate
///   the process during `write`.
/// - Writing directly to fd 2 preserves regular-file offsets and `O_APPEND`
///   without reopening `/proc/self/fd/2`, and works in chroots, sandboxes,
///   after privilege drops, and at `EMFILE`.
#[cfg(any(target_os = "linux", target_os = "macos"))]
#[cold]
pub(crate) fn fail_stop_bytes(bytes: &[u8]) -> ! {
    #[repr(C)]
    struct PollFd {
        fd: i32,
        events: i16,
        revents: i16,
    }
    const POLLOUT: i16 = 0x0004;
    #[cfg(target_os = "macos")]
    type Nfds = core::ffi::c_uint;
    #[cfg(not(target_os = "macos"))]
    type Nfds = core::ffi::c_ulong;
    #[cfg_attr(all(target_os = "linux", target_env = "musl", target_feature = "crt-static"), link(name = "c", kind = "static", modifiers = "-bundle"))]
    #[cfg_attr(not(all(target_os = "linux", target_env = "musl", target_feature = "crt-static")), link(name = "c"))]
    unsafe extern "C" {
        fn alarm(seconds: u32) -> u32;
        fn poll(fds: *mut PollFd, nfds: Nfds, timeout: i32) -> i32;
        fn write(fd: i32, buf: *const core::ffi::c_void, count: usize) -> isize;
        fn abort() -> !;
    }
    let mut pfd = PollFd { fd: 2, events: POLLOUT, revents: 0 };
    // Sound: valid PollFd pointer and readable byte slice `bytes`; `abort` terminates the process.
    unsafe {
        let _ = alarm(1);
        let ready = poll(&mut pfd, 1, 0);
        if (ready, pfd.revents) == (1, POLLOUT) {
            let _ = write(2, bytes.as_ptr().cast(), bytes.len());
        }
        let _ = alarm(0);
        abort()
    }
}

#[cfg(any(target_os = "windows", target_os = "none"))]
#[cold]
fn arch_fail_stop() -> ! {
    #[cfg(target_arch = "x86_64")]
    // Sound: fail-stop loops over an architectural trap instruction so even an
    // exception handler that advances PC retraps and can never fall through.
    unsafe {
        core::arch::asm!("2:", "ud2", "jmp 2b", options(noreturn, nomem, nostack));
    }
    #[cfg(target_arch = "aarch64")]
    // Sound: fail-stop loops over an architectural trap instruction so even an
    // exception handler that advances PC retraps and can never fall through.
    unsafe {
        core::arch::asm!("2:", "brk #1", "b 2b", options(noreturn, nomem, nostack));
    }
    #[cfg(target_arch = "riscv64")]
    // Sound: fail-stop loops over an uncompressed 4-byte `ebreak`
    // (`.option norvc` prevents compressing `ebreak` + `j` into 4 total bytes)
    // so an exception handler advancing `mepc` by 2 or 4 retraps and never falls through.
    unsafe {
        core::arch::asm!(".option push", ".option norvc", "2:", "ebreak", "j 2b", ".option pop", options(noreturn, nomem, nostack));
    }
    #[cfg(target_arch = "arm")]
    // Sound: fail-stop loops over an architectural undefined-instruction trap
    // (`udf #0`) so even a fault handler advancing PC retraps and never falls through.
    unsafe {
        core::arch::asm!("2:", "udf #0", "b 2b", options(noreturn, nomem, nostack));
    }
}

#[cfg(target_os = "windows")]
#[cold]
pub(crate) fn fail_stop_bytes(bytes: &[u8]) -> ! {
    use core::ffi::c_void;
    const STD_ERROR_HANDLE: u32 = (-12i32) as u32;
    const INVALID_HANDLE_VALUE: *mut c_void = (-1isize) as *mut c_void;
    // STATUS_STACK_BUFFER_OVERRUN: hard process termination with the Windows
    // fail-fast-style exit code (uncatchable by Rust unwind/SEH handlers).
    const EXIT_FAIL_FAST: u32 = 0xC000_0409;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetStdHandle(n_std_handle: u32) -> *mut c_void;
        fn WriteFile(h_file: *mut c_void, lp_buffer: *const c_void, n_bytes: u32, lp_written: *mut u32, lp_overlapped: *mut c_void) -> i32;
        fn CreateThread(
            lp_thread_attributes: *mut c_void,
            dw_stack_size: usize,
            lp_start_address: unsafe extern "system" fn(*mut c_void) -> u32,
            lp_parameter: *mut c_void,
            dw_creation_flags: u32,
            lp_thread_id: *mut u32,
        ) -> *mut c_void;
        fn Sleep(dw_milliseconds: u32);
        fn GetCurrentProcess() -> *mut c_void;
        fn TerminateProcess(h_process: *mut c_void, u_exit_code: u32) -> i32;
    }
    /// Bounded 1-second fail-stop watchdog (Windows equivalent of Unix `alarm(1)`):
    /// ensures a stalled or full `STD_ERROR_HANDLE` pipe can never block termination.
    unsafe extern "system" fn fail_stop_watchdog(_: *mut c_void) -> u32 {
        // Sound: sleeps 1 second then unconditionally terminates the current process.
        unsafe {
            Sleep(1000);
            let _ = TerminateProcess(GetCurrentProcess(), EXIT_FAIL_FAST);
        }
        0
    }
    let len = u32::try_from(bytes.len()).unwrap_or(u32::MAX);
    let mut written: u32 = 0;
    // Sound: `bytes` is a valid readable slice of at least `len` bytes, `written`
    // is live writable stack storage, `fail_stop_watchdog` bounds any blocking
    // `WriteFile` to 1 second (skipping `WriteFile` if watchdog creation fails),
    // and `TerminateProcess` terminates this process.
    unsafe {
        let h = GetStdHandle(STD_ERROR_HANDLE);
        if !h.is_null() && h != INVALID_HANDLE_VALUE {
            let wd = CreateThread(core::ptr::null_mut(), 0, fail_stop_watchdog, core::ptr::null_mut(), 0, core::ptr::null_mut());
            if !wd.is_null() {
                let _ = WriteFile(h, bytes.as_ptr().cast(), len, &raw mut written, core::ptr::null_mut());
            }
        }
        let _ = TerminateProcess(GetCurrentProcess(), EXIT_FAIL_FAST);
    }
    arch_fail_stop()
}

#[cfg(target_os = "none")]
#[cold]
pub(crate) fn fail_stop_bytes(_bytes: &[u8]) -> ! {
    arch_fail_stop()
}

#[cold]
fn stop(why: core::fmt::Arguments) -> ! {
    use core::fmt::Write as _;

    struct StackBuf {
        bytes: [u8; 320],
        len: usize,
    }
    impl core::fmt::Write for StackBuf {
        fn write_str(&mut self, s: &str) -> core::fmt::Result {
            for &b in s.as_bytes() {
                if let Some(slot) = self.bytes.get_mut(self.len) {
                    *slot = b;
                    self.len += 1;
                }
            }
            Ok(())
        }
    }
    let mut buf = StackBuf { bytes: [0; 320], len: 0 };
    let _ = buf.write_fmt(why);
    let _ = buf.write_str("\n");
    fail_stop_bytes(&buf.bytes[..buf.len])
}

#[cfg(unix)]
type InitAtomic = core::sync::atomic::AtomicU64;
#[cfg(unix)]
type InitVal = u64;
#[cfg(not(unix))]
type InitAtomic = core::sync::atomic::AtomicU8;
#[cfg(not(unix))]
type InitVal = u8;

/// Process-wide initialization state for `ensure_slow()`:
/// `0` = uninitialized, `2` = initialized, `(1u64 << 32) | pid` (on Unix) or `1`
/// (on non-Unix) = currently running in that process. Packing the owning Unix
/// PID atomically into the running tag prevents a post-`fork()` child from
/// deadlocking forever if `fork()` happened while another thread held the
/// barrier; non-Unix targets (including 32-bit Cortex-M) stay on `AtomicU8`.
static INIT_STATE: InitAtomic = InitAtomic::new(0);

/// Test-only rendezvous hooks so a subprocess test can hold the real winner
/// inside `run()` while real contending callers park in `INIT.call_once`.
#[cfg(test)]
static HOLD_RUN: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);
#[cfg(test)]
static IN_RUN: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

/// A failure a test plants in the self-test's run (test builds only), as
/// a CPU or build that computes wrong digests would fail it.
#[cfg(test)]
static PLANTED_FAILURE: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

/// The case whose last output byte a test flips (test builds only); none
/// by default.
#[cfg(test)]
static PLANTED_WRONG_CASE: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(usize::MAX);

/// Run the self-test unless it has passed: once per process, the first
/// caller running it and any other waiting. `platform::is_initialized()`
/// loads `DETECTED` with `Acquire`, pairing with `Platform::record`'s
/// `Release` store at the end of `run()`.
#[inline]
pub(crate) fn ensure() {
    if !crate::platform::is_initialized() {
        ensure_slow();
    }
}

/// Drop guard that turns any panic during `run()` into an uncatchable stop.
struct Failed;
impl Drop for Failed {
    fn drop(&mut self) {
        stop(format_args!("blake3-servil startup self-test failed: a kernel panicked on this build or this CPU"));
    }
}

#[cold]
#[inline(never)]
fn ensure_slow() {
    use core::sync::atomic::Ordering::{Acquire, Release};

    #[cfg(unix)]
    #[cfg_attr(all(target_os = "linux", target_env = "musl", target_feature = "crt-static"), link(name = "c", kind = "static", modifiers = "-bundle"))]
    #[cfg_attr(not(all(target_os = "linux", target_env = "musl", target_feature = "crt-static")), link(name = "c"))]
    unsafe extern "C" {
        fn getpid() -> core::ffi::c_int;
        fn usleep(usec: u32) -> core::ffi::c_int;
    }
    #[cfg(target_os = "windows")]
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn Sleep(dw_milliseconds: u32);
    }

    #[cfg(unix)]
    // Sound: POSIX `getpid()` takes no arguments and cannot fail.
    let running_tag: InitVal = (1u64 << 32) | u64::from(unsafe { getpid() }.cast_unsigned());
    #[cfg(not(unix))]
    let running_tag: InitVal = 1;

    // Pure `no_std` once-barrier: allocates nothing, runs `run()` once per
    // process (publishing the verified platform before storing state `2`), and
    // holds any concurrent callers until verification completes. On Unix, if a
    // `fork()` child observes a running tag owned by a different (parent) PID,
    // it reclaims the barrier atomically so the child never deadlocks waiting
    // on a parent thread that does not exist after `fork()`. On hosted OSes,
    // contending waiters block briefly in the kernel (`usleep` on Unix,
    // `Sleep(1)` on Windows — not `Sleep(0)`, which only yields to
    // equal-or-higher-priority threads) so a higher-priority waiter cannot
    // starve the initializer on a single CPU. On bare metal (`target_os = "none"`),
    // callers must invoke `initialize()` before enabling preemptive scheduling
    // of other hashing tasks.
    let mut expected: InitVal = 0;
    loop {
        match INIT_STATE.compare_exchange(expected, running_tag, Acquire, Acquire) {
            Ok(_) => {
                let failed = Failed;
                run();
                core::mem::forget(failed);
                INIT_STATE.store(2, Release);
                return;
            }
            Err(2) => return,
            Err(cur) if cur == running_tag => {
                expected = 0;
                #[cfg(unix)]
                // Sound: POSIX `usleep(50)` takes a plain `u32` microsecond count
                // and has no pointer or lifetime preconditions.
                unsafe {
                    let _ = usleep(50);
                }
                #[cfg(target_os = "windows")]
                // Sound: Win32 `Sleep(1)` blocks for at least 1 ms so lower-priority
                // threads can run, with no pointer or lifetime preconditions.
                unsafe {
                    Sleep(1);
                }
                #[cfg(not(any(unix, target_os = "windows")))]
                core::hint::spin_loop();
            }
            Err(cur) => {
                // Either `cur == 0` (reset) or a stale parent-PID running tag
                // inherited across `fork()`: attempt to claim `cur -> running_tag`.
                expected = cur;
            }
        }
    }
}

#[cfg(test)]
mod test {
    use super::*;

    /// True when running under CI's emulated ISA runner (`BLAKE3_EMULATED=1`,
    /// or Cargo's target runner executable for this target architecture is
    /// Intel SDE or QEMU), where child startup and self-test execution are
    /// slower than on native hardware. Defined as a test-only macro so every
    /// call expands inside its `#[test]` body without adding non-test code.
    macro_rules! under_emulator {
        () => {{
            std::env::var_os("BLAKE3_EMULATED").is_some_and(|v| !v.is_empty() && v != "0") || {
                let var = if cfg!(target_arch = "x86_64") {
                    Some("CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER")
                } else if cfg!(target_arch = "aarch64") {
                    Some("CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUNNER")
                } else {
                    None
                };
                var.and_then(std::env::var_os).is_some_and(|v| {
                    let s = v.to_string_lossy();
                    let exe = s.split_whitespace().next().unwrap_or("");
                    let name = std::path::Path::new(exe).file_name().and_then(|n| n.to_str()).unwrap_or("");
                    matches!(name, "sde" | "sde64") || name.starts_with("qemu-")
                })
            }
        }};
    }
    #[cfg(unix)]
    pub(super) use under_emulator;

    /// The startup run checks only the minimal six-case table and exercises
    /// each active hardware execution unit on this machine (#375).
    #[test]
    fn test_self_test_run_checks_every_case() {
        crate::RAN.with(|r| r.set(0));
        crate::RAN_ENTRIES.with(|r| r.borrow_mut().clear());
        crate::RAN_KERNEL_WIDTHS.with(|v| v.borrow_mut().clear());
        let checked = run();
        assert_eq!(CASES.len(), 6, "startup self-test must stay at the minimal 6-case table (#375)");
        assert_eq!(checked, 6, "startup self-test must run only the 6 minimal cases, not per-kernel passes (#375)");
        assert!(
            CASES.iter().any(|(c, _)| matches!(c, Many { count, .. } if *count >= 17)),
            "startup self-test must include a >=17-message batch to cross 16-lane AVX-512/SME2 thresholds"
        );
        #[cfg(target_arch = "aarch64")]
        {
            assert_eq!(crate::RAN.with(|r| r.get()) & crate::Ran::TurnTaken as u32, 0, "unexpected SME2 turn contention in isolated self-test");
            let ran = crate::RAN_ENTRIES.with(|r| r.borrow().clone());
            // Exclude scalar integer entries (`c1`, `c1u`, `x1`) so only a real NEON
            // vector kernel satisfies the vector-unit check (#375).
            let neon_vec_entries: std::vec::Vec<usize> =
                crate::neon_hybrid::entries().into_iter().filter(|(n, _)| !matches!(n.as_str(), "c1" | "c1u" | "x1")).map(|(_, p)| p as usize).collect();
            assert!(ran.iter().any(|p| neon_vec_entries.contains(p)), "startup self-test must exercise a NEON vector kernel");
            if crate::platform::sme2_detected() {
                let sme2_entries: std::vec::Vec<usize> = crate::sme2::entries().into_iter().map(|(_, p)| p as usize).collect();
                assert!(ran.iter().any(|p| sme2_entries.contains(p)), "startup self-test must exercise SME2 on SME2 hosts");
            }
        }
        #[cfg(target_arch = "x86_64")]
        {
            let widths = crate::RAN_KERNEL_WIDTHS.with(|v| v.borrow().clone());
            match Platform::detect_unchecked() {
                Platform::AVX512 => {
                    let legacy = crate::avx512::ffi::blake3_servil_hash_many_avx512 as *const () as usize;
                    let wide: std::vec::Vec<usize> = crate::avx512_32::entries().into_iter().map(|(_, p)| p as usize).collect();
                    let packed: std::vec::Vec<usize> = crate::ffi_packed::entries_avx512().into_iter().map(|(_, p)| p as usize).collect();
                    assert!(
                        widths.iter().any(|&(entry, count)| (entry == legacy || wide.contains(&entry) || packed.contains(&entry)) && count >= 16),
                        "startup self-test must reach the 16-lane AVX-512 FFI entry directly, saw {widths:?}"
                    );
                }
                Platform::AVX2 => {
                    let avx2 = crate::avx2::ffi::blake3_servil_hash_many_avx2 as *const () as usize;
                    assert!(
                        widths.iter().any(|&(entry, count)| entry == avx2 && count >= 8),
                        "startup self-test must reach the 8-lane AVX2 FFI entry directly, saw {widths:?}"
                    );
                }
                Platform::SSE41 => {
                    let sse41 = crate::sse41::ffi::blake3_servil_hash_many_sse41 as *const () as usize;
                    assert!(
                        widths.iter().any(|&(entry, count)| entry == sse41 && count >= 4),
                        "startup self-test must reach the 4-lane SSE4.1 FFI entry directly, saw {widths:?}"
                    );
                }
            }
        }
    }

    /// Contending threads calling `initialize()` while the winner has finished
    /// kernel checks and is held just before `platform.record()` park in
    /// `std::sync::Once` until publication completes, then all wake and observe
    /// `is_initialized() == true`. Also proves `platform.record()` cannot move
    /// ahead of kernel verification and that nonzero high family/width bits in
    /// `DETECTED` never masquerade as initialized when the low byte is zero.
    #[test]
    fn test_a_waiting_thread_takes_the_verdict() {
        use core::sync::atomic::Ordering::{Acquire, Release};
        assert!(!crate::platform::is_initialized_word(0x0000));
        assert!(!crate::platform::is_initialized_word(0xff00));
        assert!(crate::platform::is_initialized_word(0x0001));
        assert!(crate::platform::is_initialized_word(0xff01));
        const CHILD: &str = "BLAKE3_SERVIL_TEST_WAITERS";
        if std::env::var_os(CHILD).is_some() {
            // Seed a nonzero high-byte bit (matching e.g. an Arm family-cache
            // write occurring before `platform.record()`) so the real
            // `is_initialized()` fast path is tested against nonzero high bits
            // with low byte zero, and verified to preserve high bits on record.
            crate::platform::seed_high_bits_for_test(0x0200);
            assert!(!crate::platform::is_initialized(), "high bits alone must not mark platform initialized");
            HOLD_RUN.store(true, Release);
            let winner = std::thread::spawn(crate::initialize);
            while !IN_RUN.load(Acquire) {
                std::thread::yield_now();
            }
            // Winner is held inside `run_checks()` before it returns to
            // `ensure_slow()`: publication must NOT have happened yet, even
            // with nonzero high bits in `DETECTED`.
            assert!(!crate::platform::is_initialized(), "platform must not be published before startup checks finish");
            let started = std::sync::Arc::new(core::sync::atomic::AtomicUsize::new(0));
            let done = std::sync::Arc::new(core::sync::atomic::AtomicUsize::new(0));
            let waiters: std::vec::Vec<_> = (0..3)
                .map(|_| {
                    let started = std::sync::Arc::clone(&started);
                    let done = std::sync::Arc::clone(&done);
                    std::thread::spawn(move || {
                        started.fetch_add(1, Release);
                        crate::initialize();
                        done.fetch_add(1, Release);
                    })
                })
                .collect();
            while started.load(Acquire) < 3 {
                std::thread::yield_now();
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
            assert_eq!(done.load(Acquire), 0, "waiters must block until the self-test finishes");
            HOLD_RUN.store(false, Release);
            winner.join().expect("winner completed");
            for waiter in waiters {
                waiter.join().expect("waiter woke after verdict");
            }
            assert_eq!(done.load(Acquire), 3);
            assert!(crate::platform::is_initialized());
            assert_ne!(crate::platform::high_bits_for_test() & 0x0200, 0, "platform.record() must preserve high-byte cache bits");
            std::process::exit(0);
        }
        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "self_test::test::test_a_waiting_thread_takes_the_verdict", "--nocapture", "--test-threads", "1"])
            .env(CHILD, "1")
            .spawn()
            .expect("spawn child");
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(if under_emulator!() { 30 } else { 10 });
        let status = loop {
            if let Some(status) = child.try_wait().expect("try_wait") {
                break status;
            }
            if std::time::Instant::now() >= deadline {
                let _ = child.kill();
                let _ = child.wait();
                panic!("waiter subprocess timed out");
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        };
        assert!(status.success(), "waiter subprocess failed: {status:?}");
    }

    /// `outputs` as `chain` takes it: the bytes written into its buffer.
    fn into(mut outputs: impl FnMut(Case, &[u8], &[u8; 32]) -> std::vec::Vec<u8>) -> impl FnMut(Case, &[u8], &[u8; 32], &mut [u8]) -> usize {
        move |case, input, previous, out| {
            let output = outputs(case, input, previous);
            out[..output.len()].copy_from_slice(&output);
            output.len()
        }
    }

    /// A case's outputs from official BLAKE3 1.8.7, which shares no code
    /// with this crate's assembly: the generator of EXPECTED.
    fn reference(case: Case, input: &[u8], previous: &[u8; 32]) -> std::vec::Vec<u8> {
        use crate::Mode;
        use crate::test::official;
        match case {
            Hash { offset, len } => official::hash(Mode::Plain, &input[offset..][..len]).to_vec(),
            Many { len, count, .. } => (0..count).flat_map(|i| official::hash(Mode::Plain, &input[i * len..][..len])).collect(),
            Keyed { len } => official::hash(Mode::Keyed(previous), &input[..len]).to_vec(),
            Derive { len } => official::hash(Mode::DeriveKey(CONTEXT), &input[..len]).to_vec(),
            Xof { len, skip, out } => official::xof(Mode::Plain, &input[..len], skip as u64, out),
        }
    }

    /// On an SME2 host, if the SME2 kernel declines during startup (e.g., due
    /// to an unexpected SVL or TPIDR2 state), public `initialize()` (`Once`)
    /// must downgrade the verified platform to `Platform::NEON` and keep it
    /// downgraded on subsequent `initialize()` calls. Runs in its own nextest
    /// process on both native Arm and QEMU.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn test_declined_sme2_startup_publishes_neon_not_sme2() {
        use core::sync::atomic::Ordering::Relaxed;
        if !crate::platform::sme2_detected() {
            return;
        }
        crate::sme2::PLANTED_SME2_DECLINE.store(true, Relaxed);
        crate::initialize();
        assert_eq!(Platform::detect(), Platform::NEON, "declined SME2 startup must publish verified NEON");
        assert!(!crate::__private::has_sme2(), "has_sme2() must be false after declined SME2 startup");
        // Clearing the decline flag and calling `initialize()` again must NOT
        // promote the already-published NEON selection back to SME2.
        crate::sme2::PLANTED_SME2_DECLINE.store(false, Relaxed);
        crate::initialize();
        assert_eq!(Platform::detect(), Platform::NEON, "Once must not promote NEON back to SME2");
        assert!(!crate::__private::has_sme2(), "has_sme2() must stay false after Once");
    }

    /// On an SME2 host without a declined kernel, public `initialize()` (`Once`)
    /// verifies and publishes `Platform::SME2`. Separate nextest test process.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn test_accepted_sme2_startup_publishes_sme2() {
        if !crate::platform::sme2_detected() {
            return;
        }
        crate::initialize();
        assert_eq!(Platform::detect(), Platform::SME2, "accepted SME2 startup must publish SME2");
        assert!(crate::__private::has_sme2(), "has_sme2() must be true after accepted SME2 startup");
    }

    /// EXPECTED is official BLAKE3's answer for every case. On a
    /// difference the test prints the table official BLAKE3 gives; pasting
    /// it in is a reviewed change.
    #[test]
    fn self_test_matches_official_blake3() {
        let mut folds = std::vec::Vec::new();
        chain(into(reference), |_, folded| folds.push(folded));
        let table: std::string::String = folds.iter().map(|f| std::format!("    0x{f:016x},\n")).collect();
        assert!(folds == EXPECTED, "EXPECTED differs from official BLAKE3's; its table:\n{table}");
    }
}

/// The self-test's stop, verified in a child process.
#[cfg(all(test, unix))]
mod stops {
    use super::*;

    /// A wrong digest in any one case stops the process, naming that case:
    /// each of the startup chain's six cases, one child process each (all at
    /// once), with that case's last output byte flipped (BLAKE3 #238's
    /// extra mutations: no test made a case's comparison fail, so the check
    /// `folded != EXPECTED[index]` could be `false` and the self-test pass
    /// any digest).
    #[test]
    fn test_a_wrong_digest_in_any_case_stops_the_process() {
        use core::sync::atomic::Ordering::Relaxed;
        const CHILD: &str = "BLAKE3_SERVIL_TEST_WRONG_CASE";
        if let Some(case) = std::env::var_os(CHILD) {
            PLANTED_WRONG_CASE.store(case.to_str().unwrap().parse().unwrap(), Relaxed);
            run();
            std::process::exit(0);
        }
        let children: std::vec::Vec<_> = (0..CASES.len())
            .map(|case| {
                let child = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", "self_test::stops::test_a_wrong_digest_in_any_case_stops_the_process", "--nocapture", "--test-threads", "1"])
                    .env(CHILD, std::format!("{case}"))
                    .stdout(std::process::Stdio::null())
                    .stderr(std::process::Stdio::piped())
                    .spawn()
                    .expect("the test binary runs again");
                (case, child)
            })
            .collect();
        use std::os::unix::process::ExitStatusExt as _;
        for (case, child) in children {
            let out = child.wait_with_output().unwrap();
            let stderr = std::string::String::from_utf8_lossy(&out.stderr);
            assert_eq!(out.status.signal(), Some(6), "case {case}: the child stops: {:?}\n{stderr}", out.status);
            assert!(stderr.contains(&std::format!("self-test failed: case {case}, ")), "case {case}: it names the case: {stderr}");
        }
    }

    /// A self-test that fails stops the process: no caller can catch it
    /// and go on hashing wrong digests (aborts with SIGABRT). Run in a child
    /// process of this test binary, which plants a kernel's panic and calls
    /// the self-test inside catch_unwind, as a careless caller might: the
    /// child must die of SIGABRT, saying why. With the guard broken it
    /// would catch the panic and exit 0 (the mutation check had the guard
    /// OPEN: no test made the self-test fail).
    #[test]
    fn test_a_failing_self_test_stops_the_process() {
        use core::sync::atomic::Ordering::Relaxed;
        const CHILD: &str = "BLAKE3_SERVIL_TEST_PLANTED_FAILURE";
        if std::env::var_os(CHILD).is_some() {
            crate::platform::seed_high_bits_for_test(0);
            PLANTED_FAILURE.store(true, Relaxed);
            let _ = std::panic::catch_unwind(ensure_slow);
            std::process::exit(0);
        }
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "self_test::stops::test_a_failing_self_test_stops_the_process", "--nocapture", "--test-threads", "1"])
            .env(CHILD, "1")
            .output()
            .expect("the test binary runs again");
        use std::os::unix::process::ExitStatusExt as _;
        let stderr = std::string::String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.signal(), Some(6), "the child aborts (SIGABRT): {:?}\n{stderr}", out.status);
        assert!(stderr.contains("startup self-test failed"), "it says why: {stderr}");
    }

    /// A failed self-test must still abort promptly even when stderr is a
    /// full, undrained blocking pipe (where `eprintln!` or a blocking write
    /// would deadlock instead of terminating).
    #[test]
    fn test_stop_does_not_block_on_full_stderr_pipe() {
        use std::os::unix::io::FromRawFd as _;
        use std::os::unix::process::ExitStatusExt as _;
        const CHILD: &str = "BLAKE3_SERVIL_TEST_FULL_STDERR";
        if std::env::var_os(CHILD).is_some() {
            PLANTED_WRONG_CASE.store(0, core::sync::atomic::Ordering::Relaxed);
            run();
            std::process::exit(0);
        }
        let mut fds = [0i32; 2];
        assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0, "pipe");
        // Set write end nonblocking temporarily, fill the pipe completely,
        // then restore blocking mode so a blocking stderr write would hang.
        let flags = unsafe { libc::fcntl(fds[1], libc::F_GETFL) };
        assert!(flags >= 0, "F_GETFL");
        assert_eq!(unsafe { libc::fcntl(fds[1], libc::F_SETFL, flags | libc::O_NONBLOCK) }, 0, "set O_NONBLOCK");
        let chunk = [b'x'; 4096];
        loop {
            let n = unsafe { libc::write(fds[1], chunk.as_ptr().cast(), chunk.len()) };
            if n <= 0 {
                break;
            }
        }
        assert_eq!(unsafe { libc::fcntl(fds[1], libc::F_SETFL, flags) }, 0, "restore blocking");
        // Keep the read end open and undrained while the child runs.
        let _read_end = unsafe { std::fs::File::from_raw_fd(fds[0]) };
        let write_end = unsafe { std::fs::File::from_raw_fd(fds[1]) };
        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "self_test::stops::test_stop_does_not_block_on_full_stderr_pipe", "--nocapture", "--test-threads", "1"])
            .env(CHILD, "1")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::from(write_end))
            .spawn()
            .expect("spawn child");
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(if super::test::under_emulator!() { 30 } else { 5 });
        let status = loop {
            if let Some(status) = child.try_wait().expect("try_wait") {
                break status;
            }
            if std::time::Instant::now() >= deadline {
                let _ = child.kill();
                let _ = child.wait();
                panic!("child blocked on full stderr pipe instead of aborting");
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        };
        assert_eq!(status.signal(), Some(6), "child must abort (SIGABRT) on full stderr pipe: {status:?}");
    }

    /// A failed self-test must bypass Rust's stderr mutex even when a *different*
    /// thread holds `std::io::stderr().lock()` on a writable stderr pipe, printing
    /// its diagnostic and aborting promptly instead of deadlocking.
    #[test]
    fn test_stop_bypasses_stderr_lock_held_by_another_thread() {
        use std::os::unix::process::ExitStatusExt as _;
        const CHILD: &str = "BLAKE3_SERVIL_TEST_LOCKED_STDERR";
        if std::env::var_os(CHILD).is_some() {
            let locked = std::sync::Arc::new(core::sync::atomic::AtomicBool::new(false));
            let locked2 = std::sync::Arc::clone(&locked);
            std::thread::spawn(move || {
                let _guard = std::io::stderr().lock();
                locked2.store(true, core::sync::atomic::Ordering::Release);
                loop {
                    std::thread::sleep(std::time::Duration::from_secs(60));
                }
            });
            while !locked.load(core::sync::atomic::Ordering::Acquire) {
                std::thread::yield_now();
            }
            PLANTED_WRONG_CASE.store(0, core::sync::atomic::Ordering::Relaxed);
            run();
            std::process::exit(0);
        }
        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "self_test::stops::test_stop_bypasses_stderr_lock_held_by_another_thread", "--nocapture", "--test-threads", "1"])
            .env(CHILD, "1")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("spawn child");
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(if super::test::under_emulator!() { 30 } else { 5 });
        loop {
            if child.try_wait().expect("try_wait").is_some() {
                break;
            }
            if std::time::Instant::now() >= deadline {
                let _ = child.kill();
                let _ = child.wait();
                panic!("child deadlocked on stderr lock held by another thread");
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let out = child.wait_with_output().expect("wait_with_output");
        let stderr = std::string::String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.signal(), Some(6), "child must abort (SIGABRT): {:?}\n{stderr}", out.status);
        assert!(stderr.contains("startup self-test failed"), "diagnostic missing on stderr: {stderr}");
    }

    /// On a broken stderr pipe (no reader) with default `SIGPIPE` disposition
    /// (as in C hosts and `b3sum`), `stop()` must skip writing and terminate
    /// with `SIGABRT` (6) rather than `SIGPIPE` (13).
    #[test]
    fn test_stop_aborts_on_broken_stderr_pipe_with_default_sigpipe() {
        use std::os::unix::io::FromRawFd as _;
        use std::os::unix::process::ExitStatusExt as _;
        const CHILD: &str = "BLAKE3_SERVIL_TEST_BROKEN_STDERR";
        if std::env::var_os(CHILD).is_some() {
            // Restore default SIGPIPE disposition (Rust test binaries ignore it).
            unsafe {
                libc::signal(libc::SIGPIPE, libc::SIG_DFL);
            }
            PLANTED_WRONG_CASE.store(0, core::sync::atomic::Ordering::Relaxed);
            run();
            std::process::exit(0);
        }
        let mut fds = [0i32; 2];
        assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0, "pipe");
        // Close the read end immediately so fd 2 is an empty broken pipe.
        assert_eq!(unsafe { libc::close(fds[0]) }, 0, "close read end");
        let write_end = unsafe { std::fs::File::from_raw_fd(fds[1]) };
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "self_test::stops::test_stop_aborts_on_broken_stderr_pipe_with_default_sigpipe", "--nocapture", "--test-threads", "1"])
            .env(CHILD, "1")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::from(write_end))
            .output()
            .expect("spawn child");
        assert_eq!(out.status.signal(), Some(6), "broken stderr pipe must terminate by SIGABRT (6), not SIGPIPE (13): {:?}", out.status);
    }

    /// `fail_stop_bytes` must disarm its `alarm(1)` watchdog (`alarm(0)`)
    /// before invoking `abort()` on both writable and non-writable (closed)
    /// stderr, so a process SIGABRT handler observes zero remaining real-time
    /// alarm even when a host alarm was previously armed.
    #[test]
    fn test_stop_disarms_watchdog_alarm_before_abort() {
        const CHILD: &str = "BLAKE3_SERVIL_TEST_ALARM_DISARM";
        if let Ok(mode) = std::env::var(CHILD) {
            extern "C" fn on_sigabrt(_sig: libc::c_int) {
                let rem = unsafe { libc::alarm(0) };
                let code = 100 + (rem.min(100) as libc::c_int);
                unsafe { libc::_exit(code) };
            }
            unsafe {
                if mode == "closed" {
                    libc::close(libc::STDERR_FILENO);
                }
                libc::signal(libc::SIGABRT, on_sigabrt as *const () as usize);
                libc::alarm(45);
            }
            fail_stop_bytes(b"blake3-servil: alarm disarm check\n");
        }
        for mode in ["writable", "closed"] {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "self_test::stops::test_stop_disarms_watchdog_alarm_before_abort", "--nocapture", "--test-threads", "1"])
                .env(CHILD, mode)
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::piped())
                .output()
                .expect("spawn child");
            assert_eq!(out.status.code(), Some(100), "{mode}: SIGABRT handler must observe 0s remaining alarm (exit 100): {:?}", out.status);
        }
    }

    /// Startup self-test must fit cleanly inside a 128 KiB thread stack in
    /// optimized builds (`[profile.test]` and `--release`) on every platform (#509).
    /// Unoptimized (`opt-level = 0`) builds reserve larger temporary frames for
    /// `Hasher` (`finalize_xof`) and are outside the 128 KiB stack budget.
    #[test]
    fn test_self_test_fits_in_128kib_thread_stack() {
        let checked = std::thread::Builder::new()
            .name("self-test-128k".into())
            .stack_size(128 * 1024)
            .spawn(|| {
                let n = run();
                assert_eq!(crate::convenience::hash(b"").as_bytes(), blake3::hash(b"").as_bytes());
                n
            })
            .expect("spawn 128 KiB stack thread")
            .join()
            .expect("startup self-test must not overflow a 128 KiB thread stack");
        assert!(checked >= CASES.len(), "self-test ran fewer than CASES.len() checks");
    }
}

#[cfg(all(test, target_os = "windows"))]
mod windows_stops {
    use super::*;

    #[test]
    fn test_windows_fail_stop_writes_stderr_and_terminates_nonzero() {
        const CHILD: &str = "BLAKE3_WIN_STOP_CHILD";
        if std::env::var_os(CHILD).is_some() {
            PLANTED_WRONG_CASE.store(0, core::sync::atomic::Ordering::Relaxed);
            run();
            std::process::exit(0);
        }
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "self_test::windows_stops::test_windows_fail_stop_writes_stderr_and_terminates_nonzero", "--nocapture", "--test-threads", "1"])
            .env(CHILD, "1")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::piped())
            .output()
            .expect("spawn child");
        assert_eq!(out.status.code(), Some(0xC000_0409u32 as i32), "expected Windows fail-fast exit code: {:?}", out.status);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.contains("blake3-servil startup self-test failed"), "missing diagnostic on stderr: {stderr:?}");
    }

    #[test]
    fn test_windows_fail_stop_with_null_and_invalid_stderr_terminates_cleanly() {
        use core::ffi::c_void;
        const CHILD: &str = "BLAKE3_WIN_STOP_DETACHED_CHILD";
        const STD_ERROR_HANDLE: u32 = (-12i32) as u32;
        const INVALID_HANDLE_VALUE: *mut c_void = (-1isize) as *mut c_void;
        if let Ok(mode) = std::env::var(CHILD) {
            if mode == "invalid" {
                #[link(name = "kernel32")]
                unsafe extern "system" {
                    fn SetStdHandle(n_std_handle: u32, h_handle: *mut c_void) -> i32;
                }
                // Sound: test child clears its own standard error handle before fail-stop.
                unsafe {
                    let _ = SetStdHandle(STD_ERROR_HANDLE, INVALID_HANDLE_VALUE);
                }
            }
            PLANTED_WRONG_CASE.store(0, core::sync::atomic::Ordering::Relaxed);
            run();
            std::process::exit(0);
        }
        for mode in ["null", "invalid"] {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "self_test::windows_stops::test_windows_fail_stop_with_null_and_invalid_stderr_terminates_cleanly",
                    "--nocapture",
                    "--test-threads",
                    "1",
                ])
                .env(CHILD, mode)
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .output()
                .expect("spawn child");
            assert_eq!(out.status.code(), Some(0xC000_0409u32 as i32), "{mode}: expected Windows fail-fast exit code: {:?}", out.status);
        }
    }

    #[test]
    fn test_windows_fail_stop_with_full_stderr_pipe_terminates_bounded() {
        use core::ffi::c_void;
        const CHILD: &str = "BLAKE3_WIN_STOP_FULL_PIPE_CHILD";
        const STD_ERROR_HANDLE: u32 = (-12i32) as u32;
        if std::env::var_os(CHILD).is_some() {
            #[link(name = "kernel32")]
            unsafe extern "system" {
                fn CreatePipe(h_read: *mut *mut c_void, h_write: *mut *mut c_void, lp_sec: *mut c_void, n_size: u32) -> i32;
                fn WriteFile(h_file: *mut c_void, lp_buffer: *const c_void, n_bytes: u32, lp_written: *mut u32, lp_overlapped: *mut c_void) -> i32;
                fn SetStdHandle(n_std_handle: u32, h_handle: *mut c_void) -> i32;
            }
            let mut h_read: *mut c_void = core::ptr::null_mut();
            let mut h_write: *mut c_void = core::ptr::null_mut();
            // Sound: valid out-pointers for creating an anonymous test pipe of 4096 bytes.
            assert_ne!(unsafe { CreatePipe(&raw mut h_read, &raw mut h_write, core::ptr::null_mut(), 4096) }, 0, "CreatePipe");
            let filler = [b'X'; 4096];
            let mut written: u32 = 0;
            // Sound: fills the 4096-byte anonymous pipe so any subsequent `WriteFile` blocks.
            assert_ne!(unsafe { WriteFile(h_write, filler.as_ptr().cast(), 4096, &raw mut written, core::ptr::null_mut()) }, 0, "fill pipe");
            // Sound: redirects this test child's stderr to the full, undrained pipe write handle.
            assert_ne!(unsafe { SetStdHandle(STD_ERROR_HANDLE, h_write) }, 0, "SetStdHandle");
            PLANTED_WRONG_CASE.store(0, core::sync::atomic::Ordering::Relaxed);
            run();
            std::process::exit(0);
        }
        let start = std::time::Instant::now();
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "self_test::windows_stops::test_windows_fail_stop_with_full_stderr_pipe_terminates_bounded",
                "--nocapture",
                "--test-threads",
                "1",
            ])
            .env(CHILD, "1")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .output()
            .expect("spawn child");
        assert_eq!(out.status.code(), Some(0xC000_0409u32 as i32), "expected Windows fail-fast exit code: {:?}", out.status);
        assert!(start.elapsed() < std::time::Duration::from_secs(10), "fail-stop hung on full stderr pipe: {:?}", start.elapsed());
    }
}

#[cfg(all(test, unix))]
mod unix_fork_init {
    use super::*;

    #[test]
    fn test_initialize_does_not_deadlock_in_child_forked_during_init() {
        // Under `cargo nextest` (required by `aaa_require_nextest`), each test runs
        // in a fresh process where `INIT_STATE == 0`; using `libc::fork()` directly
        // avoids `Command::new(current_exe())` so this also runs under QEMU user-mode.
        assert!(!crate::platform::is_initialized(), "requires a fresh uninitialized test process");
        HOLD_RUN.store(true, core::sync::atomic::Ordering::Release);
        let t = std::thread::spawn(|| {
            crate::initialize();
        });
        while !IN_RUN.load(core::sync::atomic::Ordering::Acquire) {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        // Sound: fork while thread `t` holds `INIT_STATE == running_tag(parent_pid)`.
        let pid = unsafe { libc::fork() };
        assert!(pid >= 0, "fork failed");
        if pid == 0 {
            // Sound: bound child to 5 seconds (allows QEMU/SDE startup) so an unfixed deadlock fails fast.
            unsafe {
                libc::alarm(5);
            }
            HOLD_RUN.store(false, core::sync::atomic::Ordering::Release);
            crate::initialize();
            let h = crate::convenience::hash(b"fork-ok");
            // Sound: `_exit` terminates the forked test child without running parent destructors.
            unsafe {
                libc::_exit(if *h.as_bytes() == crate::test::official::hash(crate::Mode::Plain, b"fork-ok") { 0 } else { 2 });
            }
        }
        HOLD_RUN.store(false, core::sync::atomic::Ordering::Release);
        t.join().unwrap();
        let mut status: libc::c_int = 0;
        // Sound: waits for the child PID just returned by `fork()`.
        let waited = unsafe { libc::waitpid(pid, &raw mut status, 0) };
        assert_eq!(waited, pid);
        assert!(libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == 0, "forked child failed or deadlocked: status={status:#x}");
    }
}
