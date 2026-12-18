use crate::{BLOCK_LEN, CHUNK_LEN, CVBytes};

include!("../tools/require_nextest.rs");

pub(crate) use crate::test_support::*;

/// Every symbol the assembly defines carries the crate's prefix,
/// `blake3_servil_`, so a program that links official BLAKE3 as well (whose
/// kernels are `blake3_*`) binds each crate's calls to its own kernels
/// (#151: before, the linker kept one of each name, and servil ran
/// official's AVX2 and AVX-512 batch kernels). A new kernel without the
/// prefix fails here, on every machine, before it can meet official's.
#[test]
fn test_every_assembly_symbol_carries_the_crate_prefix() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("c");
    let mut files = 0;
    for entry in std::fs::read_dir(&dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().and_then(|e| e.to_str()) != Some("S") {
            continue;
        }
        files += 1;
        for (n, line) in std::fs::read_to_string(&path).unwrap().lines().enumerate() {
            let mut words = line.split_whitespace();
            // .globl / .global: the names the linker sees.
            if let (Some(".globl" | ".global"), Some(name)) = (words.next(), words.next()) {
                assert!(name.trim_start_matches('_').starts_with("blake3_servil_"), "{}:{}: {name} lacks the prefix blake3_servil_", path.display(), n + 1);
            }
        }
    }
    assert!(files >= 8, "the assembly files in {}: {files}", dir.display());
}

/// Every x86-64 assembly kernel runs on Windows x86-64 via `extern "sysv64"`,
/// so two Windows ABI invariants must hold permanently across all x86-64 `.S`
/// files and their FFI declarations:
/// 1. Zero SysV red-zone accesses (Windows has no red zone below `rsp`).
/// 2. Every stack-frame allocation (`sub rsp, IMM`) stays strictly under one
///    4096-byte page so kernels never skip Windows' `__chkstk` guard page.
/// 3. Every x86-64 assembly FFI module binds via `extern "sysv64"`, never
///    `extern "C"` (which uses Win64 registers on Windows).
#[test]
fn test_x86_assembly_and_ffi_meet_win64_abi_invariants() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let c_dir = root.join("c");
    let mut x86_files = 0usize;
    for entry in std::fs::read_dir(&c_dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().and_then(|e| e.to_str()) != Some("S") {
            continue;
        }
        let name = path.file_name().unwrap().to_str().unwrap();
        if name.contains("aarch64") || name.contains("riscv") || name.contains("thumb") {
            continue;
        }
        x86_files += 1;
        for (idx, raw) in std::fs::read_to_string(&path).unwrap().lines().enumerate() {
            let line = raw.split("//").next().unwrap_or("").split('#').next().unwrap_or("").trim();
            // Reject red-zone accesses like `[rsp - 8]` or `-8(%rsp)`.
            assert!(
                !line.contains("[rsp -") && !line.contains("[rsp-") && !line.contains("-(%rsp)"),
                "{}:{}: SysV red-zone access breaks Windows ABI: {raw}",
                name,
                idx + 1
            );
            if let Some(pos) = line.find("(%rsp)") {
                let prefix = line[..pos].trim_end();
                assert!(
                    !prefix.ends_with(|c: char| c.is_ascii_hexdigit())
                        || !prefix.trim_end_matches(|c: char| c.is_ascii_hexdigit() || c == 'x' || c == 'X').ends_with('-'),
                    "{}:{}: negative (%rsp) red-zone access breaks Windows ABI: {raw}",
                    name,
                    idx + 1,
                );
            }
            // Reject single stack probe >= 4096 bytes (`sub rsp, IMM`).
            if let Some(rest) = line.strip_prefix("sub ").or_else(|| line.strip_prefix("subq ")) {
                let rest = rest.trim();
                if let Some(imm_str) = rest.strip_prefix("rsp,").or_else(|| rest.strip_prefix("rsp ,")) {
                    let imm_tok = imm_str.trim().split_whitespace().next().unwrap_or("");
                    let bytes = if let Some(hex) = imm_tok.strip_prefix("0x").or_else(|| imm_tok.strip_prefix("0X")) {
                        u64::from_str_radix(hex, 16).ok()
                    } else {
                        imm_tok.parse::<u64>().ok()
                    };
                    if let Some(n) = bytes {
                        assert!(n < 4096, "{}:{}: stack allocation {n} >= 4096 requires Windows __chkstk: {raw}", name, idx + 1);
                    }
                }
            }
        }
    }
    assert!(x86_files >= 9, "expected >= 9 x86-64 assembly files in {}, found {x86_files}", c_dir.display());

    // Every x86-64 assembly FFI file must use `extern "sysv64"`, never `extern "C"`.
    for rel in [
        "src/ffi_sse41.rs",
        "src/ffi_avx2.rs",
        "src/ffi_avx512.rs",
        "src/ffi_avx512_32.rs",
        "src/ffi_chunk_root.rs",
        "src/ffi_output.rs",
        "src/ffi_partial.rs",
        "src/pair.rs",
    ] {
        let txt = std::fs::read_to_string(root.join(rel)).unwrap();
        assert!(txt.contains("extern \"sysv64\""), "{rel} must declare x86-64 kernels with extern \"sysv64\"");
        assert!(!txt.contains("extern \"C\""), "{rel} must not use extern \"C\" for x86-64 SysV kernels");
    }
    let packed = std::fs::read_to_string(root.join("src/ffi_packed.rs")).unwrap();
    let ffi_x86_block = packed.split("mod ffi_x86 {").nth(1).expect("mod ffi_x86").split("mod ffi_sme2 {").next().unwrap();
    assert!(ffi_x86_block.contains("extern \"sysv64\""), "src/ffi_packed.rs mod ffi_x86 must use extern \"sysv64\"");
    assert!(!ffi_x86_block.contains("extern \"C\""), "src/ffi_packed.rs mod ffi_x86 must not use extern \"C\"");

    // Canonical Win64 SEH frame invariant (#668): every non-leaf x86-64 `.S`
    // frame must push callee-saved registers BEFORE `mov rbp, rsp` and restore
    // `rsp` with canonical `mov rsp, rbp` (never `lea rsp, [rbp - ...]`) so
    // `build.rs` emits exact `.pdata`/`.xdata` SEH unwind records.
    for entry in std::fs::read_dir(&c_dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().and_then(|e| e.to_str()) != Some("S") {
            continue;
        }
        let name = path.file_name().unwrap().to_str().unwrap();
        if name.contains("aarch64") || name.contains("riscv") || name.contains("thumb") {
            continue;
        }
        let mut saw_mov_rbp_rsp = false;
        for (idx, raw) in std::fs::read_to_string(&path).unwrap().lines().enumerate() {
            let line = raw.split("//").next().unwrap_or("").split('#').next().unwrap_or("").trim();
            assert!(!line.contains("lea rsp, [rbp"), "{}:{}: non-canonical epilogue breaks Win64 SEH: {raw}", name, idx + 1);
            if line.starts_with("blake3_servil_") && line.ends_with(':') {
                saw_mov_rbp_rsp = false;
            } else if line.starts_with("mov") && line.replace("  ", " ").contains("rbp, rsp") {
                saw_mov_rbp_rsp = true;
            } else if saw_mov_rbp_rsp && line.starts_with("push ") {
                panic!("{}:{}: callee-saved push after mov rbp, rsp breaks Win64 SEH: {raw}", name, idx + 1);
            } else if !saw_mov_rbp_rsp && (line.starts_with("sub rsp,") || line.starts_with("and rsp,")) {
                panic!("{}:{}: rsp adjustment without mov rbp, rsp frame pointer breaks Win64 SEH: {raw}", name, idx + 1);
            } else if line == "ret" {
                saw_mov_rbp_rsp = false;
            }
        }
    }
}

/// Live Windows x64 runtime verification of COFF `.pdata`/`.xdata` SEH unwind
/// tables emitted by `build.rs` (#668):
/// 1. `RtlLookupFunctionEntry` locates valid `.pdata`/`.xdata` metadata for
///    every non-leaf x86-64 assembly kernel family and returns null for pure
///    leaf kernels.
/// 2. `RtlVirtualUnwind` executes Windows' real OS unwinder over a synthetic
///    dynamically-aligned frame inside `blake3_servil_hash_many_avx2` and
///    recovers the exact caller `Rip`, `Rsp`, and all six callee-saved GPRs.
#[test]
#[cfg(all(target_arch = "x86_64", target_os = "windows"))]
fn test_win64_seh_unwind_metadata_registered_for_non_leaf_kernels() {
    #[repr(C)]
    struct RuntimeFunction {
        begin_address: u32,
        end_address: u32,
        unwind_info_address: u32,
    }
    /// Raw 16-byte-aligned Win64 `CONTEXT` buffer (1,232 bytes, `winnt.h`).
    #[repr(C, align(16))]
    struct Win64Context([u8; 1232]);
    impl Win64Context {
        fn set_u64(&mut self, offset: usize, val: u64) {
            self.0[offset..offset + 8].copy_from_slice(&val.to_le_bytes());
        }
        fn get_u64(&self, offset: usize) -> u64 {
            u64::from_le_bytes(self.0[offset..offset + 8].try_into().unwrap())
        }
    }
    // Immutable Microsoft x64 `CONTEXT` register byte offsets (`winnt.h`).
    const OFF_RBX: usize = 0x90;
    const OFF_RSP: usize = 0x98;
    const OFF_RBP: usize = 0xA0;
    const OFF_R12: usize = 0xD8;
    const OFF_R13: usize = 0xE0;
    const OFF_R14: usize = 0xE8;
    const OFF_R15: usize = 0xF0;
    const OFF_RIP: usize = 0xF8;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn RtlLookupFunctionEntry(control_pc: u64, image_base: *mut u64, history_table: *mut core::ffi::c_void) -> *const RuntimeFunction;
        fn RtlVirtualUnwind(
            handler_type: u32,
            image_base: u64,
            control_pc: u64,
            function_entry: *const RuntimeFunction,
            context_record: *mut Win64Context,
            handler_data: *mut *mut core::ffi::c_void,
            establisher_frame: *mut u64,
            context_pointers: *mut core::ffi::c_void,
        ) -> *mut core::ffi::c_void;
    }

    // (name, entry_addr, body_offset, expected_frame_reg: 5 = RBP, 0 = none)
    let avx512_32 = crate::avx512_32::entries();
    let partials_512 = crate::ffi_partial::entries_avx512();
    let non_leaf: &[(&str, usize, usize, u8)] = &[
        ("hash_many_sse41", crate::sse41::ffi::blake3_servil_hash_many_sse41 as *const () as usize, 0x20, 5),
        ("hash_many_avx2", crate::avx2::ffi::blake3_servil_hash_many_avx2 as *const () as usize, 0x20, 5),
        ("hash_many_avx512", crate::avx512::ffi::blake3_servil_hash_many_avx512 as *const () as usize, 0x20, 5),
        ("avx512_p32", avx512_32[0].1 as usize, 0x20, 5),
        ("avx512_p16", avx512_32[1].1 as usize, 0x20, 5),
        ("output16", crate::ffi_output::entry() as usize, 0x20, 5),
        ("output8", crate::ffi_output::entry8() as usize, 0x20, 5),
        ("partial_sse41", crate::ffi_partial::entry_sse41() as usize, 0x20, 5),
        ("partial_avx2", crate::ffi_partial::entry_avx2() as usize, 0x20, 5),
        ("partial_avx512_4", partials_512[0].1 as usize, 0x20, 0),
        ("partial_avx512_8", partials_512[1].1 as usize, 0x20, 0),
        ("partial_avx512_16", partials_512[2].1 as usize, 0x20, 0),
        ("avx2_packed16", crate::ffi_packed::entries_avx2()[0].1 as usize, 0x20, 5),
        ("avx512_packed16_x32", crate::ffi_packed::entries_avx512()[3].1 as usize, 0x20, 5),
    ];
    for &(name, base_addr, off, expected_frame_reg) in non_leaf {
        let pc = (base_addr + off) as u64;
        let mut image_base: u64 = 0;
        // Sound: `RtlLookupFunctionEntry` queries read-only PE `.pdata` for `pc`
        // and writes the loaded module base into `image_base`.
        let rf = unsafe { RtlLookupFunctionEntry(pc, &raw mut image_base, core::ptr::null_mut()) };
        assert!(!rf.is_null(), "missing Win64 SEH RUNTIME_FUNCTION for non-leaf kernel {name} at {pc:#x}");
        // Sound: `rf` points to a valid `RUNTIME_FUNCTION` in the loaded image's `.pdata`.
        let entry = unsafe { &*rf };
        let start = image_base + u64::from(entry.begin_address);
        let end = image_base + u64::from(entry.end_address);
        assert!(start <= pc && pc < end, "{name}: RUNTIME_FUNCTION [{start:#x}..{end:#x}) does not cover {pc:#x}");
        assert!(entry.unwind_info_address != 0, "{name}: missing .xdata UnwindInfoAddress");
        // Sound: `image_base + unwind_info_address` is the 4-byte `UNWIND_INFO`
        // header in the loaded image's read-only `.xdata` section.
        let hdr = unsafe { core::slice::from_raw_parts((image_base + u64::from(entry.unwind_info_address)) as *const u8, 4) };
        assert_eq!(hdr[0] & 0x07, 1, "{name}: UNWIND_INFO version must be 1");
        assert!(hdr[1] > 0, "{name}: UNWIND_INFO SizeOfProlog must be > 0");
        assert!(hdr[2] > 0, "{name}: UNWIND_INFO CountOfCodes must be > 0");
        assert_eq!(hdr[3] & 0x0F, expected_frame_reg, "{name}: unexpected UNWIND_INFO FrameRegister");
        assert_eq!(hdr[3] >> 4, 0, "{name}: UNWIND_INFO FrameOffset must be 0");
    }

    // Negative controls: pure leaf kernels (`sse41_chunk_root` and
    // `avx512_packed16`, zero pushes / zero stack ops) need no `.pdata` entry.
    for &(name, addr) in &[
        ("sse41_chunk_root", crate::chunk_root::ffi::blake3_servil_sse41_chunk_root as *const () as usize),
        ("avx512_packed16", crate::ffi_packed::entries_avx512()[0].1 as usize),
    ] {
        let leaf_pc = (addr + 4) as u64;
        let mut leaf_base: u64 = 0;
        // Sound: read-only `.pdata` query for a pure leaf kernel PC.
        let leaf_rf = unsafe { RtlLookupFunctionEntry(leaf_pc, &raw mut leaf_base, core::ptr::null_mut()) };
        assert!(leaf_rf.is_null(), "pure leaf kernel {name} should not carry a .pdata entry");
    }

    // End-to-end OS unwind test via `RtlVirtualUnwind`: build a synthetic stack
    // matching `blake3_servil_hash_many_avx2`'s prologue (`push r15..r12, rbx, rbp;
    // mov rbp, rsp`) with an arbitrarily aligned body `Rsp = rbp - 512` and
    // verify Windows recovers the exact caller `Rip`, `Rsp`, and all 6 GPRs.
    let avx2_pc = (crate::avx2::ffi::blake3_servil_hash_many_avx2 as *const () as usize + 0x40) as u64;
    let mut image_base: u64 = 0;
    // Sound: read-only `.pdata` query for `blake3_servil_hash_many_avx2`.
    let rf = unsafe { RtlLookupFunctionEntry(avx2_pc, &raw mut image_base, core::ptr::null_mut()) };
    assert!(!rf.is_null());

    // Synthetic stack: slots 64..71 hold `[rbp, rbx, r12, r13, r14, r15, ret_rip]`.
    let mut stack = [0u64; 80];
    let saved_rbp = 0x1111_2222_3333_4444u64;
    let saved_rbx = 0x2222_3333_4444_5555u64;
    let saved_r12 = 0x3333_4444_5555_6666u64;
    let saved_r13 = 0x4444_5555_6666_7777u64;
    let saved_r14 = 0x5555_6666_7777_8888u64;
    let saved_r15 = 0x6666_7777_8888_9999u64;
    let saved_rip = 0x0000_7FF6_1234_5678u64;
    stack[64] = saved_rbp;
    stack[65] = saved_rbx;
    stack[66] = saved_r12;
    stack[67] = saved_r13;
    stack[68] = saved_r14;
    stack[69] = saved_r15;
    stack[70] = saved_rip;

    let frame_rbp = (&raw const stack[64]) as u64;
    let body_rsp = (&raw const stack[0]) as u64; // 512 bytes below `rbp`
    let expected_caller_rsp = (&raw const stack[71]) as u64;

    let mut ctx = Win64Context([0u8; 1232]);
    ctx.set_u64(OFF_RIP, avx2_pc);
    ctx.set_u64(OFF_RSP, body_rsp);
    ctx.set_u64(OFF_RBP, frame_rbp);
    // Clobber GPRs inside the active frame to prove `RtlVirtualUnwind` restores them.
    ctx.set_u64(OFF_RBX, 0xAAAA);
    ctx.set_u64(OFF_R12, 0xBBBB);
    ctx.set_u64(OFF_R13, 0xCCCC);
    ctx.set_u64(OFF_R14, 0xDDDD);
    ctx.set_u64(OFF_R15, 0xEEEE);

    let mut handler_data: *mut core::ffi::c_void = core::ptr::null_mut();
    let mut establisher_frame: u64 = 0;
    // Sound: `ctx` is a valid 16-byte-aligned `CONTEXT` whose `Rbp` points into
    // `stack[64..71]`, and `rf` is a valid `RUNTIME_FUNCTION` from `.pdata`.
    let _handler = unsafe {
        RtlVirtualUnwind(
            0, // UNW_FLAG_NHANDLER
            image_base,
            avx2_pc,
            rf,
            &raw mut ctx,
            &raw mut handler_data,
            &raw mut establisher_frame,
            core::ptr::null_mut(),
        )
    };
    assert_eq!(ctx.get_u64(OFF_RIP), saved_rip, "RtlVirtualUnwind recovered wrong caller Rip");
    assert_eq!(ctx.get_u64(OFF_RSP), expected_caller_rsp, "RtlVirtualUnwind recovered wrong caller Rsp");
    assert_eq!(ctx.get_u64(OFF_RBP), saved_rbp, "RtlVirtualUnwind recovered wrong Rbp");
    assert_eq!(ctx.get_u64(OFF_RBX), saved_rbx, "RtlVirtualUnwind recovered wrong Rbx");
    assert_eq!(ctx.get_u64(OFF_R12), saved_r12, "RtlVirtualUnwind recovered wrong R12");
    assert_eq!(ctx.get_u64(OFF_R13), saved_r13, "RtlVirtualUnwind recovered wrong R13");
    assert_eq!(ctx.get_u64(OFF_R14), saved_r14, "RtlVirtualUnwind recovered wrong R14");
    assert_eq!(ctx.get_u64(OFF_R15), saved_r15, "RtlVirtualUnwind recovered wrong R15");
}

/// Guard against single-CPU priority-inversion livelock on Windows: `Sleep(0)`
/// only yields to equal-or-higher-priority threads, so `ensure_slow()` must
/// block with `Sleep(1)` while waiting for `run()` to finish.
#[test]
fn test_windows_init_wait_uses_blocking_sleep_not_yield() {
    let src = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/src/self_test.rs")).expect("read src/self_test.rs").replace("\r\n", "\n");
    let (code, _) = src.split_once("#[cfg(test)]\nmod test {").expect("self_test test module");
    assert!(code.contains("Sleep(1);"), "ensure_slow must use blocking Sleep(1) on Windows");
    assert!(!code.contains("Sleep(0);"), "ensure_slow must not use Sleep(0) on Windows");
}

/// The kernels servil shares a name with official BLAKE3 1.8.7, with
/// official linked into this binary (a dev-dependency): each of servil's
/// bindings reaches an entry of its own, and both crates hash alike.
#[test]
#[cfg(target_arch = "x86_64")]
fn test_official_kernels_and_ours_stay_apart() {
    // Official's names, as its own assembly exports them.
    unsafe extern "C" {
        fn blake3_compress_in_place_sse41();
        fn blake3_compress_xof_sse41();
        fn blake3_hash_many_sse41();
        fn blake3_hash_many_avx2();
    }
    #[cfg(target_arch = "x86_64")]
    unsafe extern "C" {
        fn blake3_compress_in_place_avx512();
        fn blake3_compress_xof_avx512();
        fn blake3_hash_many_avx512();
    }
    crate::initialize();
    let input = core::hint::black_box([42u8; 4096]);
    assert_eq!(crate::hash_serial(&input, crate::IV, 0).as_bytes(), blake3::hash(&input).as_bytes());
    #[allow(unused_mut)]
    let mut pairs: Vec<(&str, *const (), *const ())> = vec![
        ("compress_in_place_sse41", crate::sse41::ffi::blake3_servil_compress_in_place_sse41 as *const (), blake3_compress_in_place_sse41 as *const ()),
        ("compress_xof_sse41", crate::sse41::ffi::blake3_servil_compress_xof_sse41 as *const (), blake3_compress_xof_sse41 as *const ()),
        ("hash_many_sse41", crate::sse41::ffi::blake3_servil_hash_many_sse41 as *const (), blake3_hash_many_sse41 as *const ()),
        ("hash_many_avx2", crate::avx2::ffi::blake3_servil_hash_many_avx2 as *const (), blake3_hash_many_avx2 as *const ()),
    ];
    #[cfg(target_arch = "x86_64")]
    pairs.extend([
        ("compress_in_place_avx512", crate::avx512::ffi::blake3_servil_compress_in_place_avx512 as *const (), blake3_compress_in_place_avx512 as *const ()),
        ("compress_xof_avx512", crate::avx512::ffi::blake3_servil_compress_xof_avx512 as *const (), blake3_compress_xof_avx512 as *const ()),
        ("hash_many_avx512", crate::avx512::ffi::blake3_servil_hash_many_avx512 as *const (), blake3_hash_many_avx512 as *const ()),
    ]);
    for (name, ours, official) in pairs {
        assert_ne!(ours, official, "servil's {name} is bound to official's kernel");
    }
}

// Interesting input lengths to run tests on.
pub const TEST_CASES: &[usize] = &[
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    BLOCK_LEN - 1,
    BLOCK_LEN,
    BLOCK_LEN + 1,
    2 * BLOCK_LEN - 1,
    2 * BLOCK_LEN,
    2 * BLOCK_LEN + 1,
    CHUNK_LEN - 1,
    CHUNK_LEN,
    CHUNK_LEN + 1,
    2 * CHUNK_LEN,
    2 * CHUNK_LEN + 1,
    3 * CHUNK_LEN,
    3 * CHUNK_LEN + 1,
    4 * CHUNK_LEN,
    4 * CHUNK_LEN + 1,
    5 * CHUNK_LEN,
    5 * CHUNK_LEN + 1,
    6 * CHUNK_LEN,
    6 * CHUNK_LEN + 1,
    7 * CHUNK_LEN,
    7 * CHUNK_LEN + 1,
    8 * CHUNK_LEN,
    8 * CHUNK_LEN + 1,
    16 * CHUNK_LEN - 1,
    16 * CHUNK_LEN, // AVX512's bandwidth
    16 * CHUNK_LEN + 1,
    31 * CHUNK_LEN - 1,
    31 * CHUNK_LEN, // 16 + 8 + 4 + 2 + 1
    31 * CHUNK_LEN + 1,
    100 * CHUNK_LEN, // subtrees larger than MAX_SIMD_DEGREE chunks
];

pub const TEST_CASES_MAX: usize = 100 * CHUNK_LEN;

// Paint the input with a repeating byte pattern. We use a cycle length of 251,
// because that's the largest prime number less than 256. This makes it
// unlikely to swapping any two adjacent input blocks or chunks will give the
// same answer.

/// Every platform this CPU can run, not only detect()'s:
/// the code paths of a platform narrower than detect()'s (SSE4.1's and
/// AVX2's on an AVX-512 machine) run on the machines that lack the wider
/// one, and a test on detect()'s alone never reaches them (an EPYC 9255,
/// October 22: spare_lane's partial chunk and xof_many's per-block loop
/// went untested there).
pub(crate) fn every_platform() -> Vec<crate::platform::Platform> {
    use crate::platform::Platform;
    #[allow(unused_mut)]
    let mut all = std::vec::Vec::new();
    #[cfg(target_arch = "x86_64")]
    all.extend([Platform::sse41(), Platform::avx2()].into_iter().flatten());
    #[cfg(target_arch = "x86_64")]
    all.extend(Platform::avx512());
    #[cfg(target_arch = "aarch64")]
    all.extend(Platform::neon());
    #[cfg(target_arch = "aarch64")]
    all.extend(Platform::sme2());
    #[cfg(target_arch = "riscv64")]
    all.extend([Platform::riscv(), Platform::riscv_zve32x(), Platform::riscv_zvkb()].into_iter().flatten());
    #[cfg(target_arch = "arm")]
    all.extend(Platform::cortex_m());
    all
}

/// A message of 3 whole chunks (and of 5 and 7, on 8 lanes) runs its chunks
/// on the rounded width in one pass (Ran::RoundedUp, and the widths used);
/// 2, 4 and 8 chunks take the kernel at their own width. The digests are the test vectors' either
/// way, so the decision alone can catch a mutant that drops the rounding.
#[test]
#[cfg(target_arch = "x86_64")]
fn test_whole_chunks_round_up_to_the_lanes() {
    use crate::{CHUNK_LEN, Ran};
    // The startup self-test runs inside `initialize()`, so clear the per-thread
    // counters before each measurement below. The 2-chunk message is asked
    // first, so a self-test counted again fails here on every machine.
    crate::initialize();
    let input = std::vec![0x5au8; 8 * CHUNK_LEN];
    let ran = |len: usize| {
        crate::RAN.with(|r| r.set(0));
        crate::ROUNDED_WIDTH.with(|w| w.set(0));
        std::hint::black_box(crate::convenience::hash(&input[..len]));
        (crate::RAN.with(|r| r.get()) & Ran::RoundedUp as u32 != 0, crate::ROUNDED_WIDTH.with(|w| w.get()))
    };
    assert_eq!(ran(2 * CHUNK_LEN), (false, 0), "2 whole chunks: the pair");
    assert_eq!(ran(3 * CHUNK_LEN), (true, 4), "3 whole chunks: 4 lanes, one pass");
    assert_eq!(ran(4 * CHUNK_LEN), (false, 0), "4 whole chunks: 4 lanes already");
    assert_eq!(ran(8 * CHUNK_LEN), (false, 0), "8 whole chunks: 8 lanes already");
    if crate::platform::Platform::avx2().is_some() {
        // 7 chunks on 8 lanes, then their 7 chaining values as 3 parent
        // blocks and one left over: the 3 parents on 4 lanes.
        assert_eq!(ran(7 * CHUNK_LEN), (true, 8 | 4), "7 whole chunks on AVX2: 8 lanes, one pass; their 3 parents on 4");
        assert_eq!(ran(5 * CHUNK_LEN), (true, 8), "5 whole chunks on AVX2: 8 lanes, one pass");
    }
    // 3 chunks and a partial: on SSE4.1, AVX2, and AVX-512 the partial chunk
    // takes the spare lane and nothing rounds.
    assert_eq!(ran(3 * CHUNK_LEN + 500), (false, 0), "3 whole and a partial: the spare lane's pass, never rounding");
    // AVX-512: 9 to 15 on 16 lanes; past 16, the whole group of 16 and the
    // rest rounded (19 = 16 + 3 on 4), or 32 lanes where that kernel runs.
    #[cfg(target_arch = "x86_64")]
    if crate::platform::Platform::avx512().is_some() {
        let input = std::vec![0x5au8; 19 * CHUNK_LEN];
        let ran = |len: usize| {
            crate::RAN.with(|r| r.set(0));
            crate::ROUNDED_WIDTH.with(|w| w.set(0));
            std::hint::black_box(crate::convenience::hash(&input[..len]));
            (crate::RAN.with(|r| r.get()) & Ran::RoundedUp as u32 != 0, crate::ROUNDED_WIDTH.with(|w| w.get()))
        };
        // 11 chunks on 16 lanes; their 11 chaining values as 5 parent
        // blocks and one left over: 5 parents on 8; those 6 values as 3
        // parent blocks: on 4.
        assert_eq!(ran(11 * CHUNK_LEN), (true, 16 | 8 | 4), "11 whole chunks on AVX-512: 16 lanes, their 5 parents on 8, the 3 above on 4");
        assert_eq!(ran(16 * CHUNK_LEN), (false, 0), "16 whole chunks: 16 lanes already; 8 parents on 8");
        let wide = crate::platform::wide_avx512();
        // 19 chunks: on 32 lanes where that kernel runs, else 16 as they
        // are and 3 on 4. Either way their 19 chaining values make 9 parent
        // blocks and one left over, 9 parents on 16; those 10 values make 5
        // parent blocks, on 8.
        assert_eq!(ran(19 * CHUNK_LEN), (true, if wide { 32 | 16 | 8 } else { 4 | 16 | 8 }), "19 whole chunks on AVX-512, and their parents on 16 and 8");
    }
}

/// Past the widest kernel, hash_many_rounded takes the whole groups of
/// its width and rounds the rest: 11 one-block inputs on AVX2 (widths 4
/// and 8) run as 8 and then 3 on 4 lanes, 13 as 8 and 5 on 8, 16 as two
/// groups of 8 with nothing rounded, 10 as 8 and 2 alone; every digest
/// the plain kernel's. Driven here with the platform given, so the split
/// is tested on a machine whose chunks never reach it (an i7's AVX2 gets
/// at most 8 chunks a call; AVX-512's 16 and 32 reach it in real calls).
#[test]
#[cfg(target_arch = "x86_64")]
fn test_counts_past_the_widest_kernel_split_into_groups_and_a_rounded_rest() {
    use crate::platform::Platform;
    use crate::{BLOCK_LEN, CHUNK_LEN, IV, IncrementCounter, OUT_LEN, PARENT, Ran};
    let Some(avx2) = Platform::avx2() else { return };
    let bytes: std::vec::Vec<u8> = (0..16 * BLOCK_LEN).map(|i| (i * 7 % 251) as u8).collect();
    let blocks: std::vec::Vec<&[u8; BLOCK_LEN]> = bytes.chunks_exact(BLOCK_LEN).map(|b| b.try_into().unwrap()).collect();
    for (count, widths) in [(11, 4), (13, 8), (16, 0), (10, 0), (12, 0), (9, 0), (7, 8), (3, 4)] {
        crate::RAN.with(|r| r.set(0));
        crate::ROUNDED_WIDTH.with(|w| w.set(0));
        let mut rounded = std::vec![0u8; count * OUT_LEN];
        crate::hash_many_rounded(avx2, &blocks[..count], IV, 0, IncrementCounter::No, PARENT, 0, 0, &mut rounded);
        let mut plain = std::vec![0u8; count * OUT_LEN];
        avx2.hash_many(&blocks[..count], IV, 0, IncrementCounter::No, PARENT, 0, 0, &mut plain);
        assert_eq!(rounded, plain, "{count} parents: the digests the kernel's");
        assert_eq!(crate::ROUNDED_WIDTH.with(|w| w.get()), widths, "{count} parents on AVX2: the widths rounded to");
        assert_eq!(crate::RAN.with(|r| r.get()) & Ran::RoundedUp as u32 != 0, widths != 0);
    }
    // Chunks at counters counting up split the same way, the rest's
    // counter after the groups': 11 chunks as 8 then 3 on 4.
    let input = std::vec![0x5au8; 11 * CHUNK_LEN];
    let chunks: std::vec::Vec<&[u8; CHUNK_LEN]> = input.chunks_exact(CHUNK_LEN).map(|c| c.try_into().unwrap()).collect();
    let (mut rounded, mut plain) = (std::vec![0u8; 11 * OUT_LEN], std::vec![0u8; 11 * OUT_LEN]);
    crate::ROUNDED_WIDTH.with(|w| w.set(0));
    crate::hash_many_rounded(avx2, &chunks, IV, 7, IncrementCounter::Yes, 0, crate::CHUNK_START, crate::CHUNK_END, &mut rounded);
    avx2.hash_many(&chunks, IV, 7, IncrementCounter::Yes, 0, crate::CHUNK_START, crate::CHUNK_END, &mut plain);
    assert_eq!(rounded, plain, "11 chunks from counter 7: the digests the kernel's, the rest's counter 15");
    assert_eq!(crate::ROUNDED_WIDTH.with(|w| w.get()), 4);
}

#[test]
fn test_hash_std_hash_distinguishes_values() {
    use core::hash::{Hash as CoreHash, Hasher as CoreHasher};
    struct Fold(u64);
    impl CoreHasher for Fold {
        fn finish(&self) -> u64 {
            self.0
        }
        fn write(&mut self, bytes: &[u8]) {
            for &b in bytes {
                self.0 = self.0.wrapping_mul(0x100000001b3) ^ u64::from(b);
            }
        }
    }
    let code = |h: &crate::Hash| {
        let mut f = Fold(0xcbf29ce484222325);
        h.hash(&mut f);
        f.finish()
    };
    let a = crate::Hash::from_bytes([1u8; 32]);
    let b = crate::Hash::from_bytes([2u8; 32]);
    assert_eq!(code(&a), code(&crate::Hash::from_bytes([1u8; 32])));
    assert_ne!(code(&a), code(&b), "core::hash::Hash for Hash must feed digest bytes");
}

/// The decisions between equally correct paths, exactly as their rules
/// say (BLAKE3 #219: a mutant that moves one takes the other path, whose
/// digest is the same, so only the decision itself can catch it). The
/// Platform values are decisions' inputs here, whatever this CPU runs.
#[test]
#[cfg(target_arch = "x86_64")]
fn test_the_paths_chosen_exactly() {
    use crate::platform::Platform;
    // spare_lane(platform, whole chunks, partial bytes): the lane for the
    // partial chunk. Three whole chunks in four lanes (SSE4.1 and AVX2);
    // six or seven, or five with a partial past five blocks, in eight
    // (AVX2); else none (one whole chunk is handled earlier by `pair`).
    assert_eq!(crate::ffi_partial::spare_lane(Platform::AVX2, 1, BLOCK_LEN + 1), None);
    assert_eq!(crate::ffi_partial::spare_lane(Platform::AVX2, 1, BLOCK_LEN), None);
    assert_eq!(crate::ffi_partial::spare_lane(Platform::AVX2, 1, 0), None);
    assert_eq!(crate::ffi_partial::spare_lane(Platform::AVX2, 3, 0), Some(4));
    assert_eq!(crate::ffi_partial::spare_lane(Platform::SSE41, 3, 500), Some(4));
    assert_eq!(crate::ffi_partial::spare_lane(Platform::SSE41, 1, 500), None);
    assert_eq!(crate::ffi_partial::spare_lane(Platform::AVX2, 6, 0), Some(8));
    assert_eq!(crate::ffi_partial::spare_lane(Platform::AVX2, 7, 1000), Some(8));
    assert_eq!(crate::ffi_partial::spare_lane(Platform::AVX2, 5, 5 * BLOCK_LEN + 1), Some(8));
    assert_eq!(crate::ffi_partial::spare_lane(Platform::AVX2, 5, 5 * BLOCK_LEN), None);
    assert_eq!(crate::ffi_partial::spare_lane(Platform::AVX2, 5, 0), None);
    for whole in [0, 2, 4, 8] {
        assert_eq!(crate::ffi_partial::spare_lane(Platform::AVX2, whole, 1000), None, "{whole} whole chunks");
    }
    #[cfg(target_arch = "x86_64")]
    {
        assert_eq!(crate::ffi_partial::spare_lane_for(Platform::AVX512, false, 1, BLOCK_LEN + 1), None);
        assert_eq!(crate::ffi_partial::spare_lane_for(Platform::AVX512, true, 1, BLOCK_LEN + 1), None);
        // 2 whole chunks -> 4-lane horizontal zmm (> 4 blocks so cold-cache 2304 B stays fast).
        assert_eq!(crate::ffi_partial::spare_lane_for(Platform::AVX512, true, 2, 4 * BLOCK_LEN), None);
        assert_eq!(crate::ffi_partial::spare_lane_for(Platform::AVX512, true, 2, 4 * BLOCK_LEN + 1), Some(4));
        assert_eq!(crate::ffi_partial::spare_lane_for(Platform::AVX512, false, 2, 4 * BLOCK_LEN), None);
        assert_eq!(crate::ffi_partial::spare_lane_for(Platform::AVX512, false, 2, 4 * BLOCK_LEN + 1), Some(4));
        // 3 whole chunks -> 4-lane horizontal zmm (all partials on wide Zen 5; > 1 block on Ice Lake).
        assert_eq!(crate::ffi_partial::spare_lane_for(Platform::AVX512, true, 3, 1), Some(4));
        assert_eq!(crate::ffi_partial::spare_lane_for(Platform::AVX512, false, 3, BLOCK_LEN), None);
        assert_eq!(crate::ffi_partial::spare_lane_for(Platform::AVX512, false, 3, BLOCK_LEN + 1), Some(4));
        // 4 whole chunks -> 8-lane ymm (> 13 blocks so cold-cache 4470 B stays fast).
        assert_eq!(crate::ffi_partial::spare_lane_for(Platform::AVX512, true, 4, 13 * BLOCK_LEN), None);
        assert_eq!(crate::ffi_partial::spare_lane_for(Platform::AVX512, true, 4, 13 * BLOCK_LEN + 1), Some(8));
        assert_eq!(crate::ffi_partial::spare_lane_for(Platform::AVX512, false, 4, 13 * BLOCK_LEN), None);
        assert_eq!(crate::ffi_partial::spare_lane_for(Platform::AVX512, false, 4, 13 * BLOCK_LEN + 1), Some(8));
        // 5..=7 whole chunks -> 8-lane ymm unconditionally.
        for whole in 5..=7 {
            assert_eq!(crate::ffi_partial::spare_lane_for(Platform::AVX512, false, whole, 1), Some(8));
            assert_eq!(crate::ffi_partial::spare_lane_for(Platform::AVX512, true, whole, 1), Some(8));
        }
        // 8 whole chunks -> 16-lane zmm (> 2 blocks on wide Zen 5 only).
        assert_eq!(crate::ffi_partial::spare_lane_for(Platform::AVX512, false, 8, 1023), None);
        assert_eq!(crate::ffi_partial::spare_lane_for(Platform::AVX512, true, 8, 2 * BLOCK_LEN), None);
        assert_eq!(crate::ffi_partial::spare_lane_for(Platform::AVX512, true, 8, 2 * BLOCK_LEN + 1), Some(16));
        // 9..=15 whole chunks -> 16-lane zmm (all partials on wide Zen 5; > 9 blocks on Ice Lake).
        for whole in [9, 12, 15] {
            assert_eq!(crate::ffi_partial::spare_lane_for(Platform::AVX512, true, whole, 1), Some(16));
            assert_eq!(crate::ffi_partial::spare_lane_for(Platform::AVX512, false, whole, 9 * BLOCK_LEN), None);
            assert_eq!(crate::ffi_partial::spare_lane_for(Platform::AVX512, false, whole, 9 * BLOCK_LEN + 1), Some(16));
        }
        assert_eq!(crate::ffi_partial::spare_lane_for(Platform::AVX512, true, 16, 1000), None);
    }
    // Verify `compress_chunks_parallel` dispatches `(Platform::SSE41, 4)` to
    // the 4-lane SSE4.1 partial kernel rather than falling through to 8-lane
    // AVX2 (tested directly so AVX-512 hosts exercise the SSE4.1 arm too).
    if crate::platform::sse41_detected() {
        let input = std::vec![0x3du8; 3 * CHUNK_LEN + 500];
        let mut out = [0u8; 4 * crate::OUT_LEN];
        crate::RAN_ENTRIES.with(|r| r.borrow_mut().clear());
        let n = crate::compress_chunks_parallel(&input, crate::IV, 0, 0, Platform::SSE41, &mut out);
        assert_eq!(n, 4);
        let sse41_entry = crate::ffi_partial::entry_sse41() as usize;
        assert!(crate::RAN_ENTRIES.with(|r| r.borrow().contains(&sse41_entry)), "SSE4.1 3+partial must run partial_sse41");
    }
    #[cfg(target_arch = "x86_64")]
    if crate::platform::avx2_detected() {
        let input = [0x5au8; 5 * crate::CHUNK_LEN + 500];
        let mut out = [0u8; 6 * crate::OUT_LEN];
        crate::RAN_ENTRIES.with(|r| r.borrow_mut().clear());
        let n = crate::compress_chunks_parallel(&input, crate::IV, 0, 0, Platform::AVX2, &mut out);
        assert_eq!(n, 6);
        let avx2_entry = crate::ffi_partial::entry_avx2() as usize;
        assert!(crate::RAN_ENTRIES.with(|r| r.borrow().contains(&avx2_entry)), "AVX2 5+partial must run partial_avx2");
    }
    #[cfg(target_arch = "x86_64")]
    if crate::platform::avx512_detected() {
        let [(_, p4), (_, p8), (_, p16)] = crate::ffi_partial::entries_avx512();
        let all_partial = [crate::ffi_partial::entry_sse41() as usize, crate::ffi_partial::entry_avx2() as usize, p4 as usize, p8 as usize, p16 as usize];
        for (len, expect_cvs, expect_entry) in
            [(2304usize, 3usize, None), (2305, 3, Some(p4 as usize)), (4470, 5, None), (4928, 5, None), (4929, 5, Some(p8 as usize))]
        {
            let input = std::vec![0x5au8; len];
            let mut out = [0u8; 8 * crate::OUT_LEN];
            crate::RAN_ENTRIES.with(|r| r.borrow_mut().clear());
            let n = crate::compress_chunks_parallel(&input, crate::IV, 0, 0, Platform::AVX512, &mut out);
            assert_eq!(n, expect_cvs, "AVX-512 CV count mismatch for {len} B");
            let hits: std::vec::Vec<usize> = crate::RAN_ENTRIES.with(|r| r.borrow().iter().copied().filter(|e| all_partial.contains(e)).collect());
            let want: std::vec::Vec<usize> = expect_entry.into_iter().collect();
            assert_eq!(hits, want, "AVX-512 partial entry mismatch for {len} B");
        }
    }
    // rounded_lanes(platform, whole inputs): the width that takes the count
    // in one pass where the kernels' cascade would take two or three. 3
    // on 4 lanes everywhere; 5, 6 and 7 on 8 lanes where there are 8; a
    // count the cascade already takes in one pass, or that no width
    // pays for (SSE4.1's 5 to 7, 9 and up), none.
    for (platform, count, lanes) in [
        (Platform::SSE41, 3, Some(4)),
        (Platform::AVX2, 3, Some(4)),
        (Platform::AVX2, 5, Some(8)),
        (Platform::AVX2, 6, Some(8)),
        (Platform::AVX2, 7, Some(8)),
        (Platform::SSE41, 5, None),
        (Platform::SSE41, 7, None),
        (Platform::AVX2, 1, None),
        (Platform::AVX2, 2, None),
        (Platform::AVX2, 4, None),
        (Platform::AVX2, 8, None),
        (Platform::AVX2, 9, None),
    ] {
        assert_eq!(crate::rounded_lanes(platform, count), lanes, "{platform:?}, {count} inputs");
    }
    #[cfg(target_arch = "x86_64")]
    {
        assert_eq!(crate::rounded_lanes(Platform::AVX512, 3), Some(4));
        assert_eq!(crate::rounded_lanes(Platform::AVX512, 7), Some(8));
        assert_eq!(crate::rounded_lanes(Platform::AVX512, 9), Some(16), "9 to 15 on 16 lanes (Sam's EPYC, 9700X and Xeon)");
        assert_eq!(crate::rounded_lanes(Platform::AVX512, 15), Some(16));
        assert_eq!(crate::rounded_lanes(Platform::AVX512, 16), None);
        // 17 to 31: 32 lanes where the 32-input kernel runs, else the
        // groups of 16 and the rest (hash_many_rounded's split).
        let wide = crate::platform::wide_avx512();
        assert_eq!(crate::rounded_lanes(Platform::AVX512, 19), if wide { Some(32) } else { None });
    }
    // Counts past the widest kernel split: the whole groups of its width
    // first, then the rest by the same rule (AVX2: 11 = 8 + 3 on 4).
    assert_eq!(crate::lane_widths(Platform::AVX2), &[4, 8]);
    assert_eq!(crate::lane_widths(Platform::SSE41), &[4]);
    // pair::takes(platform, len): a whole chunk and a partial one of two
    // blocks or more, on AVX2 or AVX-512.
    for (len, takes) in
        [(CHUNK_LEN + BLOCK_LEN, false), (CHUNK_LEN + BLOCK_LEN + 1, true), (1500, true), (2 * CHUNK_LEN - 1, true), (2 * CHUNK_LEN, false), (CHUNK_LEN, false)]
    {
        assert_eq!(crate::pair::takes(Platform::AVX2, len), takes, "AVX2, {len} B");
        assert!(!crate::pair::takes(Platform::SSE41, len), "SSE4.1, {len} B");
    }
    assert!(crate::pair::takes_platform(Platform::AVX2));
    assert!(!crate::pair::takes_platform(Platform::SSE41));
    #[cfg(target_arch = "x86_64")]
    assert!(crate::pair::takes_platform(Platform::AVX512) && crate::pair::takes(Platform::AVX512, 1500));
}

/// compress_chunks_parallel on every platform the CPU runs, against fixed
/// values (official BLAKE3's chunk chaining values): every count of whole
/// chunks it takes, with no partial chunk and with partial ones on each
/// side of the thresholds spare_lane and pair choose by.
#[test]
fn test_compress_chunks_parallel_every_cpu_platform() {
    use crate::platform::MAX_SIMD_DEGREE;
    let mut input = vec![0u8; MAX_SIMD_DEGREE * CHUNK_LEN];
    paint_test_input(&mut input);
    let platforms = every_platform();
    let mut golden = Golden::new("compress_chunks_parallel");
    for whole in 0..=MAX_SIMD_DEGREE {
        for partial in [0, 1, BLOCK_LEN, BLOCK_LEN + 1, 5 * BLOCK_LEN, 5 * BLOCK_LEN + 1, CHUNK_LEN - 1] {
            let len = whole * CHUNK_LEN + partial;
            if len == 0 || len > input.len() {
                continue;
            }
            for counter in [0, u32::MAX as u64] {
                let run = |platform| {
                    let mut out = vec![0u8; (MAX_SIMD_DEGREE + 1) * crate::OUT_LEN];
                    let n = crate::compress_chunks_parallel(&input[..len], crate::IV, counter, 0, platform, &mut out);
                    out.truncate(n * crate::OUT_LEN);
                    out
                };
                let first = run(platforms[0]);
                for &platform in &platforms[1..] {
                    assert!(run(platform) == first, "{platform:?}: {whole} whole chunks and {partial} bytes, counter {counter}");
                }
                golden.add(&first, || official::chunk_cvs(&input[..len], counter));
            }
        }
    }
    // The counts end at MAX_SIMD_DEGREE, so each degree's sweep has its own
    // value: 32 on x86-64, 128 on AArch64 with SME2, 16 without.
    golden.check(match MAX_SIMD_DEGREE {
        16 => 0x3c82c44666778d0f,
        32 => 0x17d8ef758412b936,
        128 => 0x3b1aa2a01ca807a4,
        d => panic!("no fixed value for MAX_SIMD_DEGREE {d}"),
    });
}

/// Platform::xof_many on every platform the CPU runs, against fixed values
/// (official BLAKE3's compress_xof, block by block): the platforms without a kernel of their
/// own take its loop over compress_xof (SSE4.1 and AVX2 on x86), which a
/// test of detect()'s platform alone leaves out on an AVX-512 machine.
#[test]
fn test_xof_many_every_cpu_platform() {
    let mut block = [0; BLOCK_LEN];
    let block_len = 42;
    paint_test_input(&mut block[..block_len]);
    let cv = [40, 41, 42, 43, 44, 45, 46, 47];
    let flags = crate::KEYED_HASH;
    let platforms = every_platform();
    let mut golden = Golden::new("xof_many_every_cpu_platform");
    for counter in [0, u32::MAX as u64, i32::MAX as u64] {
        // Past 32, the AVX-512 kernel's proved count, the calls split.
        for blocks in [1, 2, 3, 16, 17, 31, 32, 33, 64, 65, 100] {
            let run = |platform: crate::platform::Platform| {
                let mut got = vec![0u8; blocks * BLOCK_LEN];
                platform.xof_many(&cv, &block, block_len as u8, counter, flags, &mut got);
                got
            };
            let first = run(platforms[0]);
            for &platform in &platforms[1..] {
                assert!(run(platform) == first, "{platform:?}: {blocks} blocks from counter {counter}");
            }
            golden.add(&first, || (0..blocks).flat_map(|i| official::compress_xof(&cv, &block, block_len as u8, counter + i as u64, flags)).collect());
        }
    }
    golden.check(0xce209f7b4d1fa413);
}

/// The extended-output sweep of NEON's groups of four (ffi_neon_hybrid's
/// test) against its fixed fold: counters whose low word wraps inside a
/// group, flag sets every mode uses, short and full blocks, lengths that
/// leave blocks past the groups (which `xof` leaves untouched). `xof` fills
/// `out`'s whole groups of four blocks and returns the bytes filled. Every
/// machine runs it (x86-64 on its own kernels), so the constant is
/// generated and checked on any of them.
pub(crate) fn xof_groups_sweep(xof: &mut dyn FnMut(&crate::CVWords, &[u8; BLOCK_LEN], u8, u64, u8, &mut [u8]) -> usize) {
    let cv: crate::CVWords = core::array::from_fn(|i| 0x9E37_79B9u32.wrapping_mul(i as u32 + 3));
    let mut block = [0u8; BLOCK_LEN];
    paint_test_input(&mut block);
    let mut golden = Golden::new("xof_groups");
    for counter in [0u64, 7, 0xFFFF_FFFE, 0x1_FFFF_FFFE] {
        for (block_len, flags) in [(64u8, crate::ROOT), (21, crate::ROOT | crate::CHUNK_END), (0, crate::ROOT | crate::KEYED_HASH | crate::PARENT)] {
            for blocks in [4usize, 5, 8, 11, 12, 16, 20] {
                let mut out = std::vec![0u8; blocks * BLOCK_LEN];
                let done = xof(&cv, &block, block_len, counter, flags, &mut out);
                assert_eq!(done, blocks / 4 * 4 * BLOCK_LEN);
                assert!(out[done..].iter().all(|&b| b == 0), "nothing past the groups");
                golden.add(&out[..done], || {
                    (0..done / BLOCK_LEN).flat_map(|i| official::compress_xof(&cv, &block, block_len, counter.wrapping_add(i as u64), flags)).collect()
                });
            }
        }
    }
    golden.check(0x7fb1a8bd9825109c);
}

/// The groups' sweep on x86-64's kernels, so the constant is checked here.
#[test]
#[cfg(target_arch = "x86_64")]
fn test_xof_groups_sweep_on_this_cpu() {
    xof_groups_sweep(&mut |cv, block, block_len, counter, flags, out| {
        let done = out.len() / (4 * BLOCK_LEN) * 4 * BLOCK_LEN;
        crate::platform::Platform::detect().xof_many(cv, block, block_len, counter, flags, &mut out[..done]);
        done
    });
}

/// Direct causal witness for `avx2::xof_many` (`blake3_servil_xof_many_avx2`):
/// fails to compile on `BASE` (where `avx2::xof_many` did not exist) and
/// verifies exact 64-bit counter wraparound + 0..=17 block tails on `HEAD`.
#[test]
#[cfg(target_arch = "x86_64")]
fn test_avx2_xof_many_api() {
    if !crate::platform::avx2_detected() {
        return;
    }
    test_xof_many_fn(crate::avx2::xof_many);
    let cv = [0x1122_3344u32, 0x5566_7788, 0x99aa_bbcc, 0xddee_ff00, 0x0123_4567, 0x89ab_cdef, 0xfedc_ba98, 0x7654_3210];
    let mut block = [0u8; BLOCK_LEN];
    paint_test_input(&mut block);
    for counter in [0u64, u64::from(u32::MAX) - 3, u64::MAX - 3] {
        for blocks in 0..=17usize {
            let mut got = std::vec![0u8; blocks * BLOCK_LEN];
            // Sound: `avx2_detected()` checked above.
            unsafe { crate::avx2::xof_many(&cv, &block, 37, counter, crate::ROOT | crate::KEYED_HASH, &mut got) };
            for i in 0..blocks {
                let want = official::compress_xof(&cv, &block, 37, counter.wrapping_add(i as u64), crate::ROOT | crate::KEYED_HASH);
                assert_eq!(&got[i * BLOCK_LEN..(i + 1) * BLOCK_LEN], &want);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
type XofManyFunction = unsafe fn(cv: &crate::CVWords, block: &[u8; BLOCK_LEN], block_len: u8, counter: u64, flags: u8, out: &mut [u8]);

/// An extended-output kernel (AVX-512's) against SSE4.1's.
#[cfg(target_arch = "x86_64")]
pub fn test_xof_many_fn(xof_many_function: XofManyFunction) {
    let mut block = [0; BLOCK_LEN];
    let block_len = 42;
    crate::test::paint_test_input(&mut block[..block_len]);
    let cv = [40, 41, 42, 43, 44, 45, 46, 47];
    let flags = crate::KEYED_HASH;

    // Test a few different initial counter values.
    // - 0: The base case.
    // - u32::MAX: The low word of the counter overflows for all inputs except the first.
    // - i32::MAX: *No* overflow. But carry bugs in tricky SIMD code can screw this up, if you XOR
    //   when you're supposed to ANDNOT...
    // Against SSE4.1's extended output (every x86-64 CPU this runs on has
    // it; the sweeps above hold SSE4.1 to fixed values).
    let initial_counters = [0, u32::MAX as u64, i32::MAX as u64];
    for counter in initial_counters {
        // 31 (16 + 8 + 4 + 2 + 1) outputs
        const OUTPUT_SIZE: usize = 31 * BLOCK_LEN;
        let mut want = [0u8; OUTPUT_SIZE];
        crate::platform::Platform::SSE41.xof_many(&cv, &block, block_len as u8, counter, flags, &mut want);
        let mut test_out = [0u8; OUTPUT_SIZE];
        unsafe {
            xof_many_function(&cv, &block, block_len as u8, counter, flags, &mut test_out);
        }
        assert_eq!(want, test_out, "counter {counter}");
    }

    // Test that xof_many doesn't write more blocks than requested. Note that the current assembly
    // implementation always outputs at least one block, so we don't test the zero case.
    for block_count in 1..=32 {
        let mut array = [0; BLOCK_LEN * 33];
        let output_start = 17;
        let output_len = block_count * BLOCK_LEN;
        let output_end = output_start + output_len;
        let output = &mut array[output_start..output_end];
        unsafe {
            xof_many_function(&cv, &block, block_len as u8, 0, flags, output);
        }
        for i in 0..array.len() {
            if i < output_start || output_end <= i {
                assert_eq!(0, array[i], "index {i}");
            }
        }
    }
}

/// A reader cloned mid-output carries on as the original does, from the
/// same position, each then independent; an empty fill reads nothing and
/// moves nothing (BLAKE3 #238: no test cloned a reader or filled nothing).
#[test]
fn test_xof_clone_and_empty_fill() {
    let mut golden = Golden::new("xof_clone_and_empty_fill");
    let mut whole = [0; 400];
    let mut hasher = crate::Hasher::new(crate::Mode::Plain, None);
    hasher.update(b"foo");
    hasher.clone().finalize_xof().fill(&mut whole);
    golden.add(&whole, || official::xof(crate::Mode::Plain, b"foo", 0, 400));

    let mut reader = hasher.finalize_xof();
    let mut head = [0; 100];
    reader.fill(&mut head);
    let mut copy = reader.clone();
    assert_eq!(copy.position(), 100);
    let (mut a, mut b) = ([0; 150], [0; 150]);
    reader.fill(&mut a);
    copy.fill(&mut b);
    assert_eq!(a, b);
    assert_eq!(&whole[100..250], &a[..]);
    // Each its own afterwards.
    reader.fill(&mut a[..10]);
    assert_eq!((reader.position(), copy.position()), (260, 250));

    reader.fill(&mut []);
    assert_eq!(reader.position(), 260, "an empty fill moves nothing");
    let mut rest = [0; 140];
    reader.fill(&mut rest);
    assert_eq!(&whole[260..], &rest[..]);
    golden.check(0x5bbf88ec4d96901e);
}

/// fill computes each partial output block once across sequential calls:
/// whole blocks from a boundary go to xof_many (no block alone), a new
/// tail is one block alone, a cached head and an empty fill none. The guards
/// that keep it so are speed alone (the bytes are right either way), so
/// the count is what catches a mutant of them (BLAKE3 #219, #238).
#[test]
fn test_fill_computes_each_block_once() {
    let blocks = |call: &mut dyn FnMut()| {
        crate::COUNTED.with(|c| c[crate::Counted::RootBlock as usize].set(0));
        call();
        crate::COUNTED.with(|c| c[crate::Counted::RootBlock as usize].get())
    };
    let mut hasher = crate::Hasher::new(crate::Mode::Plain, None);
    hasher.update(b"foo");
    let mut reader = hasher.finalize_xof();
    let mut buf = [0u8; 300];
    assert_eq!(blocks(&mut || reader.fill(&mut buf[..128])), 0, "two whole blocks from the boundary: xof_many alone");
    assert_eq!(blocks(&mut || reader.fill(&mut [])), 0, "an empty fill computes nothing");
    assert_eq!(blocks(&mut || reader.fill(&mut buf[..100])), 1, "a block and 36 bytes: the tail block alone");
    assert_eq!(blocks(&mut || reader.fill(&mut buf[..28])), 0, "the rest of that block is cached");
    assert_eq!(blocks(&mut || reader.fill(&mut buf[..64])), 0, "one whole block from the boundary: xof_many");
    assert_eq!(blocks(&mut || reader.fill(&mut buf[..10])), 1, "10 bytes into a block");
    assert_eq!(blocks(&mut || reader.fill(&mut buf[..200])), 1, "54 cached bytes to the boundary, two whole blocks, then one new tail block");
    assert_eq!(reader.position(), 128 + 100 + 28 + 64 + 10 + 200);
}

/// Sequential short reads share the current block; seeks invalidate it,
/// and cloning a reader preserves both its position and its cached bytes.
#[test]
fn test_xof_partial_block_cache_seeks_and_clones() {
    for platform in every_platform() {
        let key = [0x42u8; 32];
        for mode in [crate::Mode::Plain, crate::Mode::Keyed(&key), crate::Mode::DeriveKey("partial XOF block cache")] {
            let mut hasher = crate::Hasher::new(mode, None);
            hasher.set_platform_for_test(platform);
            assert_eq!(hasher.platform(), platform);
            hasher.update(b"the cached output belongs to its counter and mode");
            let expected = official::xof(mode, b"the cached output belongs to its counter and mode", 0, 256);
            let mut reader = hasher.finalize_xof();
            crate::COUNTED.with(|c| c[crate::Counted::RootBlock as usize].set(0));
            let mut got = [0u8; 33];
            for byte in &mut got {
                reader.fill(&mut []);
                reader.fill(core::slice::from_mut(byte));
            }
            assert_eq!(got.as_slice(), &expected[..33]);
            assert_eq!(crate::COUNTED.with(|c| c[crate::Counted::RootBlock as usize].get()), 1, "one cached block: {platform:?}");
            let mut copy = reader.clone();
            let mut tail = [0u8; 31];
            copy.fill(&mut tail);
            assert_eq!(tail.as_slice(), &expected[33..64]);
            assert_eq!(copy.position(), 64);
            assert_eq!(reader.position(), 33);
            assert_eq!(crate::COUNTED.with(|c| c[crate::Counted::RootBlock as usize].get()), 1, "clone reuses its copied block");
            for position in [77, 13, 64, 129, 13] {
                reader.set_position(position);
                let mut bytes = [0u8; 17];
                reader.fill(&mut bytes);
                assert_eq!(bytes.as_slice(), &expected[position as usize..position as usize + bytes.len()]);
                assert_eq!(reader.position(), position + bytes.len() as u64);
            }
        }
    }
}

/// `pair::hash_many_blocks` on every x86-64 platform this build has: AVX-512,
/// AVX2, and SSE4.1 assembly. Block counts of 1, 2, 3 and 16 (a whole chunk),
/// one to five inputs, counters incremented or not, the chunk flags at start and end.
#[test]
#[cfg(target_arch = "x86_64")]
fn test_pair_hash_many_blocks_every_platform() {
    use crate::{CHUNK_END, CHUNK_START, IV};
    fn case<const N: usize>(golden: &mut Golden, input: &[u8]) {
        let blocks = N / crate::BLOCK_LEN;
        for count in 1..=5usize {
            for increment in [false, true] {
                if increment && !crate::proved_increment(blocks, count, 8) {
                    continue; // outside the proofs: the assembly's wrappers stop it (#45)
                }
                let inputs: Vec<&[u8; N]> = (0..count).map(|i| input[i * 61..][..N].try_into().unwrap()).collect();
                let ptrs: Vec<*const u8> = inputs.iter().map(|x| x.as_ptr()).collect();
                let mut first: Option<Vec<u8>> = None;
                for platform in every_platform() {
                    let mut out = std::vec![0u8; count * crate::OUT_LEN];
                    // Sound: each pointer reaches N bytes, `blocks` blocks; every_platform's CPUs are this one's.
                    unsafe { crate::pair::hash_many_blocks(platform, &ptrs, blocks, IV, 7, increment, 0, CHUNK_START, CHUNK_END, &mut out) };
                    match &first {
                        None => first = Some(out),
                        Some(f) => assert_eq!(
                            &out,
                            f,
                            "{} against {}: {blocks} blocks, {count} inputs, increment {increment}",
                            platform.name(),
                            every_platform()[0].name()
                        ),
                    }
                }
                let first = first.expect("a platform");
                golden.add(&first, || {
                    let mut o = std::vec![0u8; count * crate::OUT_LEN];
                    official::hash_many(&inputs, IV, 7, increment, 0, CHUNK_START, CHUNK_END, &mut o);
                    o
                });
            }
        }
    }
    let input: Vec<u8> = (0..5 * 61 + crate::CHUNK_LEN).map(|i| (i * 37 + i / 251) as u8).collect();
    let mut golden = Golden::new("pair_hash_many_blocks");
    case::<{ crate::BLOCK_LEN }>(&mut golden, &input);
    case::<{ 2 * crate::BLOCK_LEN }>(&mut golden, &input);
    case::<{ 3 * crate::BLOCK_LEN }>(&mut golden, &input);
    case::<{ crate::CHUNK_LEN }>(&mut golden, &input);
    golden.check(0x15ca74c29babe4ed); // incrementing only where proved (#45)
}

#[test]
fn test_xof_seek() {
    let mut out = [0; 533];
    let mut hasher = crate::Hasher::new(crate::Mode::Plain, None);
    hasher.update(b"foo");
    hasher.clone().finalize_xof().fill(&mut out);
    assert_eq!(hasher.clone().finalize().as_bytes(), &out[0..32]);

    let mut reader = hasher.clone().finalize_xof();
    reader.set_position(303);
    let mut out2 = [0; 102];
    reader.fill(&mut out2);
    assert_eq!(&out[303..][..102], &out2[..]);
    assert_eq!(reader.position(), 303 + 102);
    reader.set_position(u64::MAX);
    assert_eq!(std::format!("{reader:?}"), "OutputReader { position: 18446744073709551615 }");
}

/// The output's last bytes are read, and none past them: the position
/// stays at the end, where it wrapped to 0 before (BLAKE3 #423).
#[test]
fn test_xof_ends_at_its_last_byte() {
    crate::initialize();
    let mut hasher = crate::Hasher::new(crate::Mode::Plain, None);
    hasher.update(b"foo");
    let mut reader = hasher.finalize_xof();
    // The last 70 bytes: a block's end and the last, partial block.
    reader.set_position(u64::MAX - 70);
    let mut last = [0u8; 70];
    reader.fill(&mut last);
    assert_eq!(reader.position(), u64::MAX);
    reader.fill(&mut []);
    // The same bytes in two reads that meet inside them.
    reader.set_position(u64::MAX - 70);
    let mut again = [0u8; 70];
    let (a, b) = again.split_at_mut(33);
    reader.fill(a);
    reader.fill(b);
    assert_eq!(last, again);
    assert_eq!(reader.position(), u64::MAX);
}

#[test]
#[should_panic(expected = "BLAKE3's output ends at 2^64 - 1 bytes")]
fn test_xof_fill_past_its_end_panics() {
    crate::initialize();
    let mut reader = crate::Hasher::new(crate::Mode::Plain, None).finalize_xof();
    reader.set_position(u64::MAX - 5);
    reader.fill(&mut [0u8; 6]);
}

#[test]
fn test_reset() {
    let mut hasher = crate::Hasher::new(crate::Mode::Plain, None);
    hasher.update(&[42; 3 * CHUNK_LEN + 7]);
    hasher.reset();
    hasher.update(&[42; CHUNK_LEN + 3]);
    assert_eq!(hasher.finalize(), crate::convenience::hash(&[42; CHUNK_LEN + 3]));

    let key = &[99; crate::KEY_LEN];
    let mut keyed_hasher = crate::Hasher::new(crate::Mode::Keyed(key), None);
    keyed_hasher.update(&[42; 3 * CHUNK_LEN + 7]);
    keyed_hasher.reset();
    keyed_hasher.update(&[42; CHUNK_LEN + 3]);
    assert_eq!(keyed_hasher.finalize(), crate::convenience::hash_with(crate::Mode::Keyed(key), &[42; CHUNK_LEN + 3]),);

    let context = "BLAKE3 2020-02-12 10:20:58 reset test";
    let mut kdf = crate::Hasher::new(crate::Mode::DeriveKey(context), None);
    kdf.update(&[42; 3 * CHUNK_LEN + 7]);
    kdf.reset();
    kdf.update(&[42; CHUNK_LEN + 3]);
    let expected = *crate::convenience::hash_with(crate::Mode::DeriveKey(context), &[42; CHUNK_LEN + 3]).as_bytes();
    assert_eq!(kdf.finalize(), expected);

    // A reset after the stack holds values (past the stage, which keeps
    // short updates from the core): the stack empty again.
    let long = std::vec![42u8; 5 * crate::STAGE_LEN + 7];
    let mut hasher = crate::Hasher::new(crate::Mode::Plain, None);
    hasher.update(&long);
    hasher.reset();
    hasher.update(&long[..CHUNK_LEN + 3]);
    assert_eq!(hasher.finalize(), crate::convenience::hash(&[42; CHUNK_LEN + 3]));
}

#[test]
fn test_hex_encoding_decoding() {
    let digest_str = "04e0bb39f30b1a3feb89f536c93be15055482df748674b00d26e5a75777702e9";
    let mut hasher = crate::Hasher::new(crate::Mode::Plain, None);
    hasher.update(b"foo");
    let digest = hasher.finalize();
    assert_eq!(digest.to_hex().as_str(), digest_str);
    assert_eq!(digest.to_string(), digest_str);

    // Test round trip
    let digest = crate::Hash::from_hex(digest_str).unwrap();
    assert_eq!(digest.to_hex().as_str(), digest_str);

    // Test uppercase
    let digest = crate::Hash::from_hex(digest_str.to_uppercase()).unwrap();
    assert_eq!(digest.to_hex().as_str(), digest_str);

    // Test string parsing via FromStr
    let digest: crate::Hash = digest_str.parse().unwrap();
    assert_eq!(digest.to_hex().as_str(), digest_str);

    // Test errors
    let bad_len = "04e0bb39f30b1";
    let _result = crate::Hash::from_hex(bad_len).unwrap_err();
    assert_eq!(_result.to_string(), "expected 64 hex bytes, received 13");

    let bad_char = "Z4e0bb39f30b1a3feb89f536c93be15055482df748674b00d26e5a75777702e9";
    let _result = crate::Hash::from_hex(bad_char).unwrap_err();
    assert_eq!(_result.to_string(), "invalid hex character: 'Z'");

    let _result = crate::Hash::from_hex([128; 64]).unwrap_err();
    assert_eq!(_result.to_string(), "invalid hex character: 0x80");
}

/// to_hex and from_hex compute each character by arithmetic (no table
/// indexed by the hash, no branch on it: BLAKE3 #370), so they are held
/// to the table and the match they replace, over every byte value: each
/// byte in each position of the hash encodes as the table says and
/// decodes back; each character, in either position of a pair, decodes
/// as the match says or is refused, and the error names the first
/// refused character.
#[test]
fn test_hex_matches_the_table_for_every_byte() {
    let table = b"0123456789abcdef";
    let value = |c: u8| match c {
        b'A'..=b'F' => Some(c - b'A' + 10),
        b'a'..=b'f' => Some(c - b'a' + 10),
        b'0'..=b'9' => Some(c - b'0'),
        _ => None,
    };
    for b in 0..=255u8 {
        for position in [0, 1, 17, 31] {
            let mut bytes = [0x5au8; 32];
            bytes[position] = b;
            let hex = crate::Hash::from_bytes(bytes).to_hex();
            let want: std::vec::Vec<u8> = bytes.iter().flat_map(|&x| [table[(x >> 4) as usize], table[(x & 0xf) as usize]]).collect();
            assert_eq!(hex.as_bytes(), &want[..], "byte {b:#04x} at {position}");
            assert_eq!(*crate::Hash::from_hex(hex.as_bytes()).unwrap().as_bytes(), bytes, "byte {b:#04x} at {position}, back");
        }
    }
    for c in 0..=255u8 {
        for at in [0usize, 1, 34, 63] {
            let mut text = [b'7'; 64];
            text[at] = c;
            let got = crate::Hash::from_hex(text);
            match value(c) {
                Some(v) => {
                    let mut want = [0x77u8; 32];
                    want[at / 2] = if at % 2 == 0 { v << 4 | 7 } else { 7 << 4 | v };
                    assert_eq!(*got.expect("a hex character").as_bytes(), want, "character {c:#04x} at {at}");
                }
                None => {
                    let message = std::format!("{}", got.expect_err("no hex character"));
                    let named = if c < 128 { std::format!("{:?}", c as char) } else { std::format!("0x{c:x}") };
                    assert_eq!(message, std::format!("invalid hex character: {named}"), "character {c:#04x} at {at}");
                }
            }
        }
    }
    // Two refused characters: the error names the first.
    let mut text = [b'0'; 64];
    text[40] = b'g';
    text[9] = b'-';
    assert_eq!(std::format!("{}", crate::Hash::from_hex(text).unwrap_err()), "invalid hex character: '-'");
}

#[test]
fn test_hash_conversions() {
    let bytes1 = [42; 32];
    let hash1: crate::Hash = bytes1.into();
    let bytes2: [u8; 32] = hash1.into();
    assert_eq!(bytes1, bytes2);

    let bytes3 = *hash1.as_bytes();
    assert_eq!(bytes1, bytes3);

    let hash2 = crate::Hash::from_bytes(bytes1);
    assert_eq!(hash1, hash2);

    let hex = hash1.to_hex();
    let hash3 = crate::Hash::from_hex(hex.as_bytes()).unwrap();
    assert_eq!(hash1, hash3);

    let slice1: &[u8] = bytes1.as_slice();
    let hash4 = crate::Hash::from_slice(slice1).expect("correct length");
    assert_eq!(hash1, hash4);

    let slice2 = hash1.as_slice();
    assert_eq!(slice1, slice2);

    assert!(crate::Hash::from_slice(&[]).is_err());
    assert!(crate::Hash::from_slice(&[42]).is_err());
    assert!(crate::Hash::from_slice([42; 31].as_slice()).is_err());
    assert!(crate::Hash::from_slice([42; 33].as_slice()).is_err());
    assert!(crate::Hash::from_slice([42; 100].as_slice()).is_err());
}

#[test]
const fn test_hash_const_conversions() {
    let bytes = [42; 32];
    let hash = crate::Hash::from_bytes(bytes);
    _ = hash.as_bytes();
}

/// ChunkState.buf and Output.block are 64-byte aligned, so that wide vector
/// stores into them (memcpy's among them) forward to the loads after them
/// whatever the stack's layout: a measured speed property (the comment on
/// Output in hasher.rs; https://github.com/BLAKE3-team/BLAKE3/pull/582)
/// that no mutant models and the speed gate, AArch64's alone, does not see.
#[test]
fn test_block_buffer_alignment() {
    assert_eq!(64, core::mem::align_of::<crate::Output>());
    assert_eq!(0, core::mem::offset_of!(crate::Output, block));
    assert_eq!(64, core::mem::align_of::<crate::ChunkState>());
    // ChunkState.buf offset == 0 is asserted at compile time in src/hasher.rs.
}

// BLAKE3-Servil's unsafe paths on small inputs: the batch tables and padded
// lanes of many.rs, and the pool's jobs from concurrent callers. Each
// against crate::convenience::hash().
mod unsafe_paths {
    use crate::*;

    fn input(len: usize, seed: u8) -> Vec<u8> {
        (0..len).map(|i| (i as u32).wrapping_mul(0x9E37_79B1).to_le_bytes()[3] ^ seed).collect()
    }

    #[test]
    fn test_batches_small() {
        for len in [0, 1, 64, 100, 128, 192, 1024, 1088, 2048, 3000] {
            for count in [0, 1, 2, 3, 4, 5, 9, 17] {
                let slot = crate::many::slot_len(len);
                let mut data = input(slot * count, len as u8);
                for message in data.chunks_exact_mut(slot) {
                    message[len..].fill(0);
                }
                let mut out = vec![[0u8; OUT_LEN]; count];
                crate::throughput::hash_many(Mode::Plain, &crate::throughput::Batch::in_place(&crate::test::blocks(&data), len), &mut out);
                for (i, digest) in out.iter().enumerate() {
                    assert_eq!(*digest, *crate::convenience::hash(&data[i * slot..][..len]).as_bytes(), "{count} x {len} B, message {i}");
                }
            }
        }
    }
}

// Every kernel's reads and writes against guard pages: inputs placed to end
// exactly where an inaccessible page begins (and, again, to start right
// after one), outputs likewise, so a kernel that reads or writes one byte
// outside its buffers stops the test with a fault. The assembly kernels'
// accesses are invisible to the sanitizers; these are not.
pub(crate) mod guard_pages {
    use crate::*;

    use crate::test::guard::*;

    /// The one-chunk root kernels with the input flush against an
    /// inaccessible page, after it and before it: whole blocks are read in
    /// place, so a kernel that read a byte outside them would fault here.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn test_chunk_root_against_a_guard_page() {
        let mut variants = Vec::new();
        if let Some(p) = platform::Platform::sse41() {
            variants.push(p);
        }
        #[cfg(target_arch = "x86_64")]
        if let Some(p) = platform::Platform::avx512() {
            variants.push(p);
        }
        let mut golden = crate::test::Golden::new("chunk_root_against_a_guard_page");
        for at_end in [true, false] {
            for len in [0, 1, 63, 64, 65, 127, 128, 960, 1023, 1024] {
                let mut g = filled(len, at_end);
                let input = g.bytes();
                let first = crate::chunk_root::chunk_root(variants[0], input, IV, 0);
                for &platform in &variants[1..] {
                    assert_eq!(crate::chunk_root::chunk_root(platform, input, IV, 0), first, "platform={platform:?} len={len} at_end={at_end}");
                }
                golden.add(&first, || crate::test::official::hash(crate::Mode::Plain, input).to_vec());
            }
        }
        golden.check(0x5372bd18346a3525);
    }

    /// A final block of every length, and a Hasher's first update of a
    /// block or less, with the input flush against an inaccessible page,
    /// after it and before it: the padded block is built from loads that
    /// overlap inside the input's bytes (chunk_root::pad_block), and one
    /// that reached a byte outside them would fault here.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn test_a_padded_block_is_read_inside_its_bytes() {
        crate::initialize();
        let key = [0x33; 32];
        for at_end in [true, false] {
            for len in 0..=200 {
                let mut g = filled(len, at_end);
                let input = g.bytes();
                for mode in [crate::Mode::Plain, crate::Mode::Keyed(&key)] {
                    let want = crate::test::official::hash(mode, input);
                    assert_eq!(*crate::convenience::hash_with(mode, input).as_bytes(), want, "one call, len={len} at_end={at_end}");
                    let mut hasher = crate::convenience::Hasher::new(mode, None);
                    hasher.update(input);
                    assert_eq!(*hasher.finalize().as_bytes(), want, "a Hasher, len={len} at_end={at_end}");
                }
            }
        }
    }

    /// SME2's entry for blocks that lie in one buffer
    /// (`sme2::hash_block_run`), the run flush against an inaccessible
    /// page, after it and before it, and its values' places likewise: the
    /// parent kernel reads a group of sixteen blocks through the run's
    /// own pointer, and a byte read or written outside either buffer
    /// faults here. 0 to 49 blocks: none, fewer than a group, whole
    /// groups, and every count left over after one group and after two
    /// (the NEON kernels up to twelve, the overlapping last group from
    /// thirteen), then three groups and one block more. In two modes,
    /// each value official BLAKE3's (its portable kernel).
    ///
    /// Each case also with one place more than the run has blocks, which
    /// the call leaves as it found it (`compress_parents_parallel` hands
    /// over its caller's whole buffer, which is longer than its parents'
    /// values), and with the run and the places one byte off their pages'
    /// start, aligned to nothing. Each case's kernels are read from the
    /// tests' record: the parent kernel for sixteen blocks and more, the
    /// NEON kernels for fewer than sixteen in all and for 1 to 12 left
    /// over after a group, and no NEON kernel from 13 left over (no
    /// mutant is made in an unsafe function, so this holds the threshold).
    #[test]
    #[cfg(target_arch = "aarch64")]
    fn test_a_run_of_blocks_against_a_guard_page() {
        if platform::Platform::sme2().is_none() {
            return;
        }
        let keyed: CVWords = [7, 6, 5, 4, 3, 2, 1, 0];
        let parents = crate::sme2::ffi::blake3_servil_sme2_hash16_parents_512 as *const () as usize;
        for (key, flags) in [(IV, PARENT), (&keyed, KEYED_HASH | CHUNK_START | CHUNK_END | ROOT)] {
            for count in 0..=49usize {
                for (at_end, spare, skew) in [(true, 0, 0), (false, 0, 0), (true, 1, 0), (false, 1, 0), (false, 0, 1)] {
                    let mut pages = filled(count * BLOCK_LEN + skew, at_end);
                    let run: &[u8] = &pages.bytes()[skew..];
                    let mut places = Guarded::new((count + spare) * OUT_LEN + skew, at_end);
                    let got: &mut [u8] = &mut places.bytes()[skew..];
                    got[count * OUT_LEN..].fill(0xee);
                    crate::RAN_ENTRIES.with(|r| r.borrow_mut().clear());
                    // Sound: SME2 was found above, and NEON is wherever it is.
                    unsafe { crate::sme2::hash_block_run(run, key, flags, got) };
                    let ran = crate::RAN_ENTRIES.with(|r| r.borrow().clone());
                    let table: Vec<&[u8; BLOCK_LEN]> = run.as_chunks::<BLOCK_LEN>().0.iter().collect();
                    let mut want = vec![0u8; count * OUT_LEN];
                    crate::test::official::hash_many::<BLOCK_LEN>(&table, key, 0, false, flags, 0, 0, &mut want);
                    let case = format!(
                        "{count} blocks, flags {flags:#x}, flush against the page after: {at_end}, spare places: {spare}, off the page's start: {skew}"
                    );
                    assert!(got[..count * OUT_LEN] == want[..], "{case}");
                    assert!(got[count * OUT_LEN..].iter().all(|&byte| byte == 0xee), "a place past the run's values was written: {case}");
                    let left = count % crate::sme2::GROUP;
                    assert_eq!(ran.contains(&parents), count >= crate::sme2::GROUP, "the parent kernel: {case}");
                    assert_eq!(ran.iter().any(|&entry| entry != parents), left > 0 && (count < crate::sme2::GROUP || left < 13), "a NEON kernel: {case}");
                }
            }
        }
    }

    /// SME2's `hash_many` given a table of one-block inputs, each a borrow
    /// of its own (here each block in an allocation of its own): whole
    /// groups are copied into one buffer for the parent kernel, eight
    /// groups to a buffer; the last sixteen go as one more group from 13
    /// left over; fewer go to the NEON kernels. The callers that hold
    /// their blocks in one buffer hand it to `hash_block_run`, so a table
    /// comes from a caller whose inputs are separate borrows
    /// (`many::try_whole_group`), of TABLE inputs at the most: eight
    /// groups, one buffer. 0 to 49 inputs, then the counts around eight
    /// groups, and around nine and ten, which no caller makes and the
    /// function takes (a second buffer). In two modes, each value
    /// official BLAKE3's (its portable kernel), with one place more than
    /// the table has inputs, which the call leaves as it found it, and
    /// each case's kernels and its copy read from the tests' record as
    /// above.
    #[test]
    #[cfg(target_arch = "aarch64")]
    fn test_a_table_of_blocks_of_any_count_is_copied_for_the_parent_kernel() {
        let Some(sme2) = platform::Platform::sme2() else { return };
        const GROUP: usize = crate::sme2::GROUP;
        let keyed: CVWords = [7, 6, 5, 4, 3, 2, 1, 0];
        let parents = crate::sme2::ffi::blake3_servil_sme2_hash16_parents_512 as *const () as usize;
        let mut bytes = vec![0u8; 173 * BLOCK_LEN];
        crate::test::paint_test_input(&mut bytes);
        let blocks: Vec<Box<[u8; BLOCK_LEN]>> = bytes.as_chunks::<BLOCK_LEN>().0.iter().map(|block| Box::new(*block)).collect();
        for (key, flags) in [(IV, PARENT), (&keyed, KEYED_HASH | CHUNK_START | CHUNK_END | ROOT)] {
            for count in (0..=49usize).chain([127, 128, 129, 140, 141, 143, 144, 145, 156, 157, 160, 161, 173]) {
                let table: Vec<&[u8; BLOCK_LEN]> = blocks[..count].iter().map(|block| &**block).collect();
                let mut got = vec![0xeeu8; (count + 1) * OUT_LEN];
                crate::RAN.with(|r| r.set(0));
                crate::RAN_ENTRIES.with(|r| r.borrow_mut().clear());
                sme2.hash_many(&table, key, 0, IncrementCounter::No, flags, 0, 0, &mut got);
                let copied = crate::RAN.with(|r| r.get()) & crate::Ran::Gathered as u32 != 0;
                let ran = crate::RAN_ENTRIES.with(|r| r.borrow().clone());
                let mut want = vec![0u8; count * OUT_LEN];
                crate::test::official::hash_many::<BLOCK_LEN>(&table, key, 0, false, flags, 0, 0, &mut want);
                let case = format!("a table of {count} blocks under flags {flags:#x}");
                assert!(got[..count * OUT_LEN] == want[..], "{case}");
                assert!(got[count * OUT_LEN..].iter().all(|&byte| byte == 0xee), "the place past the table's values was written: {case}");
                let left = count % GROUP;
                assert_eq!(copied, count >= GROUP, "the copy: {case}");
                assert_eq!(ran.contains(&parents), count >= GROUP, "the parent kernel: {case}");
                assert_eq!(ran.iter().any(|&entry| entry != parents), left > 0 && (count < GROUP || left < 13), "a NEON kernel: {case}");
            }
        }
    }

    /// Every platform's `hash_many` with each input in its own pages,
    /// flush against an inaccessible page: a kernel that reads past an
    /// input's end (into what, in a contiguous buffer, would be the next
    /// input) faults here: upstream's AVX2 and AVX-512 kernels did, at two
    /// to seven inputs past the groups of eight or sixteen (they loaded a
    /// whole vector and kept its first 16 bytes). 1 to 17 inputs of 1, 2
    /// and 16 blocks, at one counter and at incrementing ones, on every
    /// kernel this CPU runs.
    #[test]
    fn test_hash_many_each_input_against_a_guard_page() {
        fn check<const N: usize>(platforms: &[platform::Platform], increment: IncrementCounter, name: &'static str, want: u64) {
            let mut golden = crate::test::Golden::new(name);
            for count in 1..=17 {
                let mut pages: Vec<Guarded> = (0..count).map(|_| filled(N, true)).collect();
                let inputs: Vec<&[u8; N]> = pages.iter_mut().map(|g| -> &[u8; N] { unsafe { &*(g.bytes().as_ptr() as *const [u8; N]) } }).collect();
                let run = |platform: platform::Platform| {
                    let mut got = vec![0u8; count * OUT_LEN];
                    platform.hash_many::<N>(&inputs, IV, 0, increment, 0, CHUNK_START, CHUNK_END, &mut got);
                    got
                };
                let first = run(platforms[0]);
                for &platform in &platforms[1..] {
                    assert!(run(platform) == first, "{platform:?}, {count} inputs of {N} bytes");
                }
                golden.add(&first, || {
                    let mut theirs = vec![0u8; count * OUT_LEN];
                    crate::test::official::hash_many::<N>(&inputs, IV, 0, matches!(increment, IncrementCounter::Yes), 0, CHUNK_START, CHUNK_END, &mut theirs);
                    theirs
                });
            }
            golden.check(want);
        }
        #[allow(unused_mut)]
        let mut platforms: Vec<platform::Platform> = Vec::new();
        #[cfg(target_arch = "x86_64")]
        platforms.extend([platform::Platform::sse41(), platform::Platform::avx2()].into_iter().flatten()); // (riscv64 extend follows; kept adjacent so the diff hunk stays anchored)
        #[cfg(target_arch = "riscv64")]
        platforms.extend([platform::Platform::riscv(), platform::Platform::riscv_zve32x(), platform::Platform::riscv_zvkb()].into_iter().flatten()); // Tier 2 (#598, #631)
        #[cfg(target_arch = "arm")]
        platforms.extend(platform::Platform::cortex_m()); // Tier 2 (#616)
        #[cfg(target_arch = "x86_64")]
        platforms.extend(platform::Platform::avx512());
        #[cfg(target_arch = "aarch64")]
        platforms.extend(platform::Platform::neon());
        #[cfg(target_arch = "aarch64")]
        platforms.extend(platform::Platform::sme2());
        // The kernels this CPU has are the ones checked: none left out.
        #[cfg(target_arch = "aarch64")]
        assert_eq!(
            platforms.iter().any(|p| matches!(p, platform::Platform::SME2)),
            platform::sme2_detected(),
            "SME2 checked where the build and the CPU have it: {platforms:?}"
        );
        #[cfg(target_arch = "x86_64")]
        {
            assert_eq!(
                platforms.iter().any(|p| matches!(p, platform::Platform::AVX2)),
                // The standard library's detection, not avx2_detected(): the
                // list comes from Platform::avx2(), that is avx2_detected(),
                // so comparing with it again would hold whatever it answered.
                std::is_x86_feature_detected!("avx2"),
                "AVX2 checked where the build and the CPU have it: {platforms:?}"
            );
            #[cfg(target_arch = "x86_64")]
            assert_eq!(
                platforms.iter().any(|p| matches!(p, platform::Platform::AVX512)),
                std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512vl"),
                "AVX-512 checked where the build and the CPU have it: {platforms:?}"
            );
        }
        check::<BLOCK_LEN>(&platforms, IncrementCounter::No, "hash_many_guard_64", 0x6127895af4d255cf);
        check::<{ 2 * BLOCK_LEN }>(&platforms, IncrementCounter::No, "hash_many_guard_128", 0xebfbfdda86c4864b);
        check::<CHUNK_LEN>(&platforms, IncrementCounter::No, "hash_many_guard_1024", 0xe3228fd868305079);
        check::<CHUNK_LEN>(&platforms, IncrementCounter::Yes, "hash_many_guard_1024_inc", 0x5fc8b871ccbb233c);
    }

    #[test]
    fn test_hash_inside_guard_pages() {
        let mut lens: Vec<usize> = (0..=2 * CHUNK_LEN + 70).collect();
        for chunks in [3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 100, 128, 256, 1024, 1025] {
            for delta in [-65i64, -64, -1, 0, 1, 63, 64, 65] {
                lens.push(((chunks * CHUNK_LEN) as i64 + delta) as usize);
            }
        }
        let mut golden = crate::test::Golden::new("hash_inside_guard_pages");
        for len in lens {
            for at_end in [true, false] {
                let mut g = filled(len, at_end);
                let data = g.bytes().to_vec();
                golden.add(crate::convenience::hash(g.bytes()).as_bytes(), || crate::test::official::hash(crate::Mode::Plain, &data).to_vec());
            }
        }
        golden.check(0x477cad8a62ac89d1);
    }

    #[test]
    fn test_hash_many_inside_guard_pages() {
        for len in [1, 63, 64, 100, 128, 192, 200, 256, 640, 1000, 1024, 1088, 2000, 2048, 3072, 4096, 4100, 8192, 15360, 15359, 16384] {
            for count in [1, 2, 3, 4, 5, 6, 7, 9, 10, 12, 15, 16, 17, 21, 24, 31, 33, 127, 128, 129] {
                for at_end in [true, false] {
                    let slot = crate::many::slot_len(len);
                    let mut input = filled(slot * count, at_end);
                    for message in input.bytes().chunks_exact_mut(slot) {
                        message[len..].fill(0);
                    }
                    let mut out = Guarded::new(count * OUT_LEN, !at_end);
                    let outputs: &mut [[u8; OUT_LEN]] = unsafe { core::slice::from_raw_parts_mut(out.bytes().as_mut_ptr() as *mut [u8; OUT_LEN], count) };
                    crate::throughput::hash_many(
                        Mode::Plain,
                        &crate::throughput::Batch::in_place(crate::throughput::Block::from_bytes(input.bytes()).expect("a page-end batch starts aligned"), len),
                        outputs,
                    );
                    let data = input.bytes().to_vec();
                    for (i, digest) in outputs.iter().enumerate() {
                        assert_eq!(*digest, *crate::convenience::hash(&data[i * slot..][..len]).as_bytes(), "{count} x {len} B, message {i}, at end {at_end}");
                    }
                }
            }
        }
    }

    /// The collection and many-message entry points, each item in its own
    /// pages flush against a guard page (then flush after one): the calls
    /// that gather items from separate places into lanes read no byte
    /// outside any item.
    #[test]
    fn test_each_item_against_a_guard_page() {
        use crate::Mode;
        let mut lens: Vec<usize> = (0..=130).collect();
        lens.extend([255, 256, 1000, 1023, 1024, 1025, 1089, 1500, 2047, 2048, 3072, 3839, 4096, 7935, 8191, 16383, 16384, 16385, 65536 + 7]);
        let mut golden = crate::test::Golden::new("each_item_against_a_guard_page");
        for count in [1, 2, 3, 4, 5, 7, 8, 9, 16, 17, 33] {
            for &len in &lens {
                for at_end in [true, false] {
                    // Each item's whole blocks flush against a page of its own:
                    // a throughput call may read to their end, no further.
                    let lens: Vec<usize> = (0..count).map(|i| len + (i % 3)).collect();
                    let guarded: Vec<Guarded> = lens.iter().map(|&l| filled(l.div_ceil(64).max(1) * 64, at_end)).collect();
                    let regions: Vec<&[u8]> = guarded.iter().map(Guarded::as_bytes).collect();
                    let items: Vec<&[u8]> = regions.iter().zip(&lens).map(|(r, &l)| &r[..l]).collect();
                    let in_blocks: Vec<(&[crate::throughput::Block], usize)> = regions
                        .iter()
                        .zip(&lens)
                        .map(|(r, &l)| (crate::throughput::Block::from_bytes(r).expect("a page-end region of whole blocks starts aligned"), l))
                        .collect();
                    let want: Vec<[u8; 32]> = items.iter().map(|m| *crate::convenience::hash(m).as_bytes()).collect();
                    golden.add(want.as_flattened(), || items.iter().flat_map(|m| crate::test::official::hash(Mode::Plain, m)).collect());
                    let mut out_page = digests(count, !at_end);
                    let got = out_page.digests();
                    crate::throughput::hash_each(Mode::Plain, &in_blocks, got);
                    assert_eq!(got, &want[..], "hash_each_with, {count} x {len} B, at end {at_end}");
                    let mut hashers: Vec<crate::Hasher> = (0..count).map(|_| crate::Hasher::new(crate::Mode::Plain, None)).collect();
                    let pieces: Vec<(usize, &[u8])> = items.iter().copied().enumerate().collect();
                    crate::throughput::update_each(&mut hashers, &pieces);
                    for (i, h) in hashers.iter().enumerate() {
                        assert_eq!(*h.clone().finalize().as_bytes(), want[i], "update_each, {count} x {len} B, at end {at_end}");
                    }
                    if count == 1 {
                        let mut h = crate::Hasher::new(crate::Mode::Plain, None);
                        for piece in items[0].chunks(1000) {
                            h.update(piece);
                        }
                        assert_eq!(*h.finalize().as_bytes(), want[0], "update in 1000 B pieces, {len} B");
                    }
                }
            }
        }
        golden.check(0x4cef5685667ec43d);
    }

    #[test]
    fn test_xof_inside_guard_pages() {
        // Extended output written flush against a guard page after the
        // buffer, then before it: the wide xof_many (SME2: groups of
        // sixteen blocks) writes no byte outside it, from aligned and
        // unaligned positions.
        let mut reference = vec![0u8; 5 * 1024 + 200];
        let mut guarded = crate::Hasher::new(crate::Mode::Plain, None);
        guarded.update(b"guarded");
        guarded.clone().finalize_xof().fill(&mut reference);
        for len in [1, 64, 1023, 1024, 1025, 1088, 2048, 3000, 4096, 5 * 1024] {
            for skip in [0usize, 64, 37] {
                for at_end in [true, false] {
                    let mut out = Guarded::new(len, at_end);
                    let mut reader = guarded.clone().finalize_xof();
                    reader.set_position(skip as u64);
                    reader.fill(out.bytes());
                    assert_eq!(out.bytes(), &reference[skip..][..len], "{len} B from {skip}, at end {at_end}");
                }
            }
        }
    }

    /// Every public call that reads a caller's bytes or writes into a
    /// caller's places, in every mode, its inputs and outputs each flush
    /// against a guard page, after them and then before: the convenience
    /// calls, the single-message throughput call, the Hasher's update,
    /// finalize_each, and the key and context themselves. With the batch
    /// and collection tests above, no call of this crate is left out
    /// (the thread crate's tests do the same for its calls).
    #[test]
    fn test_every_call_inside_guard_pages() {
        let lens =
            [0, 1, 63, 64, 65, 127, 128, 1023, 1024, 1025, 2047, 2048, 2049, 3839, 4470, 7935, 8192, 16383, 16384, 16385, 65543, 131073, 524291, (1 << 20) + 5];
        let mut golden = crate::test::Golden::new("every_call_inside_guard_pages");
        for at_end in [true, false] {
            let mut key_page = filled(KEY_LEN, at_end);
            // Sound: the page holds KEY_LEN bytes and outlives the modes.
            let key: &[u8; KEY_LEN] = unsafe { &*(key_page.bytes().as_ptr() as *const [u8; KEY_LEN]) };
            let context_text = "guard pages 2026-10-25 every call";
            let mut context_page = Guarded::new(context_text.len(), at_end);
            context_page.bytes().copy_from_slice(context_text.as_bytes());
            let context = core::str::from_utf8(context_page.bytes()).unwrap();
            let context_key = crate::throughput::context_key(context);
            for (name, mode) in [("hash", Mode::Plain), ("keyed", Mode::Keyed(key)), ("derive key", Mode::DeriveKey(context))] {
                for len in lens {
                    let mut flush = filled(len, at_end);
                    let message = flush.bytes().to_vec();
                    let what = format!("{name}, {len} B, at end {at_end}");
                    // hash_with's digest and hash_xof's first 100 bytes, against
                    // the fixed values; every other call against these.
                    let want = *crate::convenience::hash_with(mode, flush.bytes()).as_bytes();
                    let mut xof = Guarded::new(100, !at_end);
                    crate::convenience::hash_xof(mode, flush.bytes()).fill(xof.bytes());
                    golden.add(&[&want[..], xof.bytes()].concat(), || {
                        [crate::test::official::hash(mode, &message).to_vec(), crate::test::official::xof(mode, &message, 0, 100)].concat()
                    });
                    if let Mode::DeriveKey(_) = mode {
                        let material = Mode::DeriveKeyWith(&context_key);
                        assert_eq!(*crate::convenience::hash_with(material, flush.bytes()).as_bytes(), want, "hash_with, its context hashed once, {what}");
                    }
                    // The message's whole blocks flush against the page.
                    let mut region = filled(len.div_ceil(64).max(1) * 64, at_end);
                    region.bytes()[..len].copy_from_slice(&message);
                    let blocks = crate::throughput::Block::from_bytes(region.as_bytes()).expect("a page-end region of whole blocks starts aligned");
                    assert_eq!(*crate::throughput::hash_blocks(mode, blocks, len).as_bytes(), want, "throughput::hash_blocks, {what}");
                    let mut hasher = crate::Hasher::new(mode, None);
                    hasher.update(flush.bytes());
                    assert_eq!(*hasher.clone().finalize().as_bytes(), want, "update, {what}");
                    let mut out_page = digests(1, !at_end);
                    let out = out_page.digests();
                    crate::throughput::finalize_each(core::slice::from_mut(&mut hasher), &[0], out);
                    assert_eq!(out[0], want, "finalize_each, {what}");
                }
            }
        }
        golden.check(0x9bfe90db92a75d95);
    }
}

/// The Hasher's stage: pieces of many lengths across 16 KiB boundaries,
/// finalize midway and after more
/// input, and subtrees at input offsets, against one-shot hashes.
#[test]
fn test_hasher_gathers() {
    let mut input = vec![0u8; 300_000];
    paint_test_input(&mut input);
    let pieces = [1, 1448, 4096, 1448, 16384, 31, 16383, 65536, 16385, 7, 1000];
    for start in 0..pieces.len() {
        let mut hasher = crate::Hasher::new(crate::Mode::Plain, None);
        let mut done = 0;
        let mut k = start;
        while done < input.len() {
            let n = pieces[k % pieces.len()].min(input.len() - done);
            hasher.update(&input[done..done + n]);
            done += n;
            k += 1;
            if k % 5 == 0 {
                assert_eq!(hasher.clone().finalize(), crate::convenience::hash(&input[..done]), "after {done} bytes");
                assert_eq!(hasher.count(), done as u64);
            }
        }
        assert_eq!(hasher.finalize(), crate::convenience::hash(&input), "pieces from {start}");
    }
}

/// Hash's comparisons (constant time) and formats: equal and unequal
/// against a Hash, a 32-byte array, and a slice, and a slice of another
/// length; Display as the hex digest, Debug as Hash("hex").
#[test]
fn test_hash_comparisons_and_formats() {
    let a = crate::convenience::hash(b"a");
    let b = crate::convenience::hash(b"b");
    assert!(a == a && a != b);
    assert!(a == *a.as_bytes() && a != *b.as_bytes());
    assert!(a == a.as_bytes()[..] && a != b.as_bytes()[..] && a != a.as_bytes()[..31]);
    let hex = a.to_hex();
    assert_eq!(hex.as_str(), "17762fddd969a453925d65717ac3eea21320b66b54342fde15128d6caf21215f");
    {
        assert_eq!(std::format!("{a}"), hex.as_str());
        assert_eq!(std::format!("{a:?}"), std::format!("Hash({:?})", hex.as_str()));
    }
}

/// Every byte of a Hash counts in each of its comparisons: two that differ
/// in one byte, at any of the 32 offsets, are unequal, against a Hash, a
/// 32-byte array and a slice; so is a slice a byte shorter or longer. (A
/// comparison that stopped one byte early passed every other test here:
/// BLAKE3 PR #484.)
#[test]
fn test_every_byte_of_a_hash_counts_in_its_comparisons() {
    let bytes: [u8; 32] = core::array::from_fn(|i| i as u8 * 7 + 1);
    let hash = crate::Hash::from_bytes(bytes);
    assert!(hash == crate::Hash::from_bytes(bytes) && hash == bytes && hash == bytes[..]);
    for at in 0..32 {
        for flip in [0x01u8, 0x80, 0xff] {
            let mut other = bytes;
            other[at] ^= flip;
            assert!(hash != crate::Hash::from_bytes(other), "byte {at} ^ {flip:#04x}, against a Hash");
            assert!(hash != other, "byte {at} ^ {flip:#04x}, against an array");
            assert!(hash != other[..], "byte {at} ^ {flip:#04x}, against a slice");
        }
    }
    let mut longer = [0u8; 33];
    longer[..32].copy_from_slice(&bytes);
    assert!(hash != bytes[..31] && hash != longer[..] && hash != [0u8; 0][..]);
}

/// A StackVec holds what was put in, in order, by each of its ways in, up
/// to its capacity, and one element more panics by each of them.
#[test]
fn test_stack_vec_holds_its_elements_and_refuses_one_too_many() {
    use crate::stack_vec::StackVec;
    let mut v = StackVec::<u32, 5>::new();
    assert!(v.is_empty());
    v.push(7);
    v.extend([8, 9]);
    assert_eq!(*v, [7, 8, 9]);
    v.extend_from_slice(&[10, 11]);
    assert_eq!(v.as_slice(), &[7, 8, 9, 10, 11]);
    v.as_mut_slice()[0] = 1;
    v[4] = 5;
    let mut by_reference = [0; 5];
    for (slot, &element) in by_reference.iter_mut().zip(&v) {
        *slot = element;
    }
    assert_eq!(by_reference, [1, 8, 9, 10, 5]);
    let collected: StackVec<u8, 3> = (1..=3).collect();
    assert_eq!(*collected, [1, 2, 3]);
    let nothing: StackVec<u8, 0> = Default::default();
    assert!(nothing.is_empty() && StackVec::<u8, 3>::default().is_empty());
    {
        let mut two = StackVec::<u8, 3>::new();
        two.extend([1, 2]);
        assert!(collected.is_full() && !two.is_full() && StackVec::<u8, 0>::new().is_full());
        two.clear();
        assert!(two.is_empty() && !two.is_full());
        two.push(4);
        assert_eq!(*two, [4]);
        // One element too many, by each way in; the last, a slice of two
        // into room for one.
        for way in 0..4 {
            let overflow = std::panic::catch_unwind(|| {
                let mut full: StackVec<u8, 3> = (1..=3).collect();
                match way {
                    0 => full.push(4),
                    1 => full.extend([4]),
                    2 => full.extend_from_slice(&[4]),
                    _ => {
                        let mut room_for_one = StackVec::<u8, 3>::new();
                        room_for_one.extend([1, 2]);
                        room_for_one.extend_from_slice(&[3, 4]);
                    }
                }
            });
            assert!(overflow.is_err(), "way {way}");
        }
        let too_many = std::panic::catch_unwind(|| (1..=4).collect::<StackVec<u8, 3>>().len());
        assert!(too_many.is_err());
        // A fill that panics midway leaves the vector as it was, and usable:
        // by an iterator that gives two elements and then panics, and by one
        // that gives more than fit.
        let mut kept: StackVec<u8, 4> = StackVec::new();
        kept.push(1);
        for too_long in [false, true] {
            let filled = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                kept.extend((2u8..).map(|n| if n < 4 || too_long { n } else { panic!("the iterator fails") }));
            }));
            assert!(filled.is_err(), "too long: {too_long}");
            assert_eq!(*kept, [1], "too long: {too_long}");
        }
        kept.extend([5, 6]);
        assert_eq!(*kept, [1, 5, 6]);
    }
}

/// A HexHash keeps the contracts of the str it lends (Borrow<str> asks for
/// the str's own hash, equality and order): a map keyed by HexHash finds
/// a key by its &str, and Display honors width and precision as a str's
/// does. (BLAKE3 PR #484: a hash derived over the byte array missed the
/// lookup, and a Display that wrote the 64 characters ignored `{:.8}`.)
#[test]
fn test_hex_hash_keeps_the_contracts_of_its_str() {
    use std::hash::BuildHasher;
    let a = crate::Hash::from_bytes([0xab; 32]).to_hex();
    let b = crate::Hash::from_bytes(core::array::from_fn(|i| i as u8)).to_hex();
    let state = std::collections::hash_map::RandomState::new();
    assert_eq!(state.hash_one(a), state.hash_one(a.as_str()));
    assert_eq!(state.hash_one(b), state.hash_one(b.as_str()));
    let mut map = std::collections::HashMap::new();
    map.insert(a, 1);
    map.insert(b, 2);
    assert_eq!((map.get(a.as_str()), map.get(b.as_str()), map.get("another key")), (Some(&1), Some(&2), None));
    let mut tree = std::collections::BTreeMap::new();
    tree.insert(a, 1);
    tree.insert(b, 2);
    assert_eq!((tree.get(a.as_str()), tree.get(b.as_str()), tree.get("another key")), (Some(&1), Some(&2), None));
    assert_eq!((a.cmp(&b), b.cmp(&a), a.cmp(&a)), (a.as_str().cmp(b.as_str()), b.as_str().cmp(a.as_str()), core::cmp::Ordering::Equal));
    assert!(a == *a.as_str() && a == a.as_str() && a != *b.as_str() && a != b.as_str() && a == a && a != b);

    assert_eq!(std::format!("{a}"), a.as_str());
    assert_eq!(std::format!("{a:.8}"), "abababab");
    assert_eq!(std::format!("{a:>70}"), std::format!("      {}", a.as_str()));
    assert_eq!(std::format!("{a:-<12.4}"), "abab--------");
    assert_eq!(std::format!("{a:?}"), std::format!("{:?}", a.as_str()));
}

/// Every view of a HexHash gives its 64 characters: the str and the bytes
/// through AsRef, the str through Deref, and from_hex reads it back to the
/// hash. (The review of BLAKE3 PR #484, and the Mac's mutants: views that
/// gave an empty or another string passed every test.)
#[test]
fn test_every_view_of_a_hex_hash_is_its_characters() {
    let hash = crate::Hash::from_bytes(core::array::from_fn(|i| (i * 7 + 3) as u8));
    let hex = hash.to_hex();
    let as_str: &str = hex.as_ref();
    let as_bytes: &[u8] = hex.as_ref();
    let deref: &str = &hex;
    assert_eq!(hex.as_str().len(), 64);
    assert_eq!(&hex.as_str()[..8], "030a1118");
    assert_eq!((as_str, deref, as_bytes), (hex.as_str(), hex.as_str(), hex.as_str().as_bytes()));
    assert_eq!(hex.len(), 64); // a str's method, reached through Deref
    assert_eq!(crate::Hash::from_hex(hex).unwrap(), hash);
    assert_eq!(crate::Hash::from_hex(hex.as_str()).unwrap(), hash);
}

/// A Hasher's Debug form names its flags and platform, and leaves out
/// its bytes and chaining values (they may be secret).
#[test]
fn test_debug_leaves_out_the_bytes() {
    let mut hasher = crate::Hasher::new(crate::Mode::Keyed(&[0xab; 32]), None);
    hasher.update(&[0xab; 70]);
    let shown = std::format!("{hasher:?}");
    assert!(shown.starts_with("Hasher {") && shown.contains("flags: 16") && shown.contains("platform"), "{shown}");
    assert!(!shown.contains("171"), "{shown}");
}

/// The dispatch, pinned by the kernels each call runs: for a one-shot
/// call and for batches, the set of assembly entry points a call records
/// changes exactly at the thresholds the code names. Each threshold is a
/// speed choice between correct paths, which the digest checks cannot
/// see, so this is the test that holds them where measurement put them.
/// On a CPU with SME2 (every kernel present); the recorded entry points
/// are the tests' (`ran_kernel`).
#[cfg(target_arch = "aarch64")]
mod dispatch {
    use crate::{CHUNK_LEN, RAN, RAN_ENTRIES, Ran};
    use std::collections::BTreeSet;

    /// The names of the entry points one call ran in this isolated test process.
    fn ran(call: &dyn Fn()) -> BTreeSet<String> {
        let names: Vec<(String, usize)> = crate::neon_hybrid::entries()
            .into_iter()
            .map(|(n, e)| (n, e as usize))
            .chain(crate::sme2::entries().into_iter().map(|(n, e)| (n.to_string(), e as usize)))
            .collect();
        // Initialize once before clearing the per-call entry counters.
        crate::initialize();
        RAN.with(|r| r.set(0));
        RAN_ENTRIES.with(|r| r.borrow_mut().clear());
        call();
        assert_eq!(RAN.with(|r| r.get()) & Ran::TurnTaken as u32, 0, "unexpected SME2 turn contention in isolated test process");
        let ran = RAN_ENTRIES.with(|r| r.borrow().clone());
        names.iter().filter(|(_, e)| ran.contains(e)).map(|(n, _)| n.clone()).collect()
    }

    /// A call on NEON runs no SME2 kernel, however long its input: the
    /// turn hands SME2 out only to a call made on SME2 (on a CPU without
    /// SME2, handing it out would be an illegal instruction).
    #[test]
    fn test_neon_runs_no_sme2() {
        if !crate::platform::sme2_detected() {
            return;
        }
        let sme2: BTreeSet<usize> = crate::sme2::entries().into_iter().map(|(_, e)| e as usize).collect();
        let neon = crate::platform::Platform::neon().expect("NEON on AArch64");
        crate::initialize();
        RAN_ENTRIES.with(|r| r.borrow_mut().clear());
        let mut out = vec![0u8; 64 * crate::BLOCK_LEN];
        neon.xof_many(&[0; 8], &[0; crate::BLOCK_LEN], 64, 0, 0, &mut out);
        let ran = RAN_ENTRIES.with(|r| r.borrow().clone());
        assert!(ran.is_disjoint(&sme2), "NEON's extended output ran an SME2 kernel");
    }

    /// Extended output on NEON, by block count: eight blocks a call on
    /// x8, four on x4, and the tail of one or two blocks on x1, of three
    /// on x4 (neon_hybrid::xof_tail).
    #[test]
    fn test_xof_dispatch() {
        if !crate::platform::sme2_detected() {
            return;
        }
        let neon = crate::platform::Platform::neon().expect("NEON on AArch64");
        let at = |blocks: usize| {
            ran(&|| {
                let mut out = vec![0u8; blocks * crate::BLOCK_LEN];
                neon.xof_many(&[0; 8], &[0; crate::BLOCK_LEN], 64, 0, 0, &mut out);
            })
        };
        let cases: [(usize, &[&str]); 8] =
            [(1, &["x1"]), (2, &["x1"]), (3, &["x4"]), (4, &["x4"]), (5, &["x1", "x4"]), (7, &["x4"]), (8, &["x8"]), (11, &["x4", "x8"])];
        for (blocks, want) in cases {
            assert_eq!(at(blocks), names(want), "extended output of {blocks} blocks");
        }
    }

    /// Blocks that lie in one buffer reach SME2's parent kernel as that
    /// buffer, their bytes uncopied: a batch of one-block messages, a
    /// tree's parents, and the parent level of hashers fed together. A
    /// table of sixteen separate borrows is copied first
    /// (`Ran::Gathered`), and also where the sixteen lie one after
    /// another in memory: none of their pointers may read its neighbours,
    /// so their addresses decide nothing. Each call's values are checked
    /// too, block by block against official BLAKE3: every block here
    /// differs from the others, so a value in another's place shows.
    /// (The record is the tests' own, set where the copy is made: it
    /// shows which way a call went, not what the kernel read.)
    #[test]
    fn test_blocks_in_one_buffer_reach_the_parent_kernel_uncopied() {
        use crate::{BLOCK_LEN, IV, IncrementCounter, Mode, OUT_LEN, PARENT};
        let Some(sme2) = crate::platform::Platform::sme2() else { return };
        // The parents of `blocks`, by official BLAKE3's portable kernel.
        let parents = |blocks: &[u8]| {
            let table: Vec<&[u8; BLOCK_LEN]> = blocks.as_chunks::<BLOCK_LEN>().0.iter().collect();
            let mut out = vec![0u8; table.len() * OUT_LEN];
            crate::test::official::hash_many::<BLOCK_LEN>(&table, IV, 0, false, PARENT, 0, 0, &mut out);
            out
        };
        // Whether the call copied blocks for the parent kernel, which it
        // must have run.
        let gathered = |call: &dyn Fn()| {
            crate::initialize();
            RAN.with(|r| r.set(0));
            RAN_ENTRIES.with(|r| r.borrow_mut().clear());
            call();
            let ran = RAN.with(|r| r.get());
            assert_eq!(ran & Ran::TurnTaken as u32, 0, "unexpected SME2 turn contention in isolated test process");
            let parents = crate::sme2::ffi::blake3_servil_sme2_hash16_parents_512 as *const () as usize;
            assert!(RAN_ENTRIES.with(|r| r.borrow().contains(&parents)), "the call ran SME2's parent kernel");
            ran & Ran::Gathered as u32 != 0
        };
        let mut bytes = vec![0u8; 48 * BLOCK_LEN];
        crate::test::paint_test_input(&mut bytes);
        let blocks = crate::test::blocks(&bytes);
        for count in [16, 32, 48] {
            let batch = crate::throughput::Batch::from_blocks(&blocks[..count], BLOCK_LEN);
            let copied = gathered(&|| {
                let mut out = vec![[0u8; OUT_LEN]; count];
                crate::throughput::hash_many(Mode::Plain, &batch, &mut out);
                for (digest, message) in out.iter().zip(bytes.chunks(BLOCK_LEN)) {
                    assert_eq!(*digest, crate::test::official::hash(Mode::Plain, message));
                }
            });
            assert!(!copied, "a batch of {count} one-block messages");
        }
        let copied = gathered(&|| {
            let mut out = [0u8; 32 * OUT_LEN];
            crate::compress_parents_parallel(&bytes[..32 * BLOCK_LEN], IV, 0, sme2, &mut out);
            assert!(out[..] == parents(&bytes[..32 * BLOCK_LEN])[..]);
        });
        assert!(!copied, "a tree's 32 parents");
        // Two hashers, each with a message of its own.
        let mut inputs = [vec![0u8; 100 + crate::STAGE_LEN], vec![0xa5u8; 100 + crate::STAGE_LEN]];
        crate::test::paint_test_input(&mut inputs[0]);
        let copied = gathered(&|| {
            let mut pair = [crate::Hasher::new(Mode::Plain, None), crate::Hasher::new(Mode::Plain, None)];
            crate::throughput::update_each(&mut pair, &[(0, &inputs[0][..100]), (1, &inputs[1][..100])]);
            crate::throughput::update_each(&mut pair, &[(0, &inputs[0][100..]), (1, &inputs[1][100..])]);
            for (hasher, input) in pair.iter().zip(&inputs) {
                assert_eq!(hasher.finalize(), crate::test::official::hash(Mode::Plain, input));
            }
        });
        assert!(!copied, "the sixteen parents over two hashers' stages");
        let table: Vec<&[u8; BLOCK_LEN]> = bytes.as_chunks::<BLOCK_LEN>().0[..16].iter().collect();
        let copied = gathered(&|| {
            let mut out = [0u8; 16 * OUT_LEN];
            sme2.hash_many(&table, IV, 0, IncrementCounter::No, PARENT, 0, 0, &mut out);
            assert!(out[..] == parents(&bytes[..16 * BLOCK_LEN])[..]);
        });
        assert!(copied, "a table of sixteen borrows, one after another in memory");
    }

    fn names(list: &[&str]) -> BTreeSet<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    /// One message, by length (a call after a pause may prefetch its code
    /// on the pair kernel, so each is made twice and the second counts):
    /// the integer compress kernel alone up to a chunk; the hybrid chunk and parent kernels above it; SME2's chunks
    /// from sixteen chunks (its parents too once a tree has them); the
    /// SME2 kernel with an integer lane from LANE_MIN_CHUNKS chunks.
    #[test]
    fn test_one_message_dispatch() {
        if !crate::platform::sme2_detected() {
            return;
        }
        let input = vec![7u8; 2 * crate::sme2::LANE_MIN_CHUNKS * CHUNK_LEN];
        let at = |len: usize| {
            let _ = crate::convenience::hash(&input[..len]);
            ran(&|| {
                let _ = crate::convenience::hash(&input[..len]);
            })
        };
        let lane = crate::sme2::LANE_MIN_CHUNKS * CHUNK_LEN;
        let cases: [(usize, &[&str]); 10] = [
            (CHUNK_LEN, &["c1"]),
            (CHUNK_LEN + 1, &["c1", "k1", "p1"]),
            (CHUNK_LEN + crate::BLOCK_LEN, &["c1", "k1", "p1"]),
            (CHUNK_LEN + crate::BLOCK_LEN + 1, &["c1", "k2"]),
            (2 * CHUNK_LEN, &["c1", "k2"]),
            // Fifteen chunks and a part: Apple's cores take nine at
            // once and six, others (SME2 under emulation) five at a time.
            (16 * CHUNK_LEN - 1, if crate::neon_hybrid::apple_cores() { &["c1", "k6", "p2", "p4", "p8", "q9"] } else { &["c1", "k5", "p2", "p4", "p8"] }),
            (16 * CHUNK_LEN, &["c1", "hash16_chunks", "p2", "p4", "p8"]),
            (
                lane - CHUNK_LEN,
                if crate::neon_hybrid::apple_cores() {
                    &["c1", "hash16_chunks", "hash16_parents", "k10", "k5", "p2", "p4", "p8"]
                } else {
                    &["c1", "hash16_chunks", "hash16_parents", "k5", "p2", "p4", "p8"]
                },
            ),
            (lane, &["c1", "hash16_chunks", "hash16_parents", "sme2x2_chunks"]),
            (2 * lane, &["c1", "hash16_chunks", "hash16_parents", "sme2x2_chunks"]),
        ];
        for (len, want) in cases {
            assert_eq!(at(len), names(want), "hash of {len} bytes");
        }
    }

    /// Batches, by message length and count: one-block messages on the
    /// parent kernel of their count up to nine, two kernels at ten, SME2's
    /// message kernel from ONE_BLOCK_PAD_MIN (11) and a whole group's
    /// parents at sixteen; two-chunk messages on the plans up to six and
    /// SME2 from seven (sme2_chunked_min); 256-byte messages on the parent
    /// kernels up to nine and SME2 from ten (ONE_BLOCK_PAD_MIN's cousin,
    /// SME2_TAIL_MIN).
    #[test]
    fn test_batch_dispatch() {
        if !crate::platform::sme2_detected() {
            return;
        }
        let input = crate::test::blocks(&vec![3u8; 2 * CHUNK_LEN * 32]);
        let at = |len: usize, count: usize| {
            ran(&|| {
                let mut out = vec![[0u8; 32]; count];
                let batch = crate::throughput::Batch::from_blocks(&input[..crate::many::slot_len(len) * count / crate::BLOCK_LEN], len);
                crate::throughput::hash_many(crate::Mode::Plain, &batch, &mut out);
                crate::RAN_ENTRIES.with(|r| r.borrow_mut().clear());
                crate::throughput::hash_many(crate::Mode::Plain, &batch, &mut out);
            })
        };
        assert_eq!(crate::many::ONE_BLOCK_PAD_MIN, 11);
        assert_eq!(crate::many::sme2_chunked_min(2 * CHUNK_LEN), 7);
        assert_eq!(crate::many::SME2_TAIL_MIN, 10);
        let cases: [(usize, usize, &[&str]); 15] = [
            (64, 2, &["p2"]),
            (64, 4, &["p4"]),
            (64, 9, &["p9"]),
            (64, 10, &["p10"]),
            (64, 11, &["hash16_messages"]),
            (64, 16, &["hash16_parents"]),
            (64, 17, &["hash16_parents", "k1", "p1"]),
            (64, 20, &["hash16_parents", "p4"]),
            (64, 21, &["hash16_messages"]),
            (2 * CHUNK_LEN, 6, &["p3"]),
            (2 * CHUNK_LEN, 7, &["hash16_messages", "hash16_parents"]),
            (2 * CHUNK_LEN, 17, &["c1", "hash16_messages", "hash16_parents", "k2"]),
            (256, 2, &["p2"]),
            (256, 9, &["p9"]),
            (256, 10, &["hash16_messages"]),
        ];
        for (len, count, want) in cases {
            assert_eq!(at(len, count), names(want), "{count} messages of {len} bytes");
        }
    }
}

/// Subtrees hashed apart and merged, the independent computation the
/// Every test case hashed as subtrees of 1 to 32 chunks via `TreeHasher`,
/// merged layer by layer, against the one-shot hash.
#[test]
fn test_grouped_hash() {
    let tree = crate::throughput::TreeHasher::new(crate::Mode::Plain);
    let parent = |left: &CVBytes, right: &CVBytes| crate::hasher::parent_output(left, right, crate::IV, 0, crate::Platform::detect());
    const MAX_CHUNKS: usize = (TEST_CASES_MAX + 1) / CHUNK_LEN;
    let mut input_buf = [0; TEST_CASES_MAX];
    paint_test_input(&mut input_buf);
    for subtree_chunks in [1usize, 2, 4, 8, 16, 32] {
        let level = subtree_chunks.trailing_zeros();
        let subtree_len = subtree_chunks * CHUNK_LEN;
        for &case in TEST_CASES {
            if case <= subtree_len {
                continue;
            }
            let input = &input_buf[..case];
            let expected_hash = crate::convenience::hash(input);
            // The first n hold the current level's chaining values.
            let mut chaining_values: [CVBytes; MAX_CHUNKS] = [[0; 32]; MAX_CHUNKS];
            let mut n = 0;
            let mut subtree_offset = 0;
            let mut index = 0u64;
            while subtree_offset < input.len() {
                let take = core::cmp::min(subtree_len, input.len() - subtree_offset);
                let slice = &input[subtree_offset..][..take];
                let subtree_cv = if take == subtree_len {
                    *tree.subtree_cv(level, index, slice).as_bytes()
                } else {
                    *tree.last_cv((subtree_offset / CHUNK_LEN) as u64, slice).as_bytes()
                };
                chaining_values[n] = subtree_cv;
                n += 1;
                subtree_offset += take;
                index += 1;
            }
            assert!(n >= 2);
            while n > 2 {
                for i in 0..(n / 2) {
                    chaining_values[i] = parent(&chaining_values[2 * i], &chaining_values[2 * i + 1]).chaining_value();
                }
                if n % 2 == 1 {
                    chaining_values[n / 2] = chaining_values[n - 1];
                }
                n = n / 2 + n % 2;
            }
            assert_eq!(n, 2);
            assert_eq!(expected_hash, parent(&chaining_values[0], &chaining_values[1]).root_hash(), "{case} bytes in subtrees of {subtree_chunks} chunks");
        }
    }
}

/// The prefetches a call now and then makes, at every length below the
/// prefetch limit, on every platform: they look up the kernels' plans by
/// length, and a lookup out of range would end the program.
#[test]
#[cfg(target_arch = "aarch64")]
fn test_cold_prefetches_every_length() {
    for platform in every_platform() {
        for len in (0..crate::PREFETCH_BELOW).step_by(17) {
            crate::prefetch_kernels(len, platform);
            crate::prefetch_update_kernels(len, platform);
        }
    }
}

/// What the calls now and then prefetch, counted (BLAKE3 #219): every
/// prefetch is a speed choice, invisible in the digests, so these tests
/// hold its record (platform::PREFETCHED) against the kernels the call then
/// runs (RAN_ENTRIES). The call alone decides (AGENTS, "Cold calls and warm
/// calls, by their API"): the cold one-shot path and a fresh Hasher's first
/// update prefetch, the warm one-shot path never. The NEON hybrids' paths:
/// SME2's own prefetch is the SME2 rows' (the hybrids run on every AArch64
/// core with the SHA-3 extension).
#[cfg(target_arch = "aarch64")]
mod prefetch_counts {
    use crate::platform::{PREFETCHED, Platform};
    use crate::{CHUNK_LEN, IV, RAN_ENTRIES};
    use std::collections::BTreeSet;
    use std::vec::Vec;

    /// The prefetches and kernel entries since the last call, both cleared.
    fn taken() -> (Vec<((usize, usize), usize)>, BTreeSet<usize>) {
        // Recording from here on (platform::PREFETCHED records only while a test asks).
        let prefetched = PREFETCHED.with(|p| p.borrow_mut().replace(Vec::new())).unwrap_or_default();
        (prefetched, RAN_ENTRIES.with(|r| core::mem::take(&mut *r.borrow_mut())))
    }

    /// Each prefetched range taken whole, in steps of four 128-byte lines;
    /// every kernel entry that ran inside a prefetched range (a kernel may
    /// have entries past its first, as the pair kernels do); and every
    /// range holding an entry that ran, so nothing is prefetched for nothing.
    fn assert_covers(what: &str, prefetched: &[((usize, usize), usize)], ran: &BTreeSet<usize>) {
        for &((start, end), steps) in prefetched {
            assert!(start < end, "{what}: a kernel's code");
            assert_eq!(steps, (end - start).div_ceil(512), "{what}: the range {start:#x}..{end:#x} in steps of four lines");
            assert!(ran.range(start..end).next().is_some(), "{what}: {start:#x}..{end:#x} prefetched, and no kernel there ran");
        }
        for &entry in ran {
            assert!(prefetched.iter().any(|&((start, end), _)| (start..end).contains(&entry)), "{what}: the kernel at {entry:#x} ran unprefetched");
        }
    }

    /// `call` prefetches exactly the kernels it runs where `prefetches`,
    /// else nothing.
    fn check(what: &str, prefetches: bool, mut call: impl FnMut()) {
        // Without the SHA-3 extension the hybrids' plans do not run, and nothing is prefetched.
        let prefetches = prefetches && crate::neon_hybrid::sha3_detected();
        taken();
        call();
        let (prefetched, ran) = taken();
        if prefetches {
            assert!(!ran.is_empty(), "{what}: the hybrids ran");
            assert_covers(what, &prefetched, &ran);
        } else {
            assert_eq!(prefetched, [], "{what}: no prefetch");
        }
    }

    fn painted(len: usize) -> Vec<u8> {
        let mut input = std::vec![0u8; len];
        super::paint_test_input(&mut input);
        input
    }

    /// A one-shot hash of more than a chunk, up to 16 chunks, every length
    /// in steps of 31 bytes: the cold path prefetches the kernels it runs,
    /// exactly, and the warm path nothing. From 17 chunks to PREFETCH_BELOW
    /// the prefetch plans the input as 16 chunks (prefetch_kernels), and the
    /// walk then splits it and runs others (BLAKE3 #219): those lengths are
    /// checked only to prefetch something.
    #[test]
    fn test_a_cold_one_shot_hash_prefetches_what_it_runs_and_a_warm_one_nothing() {
        let input = painted(crate::PREFETCH_BELOW + CHUNK_LEN);
        let hash = |len: usize, cold: bool| std::hint::black_box(crate::hash_serial_from(Platform::NEON, &input[..len], IV, 0, cold));
        for len in (CHUNK_LEN + 1..=16 * CHUNK_LEN).step_by(31).chain([16 * CHUNK_LEN]) {
            check(&std::format!("a cold hash of {len} bytes"), true, || {
                hash(len, true);
            });
            check(&std::format!("a warm hash of {len} bytes"), false, || {
                hash(len, false);
            });
        }
        for len in [0, 1, CHUNK_LEN, crate::PREFETCH_BELOW, crate::PREFETCH_BELOW + 1, crate::PREFETCH_BELOW + CHUNK_LEN] {
            for cold in [true, false] {
                check(&std::format!("a hash of {len} bytes, cold {cold}"), false, || {
                    hash(len, cold);
                });
            }
        }
        for len in [16 * CHUNK_LEN + 1, 33 * CHUNK_LEN + 9, crate::PREFETCH_BELOW - 1] {
            taken();
            hash(len, true);
            assert_eq!(!taken().0.is_empty(), crate::neon_hybrid::sha3_detected(), "a cold hash of {len} bytes prefetches (where the hybrids run)");
            hash(len, false);
            assert_eq!(taken().0, [], "a warm hash of {len} bytes prefetches nothing");
        }
    }

    /// The public calls take their paths: convenience::hash and hash_with
    /// the cold one, throughput::hash_blocks the warm one.
    #[test]
    fn test_convenience_prefetches_and_performance_does_not() {
        let on_neon = matches!(Platform::detect(), Platform::NEON);
        #[cfg(target_arch = "aarch64")]
        let on_neon = on_neon || matches!(Platform::detect(), Platform::SME2);
        if !on_neon || !crate::neon_hybrid::sha3_detected() {
            return;
        }
        let blocks = std::vec![crate::throughput::Block::ZERO; 64];
        let len = 4 * CHUNK_LEN;
        taken();
        std::hint::black_box(crate::convenience::hash(&crate::throughput::Block::bytes(&blocks)[..len]));
        assert!(!taken().0.is_empty(), "convenience::hash prefetches");
        std::hint::black_box(crate::convenience::hash_with(crate::Mode::Keyed(&[3; 32]), &crate::throughput::Block::bytes(&blocks)[..len]));
        assert!(!taken().0.is_empty(), "convenience::hash_with prefetches (Sam, #253)");
        std::hint::black_box(crate::throughput::hash_blocks(crate::Mode::Plain, &blocks, len));
        assert_eq!(taken().0, [], "throughput::hash_blocks prefetches nothing");
    }

    /// A fresh Hasher's first update and its finalize (the Hasher-per-message
    /// pattern the prefetch serves: an update shorter than the stage only
    /// stages, and the kernels run in finalize), every length in steps of
    /// 97 bytes; its later updates never prefetch.
    #[test]
    fn test_a_fresh_hashers_first_update_prefetches_what_it_runs() {
        // A Hasher on the NEON platform whatever the machine, as the other
        // tests here call hash_serial_from(Platform::NEON, ..): on an SME2
        // machine a Hasher::new would take SME2, and the test once returned
        // there, leaving the family's mutants uncaught on SME2 (the VM's
        // whole run, BLAKE3 #219, November 4).
        let neon = || crate::Hasher::from_core(crate::incremental::HasherCore::new_from(crate::Domain::plain(), Platform::NEON));
        let input = painted(crate::PREFETCH_BELOW + CHUNK_LEN);
        for len in (CHUNK_LEN - 7..=crate::PREFETCH_BELOW + 7).step_by(97).chain([
            CHUNK_LEN,
            CHUNK_LEN + 1,
            16 * CHUNK_LEN,
            32 * CHUNK_LEN,
            crate::PREFETCH_BELOW - 1,
            crate::PREFETCH_BELOW,
        ]) {
            let prefetches = (CHUNK_LEN + 1..crate::PREFETCH_BELOW).contains(&len);
            check(&std::format!("a fresh Hasher's update of {len} bytes and its finalize"), prefetches, || {
                let mut hasher = neon();
                hasher.update(&input[..len]);
                std::hint::black_box(hasher.finalize());
            });
            // A second update: never.
            let mut h = neon();
            h.update(&input[..1]);
            taken();
            h.update(&input[1..len.max(2)]);
            assert_eq!(taken().0, [], "a Hasher's second update prefetches nothing");
        }
    }
}
