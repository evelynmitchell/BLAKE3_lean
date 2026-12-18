//! Shared trailing guard-page `GlobalAlloc` for Unix and Windows test binaries (Approved Default 4).
//!
//! Each nonzero allocation receives its own private virtual mapping (`mmap` on
//! Unix, `VirtualAlloc` on Windows) followed by a mapped, inaccessible
//! (`PROT_NONE` / `PAGE_NOACCESS`) trailing guard page, with the user pointer
//! placed as high as alignment permits (`(guard - size) & !(align - 1)`).
//! Therefore an allocation has zero writable trailing slack whenever
//! `size % align == 0` (in particular every `align == 1` byte buffer), and any
//! 1-byte overread or overwrite past a flush allocation faults immediately in
//! hardware.

use std::alloc::{GlobalAlloc, Layout};
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};

pub struct GuardAllocator;

static PAGE_SIZE: AtomicUsize = AtomicUsize::new(0);

#[inline]
pub fn page_size() -> usize {
    let cached = PAGE_SIZE.load(Ordering::Relaxed);
    if cached != 0 {
        return cached;
    }
    #[cfg(unix)]
    let ps = {
        // Sound: `sysconf(_SC_PAGESIZE)` touches no memory.
        let raw = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        usize::try_from(raw).expect("positive page size")
    };
    #[cfg(target_os = "windows")]
    let ps = 4096usize;
    PAGE_SIZE.store(ps, Ordering::Relaxed);
    ps
}

const HEADER_BYTES: usize = 2 * core::mem::size_of::<usize>();

#[cfg(target_os = "windows")]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn VirtualAlloc(addr: *mut core::ffi::c_void, size: usize, alloc_type: u32, protect: u32) -> *mut core::ffi::c_void;
    fn VirtualProtect(addr: *mut core::ffi::c_void, size: usize, new_protect: u32, old_protect: *mut u32) -> i32;
    fn VirtualFree(addr: *mut core::ffi::c_void, size: usize, free_type: u32) -> i32;
}

// Sound: `GuardAllocator` satisfies `GlobalAlloc`'s alignment, non-overlap, and
// deallocation contracts by placing each allocation in its own private mapping
// right-aligned before an inaccessible guard page and storing `[base, total]`
// in the `HEADER_BYTES` bytes immediately before the returned pointer.
unsafe impl GlobalAlloc for GuardAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let size = layout.size();
        let align = layout.align();
        if size == 0 {
            return align as *mut u8;
        }
        let page = page_size();
        let Some(need) = size.checked_add(align).and_then(|n| n.checked_add(HEADER_BYTES)) else {
            return ptr::null_mut();
        };
        let Some(data_bytes) = need.div_ceil(page).checked_mul(page) else {
            return ptr::null_mut();
        };
        let Some(total) = data_bytes.checked_add(page) else {
            return ptr::null_mut();
        };
        #[cfg(unix)]
        let base = {
            // Sound: anonymous private mapping of `total` bytes.
            let b = unsafe { libc::mmap(ptr::null_mut(), total, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANON, -1, 0) };
            if b == libc::MAP_FAILED {
                return ptr::null_mut();
            }
            let guard = (b as usize) + data_bytes;
            // Sound: `guard..guard + page` is the trailing page of this fresh mapping.
            if unsafe { libc::mprotect(guard as *mut libc::c_void, page, libc::PROT_NONE) } != 0 {
                // Sound: releasing the mapping just created on error.
                unsafe { libc::munmap(b, total) };
                return ptr::null_mut();
            }
            b
        };
        #[cfg(target_os = "windows")]
        let base = {
            const MEM_COMMIT_RESERVE: u32 = 0x3000;
            const PAGE_NOACCESS: u32 = 0x01;
            const PAGE_READWRITE: u32 = 0x04;
            const MEM_RELEASE: u32 = 0x8000;
            // Sound: anonymous private virtual mapping of `total` page-aligned bytes.
            let b = unsafe { VirtualAlloc(ptr::null_mut(), total, MEM_COMMIT_RESERVE, PAGE_READWRITE) };
            if b.is_null() {
                return ptr::null_mut();
            }
            let guard = (b as usize) + data_bytes;
            let mut old: u32 = 0;
            // Sound: `guard..guard + page` is the trailing page of this fresh mapping.
            if unsafe { VirtualProtect(guard as *mut core::ffi::c_void, page, PAGE_NOACCESS, &raw mut old) } == 0 {
                // Sound: releasing the mapping just created on error.
                unsafe {
                    let _ = VirtualFree(b, 0, MEM_RELEASE);
                }
                return ptr::null_mut();
            }
            b
        };
        let guard = (base as usize) + data_bytes;
        let user_addr = (guard - size) & !(align - 1);
        debug_assert!(user_addr >= (base as usize) + HEADER_BYTES);
        // Sound: `[base, total]` sits strictly inside `base..user_addr`.
        unsafe {
            ptr::write_unaligned((user_addr - HEADER_BYTES) as *mut [usize; 2], [base as usize, total]);
        }
        user_addr as *mut u8
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if layout.size() == 0 {
            return;
        }
        // Sound: `ptr` was returned by `alloc` with `[base, total]` stored at `ptr - HEADER_BYTES`.
        let [base, total] = unsafe { ptr::read_unaligned((ptr as usize - HEADER_BYTES) as *const [usize; 2]) };
        #[cfg(unix)]
        {
            // Sound: releasing the exact mapping created by `alloc`.
            let rc = unsafe { libc::munmap(base as *mut libc::c_void, total) };
            debug_assert_eq!(rc, 0);
        }
        #[cfg(target_os = "windows")]
        {
            const MEM_RELEASE: u32 = 0x8000;
            let _ = total;
            // Sound: releasing the exact mapping created by `VirtualAlloc`.
            let rc = unsafe { VirtualFree(base as *mut core::ffi::c_void, 0, MEM_RELEASE) };
            debug_assert_ne!(rc, 0);
        }
    }
}

/// Positive control: prove in a child process that reading 1 byte past a flush
/// `Vec<u8>` actually hits the inaccessible trailing guard page and faults
/// (`SIGSEGV`/`SIGBUS` on Unix, `STATUS_ACCESS_VIOLATION` `0xC0000005` on Windows).
#[allow(dead_code)]
pub fn verify_guard_page_faults_on_overread(test_name: &str) {
    let ps = page_size();
    let buf = vec![0x5Au8; 13];
    let end_ptr = unsafe { buf.as_ptr().add(buf.capacity()) };
    assert_eq!((end_ptr as usize) % ps, 0, "1-byte aligned buffer must sit flush against trailing guard page");

    #[cfg(unix)]
    {
        let _ = test_name;
        // Sound: single-threaded test process forks to observe a deliberate page fault in the child.
        let pid = unsafe { libc::fork() };
        assert!(pid >= 0, "fork failed");
        if pid == 0 {
            // Sound (child-only): intentionally reading the PROT_NONE guard page to trigger SIGSEGV/SIGBUS.
            let _ = unsafe { core::ptr::read_volatile(end_ptr) };
            unsafe { libc::_exit(0) };
        }
        let mut status: libc::c_int = 0;
        loop {
            // Sound: waiting on our own child pid with valid `status` storage.
            let rc = unsafe { libc::waitpid(pid, &mut status, 0) };
            if rc == pid {
                break;
            }
            assert_eq!(std::io::Error::last_os_error().kind(), std::io::ErrorKind::Interrupted, "waitpid failed");
        }
        assert!(libc::WIFSIGNALED(status), "reading 1 byte past buffer must terminate by signal (status={status:#x})");
        let sig = libc::WTERMSIG(status);
        assert!(sig == libc::SIGSEGV || sig == libc::SIGBUS, "expected SIGSEGV or SIGBUS, got signal {sig}");
    }

    #[cfg(target_os = "windows")]
    {
        const CHILD: &str = "BLAKE3_GUARD_ALLOC_FAULT_CHILD";
        if std::env::var_os(CHILD).is_some() {
            // Sound (child-only): intentionally reading the PAGE_NOACCESS guard page to trigger STATUS_ACCESS_VIOLATION.
            let _ = unsafe { core::ptr::read_volatile(end_ptr) };
            std::process::exit(0);
        }
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", test_name, "--nocapture", "--test-threads", "1"])
            .env(CHILD, "1")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .output()
            .expect("spawn guard-fault child");
        const STATUS_ACCESS_VIOLATION: i32 = 0xC000_0005u32 as i32;
        assert_eq!(out.status.code(), Some(STATUS_ACCESS_VIOLATION), "expected STATUS_ACCESS_VIOLATION (0xC0000005), got {:?}", out.status);
    }

    drop(buf);
}
