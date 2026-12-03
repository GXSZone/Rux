//! Host OS executable memory allocation and page-probing primitives for native JIT execution.
//!
//! Enforces strict `W^X` transitions (`RW` -> `RX`) with zero references to container formats.

#[cfg(windows)]
mod imp {
    use std::ptr;
    use std::time::{Duration, Instant};

    const MEM_COMMIT: u32 = 0x0000_1000;
    const MEM_RESERVE: u32 = 0x0000_2000;
    const MEM_RELEASE: u32 = 0x0000_8000;
    const PAGE_READWRITE: u32 = 0x04;
    const PAGE_EXECUTE_READ: u32 = 0x20;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn VirtualAlloc(
            lp_address: *mut u8,
            dw_size: usize,
            fl_allocation_type: u32,
            fl_protect: u32,
        ) -> *mut u8;
        fn VirtualProtect(
            lp_address: *mut u8,
            dw_size: usize,
            fl_new_protect: u32,
            lpfl_old_protect: *mut u32,
        ) -> i32;
        fn VirtualFree(lp_address: *mut u8, dw_size: usize, dw_free_type: u32) -> i32;
        fn FlushInstructionCache(
            h_process: *mut u8,
            lp_base_address: *const u8,
            dw_size: usize,
        ) -> i32;
        fn GetCurrentProcess() -> *mut u8;
    }

    struct WinExecMem {
        ptr: *mut u8,
    }

    impl Drop for WinExecMem {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                // SAFETY: `dwSize` must be 0 when releasing the entire region with `MEM_RELEASE`.
                unsafe {
                    let _ = VirtualFree(self.ptr, 0, MEM_RELEASE);
                }
            }
        }
    }

    pub fn probe_anonymous_pages(aligned_size: usize) -> bool {
        // SAFETY: Allocates, touches first 4 bytes, and immediately releases anonymous RW pages.
        unsafe {
            let p = VirtualAlloc(
                ptr::null_mut(),
                aligned_size,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_READWRITE,
            );
            if p.is_null() {
                return false;
            }
            ptr::write_volatile(p as *mut u32, 0x5A47_5047);
            VirtualFree(p, 0, MEM_RELEASE) != 0
        }
    }

    pub fn alloc_static_rx(code: &[u8]) -> Result<*const u8, String> {
        let len = code.len().max(1);
        // SAFETY: Allocates one RW page, copies `code`, flips to RX, and keeps alive for process lifetime.
        unsafe {
            let mem = VirtualAlloc(ptr::null_mut(), len, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
            if mem.is_null() {
                return Err("Win32 VirtualAlloc failed for static JIT thunk".to_string());
            }
            ptr::copy_nonoverlapping(code.as_ptr(), mem, code.len());
            let mut old = 0u32;
            if VirtualProtect(mem, len, PAGE_EXECUTE_READ, &mut old) == 0 {
                let _ = VirtualFree(mem, 0, MEM_RELEASE);
                return Err("Win32 VirtualProtect failed for static JIT thunk".to_string());
            }
            let _ = FlushInstructionCache(GetCurrentProcess(), mem, code.len());
            Ok(mem as *const u8)
        }
    }

    pub fn run_machine_code(
        code: &[u8],
        alloc_size: usize,
        entry_offset: usize,
        arg0: i32,
        arg1: i32,
        invoke_fn: unsafe fn(unsafe extern "C" fn(i32, i32) -> i32, i32, i32) -> i32,
    ) -> Result<(i32, Duration), String> {
        // SAFETY: Strictly follows VirtualAlloc(RW) -> copy -> VirtualProtect(RX) -> FlushInstructionCache -> call -> VirtualFree.
        unsafe {
            let mem_ptr = VirtualAlloc(
                ptr::null_mut(),
                alloc_size,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_READWRITE,
            );
            if mem_ptr.is_null() {
                return Err("Win32 VirtualAlloc failed for JIT buffer".to_string());
            }
            let guard = WinExecMem { ptr: mem_ptr };

            ptr::copy_nonoverlapping(code.as_ptr(), guard.ptr, code.len());

            let mut old_protect = 0u32;
            let ok = VirtualProtect(guard.ptr, alloc_size, PAGE_EXECUTE_READ, &mut old_protect);
            if ok == 0 {
                return Err("Win32 VirtualProtect(PAGE_EXECUTE_READ) failed".to_string());
            }

            let _ = FlushInstructionCache(GetCurrentProcess(), guard.ptr, code.len());

            let entry_addr = guard.ptr.add(entry_offset);
            let entry_fn: unsafe extern "C" fn(i32, i32) -> i32 = std::mem::transmute(entry_addr);

            let start = Instant::now();
            let ret = invoke_fn(entry_fn, arg0, arg1);
            let elapsed = start.elapsed();

            Ok((ret, elapsed))
        }
    }
}

#[cfg(unix)]
mod imp {
    use std::ptr;
    use std::time::{Duration, Instant};

    const PROT_READ: i32 = 0x01;
    const PROT_WRITE: i32 = 0x02;
    const PROT_EXEC: i32 = 0x04;
    const MAP_PRIVATE: i32 = 0x02;

    #[cfg(target_os = "macos")]
    const MAP_ANONYMOUS: i32 = 0x1000;
    #[cfg(not(target_os = "macos"))]
    const MAP_ANONYMOUS: i32 = 0x20;

    unsafe extern "C" {
        fn mmap(
            addr: *mut u8,
            len: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut u8;
        fn mprotect(addr: *mut u8, len: usize, prot: i32) -> i32;
        fn munmap(addr: *mut u8, len: usize) -> i32;

        #[cfg(target_os = "macos")]
        fn sys_icache_invalidate(start: *mut u8, len: usize);

        #[cfg(all(not(target_os = "macos"), target_arch = "aarch64"))]
        fn __clear_cache(beg: *mut u8, end: *mut u8);
    }

    struct UnixExecMem {
        ptr: *mut u8,
        size: usize,
    }

    impl Drop for UnixExecMem {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                // SAFETY: Releases anonymous pages previously mapped via `mmap`.
                unsafe {
                    let _ = munmap(self.ptr, self.size);
                }
            }
        }
    }

    pub fn probe_anonymous_pages(aligned_size: usize) -> bool {
        // SAFETY: Maps anonymous RW pages, writes probe word, and unmaps immediately.
        unsafe {
            let p = mmap(
                ptr::null_mut(),
                aligned_size,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS,
                -1,
                0,
            );
            if p.is_null() || (p as isize) == -1 {
                return false;
            }
            ptr::write_volatile(p as *mut u32, 0x5A47_5047);
            munmap(p, aligned_size) == 0
        }
    }

    pub fn alloc_static_rx(code: &[u8]) -> Result<*const u8, String> {
        let len = code.len().max(1);
        // SAFETY: Maps RW page, copies `code`, flips to RX, invalidates icache, and retains mapping.
        unsafe {
            let mem = mmap(
                ptr::null_mut(),
                len,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS,
                -1,
                0,
            );
            if mem.is_null() || (mem as isize) == -1 {
                return Err("Unix mmap failed for static JIT thunk".to_string());
            }
            ptr::copy_nonoverlapping(code.as_ptr(), mem, code.len());
            if mprotect(mem, len, PROT_READ | PROT_EXEC) != 0 {
                let _ = munmap(mem, len);
                return Err("Unix mprotect failed for static JIT thunk".to_string());
            }
            #[cfg(target_os = "macos")]
            sys_icache_invalidate(mem, code.len());
            #[cfg(all(not(target_os = "macos"), target_arch = "aarch64"))]
            __clear_cache(mem, mem.add(code.len()));
            Ok(mem as *const u8)
        }
    }

    pub fn run_machine_code(
        code: &[u8],
        alloc_size: usize,
        entry_offset: usize,
        arg0: i32,
        arg1: i32,
        invoke_fn: unsafe fn(unsafe extern "C" fn(i32, i32) -> i32, i32, i32) -> i32,
    ) -> Result<(i32, Duration), String> {
        // SAFETY: Strictly follows POSIX mmap(RW) -> copy -> mprotect(RX) -> icache invalidate -> call -> munmap.
        unsafe {
            let mem_ptr = mmap(
                ptr::null_mut(),
                alloc_size,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS,
                -1,
                0,
            );
            if mem_ptr.is_null() || (mem_ptr as isize) == -1 {
                return Err("Unix mmap failed for JIT buffer".to_string());
            }
            let guard = UnixExecMem {
                ptr: mem_ptr,
                size: alloc_size,
            };

            ptr::copy_nonoverlapping(code.as_ptr(), guard.ptr, code.len());

            if mprotect(guard.ptr, alloc_size, PROT_READ | PROT_EXEC) != 0 {
                return Err("Unix mprotect(PROT_READ | PROT_EXEC) failed".to_string());
            }

            #[cfg(target_os = "macos")]
            sys_icache_invalidate(guard.ptr, code.len());

            #[cfg(all(not(target_os = "macos"), target_arch = "aarch64"))]
            __clear_cache(guard.ptr, guard.ptr.add(code.len()));

            let entry_addr = guard.ptr.add(entry_offset);
            let entry_fn: unsafe extern "C" fn(i32, i32) -> i32 = std::mem::transmute(entry_addr);

            let start = Instant::now();
            let ret = invoke_fn(entry_fn, arg0, arg1);
            let elapsed = start.elapsed();

            Ok((ret, elapsed))
        }
    }
}

#[inline]
pub(super) fn alloc_static_rx(code: &[u8]) -> Result<*const u8, String> {
    imp::alloc_static_rx(code)
}

/// Allocates, touches, and releases anonymous RW OS pages to verify OS page allocation.
#[inline]
pub(super) fn probe_anonymous_pages(aligned_size: usize) -> bool {
    imp::probe_anonymous_pages(aligned_size)
}

/// Copies `code` into an `RW` buffer, flips protection to `RX`, and invokes `entry_offset(arg0, arg1)`.
#[inline]
pub(super) fn run_machine_code(
    code: &[u8],
    alloc_size: usize,
    entry_offset: usize,
    arg0: i32,
    arg1: i32,
    invoke_fn: unsafe fn(unsafe extern "C" fn(i32, i32) -> i32, i32, i32) -> i32,
) -> Result<(i32, std::time::Duration), String> {
    imp::run_machine_code(code, alloc_size, entry_offset, arg0, arg1, invoke_fn)
}
