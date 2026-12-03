//! Host native physical CPU W^X in-memory JIT executor, stdout capture, and OS callbacks.
//!
//! Boundary invariant: depends strictly on `crate::core` and `crate::link`, maintaining
//! complete orthogonality from all frontend, MIR, ISA, and sibling `emit` container backends.

use crate::core::TargetTriple;
use crate::link::{HostRuntimeCallbacks, LinkedImage};
use std::cell::{Cell, RefCell};
use std::ffi::{c_char, CStr};
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{Read as _, Seek as _, SeekFrom};
use std::slice;
use std::time::Duration;

thread_local! {
    static JIT_STDOUT_BUFFER: RefCell<String> = const { RefCell::new(String::new()) };
    static JIT_VEC_ARENA: RefCell<Vec<Box<[u8]>>> = const { RefCell::new(Vec::new()) };
    static JIT_ASSERT_FAILED: Cell<Option<u32>> = const { Cell::new(None) };
    static JIT_CLI_ARGS: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
}

/// Host callback for printing a 32-bit signed integer (`newline != 0` appends `\n`).
pub extern "C" fn host_jit_print_i32(val: i32, newline: i32) {
    JIT_STDOUT_BUFFER.with(|buf| {
        let mut out = buf.borrow_mut();
        let _ = write!(out, "{}", val);
        if newline != 0 {
            out.push('\n');
        }
    });
}

/// Host callback for printing a 64-bit signed integer (`newline != 0` appends `\n`).
pub extern "C" fn host_jit_print_i64(val: i64, newline: i32) {
    JIT_STDOUT_BUFFER.with(|buf| {
        let mut out = buf.borrow_mut();
        let _ = write!(out, "{}", val);
        if newline != 0 {
            out.push('\n');
        }
    });
}

/// Host callback for printing a 64-bit unsigned integer (`newline != 0` appends `\n`).
pub extern "C" fn host_jit_print_u64(val: u64, newline: i32) {
    JIT_STDOUT_BUFFER.with(|buf| {
        let mut out = buf.borrow_mut();
        let _ = write!(out, "{}", val);
        if newline != 0 {
            out.push('\n');
        }
    });
}

/// Host callback for printing a 32-bit IEEE-754 float (`newline != 0` appends `\n`).
pub extern "C" fn host_jit_print_f32(val: f32, newline: i32) {
    JIT_STDOUT_BUFFER.with(|buf| {
        let mut out = buf.borrow_mut();
        let _ = write!(out, "{}", val);
        if newline != 0 {
            out.push('\n');
        }
    });
}

/// Host callback for printing a 64-bit IEEE-754 float (`newline != 0` appends `\n`).
pub extern "C" fn host_jit_print_f64(val: f64, newline: i32) {
    JIT_STDOUT_BUFFER.with(|buf| {
        let mut out = buf.borrow_mut();
        let _ = write!(out, "{}", val);
        if newline != 0 {
            out.push('\n');
        }
    });
}

/// Host callback for printing a UTF-8 read-only string slice from the JIT image pool.
pub extern "C" fn host_jit_print_str(ptr: *const u8, len: usize) {
    if ptr.is_null() || len == 0 {
        return;
    }
    // SAFETY: `ptr` and `len` point into the linked read-only string pool within the same process.
    let raw = unsafe { slice::from_raw_parts(ptr, len) };
    let text = String::from_utf8_lossy(raw);
    JIT_STDOUT_BUFFER.with(|buf| {
        buf.borrow_mut().push_str(&text);
    });
}

/// Host callback for `fs_write(path, content, len) -> i32`, matching `MirVm` semantics.
pub extern "C" fn host_jit_fs_write(
    path_ptr: *const u8,
    content_ptr: *const u8,
    content_len: i32,
) -> i32 {
    if content_len < 0 {
        return -1;
    }
    let Some(path) = (unsafe { decode_nul_utf8_path(path_ptr) }) else {
        return -1;
    };
    let data: &[u8] = if content_len == 0 {
        &[]
    } else if content_ptr.is_null() {
        return -1;
    } else {
        // SAFETY: `content_ptr` and `content_len` originate from the static read-only pool.
        unsafe { slice::from_raw_parts(content_ptr, content_len as usize) }
    };
    match fs::write(path, data) {
        Ok(()) => content_len,
        Err(_) => -1,
    }
}

/// Host callback for `fs_size(path) -> i32`, matching `MirVm` semantics.
pub extern "C" fn host_jit_fs_size(path_ptr: *const u8) -> i32 {
    let Some(path) = (unsafe { decode_nul_utf8_path(path_ptr) }) else {
        return -1;
    };
    fs::metadata(path).map(|m| m.len() as i32).unwrap_or(-1)
}

/// Host callback for `fs_read_byte(path, index) -> i32`, matching `MirVm` semantics.
pub extern "C" fn host_jit_fs_read_byte(path_ptr: *const u8, index: i32) -> i32 {
    if index < 0 {
        return -1;
    }
    let Some(path) = (unsafe { decode_nul_utf8_path(path_ptr) }) else {
        return -1;
    };
    let Ok(mut file) = File::open(path) else {
        return -1;
    };
    if file.seek(SeekFrom::Start(index as u64)).is_err() {
        return -1;
    }
    let mut byte = [0u8; 1];
    match file.read(&mut byte) {
        Ok(1) => byte[0] as i32,
        _ => -1,
    }
}

/// Host callback for `os_alloc_page(size) -> i32`, allocating, probing, and releasing OS pages.
pub extern "C" fn host_jit_os_alloc_page(size: i32) -> i32 {
    if size <= 0 {
        return -1;
    }
    let aligned = (size as usize + 4095) & !4095;
    if platform::probe_anonymous_pages(aligned) {
        aligned as i32
    } else {
        -1
    }
}

/// Host callback for `__rux_rt_vec_grow(desc_ptr, elem_bytes)` doubling OS-style capacity inside `JIT_VEC_ARENA`.
pub extern "C" fn host_jit_vec_grow(desc_ptr: *mut u32, elem_bytes: usize) {
    if desc_ptr.is_null() {
        return;
    }
    let stride = elem_bytes.max(1);
    // SAFETY: `desc_ptr` points to a 4-slot `[ptr_lo, ptr_hi, len, cap]` stack descriptor in the active JIT frame.
    unsafe {
        let ptr_lo = *desc_ptr as u64;
        let ptr_hi = *desc_ptr.add(1) as u64;
        let old_ptr = ((ptr_hi << 32) | ptr_lo) as *const u8;
        let len = (*desc_ptr.add(2)) as usize;
        let old_cap = (*desc_ptr.add(3)) as usize;
        let new_cap = if old_cap < 1024 {
            1024
        } else {
            old_cap.saturating_mul(2)
        };
        let byte_cap = new_cap.saturating_mul(stride);
        let mut buf = vec![0u8; byte_cap].into_boxed_slice();
        if !old_ptr.is_null() && len > 0 {
            let copy_bytes = len.min(old_cap).min(new_cap).saturating_mul(stride);
            let src = slice::from_raw_parts(old_ptr, copy_bytes);
            buf[..copy_bytes].copy_from_slice(src);
        }
        let new_addr = buf.as_mut_ptr() as usize as u64;
        JIT_VEC_ARENA.with(|arena| {
            let mut list = arena.borrow_mut();
            if !old_ptr.is_null() {
                let old_addr = old_ptr as usize;
                list.retain(|b| b.as_ptr() as usize != old_addr);
            }
            list.push(buf);
        });
        *desc_ptr = (new_addr & 0xFFFF_FFFF) as u32;
        *desc_ptr.add(1) = (new_addr >> 32) as u32;
        *desc_ptr.add(3) = new_cap as u32;
    }
}

/// Host callback for `__rux_rt_vec_free(desc_ptr, elem_bytes)`: releases backing buffer from `JIT_VEC_ARENA` and zeroes descriptor.
pub extern "C" fn host_jit_vec_free(desc_ptr: *mut u32, _elem_bytes: usize) {
    if desc_ptr.is_null() {
        return;
    }
    // SAFETY: `desc_ptr` points to a valid 4-slot `[ptr_lo, ptr_hi, len, cap]` stack descriptor in the active JIT frame.
    unsafe {
        let ptr_lo = *desc_ptr as u64;
        let ptr_hi = *desc_ptr.add(1) as u64;
        let old_addr = ((ptr_hi << 32) | ptr_lo) as usize;
        let cap = *desc_ptr.add(3);
        *desc_ptr = 0;
        *desc_ptr.add(1) = 0;
        *desc_ptr.add(2) = 0;
        *desc_ptr.add(3) = 0;
        if old_addr != 0 && cap != 0 {
            JIT_VEC_ARENA.with(|arena| {
                arena.borrow_mut().retain(|b| b.as_ptr() as usize != old_addr);
            });
        }
    }
}

/// Stores `bytes` into `JIT_VEC_ARENA` (if non-empty) and writes `[ptr_lo, ptr_hi, len, cap]` to `desc_ptr`.
unsafe fn write_bytes_to_jit_desc(desc_ptr: *mut u32, bytes: Vec<u8>) {
    let len = bytes.len();
    if len == 0 {
        unsafe {
            *desc_ptr = 0;
            *desc_ptr.add(1) = 0;
            *desc_ptr.add(2) = 0;
            *desc_ptr.add(3) = 0;
        }
        return;
    }
    let boxed = bytes.into_boxed_slice();
    let addr = boxed.as_ptr() as usize;
    JIT_VEC_ARENA.with(|arena| arena.borrow_mut().push(boxed));
    unsafe {
        *desc_ptr = (addr & 0xFFFF_FFFF) as u32;
        *desc_ptr.add(1) = (addr >> 32) as u32;
        *desc_ptr.add(2) = len as u32;
        *desc_ptr.add(3) = len as u32;
    }
}

/// Host callback for `FsReadAll(path_desc, dst_vec, is_string) -> i32`.
pub extern "C" fn host_jit_fs_read_all(
    path_desc: *const u32,
    dst_vec: *mut u32,
    is_string: i32,
) -> i32 {
    if dst_vec.is_null() {
        return -1;
    }
    // SAFETY: Caller passes a valid 16-byte stack descriptor for `dst_vec`.
    unsafe {
        *dst_vec = 0;
        *dst_vec.add(1) = 0;
        *dst_vec.add(2) = 0;
        *dst_vec.add(3) = 0;
    }
    if path_desc.is_null() {
        return -1;
    }
    // SAFETY: Caller passes a valid 16-byte `[ptr_lo, ptr_hi, len, cap]` path descriptor.
    let (ptr, len) = unsafe {
        let lo = *path_desc as u64;
        let hi = *path_desc.add(1) as u64;
        (((hi << 32) | lo) as *const u8, *path_desc.add(2) as usize)
    };
    if ptr.is_null() {
        return -1;
    }
    // SAFETY: `ptr` points to `len` valid UTF-8 bytes of the path slice.
    let raw_path = unsafe { slice::from_raw_parts(ptr, len) };
    let Ok(path_str) = std::str::from_utf8(raw_path) else {
        return -1;
    };
    let bytes = if is_string != 0 {
        match fs::read_to_string(path_str) {
            Ok(s) => s.into_bytes(),
            Err(_) => return -1,
        }
    } else {
        match fs::read(path_str) {
            Ok(b) => b,
            Err(_) => return -1,
        }
    };
    // SAFETY: `dst_vec` is non-null and holds 4 `u32` slots.
    unsafe { write_bytes_to_jit_desc(dst_vec, bytes) };
    0
}

/// Host callback for `CliArgCount() -> i32`.
pub extern "C" fn host_jit_cli_argc() -> i32 {
    JIT_CLI_ARGS.with(|args| args.borrow().len() as i32)
}

/// Host callback for `CliArgAt(idx, dst_str) -> i32`.
pub extern "C" fn host_jit_cli_arg_at(idx: i32, dst_str: *mut u32) -> i32 {
    if dst_str.is_null() {
        return 0;
    }
    // SAFETY: Caller passes a valid 16-byte stack descriptor for `dst_str`.
    unsafe {
        *dst_str = 0;
        *dst_str.add(1) = 0;
        *dst_str.add(2) = 0;
        *dst_str.add(3) = 0;
    }
    if idx < 0 {
        return 0;
    }
    let bytes = JIT_CLI_ARGS.with(|args| {
        args.borrow()
            .get(idx as usize)
            .map(|s| s.as_bytes().to_vec())
    });
    if let Some(b) = bytes {
        // SAFETY: `dst_str` is non-null and holds 4 `u32` slots.
        unsafe { write_bytes_to_jit_desc(dst_str, b) };
    }
    0
}

/// Host callback for `AssertFail(line: u32)`: records the failing line without killing the host process.
pub extern "C" fn host_jit_test_fail(line: u32) {
    JIT_ASSERT_FAILED.with(|flag| {
        if flag.get().is_none() {
            flag.set(Some(line));
        }
    });
}

/// Returns the number of live heap allocations currently retained in the host JIT arena (for RAII leak verification).
pub fn host_jit_live_alloc_count() -> usize {
    JIT_VEC_ARENA.with(|arena| arena.borrow().len())
}

/// Decodes a NUL-terminated UTF-8 file path pointer from the linked image pool.
#[inline]
unsafe fn decode_nul_utf8_path<'a>(ptr: *const u8) -> Option<&'a str> {
    if ptr.is_null() {
        return None;
    }
    // SAFETY: All pool strings in `LinkedImage` are NUL-terminated.
    unsafe { CStr::from_ptr(ptr as *const c_char) }.to_str().ok()
}

/// Returns the 64-bit host virtual address of `host_jit_print_i32`.
#[inline]
pub fn host_print_i32_ptr() -> u64 {
    let f: extern "C" fn(i32, i32) = host_jit_print_i32;
    f as usize as u64
}

/// Returns the 64-bit host virtual address of `host_jit_print_str`.
#[inline]
pub fn host_print_str_ptr() -> u64 {
    let f: extern "C" fn(*const u8, usize) = host_jit_print_str;
    f as usize as u64
}

/// Explicit alias for `host_print_i32_ptr`.
#[inline]
pub fn host_jit_print_i32_ptr() -> u64 {
    host_print_i32_ptr()
}

/// Explicit alias for `host_print_str_ptr`.
#[inline]
pub fn host_jit_print_str_ptr() -> u64 {
    host_print_str_ptr()
}

#[inline]
const fn align_up(value: usize, align: usize) -> usize {
    let rem = value % align;
    if rem == 0 {
        value
    } else {
        value + (align - rem)
    }
}

/// Execution outcome returned by `JitExecutor::execute_audited`, capturing the live heap allocation
/// count in `JIT_VEC_ARENA` prior to post-run cleanup.
#[derive(Debug, Clone)]
pub struct JitExecReport {
    pub exit_code: i32,
    pub stdout: String,
    pub elapsed: Duration,
    pub live_allocs: usize,
    pub assertion_failed: Option<u32>,
}

pub struct JitExecutor;

/// Type alias matching top-level `JitRunner` contract.
pub type JitRunner = JitExecutor;

impl JitExecutor {
    /// Returns the complete table of host `extern "C"` runtime callbacks for `StaticLinker::link_host_jit`.
    #[inline]
    pub fn host_callbacks() -> HostRuntimeCallbacks {
        let p_i32: extern "C" fn(i32, i32) = host_jit_print_i32;
        let p_str: extern "C" fn(*const u8, usize) = host_jit_print_str;
        let fs_w: extern "C" fn(*const u8, *const u8, i32) -> i32 = host_jit_fs_write;
        let fs_sz: extern "C" fn(*const u8) -> i32 = host_jit_fs_size;
        let fs_rb: extern "C" fn(*const u8, i32) -> i32 = host_jit_fs_read_byte;
        let os_pg: extern "C" fn(i32) -> i32 = host_jit_os_alloc_page;
        let vg: extern "C" fn(*mut u32, usize) = host_jit_vec_grow;
        let vf: extern "C" fn(*mut u32, usize) = host_jit_vec_free;
        let fs_ra: extern "C" fn(*const u32, *mut u32, i32) -> i32 = host_jit_fs_read_all;
        let cli_c: extern "C" fn() -> i32 = host_jit_cli_argc;
        let cli_a: extern "C" fn(i32, *mut u32) -> i32 = host_jit_cli_arg_at;
        let t_fail: extern "C" fn(u32) = host_jit_test_fail;
        let p_f32: extern "C" fn(f32, i32) = host_jit_print_f32;
        let p_f64: extern "C" fn(f64, i32) = host_jit_print_f64;
        let p_i64: extern "C" fn(i64, i32) = host_jit_print_i64;
        let p_u64: extern "C" fn(u64, i32) = host_jit_print_u64;
        HostRuntimeCallbacks {
            print_i32_fn: p_i32 as usize,
            print_str_fn: p_str as usize,
            fs_write_fn: fs_w as usize,
            fs_size_fn: fs_sz as usize,
            fs_read_byte_fn: fs_rb as usize,
            os_alloc_page_fn: os_pg as usize,
            vec_grow_fn: vg as usize,
            vec_free_fn: vf as usize,
            fs_read_all_fn: fs_ra as usize,
            cli_argc_fn: cli_c as usize,
            cli_arg_at_fn: cli_a as usize,
            test_fail_fn: t_fail as usize,
            print_f32_fn: p_f32 as usize,
            print_f64_fn: p_f64 as usize,
            print_i64_fn: p_i64 as usize,
            print_u64_fn: p_u64 as usize,
        }
    }

    #[inline]
    pub fn host_print_i32_ptr() -> u64 {
        host_print_i32_ptr()
    }

    #[inline]
    pub fn host_print_str_ptr() -> u64 {
        host_print_str_ptr()
    }

    /// Executes a `LinkedImage` on the host CPU with strict W^X memory protection (`RW` -> `RX`),
    /// sampling `live_allocs` before clearing `JIT_VEC_ARENA`.
    pub fn execute_audited(
        image: &LinkedImage,
        arg0: i32,
        arg1: i32,
    ) -> Result<JitExecReport, String> {
        Self::execute_audited_with_args(image, arg0, arg1, &[])
    }

    /// Executes a `LinkedImage` on the host CPU with injected `cli_args`, sampling `live_allocs`
    /// and `assertion_failed` before clearing TLS arenas.
    pub fn execute_audited_with_args(
        image: &LinkedImage,
        arg0: i32,
        arg1: i32,
        cli_args: &[String],
    ) -> Result<JitExecReport, String> {
        let host = TargetTriple::host();
        if image.target != host {
            return Err(format!(
                "JIT target mismatch: LinkedImage was compiled for `{}`, cannot execute on host `{}`",
                image.target.as_str(),
                host.as_str()
            ));
        }
        if image.code.is_empty() {
            return Err("Cannot JIT-execute an empty LinkedImage::code".to_string());
        }
        if image.entry_offset >= image.code.len() {
            return Err(format!(
                "JIT entry_offset {} out of bounds for code length {}",
                image.entry_offset,
                image.code.len()
            ));
        }
        if matches!(
            host,
            TargetTriple::AArch64Linux | TargetTriple::AArch64MacOS
        ) && image.entry_offset % 4 != 0
        {
            return Err(format!(
                "AArch64 JIT entry_offset ({}) must be 4-byte aligned",
                image.entry_offset
            ));
        }

        JIT_STDOUT_BUFFER.with(|buf| buf.borrow_mut().clear());
        JIT_VEC_ARENA.with(|arena| arena.borrow_mut().clear());
        JIT_ASSERT_FAILED.with(|flag| flag.set(None));
        JIT_CLI_ARGS.with(|args| {
            let mut v = args.borrow_mut();
            v.clear();
            v.extend(cli_args.iter().cloned());
        });

        // Allocate 16KB-aligned pages compatible with both 4KB (x86_64/Linux) and 16KB (Apple Silicon) hosts.
        let alloc_size = align_up(image.code.len(), 0x4000);
        let run_res =
            platform::run_machine_code(&image.code, alloc_size, image.entry_offset, arg0, arg1);
        let live_allocs = JIT_VEC_ARENA.with(|arena| arena.borrow().len());
        let assertion_failed = JIT_ASSERT_FAILED.with(|flag| flag.replace(None));
        JIT_VEC_ARENA.with(|arena| arena.borrow_mut().clear());
        JIT_CLI_ARGS.with(|args| args.borrow_mut().clear());
        let (mut exit_code, elapsed) = run_res?;
        if assertion_failed.is_some() {
            exit_code = 101;
        }

        let captured = JIT_STDOUT_BUFFER.with(|buf| std::mem::take(&mut *buf.borrow_mut()));
        Ok(JitExecReport {
            exit_code,
            stdout: captured,
            elapsed,
            live_allocs,
            assertion_failed,
        })
    }

    /// Executes a `LinkedImage` on the host CPU with strict W^X memory protection (`RW` -> `RX`),
    /// returning `(exit_code, captured_stdout, elapsed)`.
    pub fn execute(
        image: &LinkedImage,
        arg0: i32,
        arg1: i32,
    ) -> Result<(i32, String, Duration), String> {
        let report = Self::execute_audited(image, arg0, arg1)?;
        Ok((report.exit_code, report.stdout, report.elapsed))
    }

    #[inline]
    pub fn run(
        image: &LinkedImage,
        arg0: i32,
        arg1: i32,
    ) -> Result<(i32, String, Duration), String> {
        Self::execute(image, arg0, arg1)
    }
}

#[cfg(windows)]
mod platform {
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

    pub fn run_machine_code(
        code: &[u8],
        alloc_size: usize,
        entry_offset: usize,
        arg0: i32,
        arg1: i32,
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
            let ret = entry_fn(arg0, arg1);
            let elapsed = start.elapsed();

            Ok((ret, elapsed))
        }
    }
}

#[cfg(unix)]
mod platform {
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

    pub fn run_machine_code(
        code: &[u8],
        alloc_size: usize,
        entry_offset: usize,
        arg0: i32,
        arg1: i32,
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
            let ret = entry_fn(arg0, arg1);
            let elapsed = start.elapsed();

            Ok((ret, elapsed))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::OptLevel;
    use crate::link::{IcfReport, ImageLayoutStats};
    use std::collections::HashMap;

    fn make_host_image(code: Vec<u8>) -> LinkedImage {
        LinkedImage {
            target: TargetTriple::host(),
            opt_level: OptLevel::O0,
            code,
            entry_offset: 0,
            has_console_io: false,
            has_sys_io: true,
            uses_cli_args: false,
            win64_iat_patches: Vec::new(),
            symbol_offsets: HashMap::new(),
            icf: IcfReport::default(),
            sections: ImageLayoutStats::default(),
        }
    }

    #[cfg(target_arch = "x86_64")]
    fn emit_x64_alloc_stub(free_after: bool) -> Vec<u8> {
        let cb = JitExecutor::host_callbacks();
        let grow = (cb.vec_grow_fn as u64).to_le_bytes();
        let free = (cb.vec_free_fn as u64).to_le_bytes();
        let mut code = Vec::new();
        if cfg!(windows) {
            // sub rsp, 0x38; xor eax, eax; mov [rsp+0x20], rax; mov [rsp+0x28], rax
            code.extend_from_slice(&[
                0x48, 0x83, 0xEC, 0x38, 0x31, 0xC0, 0x48, 0x89, 0x44, 0x24, 0x20, 0x48, 0x89,
                0x44, 0x24, 0x28,
            ]);
            // lea rcx, [rsp+0x20]; mov edx, 4; mov rax, grow; call rax
            code.extend_from_slice(&[0x48, 0x8D, 0x4C, 0x24, 0x20, 0xBA, 0x04, 0x00, 0x00, 0x00]);
            code.extend_from_slice(&[0x48, 0xB8]);
            code.extend_from_slice(&grow);
            code.extend_from_slice(&[0xFF, 0xD0]);
            if free_after {
                code.extend_from_slice(&[
                    0x48, 0x8D, 0x4C, 0x24, 0x20, 0xBA, 0x04, 0x00, 0x00, 0x00,
                ]);
                code.extend_from_slice(&[0x48, 0xB8]);
                code.extend_from_slice(&free);
                code.extend_from_slice(&[0xFF, 0xD0]);
            }
            // mov eax, 42; add rsp, 0x38; ret
            code.extend_from_slice(&[0xB8, 0x2A, 0x00, 0x00, 0x00, 0x48, 0x83, 0xC4, 0x38, 0xC3]);
        } else {
            // sub rsp, 0x18; xor eax, eax; mov [rsp], rax; mov [rsp+8], rax
            code.extend_from_slice(&[
                0x48, 0x83, 0xEC, 0x18, 0x31, 0xC0, 0x48, 0x89, 0x04, 0x24, 0x48, 0x89, 0x44,
                0x24, 0x08,
            ]);
            // mov rdi, rsp; mov esi, 4; mov rax, grow; call rax
            code.extend_from_slice(&[0x48, 0x89, 0xE7, 0xBE, 0x04, 0x00, 0x00, 0x00]);
            code.extend_from_slice(&[0x48, 0xB8]);
            code.extend_from_slice(&grow);
            code.extend_from_slice(&[0xFF, 0xD0]);
            if free_after {
                code.extend_from_slice(&[0x48, 0x89, 0xE7, 0xBE, 0x04, 0x00, 0x00, 0x00]);
                code.extend_from_slice(&[0x48, 0xB8]);
                code.extend_from_slice(&free);
                code.extend_from_slice(&[0xFF, 0xD0]);
            }
            // mov eax, 42; add rsp, 0x18; ret
            code.extend_from_slice(&[0xB8, 0x2A, 0x00, 0x00, 0x00, 0x48, 0x83, 0xC4, 0x18, 0xC3]);
        }
        code
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_execute_audited_samples_live_allocs_before_arena_clear() {
        let leak_img = make_host_image(emit_x64_alloc_stub(false));
        let leak_report = JitExecutor::execute_audited(&leak_img, 0, 0).unwrap();
        assert_eq!(leak_report.exit_code, 42);
        assert_eq!(leak_report.live_allocs, 1);
        assert_eq!(host_jit_live_alloc_count(), 0);

        let clean_img = make_host_image(emit_x64_alloc_stub(true));
        let clean_report = JitExecutor::execute_audited(&clean_img, 0, 0).unwrap();
        assert_eq!(clean_report.exit_code, 42);
        assert_eq!(clean_report.live_allocs, 0);
        assert_eq!(host_jit_live_alloc_count(), 0);
    }

    #[test]
    fn test_execute_audited_rejects_empty_code() {
        let empty = make_host_image(Vec::new());
        assert!(JitExecutor::execute_audited(&empty, 0, 0).is_err());
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_host_jit_vec_free_skips_cap_zero_static_rodata_and_frees_heap() {
        let cb = JitExecutor::host_callbacks();
        let free_addr = (cb.vec_free_fn as u64).to_le_bytes();
        let grow_addr = (cb.vec_grow_fn as u64).to_le_bytes();
        let print_addr = (cb.print_str_fn as u64).to_le_bytes();
        let static_msg = b"JitStaticOk";
        let mut code = Vec::new();

        if cfg!(windows) {
            // sub rsp, 0x48 (32B shadow + 2x16B descriptors at [rsp+0x20] and [rsp+0x30])
            code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x48]);
            // lea rax, [rip + disp32] -> patched to point at static_msg at end of code
            let lea_off = code.len();
            code.extend_from_slice(&[0x48, 0x8D, 0x05, 0, 0, 0, 0]);
            // Store [ptr_lo, ptr_hi, len=11, cap=0] at [rsp+0x20..0x30]
            code.extend_from_slice(&[0x48, 0x89, 0x44, 0x24, 0x20]); // mov [rsp+0x20], rax
            code.extend_from_slice(&[0xC7, 0x44, 0x24, 0x28]);
            code.extend_from_slice(&(static_msg.len() as u32).to_le_bytes());
            code.extend_from_slice(&[0xC7, 0x44, 0x24, 0x2C, 0, 0, 0, 0]);
            // print_str_fn(rcx = ptr, rdx = 11)
            code.extend_from_slice(&[0x48, 0x8B, 0x4C, 0x24, 0x20]);
            code.extend_from_slice(&[0xBA]);
            code.extend_from_slice(&(static_msg.len() as u32).to_le_bytes());
            code.extend_from_slice(&[0x48, 0xB8]);
            code.extend_from_slice(&print_addr);
            code.extend_from_slice(&[0xFF, 0xD0]);
            // Free static descriptor twice (cap == 0 must never panic or corrupt arena)
            for _ in 0..2 {
                code.extend_from_slice(&[0x48, 0x8D, 0x4C, 0x24, 0x20, 0xBA, 0x01, 0, 0, 0]);
                code.extend_from_slice(&[0x48, 0xB8]);
                code.extend_from_slice(&free_addr);
                code.extend_from_slice(&[0xFF, 0xD0]);
            }
            // Also allocate and free a heap descriptor at [rsp+0x30]
            code.extend_from_slice(&[
                0x31, 0xC0, 0x48, 0x89, 0x44, 0x24, 0x30, 0x48, 0x89, 0x44, 0x24, 0x38,
            ]);
            code.extend_from_slice(&[0x48, 0x8D, 0x4C, 0x24, 0x30, 0xBA, 0x04, 0, 0, 0]);
            code.extend_from_slice(&[0x48, 0xB8]);
            code.extend_from_slice(&grow_addr);
            code.extend_from_slice(&[0xFF, 0xD0]);
            code.extend_from_slice(&[0x48, 0x8D, 0x4C, 0x24, 0x30, 0xBA, 0x04, 0, 0, 0]);
            code.extend_from_slice(&[0x48, 0xB8]);
            code.extend_from_slice(&free_addr);
            code.extend_from_slice(&[0xFF, 0xD0]);
            // Check [rsp+0x20] and [rsp+0x28] were zeroed by free: return 42 if zero else 1
            code.extend_from_slice(&[0x48, 0x8B, 0x44, 0x24, 0x20, 0x48, 0x0B, 0x44, 0x24, 0x28]);
            code.extend_from_slice(&[0xB8, 42, 0, 0, 0, 0x74, 0x05, 0xB8, 1, 0, 0, 0]);
            code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x48, 0xC3]);

            let msg_off = code.len();
            code.extend_from_slice(static_msg);
            let disp32 = (msg_off as i64 - (lea_off + 7) as i64) as i32;
            code[lea_off + 3..lea_off + 7].copy_from_slice(&disp32.to_le_bytes());
        } else {
            // SysV64: sub rsp, 0x28 (two 16B descriptors at [rsp] and [rsp+0x10])
            code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x28]);
            let lea_off = code.len();
            code.extend_from_slice(&[0x48, 0x8D, 0x05, 0, 0, 0, 0]);
            code.extend_from_slice(&[0x48, 0x89, 0x04, 0x24]);
            code.extend_from_slice(&[0xC7, 0x44, 0x24, 0x08]);
            code.extend_from_slice(&(static_msg.len() as u32).to_le_bytes());
            code.extend_from_slice(&[0xC7, 0x44, 0x24, 0x0C, 0, 0, 0, 0]);
            code.extend_from_slice(&[0x48, 0x8B, 0x3C, 0x24, 0xBE]);
            code.extend_from_slice(&(static_msg.len() as u32).to_le_bytes());
            code.extend_from_slice(&[0x48, 0xB8]);
            code.extend_from_slice(&print_addr);
            code.extend_from_slice(&[0xFF, 0xD0]);
            for _ in 0..2 {
                code.extend_from_slice(&[0x48, 0x89, 0xE7, 0xBE, 0x01, 0, 0, 0]);
                code.extend_from_slice(&[0x48, 0xB8]);
                code.extend_from_slice(&free_addr);
                code.extend_from_slice(&[0xFF, 0xD0]);
            }
            code.extend_from_slice(&[
                0x31, 0xC0, 0x48, 0x89, 0x44, 0x24, 0x10, 0x48, 0x89, 0x44, 0x24, 0x18,
            ]);
            code.extend_from_slice(&[0x48, 0x8D, 0x7C, 0x24, 0x10, 0xBE, 0x04, 0, 0, 0]);
            code.extend_from_slice(&[0x48, 0xB8]);
            code.extend_from_slice(&grow_addr);
            code.extend_from_slice(&[0xFF, 0xD0]);
            code.extend_from_slice(&[0x48, 0x8D, 0x7C, 0x24, 0x10, 0xBE, 0x04, 0, 0, 0]);
            code.extend_from_slice(&[0x48, 0xB8]);
            code.extend_from_slice(&free_addr);
            code.extend_from_slice(&[0xFF, 0xD0]);
            code.extend_from_slice(&[0x48, 0x8B, 0x04, 0x24, 0x48, 0x0B, 0x44, 0x24, 0x08]);
            code.extend_from_slice(&[0xB8, 42, 0, 0, 0, 0x74, 0x05, 0xB8, 1, 0, 0, 0]);
            code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x28, 0xC3]);

            let msg_off = code.len();
            code.extend_from_slice(static_msg);
            let disp32 = (msg_off as i64 - (lea_off + 7) as i64) as i32;
            code[lea_off + 3..lea_off + 7].copy_from_slice(&disp32.to_le_bytes());
        }

        let img = make_host_image(code);
        let report = JitExecutor::execute_audited(&img, 0, 0).unwrap();
        assert_eq!(report.exit_code, 42);
        assert_eq!(report.stdout, "JitStaticOk");
        assert_eq!(report.live_allocs, 0);
        assert_eq!(host_jit_live_alloc_count(), 0);
    }

    #[test]
    fn test_m2b_host_jit_callbacks_fs_cli_and_assert_fail() {
        let tmp_path = std::env::temp_dir().join("rux_m2b_jit_test.txt");
        fs::write(&tmp_path, b"jit_file_data").unwrap();
        let path_bytes = tmp_path.to_string_lossy().into_owned().into_bytes();

        JIT_VEC_ARENA.with(|a| a.borrow_mut().clear());
        JIT_ASSERT_FAILED.with(|f| f.set(None));
        JIT_CLI_ARGS.with(|a| {
            *a.borrow_mut() = vec!["jit_prog".to_string(), "alpha".to_string()];
        });

        let addr = path_bytes.as_ptr() as usize;
        let path_desc: [u32; 4] = [
            (addr & 0xFFFF_FFFF) as u32,
            (addr >> 32) as u32,
            path_bytes.len() as u32,
            0,
        ];
        let mut dst_vec = [0u32; 4];
        let rc = host_jit_fs_read_all(path_desc.as_ptr(), dst_vec.as_mut_ptr(), 1);
        assert_eq!(rc, 0);
        assert_eq!(dst_vec[2], 13);
        assert_eq!(host_jit_live_alloc_count(), 1);
        host_jit_vec_free(dst_vec.as_mut_ptr(), 1);
        assert_eq!(host_jit_live_alloc_count(), 0);

        let missing_path = b"__definitely_missing_m2b_file__.txt";
        let maddr = missing_path.as_ptr() as usize;
        let mdesc: [u32; 4] = [
            (maddr & 0xFFFF_FFFF) as u32,
            (maddr >> 32) as u32,
            missing_path.len() as u32,
            0,
        ];
        assert_eq!(
            host_jit_fs_read_all(mdesc.as_ptr(), dst_vec.as_mut_ptr(), 1),
            -1
        );
        assert_eq!(host_jit_live_alloc_count(), 0);

        assert_eq!(host_jit_cli_argc(), 2);
        let mut cli_desc = [0u32; 4];
        assert_eq!(host_jit_cli_arg_at(1, cli_desc.as_mut_ptr()), 0);
        assert_eq!(cli_desc[2], 5);
        assert_eq!(host_jit_live_alloc_count(), 1);
        host_jit_vec_free(cli_desc.as_mut_ptr(), 1);
        assert_eq!(host_jit_live_alloc_count(), 0);

        host_jit_test_fail(77);
        assert_eq!(JIT_ASSERT_FAILED.with(|f| f.replace(None)), Some(77));

        let cb = JitExecutor::host_callbacks();
        assert_ne!(cb.fs_read_all_fn, 0);
        assert_ne!(cb.cli_argc_fn, 0);
        assert_ne!(cb.cli_arg_at_fn, 0);
        assert_ne!(cb.test_fail_fn, 0);
        assert_ne!(cb.print_f32_fn, 0);
        assert_ne!(cb.print_f64_fn, 0);

        JIT_CLI_ARGS.with(|a| a.borrow_mut().clear());
        let _ = fs::remove_file(&tmp_path);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_host_jit_print_f32_and_f64_live_execution() {
        let cb = JitExecutor::host_callbacks();
        let f32_addr = (cb.print_f32_fn as u64).to_le_bytes();
        let f64_addr = (cb.print_f64_fn as u64).to_le_bytes();
        let mut code = Vec::new();
        let f32_bits = 2.5_f32.to_bits();
        let f64_bits = (-0.0_f64).to_bits();

        if cfg!(windows) {
            // sub rsp, 0x28
            code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x28]);
            // mov eax, f32_bits; movd xmm0, eax; mov edx, 1; mov rax, f32_addr; call rax
            code.push(0xB8);
            code.extend_from_slice(&f32_bits.to_le_bytes());
            code.extend_from_slice(&[0x66, 0x0F, 0x6E, 0xC0, 0xBA, 1, 0, 0, 0, 0x48, 0xB8]);
            code.extend_from_slice(&f32_addr);
            code.extend_from_slice(&[0xFF, 0xD0]);
            // mov rax, f64_bits; movq xmm0, rax; xor edx, edx; mov rax, f64_addr; call rax
            code.extend_from_slice(&[0x48, 0xB8]);
            code.extend_from_slice(&f64_bits.to_le_bytes());
            code.extend_from_slice(&[0x66, 0x48, 0x0F, 0x6E, 0xC0, 0x31, 0xD2, 0x48, 0xB8]);
            code.extend_from_slice(&f64_addr);
            code.extend_from_slice(&[0xFF, 0xD0]);
            // mov eax, 7; add rsp, 0x28; ret
            code.extend_from_slice(&[0xB8, 7, 0, 0, 0, 0x48, 0x83, 0xC4, 0x28, 0xC3]);
        } else {
            code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x08]);
            code.push(0xB8);
            code.extend_from_slice(&f32_bits.to_le_bytes());
            code.extend_from_slice(&[0x66, 0x0F, 0x6E, 0xC0, 0xBF, 1, 0, 0, 0, 0x48, 0xB8]);
            code.extend_from_slice(&f32_addr);
            code.extend_from_slice(&[0xFF, 0xD0]);
            code.extend_from_slice(&[0x48, 0xB8]);
            code.extend_from_slice(&f64_bits.to_le_bytes());
            code.extend_from_slice(&[0x66, 0x48, 0x0F, 0x6E, 0xC0, 0x31, 0xFF, 0x48, 0xB8]);
            code.extend_from_slice(&f64_addr);
            code.extend_from_slice(&[0xFF, 0xD0]);
            code.extend_from_slice(&[0xB8, 7, 0, 0, 0, 0x48, 0x83, 0xC4, 0x08, 0xC3]);
        }

        let img = make_host_image(code);
        let rep = JitExecutor::execute_audited(&img, 0, 0).unwrap();
        assert_eq!(rep.exit_code, 7);
        assert_eq!(rep.stdout, "2.5\n-0");
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_host_jit_print_i64_and_u64_live_execution() {
        let cb = JitExecutor::host_callbacks();
        assert_ne!(cb.print_i64_fn, 0);
        assert_ne!(cb.print_u64_fn, 0);
        let i64_addr = (cb.print_i64_fn as u64).to_le_bytes();
        let u64_addr = (cb.print_u64_fn as u64).to_le_bytes();
        let mut code = Vec::new();
        let min_i64 = (i64::MIN as u64).to_le_bytes();
        let max_u64 = u64::MAX.to_le_bytes();
        let neg42 = (-42i64 as u64).to_le_bytes();

        if cfg!(windows) {
            // sub rsp, 0x28
            code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x28]);
            // print_i64(i64::MIN, newline=1)
            code.extend_from_slice(&[0x48, 0xB9]); // mov rcx, imm64
            code.extend_from_slice(&min_i64);
            code.extend_from_slice(&[0xBA, 1, 0, 0, 0, 0x48, 0xB8]);
            code.extend_from_slice(&i64_addr);
            code.extend_from_slice(&[0xFF, 0xD0]);
            // print_u64(u64::MAX, newline=1)
            code.extend_from_slice(&[0x48, 0xB9]);
            code.extend_from_slice(&max_u64);
            code.extend_from_slice(&[0xBA, 1, 0, 0, 0, 0x48, 0xB8]);
            code.extend_from_slice(&u64_addr);
            code.extend_from_slice(&[0xFF, 0xD0]);
            // print_i64(-42, newline=0)
            code.extend_from_slice(&[0x48, 0xB9]);
            code.extend_from_slice(&neg42);
            code.extend_from_slice(&[0x31, 0xD2, 0x48, 0xB8]); // xor edx, edx; mov rax, addr
            code.extend_from_slice(&i64_addr);
            code.extend_from_slice(&[0xFF, 0xD0]);
            // mov eax, 42; add rsp, 0x28; ret
            code.extend_from_slice(&[0xB8, 42, 0, 0, 0, 0x48, 0x83, 0xC4, 0x28, 0xC3]);
        } else {
            code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x08]);
            code.extend_from_slice(&[0x48, 0xBF]); // mov rdi, imm64
            code.extend_from_slice(&min_i64);
            code.extend_from_slice(&[0xBE, 1, 0, 0, 0, 0x48, 0xB8]);
            code.extend_from_slice(&i64_addr);
            code.extend_from_slice(&[0xFF, 0xD0]);
            code.extend_from_slice(&[0x48, 0xBF]);
            code.extend_from_slice(&max_u64);
            code.extend_from_slice(&[0xBE, 1, 0, 0, 0, 0x48, 0xB8]);
            code.extend_from_slice(&u64_addr);
            code.extend_from_slice(&[0xFF, 0xD0]);
            code.extend_from_slice(&[0x48, 0xBF]);
            code.extend_from_slice(&neg42);
            code.extend_from_slice(&[0x31, 0xF6, 0x48, 0xB8]); // xor esi, esi
            code.extend_from_slice(&i64_addr);
            code.extend_from_slice(&[0xFF, 0xD0]);
            code.extend_from_slice(&[0xB8, 42, 0, 0, 0, 0x48, 0x83, 0xC4, 0x08, 0xC3]);
        }

        let img = make_host_image(code);
        let rep = JitExecutor::execute_audited(&img, 0, 0).unwrap();
        assert_eq!(rep.exit_code, 42);
        assert_eq!(
            rep.stdout,
            "-9223372036854775808\n18446744073709551615\n-42"
        );
    }
}
