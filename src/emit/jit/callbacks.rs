//! Host `extern "C"` runtime callbacks, thread-local stdout/arena/CLI state, and callback table builder.

use super::platform;
use crate::link::{HostRuntimeCallbacks, StdHostCallbacks};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ffi::{c_char, CStr};
use std::fmt::{Display, Write as _};
use std::fs::{self, File};
use std::io::{Read as _, Seek as _, SeekFrom};
use std::slice;
use std::sync::atomic::{AtomicIsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex};

struct JitVecEntry {
    _buf: Box<[u8]>,
    counter: Arc<AtomicIsize>,
}

static JIT_VEC_ARENA: LazyLock<Mutex<HashMap<usize, JitVecEntry>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

thread_local! {
    static JIT_STDOUT_BUFFER: RefCell<String> = const { RefCell::new(String::new()) };
    static JIT_VEC_COUNTER: RefCell<Arc<AtomicIsize>> =
        RefCell::new(Arc::new(AtomicIsize::new(0)));
    static JIT_ASSERT_FAILED: Cell<Option<u32>> = const { Cell::new(None) };
    static JIT_CLI_ARGS: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
}

fn current_vec_counter() -> Arc<AtomicIsize> {
    JIT_VEC_COUNTER.with(|c| Arc::clone(&c.borrow()))
}

#[inline]
fn write_stdout_display<T: Display>(val: T, newline: i32) {
    JIT_STDOUT_BUFFER.with(|buf| {
        let mut out = buf.borrow_mut();
        let _ = write!(out, "{}", val);
        if newline != 0 {
            out.push('\n');
        }
    });
}

/// Clears thread-local JIT buffers and populates CLI arguments before executing a JIT image.
pub(super) fn prepare_tls_for_run(cli_args: &[String]) {
    JIT_STDOUT_BUFFER.with(|buf| buf.borrow_mut().clear());
    JIT_VEC_COUNTER.with(|c| *c.borrow_mut() = Arc::new(AtomicIsize::new(0)));
    JIT_ASSERT_FAILED.with(|flag| flag.set(None));
    JIT_CLI_ARGS.with(|args| {
        let mut v = args.borrow_mut();
        v.clear();
        v.extend(cli_args.iter().cloned());
    });
}

/// Samples live heap allocations and assertion failures, clears arenas, and drains captured stdout.
pub(super) fn drain_tls_after_run() -> (usize, Option<u32>, String) {
    let counter = JIT_VEC_COUNTER.with(|c| {
        std::mem::replace(&mut *c.borrow_mut(), Arc::new(AtomicIsize::new(0)))
    });
    let live_allocs = counter.load(Ordering::SeqCst).max(0) as usize;
    if let Ok(mut arena) = JIT_VEC_ARENA.lock() {
        arena.retain(|_, entry| !Arc::ptr_eq(&entry.counter, &counter));
    }
    let assertion_failed = JIT_ASSERT_FAILED.with(|flag| flag.replace(None));
    JIT_CLI_ARGS.with(|args| args.borrow_mut().clear());
    let captured = JIT_STDOUT_BUFFER.with(|buf| std::mem::take(&mut *buf.borrow_mut()));
    (live_allocs, assertion_failed, captured)
}

#[inline]
pub(super) fn append_jit_stdout(text: &str) {
    JIT_STDOUT_BUFFER.with(|buf| {
        buf.borrow_mut().push_str(text);
    });
}

#[inline]
pub(super) fn mark_jit_panic_abort() {
    JIT_ASSERT_FAILED.with(|flag| {
        if flag.get().is_none() {
            flag.set(Some(101));
        }
    });
}

/// Host callback for printing a 32-bit signed integer (`newline != 0` appends `\n`).
pub extern "C" fn host_jit_print_i32(val: i32, newline: i32) {
    write_stdout_display(val, newline);
}

/// Host callback for printing a 64-bit signed integer (`newline != 0` appends `\n`).
pub extern "C" fn host_jit_print_i64(val: i64, newline: i32) {
    write_stdout_display(val, newline);
}

/// Host callback for printing a 64-bit unsigned integer (`newline != 0` appends `\n`).
pub extern "C" fn host_jit_print_u64(val: u64, newline: i32) {
    write_stdout_display(val, newline);
}

/// Host callback for printing a 32-bit IEEE-754 float (`newline != 0` appends `\n`).
pub extern "C" fn host_jit_print_f32(val: f32, newline: i32) {
    write_stdout_display(val, newline);
}

/// Host callback for printing a 64-bit IEEE-754 float (`newline != 0` appends `\n`).
pub extern "C" fn host_jit_print_f64(val: f64, newline: i32) {
    write_stdout_display(val, newline);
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
        let new_addr = buf.as_mut_ptr() as usize;
        if let Ok(mut arena) = JIT_VEC_ARENA.lock() {
            let counter = if !old_ptr.is_null() {
                let old_addr = old_ptr as usize;
                if let Some(prev) = arena.remove(&old_addr) {
                    prev.counter.fetch_sub(1, Ordering::SeqCst);
                    prev.counter
                } else {
                    current_vec_counter()
                }
            } else {
                current_vec_counter()
            };
            counter.fetch_add(1, Ordering::SeqCst);
            arena.insert(new_addr, JitVecEntry { _buf: buf, counter });
        }
        let new_addr_u64 = new_addr as u64;
        *desc_ptr = (new_addr_u64 & 0xFFFF_FFFF) as u32;
        *desc_ptr.add(1) = (new_addr_u64 >> 32) as u32;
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
            if let Ok(mut arena) = JIT_VEC_ARENA.lock() {
                if let Some(entry) = arena.remove(&old_addr) {
                    entry.counter.fetch_sub(1, Ordering::SeqCst);
                }
            }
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
    let counter = current_vec_counter();
    counter.fetch_add(1, Ordering::SeqCst);
    if let Ok(mut arena) = JIT_VEC_ARENA.lock() {
        arena.insert(addr, JitVecEntry { _buf: boxed, counter });
    }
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
    JIT_VEC_COUNTER.with(|c| c.borrow().load(Ordering::SeqCst).max(0) as usize)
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

/// Assembles the table of host `extern "C"` runtime callbacks for `StaticLinker::link_host_jit`.
pub(super) fn build_host_callbacks(std_cb: StdHostCallbacks) -> HostRuntimeCallbacks {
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
        std_cb,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_m2b_host_jit_callbacks_fs_cli_and_assert_fail() {
        let tmp_path = std::env::temp_dir().join("rux_m2b_jit_test.txt");
        fs::write(&tmp_path, b"jit_file_data").unwrap();
        let path_bytes = tmp_path.to_string_lossy().into_owned().into_bytes();

        prepare_tls_for_run(&["jit_prog".to_string(), "alpha".to_string()]);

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

        let cb = build_host_callbacks(StdHostCallbacks::default());
        assert_ne!(cb.fs_read_all_fn, 0);
        assert_ne!(cb.cli_argc_fn, 0);
        assert_ne!(cb.cli_arg_at_fn, 0);
        assert_ne!(cb.test_fail_fn, 0);
        assert_ne!(cb.print_f32_fn, 0);
        assert_ne!(cb.print_f64_fn, 0);

        JIT_CLI_ARGS.with(|a| a.borrow_mut().clear());
        let _ = fs::remove_file(&tmp_path);
    }
}
